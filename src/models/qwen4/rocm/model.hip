#include "models/qwen4/rocm/model.hpp"
#include "telemetry.hpp"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ink {

#define Q4_HIP_CHECK(call)                                                                           \
    do {                                                                                             \
        hipError_t _e = (call);                                                                      \
        if (_e != hipSuccess) {                                                                      \
            throw std::runtime_error(std::string("HIP error at ") + __FILE__ + ":" +                 \
                                     std::to_string(__LINE__) + ": " + hipGetErrorString(_e));       \
        }                                                                                            \
    } while (0)

#define Q4_HIPBLAS_CHECK(call)                                                                       \
    do {                                                                                             \
        hipblasStatus_t _s = (call);                                                                 \
        if (_s != HIPBLAS_STATUS_SUCCESS) {                                                          \
            throw std::runtime_error(std::string("hipBLAS error at ") + __FILE__ + ":" +             \
                                     std::to_string(__LINE__) + ": code " + std::to_string((int)_s));\
        }                                                                                            \
    } while (0)

static std::vector<int32_t> q4_build_hot_draft_vocab_map(int vocab_size, int hot_size, int special_start) {
    if (hot_size <= 0 || hot_size >= vocab_size) {
        std::vector<int32_t> all(vocab_size);
        for (int i = 0; i < vocab_size; ++i) all[i] = i;
        return all;
    }
    int n_special = std::max(0, vocab_size - special_start);
    int n_bpe = std::max(0, std::min(special_start, hot_size - n_special));
    std::vector<int32_t> map;
    map.reserve(n_bpe + n_special);
    for (int i = 0; i < n_bpe; ++i) map.push_back(i);
    for (int i = special_start; i < vocab_size; ++i) map.push_back(i);
    return map;
}

// ---------------------------------------------------------------------------
// Qwen4DFlash2Rocm
// ---------------------------------------------------------------------------
Qwen4DFlash2Rocm::~Qwen4DFlash2Rocm() {
    for (auto& sg : draft_graphs) {
        for (auto& g : sg) {
            if (g) (void)hipGraphExecDestroy(g);
        }
    }
    draft_graphs.clear();
    for (void* p : allocs) {
        if (p) (void)hipFree(p);
    }
    allocs.clear();
}

void* Qwen4DFlash2Rocm::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    Q4_HIP_CHECK(hipMalloc(&p, bytes));
    allocs.push_back(p);
    return p;
}

Qwen4Nvfp4Weight Qwen4DFlash2Rocm::quant_nvfp4(const __hip_bfloat16* w, int N, int K) {
    Qwen4Nvfp4Weight q;
    if (!use_nvfp4 || !w || (K % 16) != 0) return q;
    q.N = N;
    q.K = K;
    q.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 2)));
    q.sc  = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 16)));
    launch_quantize_bf16_to_nvfp4(w, q.fp4, q.sc, N, K, stream);
    return q;
}

void Qwen4DFlash2Rocm::linear_proj(
    const __hip_bfloat16* X, const __hip_bfloat16* W_bf16, const Qwen4Nvfp4Weight& W_fp4,
    __hip_bfloat16* Y, int M, int N, int K) {
    if (use_nvfp4 && W_fp4.fp4 && M <= 8) {
        launch_nvfp4_gemv(X, W_fp4.fp4, W_fp4.sc, Y, M, N, K, stream, nullptr, nullptr, W_fp4.global_scale);
    } else if (M >= 1 && M <= 8 && (K % 8) == 0) {
        launch_bf16_gemv(X, W_bf16, Y, M, N, K, stream);
    } else {
        float alpha = 1.0f, beta = 0.0f;
        Q4_HIPBLAS_CHECK(hipblasGemmEx(
            hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            N, M, K, &alpha,
            W_bf16, HIP_R_16BF, K,
            X, HIP_R_16BF, K,
            &beta,
            Y, HIP_R_16BF, N,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }
}

void Qwen4DFlash2Rocm::linear_proj_fp32(
    const __hip_bfloat16* X, const __hip_bfloat16* W_bf16, const Qwen4Nvfp4Weight& W_fp4,
    float* Y, int M, int N, int K) {
    if (use_nvfp4 && W_fp4.fp4 && M <= 8) {
        launch_nvfp4_gemv_fp32(X, W_fp4.fp4, W_fp4.sc, Y, M, N, K, stream, W_fp4.global_scale);
    } else if ((M == 1 || (M <= 8 && (!rocm_is_wave64() || N < 16384))) && (K % 8) == 0) {
        launch_bf16_gemv_fp32(X, W_bf16, Y, M, N, K, stream);
    } else {
        float alpha = 1.0f, beta = 0.0f;
        Q4_HIPBLAS_CHECK(hipblasGemmEx(
            hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            N, M, K, &alpha,
            W_bf16, HIP_R_16BF, K,
            X, HIP_R_16BF, K,
            &beta,
            Y, HIP_R_32F, N,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }
}

void Qwen4DFlash2Rocm::load(
    const std::string& df2_dir,
    const __hip_bfloat16* embed_w,
    const __hip_bfloat16* unembed_w,
    int target_vocab_size,
    hipblasHandle_t shared_hipblas,
    hipStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots,
    const std::string&,
    bool fast_nvfp4) {
    target_embed_w = embed_w;
    target_unembed_w = unembed_w;
    vocab_size = target_vocab_size;
    hipblas = shared_hipblas;
    stream = shared_stream;
    max_slots = std::max(1, n_slots);
    use_nvfp4 = fast_nvfp4;

    std::ifstream cf(df2_dir + "/config.json");
    if (!cf) throw std::runtime_error("Cannot open Qwen4 DFlash2 config.json: " + df2_dir);
    std::stringstream ss;
    ss << cf.rdbuf();
    auto cfg = json::parse(ss.str());

    num_layers = cfg["num_hidden_layers"].as_int(5);
    hidden_size = cfg["hidden_size"].as_int(2048);
    num_heads = cfg["num_attention_heads"].as_int(16);
    num_kv_heads = cfg["num_key_value_heads"].as_int(2);
    head_dim = cfg["head_dim"].as_int(128);
    inter_size = cfg["intermediate_size"].as_int(6144);
    window_size = cfg["sliding_window"].as_int(2048);
    kv_cap = window_size;
    rope_theta = (float)cfg["rope_theta"].as_double(10000000.0);
    rms_norm_eps = (float)cfg["rms_norm_eps"].as_double(1e-6);
    if (cfg.contains("dflash_config") && cfg["dflash_config"].is_object()) {
        const auto& dc = cfg["dflash_config"];
        block_size = dc["block_size"].as_int(8);
        group_size = dc["conv_group_size"].as_int(16);
        sel_rank = dc["selector_rank"].as_int(256);
        mask_id = dc["mask_token_id"].as_int(248077);
        if (dc.contains("target_layer_ids") && dc["target_layer_ids"].is_array()) {
            target_layer_ids.clear();
            for (const auto& x : dc["target_layer_ids"].arr) target_layer_ids.push_back(x.as_int());
        }
    }

    st.open(df2_dir);
    std::vector<uint8_t> scratch;
    auto load_bf16 = [&](const std::string& name) -> __hip_bfloat16* {
        return reinterpret_cast<__hip_bfloat16*>(st.load_to_gpu(name, scratch));
    };

    auto load_global_scale = [&](const std::string& gs_name) -> float {
        const auto& m_gs = st.info(gs_name);
        int64_t nelem = 1;
        for (int64_t d : m_gs.shape) nelem *= d;
        if (nelem != 1) {
            throw std::runtime_error("NVFP4 global_scale must be scalar (1 element) for " + gs_name);
        }
        if (m_gs.dtype == "F32" && m_gs.nbytes == 4) {
            float val = 1.0f;
            st.read_into(gs_name, &val, sizeof(float));
            return val;
        }
        if (m_gs.dtype == "BF16" && m_gs.nbytes == 2) {
            uint16_t u16 = 0;
            st.read_into(gs_name, &u16, sizeof(uint16_t));
            uint32_t u32 = (uint32_t)u16 << 16;
            float f = 1.0f;
            std::memcpy(&f, &u32, sizeof(float));
            return f;
        }
        if (m_gs.dtype == "F16" && m_gs.nbytes == 2) {
            uint16_t u16 = 0;
            st.read_into(gs_name, &u16, sizeof(uint16_t));
            __half h;
            std::memcpy(&h, &u16, sizeof(h));
            return __half2float(h);
        }
        throw std::runtime_error("Unsupported NVFP4 global_scale dtype/size (" + m_gs.dtype + ", " +
                                 std::to_string(m_gs.nbytes) + "B) for " + gs_name);
    };

    auto validate_nvfp4_sidecars = [&](const std::string& name, int N, int K) {
        if (!st.has(name + "_scale") || !st.has(name + "_scale_2")) {
            throw std::runtime_error("Incomplete NVFP4 checkpoint: U8 weight " + name +
                                     " is missing required _scale or _scale_2 sidecar");
        }
        const auto& m_fp4 = st.info(name);
        const auto& m_sc  = st.info(name + "_scale");
        if (m_sc.dtype != "F8_E4M3" && m_sc.dtype != "U8") {
            throw std::runtime_error("Unsupported NVFP4 _scale dtype (" + m_sc.dtype + ") for " + name);
        }
        if ((K & 15) != 0 ||
            m_fp4.shape.size() != 2 || m_fp4.shape[0] != N || m_fp4.shape[1] != (K / 2) ||
            m_sc.shape.size()  != 2 || m_sc.shape[0]  != N || m_sc.shape[1]  != (K / 16) ||
            m_fp4.nbytes != (size_t)N * (K / 2) ||
            m_sc.nbytes  != (size_t)N * (K / 16)) {
            throw std::runtime_error("Invalid NVFP4 tensor dimensions or byte size for " + name);
        }
    };

    auto load_linear_weight = [&](const std::string& name, int N, int K, __hip_bfloat16*& out_bf16, Qwen4Nvfp4Weight& out_fp4) {
        if (st.has(name) && st.info(name).dtype == "U8") {
            validate_nvfp4_sidecars(name, N, K);
            out_fp4.N = N;
            out_fp4.K = K;
            out_fp4.fp4 = reinterpret_cast<uint8_t*>(st.load_to_gpu(name, scratch));
            out_fp4.sc  = reinterpret_cast<uint8_t*>(st.load_to_gpu(name + "_scale", scratch));
            out_fp4.global_scale = load_global_scale(name + "_scale_2");
            out_bf16 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)N * K));
            launch_dequantize_nvfp4_to_bf16(out_fp4.fp4, out_fp4.sc, out_fp4.global_scale, out_bf16, N, K, stream);
        } else {
            if (st.has(name) && st.info(name).dtype != "BF16") {
                throw std::runtime_error("Expected BF16 or U8 NVFP4 weight for " + name + ", got " + st.info(name).dtype);
            }
            out_bf16 = load_bf16(name);
            out_fp4 = quant_nvfp4(out_bf16, N, K);
        }
    };

    int n_taps = (int)target_layer_ids.size();
    load_linear_weight("fc.weight", hidden_size, n_taps * hidden_size, df2_fc, df2_fc_fp4);
    df2_hidden_norm = load_bf16("hidden_norm.weight");
    df2_final_norm = load_bf16("norm.weight");
    df2_sel_hproj = load_bf16("candidate_selector.hidden_projection.weight");
    df2_sel_pred_cb = load_bf16("candidate_selector.predecessor_codebook");
    df2_sel_succ_cb = load_bf16("candidate_selector.successor_codebook");

    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    layers.resize(num_layers);
    for (int l = 0; l < num_layers; ++l) {
        std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = layers[l];
        lw.input_ln = load_bf16(p + "input_layernorm.weight");
        lw.post_ln = load_bf16(p + "post_attention_layernorm.weight");
        lw.q_norm = load_bf16(p + "self_attn.q_norm.weight");
        lw.k_norm = load_bf16(p + "self_attn.k_norm.weight");
        lw.attn_conv_base = load_bf16(p + "attention_conv.base_kernel");
        lw.attn_conv_proj = load_bf16(p + "attention_conv.kernel_projection.weight");
        lw.mlp_conv_base = load_bf16(p + "mlp_conv.base_kernel");
        lw.mlp_conv_proj = load_bf16(p + "mlp_conv.kernel_projection.weight");

        load_linear_weight(p + "self_attn.q_proj.weight", q_dim, hidden_size, lw.q_proj, lw.q_fp4);
        load_linear_weight(p + "self_attn.k_proj.weight", kv_dim, hidden_size, lw.k_proj, lw.k_fp4);
        load_linear_weight(p + "self_attn.v_proj.weight", kv_dim, hidden_size, lw.v_proj, lw.v_fp4);
        load_linear_weight(p + "self_attn.o_proj.weight", hidden_size, q_dim, lw.o_proj, lw.o_fp4);
        load_linear_weight(p + "mlp.gate_proj.weight", inter_size, hidden_size, lw.gate_proj, lw.gate_fp4);
        load_linear_weight(p + "mlp.up_proj.weight", inter_size, hidden_size, lw.up_proj, lw.up_fp4);
        load_linear_weight(p + "mlp.down_proj.weight", hidden_size, inter_size, lw.down_proj, lw.down_fp4);
    }

    auto hot_map = q4_build_hot_draft_vocab_map(vocab_size, 65536, 248044);
    draft_vocab_size = (int)hot_map.size();
    d_draft_to_target = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * draft_vocab_size));
    Q4_HIP_CHECK(hipMemcpy(d_draft_to_target, hot_map.data(), sizeof(int32_t) * draft_vocab_size, hipMemcpyHostToDevice));
    d_pruned_unembed = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)draft_vocab_size * hidden_size));
    launch_gather_bf16(target_unembed_w, d_draft_to_target, d_pruned_unembed, draft_vocab_size, hidden_size, stream);
    pruned_unembed_fp4 = quant_nvfp4(d_pruned_unembed, draft_vocab_size, hidden_size);

    k_cache.resize(num_layers);
    v_cache.resize(num_layers);
    for (int l = 0; l < num_layers; ++l) {
        size_t bytes = sizeof(__hip_bfloat16) * (size_t)max_slots * kv_cap * kv_dim;
        k_cache[l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(bytes));
        v_cache[l] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(bytes));
        Q4_HIP_CHECK(hipMemsetAsync(k_cache[l], 0, bytes, stream));
        Q4_HIP_CHECK(hipMemsetAsync(v_cache[l], 0, bytes, stream));
    }

    size_t mc = (size_t)std::max(max_ctx_chunk, 64);
    d_ctx_cat    = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * mc * n_taps * hidden_size));
    d_ctx_fc     = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * mc * hidden_size));
    d_ctx_norm   = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * mc * hidden_size));
    d_ctx_k      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * mc * kv_dim));
    d_ctx_v      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * mc * kv_dim));

    d_res        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * hidden_size));
    d_x          = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * hidden_size));
    d_xc         = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * hidden_size));
    d_dyn        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * 512));
    d_q          = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * q_dim));
    d_k          = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * kv_dim));
    d_v          = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * kv_dim));
    d_attn_out   = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * q_dim));
    d_proj_out   = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * hidden_size));
    d_mlp_g      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * inter_size));
    d_mlp_u      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * inter_size));
    d_h_sel      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * block_size * sel_rank));
    d_logits_f32 = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)block_size * draft_vocab_size));
    d_top_v      = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * block_size * 16));
    d_top_i      = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * block_size * 16));
    d_anchor_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_anchor_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_draft_tok  = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * block_size));
    draft_graphs.assign(max_slots, std::vector<hipGraphExec_t>(9, nullptr));

    Q4_HIP_CHECK(hipStreamSynchronize(stream));
    loaded = true;
    fprintf(stderr, "[warpgrid-qwen4-rocm] Loaded DFlash2 drafter (%d layers, block=%d, hot_vocab=%d, nvfp4=%d)\n",
            num_layers, block_size, draft_vocab_size, (int)use_nvfp4);
}

void Qwen4DFlash2Rocm::store_context_kv(const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    if (!loaded || T <= 0) return;
    int n_taps = (int)target_layer_ids.size();
    int kv_dim = num_kv_heads * head_dim;
    launch_qwen4_df2_concat_taps(aux_taps, aux_stride, d_ctx_cat, T, hidden_size, n_taps, stream);
    linear_proj(d_ctx_cat, df2_fc, df2_fc_fp4, d_ctx_fc, T, hidden_size, n_taps * hidden_size);
    launch_rmsnorm(d_ctx_fc, df2_hidden_norm, d_ctx_norm, T, hidden_size, rms_norm_eps, stream);

    for (int l = 0; l < num_layers; ++l) {
        const auto& lw = layers[l];
        linear_proj(d_ctx_norm, lw.k_proj, lw.k_fp4, d_ctx_k, T, kv_dim, hidden_size);
        linear_proj(d_ctx_norm, lw.v_proj, lw.v_fp4, d_ctx_v, T, kv_dim, hidden_size);
        launch_qwen4_df2_head_norm_rope(d_ctx_k, lw.k_norm, T, num_kv_heads, head_dim, start_pos, rope_theta, rms_norm_eps, stream);
        __hip_bfloat16* kc = k_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
        __hip_bfloat16* vc = v_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
        launch_qwen4_df2_store_ring_kv(d_ctx_k, d_ctx_v, kc, vc, T, start_pos, kv_cap, kv_dim, stream);
    }
}

void Qwen4DFlash2Rocm::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    int B = std::min(num_draft + 1, block_size);
    int nd = B - 1;
    int q_dim = num_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    Q4_HIP_CHECK(hipMemcpyAsync(d_anchor_tok, &anchor_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(d_anchor_pos, &anchor_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));

    auto run_draft_gpu = [&]() {
        launch_qwen4_df2_embed_block(d_anchor_tok, mask_id, target_embed_w, d_res, B, hidden_size, stream);

        for (int l = 0; l < num_layers; ++l) {
            const auto& lw = layers[l];
            launch_rmsnorm(d_res, lw.input_ln, d_x, B, hidden_size, rms_norm_eps, stream);
            {
                int dyn_out = 2 * 2 * (hidden_size / group_size);
                if (B <= 8 && (hidden_size % 8) == 0) {
                    launch_bf16_gemv(d_x, lw.attn_conv_proj, d_dyn, B, dyn_out, hidden_size, stream);
                } else {
                    float alpha = 1.0f, beta = 0.0f;
                    Q4_HIPBLAS_CHECK(hipblasGemmEx(
                        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, dyn_out, B, hidden_size,
                        &alpha, lw.attn_conv_proj, HIP_R_16BF, hidden_size, d_x, HIP_R_16BF, hidden_size,
                        &beta, d_dyn, HIP_R_16BF, dyn_out, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                }
                launch_dflash2_grouped_dyn_conv(d_x, lw.attn_conv_base, d_dyn, d_xc, B, hidden_size, group_size, 0, stream);
            }
            if (!use_nvfp4 && B <= 8 && (hidden_size % 8) == 0) {
                launch_qwen4_bf16_gemv_4way(
                    d_xc,
                    lw.q_proj, q_dim, d_q,
                    lw.k_proj, kv_dim, d_k,
                    lw.v_proj, kv_dim, d_v,
                    lw.v_proj, 0, d_v,
                    B, hidden_size, stream);
            } else if (use_nvfp4 && lw.q_fp4.fp4 && lw.k_fp4.fp4 && lw.v_fp4.fp4 && B <= 8 && (hidden_size % 32) == 0) {
                launch_qwen4_nvfp4_gemv_4way(
                    d_xc,
                    lw.q_fp4.fp4, lw.q_fp4.sc, q_dim, d_q,
                    lw.k_fp4.fp4, lw.k_fp4.sc, kv_dim, d_k,
                    lw.v_fp4.fp4, lw.v_fp4.sc, nullptr, kv_dim, d_v,
                    nullptr, nullptr, nullptr, 0, d_v,
                    B, hidden_size, stream,
                    lw.q_fp4.global_scale, lw.k_fp4.global_scale, lw.v_fp4.global_scale, 1.0f);
            } else {
                linear_proj(d_xc, lw.q_proj, lw.q_fp4, d_q, B, q_dim, hidden_size);
                linear_proj(d_xc, lw.k_proj, lw.k_fp4, d_k, B, kv_dim, hidden_size);
                linear_proj(d_xc, lw.v_proj, lw.v_fp4, d_v, B, kv_dim, hidden_size);
            }

            launch_qwen4_df2_head_norm_rope(d_q, lw.q_norm, B, num_heads, head_dim, anchor_pos, rope_theta, rms_norm_eps, stream, d_anchor_pos);
            launch_qwen4_df2_head_norm_rope(d_k, lw.k_norm, B, num_kv_heads, head_dim, anchor_pos, rope_theta, rms_norm_eps, stream, d_anchor_pos);

            const __hip_bfloat16* kc = k_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
            const __hip_bfloat16* vc = v_cache[l] + (size_t)slot_id * kv_cap * kv_dim;
            launch_dflash2_block_attn(
                d_q, d_k, d_v, kc, vc, d_attn_out,
                anchor_pos, B, kv_cap, window_size,
                num_heads, num_kv_heads, head_dim, stream, d_anchor_pos);

            linear_proj(d_attn_out, lw.o_proj, lw.o_fp4, d_proj_out, B, hidden_size, q_dim);
            launch_dflash2_grouped_dyn_conv(d_proj_out, lw.attn_conv_base + 2 * hidden_size, d_dyn, d_xc, B, hidden_size, group_size, 1, stream);
            launch_qwen4_bf16_add_inplace(d_res, d_xc, B * hidden_size, stream);

            launch_rmsnorm(d_res, lw.post_ln, d_x, B, hidden_size, rms_norm_eps, stream);
            {
                int dyn_out = 2 * 2 * (hidden_size / group_size);
                if (B <= 8 && (hidden_size % 8) == 0) {
                    launch_bf16_gemv(d_x, lw.mlp_conv_proj, d_dyn, B, dyn_out, hidden_size, stream);
                } else {
                    float alpha = 1.0f, beta = 0.0f;
                    Q4_HIPBLAS_CHECK(hipblasGemmEx(
                        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, dyn_out, B, hidden_size,
                        &alpha, lw.mlp_conv_proj, HIP_R_16BF, hidden_size, d_x, HIP_R_16BF, hidden_size,
                        &beta, d_dyn, HIP_R_16BF, dyn_out, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                }
                launch_dflash2_grouped_dyn_conv(d_x, lw.mlp_conv_base, d_dyn, d_xc, B, hidden_size, group_size, 0, stream);
            }
            linear_proj(d_xc, lw.gate_proj, lw.gate_fp4, d_mlp_g, B, inter_size, hidden_size);
            linear_proj(d_xc, lw.up_proj, lw.up_fp4, d_mlp_u, B, inter_size, hidden_size);
            launch_qwen4_swiglu(d_mlp_g, d_mlp_u, d_mlp_g, B * inter_size, stream);
            linear_proj(d_mlp_g, lw.down_proj, lw.down_fp4, d_proj_out, B, hidden_size, inter_size);
            launch_dflash2_grouped_dyn_conv(d_proj_out, lw.mlp_conv_base + 2 * hidden_size, d_dyn, d_xc, B, hidden_size, group_size, 1, stream);
            launch_qwen4_bf16_add_inplace(d_res, d_xc, B * hidden_size, stream);
        }

        launch_rmsnorm(d_res + hidden_size, df2_final_norm, d_x, nd, hidden_size, rms_norm_eps, stream);
        linear_proj_fp32(d_x, d_pruned_unembed, pruned_unembed_fp4, d_logits_f32, nd, draft_vocab_size, hidden_size);
        launch_dflash2_topk16(d_logits_f32, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, stream);

        if (nd <= 8 && (hidden_size % 8) == 0) {
            launch_bf16_gemv(d_x, df2_sel_hproj, d_h_sel, nd, sel_rank, hidden_size, stream);
        } else {
            float alpha = 1.0f, beta = 0.0f;
            Q4_HIPBLAS_CHECK(hipblasGemmEx(
                hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, sel_rank, nd, hidden_size,
                &alpha, df2_sel_hproj, HIP_R_16BF, hidden_size, d_x, HIP_R_16BF, hidden_size,
                &beta, d_h_sel, HIP_R_16BF, sel_rank, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        }
        launch_dflash2_select_path(
            d_anchor_tok, d_top_v, d_top_i, d_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
            d_draft_tok, nd, sel_rank, stream, nullptr, nullptr);
    };

    bool can_graph = use_hip_graph && slot_id >= 0 && slot_id < (int)draft_graphs.size()
                     && B >= 2 && B <= 8 && (hidden_size % 8) == 0;
    if (can_graph) {
        hipGraphExec_t& gexec = draft_graphs[slot_id][B];
        if (!gexec) {
            hipGraph_t graph = nullptr;
            Q4_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            run_draft_gpu();
            Q4_HIP_CHECK(hipStreamEndCapture(stream, &graph));
            Q4_HIP_CHECK(hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            (void)hipGraphDestroy(graph);
        }
        Q4_HIP_CHECK(hipGraphLaunch(gexec, stream));
    } else {
        run_draft_gpu();
    }

    Q4_HIP_CHECK(hipMemcpyAsync(h_out_drafts, d_draft_tok, sizeof(int32_t) * nd, hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------
// Qwen4Model (ROCm / HIP)
// ---------------------------------------------------------------------------
Qwen4Model::~Qwen4Model() {
    // Stop background expert-read workers first so no thread touches HIP events
    // or pinned host memory during teardown.
    cold_dma_ring.shutdown();
    // Drain all streams before releasing pinned host buffers and events,
    // including after a partially completed load or forward.
    if (cold_h2d_stream) (void)hipStreamSynchronize(cold_h2d_stream);
    if (stream) (void)hipStreamSynchronize(stream);
    if (kv_copy_stream) {
        (void)hipStreamSynchronize(kv_copy_stream);
        (void)hipStreamDestroy(kv_copy_stream);
    }
    if (kv_stage_free) (void)hipEventDestroy(kv_stage_free);
    if (kv_stage_ready) (void)hipEventDestroy(kv_stage_ready);
    for (int i = 0; i < kColdPinRing; ++i) {
        if (cold_pin_ev[i]) { (void)hipEventDestroy(cold_pin_ev[i]); cold_pin_ev[i] = nullptr; }
    }
    if (cold_h2d_done) { (void)hipEventDestroy(cold_h2d_done); cold_h2d_done = nullptr; }
    if (cold_h2d_stream) { (void)hipStreamDestroy(cold_h2d_stream); cold_h2d_stream = nullptr; }
    if (h_cold_ram) (void)hipHostFree(h_cold_ram);
    if (h_cold_pin_ring) { (void)hipHostFree(h_cold_pin_ring); h_cold_pin_ring = nullptr; }
    for (auto& lw : layers) {
        if (lw.ple.h_staged_pin) { (void)hipHostFree(lw.ple.h_staged_pin); lw.ple.h_staged_pin = nullptr; }
    }
    for (auto& slot : slots) {
        for (auto* p : slot.k_mirror) if (p) (void)hipHostFree(p);
        for (auto* p : slot.v_mirror) if (p) (void)hipHostFree(p);
    }
    if (d_h_pool_ids_pinned) (void)hipHostFree(d_h_pool_ids_pinned);
    for (auto& g : decode_graphs) {
        if (g) (void)hipGraphExecDestroy(g);
    }
    decode_graphs.clear();
    for (auto& vg : verify_graphs) {
        for (auto& g : vg) {
            if (g) (void)hipGraphExecDestroy(g);
        }
    }
    verify_graphs.clear();
    for (auto& g : batch_decode_graphs) {
        if (g) (void)hipGraphExecDestroy(g);
    }
    batch_decode_graphs.clear();
    if (h_sampled_sums_pin) (void)hipHostFree(h_sampled_sums_pin);
    if (h_sampled_cands_pin) (void)hipHostFree(h_sampled_cands_pin);
    h_sampled_sums_pin = nullptr;
    h_sampled_cands_pin = nullptr;
    for (auto& kv : lt_bf16_plans) {
        if (kv.second.dB) (void)hipblasLtMatrixLayoutDestroy(kv.second.dB);
        if (kv.second.dA) (void)hipblasLtMatrixLayoutDestroy(kv.second.dA);
        if (kv.second.dC) (void)hipblasLtMatrixLayoutDestroy(kv.second.dC);
        if (kv.second.op) (void)hipblasLtMatmulDescDestroy(kv.second.op);
    }
    lt_bf16_plans.clear();
    for (auto& kv : lt_fp8_plans) {
        if (kv.second.dB) (void)hipblasLtMatrixLayoutDestroy(kv.second.dB);
        if (kv.second.dA) (void)hipblasLtMatrixLayoutDestroy(kv.second.dA);
        if (kv.second.dC) (void)hipblasLtMatrixLayoutDestroy(kv.second.dC);
        if (kv.second.op) (void)hipblasLtMatmulDescDestroy(kv.second.op);
    }
    lt_fp8_plans.clear();
    if (hicache_io_ev) { (void)hipEventDestroy(hicache_io_ev); hicache_io_ev = nullptr; }
    for (void* p : owned_host_allocs) {
        if (p) (void)hipHostFree(p);
    }
    owned_host_allocs.clear();
    for (void* p : owned_pageable_host_allocs) {
        if (p) std::free(p);
    }
    owned_pageable_host_allocs.clear();
    for (void* p : owned_allocs) {
        if (p) (void)hipFree(p);
    }
    owned_allocs.clear();
    if (hipblaslt) (void)hipblasLtDestroy(hipblaslt);
    if (hipblas) (void)hipblasDestroy(hipblas);
    if (stream) (void)hipStreamDestroy(stream);
}

void* Qwen4Model::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    Q4_HIP_CHECK(hipMalloc(&p, bytes));
    owned_allocs.push_back(p);
    return p;
}

void* Qwen4Model::hicache_host_alloc(size_t bytes) {
    const size_t alloc_bytes = std::max<size_t>(bytes, 64u);
    void* p = nullptr;
    if (hicache_host_pinned) {
        hipError_t err = hipHostMalloc(&p, alloc_bytes, hipHostMallocDefault);
        if (err == hipSuccess && p) {
            try {
                owned_host_allocs.push_back(p);
            } catch (...) {
                (void)hipHostFree(p);
                throw;
            }
            return p;
        }
        (void)hipGetLastError();
        hicache_host_pinned = false;
        fprintf(stderr, "[warpgrid-qwen4-rocm] HiCache: hipHostMalloc(%.1f MiB) fell back to pageable RAM (%s)\n",
                static_cast<double>(alloc_bytes) / (1024.0 * 1024.0), hipGetErrorString(err));
    }
    p = std::malloc(alloc_bytes);
    if (!p) {
        throw std::runtime_error("HiCache host RAM allocation failed (" + std::to_string(alloc_bytes) + " bytes)");
    }
    try {
        owned_pageable_host_allocs.push_back(p);
    } catch (...) {
        std::free(p);
        throw;
    }
    return p;
}

Qwen4Nvfp4Weight Qwen4Model::quantize_nvfp4(const __hip_bfloat16* w_bf16, int N, int K) {
    Qwen4Nvfp4Weight q;
    if (!fast_fp8 || !w_bf16 || (K % 16) != 0) return q;
    q.N = N;
    q.K = K;
    q.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 2)));
    q.sc  = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 16)));
    launch_quantize_bf16_to_nvfp4(w_bf16, q.fp4, q.sc, N, K, stream);
    return q;
}

Qwen4Fp8Weight Qwen4Model::quantize_fp8(const __hip_bfloat16* w_bf16, int N, int K) {
    Qwen4Fp8Weight q;
    if (!fast_fp8 || !w_bf16 || !qwen4_rocm_supports_chunked_deltanet() || (K % 16) != 0 || (N % 16) != 0) return q;
    q.N = N;
    q.K = K;
    q.fp8     = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * K));
    q.d_scale = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
    launch_qwen4_quantize_bf16_to_fp8_pertensor(w_bf16, q.fp8, q.d_scale, (size_t)N * K, stream);
    return q;
}

bool Qwen4Model::gemm_fp8(int M, int N, int K, const uint8_t* A_fp8, const float* d_a_scale,
                          const Qwen4Fp8Weight& B_fp8, __hip_bfloat16* C) {
    if (!hipblaslt || !A_fp8 || !d_a_scale || !B_fp8.fp8 || !B_fp8.d_scale || M < 8 || M > 128) return false;
    float alpha = 1.0f, beta = 0.0f;
    uint64_t key = ((uint64_t)(uint32_t)M << 42) | ((uint64_t)(uint32_t)N << 21) | (uint64_t)(uint32_t)K;
    auto it = lt_fp8_plans.find(key);
    if (it == lt_fp8_plans.end()) {
        LtPlan plan;
        hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&plan.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_fp8.d_scale, sizeof(B_fp8.d_scale)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_a_scale, sizeof(d_a_scale)) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.dB, HIP_R_8F_E4M3, K, N, K) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.dA, HIP_R_8F_E4M3, K, M, K) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatrixLayoutCreate(&plan.dC, HIP_R_16BF, N, M, N) == HIPBLAS_STATUS_SUCCESS) {
            hipblasLtMatmulPreference_t pref = nullptr;
            (void)hipblasLtMatmulPreferenceCreate(&pref);
            (void)hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                        &hipblaslt_ws_bytes, sizeof(hipblaslt_ws_bytes));
            hipblasLtMatmulHeuristicResult_t res[8];
            int returned = 0;
            if (hipblasLtMatmulAlgoGetHeuristic(hipblaslt, plan.op, plan.dB, plan.dA, plan.dC, plan.dC,
                                                pref, 8, res, &returned) == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
                (void)hipStreamIsCapturing(stream, &cap_st);
                int best = 0;
                if (cap_st == hipStreamCaptureStatusNone && returned > 1) {
                    float best_ms = 1e9f;
                    hipEvent_t e0 = nullptr, e1 = nullptr;
                    (void)hipEventCreate(&e0);
                    (void)hipEventCreate(&e1);
                    for (int i = 0; i < returned; ++i) {
                        if (hipblasLtMatmul(hipblaslt, plan.op, &alpha, B_fp8.fp8, plan.dB, A_fp8, plan.dA, &beta,
                                            C, plan.dC, C, plan.dC, &res[i].algo, d_hipblaslt_ws,
                                            hipblaslt_ws_bytes, stream) != HIPBLAS_STATUS_SUCCESS) continue;
                        (void)hipEventRecord(e0, stream);
                        for (int r = 0; r < 5; ++r) {
                            (void)hipblasLtMatmul(hipblaslt, plan.op, &alpha, B_fp8.fp8, plan.dB, A_fp8, plan.dA, &beta,
                                                  C, plan.dC, C, plan.dC, &res[i].algo, d_hipblaslt_ws,
                                                  hipblaslt_ws_bytes, stream);
                        }
                        (void)hipEventRecord(e1, stream);
                        (void)hipEventSynchronize(e1);
                        float ms = 1e9f;
                        (void)hipEventElapsedTime(&ms, e0, e1);
                        if (ms < best_ms) { best_ms = ms; best = i; }
                    }
                    (void)hipEventDestroy(e0);
                    (void)hipEventDestroy(e1);
                }
                plan.algo = res[best].algo;
                plan.valid = true;
            }
            if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
        }
        it = lt_fp8_plans.emplace(key, plan).first;
    }
    if (!it->second.valid) return false;
    (void)hipblasLtMatmulDescSetAttribute(it->second.op, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &B_fp8.d_scale, sizeof(B_fp8.d_scale));
    (void)hipblasLtMatmulDescSetAttribute(it->second.op, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_a_scale, sizeof(d_a_scale));
    Q4_HIPBLAS_CHECK(hipblasLtMatmul(
        hipblaslt, it->second.op, &alpha,
        B_fp8.fp8, it->second.dB, A_fp8, it->second.dA, &beta,
        C, it->second.dC, C, it->second.dC,
        &it->second.algo, d_hipblaslt_ws, hipblaslt_ws_bytes, stream));
    return true;
}

void Qwen4Model::gemm_bf16(int M, int N, int K, const __hip_bfloat16* A, const __hip_bfloat16* B, __hip_bfloat16* C) {
    if (M == 1 && N <= 256 && (K % 8) == 0) {
        launch_qwen4_bf16_gemv(A, B, C, N, K, stream);
        return;
    }
    const bool use_gemv = (M == 1) ||
                          (rocm_is_wave64() ? (M <= 4 && N < 16384) : (M <= 8));
    if (use_gemv && (K % 8) == 0) {
        launch_bf16_gemv(A, B, C, M, N, K, stream);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    if (hipblaslt && M >= 8 && M <= 128) {
        uint64_t key = ((uint64_t)(uint32_t)M << 42) | ((uint64_t)(uint32_t)N << 21) | (uint64_t)(uint32_t)K;
        auto it = lt_bf16_plans.find(key);
        if (it == lt_bf16_plans.end()) {
            LtPlan plan;
            hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
            if (hipblasLtMatmulDescCreate(&plan.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulDescSetAttribute(plan.op, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&plan.dB, HIP_R_16BF, K, N, K) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&plan.dA, HIP_R_16BF, K, M, K) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&plan.dC, HIP_R_16BF, N, M, N) == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulPreference_t pref = nullptr;
                (void)hipblasLtMatmulPreferenceCreate(&pref);
                (void)hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                            &hipblaslt_ws_bytes, sizeof(hipblaslt_ws_bytes));
                hipblasLtMatmulHeuristicResult_t res[8];
                int returned = 0;
                if (hipblasLtMatmulAlgoGetHeuristic(hipblaslt, plan.op, plan.dB, plan.dA, plan.dC, plan.dC,
                                                    pref, 8, res, &returned) == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
                    (void)hipStreamIsCapturing(stream, &cap_st);
                    int best = 0;
                    // Timing-based plan selection can change BF16 rounding
                    // between processes. Allow reproducible short-prompt A/Bs.
                    const char* tune = std::getenv("WARPGRID_Q4_BF16_AUTOTUNE");
                    if (cap_st == hipStreamCaptureStatusNone && returned > 1 &&
                        (!tune || std::atoi(tune) != 0)) {
                        float best_ms = 1e9f;
                        hipEvent_t e0 = nullptr, e1 = nullptr;
                        (void)hipEventCreate(&e0);
                        (void)hipEventCreate(&e1);
                        for (int i = 0; i < returned; ++i) {
                            if (hipblasLtMatmul(hipblaslt, plan.op, &alpha, B, plan.dB, A, plan.dA, &beta,
                                                C, plan.dC, C, plan.dC, &res[i].algo, d_hipblaslt_ws,
                                                hipblaslt_ws_bytes, stream) != HIPBLAS_STATUS_SUCCESS) continue;
                            (void)hipEventRecord(e0, stream);
                            for (int r = 0; r < 5; ++r) {
                                (void)hipblasLtMatmul(hipblaslt, plan.op, &alpha, B, plan.dB, A, plan.dA, &beta,
                                                      C, plan.dC, C, plan.dC, &res[i].algo, d_hipblaslt_ws,
                                                      hipblaslt_ws_bytes, stream);
                            }
                            (void)hipEventRecord(e1, stream);
                            (void)hipEventSynchronize(e1);
                            float ms = 1e9f;
                            (void)hipEventElapsedTime(&ms, e0, e1);
                            if (ms < best_ms) { best_ms = ms; best = i; }
                        }
                        (void)hipEventDestroy(e0);
                        (void)hipEventDestroy(e1);
                    }
                    plan.algo = res[best].algo;
                    plan.valid = true;
                }
                if (pref) (void)hipblasLtMatmulPreferenceDestroy(pref);
            }
            it = lt_bf16_plans.emplace(key, plan).first;
        }
        if (it->second.valid) {
            Q4_HIPBLAS_CHECK(hipblasLtMatmul(
                hipblaslt, it->second.op, &alpha,
                B, it->second.dB, A, it->second.dA, &beta,
                C, it->second.dC, C, it->second.dC,
                &it->second.algo, d_hipblaslt_ws, hipblaslt_ws_bytes, stream));
            return;
        }
    }
    Q4_HIPBLAS_CHECK(hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K,
        &alpha,
        B, HIP_R_16BF, K,
        A, HIP_R_16BF, K,
        &beta,
        C, HIP_R_16BF, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

void Qwen4Model::linear_proj(int M, int N, int K, const __hip_bfloat16* A, const __hip_bfloat16* B_bf16,
                             const Qwen4Nvfp4Weight& B_fp4, __hip_bfloat16* C) {
    const int fp4_max_m = rocm_is_wave64() ? 4 : 8;
    if (fast_fp8 && B_fp4.fp4 && M <= fp4_max_m) {
        launch_nvfp4_gemv(A, B_fp4.fp4, B_fp4.sc, C, M, N, K, stream, nullptr, nullptr, B_fp4.global_scale);
    } else {
        gemm_bf16(M, N, K, A, B_bf16, C);
    }
}

void Qwen4Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    if (tp_size > 1) {
        throw std::runtime_error("--tp-size > 1 is only supported on the CUDA backend");
    }
    cfg = Qwen4Config::load(model_dir + "/config.json");
    if (const char* qb = std::getenv("WARPGRID_Q4_QSA_BUDGET")) {
        int b = std::atoi(qb);
        if (b >= 256) cfg.indexer_budget = b;
    }
    max_seq_len = max_seq;
    max_slots = std::max(1, n_slots);
    max_batch_tokens = std::max(max_chunk, max_slots * 8);
    num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
    num_snapshots = 0;

    // Cold-MoE expert streaming: default ON for smaller VRAM GPUs (e.g. 20 GB
    // RDNA3/4 where a 35B MoE cannot fit resident), but default OFF on >40 GiB
    // gfx950 GPUs (e.g. MI350X) where the full model fits resident in VRAM with
    // MFMA pre-swizzled kernels. Explicit WARPGRID_Q4_COLD_MOE=0/1 always wins.
    size_t init_free_vram = 0, init_total_vram = 0;
    if (hipMemGetInfo(&init_free_vram, &init_total_vram) != hipSuccess) {
        init_free_vram = 0;
    }
    cold_moe_active = Qwen4ColdExpertStageLayout::resolve_cold_moe_enabled(
        std::getenv("WARPGRID_Q4_COLD_MOE"),
        qwen4_rocm_supports_chunked_deltanet(),
        init_free_vram);
    cold_pool_slots = Qwen4ColdExpertStageLayout::parse_pool_slots_env(
        std::getenv("WARPGRID_Q4_COLD_POOL"));
    const Qwen4RocmCacheOptions cache;
    kv_stream = cache.stream;
    // L2 host tier: routed experts cached in host RAM after first touch.
    // Explicit WARPGRID_Q4_COLD_RAM_TIER=0/1 wins; otherwise `--ram-budget > 0`
    // or `WARPGRID_Q4_COLD_RAM_GB > 0` enables the tier even on <25 GiB hosts,
    // matching CUDA, and hosts with >=25 GiB available (after subtracting
    // pinned kv_stream host mirrors) auto-enable full RAM tier.
    {
        unsigned long long mem_avail_kb = 0;
        std::ifstream mi("/proc/meminfo");
        std::string line;
        while (std::getline(mi, line)) {
            if (line.compare(0, 13, "MemAvailable:") == 0) {
                std::sscanf(line.c_str(), "MemAvailable: %llu", &mem_avail_kb);
                break;
            }
        }
        const double avail_gib = (double)mem_avail_kb / 1048576.0;
        const size_t kv_host_bytes = Qwen4ColdExpertStageLayout::estimate_kv_stream_host_bytes(
            cfg, max_seq_len, max_slots, kv_stream);
        const double kv_host_gib = static_cast<double>(kv_host_bytes) / (1024.0 * 1024.0 * 1024.0);
        const double eff_avail_gib = std::max(0.0, avail_gib - kv_host_gib);
        const double env_ram_gb = Qwen4ColdExpertStageLayout::parse_positive_gb_env(
            std::getenv("WARPGRID_Q4_COLD_RAM_GB"));
        cold_ram_tier = Qwen4ColdExpertStageLayout::resolve_ram_tier_enabled(
            std::getenv("WARPGRID_Q4_COLD_RAM_TIER"), ram_budget_gb, env_ram_gb, eff_avail_gib);
        if (cold_moe_active && cold_ram_tier) {
            fprintf(stderr, "[warpgrid-qwen4-rocm] RAM tier enabled: MemAvailable=%.1f GiB "
                    "(kv_stream_mirror=%.2f GiB, eff=%.1f GiB, ram_budget=%.2f GiB; "
                    "WARPGRID_Q4_COLD_RAM_TIER=0 to disable)\n",
                    avail_gib, kv_host_gib, eff_avail_gib,
                    env_ram_gb > 0.0 ? env_ram_gb : ram_budget_gb);
        }
    }

    lin_kh_loc       = cfg.linear_num_key_heads;
    lin_vh_loc       = cfg.linear_num_value_heads;
    lin_conv_dim_loc = lin_kh_loc * cfg.linear_key_head_dim * 2 + lin_vh_loc * cfg.linear_value_head_dim;
    val_dim_loc      = lin_vh_loc * cfg.linear_value_head_dim;
    q_heads_loc      = cfg.num_attention_heads;
    kv_heads_loc     = cfg.num_key_value_heads;
    q_dim_loc        = q_heads_loc * cfg.head_dim;
    kv_dim_loc       = kv_heads_loc * cfg.head_dim;
    sh_inter_loc     = cfg.shared_expert_intermediate_size;
    e_count_loc      = cfg.num_experts;
    e_start_loc      = 0;

    hipDeviceProp_t prop{};
    Q4_HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    const char* gather = std::getenv("WARPGRID_Q4_KV_GATHER");
    const bool gfx1100 = prop.warpSize == 32 && std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0 &&
        (!prop.gcnArchName[7] || prop.gcnArchName[7] == ':');
    const bool mapped_gfx1100 = max_slots == 1 && prop.canMapHostMemory && gfx1100;
    kv_gather = kv_stream && mapped_gfx1100 &&
        cfg.head_dim == 256 && kv_heads_loc == 2 && cfg.indexer_compress_ratio == 4 &&
        cfg.indexer_budget > 0 && cfg.indexer_budget % 4 == 0 &&
        (!gather || std::atoi(gather) != 0);
    fprintf(stderr, "[warpgrid-qwen4-rocm] Loading %s on %s (%s, wave%d) | layers=%d (%d linear + %d full), E=%d top-%d, hc=%d, max_seq=%d, slots=%d, fast_fp8=%d\n",
            model_dir.c_str(), prop.name, prop.gcnArchName, prop.warpSize,
            cfg.num_hidden_layers, cfg.num_linear_layers(), cfg.num_full_layers(),
            cfg.num_experts, cfg.num_experts_per_tok, cfg.hc_count, max_seq_len, max_slots, (int)fast_fp8);

    Q4_HIP_CHECK(hipStreamCreate(&stream));
    Q4_HIPBLAS_CHECK(hipblasCreate(&hipblas));
    Q4_HIPBLAS_CHECK(hipblasSetStream(hipblas, stream));
    Q4_HIPBLAS_CHECK(hipblasLtCreate(&hipblaslt));
    hipblaslt_ws_bytes = 32ULL * 1024 * 1024;
    d_hipblaslt_ws = gpu_alloc(hipblaslt_ws_bytes);

    st.open(model_dir);

    std::vector<uint8_t> scratch;
    auto load_bf16 = [&](const std::string& name) -> __hip_bfloat16* {
        return reinterpret_cast<__hip_bfloat16*>(st.load_to_gpu(name, scratch));
    };

    auto load_global_scale = [&](const std::string& gs_name) -> float {
        const auto& m_gs = st.info(gs_name);
        int64_t nelem = 1;
        for (int64_t d : m_gs.shape) nelem *= d;
        if (nelem != 1) {
            throw std::runtime_error("NVFP4 global_scale must be scalar (1 element) for " + gs_name);
        }
        if (m_gs.dtype == "F32" && m_gs.nbytes == 4) {
            float val = 1.0f;
            st.read_into(gs_name, &val, sizeof(float));
            return val;
        }
        if (m_gs.dtype == "BF16" && m_gs.nbytes == 2) {
            uint16_t u16 = 0;
            st.read_into(gs_name, &u16, sizeof(uint16_t));
            uint32_t u32 = (uint32_t)u16 << 16;
            float f = 1.0f;
            std::memcpy(&f, &u32, sizeof(float));
            return f;
        }
        if (m_gs.dtype == "F16" && m_gs.nbytes == 2) {
            uint16_t u16 = 0;
            st.read_into(gs_name, &u16, sizeof(uint16_t));
            __half h;
            std::memcpy(&h, &u16, sizeof(h));
            return __half2float(h);
        }
        throw std::runtime_error("Unsupported NVFP4 global_scale dtype/size (" + m_gs.dtype + ", " +
                                 std::to_string(m_gs.nbytes) + "B) for " + gs_name);
    };

    auto validate_nvfp4_sidecars = [&](const std::string& name, int N, int K) {
        if (!st.has(name + "_scale") || !st.has(name + "_scale_2")) {
            throw std::runtime_error("Incomplete NVFP4 checkpoint: U8 weight " + name +
                                     " is missing required _scale or _scale_2 sidecar");
        }
        const auto& m_fp4 = st.info(name);
        const auto& m_sc  = st.info(name + "_scale");
        if (m_sc.dtype != "F8_E4M3" && m_sc.dtype != "U8") {
            throw std::runtime_error("Unsupported NVFP4 _scale dtype (" + m_sc.dtype + ") for " + name);
        }
        if ((K & 15) != 0 ||
            m_fp4.shape.size() != 2 || m_fp4.shape[0] != N || m_fp4.shape[1] != (K / 2) ||
            m_sc.shape.size()  != 2 || m_sc.shape[0]  != N || m_sc.shape[1]  != (K / 16) ||
            m_fp4.nbytes != (size_t)N * (K / 2) ||
            m_sc.nbytes  != (size_t)N * (K / 16)) {
            throw std::runtime_error("Invalid NVFP4 tensor dimensions or byte size for " + name);
        }
    };

    auto load_linear_weight = [&](const std::string& name, int N, int K, __hip_bfloat16*& out_bf16, Qwen4Nvfp4Weight& out_fp4) {
        if (st.has(name) && st.info(name).dtype == "U8") {
            dense_nvfp4_prequant = true;
            validate_nvfp4_sidecars(name, N, K);
            out_fp4.N = N;
            out_fp4.K = K;
            out_fp4.fp4 = reinterpret_cast<uint8_t*>(st.load_to_gpu(name, scratch));
            out_fp4.sc  = reinterpret_cast<uint8_t*>(st.load_to_gpu(name + "_scale", scratch));
            out_fp4.global_scale = load_global_scale(name + "_scale_2");
            out_bf16 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)N * K));
            launch_dequantize_nvfp4_to_bf16(out_fp4.fp4, out_fp4.sc, out_fp4.global_scale, out_bf16, N, K, stream);
        } else {
            if (st.has(name) && st.info(name).dtype != "BF16") {
                throw std::runtime_error("Expected BF16 or U8 NVFP4 weight for " + name + ", got " + st.info(name).dtype);
            }
            out_bf16 = load_bf16(name);
            out_fp4 = quantize_nvfp4(out_bf16, N, K);
        }
    };

    auto load_or_dequant_bf16 = [&](const std::string& name, int N, int K) -> __hip_bfloat16* {
        if (st.has(name) && st.info(name).dtype == "U8") {
            validate_nvfp4_sidecars(name, N, K);
            const auto& m_fp4 = st.info(name);
            const auto& m_sc = st.info(name + "_scale");
            struct GpuBufGuard {
                void* p = nullptr;
                ~GpuBufGuard() { if (p) hipFree(p); }
            };
            GpuBufGuard g_fp4, g_sc;
            Q4_HIP_CHECK(hipMalloc(&g_fp4.p, m_fp4.nbytes));
            Q4_HIP_CHECK(hipMalloc(&g_sc.p, m_sc.nbytes));

            std::vector<uint8_t> h_fp4(m_fp4.nbytes);
            std::vector<uint8_t> h_sc(m_sc.nbytes);
            st.read_into(name, h_fp4.data(), h_fp4.size());
            st.read_into(name + "_scale", h_sc.data(), h_sc.size());

            Q4_HIP_CHECK(hipMemcpy(g_fp4.p, h_fp4.data(), m_fp4.nbytes, hipMemcpyHostToDevice));
            Q4_HIP_CHECK(hipMemcpy(g_sc.p, h_sc.data(), m_sc.nbytes, hipMemcpyHostToDevice));

            float gs = load_global_scale(name + "_scale_2");

            __hip_bfloat16* bf16 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)N * K));
            launch_dequantize_nvfp4_to_bf16(reinterpret_cast<const uint8_t*>(g_fp4.p),
                                           reinterpret_cast<const uint8_t*>(g_sc.p),
                                           gs, bf16, N, K, stream);
            Q4_HIP_CHECK(hipStreamSynchronize(stream));
            return bf16;
        }
        if (st.has(name) && st.info(name).dtype != "BF16") {
            throw std::runtime_error("Expected BF16 or U8 NVFP4 weight for " + name + ", got " + st.info(name).dtype);
        }
        return load_bf16(name);
    };

    embed_w = load_bf16("model.language_model.embed_tokens.weight");
    if (cfg.tie_word_embeddings) {
        lm_head_w = embed_w;
        lm_head_fp4 = quantize_nvfp4(lm_head_w, cfg.vocab_size, cfg.hidden_size);
    } else {
        load_linear_weight("lm_head.weight", cfg.vocab_size, cfg.hidden_size, lm_head_w, lm_head_fp4);
    }
    lm_head_fp8_w = quantize_fp8(lm_head_w, cfg.vocab_size, cfg.hidden_size);

    auto load_hc = [&](const std::string& prefix, bool with_inject) -> Qwen4HCWeights {
        Qwen4HCWeights hc;
        int hc_D_l = cfg.hc_count * cfg.hidden_size;
        hc.hc_norm = load_bf16(prefix + ".hc_norm.weight");
        load_linear_weight(prefix + ".input_mix_weight_down.weight", cfg.hc_lowrank, hc_D_l, hc.input_mix_weight_down, hc.down_fp4);
        load_linear_weight(prefix + ".input_mix_weight_up.weight", hc_D_l, cfg.hc_lowrank, hc.input_mix_weight_up, hc.up_fp4);
        if (qwen4_rocm_supports_chunked_deltanet() && cfg.hc_count == 4 && (cfg.hidden_size % 16) == 0 && (cfg.hc_lowrank % 32) == 0) {
            hc.up_swz_weight = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)hc_D_l * cfg.hc_lowrank));
            launch_qwen4_swizzle_bf16_mfma(hc.input_mix_weight_up, hc.up_swz_weight, hc_D_l, cfg.hc_lowrank, stream);
            if (fast_fp8 && (cfg.hc_lowrank % 128) == 0) {
                Qwen4Fp8Weight uf8 = quantize_fp8(hc.input_mix_weight_up, hc_D_l, cfg.hc_lowrank);
                hc.up_fp8_swz = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)hc_D_l * cfg.hc_lowrank));
                hc.up_fp8_scale = uf8.d_scale;
                launch_qwen4_swizzle_fp8_mfma(uf8.fp8, hc.up_fp8_swz, hc_D_l, cfg.hc_lowrank, stream);
            }
        }
        if (with_inject) {
            hc.block_inject_weight = load_or_dequant_bf16(prefix + ".block_inject_weight.weight", cfg.hc_count, hc_D_l);
            int n_pad = (cfg.hc_lowrank + cfg.hc_count + 15) & ~15;
            size_t down_elems = (size_t)cfg.hc_lowrank * hc_D_l;
            size_t inj_elems  = (size_t)cfg.hc_count * hc_D_l;
            size_t pad_elems  = (size_t)n_pad * hc_D_l;
            hc.down_inj_weight = reinterpret_cast<__hip_bfloat16*>(
                gpu_alloc(sizeof(__hip_bfloat16) * pad_elems));
            Q4_HIP_CHECK(hipMemset(hc.down_inj_weight, 0, sizeof(__hip_bfloat16) * pad_elems));
            Q4_HIP_CHECK(hipMemcpy(hc.down_inj_weight, hc.input_mix_weight_down,
                                   sizeof(__hip_bfloat16) * down_elems, hipMemcpyDeviceToDevice));
            Q4_HIP_CHECK(hipMemcpy(hc.down_inj_weight + down_elems, hc.block_inject_weight,
                                   sizeof(__hip_bfloat16) * inj_elems, hipMemcpyDeviceToDevice));
            if (qwen4_rocm_supports_chunked_deltanet() && (hc_D_l % 512) == 0) {
                hc.down_inj_swz = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * pad_elems));
                launch_qwen4_swizzle_bf16_mfma(hc.down_inj_weight, hc.down_inj_swz, n_pad, hc_D_l, stream);
                if (fast_fp8 && (hc_D_l % 1024) == 0) {
                    Qwen4Fp8Weight df8 = quantize_fp8(hc.down_inj_weight, n_pad, hc_D_l);
                    hc.down_inj_fp8_swz = reinterpret_cast<uint8_t*>(gpu_alloc(pad_elems));
                    hc.down_inj_fp8_scale = df8.d_scale;
                    launch_qwen4_swizzle_fp8_mfma(df8.fp8, hc.down_inj_fp8_swz, n_pad, hc_D_l, stream);
                }
            }
        }
        return hc;
    };

    final_hc = load_hc("model.language_model.hyper_connection_mixer", false);

    int lin_counter = 0;
    int full_counter = 0;
    layers.resize(cfg.num_hidden_layers);

    const int E = cfg.num_experts;
    const int Eloc = e_count_loc;
    const int D = cfg.hidden_size;
    const int inter = cfg.moe_intermediate_size;
    moe_is_fp8 = st.has("model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv");
    const size_t fp8_d_blk = (size_t)((D + 127) / 128);
    const size_t fp8_inter_blk = (size_t)((inter + 127) / 128);
    const size_t gate_w_one = moe_is_fp8 ? ((size_t)inter * (size_t)D) : ((size_t)inter * (D / 2));
    const size_t gate_sc_one = moe_is_fp8 ? (fp8_inter_blk * fp8_d_blk * sizeof(float)) : ((size_t)inter * (D / 16));
    const size_t down_w_one = moe_is_fp8 ? ((size_t)D * (size_t)inter) : ((size_t)D * (inter / 2));
    const size_t down_sc_one = moe_is_fp8 ? (fp8_d_blk * fp8_inter_blk * sizeof(float)) : ((size_t)D * (inter / 16));

    // Cold-MoE: skip the full host staging vectors (~128 MB/layer) entirely.
    std::vector<uint8_t> h_wg, h_wg_sc, h_wu, h_wu_sc, h_wd, h_wd_sc;
    std::vector<float>   h_wg_gs, h_wu_gs, h_wd_gs;
    if (!cold_moe_active) {
        h_wg.assign((size_t)Eloc * gate_w_one, 0);
        h_wg_sc.assign((size_t)Eloc * gate_sc_one, 0);
        h_wg_gs.assign(Eloc, 0.0f);
        h_wu.assign((size_t)Eloc * gate_w_one, 0);
        h_wu_sc.assign((size_t)Eloc * gate_sc_one, 0);
        h_wu_gs.assign(Eloc, 0.0f);
        h_wd.assign((size_t)Eloc * down_w_one, 0);
        h_wd_sc.assign((size_t)Eloc * down_sc_one, 0);
        h_wd_gs.assign(Eloc, 0.0f);
    }

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[l];
        std::string lp = "model.language_model.layers." + std::to_string(l);
        lw.is_linear = cfg.is_linear(l);
        if (lw.is_linear) lw.linear_idx = lin_counter++;
        else lw.full_idx = full_counter++;

        lw.attn_hc = load_hc(lp + ".attn_hyper_connection", true);
        lw.mlp_hc = load_hc(lp + ".mlp_hyper_connection", true);

        int ple_idx = cfg.ple_index_for_layer(l);
        if (ple_idx >= 0) {
            lw.ple.present = true;
            lw.ple.ple_index = ple_idx;
            std::string pp = lp + ".ple";
            lw.ple.conv1d_w = load_bf16(pp + ".conv1d.weight");
            load_linear_weight(pp + ".key_proj.weight", cfg.hc_count * D, cfg.ple_embed_dim, lw.ple.key_proj, lw.ple.key_proj_fp4);
            load_linear_weight(pp + ".value_proj.weight", D, cfg.ple_embed_dim, lw.ple.value_proj, lw.ple.value_proj_fp4);
            lw.ple.norm_conv = load_bf16(pp + ".norm_conv.weight");
            lw.ple.norm_key = load_bf16(pp + ".norm_key.weight");
            lw.ple.norm_query = load_bf16(pp + ".norm_query.weight");

            std::string ep = pp + ".ple_embedding";
            lw.ple.d_layer_multipliers = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".layer_multipliers", scratch));
            lw.ple.d_head_vocab_sizes = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".ngram_heads_vocab_sizes", scratch));
            lw.ple.d_head_offsets = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".ngram_heads_offsets", scratch));

            if (st.has(ep + ".ngram_embedding.weight_scale")) {
                lw.ple.ngram_weight_scale = load_global_scale(ep + ".ngram_embedding.weight_scale");
            }

            // PLE NVMe staging: default ON for qwen4-rocm (19 GiB of shards
            // cannot be resident alongside the rest). Explicit disable via env.
            const char* nvme_ple_env = std::getenv("WARPGRID_Q4_NVME_PLE");
            const bool want_nvme = Qwen4ColdExpertStageLayout::resolve_nvme_ple_enabled(nvme_ple_env, init_free_vram);
            if (want_nvme) {
                // NVMe staging: shards stay on disk; host locates rows per token.
                // Validate geometry before committing (advisor gate).
                lw.ple.shard_names.resize(cfg.split_ngram_parts);
                lw.ple.mapped_shards.resize(cfg.split_ngram_parts);
                for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                    std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                    const auto& m = st.info(sname);
                    if (m.dtype != "F8_E4M3") {
                        throw std::runtime_error("PLE NVMe: unexpected shard dtype " + m.dtype);
                    }
                    if (m.shape.size() != 2 || m.shape[1] != 128) {
                        throw std::runtime_error("PLE NVMe: unexpected shard shape");
                    }
                    if (s == 0) lw.ple.rows_per_shard = m.shape[0];
                    lw.ple.shard_names[s] = sname;
                    // A short last shard still uses read_slice's per-row bounds check.
                    if (m.nbytes / 128u >= (size_t)lw.ple.rows_per_shard)
                        lw.ple.mapped_shards[s] = st.tensor_ptr(sname);
                }
                if (lw.ple.rows_per_shard <= 0) {
                    throw std::runtime_error("PLE NVMe: invalid rows_per_shard");
                }
                // Host copies of the locate inputs (i64 records are tiny).
                lw.ple.h_mult.resize(3);
                st.read_into(ep + ".layer_multipliers", lw.ple.h_mult.data(), sizeof(int64_t) * 3);
                lw.ple.h_head_vs.resize(16);
                st.read_into(ep + ".ngram_heads_vocab_sizes", lw.ple.h_head_vs.data(), sizeof(int64_t) * 16);
                lw.ple.h_head_off.resize(16);
                st.read_into(ep + ".ngram_heads_offsets", lw.ple.h_head_off.data(), sizeof(int64_t) * 16);
                for (int h = 0; h < 16; ++h) {
                    if (lw.ple.h_head_vs[h] <= 0) {
                        throw std::runtime_error("PLE NVMe: non-positive head vocab size");
                    }
                }
                // Staging buffers: device mirror owned by owned_allocs; pinned host buffer
                // enables true async DMA on the 4 MiB per-chunk PLE upload.
                const size_t ple_stage_bytes = (size_t)max_batch_tokens * 16u * 128u;
                lw.ple.h_staged.assign(ple_stage_bytes, 0);
                Q4_HIP_CHECK(hipHostAlloc(reinterpret_cast<void**>(&lw.ple.h_staged_pin),
                                          ple_stage_bytes, hipHostMallocDefault));
                lw.ple.d_staged = reinterpret_cast<uint8_t*>(gpu_alloc(ple_stage_bytes));
                lw.ple.nvme_mode = true;
                ple_nvme_enabled = true;
                fprintf(stderr,
                        "[warpgrid-qwen4-rocm] PLE NVMe staging ENABLED: %d FP8 shards kept on disk "
                        "(saved ~%.2f GiB VRAM, scale=%.6f, staging=%.1f KiB). "
                        "HIP graphs are DISABLED while staging is active (host staging is not replay-safe).\n",
                        cfg.split_ngram_parts,
                        (double)((size_t)cfg.split_ngram_parts * lw.ple.rows_per_shard * 128u) / (1024.0 * 1024.0 * 1024.0),
                        lw.ple.ngram_weight_scale,
                        (double)((size_t)max_batch_tokens * 16u * 128u) / 1024.0);
            } else {
                fprintf(stderr, "[warpgrid-qwen4-rocm] Loading %d FP8 PLE n-gram shards (scale=%.6f)...\n",
                        cfg.split_ngram_parts, lw.ple.ngram_weight_scale);
                lw.ple.h_shard_ptrs.resize(cfg.split_ngram_parts);
                for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                    std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                    if (s == 0) {
                        const auto& m = st.info(sname);
                        lw.ple.rows_per_shard = m.shape[0];
                    }
                    lw.ple.h_shard_ptrs[s] = reinterpret_cast<uint8_t*>(st.load_to_gpu(sname, scratch));
                }
                lw.ple.d_shard_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(sizeof(uint8_t*) * cfg.split_ngram_parts));
                Q4_HIP_CHECK(hipMemcpy(lw.ple.d_shard_ptrs, lw.ple.h_shard_ptrs.data(),
                                       sizeof(uint8_t*) * cfg.split_ngram_parts, hipMemcpyHostToDevice));
            }
        }

        if (lw.is_linear) {
            std::string ap = lp + ".linear_attn";
            lw.lin_A_log = load_bf16(ap + ".A_log");
            lw.lin_dt_bias = load_bf16(ap + ".dt_bias");
            lw.lin_conv1d_w = load_bf16(ap + ".conv1d.weight");
            load_linear_weight(ap + ".in_proj_qkv.weight", lin_conv_dim_loc, D, lw.lin_in_proj_qkv, lw.lin_qkv_fp4);
            load_linear_weight(ap + ".in_proj_z.weight", val_dim_loc, D, lw.lin_in_proj_z, lw.lin_z_fp4);
            lw.lin_in_proj_a = load_bf16(ap + ".in_proj_a.weight");
            lw.lin_in_proj_b = load_bf16(ap + ".in_proj_b.weight");
            lw.lin_norm_w = load_bf16(ap + ".norm.weight");
            load_linear_weight(ap + ".out_proj.weight", D, val_dim_loc, lw.lin_out_proj, lw.lin_out_fp4);
            if ((lin_conv_dim_loc % 8) == 0 && (val_dim_loc % 8) == 0 && (lin_vh_loc % 8) == 0) {
                size_t n_tot = (size_t)lin_conv_dim_loc + val_dim_loc + 2 * lin_vh_loc;
                lw.lin_in_proj_qkvzab = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * n_tot * D));
                size_t off = 0;
                Q4_HIP_CHECK(hipMemcpy(lw.lin_in_proj_qkvzab + off, lw.lin_in_proj_qkv, sizeof(__hip_bfloat16) * (size_t)lin_conv_dim_loc * D, hipMemcpyDeviceToDevice));
                off += (size_t)lin_conv_dim_loc * D;
                Q4_HIP_CHECK(hipMemcpy(lw.lin_in_proj_qkvzab + off, lw.lin_in_proj_z, sizeof(__hip_bfloat16) * (size_t)val_dim_loc * D, hipMemcpyDeviceToDevice));
                off += (size_t)val_dim_loc * D;
                Q4_HIP_CHECK(hipMemcpy(lw.lin_in_proj_qkvzab + off, lw.lin_in_proj_a, sizeof(__hip_bfloat16) * (size_t)lin_vh_loc * D, hipMemcpyDeviceToDevice));
                off += (size_t)lin_vh_loc * D;
                Q4_HIP_CHECK(hipMemcpy(lw.lin_in_proj_qkvzab + off, lw.lin_in_proj_b, sizeof(__hip_bfloat16) * (size_t)lin_vh_loc * D, hipMemcpyDeviceToDevice));
                lw.lin_qkvzab_fp8 = quantize_fp8(lw.lin_in_proj_qkvzab, (int)n_tot, D);
            }
            lw.lin_out_fp8_w = quantize_fp8(lw.lin_out_proj, D, val_dim_loc);
        } else {
            std::string ap = lp + ".self_attn";
            int idx_qk_dim_l = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
            load_linear_weight(ap + ".q_proj.weight", q_dim_loc * 2, D, lw.attn_q_proj, lw.attn_q_fp4);
            load_linear_weight(ap + ".k_proj.weight", kv_dim_loc, D, lw.attn_k_proj, lw.attn_k_fp4);
            load_linear_weight(ap + ".v_proj.weight", kv_dim_loc, D, lw.attn_v_proj, lw.attn_v_fp4);
            load_linear_weight(ap + ".o_proj.weight", D, q_dim_loc, lw.attn_o_proj, lw.attn_o_fp4);
            lw.attn_q_norm = load_bf16(ap + ".q_norm.weight");
            lw.attn_k_norm = load_bf16(ap + ".k_norm.weight");
            load_linear_weight(ap + ".indexer.index_qk_proj.weight", idx_qk_dim_l, D, lw.idx_qk_proj, lw.idx_qk_fp4);
            lw.idx_q_norm = load_bf16(ap + ".indexer.q_layernorm.weight");
            lw.idx_k_norm = load_bf16(ap + ".indexer.k_layernorm.weight");
            if (((q_dim_loc * 2) % 8) == 0 && (kv_dim_loc % 8) == 0 && (idx_qk_dim_l % 8) == 0) {
                size_t n_tot = (size_t)q_dim_loc * 2 + 2 * kv_dim_loc + idx_qk_dim_l;
                lw.attn_qkvi_proj = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * n_tot * D));
                size_t off = 0;
                Q4_HIP_CHECK(hipMemcpy(lw.attn_qkvi_proj + off, lw.attn_q_proj, sizeof(__hip_bfloat16) * (size_t)q_dim_loc * 2 * D, hipMemcpyDeviceToDevice));
                off += (size_t)q_dim_loc * 2 * D;
                Q4_HIP_CHECK(hipMemcpy(lw.attn_qkvi_proj + off, lw.attn_k_proj, sizeof(__hip_bfloat16) * (size_t)kv_dim_loc * D, hipMemcpyDeviceToDevice));
                off += (size_t)kv_dim_loc * D;
                Q4_HIP_CHECK(hipMemcpy(lw.attn_qkvi_proj + off, lw.attn_v_proj, sizeof(__hip_bfloat16) * (size_t)kv_dim_loc * D, hipMemcpyDeviceToDevice));
                off += (size_t)kv_dim_loc * D;
                Q4_HIP_CHECK(hipMemcpy(lw.attn_qkvi_proj + off, lw.idx_qk_proj, sizeof(__hip_bfloat16) * (size_t)idx_qk_dim_l * D, hipMemcpyDeviceToDevice));
                lw.attn_qkvi_fp8 = quantize_fp8(lw.attn_qkvi_proj, (int)n_tot, D);
            }
            lw.attn_o_fp8_w = quantize_fp8(lw.attn_o_proj, D, q_dim_loc);
        }

        std::string mp = lp + ".mlp";
        lw.moe_gate = load_bf16(mp + ".gate.weight");
        load_linear_weight(mp + ".shared_expert.gate_proj.weight", sh_inter_loc, D, lw.shared_gate_proj, lw.shared_gate_fp4);
        load_linear_weight(mp + ".shared_expert.up_proj.weight", sh_inter_loc, D, lw.shared_up_proj, lw.shared_up_fp4);
        load_linear_weight(mp + ".shared_expert.down_proj.weight", D, sh_inter_loc, lw.shared_down_proj, lw.shared_down_fp4);
        lw.shared_expert_gate = load_bf16(mp + ".shared_expert_gate.weight");
        {
            int n_pad = (E + 2 * sh_inter_loc + 1 + 15) & ~15;
            lw.shared_gu_glogit = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)n_pad * D));
            Q4_HIP_CHECK(hipMemset(lw.shared_gu_glogit, 0, sizeof(__hip_bfloat16) * (size_t)n_pad * D));
            size_t off = 0;
            Q4_HIP_CHECK(hipMemcpy(lw.shared_gu_glogit + off, lw.moe_gate, sizeof(__hip_bfloat16) * (size_t)E * D, hipMemcpyDeviceToDevice));
            off += (size_t)E * D;
            Q4_HIP_CHECK(hipMemcpy(lw.shared_gu_glogit + off, lw.shared_gate_proj, sizeof(__hip_bfloat16) * (size_t)sh_inter_loc * D, hipMemcpyDeviceToDevice));
            off += (size_t)sh_inter_loc * D;
            Q4_HIP_CHECK(hipMemcpy(lw.shared_gu_glogit + off, lw.shared_up_proj, sizeof(__hip_bfloat16) * (size_t)sh_inter_loc * D, hipMemcpyDeviceToDevice));
            off += (size_t)sh_inter_loc * D;
            Q4_HIP_CHECK(hipMemcpy(lw.shared_gu_glogit + off, lw.shared_expert_gate, sizeof(__hip_bfloat16) * (size_t)D, hipMemcpyDeviceToDevice));
            lw.shared_gu_glogit_fp8 = quantize_fp8(lw.shared_gu_glogit, n_pad, D);
        }

        lw.moe_is_fp8 = moe_is_fp8;
        const char* moe_sc_suf = lw.moe_is_fp8 ? ".weight_scale_inv" : ".weight_scale";
        if (lw.moe_is_fp8) {
            const std::string ep0 = mp + ".experts." + std::to_string(e_start_loc);
            const auto& mgw = st.info(ep0 + ".gate_proj.weight");
            const auto& mgs = st.info(ep0 + ".gate_proj.weight_scale_inv");
            if (mgw.dtype != "F8_E4M3" || mgs.dtype != "F32" ||
                mgw.nbytes != gate_w_one || mgs.nbytes != gate_sc_one) {
                throw std::runtime_error("Invalid block-FP8 MoE tensor dtype or size at " + ep0);
            }
        }
        if (cold_moe_active) {
            lw.moe_cold = true;
            lw.cold_experts.resize(Eloc);
            lw.cold_layer_base = l * cfg.num_experts;
            for (int el = 0; el < Eloc; ++el) {
                int e = e_start_loc + el;
                std::string ep = mp + ".experts." + std::to_string(e);
                auto& es = lw.cold_experts[static_cast<size_t>(el)];
                es.w_gate    = st.resolve(ep + ".gate_proj.weight");
                es.w_gate_sc = st.resolve(ep + ".gate_proj" + moe_sc_suf);
                if (!lw.moe_is_fp8) es.w_gate_gs = st.resolve(ep + ".gate_proj.weight_scale_2");
                es.w_up      = st.resolve(ep + ".up_proj.weight");
                es.w_up_sc   = st.resolve(ep + ".up_proj" + moe_sc_suf);
                if (!lw.moe_is_fp8) es.w_up_gs   = st.resolve(ep + ".up_proj.weight_scale_2");
                es.w_down    = st.resolve(ep + ".down_proj.weight");
                es.w_down_sc = st.resolve(ep + ".down_proj" + moe_sc_suf);
                if (!lw.moe_is_fp8) es.w_down_gs = st.resolve(ep + ".down_proj.weight_scale_2");
            }
        } else {
        for (int el = 0; el < Eloc; ++el) {
            int e = e_start_loc + el;
            std::string ep = mp + ".experts." + std::to_string(e);
            st.read_into(ep + ".gate_proj.weight", h_wg.data() + (size_t)el * gate_w_one, gate_w_one);
            st.read_into(ep + ".gate_proj" + moe_sc_suf, h_wg_sc.data() + (size_t)el * gate_sc_one, gate_sc_one);
            if (lw.moe_is_fp8) h_wg_gs[el] = 1.0f;
            else st.read_into(ep + ".gate_proj.weight_scale_2", &h_wg_gs[el], sizeof(float));

            st.read_into(ep + ".up_proj.weight", h_wu.data() + (size_t)el * gate_w_one, gate_w_one);
            st.read_into(ep + ".up_proj" + moe_sc_suf, h_wu_sc.data() + (size_t)el * gate_sc_one, gate_sc_one);
            if (lw.moe_is_fp8) h_wu_gs[el] = 1.0f;
            else st.read_into(ep + ".up_proj.weight_scale_2", &h_wu_gs[el], sizeof(float));

            st.read_into(ep + ".down_proj.weight", h_wd.data() + (size_t)el * down_w_one, down_w_one);
            st.read_into(ep + ".down_proj" + moe_sc_suf, h_wd_sc.data() + (size_t)el * down_sc_one, down_sc_one);
            if (lw.moe_is_fp8) h_wd_gs[el] = 1.0f;
            else st.read_into(ep + ".down_proj.weight_scale_2", &h_wd_gs[el], sizeof(float));
        }

        lw.w_gate    = reinterpret_cast<uint8_t*>(gpu_alloc(h_wg.size()));
        lw.w_gate_sc = reinterpret_cast<uint8_t*>(gpu_alloc(h_wg_sc.size()));
        lw.w_gate_gs = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * Eloc));
        lw.w_up      = reinterpret_cast<uint8_t*>(gpu_alloc(h_wu.size()));
        lw.w_up_sc   = reinterpret_cast<uint8_t*>(gpu_alloc(h_wu_sc.size()));
        lw.w_up_gs   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * Eloc));
        lw.w_down    = reinterpret_cast<uint8_t*>(gpu_alloc(h_wd.size()));
        lw.w_down_sc = reinterpret_cast<uint8_t*>(gpu_alloc(h_wd_sc.size()));
        lw.w_down_gs = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * Eloc));

        Q4_HIP_CHECK(hipMemcpy(lw.w_gate,    h_wg.data(),    h_wg.size(),    hipMemcpyHostToDevice));
        Q4_HIP_CHECK(hipMemcpy(lw.w_gate_sc, h_wg_sc.data(), h_wg_sc.size(), hipMemcpyHostToDevice));
        Q4_HIP_CHECK(hipMemcpy(lw.w_gate_gs, h_wg_gs.data(), sizeof(float) * Eloc, hipMemcpyHostToDevice));
        Q4_HIP_CHECK(hipMemcpy(lw.w_up,      h_wu.data(),    h_wu.size(),    hipMemcpyHostToDevice));
        Q4_HIP_CHECK(hipMemcpy(lw.w_up_sc,   h_wu_sc.data(), h_wu_sc.size(), hipMemcpyHostToDevice));
        Q4_HIP_CHECK(hipMemcpy(lw.w_up_gs,   h_wu_gs.data(), sizeof(float) * Eloc, hipMemcpyHostToDevice));
        Q4_HIP_CHECK(hipMemcpy(lw.w_down,    h_wd.data(),    h_wd.size(),    hipMemcpyHostToDevice));
        Q4_HIP_CHECK(hipMemcpy(lw.w_down_sc, h_wd_sc.data(), h_wd_sc.size(), hipMemcpyHostToDevice));
        Q4_HIP_CHECK(hipMemcpy(lw.w_down_gs, h_wd_gs.data(), sizeof(float) * Eloc, hipMemcpyHostToDevice));
        }

        if (!cold_moe_active && !lw.moe_is_fp8 && qwen4_rocm_supports_chunked_deltanet() && (D % 64) == 0 && (inter % 64) == 0) {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && free_b > (40ULL << 30)) {
                lw.w_gu_swz      = reinterpret_cast<uint8_t*>(gpu_alloc(h_wg.size() * 2));
                lw.w_gu_sc_swz   = reinterpret_cast<uint8_t*>(gpu_alloc(h_wg_sc.size() * 2));
                lw.w_down_swz    = reinterpret_cast<uint8_t*>(gpu_alloc(h_wd.size()));
                lw.w_down_sc_swz = reinterpret_cast<uint8_t*>(gpu_alloc(h_wd_sc.size()));
                if (fast_fp8 && (D % 128) == 0 && (inter % 128) == 0) {
                    launch_qwen4_swizzle_nvfp4_gu_k128_mfma(lw.w_gate, lw.w_gate_sc, lw.w_up, lw.w_up_sc,
                                                            lw.w_gu_swz, lw.w_gu_sc_swz, Eloc, inter, D, stream);
                    launch_qwen4_swizzle_nvfp4_dn_k128_mfma(lw.w_down, lw.w_down_sc, lw.w_down_swz, lw.w_down_sc_swz, Eloc, D, inter, stream);
                } else {
                    launch_qwen4_swizzle_nvfp4_gu_mfma(lw.w_gate, lw.w_gate_sc, lw.w_up, lw.w_up_sc,
                                                       lw.w_gu_swz, lw.w_gu_sc_swz, Eloc, inter, D, stream);
                    launch_qwen4_swizzle_nvfp4_mfma(lw.w_down, lw.w_down_sc, lw.w_down_swz, lw.w_down_sc_swz, Eloc, D, inter, stream);
                }
                if (lw.shared_down_proj && (D % 16) == 0 && (sh_inter_loc % 32) == 0) {
                    lw.shared_down_swz = reinterpret_cast<__hip_bfloat16*>(
                        gpu_alloc(sizeof(__hip_bfloat16) * (size_t)D * sh_inter_loc));
                    launch_qwen4_swizzle_bf16_mfma(lw.shared_down_proj, lw.shared_down_swz, D, sh_inter_loc, stream);
                }
            }
        }
    }

    // Cold-MoE pool allocation: shared across all MoE layers, contiguous [S slots].
    // Default 4096 slots (~6.75 GiB): measured 34.4 vs 25.6 tok/s decode at
    // 2048 (evictions 0 vs frequent). Override with WARPGRID_Q4_COLD_POOL or
    // WARPGRID_Q4_COLD_POOL_GB / --vram-budget (clamped against free VRAM minus
    // KV/prefix/scratch reservations and sized via ink::expert_slot_count).
    if (cold_moe_active) {
        cold_stage_layout = Qwen4ColdExpertStageLayout::make(
            gate_w_one, gate_sc_one, down_w_one, down_sc_one);
        const int total_experts = cfg.num_hidden_layers * cfg.num_experts;
        double pool_budget_gb = vram_budget_gb;
        const double env_pool_gb = Qwen4ColdExpertStageLayout::parse_positive_gb_env(
            std::getenv("WARPGRID_Q4_COLD_POOL_GB"));
        if (env_pool_gb > 0.0) pool_budget_gb = env_pool_gb;
        size_t max_pool_bytes = std::numeric_limits<size_t>::max();
        size_t free_vram = 0, total_vram = 0;
        if (hipMemGetInfo(&free_vram, &total_vram) == hipSuccess) {
            int est_dev = 0;
            int est_integrated = 0;
            (void)hipGetDevice(&est_dev);
            (void)hipDeviceGetAttribute(&est_integrated, hipDeviceAttributeIntegrated, est_dev);
            const double est_vram_gib = static_cast<double>(total_vram) / (1024.0 * 1024.0 * 1024.0);
            const double est_hc_ram = resolve_hicache_ram_gb_from_env(hicache_ram_gb);
            int est_pc_env = (cache.prefix_gb <= 0.0) ? 0 : -1;
            if (const char* pc = std::getenv("WARPGRID_Q4_PREFIX_CACHE"); pc && cache.prefix_gb > 0.0) {
                est_pc_env = (std::atoi(pc) != 0) ? 1 : 0;
            }
            const bool host_hicache_planned = (est_integrated == 0) && (est_pc_env != 0) &&
                ((est_hc_ram > 0.0) || (est_hc_ram < 0.0 && est_vram_gib <= 16.5 && est_pc_env != 1));
            const double est_vram_prefix_gb = (cache.stream || host_hicache_planned) ? 0.0 : cache.prefix_gb;
            const size_t reserve_bytes = Qwen4ColdExpertStageLayout::estimate_post_pool_vram_reserve(
                cfg, max_seq_len, max_slots, max_batch_tokens, kv_stream, est_vram_prefix_gb);
            max_pool_bytes = Qwen4ColdExpertStageLayout::clamp_vram_budget_bytes(
                pool_budget_gb, free_vram, reserve_bytes);
        }
        cold_pool_slots = Qwen4ColdExpertStageLayout::plan_pool_slots(
            cold_pool_slots, pool_budget_gb, cold_stage_layout.raw_bytes,
            total_experts, 4096, cfg.num_experts, max_pool_bytes);
        const size_t S = static_cast<size_t>(cold_pool_slots);
        cold_lru.init(cold_pool_slots, cfg.num_experts);
        pool_w_gate    = reinterpret_cast<uint8_t*>(gpu_alloc(S * gate_w_one));
        pool_w_gate_sc = reinterpret_cast<uint8_t*>(gpu_alloc(S * gate_sc_one));
        pool_w_gate_gs = reinterpret_cast<float*>(gpu_alloc(S * sizeof(float)));
        pool_w_up      = reinterpret_cast<uint8_t*>(gpu_alloc(S * gate_w_one));
        pool_w_up_sc   = reinterpret_cast<uint8_t*>(gpu_alloc(S * gate_sc_one));
        pool_w_up_gs   = reinterpret_cast<float*>(gpu_alloc(S * sizeof(float)));
        pool_w_down    = reinterpret_cast<uint8_t*>(gpu_alloc(S * down_w_one));
        pool_w_down_sc = reinterpret_cast<uint8_t*>(gpu_alloc(S * down_sc_one));
        pool_w_down_gs = reinterpret_cast<float*>(gpu_alloc(S * sizeof(float)));
        // 32-slot pinned async DMA ring coordinated through ink::ExpertReadQueue<kColdPinRing>.
        cold_expert_stage_bytes = cold_stage_layout.aligned_bytes;
        Q4_HIP_CHECK(hipHostAlloc(reinterpret_cast<void**>(&h_cold_pin_ring),
                                  (size_t)kColdPinRing * cold_expert_stage_bytes,
                                  hipHostMallocDefault));
        Q4_HIP_CHECK(hipStreamCreateWithFlags(&cold_h2d_stream, hipStreamNonBlocking));
        Q4_HIP_CHECK(hipEventCreateWithFlags(&cold_h2d_done, hipEventDisableTiming));
        for (int i = 0; i < kColdPinRing; ++i) {
            Q4_HIP_CHECK(hipEventCreateWithFlags(&cold_pin_ev[i], hipEventDisableTiming));
        }
        cold_dma_ring.init(Qwen4ColdDmaRing<kColdPinRing>::kDefaultIoThreads);
        cold_nvme_bytes_read = 0;
        cold_ram_misses = 0;
        // L2 host tier: full direct-mapped by default when enabled, or bounded
        // RAM LRU when --ram-budget / WARPGRID_Q4_COLD_RAM_GB is specified.
        if (cold_ram_tier) {
            double eff_ram_gb = ram_budget_gb;
            const double env_ram_gb = Qwen4ColdExpertStageLayout::parse_positive_gb_env(
                std::getenv("WARPGRID_Q4_COLD_RAM_GB"));
            if (env_ram_gb > 0.0) eff_ram_gb = env_ram_gb;
            const int ram_slots = Qwen4ColdExpertStageLayout::plan_ram_tier_slots(
                true, eff_ram_gb, cold_stage_layout.raw_bytes, total_experts);
            const char* gather_env = std::getenv("WARPGRID_Q4_EXPERT_GATHER");
            const size_t bytes = static_cast<size_t>(total_experts) * cold_stage_layout.aligned_bytes;
            if (gather_env && std::atoi(gather_env) != 0 && ram_slots == total_experts &&
                (eff_ram_gb <= 0 || bytes <= eff_ram_gb * 1073741824.0) &&
                max_slots == 1 && prop.canMapHostMemory && prop.warpSize == 32 &&
                std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0 &&
                (!prop.gcnArchName[7] || prop.gcnArchName[7] == ':') &&
                cfg.num_experts_per_tok <= Qwen4ExpertBatch::capacity &&
                gate_w_one == down_w_one && gate_sc_one == down_sc_one &&
                (gate_w_one | gate_sc_one) % 16 == 0) {
                void* host = nullptr;
                void* device = nullptr;
                hipError_t status = hipHostMalloc(&host, bytes, hipHostMallocMapped);
                if (status == hipSuccess) status = hipHostGetDevicePointer(&device, host, 0);
                if (status == hipSuccess) {
                    h_cold_ram = static_cast<uint8_t*>(host);
                    d_cold_ram = static_cast<const uint8_t*>(device);
                } else {
                    if (host) (void)hipHostFree(host);
                    fprintf(stderr, "[warpgrid-qwen4-rocm] Expert mapping failed (%s), using pageable RAM\n",
                            hipGetErrorString(status));
                    (void)hipGetLastError();
                }
            }
            expert_gather = d_cold_ram != nullptr;
            cold_ram.init(cold_stage_layout, total_experts, ram_slots, h_cold_ram);
            if (cold_ram.active()) {
                const double ram_gib = static_cast<double>(cold_ram.total_bytes())
                                     / (1024.0 * 1024.0 * 1024.0);
                fprintf(stderr,
                        "[warpgrid-qwen4-rocm] Cold-MoE RAM tier ENABLED: %d/%d experts in RAM "
                        "(%.2f GiB, %s); VRAM misses stage from RAM instead of disk pread.\n",
                        cold_ram.num_slots(), total_experts, ram_gib,
                        expert_gather ? "mapped expert gather" :
                        cold_ram.direct_mapped() ? "direct" : "bounded-LRU");
            }
        } else {
            cold_ram.reset();
        }
        h_topk.assign((size_t)max_batch_tokens * cfg.num_experts_per_tok, 0);
        d_topk_pool_ids = reinterpret_cast<int32_t*>(
            gpu_alloc(sizeof(int32_t) * (size_t)max_batch_tokens * cfg.num_experts_per_tok));
        // Reusable staging buffers (sized once; stage_cold_moe reuses capacity).
        cold_seen.assign(cfg.num_experts, 0);
        cold_unique.reserve(cfg.num_experts);
        cold_e_to_slot.assign(cfg.num_experts, -1);
        cold_pool_ids.assign((size_t)max_batch_tokens * cfg.num_experts_per_tok, 0);
        const size_t route_bytes = cold_pool_ids.size() * sizeof(int32_t);
        const char* map_route = std::getenv("WARPGRID_Q4_MAPPED_ROUTER");
        if (mapped_gfx1100 && cfg.num_experts_per_tok == 8 && (!map_route || std::atoi(map_route))) {
            void* host = nullptr;
            void* device = nullptr;
            hipError_t status = hipHostMalloc(&host, route_bytes, hipHostMallocMapped);
            if (status == hipSuccess) status = hipHostGetDevicePointer(&device, host, 0);
            if (status == hipSuccess) {
                d_h_pool_ids_pinned = static_cast<int32_t*>(host);
                d_mapped_route = static_cast<int32_t*>(device);
            } else {
                if (host) (void)hipHostFree(host);
                fprintf(stderr, "[warpgrid-qwen4-rocm] Router mapping failed (%s), using copies\n",
                        hipGetErrorString(status));
                (void)hipGetLastError();
            }
        }
        if (!d_h_pool_ids_pinned)
            Q4_HIP_CHECK(hipHostAlloc(reinterpret_cast<void**>(&d_h_pool_ids_pinned),
                                      route_bytes, hipHostMallocDefault));
        fprintf(stderr,
                "[warpgrid-qwen4-rocm] Cold-MoE ENABLED: %d pool slots (%.2f GiB), "
                "routed experts stream via shared expert_offload.hpp + %d-slot pinned DMA ring, mapped router=%d.\n",
                cold_pool_slots,
                (double)(S * cold_stage_layout.raw_bytes) / (1024.0 * 1024.0 * 1024.0),
                kColdPinRing, int(d_mapped_route != nullptr));
    }

    int n_lin = cfg.num_linear_layers();
    int n_full = cfg.num_full_layers();
    int max_groups = max_seq_len / cfg.indexer_compress_ratio + 2;
    int lin_conv_dim = lin_conv_dim_loc;
    int hc_D = cfg.hc_count * D;
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;

    slots.resize(max_slots);
    slot_block_table.assign(max_slots, {});
    slot_prefilled_pos.assign(max_slots, 0);
    slot_saved_blocks.assign(max_slots, 0);
    decode_graphs.assign(max_slots, nullptr);
    decode_graph_warmed.assign(max_slots, false);
    decode_graph_ready.assign(max_slots, false);
    verify_graphs.assign(max_slots, std::vector<hipGraphExec_t>(9, nullptr));
    verify_graph_warmed.assign(max_slots, std::vector<bool>(9, false));
    batch_decode_graphs.assign(max_slots + 1, nullptr);
    batch_decode_graph_warmed.assign(max_slots + 1, false);
    last_batch_decode_slots.clear();

    for (int s = 0; s < max_slots; ++s) {
        auto& sl = slots[s];
        sl.lin_conv_state.resize(n_lin);
        sl.lin_ssm_state.resize(n_lin);
        for (int i = 0; i < n_lin; ++i) {
            sl.lin_conv_state[i] = reinterpret_cast<__hip_bfloat16*>(
                gpu_alloc(sizeof(__hip_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim));
            sl.lin_ssm_state[i] = reinterpret_cast<float*>(
                gpu_alloc(sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim));
        }
        sl.k_cache.resize(n_full, nullptr);
        sl.v_cache.resize(n_full, nullptr);
        sl.k_cache_fp8.resize(n_full, nullptr);
        sl.v_cache_fp8.resize(n_full, nullptr);
        sl.k_scale.resize(n_full, nullptr);
        sl.v_scale.resize(n_full, nullptr);
        sl.idx_k_tail.resize(n_full);
        sl.idx_comp_k.resize(n_full);
        if (kv_stream && kv_dtype == KvDtype::FP8) {
            fprintf(stderr, "[warpgrid-qwen4-rocm] kv_stream active; falling back from FP8 KV to BF16 KV\n");
            kv_dtype = KvDtype::BF16;
        }
        if (!ssd_cache_dir.empty() && kv_dtype == KvDtype::FP8) {
            fprintf(stderr, "[warpgrid-qwen4-rocm] --ssd-cache active; falling back from FP8 KV to BF16 KV\n");
            kv_dtype = KvDtype::BF16;
        }
        if (kv_stream) { sl.k_mirror.assign(n_full, nullptr); sl.v_mirror.assign(n_full, nullptr); }
        if (kv_gather) sl.mapped_kv.resize(n_full);
        for (int i = 0; i < n_full; ++i) {
            size_t kv_bytes = sizeof(__hip_bfloat16) * (size_t)max_seq_len * kv_heads_loc * cfg.head_dim;
            if (kv_stream) {
                sl.k_cache[i] = nullptr;
                sl.v_cache[i] = nullptr;
                const unsigned flags = kv_gather ? hipHostMallocMapped : hipHostMallocDefault;
                Q4_HIP_CHECK(hipHostMalloc((void**)&sl.k_mirror[i], kv_bytes, flags));
                Q4_HIP_CHECK(hipHostMalloc((void**)&sl.v_mirror[i], kv_bytes, flags));
                if (kv_gather) {
                    void *k = nullptr, *v = nullptr;
                    Q4_HIP_CHECK(hipHostGetDevicePointer(&k, sl.k_mirror[i], 0));
                    Q4_HIP_CHECK(hipHostGetDevicePointer(&v, sl.v_mirror[i], 0));
                    sl.mapped_kv[i] = {static_cast<const __hip_bfloat16*>(k), static_cast<const __hip_bfloat16*>(v)};
                }
            } else if (kv_dtype == KvDtype::FP8) {
                size_t kv_fp8_bytes = (size_t)max_seq_len * kv_heads_loc * cfg.head_dim;
                size_t kv_sc_bytes = sizeof(float) * (size_t)max_seq_len * kv_heads_loc;
                sl.k_cache_fp8[i] = reinterpret_cast<uint8_t*>(gpu_alloc(kv_fp8_bytes));
                sl.v_cache_fp8[i] = reinterpret_cast<uint8_t*>(gpu_alloc(kv_fp8_bytes));
                sl.k_scale[i] = reinterpret_cast<float*>(gpu_alloc(kv_sc_bytes));
                sl.v_scale[i] = reinterpret_cast<float*>(gpu_alloc(kv_sc_bytes));
            } else {
                sl.k_cache[i] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(kv_bytes));
                sl.v_cache[i] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(kv_bytes));
            }
            sl.idx_k_tail[i] = reinterpret_cast<__hip_bfloat16*>(
                gpu_alloc(sizeof(__hip_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim));
            sl.idx_comp_k[i] = reinterpret_cast<__hip_bfloat16*>(
                gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_groups * cfg.indexer_head_dim));
        }
        sl.ple_tok_hist = reinterpret_cast<int64_t*>(gpu_alloc(sizeof(int64_t) * (cfg.ngram_size - 1)));
        sl.ple_conv_state = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * ple_conv_state_len * hc_D));
        reset_cache(s);
    }

    size_t T = (size_t)max_batch_tokens;
    d_tokens       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T));
    d_pos          = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_argmax       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_embed        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * D));
    d_hyper        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * hc_D));
    d_hyper_alt    = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * hc_D));
    d_hyper_norm   = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * hc_D));
    int hc_down_inj_pad = (cfg.hc_lowrank + cfg.hc_count + 15) & ~15;
    d_hc_down      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * cfg.hc_lowrank));
    d_hc_down_inj  = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * hc_down_inj_pad));
    d_hc_down_part = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * 8 * T * hc_down_inj_pad));
    if (fast_fp8 && qwen4_rocm_supports_chunked_deltanet()) {
        d_act_fp8 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)T * 8192));
        d_fp8_one = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
        float one_v = 1.0f;
        Q4_HIP_CHECK(hipMemcpy(d_fp8_one, &one_v, sizeof(float), hipMemcpyHostToDevice));
    }
    d_hc_up        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * hc_D));
    d_hc_inj       = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * cfg.hc_count));
    d_hc_inj_alt   = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * cfg.hc_count));
    d_mixed        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * D));
    d_sub_out      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * D));
    if (kv_stream) {
        // Shared per-layer VRAM stage: holds one full-layer's [0..pos] KV at absolute
        // positions (same layout as a k_cache[i]); reused across all full layers.
        size_t stage_bytes = sizeof(__hip_bfloat16) * (size_t)max_seq_len * kv_heads_loc * cfg.head_dim;
        d_k_stage = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(stage_bytes));
        d_v_stage = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(stage_bytes));
        const char* prefetch = std::getenv("WARPGRID_Q4_KV_PREFETCH");
        if (!prefetch || std::atoi(prefetch) != 0) {
            Q4_HIP_CHECK(hipStreamCreateWithFlags(&kv_copy_stream, hipStreamNonBlocking));
            Q4_HIP_CHECK(hipEventCreateWithFlags(&kv_stage_free, hipEventDisableTiming));
            Q4_HIP_CHECK(hipEventCreateWithFlags(&kv_stage_ready, hipEventDisableTiming));
        }
        fprintf(stderr, "[warpgrid-qwen4-rocm] KV stream: %.2f GiB host, %.2f GiB VRAM stage, "
                "prefetch=%d\n",
                2.0 * stage_bytes * n_full * max_slots / 1073741824.0,
                2.0 * stage_bytes / 1073741824.0, int(kv_copy_stream != nullptr));
        fprintf(stderr, "[warpgrid-qwen4-rocm] KV decode gather=%d\n", int(kv_gather));
    }

    d_ple_emb      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * cfg.ple_embed_dim));
    d_ple_key      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * hc_D));
    d_ple_val      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * D));
    d_ple_qnorm    = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * hc_D));
    d_ple_gv       = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * hc_D));
    d_ple_gv_norm  = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * hc_D));

    d_lin_qkv      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * lin_conv_dim));
    d_lin_qkvzab   = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * (lin_conv_dim + val_dim_loc + 2 * lin_vh_loc)));
    d_lin_qkv_conv = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * lin_conv_dim));
    d_lin_z        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * val_dim_loc));
    d_lin_a        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * lin_vh_loc));
    d_lin_b        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * lin_vh_loc));
    d_lin_out      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * val_dim_loc));

    {
        size_t max_chunks = std::max<size_t>(1, (T + 63) / 64);
        size_t dn_HB = (size_t)lin_vh_loc * max_chunks;
        size_t dn_T_pad = max_chunks * 64;
        size_t dn_elems = (size_t)lin_vh_loc * dn_T_pad * cfg.linear_value_head_dim;
        d_dn_Q      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * dn_elems));
        d_dn_K      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * dn_elems));
        d_dn_Qs     = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * dn_elems));
        d_dn_Ks     = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * dn_elems));
        d_dn_Kbg    = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * dn_elems));
        d_dn_Vb     = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * dn_elems));
        d_dn_G      = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * dn_HB * 64));
        d_dn_Glast  = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * dn_HB));
        d_dn_beta   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * dn_HB * 64));
        d_dn_A      = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * dn_HB * 64 * 64));
        d_dn_M      = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * dn_HB * 64 * 64));
        d_dn_Twy    = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * dn_HB * 64 * 64));
        d_dn_M_bf16 = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * dn_HB * 64 * 64));
    }

    int q_dim = q_dim_loc;
    int kv_dim = kv_dim_loc;
    int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    int idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
    int grp_budget = std::min(max_groups, cfg.indexer_budget / cfg.indexer_compress_ratio);

    d_attn_qproj   = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * q_dim * 2));
    d_attn_qkvi    = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * (q_dim * 2 + 2 * kv_dim + idx_qk_dim)));
    d_attn_q       = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * q_dim));
    d_attn_gate    = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * q_dim));
    d_attn_k       = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * kv_dim));
    d_attn_v       = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * kv_dim));
    d_attn_out     = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * q_dim));
    d_idx_qk       = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * idx_qk_dim));
    d_idx_q        = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * idx_q_dim));
    d_qsa_scores   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * T * max_groups));
    d_qsa_sel      = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * grp_budget));
    attn_split_cap_ts = std::max(8 * 32, max_slots * 32);
    d_attn_split   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)attn_split_cap_ts * q_heads_loc * 258));

    d_router_logits   = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * E));
    d_topk_ids        = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    d_topk_weights    = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * T * cfg.num_experts_per_tok));
    // Cold-MoE prefill routes through the grouped path keyed by POOL SLOT, so the
    // per-group arrays must cover cold_pool_slots (>> E), not just E experts.
    int moe_groups = cold_moe_active ? std::max(E, cold_pool_slots) : E;
    d_moe_exp_counts  = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * moe_groups));
    d_moe_exp_offsets = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (moe_groups + 1)));
    d_moe_exp_cursors = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * moe_groups));
    d_moe_sorted_tk   = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    d_moe_tk_to_sorted= reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    size_t max_moe_tiles = ((size_t)T * cfg.num_experts_per_tok + 3) / 4 + moe_groups;
    d_moe_tile_buf    = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (1 + 3 * max_moe_tiles)));
    d_moe_x_sorted    = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * cfg.num_experts_per_tok * D));
    d_moe_down_sorted = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * cfg.num_experts_per_tok * D));
    max_batch_logits  = std::max(8, max_slots * 8);
    d_verify_argmax   = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_batch_logits));
    d_moe_act         = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * cfg.num_experts_per_tok * inter));
    d_shared_gate     = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * sh_inter_loc));
    d_shared_up       = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * sh_inter_loc));
    d_shared_out      = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T * D));
    d_shared_glogit   = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * T));

    d_logits          = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)max_batch_logits * (size_t)cfg.vocab_size));
    d_logits_f32      = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)max_batch_logits * (size_t)cfg.vocab_size));

    d_batch_pos            = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_slots));
    d_batch_ple_hist_ptrs  = reinterpret_cast<int64_t**>(gpu_alloc(sizeof(int64_t*) * max_slots));
    d_batch_ple_conv_ptrs  = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(sizeof(__hip_bfloat16*) * max_slots));
    d_batch_conv_ptrs      = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(sizeof(__hip_bfloat16*) * n_lin * max_slots));
    d_batch_conv_snap_ptrs = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(sizeof(__hip_bfloat16*) * n_lin * max_slots));
    d_batch_ssm_ptrs       = reinterpret_cast<float**>(gpu_alloc(sizeof(float*) * n_lin * max_slots));
    d_batch_ssm_snap_ptrs  = reinterpret_cast<float**>(gpu_alloc(sizeof(float*) * n_lin * max_slots));
    d_batch_k_ptrs         = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(sizeof(__hip_bfloat16*) * n_full * max_slots));
    d_batch_v_ptrs         = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(sizeof(__hip_bfloat16*) * n_full * max_slots));
    d_batch_k_fp8_ptrs     = reinterpret_cast<uint8_t**>(gpu_alloc(sizeof(uint8_t*) * n_full * max_slots));
    d_batch_v_fp8_ptrs     = reinterpret_cast<uint8_t**>(gpu_alloc(sizeof(uint8_t*) * n_full * max_slots));
    d_batch_ks_ptrs        = reinterpret_cast<float**>(gpu_alloc(sizeof(float*) * n_full * max_slots));
    d_batch_vs_ptrs        = reinterpret_cast<float**>(gpu_alloc(sizeof(float*) * n_full * max_slots));
    d_batch_qsa_tail_ptrs  = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(sizeof(__hip_bfloat16*) * n_full * max_slots));
    d_batch_qsa_comp_ptrs  = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(sizeof(__hip_bfloat16*) * n_full * max_slots));
    d_batch_qsa_snap_ptrs  = reinterpret_cast<__hip_bfloat16**>(gpu_alloc(sizeof(__hip_bfloat16*) * n_full * max_slots));
    h_batch_ple_hist_ptrs.assign((size_t)max_slots, nullptr);
    h_batch_ple_conv_ptrs.assign((size_t)max_slots, nullptr);
    h_batch_conv_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_conv_snap_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_ssm_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_ssm_snap_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_k_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_v_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_k_fp8_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_v_fp8_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_ks_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_vs_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_qsa_tail_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_qsa_comp_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_qsa_snap_ptrs.assign((size_t)n_full * max_slots, nullptr);

    d_sampled_summaries = reinterpret_cast<SampledRowSummary*>(gpu_alloc(sizeof(SampledRowSummary) * kSampledVerifyMaxRows));
    d_sampled_cands     = reinterpret_cast<SampledCand*>(gpu_alloc(sizeof(SampledCand) * kSampledVerifyMaxRows * kSampledVerifyMaxCand));
    d_dry_entries       = reinterpret_cast<SparseDryEntry*>(gpu_alloc(sizeof(SparseDryEntry) * kMaxGpuDryTotal));
    d_dry_offsets       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (kSampledVerifyMaxRows + 1)));
    Q4_HIP_CHECK(hipHostMalloc(&h_sampled_sums_pin, sizeof(SampledRowSummary) * kSampledVerifyMaxRows));
    Q4_HIP_CHECK(hipHostMalloc(&h_sampled_cands_pin, sizeof(SampledCand) * kSampledVerifyMaxRows * kSampledVerifyMaxCand));

    if (const char* tm = std::getenv("WARPGRID_Q4_TAP_MODE")) tap_mode = std::atoi(tm);
    if (const char* bs = std::getenv("WARPGRID_Q4_BATCH_SPEC")) batch_spec_enabled = (std::atoi(bs) != 0);

    if (spec_ngram) {
        ngram_drafters.resize(static_cast<size_t>(max_slots));
        slot_last_draft_ngram.assign(static_cast<size_t>(max_slots), false);
        for (auto& nd : ngram_drafters) {
            nd.set_vocab_size(cfg.vocab_size);
        }
    }
    if (!dflash2_dir.empty() || spec_ngram) {
        if (!dflash2_dir.empty()) {
            std::string tok_path = model_dir + "/tokenizer-compat/tokenizer.json";
            if (!std::filesystem::exists(tok_path)) tok_path = model_dir + "/tokenizer.json";
            df2.load(dflash2_dir, embed_w, lm_head_w, cfg.vocab_size, hipblas, stream,
                     max_batch_tokens, max_slots, tok_path, fast_fp8);
            df2.use_hip_graph = use_cuda_graph;
            int n_taps = (int)df2.target_layer_ids.size();
            d_aux_taps = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * (size_t)n_taps * T * D));
            int max_k = std::min(7, std::max(1, df2.block_size - 1));
            if (draft_k <= 0) draft_k = std::min(rocm_is_wave64() ? 5 : 3, max_k);
            if (draft_k > max_k) {
                fprintf(stderr, "[warpgrid-qwen4-rocm] Clamping draft_k %d -> %d (block_size=%d)\n",
                        draft_k, max_k, df2.block_size);
                draft_k = max_k;
            }
        } else {
            if (draft_k <= 0) draft_k = 5;
            draft_k = std::clamp(draft_k, 1, 7);
        }
        size_t ssm_one = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        size_t conv_one = sizeof(__hip_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
        size_t qsa_tail_one = sizeof(__hip_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        int snap_slots = batch_spec_enabled ? max_slots : 1;
        for (int s = 0; s < snap_slots; ++s) {
            auto& sl = slots[s];
            sl.verify_ssm_snaps.resize(n_lin);
            sl.verify_lin_qkv_conv.resize(n_lin);
            sl.verify_lin_a.resize(n_lin);
            sl.verify_lin_b.resize(n_lin);
            sl.verify_conv_snaps.resize(n_lin);
            for (int i = 0; i < n_lin; ++i) {
                sl.verify_ssm_snaps[i] = reinterpret_cast<float*>(gpu_alloc(ssm_one));
                sl.verify_lin_qkv_conv[i] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * 8 * lin_conv_dim));
                sl.verify_lin_a[i] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * 8 * lin_vh_loc));
                sl.verify_lin_b[i] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(sizeof(__hip_bfloat16) * 8 * lin_vh_loc));
                sl.verify_conv_snaps[i] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(conv_one * 8));
            }
            sl.verify_qsa_tail_snaps.resize(n_full);
            for (int i = 0; i < n_full; ++i) {
                sl.verify_qsa_tail_snaps[i] = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(qsa_tail_one * 7));
            }
            sl.verify_ple_conv_snaps = reinterpret_cast<__hip_bfloat16*>(
                gpu_alloc(sizeof(__hip_bfloat16) * 8 * ple_conv_state_len * hc_D));
        }
    } else if (draft_k > 0) {
        fprintf(stderr, "[warpgrid-qwen4-rocm] Ignoring --draft-k %d because neither --dflash2 nor --spec-ngram was provided\n", draft_k);
        draft_k = 0;
    }

    {
        size_t blk_kv_elems = (size_t)kKvBlockSize * kv_heads_loc * cfg.head_dim;
        size_t blk_sc_elems = (size_t)kKvBlockSize * kv_heads_loc;
        size_t blk_idx_elems = (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * cfg.indexer_head_dim;
        size_t bytes_per_block = (kv_dtype == KvDtype::FP8)
            ? (size_t)n_full * (2 * blk_kv_elems + 2 * blk_sc_elems * sizeof(float) + blk_idx_elems * sizeof(__hip_bfloat16))
            : (size_t)n_full * (2 * blk_kv_elems + blk_idx_elems) * sizeof(__hip_bfloat16);
        size_t conv_bytes = sizeof(__hip_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
        size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        size_t tail_bytes = sizeof(__hip_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        size_t ple_hist_bytes = sizeof(int64_t) * (cfg.ngram_size - 1);
        size_t ple_conv_bytes = sizeof(__hip_bfloat16) * ple_conv_state_len * hc_D;
        size_t df2_layer_bytes = df2.loaded
            ? (sizeof(__hip_bfloat16) * (size_t)df2.kv_cap * df2.num_kv_heads * df2.head_dim)
            : 0;
        size_t bytes_per_snapshot =
            (size_t)n_lin * (conv_bytes + ssm_bytes) +
            (size_t)n_full * tail_bytes +
            ple_hist_bytes + ple_conv_bytes +
            (df2.loaded ? (size_t)df2.num_layers * 2u * df2_layer_bytes : 0u);

        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        int hip_dev = 0;
        int hip_integrated = 0;
        (void)hipGetDevice(&hip_dev);
        (void)hipDeviceGetAttribute(&hip_integrated, hipDeviceAttributeIntegrated, hip_dev);
        size_t hc_free = 0, hc_total = 0;
        (void)hipMemGetInfo(&hc_free, &hc_total);
        const double vram_total_gib = static_cast<double>(hc_total) / kGiB;
        const double eff_hicache_ram_gb = resolve_hicache_ram_gb_from_env(hicache_ram_gb);
        const double hicache_headroom_gb = resolve_hicache_headroom_gb_from_env();
        bool mem_ok = false;
        const double host_avail_gib = read_host_mem_available_gib(&mem_ok);

        HiCacheBudgetRequest hc_req{};
        hc_req.low_mem = (vram_total_gib <= 16.5);
        hc_req.unified_memory = (hip_integrated != 0);
        hc_req.vram_total_gib = vram_total_gib;
        hc_req.host_mem_avail_gib = host_avail_gib;
        hc_req.host_mem_known = mem_ok;
        // Streamed K/V can only snapshot to a host pool. An explicit
        // HiCache RAM budget takes precedence over the Qwen4 prefix cap.
        hc_req.requested_ram_gb = kv_stream && eff_hicache_ram_gb < 0.0
            ? cache.prefix_gb : eff_hicache_ram_gb;
        hc_req.os_headroom_gb = hicache_headroom_gb;
        hc_req.max_slots = max_slots;
        hc_req.max_seq_len = max_seq_len;
        hc_req.bytes_per_block = bytes_per_block;
        hc_req.bytes_per_snapshot = bytes_per_snapshot;
        int prefix_cache_env = (cache.prefix_gb <= 0.0 || !prefix_cache_enabled) ? 0 : -1;
        if (const char* pc = std::getenv("WARPGRID_Q4_PREFIX_CACHE"); pc && cache.prefix_gb > 0.0 && prefix_cache_enabled) {
            prefix_cache_env = (std::atoi(pc) != 0) ? 1 : 0;
        }
        if (kv_stream && cache.prefix_gb > 0.0 &&
            (hc_req.unified_memory || hc_req.requested_ram_gb == 0.0)) {
            fprintf(stderr, "[warpgrid-qwen4-rocm] Streamed prefix cache requires discrete host RAM and a positive budget\n");
            prefix_cache_env = 0;
        }
        hc_req.prefix_cache_env = prefix_cache_env;
        if (cache.prefix_gb > 0.0) {
            hc_req.prefix_gb_env_set = true;
            hc_req.prefix_gb_env = cache.prefix_gb;
        }
        HiCachePlan hc_plan = compute_hicache_plan(hc_req);
        if (hip_integrated != 0 && eff_hicache_ram_gb > 0.0) {
            fprintf(stderr, "[warpgrid-qwen4-rocm] HiCache Tier-2 Host RAM bypassed on UMA APU (zero-copy unified memory)\n");
        }
        if (hc_plan.enabled && !hc_plan.host_backed) {
            const double one_snap_gib = static_cast<double>(bytes_per_snapshot) / kGiB;
            if (const char* env_sn = std::getenv("WARPGRID_Q4_SNAPSHOTS")) {
                hc_plan.num_snapshots = std::max(0, std::atoi(env_sn));
            } else {
                const double free_after_pool_gib = std::max(0.0, static_cast<double>(hc_free) / kGiB - hc_plan.kv_pool_gib);
                hc_plan.num_snapshots = compute_budgeted_num_snapshots(
                    free_after_pool_gib * 0.75, one_snap_gib, 4, 128, 0.25);
            }
            if (hc_plan.num_snapshots <= 0) {
                hc_plan.enabled = false;
                hc_plan.num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
                hc_plan.kv_pool_gib = 0.0;
                hc_plan.snap_pool_gib = 0.0;
            } else {
                hc_plan.snap_pool_gib = static_cast<double>(hc_plan.num_snapshots) * one_snap_gib;
            }
        }
        hicache_host_backed = hc_plan.host_backed;
        hicache_host_pinned = hc_plan.host_backed;
        num_kv_blocks = hc_plan.num_kv_blocks;
        num_snapshots = hc_plan.num_snapshots;

        if (hc_plan.enabled && num_snapshots > 0) {
            auto pool_alloc = [&](size_t sz) -> void* {
                return hc_plan.host_backed ? hicache_host_alloc(sz) : gpu_alloc(sz);
            };
            kv_pool_idx_comp_k.resize(n_full);
            if (kv_dtype == KvDtype::FP8) {
                kv_pool_k_fp8.resize(n_full);
                kv_pool_v_fp8.resize(n_full);
                kv_pool_k_scale.resize(n_full);
                kv_pool_v_scale.resize(n_full);
                for (int fi = 0; fi < n_full; ++fi) {
                    kv_pool_k_fp8[fi] = reinterpret_cast<uint8_t*>(pool_alloc((size_t)num_kv_blocks * blk_kv_elems));
                    kv_pool_v_fp8[fi] = reinterpret_cast<uint8_t*>(pool_alloc((size_t)num_kv_blocks * blk_kv_elems));
                    kv_pool_k_scale[fi] = reinterpret_cast<float*>(pool_alloc(sizeof(float) * (size_t)num_kv_blocks * blk_sc_elems));
                    kv_pool_v_scale[fi] = reinterpret_cast<float*>(pool_alloc(sizeof(float) * (size_t)num_kv_blocks * blk_sc_elems));
                    kv_pool_idx_comp_k[fi] = reinterpret_cast<__hip_bfloat16*>(pool_alloc(sizeof(__hip_bfloat16) * (size_t)num_kv_blocks * blk_idx_elems));
                }
            } else {
                kv_pool_k.resize(n_full);
                kv_pool_v.resize(n_full);
                for (int fi = 0; fi < n_full; ++fi) {
                    kv_pool_k[fi] = reinterpret_cast<__hip_bfloat16*>(pool_alloc(sizeof(__hip_bfloat16) * (size_t)num_kv_blocks * blk_kv_elems));
                    kv_pool_v[fi] = reinterpret_cast<__hip_bfloat16*>(pool_alloc(sizeof(__hip_bfloat16) * (size_t)num_kv_blocks * blk_kv_elems));
                    kv_pool_idx_comp_k[fi] = reinterpret_cast<__hip_bfloat16*>(pool_alloc(sizeof(__hip_bfloat16) * (size_t)num_kv_blocks * blk_idx_elems));
                }
            }
            snapshots.resize(num_snapshots);
            for (int s = 0; s < num_snapshots; ++s) {
                auto& sn = snapshots[s];
                sn.lin_conv_state.resize(n_lin);
                sn.lin_ssm_state.resize(n_lin);
                for (int li = 0; li < n_lin; ++li) {
                    sn.lin_conv_state[li] = reinterpret_cast<__hip_bfloat16*>(pool_alloc(conv_bytes));
                    sn.lin_ssm_state[li] = reinterpret_cast<float*>(pool_alloc(ssm_bytes));
                }
                sn.idx_k_tail.resize(n_full);
                for (int fi = 0; fi < n_full; ++fi) {
                    sn.idx_k_tail[fi] = reinterpret_cast<__hip_bfloat16*>(pool_alloc(tail_bytes));
                }
                sn.ple_tok_hist = reinterpret_cast<int64_t*>(pool_alloc(ple_hist_bytes));
                sn.ple_conv_state = reinterpret_cast<__hip_bfloat16*>(pool_alloc(ple_conv_bytes));
                if (df2.loaded) {
                    sn.df2_k_cache.resize(df2.num_layers);
                    sn.df2_v_cache.resize(df2.num_layers);
                    for (int l = 0; l < df2.num_layers; ++l) {
                        sn.df2_k_cache[l] = reinterpret_cast<__hip_bfloat16*>(pool_alloc(df2_layer_bytes));
                        sn.df2_v_cache[l] = reinterpret_cast<__hip_bfloat16*>(pool_alloc(df2_layer_bytes));
                    }
                }
            }
            if (hc_plan.host_backed) {
                if (!hicache_io_ev) {
                    Q4_HIP_CHECK(hipEventCreateWithFlags(&hicache_io_ev, hipEventDisableTiming));
                }
                fprintf(stderr,
                        "[warpgrid-qwen4-rocm] HiCache Tier-2 (Host RAM, %s): %d KV blocks (%.2f GiB) + %d boundary snapshots (%.2f GiB) [0 B VRAM]\n",
                        hicache_host_pinned ? "pinned" : "pageable",
                        num_kv_blocks, hc_plan.kv_pool_gib, num_snapshots, hc_plan.snap_pool_gib);
            } else {
                fprintf(stderr, "[warpgrid-qwen4-rocm] RadixPrefixCache enabled: %d KV blocks (%.2f GiB) + %d boundary snapshots (%.2f GiB)\n",
                        num_kv_blocks, hc_plan.kv_pool_gib, num_snapshots, hc_plan.snap_pool_gib);
            }
        } else if (hc_req.requested_ram_gb > 0.0 && prefix_cache_env != 0) {
            fprintf(stderr, "[warpgrid-qwen4-rocm] HiCache Tier-2 skipped: %s\n", hc_plan.reason.c_str());
        }

        const bool pool_ready = (num_snapshots > 0 && !kv_pool_k.empty());
        if (hicache_should_use_tier3_ssd(ssd_cache_dir, pool_ready, tp_size)) {
            Sha256Hasher sha;
            const char tag[] = "WG-QWEN4-ROCM-HICACHE-V1";
            sha.update(tag, sizeof(tag) - 1);
            if (gfx1100) {
                // WMMA prefill changes both recurrent state and cached KV rows.
                const char prefill_tag[] = "GFX1100-WMMA-PREFILL-V1";
                sha.update(prefill_tag, sizeof(prefill_tag) - 1);
            }
            auto hash_i32 = [&](int32_t v) { sha.update(&v, sizeof(v)); };
            hash_i32(cfg.num_hidden_layers);
            hash_i32(cfg.hidden_size);
            hash_i32(cfg.num_attention_heads);
            hash_i32(cfg.num_key_value_heads);
            hash_i32(cfg.head_dim);
            hash_i32(cfg.linear_num_key_heads);
            hash_i32(cfg.linear_num_value_heads);
            hash_i32(cfg.linear_key_head_dim);
            hash_i32(cfg.linear_value_head_dim);
            hash_i32(cfg.linear_conv_kernel_dim);
            hash_i32(cfg.indexer_compress_ratio);
            hash_i32(cfg.indexer_head_dim);
            hash_i32(cfg.indexer_budget);
            hash_i32(cfg.vocab_size);
            hash_i32(fast_fp8 ? 1 : 0);
            hicache_hash_checkpoint_files(sha, model_dir);
            uint64_t fp = sha.finalize_u64();
            ssd_cache.init(ssd_cache_dir, fp, ssd_cache_gb);
            if (ssd_cache.enabled()) {
                fprintf(stderr,
                        "[warpgrid-qwen4-rocm] HiCache Tier-3 (NVMe SSD) enabled: %s (quota=%.1f GiB, BF16+DeltaNet, fp=%016llx)\n",
                        ssd_cache_dir.c_str(), ssd_cache_gb,
                        static_cast<unsigned long long>(ssd_cache.model_fingerprint()));
            }
        }
    }

    // Warm up hipBLAS Tensile code objects (dense BF16 + strided-batched BF16->FP32/BF16) during load()
    // so the first prefill request has zero cold-start Tensile load stall
    gemm_bf16(16, 16, 16, d_embed, d_embed, d_mixed);
    {
        const float one = 1.0f, zero = 0.0f;
        Q4_HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
            hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, 64, 64, 128,
            &one, d_dn_K, HIP_R_16BF, 128, 64 * 128, d_dn_Q, HIP_R_16BF, 128, 64 * 128,
            &zero, d_dn_A, HIP_R_32F, 64, 64 * 64, 1,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        Q4_HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
            hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N, 128, 64, 64,
            &one, d_dn_Kbg, HIP_R_16BF, 128, 64 * 128, d_dn_Twy, HIP_R_16BF, 64, 64 * 64,
            &zero, d_dn_Q, HIP_R_16BF, 128, 64 * 128, 1,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
    // On a single cold-MoE slot, keep several chunks' residuals in VRAM.
    // Reuse the same routed experts and KV stage until this layer is done.
    // Speculative taps and multiple PLE layers need separate per-chunk state.
    const bool is_rdna_wave32 = (prop.warpSize == 32) &&
        (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0 ||
         std::strncmp(prop.gcnArchName, "gfx12", 5) == 0);
    if (cold_moe_active && max_slots == 1 && !df2.loaded && cfg.ple_layer_ids.size() <= 1 &&
        is_rdna_wave32 && max_seq_len > max_batch_tokens) {
        const char* setting = std::getenv("WARPGRID_Q4_PREFILL_CHUNKS");
        const int chunks = setting ? std::max(1, std::atoi(setting)) : 32;
        const size_t row_bytes = sizeof(__hip_bfloat16) * (size_t)hc_D;
        size_t free_bytes = 0, total_bytes = 0;
        Q4_HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
        constexpr size_t reserve = 1ULL << 30;
        const size_t available = free_bytes > reserve ? free_bytes - reserve : 0;
        const size_t by_memory = available / (row_bytes * max_batch_tokens);
        const size_t extra = std::min<size_t>(max_seq_len - max_batch_tokens,
            std::min<size_t>(chunks - 1, by_memory) * max_batch_tokens);
        if (extra) {
            d_prefill_hyper = reinterpret_cast<__hip_bfloat16*>(gpu_alloc(extra * row_bytes));
            prefill_window = max_batch_tokens + (int)extra;
            fprintf(stderr, "[warpgrid-qwen4-rocm] Layer-major prefill: window=%d chunk=%d extra=%.1f MiB\n",
                    prefill_window, max_batch_tokens, extra * row_bytes / 1048576.0);
        }
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    load_time_s = load_s;
    gpu_name = prop.name;
    vram_total_mib = static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0);
    {
        int dev_idx = 0;
        int is_int = 0;
        (void)hipGetDevice(&dev_idx);
        (void)hipDeviceGetAttribute(&is_int, hipDeviceAttributeIntegrated, dev_idx);
        unified_memory = (is_int != 0);
    }
    if ((ple_nvme_enabled || cold_moe_active || kv_stream) && use_cuda_graph) {
        // Host staging (PLE locate + read_slice, cold-expert LRU + pread) is not
        // replay-safe inside a captured graph: sync during capture would fail and
        // replays would consume stale data. Fall back to eager execution for the
        // whole model while either staging mechanism is active.
        use_cuda_graph = false;
        fprintf(stderr,
                "[warpgrid-qwen4-rocm] %s active: HIP graphs DISABLED "
                "(eager decode/verify/batch paths).\n",
                ple_nvme_enabled ? "PLE NVMe staging" : cold_moe_active ? "Cold-MoE expert streaming" : "KV streaming");
    }
    fprintf(stderr, "[warpgrid-qwen4-rocm] Loaded in %.2f s\n", load_s);
}

void Qwen4Model::fill_cold_moe_metrics(ColdMoeMetrics& cm) const {
    cm.active = cold_moe_active;
    if (!cold_moe_active) return;
    cm.total_expert_calls = cold_lru.hits() + cold_lru.misses();
    cm.vram_hits = cold_lru.hits();
    cm.pcie_streams = cold_lru.misses();
    cm.vram_promotions = cold_lru.misses();
    cm.ram_lru_misses = cold_ram_misses;
    cm.lfu_decays = cold_lru.lfu_decays();
    cm.nvme_bytes_read = cold_nvme_bytes_read;
}

void Qwen4Model::fill_runtime_profile(RuntimeProfile& p) const {
    constexpr double kMiB = 1024.0 * 1024.0;
    const int n_full = cfg.num_full_layers();
    const bool fp8_kv = (kv_dtype == KvDtype::FP8);
    const double kv_bpt = fp8_kv
        ? (static_cast<double>(n_full) * (2.0 * kv_heads_loc * cfg.head_dim + 2.0 * kv_heads_loc * sizeof(float)))
        : (2.0 * n_full * kv_heads_loc * cfg.head_dim * static_cast<double>(sizeof(__hip_bfloat16)));
    const double full_bpt = 2.0 * cfg.num_hidden_layers * kv_heads_loc * cfg.head_dim * static_cast<double>(sizeof(__hip_bfloat16));
    p.kv_format = fp8_kv ? "FP8_E4M3+QSA" : (kv_stream ? "BF16+QSA-Stream" : "BF16+QSA");
    p.kv_bytes_per_token = kv_bpt;
    p.kv_compression_ratio = (kv_bpt > 0.0 && full_bpt > 0.0) ? (full_bpt / kv_bpt) : 1.0;
    const bool has_pool = fp8_kv ? !kv_pool_k_fp8.empty() : !kv_pool_k.empty();
    const double pool_mib = has_pool
        ? (static_cast<double>(num_kv_blocks) * static_cast<double>(kKvBlockSize) * kv_bpt / kMiB)
        : 0.0;
    const double stage_mib = kv_stream
        ? (2.0 * static_cast<double>(max_seq_len) * kv_heads_loc * cfg.head_dim * static_cast<double>(sizeof(__hip_bfloat16)) / kMiB)
        : 0.0;
    const int idx_groups = (cfg.indexer_compress_ratio > 0) ? (max_seq_len / cfg.indexer_compress_ratio + 2) : 2;
    const double idx_mib = static_cast<double>(max_slots) * n_full *
        static_cast<double>(cfg.indexer_compress_ratio + idx_groups) *
        cfg.indexer_head_dim * static_cast<double>(sizeof(__hip_bfloat16)) / kMiB;
    const double slot_mib = kv_stream
        ? (stage_mib + idx_mib)
        : (kv_bpt * static_cast<double>(max_slots) * static_cast<double>(max_seq_len) / kMiB + idx_mib);
    p.kv_total_mib = slot_mib + pool_mib;
    p.weight_format = std::string(moe_is_fp8 ? "FP8_B128" : "NVFP4") +
                      (dense_nvfp4_prequant ? "+NVFP4" : (fast_fp8 ? "+FP8" : "+BF16")) +
                      (ple_nvme_enabled ? "+NVMe-PLE" : (!cfg.ple_layer_ids.empty() ? "+FP8-PLE" : ""));
    p.model_load_s = load_time_s;
    p.gpu_name = gpu_name;
    p.vram_total_mib = vram_total_mib;
    p.unified_memory = unified_memory;
    p.low_mem = (vram_total_mib > 0.0 && vram_total_mib <= 16.5 * 1024.0);
    p.hybrid_moe = cold_moe_active;
    p.total_experts = cfg.num_hidden_layers * cfg.num_experts;
    p.vram_expert_slots = cold_moe_active ? cold_pool_slots : p.total_experts;
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache.enabled();
    p.ssd_cache_dirs = ssd_cache.enabled() ? static_cast<int>(ssd_cache.dirs().size()) : 0;
}

void Qwen4Model::reset_cache(int slot_id) {
    auto& sl = slots[slot_id];
    int lin_conv_dim = lin_conv_dim_loc;
    size_t conv_bytes = sizeof(__hip_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
    size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (size_t i = 0; i < sl.lin_conv_state.size(); ++i) {
        Q4_HIP_CHECK(hipMemsetAsync(sl.lin_conv_state[i], 0, conv_bytes, stream));
        Q4_HIP_CHECK(hipMemsetAsync(sl.lin_ssm_state[i], 0, ssm_bytes, stream));
    }
    size_t tail_bytes = sizeof(__hip_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (size_t i = 0; i < sl.idx_k_tail.size(); ++i) {
        Q4_HIP_CHECK(hipMemsetAsync(sl.idx_k_tail[i], 0, tail_bytes, stream));
    }
    int64_t init_hist[2] = { cfg.eos_token_id, cfg.eos_token_id };
    Q4_HIP_CHECK(hipMemcpyAsync(sl.ple_tok_hist, init_hist, sizeof(init_hist), hipMemcpyHostToDevice, stream));
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Q4_HIP_CHECK(hipMemsetAsync(sl.ple_conv_state, 0,
                                sizeof(__hip_bfloat16) * ple_conv_state_len * cfg.hc_count * cfg.hidden_size, stream));
    if (slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
        slot_prefilled_pos[slot_id] = 0;
        slot_saved_blocks[slot_id] = 0;
    }
    if (slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[static_cast<size_t>(slot_id)].reset();
        slot_last_draft_ngram[static_cast<size_t>(slot_id)] = false;
    }
}

void Qwen4Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (blocks && num_blocks > 0) {
        slot_block_table[slot_id].assign(blocks, blocks + num_blocks);
    } else {
        slot_block_table[slot_id].clear();
    }
}

// Copy consecutive physical blocks together. In streaming mode both K/V
// endpoints are host pointers. Fence pending mirror writes and reads before
// touching them from the CPU. The compressed index stays on the GPU.
void Qwen4Model::copy_prefix_blocks(int slot_id, int begin, int end, bool restore, hipMemcpyKind kind) {
    if (begin >= end) return;
    auto& sl = slots[slot_id];
    const auto& table = slot_block_table[slot_id];
    const size_t kv = (size_t)kKvBlockSize * kv_heads_loc * cfg.head_dim;
    const size_t idx = (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * cfg.indexer_head_dim;
    if (kv_stream) {
        Q4_HIP_CHECK(hipStreamSynchronize(stream));
        if (kv_copy_stream) Q4_HIP_CHECK(hipStreamSynchronize(kv_copy_stream));
    }
    for (int b = begin; b < end; ) {
        const int phys = table[b];
        if (phys < 0 || phys >= num_kv_blocks) {
            ++b;
            continue;
        }
        int n = 1;
        while (b + n < end && phys + n < num_kv_blocks && table[b + n] == phys + n) ++n;
        auto copy = [&](auto* pool, auto* live, size_t stride, bool host) {
            auto* dst = pool + phys * stride;
            auto* src = live + b * stride;
            if (restore) std::swap(dst, src);
            const size_t bytes = n * stride * sizeof(*src);
            if (host) std::memcpy(dst, src, bytes);
            else Q4_HIP_CHECK(hipMemcpyAsync(dst, src, bytes, kind, stream));
        };
        const size_t sc = (size_t)kKvBlockSize * kv_heads_loc;
        for (size_t fi = 0; fi < sl.k_cache.size(); ++fi) {
            if (kv_dtype == KvDtype::FP8) {
                copy(kv_pool_k_fp8[fi], sl.k_cache_fp8[fi], kv, false);
                copy(kv_pool_v_fp8[fi], sl.v_cache_fp8[fi], kv, false);
                copy(kv_pool_k_scale[fi], sl.k_scale[fi], sc, false);
                copy(kv_pool_v_scale[fi], sl.v_scale[fi], sc, false);
            } else {
                copy(kv_pool_k[fi], kv_stream ? sl.k_mirror[fi] : sl.k_cache[fi], kv, kv_stream);
                copy(kv_pool_v[fi], kv_stream ? sl.v_mirror[fi] : sl.v_cache[fi], kv, kv_stream);
            }
            copy(kv_pool_idx_comp_k[fi], sl.idx_comp_k[fi], idx, false);
        }
        b += n;
    }
}

void Qwen4Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || (kv_pool_k.empty() && kv_pool_k_fp8.empty())) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

    auto& sl = slots[slot_id];
    auto& sn = snapshots[snap_id];
    const auto& blk_tbl = slot_block_table[slot_id];
    const int n_lin = (int)sl.lin_conv_state.size();
    const int n_full = (int)sl.k_cache.size();
    const hipMemcpyKind copy_kind = hicache_host_backed ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice;

    int n_blocks = std::min(slot_prefilled_pos[slot_id] / kKvBlockSize, (int)blk_tbl.size());
    copy_prefix_blocks(slot_id, slot_saved_blocks[slot_id], n_blocks, false, copy_kind);
    slot_saved_blocks[slot_id] = n_blocks;
    sn.pos = n_blocks * kKvBlockSize;

    size_t conv_bytes = sizeof(__hip_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim_loc;
    size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (int li = 0; li < n_lin; ++li) {
        Q4_HIP_CHECK(hipMemcpyAsync(sn.lin_conv_state[li], sl.lin_conv_state[li], conv_bytes, copy_kind, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(sn.lin_ssm_state[li], sl.lin_ssm_state[li], ssm_bytes, copy_kind, stream));
    }
    size_t tail_bytes = sizeof(__hip_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (int fi = 0; fi < n_full; ++fi) {
        Q4_HIP_CHECK(hipMemcpyAsync(sn.idx_k_tail[fi], sl.idx_k_tail[fi], tail_bytes, copy_kind, stream));
    }
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Q4_HIP_CHECK(hipMemcpyAsync(sn.ple_tok_hist, sl.ple_tok_hist, sizeof(int64_t) * (cfg.ngram_size - 1), copy_kind, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(sn.ple_conv_state, sl.ple_conv_state,
                                sizeof(__hip_bfloat16) * ple_conv_state_len * cfg.hc_count * cfg.hidden_size,
                                copy_kind, stream));
    if (df2.loaded && slot_id < max_dspark_slots() && !sn.df2_k_cache.empty()) {
        size_t df2_elems = (size_t)df2.kv_cap * df2.num_kv_heads * df2.head_dim;
        size_t df2_bytes = sizeof(__hip_bfloat16) * df2_elems;
        for (int l = 0; l < df2.num_layers; ++l) {
            Q4_HIP_CHECK(hipMemcpyAsync(sn.df2_k_cache[l], df2.k_cache[l] + (size_t)slot_id * df2_elems,
                                        df2_bytes, copy_kind, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(sn.df2_v_cache[l], df2.v_cache[l] + (size_t)slot_id * df2_elems,
                                        df2_bytes, copy_kind, stream));
        }
        sn.df2_valid = true;
    } else {
        sn.df2_valid = false;
    }
    if (hicache_host_backed && hicache_io_ev) {
        Q4_HIP_CHECK(hipEventRecord(hicache_io_ev, stream));
    }
}

void Qwen4Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (num_snapshots <= 0 || (kv_pool_k.empty() && kv_pool_k_fp8.empty())) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

    auto& sl = slots[slot_id];
    const auto& sn = snapshots[snap_id];
    const auto& blk_tbl = slot_block_table[slot_id];
    const int n_lin = (int)sl.lin_conv_state.size();
    const int n_full = (int)sl.k_cache.size();
    const hipMemcpyKind copy_kind = hicache_host_backed ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice;

    int n_blocks = std::min(sn.pos / kKvBlockSize, (int)blk_tbl.size());
    copy_prefix_blocks(slot_id, 0, n_blocks, true, copy_kind);
    slot_prefilled_pos[slot_id] = n_blocks * kKvBlockSize;
    slot_saved_blocks[slot_id] = n_blocks;

    size_t conv_bytes = sizeof(__hip_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim_loc;
    size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (int li = 0; li < n_lin; ++li) {
        Q4_HIP_CHECK(hipMemcpyAsync(sl.lin_conv_state[li], sn.lin_conv_state[li], conv_bytes, copy_kind, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(sl.lin_ssm_state[li], sn.lin_ssm_state[li], ssm_bytes, copy_kind, stream));
    }
    size_t tail_bytes = sizeof(__hip_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (int fi = 0; fi < n_full; ++fi) {
        Q4_HIP_CHECK(hipMemcpyAsync(sl.idx_k_tail[fi], sn.idx_k_tail[fi], tail_bytes, copy_kind, stream));
    }
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Q4_HIP_CHECK(hipMemcpyAsync(sl.ple_tok_hist, sn.ple_tok_hist, sizeof(int64_t) * (cfg.ngram_size - 1), copy_kind, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(sl.ple_conv_state, sn.ple_conv_state,
                                sizeof(__hip_bfloat16) * ple_conv_state_len * cfg.hc_count * cfg.hidden_size,
                                copy_kind, stream));
    if (df2.loaded && slot_id < max_dspark_slots() && sn.df2_valid && !sn.df2_k_cache.empty()) {
        size_t df2_elems = (size_t)df2.kv_cap * df2.num_kv_heads * df2.head_dim;
        size_t df2_bytes = sizeof(__hip_bfloat16) * df2_elems;
        for (int l = 0; l < df2.num_layers; ++l) {
            Q4_HIP_CHECK(hipMemcpyAsync(df2.k_cache[l] + (size_t)slot_id * df2_elems, sn.df2_k_cache[l],
                                        df2_bytes, copy_kind, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(df2.v_cache[l] + (size_t)slot_id * df2_elems, sn.df2_v_cache[l],
                                        df2_bytes, copy_kind, stream));
        }
    }
    if (hicache_host_backed && hicache_io_ev) {
        Q4_HIP_CHECK(hipEventRecord(hicache_io_ev, stream));
    }
}

bool Qwen4Model::export_prefix_to_ssd(
    int slot_id, const std::vector<int64_t>& tokens,
    int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id)
{
    (void)slot_id;
    if (!ssd_cache.enabled() || num_snapshots <= 0 || kv_pool_k.empty()) return false;
    if (num_blocks <= 0 || snap_id < 0 || snap_id >= num_snapshots) return false;
    if (static_cast<int>(phys_blocks.size()) < num_blocks) return false;
    if (static_cast<int>(tokens.size()) < num_blocks * kKvBlockSize) return false;
    const auto& sn = snapshots[snap_id];
    if (sn.pos != num_blocks * kKvBlockSize) return false;

    const int n_full = static_cast<int>(kv_pool_k.size());
    const int n_lin = static_cast<int>(sn.lin_conv_state.size());
    const int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Qwen4CudaSsdLayout lay{};
    lay.fp8_kv = false;
    lay.n_full = n_full;
    lay.n_lin = n_lin;
    lay.kv_heads_loc = kv_heads_loc;
    lay.head_dim = cfg.head_dim;
    lay.hidden_size = cfg.hidden_size;
    lay.indexer_compress_ratio = cfg.indexer_compress_ratio;
    lay.indexer_head_dim = cfg.indexer_head_dim;
    lay.max_seq_len = max_seq_len;
    lay.blk_kv_bytes = sizeof(__hip_bfloat16) * (size_t)kKvBlockSize * (size_t)kv_heads_loc * (size_t)cfg.head_dim;
    lay.blk_idx_bytes = sizeof(__hip_bfloat16) * (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * (size_t)cfg.indexer_head_dim;
    lay.conv_bytes = sizeof(__hip_bfloat16) * (size_t)(cfg.linear_conv_kernel_dim - 1) * (size_t)lin_conv_dim_loc;
    lay.ssm_bytes = sizeof(float) * (size_t)lin_vh_loc * (size_t)cfg.linear_key_head_dim * (size_t)cfg.linear_value_head_dim;
    lay.tail_bytes = sizeof(__hip_bfloat16) * (size_t)cfg.indexer_compress_ratio * (size_t)cfg.indexer_head_dim;
    lay.ple_tok_hist_bytes = sizeof(int64_t) * (size_t)(cfg.ngram_size - 1);
    lay.ple_conv_bytes = sizeof(__hip_bfloat16) * (size_t)ple_conv_state_len * (size_t)cfg.hc_count * (size_t)cfg.hidden_size;

    SsdKvPayload payload{};
    if (hicache_host_backed) {
        if (hicache_io_ev) Q4_HIP_CHECK(hipEventSynchronize(hicache_io_ev));
        Qwen4CudaHostPoolView view{};
        view.kv_k.resize(n_full);
        view.kv_v.resize(n_full);
        view.kv_idx.resize(n_full);
        for (int fi = 0; fi < n_full; ++fi) {
            view.kv_k[fi] = reinterpret_cast<uint8_t*>(kv_pool_k[fi]);
            view.kv_v[fi] = reinterpret_cast<uint8_t*>(kv_pool_v[fi]);
            view.kv_idx[fi] = reinterpret_cast<uint8_t*>(kv_pool_idx_comp_k[fi]);
        }
        view.snap_lin_conv.resize(n_lin);
        view.snap_lin_ssm.resize(n_lin);
        for (int li = 0; li < n_lin; ++li) {
            view.snap_lin_conv[li] = reinterpret_cast<uint8_t*>(sn.lin_conv_state[li]);
            view.snap_lin_ssm[li] = reinterpret_cast<uint8_t*>(sn.lin_ssm_state[li]);
        }
        view.snap_idx_tail.resize(n_full);
        for (int fi = 0; fi < n_full; ++fi) {
            view.snap_idx_tail[fi] = reinterpret_cast<uint8_t*>(sn.idx_k_tail[fi]);
        }
        view.snap_ple_tok_hist = reinterpret_cast<uint8_t*>(sn.ple_tok_hist);
        view.snap_ple_conv = reinterpret_cast<uint8_t*>(sn.ple_conv_state);
        view.snap_pos = sn.pos;
        if (!qwen4_cuda_pack_ssd_payload_from_host(lay, view, tokens, num_blocks, num_kv_blocks, phys_blocks, payload)) {
            return false;
        }
    } else {
        Q4_HIP_CHECK(hipStreamSynchronize(stream));
        const size_t g_bytes = lay.expected_global_bytes(num_blocks);
        const size_t l_bytes = lay.expected_local_bytes();
        if (g_bytes == 0 || l_bytes == 0) return false;
        payload.hdr.num_blocks = static_cast<uint32_t>(num_blocks);
        payload.hdr.num_global_visits = static_cast<uint32_t>(n_full);
        payload.hdr.num_local_visits = static_cast<uint32_t>(n_lin);
        payload.hdr.kv_dim = static_cast<uint32_t>(kv_heads_loc * cfg.head_dim);
        payload.hdr.num_kv_heads = static_cast<uint32_t>(kv_heads_loc);
        payload.hdr.hidden_size = static_cast<uint32_t>(cfg.hidden_size);
        payload.hdr.local_cap = static_cast<uint32_t>(cfg.indexer_compress_ratio);
        payload.hdr.flags = lay.expected_flags();
        payload.tokens.assign(tokens.begin(), tokens.begin() + static_cast<size_t>(num_blocks) * kKvBlockSize);
        payload.global_kv_raw.resize(g_bytes);
        size_t g_off = 0;
        for (int fi = 0; fi < n_full; ++fi) {
            for (int b = 0; b < num_blocks; ++b) {
                const size_t phys = static_cast<size_t>(phys_blocks[b]);
                Q4_HIP_CHECK(hipMemcpy(payload.global_kv_raw.data() + g_off,
                                       reinterpret_cast<const uint8_t*>(kv_pool_k[fi]) + phys * lay.blk_kv_bytes,
                                       lay.blk_kv_bytes, hipMemcpyDeviceToHost));
                g_off += lay.blk_kv_bytes;
                Q4_HIP_CHECK(hipMemcpy(payload.global_kv_raw.data() + g_off,
                                       reinterpret_cast<const uint8_t*>(kv_pool_v[fi]) + phys * lay.blk_kv_bytes,
                                       lay.blk_kv_bytes, hipMemcpyDeviceToHost));
                g_off += lay.blk_kv_bytes;
                Q4_HIP_CHECK(hipMemcpy(payload.global_kv_raw.data() + g_off,
                                       reinterpret_cast<const uint8_t*>(kv_pool_idx_comp_k[fi]) + phys * lay.blk_idx_bytes,
                                       lay.blk_idx_bytes, hipMemcpyDeviceToHost));
                g_off += lay.blk_idx_bytes;
            }
        }
        payload.local_snap_raw.resize(l_bytes);
        size_t l_off = 0;
        const int32_t sn_pos = sn.pos;
        std::memcpy(payload.local_snap_raw.data() + l_off, &sn_pos, sizeof(int32_t));
        l_off += sizeof(int32_t);
        for (int li = 0; li < n_lin; ++li) {
            Q4_HIP_CHECK(hipMemcpy(payload.local_snap_raw.data() + l_off, sn.lin_conv_state[li], lay.conv_bytes, hipMemcpyDeviceToHost));
            l_off += lay.conv_bytes;
            Q4_HIP_CHECK(hipMemcpy(payload.local_snap_raw.data() + l_off, sn.lin_ssm_state[li], lay.ssm_bytes, hipMemcpyDeviceToHost));
            l_off += lay.ssm_bytes;
        }
        for (int fi = 0; fi < n_full; ++fi) {
            Q4_HIP_CHECK(hipMemcpy(payload.local_snap_raw.data() + l_off, sn.idx_k_tail[fi], lay.tail_bytes, hipMemcpyDeviceToHost));
            l_off += lay.tail_bytes;
        }
        Q4_HIP_CHECK(hipMemcpy(payload.local_snap_raw.data() + l_off, sn.ple_tok_hist, lay.ple_tok_hist_bytes, hipMemcpyDeviceToHost));
        l_off += lay.ple_tok_hist_bytes;
        Q4_HIP_CHECK(hipMemcpy(payload.local_snap_raw.data() + l_off, sn.ple_conv_state, lay.ple_conv_bytes, hipMemcpyDeviceToHost));
        l_off += lay.ple_conv_bytes;
        if (g_off != g_bytes || l_off != l_bytes) return false;
    }
    return ssd_cache.save(std::move(payload));
}

bool Qwen4Model::import_prefix_from_ssd(
    const std::vector<int64_t>& prompt_tokens,
    RadixPrefixCache& pcache, PrefixMatch& out_match)
{
    if (!ssd_cache.enabled() || num_snapshots <= 0 || kv_pool_k.empty()) return false;
    SsdKvPayload payload{};
    if (!ssd_cache.load_longest_match(prompt_tokens, payload)) return false;

    const int n_full = static_cast<int>(kv_pool_k.size());
    const int n_lin = static_cast<int>(snapshots[0].lin_conv_state.size());
    const int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Qwen4CudaSsdLayout lay{};
    lay.fp8_kv = false;
    lay.n_full = n_full;
    lay.n_lin = n_lin;
    lay.kv_heads_loc = kv_heads_loc;
    lay.head_dim = cfg.head_dim;
    lay.hidden_size = cfg.hidden_size;
    lay.indexer_compress_ratio = cfg.indexer_compress_ratio;
    lay.indexer_head_dim = cfg.indexer_head_dim;
    lay.max_seq_len = max_seq_len;
    lay.blk_kv_bytes = sizeof(__hip_bfloat16) * (size_t)kKvBlockSize * (size_t)kv_heads_loc * (size_t)cfg.head_dim;
    lay.blk_idx_bytes = sizeof(__hip_bfloat16) * (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * (size_t)cfg.indexer_head_dim;
    lay.conv_bytes = sizeof(__hip_bfloat16) * (size_t)(cfg.linear_conv_kernel_dim - 1) * (size_t)lin_conv_dim_loc;
    lay.ssm_bytes = sizeof(float) * (size_t)lin_vh_loc * (size_t)cfg.linear_key_head_dim * (size_t)cfg.linear_value_head_dim;
    lay.tail_bytes = sizeof(__hip_bfloat16) * (size_t)cfg.indexer_compress_ratio * (size_t)cfg.indexer_head_dim;
    lay.ple_tok_hist_bytes = sizeof(int64_t) * (size_t)(cfg.ngram_size - 1);
    lay.ple_conv_bytes = sizeof(__hip_bfloat16) * (size_t)ple_conv_state_len * (size_t)cfg.hc_count * (size_t)cfg.hidden_size;

    int num_blocks = 0;
    if (!qwen4_cuda_validate_ssd_payload(lay, payload, num_blocks)) return false;

    std::vector<int32_t> phys_blocks;
    phys_blocks.reserve(static_cast<size_t>(num_blocks));
    struct BlocksGuard {
        RadixPrefixCache& pc;
        std::vector<int32_t>& blks;
        ~BlocksGuard() {
            if (!blks.empty()) pc.release_slot_blocks(blks);
        }
    } blocks_guard{pcache, phys_blocks};
    for (int b = 0; b < num_blocks; ++b) {
        int32_t blk = pcache.alloc_block();
        if (blk < 0) return false;
        phys_blocks.push_back(blk);
    }
    int32_t snap_id = pcache.alloc_snapshot();
    if (snap_id < 0 || snap_id >= num_snapshots) {
        if (snap_id >= 0) pcache.recycle_unused_snapshot(snap_id);
        return false;
    }
    struct SnapGuard {
        RadixPrefixCache& pc;
        int32_t snap = -1;
        ~SnapGuard() {
            if (snap >= 0) pc.recycle_unused_snapshot(snap);
        }
    } snap_guard{pcache, snap_id};

    auto& sn = snapshots[snap_id];
    if (hicache_host_backed) {
        if (hicache_io_ev) Q4_HIP_CHECK(hipEventSynchronize(hicache_io_ev));
        else Q4_HIP_CHECK(hipStreamSynchronize(stream));
        Qwen4CudaHostPoolView view{};
        view.kv_k.resize(n_full);
        view.kv_v.resize(n_full);
        view.kv_idx.resize(n_full);
        for (int fi = 0; fi < n_full; ++fi) {
            view.kv_k[fi] = reinterpret_cast<uint8_t*>(kv_pool_k[fi]);
            view.kv_v[fi] = reinterpret_cast<uint8_t*>(kv_pool_v[fi]);
            view.kv_idx[fi] = reinterpret_cast<uint8_t*>(kv_pool_idx_comp_k[fi]);
        }
        view.snap_lin_conv.resize(n_lin);
        view.snap_lin_ssm.resize(n_lin);
        for (int li = 0; li < n_lin; ++li) {
            view.snap_lin_conv[li] = reinterpret_cast<uint8_t*>(sn.lin_conv_state[li]);
            view.snap_lin_ssm[li] = reinterpret_cast<uint8_t*>(sn.lin_ssm_state[li]);
        }
        view.snap_idx_tail.resize(n_full);
        for (int fi = 0; fi < n_full; ++fi) {
            view.snap_idx_tail[fi] = reinterpret_cast<uint8_t*>(sn.idx_k_tail[fi]);
        }
        view.snap_ple_tok_hist = reinterpret_cast<uint8_t*>(sn.ple_tok_hist);
        view.snap_ple_conv = reinterpret_cast<uint8_t*>(sn.ple_conv_state);
        if (!qwen4_cuda_unpack_ssd_payload_to_host(lay, payload, phys_blocks, num_kv_blocks, view)) {
            return false;
        }
        sn.pos = view.snap_pos;
    } else {
        Q4_HIP_CHECK(hipStreamSynchronize(stream));
        size_t g_off = 0;
        for (int fi = 0; fi < n_full; ++fi) {
            for (int b = 0; b < num_blocks; ++b) {
                const size_t phys = static_cast<size_t>(phys_blocks[b]);
                Q4_HIP_CHECK(hipMemcpy(reinterpret_cast<uint8_t*>(kv_pool_k[fi]) + phys * lay.blk_kv_bytes,
                                       payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes, hipMemcpyHostToDevice));
                g_off += lay.blk_kv_bytes;
                Q4_HIP_CHECK(hipMemcpy(reinterpret_cast<uint8_t*>(kv_pool_v[fi]) + phys * lay.blk_kv_bytes,
                                       payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes, hipMemcpyHostToDevice));
                g_off += lay.blk_kv_bytes;
                Q4_HIP_CHECK(hipMemcpy(reinterpret_cast<uint8_t*>(kv_pool_idx_comp_k[fi]) + phys * lay.blk_idx_bytes,
                                       payload.global_kv_raw.data() + g_off, lay.blk_idx_bytes, hipMemcpyHostToDevice));
                g_off += lay.blk_idx_bytes;
            }
        }
        size_t l_off = sizeof(int32_t);
        int32_t sn_pos = 0;
        std::memcpy(&sn_pos, payload.local_snap_raw.data(), sizeof(int32_t));
        sn.pos = sn_pos;
        for (int li = 0; li < n_lin; ++li) {
            Q4_HIP_CHECK(hipMemcpy(sn.lin_conv_state[li], payload.local_snap_raw.data() + l_off, lay.conv_bytes, hipMemcpyHostToDevice));
            l_off += lay.conv_bytes;
            Q4_HIP_CHECK(hipMemcpy(sn.lin_ssm_state[li], payload.local_snap_raw.data() + l_off, lay.ssm_bytes, hipMemcpyHostToDevice));
            l_off += lay.ssm_bytes;
        }
        for (int fi = 0; fi < n_full; ++fi) {
            Q4_HIP_CHECK(hipMemcpy(sn.idx_k_tail[fi], payload.local_snap_raw.data() + l_off, lay.tail_bytes, hipMemcpyHostToDevice));
            l_off += lay.tail_bytes;
        }
        Q4_HIP_CHECK(hipMemcpy(sn.ple_tok_hist, payload.local_snap_raw.data() + l_off, lay.ple_tok_hist_bytes, hipMemcpyHostToDevice));
        l_off += lay.ple_tok_hist_bytes;
        Q4_HIP_CHECK(hipMemcpy(sn.ple_conv_state, payload.local_snap_raw.data() + l_off, lay.ple_conv_bytes, hipMemcpyHostToDevice));
        l_off += lay.ple_conv_bytes;
    }
    sn.df2_valid = false;
    pcache.publish_prefix(payload.tokens, num_blocks, phys_blocks, snap_id);
    snap_guard.snap = -1;
    pcache.release_slot_blocks(phys_blocks);
    phys_blocks.clear();
    out_match = pcache.acquire_prefix(prompt_tokens);
    return out_match.hit_tokens > 0;
}

void Qwen4Model::reset_profile() {
    prof = StageProfile{};
}

void Qwen4Model::print_profile() {
    if (prof.steps <= 0) return;
    double inv = 1.0 / (double)prof.steps;
    double tot = (prof.hc_ms + prof.ple_ms + prof.lin_proj_ms + prof.deltanet_ms +
                  prof.full_proj_ms + prof.full_attn_ms + prof.moe_ms + prof.shared_ms + prof.head_ms) * inv;
    fprintf(stderr,
            "[profile-qwen4-rocm] steps=%d total=%.2f ms/step | HC=%.2f PLE=%.2f LinProj=%.2f DeltaNet=%.2f "
            "FullProj=%.2f FullAttn=%.2f MoE=%.2f Shared=%.2f LMHead=%.2f\n",
            prof.steps, tot,
            prof.hc_ms * inv, prof.ple_ms * inv, prof.lin_proj_ms * inv, prof.deltanet_ms * inv,
            prof.full_proj_ms * inv, prof.full_attn_ms * inv, prof.moe_ms * inv,
            prof.shared_ms * inv, prof.head_ms * inv);
}

// ---------------------------------------------------------------------------
// NVMe PLE staging helpers (WARPGRID_Q4_NVME_PLE=1)
// ---------------------------------------------------------------------------

// Bit-exact CPU mirror of qwen4_ple_ngram_lookup_kernel index math.
// Copied from src/metal/metal_smallbox.hpp (qwen4_ple_ngram_locate) — keep the
// uint64 multiplications EXACTLY as written: signed int64 multiplication would
// introduce different overflow behavior for large token-hash products.
struct Qwen4PleNvmeLocation {
    int64_t shard = 0;
    int64_t local_row = 0;
};

inline Qwen4PleNvmeLocation qwen4_ple_nvme_locate(
    const int32_t* tokens,
    const int64_t slot_tok_hist[2],
    const int64_t mult[3],
    const int64_t head_vs[16],
    const int64_t head_off[16],
    int32_t eos_token_id,
    int64_t rows_per_shard,
    uint32_t t,
    uint32_t h)
{
    const int cur_idx = static_cast<int>(t) + 2;
    const int64_t s0    = (cur_idx < 2)     ? slot_tok_hist[cur_idx]     : static_cast<int64_t>(tokens[cur_idx - 2]);
    const int64_t prev1 = (cur_idx - 1 < 2) ? slot_tok_hist[cur_idx - 1] : static_cast<int64_t>(tokens[cur_idx - 3]);
    const int64_t prev2 = (cur_idx - 2 < 2) ? slot_tok_hist[cur_idx - 2] : static_cast<int64_t>(tokens[cur_idx - 4]);

    const int64_t eos = static_cast<int64_t>(eos_token_id);
    const int64_t s1 = (prev1 == eos) ? eos : prev1;
    const int64_t s2 = (prev1 == eos || prev2 == eos) ? eos : prev2;

    int64_t mixed = static_cast<int64_t>(static_cast<uint64_t>(s0) * static_cast<uint64_t>(mult[0])) ^
                    static_cast<int64_t>(static_cast<uint64_t>(s1) * static_cast<uint64_t>(mult[1]));
    if (h >= 8u) {
        mixed ^= static_cast<int64_t>(static_cast<uint64_t>(s2) * static_cast<uint64_t>(mult[2]));
    }
    const int64_t vs = head_vs[h];
    int64_t r = mixed % vs;
    if (r < 0) r += vs;
    const int64_t global_row = r + head_off[h];
    Qwen4PleNvmeLocation loc;
    loc.shard = global_row / rows_per_shard;
    loc.local_row = global_row % rows_per_shard;
    return loc;
}

// Stage PLE rows on the host for one forward execution.
//
// n_seqs sequences (1 for single-slot paths, B for batch) each contribute L tokens;
// h_slot_ids[b] is the slot whose device ple_tok_hist is authoritative for sequence b
// (for single-slot paths h_slot_ids = &slot_id). The device history is copied back on
// the current stream first — same-stream ordering observes any preceding reset/rollback
// — then rows are located on the host and FP8 bytes gathered into ple.h_staged with
// layout ((b*L + t)*16 + h)*128, uploaded to ple.d_staged.
//
// Host staging is only replay-safe OUTSIDE HIP graph capture: callers must run this
// before graph launch (graphs are disabled while staging is active — see load()).
void Qwen4Model::stage_ple_nvme(const Qwen4PLEWeights& ple, const int32_t* h_tokens, int T,
                                const int32_t* h_slot_ids, int n_seqs, int L) {
    if (!ple_nvme_enabled || T <= 0 || n_seqs <= 0 || L <= 0) return;
    const int rows = T * 16;
    if ((size_t)rows * 128u > ple.h_staged.size()) {
        throw std::runtime_error("PLE NVMe staging buffer too small for T=" + std::to_string(T));
    }

    // 1. Authoritative device histories -> dedicated host buffer (never h_ple_hist_pre:
    //    that field is the verify-rollback snapshot consumed at new_hist construction).
    //    Enqueue all D2Hs, then a single sync (per-slot syncs would serialize correctly
    //    but pointlessly).
    std::vector<int64_t> hists((size_t)n_seqs * 2);
    for (int b = 0; b < n_seqs; ++b) {
        const int slot_id = h_slot_ids[b];
        if (slot_id < 0 || slot_id >= (int)slots.size()) {
            throw std::runtime_error("PLE NVMe staging: invalid slot id " + std::to_string(slot_id));
        }
        Q4_HIP_CHECK(hipMemcpyAsync(hists.data() + (size_t)b * 2, slots[slot_id].ple_tok_hist,
                                    sizeof(int64_t) * 2, hipMemcpyDeviceToHost, stream));
    }
    Q4_HIP_CHECK(hipStreamSynchronize(stream));

    // 2. Locate + gather. The loader validated the FP8 row layout once for
    // all shards, so mapped lookups only need the row and shard bounds here.
    //    Telemetry (WARPGRID_Q4_COLD_TRACE): locate vs read split, normalized per token.
    static const bool ple_trace = (getenv("WARPGRID_Q4_COLD_TRACE") != nullptr);
    auto tp0 = std::chrono::steady_clock::now();
    const int64_t rows_per_shard = ple.rows_per_shard;
    double acc_locate = 0.0, acc_read = 0.0;
    for (int b = 0; b < n_seqs; ++b) {
        const int32_t* toks = h_tokens + (size_t)b * L;
        const int64_t* hist = hists.data() + (size_t)b * 2;
        for (int t = 0; t < L; ++t) {
            for (int h = 0; h < 16; ++h) {
                auto tl0 = ple_trace ? std::chrono::steady_clock::now() : tp0;
                Qwen4PleNvmeLocation loc = qwen4_ple_nvme_locate(
                    toks, hist, ple.h_mult.data(), ple.h_head_vs.data(), ple.h_head_off.data(),
                    cfg.eos_token_id, rows_per_shard, (uint32_t)t, (uint32_t)h);
                if (loc.shard < 0 || loc.shard >= (int64_t)ple.shard_names.size() ||
                    loc.local_row < 0 || loc.local_row >= rows_per_shard) {
                    throw std::runtime_error("PLE NVMe staging: located row out of bounds"
                                             " (shard=" + std::to_string(loc.shard) +
                                             ", row=" + std::to_string(loc.local_row) + ")");
                }
                uint8_t* dst = (ple.h_staged_pin ? ple.h_staged_pin : const_cast<uint8_t*>(ple.h_staged.data())) +
                    (((size_t)b * L + t) * 16u + h) * 128u;
                auto tl1 = ple_trace ? std::chrono::steady_clock::now() : tp0;
                const size_t offset = (size_t)loc.local_row * 128u;
                if (const auto* base = ple.mapped_shards[loc.shard])
                    std::memcpy(dst, base + offset, 128u);
                else
                    st.read_slice(ple.shard_names[loc.shard], offset, dst, 128u);
                if (ple_trace) {
                    acc_locate += std::chrono::duration<double, std::milli>(tl1 - tl0).count();
                    acc_read   += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tl1).count();
                }
            }
        }
    }
    if (ple_trace) {
        auto tg1 = std::chrono::steady_clock::now();
        static double acc_loc_acc = 0.0, acc_read_acc = 0.0, acc_gather = 0.0;
        static double acc_T = 0.0;
        static double acc_gather_last = 0.0, acc_locate_last = 0.0, acc_read_last = 0.0;
        static int ple_n = 0;
        acc_loc_acc += acc_locate;
        acc_read_acc += acc_read;
        const double gather_last = std::chrono::duration<double, std::milli>(tg1 - tp0).count();
        acc_gather_last = gather_last;
        acc_locate_last = acc_locate;
        acc_read_last = acc_read;
        acc_gather += gather_last;
        acc_T += static_cast<double>(n_seqs * L);
        ple_n++;
        // Per-call print for multi-token (prefill/batch) calls; decode (L=1)
        // stays sampled at 1-in-10 to avoid flooding.
        if ((n_seqs * L) > 1 || ple_n % 10 == 0) {
            fprintf(stderr,
                    "[ple-trace] n=%d T_total=%.0f gather=%.3fms (%.3f us/tok) "
                    "locate=%.3fms (%.3f us/tok) read=%.3fms (%.3f us/tok) | last: B=%d L=%d "
                    "gather=%.3fms locate=%.3fms read=%.3fms\n",
                    ple_n, acc_T, acc_gather / ple_n,
                    acc_T ? acc_gather * 1000.0 / acc_T : 0.0,
                    acc_loc_acc / ple_n, acc_T ? acc_loc_acc * 1000.0 / acc_T : 0.0,
                    acc_read_acc / ple_n, acc_T ? acc_read_acc * 1000.0 / acc_T : 0.0,
                    n_seqs, L, acc_gather_last, acc_locate_last, acc_read_last);
        }
    }

    // 3. Upload. Ordered on the stream: the consuming dequant kernel launched after
    //    this call sees the fresh bytes; h_staged is not reused until the next staging,
    //    which synchronizes the stream first (step 1), so the async read cannot race.
    const uint8_t* ple_src = ple.h_staged_pin ? ple.h_staged_pin : ple.h_staged.data();
    Q4_HIP_CHECK(hipMemcpyAsync(ple.d_staged, ple_src,
                                (size_t)rows * 128u, hipMemcpyHostToDevice, stream));
}

// ---------------------------------------------------------------------------
// Cold-MoE staging (WARPGRID_Q4_COLD_MOE=1)
// ---------------------------------------------------------------------------

// Upload one staged expert blob into its contiguous VRAM pool slot on `h2d_s`.
// Layout per slot mirrors the resident packed arrays exactly:
//   gate/up: [inter, D/2] uint8 (NVFP4), scales [inter, D/16] uint8 (FP8), gs: 1 float
//   down:    [D, inter/2] uint8,          scales [D, inter/16] uint8,      gs: 1 float
void Qwen4Model::upload_cold_stage_to_pool(int slot, const uint8_t* stage, hipStream_t h2d_s) {
    const size_t s = static_cast<size_t>(slot);
    const auto& lo = cold_stage_layout;
    const float* p_gs = reinterpret_cast<const float*>(stage + lo.off_gs);

    Q4_HIP_CHECK(hipMemcpyAsync(pool_w_gate + s * lo.gate_w_bytes, stage + lo.off_gate_w,
                                lo.gate_w_bytes, hipMemcpyHostToDevice, h2d_s));
    Q4_HIP_CHECK(hipMemcpyAsync(pool_w_gate_sc + s * lo.gate_sc_bytes, stage + lo.off_gate_sc,
                                lo.gate_sc_bytes, hipMemcpyHostToDevice, h2d_s));
    Q4_HIP_CHECK(hipMemcpyAsync(pool_w_gate_gs + s, p_gs,
                                sizeof(float), hipMemcpyHostToDevice, h2d_s));
    Q4_HIP_CHECK(hipMemcpyAsync(pool_w_up + s * lo.gate_w_bytes, stage + lo.off_up_w,
                                lo.gate_w_bytes, hipMemcpyHostToDevice, h2d_s));
    Q4_HIP_CHECK(hipMemcpyAsync(pool_w_up_sc + s * lo.gate_sc_bytes, stage + lo.off_up_sc,
                                lo.gate_sc_bytes, hipMemcpyHostToDevice, h2d_s));
    Q4_HIP_CHECK(hipMemcpyAsync(pool_w_up_gs + s, p_gs + 1,
                                sizeof(float), hipMemcpyHostToDevice, h2d_s));
    Q4_HIP_CHECK(hipMemcpyAsync(pool_w_down + s * lo.down_w_bytes, stage + lo.off_down_w,
                                lo.down_w_bytes, hipMemcpyHostToDevice, h2d_s));
    Q4_HIP_CHECK(hipMemcpyAsync(pool_w_down_sc + s * lo.down_sc_bytes, stage + lo.off_down_sc,
                                lo.down_sc_bytes, hipMemcpyHostToDevice, h2d_s));
    Q4_HIP_CHECK(hipMemcpyAsync(pool_w_down_gs + s, p_gs + 2,
                                sizeof(float), hipMemcpyHostToDevice, h2d_s));
}

// Stage routed experts for one MoE layer forward:
//   1. Wait for the router, copying its output only for device-only IDs.
//   2. Reserve pool slots via Qwen4ColdExpertLru (ink::expert_victim) and pin.
//   3. Pipeline misses through Qwen4ColdDmaRing (ink::ExpertReadQueue +
//      ink::ExpertReadBatch + ink::replace_expert_slot) into the 32-slot pinned
//      DMA ring, publishing each VRAM slot only after its H2D copy is queued.
//   4. Map expert -> slot for every token-expert pair into d_topk_pool_ids_out.
// Returns the number of waves used. Must run OUTSIDE graph capture.
int Qwen4Model::stage_cold_moe(const Qwen4LayerWeights& lw, int layer_id, int T,
                               const int32_t* d_topk_ids_in, int32_t* d_topk_pool_ids_out) {
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int tk_total = T * K;
    if (tk_total <= 0) return 1;
    if (!h_cold_pin_ring) {
        throw std::logic_error("Cold-MoE pinned DMA ring not initialized");
    }

    // For one token the router can write eight expert IDs directly into the
    // pinned buffer. Wait before the CPU reads them or changes any pool slot.
    const bool mapped = d_mapped_route && d_topk_ids_in == d_mapped_route;
    const int32_t* topk = mapped ? d_h_pool_ids_pinned : h_topk.data();
    static const bool cold_trace = (getenv("WARPGRID_Q4_COLD_TRACE") != nullptr);
    auto t_trace0 = std::chrono::steady_clock::now();
    // Trace-only event: elapsed(e_before_sync, e_after_copy) isolates the D2H
    // transfer itself; wall(sync) - transfer = producer wait (previous kernels).
    hipEvent_t ev_copy0 = nullptr, ev_copy1 = nullptr;
    if (cold_trace && !mapped) {
        Q4_HIP_CHECK(hipEventCreate(&ev_copy0));
        Q4_HIP_CHECK(hipEventCreate(&ev_copy1));
        Q4_HIP_CHECK(hipEventRecord(ev_copy0, stream));
    }
    if (!mapped) {
        Q4_HIP_CHECK(hipMemcpyAsync(h_topk.data(), d_topk_ids_in,
                                    sizeof(int32_t) * (size_t)tk_total, hipMemcpyDeviceToHost, stream));
        if (cold_trace) Q4_HIP_CHECK(hipEventRecord(ev_copy1, stream));
    }
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
    auto t_trace1 = std::chrono::steady_clock::now();
    double d2h_transfer_ms = 0.0, d2h_wait_ms = 0.0;
    if (cold_trace && !mapped) {
        float ev_ms = 0.0f;
        Q4_HIP_CHECK(hipEventElapsedTime(&ev_ms, ev_copy0, ev_copy1));
        (void)hipEventDestroy(ev_copy0);
        (void)hipEventDestroy(ev_copy1);
        d2h_transfer_ms = ev_ms;
    }
    if (cold_trace)
        d2h_wait_ms = std::chrono::duration<double, std::milli>(t_trace1 - t_trace0).count() - d2h_transfer_ms;

    // 2. Deduplicate routed experts for this layer.
    std::fill(cold_seen.begin(), cold_seen.end(), 0u);
    cold_unique.clear();
    for (int i = 0; i < tk_total; ++i) {
        int32_t eid = topk[static_cast<size_t>(i)];
        if (eid >= 0 && static_cast<uint32_t>(eid) < (uint32_t)E && !cold_seen[static_cast<size_t>(eid)]) {
            cold_seen[static_cast<size_t>(eid)] = 1u;
            cold_unique.push_back(eid);
        }
    }

    const size_t wave_cap = static_cast<size_t>(std::max(1, cold_pool_slots));
    if (cold_unique.size() > wave_cap) {
        throw std::runtime_error("Cold-MoE: " + std::to_string(cold_unique.size()) +
                                 " unique experts exceed pool capacity " +
                                 std::to_string(cold_pool_slots) +
                                 " (multi-wave not implemented; raise WARPGRID_Q4_COLD_POOL)");
    }

    cold_wave_slots.clear();
    cold_misses.clear();
    auto t_prep0 = std::chrono::steady_clock::now();
    cold_lru.reserve_batch(layer_id, cold_unique.data(),
                           static_cast<int>(cold_unique.size()), cold_wave_slots, cold_misses);
    Qwen4ColdExpertLru::BatchPinGuard pin_guard{&cold_lru, &cold_wave_slots};
    auto t_prep1 = std::chrono::steady_clock::now();

    // 3. Stage misses via shared ExpertReadQueue + ExpertReadBatch +
    //    replace_expert_slot onto the 32-slot pinned async DMA ring.
    double batch_pread_ms = 0.0, batch_upload_ms = 0.0;
    long batch_misses = 0;
    if (T == 1 && expert_gather && d_cold_ram && !cold_misses.empty() &&
        cold_misses.size() <= Qwen4ExpertBatch::capacity) {
        Qwen4ExpertBatch batch{};
        for (size_t i = 0; i < cold_misses.size(); ++i) {
            const auto [eid, slot] = cold_misses[i];
            const int gid = lw.cold_layer_base + eid;
            bool hit = false;
            const auto stats = cold_ram.ensure_direct(gid, lw.cold_experts[eid], hit);
            cold_nvme_bytes_read += stats.file_bytes;
            if (!hit) ++cold_ram_misses;
            batch.entries[i] = {d_cold_ram + static_cast<size_t>(gid) * cold_stage_layout.aligned_bytes, slot};
        }
        const Qwen4ExpertPool pool{{pool_w_gate, pool_w_up, pool_w_down},
                                   {pool_w_gate_sc, pool_w_up_sc, pool_w_down_sc},
                                   {pool_w_gate_gs, pool_w_up_gs, pool_w_down_gs}};
        const auto launch = cold_trace ? std::chrono::steady_clock::now() : t_prep1;
        launch_qwen4_expert_gather(batch, static_cast<int>(cold_misses.size()), pool,
                                   cold_stage_layout.gate_w_bytes, cold_stage_layout.gate_sc_bytes, stream);
        Q4_HIP_CHECK(hipGetLastError());
        // Publish only after the entire batch has been enqueued. Consumers
        // run on this same stream and cannot observe partially copied slots.
        for (const auto& [eid, slot] : cold_misses)
            cold_lru.install_miss(layer_id, eid, slot, [] {});
        if (cold_trace) {
            batch_pread_ms = std::chrono::duration<double, std::milli>(launch - t_prep1).count();
            batch_upload_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - launch).count();
            batch_misses = static_cast<long>(cold_misses.size());
        }
    } else if (!cold_misses.empty()) {
        hipStream_t h2d_s = cold_h2d_stream ? cold_h2d_stream : stream;
        try {
            cold_dma_ring.pipeline_misses(
                cold_misses.size(),
                [&](size_t i) {
                    return lw.cold_layer_base + cold_misses[i].first;
                },
                [&](int ring_idx) {
                    Q4_HIP_CHECK(hipEventSynchronize(cold_pin_ev[ring_idx]));
                },
                [&](size_t i, int ring_idx) {
                    const int eid = cold_misses[i].first;
                    const int gid = lw.cold_layer_base + eid;
                    const auto& es = lw.cold_experts[static_cast<size_t>(eid)];
                    uint8_t* p = h_cold_pin_ring + static_cast<size_t>(ring_idx) * cold_expert_stage_bytes;
                    auto t_pr0 = cold_trace ? std::chrono::steady_clock::now() : t_trace0;
                    bool ram_hit = false;
                    cold_ring_read_stats[ring_idx] =
                        cold_ram.stage_expert(gid, es, p, cold_expert_stage_bytes, ram_hit);
                    cold_ring_ram_hit[ring_idx] = ram_hit ? 1u : 0u;
                    cold_ring_read_ms[ring_idx] = cold_trace
                        ? std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t_pr0).count()
                        : 0.0;
                },
                [&](size_t i, int ring_idx) {
                    const int eid = cold_misses[i].first;
                    const int slot = cold_misses[i].second;
                    const uint8_t* p = h_cold_pin_ring + static_cast<size_t>(ring_idx) * cold_expert_stage_bytes;
                    auto t_h0 = cold_trace ? std::chrono::steady_clock::now() : t_trace0;
                    cold_lru.install_miss(layer_id, eid, slot, [&]() {
                        upload_cold_stage_to_pool(slot, p, h2d_s);
                        Q4_HIP_CHECK(hipEventRecord(cold_pin_ev[ring_idx], h2d_s));
                    });
                    cold_nvme_bytes_read += cold_ring_read_stats[ring_idx].file_bytes;
                    if (cold_ram.active() && !cold_ring_ram_hit[ring_idx]) {
                        ++cold_ram_misses;
                    }
                    if (cold_trace) {
                        batch_pread_ms += cold_ring_read_ms[ring_idx];
                        batch_upload_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_h0).count();
                        ++batch_misses;
                    }
                });
        } catch (...) {
            // Drain any in-flight async H2D copies launched by earlier misses
            // before releasing pins or unwinding so no copy races with future hits or teardown.
            (void)hipStreamSynchronize(h2d_s);
            throw;
        }
        if (cold_h2d_stream && cold_h2d_done) {
            Q4_HIP_CHECK(hipEventRecord(cold_h2d_done, cold_h2d_stream));
            Q4_HIP_CHECK(hipStreamWaitEvent(stream, cold_h2d_done, 0));
        }
    }

    // 4. expert -> slot mapping for every token-expert pair. Only the entries
    //    written this call need resetting (cold_unique is small).
    for (int32_t eid : cold_unique) cold_e_to_slot[static_cast<size_t>(eid)] = -1;
    for (size_t i = 0; i < cold_unique.size(); ++i) {
        cold_e_to_slot[static_cast<size_t>(cold_unique[i])] = cold_wave_slots[i];
    }
    for (int i = 0; i < tk_total; ++i) {
        int32_t eid = topk[static_cast<size_t>(i)];
        cold_pool_ids[static_cast<size_t>(i)] =
            (eid >= 0 && static_cast<uint32_t>(eid) < (uint32_t)E)
                ? cold_e_to_slot[static_cast<size_t>(eid)] : -1;
    }
    auto t_h2d0 = std::chrono::steady_clock::now();
    // All expert IDs have been consumed. The CPU can reuse the same buffer
    // for slot IDs. The next router writes it only after this layer's MoE
    // kernels have finished reading it on the same stream.
    std::memcpy(d_h_pool_ids_pinned, cold_pool_ids.data(), sizeof(int32_t) * (size_t)tk_total);
    if (d_topk_pool_ids_out != d_mapped_route)
        Q4_HIP_CHECK(hipMemcpyAsync(d_topk_pool_ids_out, d_h_pool_ids_pinned,
                                    sizeof(int32_t) * (size_t)tk_total, hipMemcpyHostToDevice, stream));
    auto t_h2d1 = std::chrono::steady_clock::now();
    if (cold_trace) {
        auto t_trace2 = std::chrono::steady_clock::now();
        // Bucket by T: decode (T==1) vs prefill (T>1).
        static double acc_d2h[2] = {0, 0}, acc_stage[2] = {0, 0}, acc_prep[2] = {0, 0}, acc_h2d[2] = {0, 0};
        static double acc_T_bucket[2] = {0, 0};
        static double acc_d2h_wait[2] = {0, 0}, acc_d2h_xfer[2] = {0, 0};
        static double acc_pread[2] = {0, 0}, acc_upload[2] = {0, 0};
        static long acc_misses[2] = {0, 0};
        static int n[2] = {0, 0};
        const int bucket = (T == 1) ? 0 : 1;
        acc_d2h[bucket] += std::chrono::duration<double, std::milli>(t_trace1 - t_trace0).count();
        acc_stage[bucket] += std::chrono::duration<double, std::milli>(t_trace2 - t_trace1).count();
        acc_prep[bucket] += std::chrono::duration<double, std::milli>(t_prep1 - t_prep0).count();
        acc_h2d[bucket] += std::chrono::duration<double, std::milli>(t_h2d1 - t_h2d0).count();
        acc_T_bucket[bucket] += static_cast<double>(T);
        acc_d2h_wait[bucket] += d2h_wait_ms;
        acc_d2h_xfer[bucket] += d2h_transfer_ms;
        acc_pread[bucket] += batch_pread_ms;
        acc_upload[bucket] += batch_upload_ms;
        acc_misses[bucket] += batch_misses;
        n[bucket]++;
        if ((n[0] + n[1]) % 40 == 0) {
            fprintf(stderr,
                    "[cold-trace] decode: n=%d Tavg=%.1f d2h=%.3f(wait %.3f+xfer %.3f) prep=%.3f "
                    "pread=%.3f upload=%.3f m=%ld h2d=%.3f stage=%.3f | "
                    "prefill: n=%d Tavg=%.1f d2h=%.3f(wait %.3f+xfer %.3f) prep=%.3f "
                    "pread=%.3f upload=%.3f m=%ld h2d=%.3f stage=%.3f | "
                    "lru hits=%llu misses=%llu evictions=%llu\n",
                    n[0], n[0] ? acc_T_bucket[0] / n[0] : 0.0,
                    n[0] ? acc_d2h[0] / n[0] : 0.0,
                    n[0] ? acc_d2h_wait[0] / n[0] : 0.0, n[0] ? acc_d2h_xfer[0] / n[0] : 0.0,
                    n[0] ? acc_prep[0] / n[0] : 0.0,
                    n[0] ? acc_pread[0] / n[0] : 0.0, n[0] ? acc_upload[0] / n[0] : 0.0,
                    n[0] ? acc_misses[0] / n[0] : 0,
                    n[0] ? acc_h2d[0] / n[0] : 0.0,
                    n[0] ? acc_stage[0] / n[0] : 0.0,
                    n[1], n[1] ? acc_T_bucket[1] / n[1] : 0.0,
                    n[1] ? acc_d2h[1] / n[1] : 0.0,
                    n[1] ? acc_d2h_wait[1] / n[1] : 0.0, n[1] ? acc_d2h_xfer[1] / n[1] : 0.0,
                    n[1] ? acc_prep[1] / n[1] : 0.0,
                    n[1] ? acc_pread[1] / n[1] : 0.0, n[1] ? acc_upload[1] / n[1] : 0.0,
                    n[1] ? acc_misses[1] / n[1] : 0,
                    n[1] ? acc_h2d[1] / n[1] : 0.0,
                    n[1] ? acc_stage[1] / n[1] : 0.0,
                    (unsigned long long)cold_lru.hit_count(), (unsigned long long)cold_lru.miss_count(),
                    (unsigned long long)cold_lru.eviction_count());
        }
    }
    return 1;
}

int Qwen4Model::forward_hidden(const int32_t* tokens, int count, int first_pos, int slot_id, bool save_verify_snaps) {
    if (count < 1 || count > prefill_mega_chunk_size() || first_pos < 0 || first_pos > max_seq_len - count ||
        (save_verify_snaps && count > max_batch_tokens))
        throw std::out_of_range("Qwen4 forward exceeds --max-chunk or --max-seq-len");
    const bool grouped = count > max_batch_tokens;
    const int32_t* h_tokens = tokens;
    int T = std::min(count, max_batch_tokens);
    int start_pos = first_pos;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int inter = cfg.moe_intermediate_size;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    // The same single-layer stage is reused throughout the forward. Start
    // each history upload after the previous attention has finished reading
    // it, overlapping the following MoE and linear layers. Join before QK prep.
    const bool prefetch = kv_copy_stream && count > 1 && first_pos > 0;
    const bool gather_history = kv_gather && count == 1 && first_pos >= cfg.indexer_budget &&
                                !save_verify_snaps && !df2.loaded;
    // The graph and batch paths that normally use d_attn_split are idle here.
    std::span<float> decode_scratch;
    if (count == 1 && !save_verify_snaps && !df2.loaded && d_attn_split)
        decode_scratch = {d_attn_split, (size_t)attn_split_cap_ts * q_heads_loc * 258};
    auto load_history = [&](int fi, hipStream_t dst_stream) {
        const size_t bytes = sizeof(__hip_bfloat16) * (size_t)first_pos * kv_dim;
        Q4_HIP_CHECK(hipMemcpyAsync(d_k_stage, sl.k_mirror[fi], bytes, hipMemcpyHostToDevice, dst_stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_v_stage, sl.v_mirror[fi], bytes, hipMemcpyHostToDevice, dst_stream));
    };
    auto prefetch_history = [&](int fi) {
        if (!prefetch || fi >= (int)sl.k_mirror.size()) return;
        Q4_HIP_CHECK(hipEventRecord(kv_stage_free, stream));
        Q4_HIP_CHECK(hipStreamWaitEvent(kv_copy_stream, kv_stage_free, 0));
        load_history(fi, kv_copy_stream);
        Q4_HIP_CHECK(hipEventRecord(kv_stage_ready, kv_copy_stream));
    };
    prefetch_history(0);

    __hip_bfloat16* cur_hyper = d_hyper;
    __hip_bfloat16* alt_hyper = d_hyper_alt;
    __hip_bfloat16* cur_hc_inj = d_hc_inj;
    __hip_bfloat16* alt_hc_inj = d_hc_inj_alt;

    auto sync_mark = [&](double& accum, hipEvent_t ev0, hipEvent_t ev1) {
        if (!profile_stages) return;
        Q4_HIP_CHECK(hipEventRecord(ev1, stream));
        Q4_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        Q4_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        accum += ms;
    };
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    if (profile_stages) {
        Q4_HIP_CHECK(hipEventCreate(&ev0));
        Q4_HIP_CHECK(hipEventCreate(&ev1));
        prof.steps++;
    }
    auto mark_start = [&]() {
        if (profile_stages) Q4_HIP_CHECK(hipEventRecord(ev0, stream));
    };

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject, bool fuse_prev_inject = false) {
        mark_start();
        const int gemv_max_t = rocm_is_wave64() ? 4 : 8;
        if (T <= gemv_max_t && fast_fp8 && w.down_fp4.fp4 && w.up_fp4.fp4 && hc == 4 && D == 2048 && (cfg.hc_lowrank % 16) == 0 && cfg.hc_lowrank <= 512) {
            __hip_bfloat16* next_inj = compute_inject ? (fuse_prev_inject ? alt_hc_inj : cur_hc_inj) : nullptr;
            launch_qwen4_hc_rmsnorm_down_silu_inj_nvfp4(
                cur_hyper, fuse_prev_inject ? alt_hyper : nullptr,
                w.hc_norm, w.down_fp4.fp4, w.down_fp4.sc,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hyper_norm, d_hc_down, next_inj,
                T, hc, D, cfg.hc_lowrank, cfg.rms_norm_eps, 1.0f / (float)hc, stream,
                fuse_prev_inject ? d_sub_out : nullptr,
                fuse_prev_inject ? cur_hc_inj : nullptr,
                w.down_fp4.global_scale);
            if (fuse_prev_inject) {
                std::swap(cur_hyper, alt_hyper);
                if (compute_inject) std::swap(cur_hc_inj, alt_hc_inj);
            }
            launch_qwen4_hc_up_mix_nvfp4(
                d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_hyper_norm, d_mixed,
                T, hc, D, cfg.hc_lowrank, stream,
                w.up_fp4.global_scale);
        } else if (T <= gemv_max_t && !fast_fp8 && (D % 8) == 0 && (cfg.hc_lowrank % 8) == 0) {
            __hip_bfloat16* next_inj = compute_inject ? (fuse_prev_inject ? alt_hc_inj : cur_hc_inj) : nullptr;
            launch_qwen4_hc_rmsnorm_down_silu_inj(
                cur_hyper, fuse_prev_inject ? alt_hyper : nullptr,
                w.hc_norm, w.input_mix_weight_down,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hyper_norm, d_hc_down, next_inj,
                T, hc, D, cfg.hc_lowrank, cfg.rms_norm_eps, 1.0f / (float)hc, stream,
                fuse_prev_inject ? d_sub_out : nullptr,
                fuse_prev_inject ? cur_hc_inj : nullptr);
            if (fuse_prev_inject) {
                std::swap(cur_hyper, alt_hyper);
                if (compute_inject) std::swap(cur_hc_inj, alt_hc_inj);
            }
            launch_qwen4_hc_up_mix(
                d_hc_down, w.input_mix_weight_up, d_hyper_norm, d_mixed,
                T, hc, D, cfg.hc_lowrank, stream);
        } else {
            if (fuse_prev_inject) {
                launch_qwen4_hc_inject_rmsnorm(cur_hyper, d_sub_out, cur_hc_inj, w.hc_norm, d_hyper_norm, T, hc, D, cfg.rms_norm_eps, stream);
            } else {
                launch_qwen4_rmsnorm(cur_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            }
            if (compute_inject && w.down_inj_swz && T >= 8 && T <= 128 && (hc_D % 512) == 0) {
                launch_qwen4_hc_down_silu_inj_mfma(
                    d_hyper_norm, w.down_inj_swz, d_hc_down_part, d_hc_down, cur_hc_inj,
                    T, hc, D, cfg.hc_lowrank, 1.0f / (float)hc, stream);
            } else if (compute_inject && w.down_inj_weight) {
                int n_pad = (cfg.hc_lowrank + hc + 15) & ~15;
                gemm_bf16(T, n_pad, hc_D, d_hyper_norm, w.down_inj_weight, d_hc_down_inj);
                launch_qwen4_hc_silu_scale_split_inj(d_hc_down_inj, d_hc_down, cur_hc_inj, T, cfg.hc_lowrank, hc, 1.0f / (float)hc, stream, n_pad);
            } else {
                linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
                launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
                if (compute_inject) {
                    gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, cur_hc_inj);
                }
            }
            if (w.up_swz_weight && hc == 4 && (D % 16) == 0 && (cfg.hc_lowrank % 32) == 0 && T >= 8 && T <= 128) {
                launch_qwen4_hc_up_mix_mfma(d_hc_down, w.up_swz_weight, d_hyper_norm, d_mixed, T, hc, D, cfg.hc_lowrank, stream);
            } else {
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            }
        }
        sync_mark(prof.hc_ms, ev0, ev1);
    };

    auto run_layer = [&](int l) {
        const auto& lw = layers[l];

        if (l == 0 || (grouped && lw.ple.present))
            Q4_HIP_CHECK(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * T, hipMemcpyHostToDevice, stream));
        if (l == 0) {
            launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
            launch_qwen4_repeat_hc(d_embed, cur_hyper, T, hc, D, stream);
        }

        if (lw.ple.present) {
            mark_start();
            if (ple_nvme_enabled) {
                stage_ple_nvme(lw.ple, h_tokens, T, &slot_id, 1, T);
                launch_qwen4_ple_dequant_staged(lw.ple.d_staged, T * 16,
                                                lw.ple.ngram_weight_scale, d_ple_emb, stream);
                launch_qwen4_ple_update_hist(d_tokens, T, sl.ple_tok_hist, stream);
            } else {
                launch_qwen4_ple_ngram_lookup(
                    d_tokens, T, cfg.eos_token_id, sl.ple_tok_hist,
                    lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                    lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                    d_ple_emb, stream);
            }
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(cur_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_bf16_add_inplace(cur_hyper, d_ple_gv, T * hc_D, stream);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, cur_hyper, lw.ple.conv1d_w, sl.ple_conv_state, cur_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream,
                save_verify_snaps ? sl.verify_ple_conv_snaps : nullptr);
            sync_mark(prof.ple_ms, ev0, ev1);
        }

        run_hc_pre(lw.attn_hc, true);
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __hip_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_HIP_CHECK(hipMemcpyAsync(dst, d_mixed, sizeof(__hip_bfloat16) * (size_t)T * D,
                                                hipMemcpyDeviceToDevice, stream));
                }
            }
        }

        if (lw.is_linear) {
            mark_start();
            bool projected_conv = false;
            const int gemv_max_t = rocm_is_wave64() ? 4 : 8;
            if (T <= gemv_max_t && !fast_fp8 && (D % 8) == 0) {
                launch_qwen4_bf16_gemv_4way(
                    d_mixed,
                    lw.lin_in_proj_qkv, lin_conv_dim, d_lin_qkv,
                    lw.lin_in_proj_z, val_dim, d_lin_z,
                    lw.lin_in_proj_a, lin_vh_loc, d_lin_a,
                    lw.lin_in_proj_b, lin_vh_loc, d_lin_b,
                    T, D, stream);
            } else if (T <= gemv_max_t && fast_fp8 && lw.lin_qkv_fp4.fp4 && lw.lin_z_fp4.fp4 && (D % 32) == 0) {
                launch_qwen4_nvfp4_gemv_4way(
                    d_mixed,
                    lw.lin_qkv_fp4.fp4, lw.lin_qkv_fp4.sc, lin_conv_dim, d_lin_qkv,
                    lw.lin_z_fp4.fp4, lw.lin_z_fp4.sc, val_dim, d_lin_z,
                    nullptr, nullptr, lw.lin_in_proj_a, lin_vh_loc, d_lin_a,
                    nullptr, nullptr, lw.lin_in_proj_b, lin_vh_loc, d_lin_b,
                    T, D, stream,
                    lw.lin_qkv_fp4.global_scale, lw.lin_z_fp4.global_scale, 1.0f, 1.0f);
            } else if (lw.lin_in_proj_qkvzab) {
                int n_tot = lin_conv_dim + val_dim + 2 * lin_vh_loc;
                gemm_bf16(T, n_tot, D, d_mixed, lw.lin_in_proj_qkvzab, d_lin_qkvzab);
                if (!save_verify_snaps && lin_conv_dim == 8192 && val_dim == 4096 && lin_vh_loc == 32 &&
                    cfg.linear_conv_kernel_dim == 4) {
                    projected_conv = try_qwen4_projected_conv_gfx1100(
                        d_lin_qkvzab, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx],
                        d_lin_qkv_conv, d_lin_z, d_lin_a, d_lin_b, T, stream);
                }
                if (!projected_conv)
                    launch_qwen4_split_4way(d_lin_qkvzab, d_lin_qkv, lin_conv_dim, d_lin_z, val_dim,
                                            d_lin_a, lin_vh_loc, d_lin_b, lin_vh_loc, T, stream);
            } else {
                linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
                linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z);
                gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
                gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, d_lin_b);
            }
            sync_mark(prof.lin_proj_ms, ev0, ev1);

            mark_start();
            if (!projected_conv)
                launch_qwen4_causal_conv1d_silu(
                    d_lin_qkv, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], d_lin_qkv_conv,
                    T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream,
                    save_verify_snaps ? sl.verify_conv_snaps[lw.linear_idx] : nullptr);
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            if (!save_verify_snaps && T >= 64 && cfg.linear_value_head_dim == 128 && qwen4_rocm_supports_chunked_deltanet_prefill()) {
                constexpr int C = 64;
                const int H = lin_vh_loc;
                const int HD = 128;
                const int nc = T / C;
                const int T_chunks = nc * C;
                const int HB = H * nc;
                float* S_ptr = sl.lin_ssm_state[lw.linear_idx];

                launch_qwen4_deltanet_chunk_prep(
                    d_lin_qkv_conv, d_lin_a, d_lin_b, lw.lin_A_log, lw.lin_dt_bias,
                    d_dn_Q, d_dn_K, d_dn_Qs, d_dn_Ks, d_dn_Kbg, d_dn_Vb, d_dn_G, d_dn_Glast, d_dn_beta,
                    T_chunks, lin_kh_loc, H, HD, C, stream);

                const float one = 1.0f, zero = 0.0f;
                const long long s_CD = (long long)C * HD;
                const long long s_CC = (long long)C * C;

                Q4_HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                    hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, C, C, HD,
                    &one, d_dn_K, HIP_R_16BF, HD, s_CD, d_dn_K, HIP_R_16BF, HD, s_CD,
                    &zero, d_dn_A, HIP_R_32F, C, s_CC, HB,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                Q4_HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                    hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N, C, C, HD,
                    &one, d_dn_K, HIP_R_16BF, HD, s_CD, d_dn_Q, HIP_R_16BF, HD, s_CD,
                    &zero, d_dn_M, HIP_R_32F, C, s_CC, HB,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

                launch_qwen4_deltanet_chunk_wy_solve(d_dn_A, d_dn_M, d_dn_Twy, d_dn_M_bf16, d_dn_G, d_dn_beta, H, nc, C, stream);

                __hip_bfloat16* d_dn_W = d_dn_Q;
                __hip_bfloat16* d_dn_U = d_dn_K;
                __hip_bfloat16* d_dn_O = d_dn_Vb;
                Q4_HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                    hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N, HD, C, C,
                    &one, d_dn_Kbg, HIP_R_16BF, HD, s_CD, d_dn_Twy, HIP_R_16BF, C, s_CC,
                    &zero, d_dn_W, HIP_R_16BF, HD, s_CD, HB,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                Q4_HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                    hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N, HD, C, C,
                    &one, d_dn_Vb, HIP_R_16BF, HD, s_CD, d_dn_Twy, HIP_R_16BF, C, s_CC,
                    &zero, d_dn_U, HIP_R_16BF, HD, s_CD, HB,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

                launch_qwen4_deltanet_recurrence_gfx950(
                    S_ptr, d_dn_U, d_dn_O, d_dn_W, d_dn_Qs, d_dn_Ks, d_dn_Glast, H, nc, stream);

                Q4_HIPBLAS_CHECK(hipblasGemmStridedBatchedEx(
                    hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N, HD, C, C,
                    &one, d_dn_U, HIP_R_16BF, HD, s_CD, d_dn_M_bf16, HIP_R_16BF, C, s_CC,
                    &one, d_dn_O, HIP_R_16BF, HD, s_CD, HB,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

                launch_qwen4_deltanet_chunk_out_rmsnorm_gated(
                    d_dn_O, d_lin_z, lw.lin_norm_w, d_lin_out,
                    T_chunks, H, HD, cfg.rms_norm_eps, use_sig, stream);

                int rem = T - T_chunks;
                if (rem > 0) {
                    launch_qwen4_gated_delta_rule(
                        d_lin_qkv_conv + (size_t)T_chunks * lin_conv_dim,
                        d_lin_a + (size_t)T_chunks * H,
                        d_lin_b + (size_t)T_chunks * H,
                        lw.lin_A_log, lw.lin_dt_bias,
                        S_ptr,
                        d_lin_out + (size_t)T_chunks * val_dim,
                        rem, lin_kh_loc, H, HD, stream, nullptr);
                    launch_qwen4_rmsnorm_gated(
                        d_lin_out + (size_t)T_chunks * val_dim,
                        d_lin_z + (size_t)T_chunks * val_dim,
                        lw.lin_norm_w,
                        d_lin_out + (size_t)T_chunks * val_dim,
                        rem * H, HD, cfg.rms_norm_eps, use_sig, stream);
                }
            } else {
                if (save_verify_snaps && !sl.verify_lin_qkv_conv.empty() && T <= 8) {
                    Q4_HIP_CHECK(hipMemcpyAsync(sl.verify_lin_qkv_conv[lw.linear_idx], d_lin_qkv_conv,
                                                sizeof(__hip_bfloat16) * (size_t)T * lin_conv_dim, hipMemcpyDeviceToDevice, stream));
                    Q4_HIP_CHECK(hipMemcpyAsync(sl.verify_lin_a[lw.linear_idx], d_lin_a,
                                                sizeof(__hip_bfloat16) * (size_t)T * lin_vh_loc, hipMemcpyDeviceToDevice, stream));
                    Q4_HIP_CHECK(hipMemcpyAsync(sl.verify_lin_b[lw.linear_idx], d_lin_b,
                                                sizeof(__hip_bfloat16) * (size_t)T * lin_vh_loc, hipMemcpyDeviceToDevice, stream));
                }
                launch_qwen4_gated_delta_rule(
                    d_lin_qkv_conv, d_lin_a, d_lin_b, lw.lin_A_log, lw.lin_dt_bias,
                    sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                    T, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream,
                    save_verify_snaps ? sl.verify_ssm_snaps[lw.linear_idx] : nullptr,
                    {d_lin_qkvzab, size_t(T) * (lin_conv_dim + val_dim + 2 * lin_vh_loc)});
                launch_qwen4_rmsnorm_gated(
                    d_lin_out, d_lin_z, lw.lin_norm_w, d_lin_out,
                    T * lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);
            }
            sync_mark(prof.deltanet_ms, ev0, ev1);

            mark_start();
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
            sync_mark(prof.lin_proj_ms, ev0, ev1);
        } else {
            mark_start();
            const int gemv_max_t = rocm_is_wave64() ? 4 : 8;
            if (T <= gemv_max_t && !fast_fp8 && (D % 8) == 0) {
                launch_qwen4_bf16_gemv_4way(
                    d_mixed,
                    lw.attn_q_proj, q_dim * 2, d_attn_qproj,
                    lw.attn_k_proj, kv_dim, d_attn_k,
                    lw.attn_v_proj, kv_dim, d_attn_v,
                    lw.idx_qk_proj, idx_qk_dim, d_idx_qk,
                    T, D, stream);
            } else if (T <= gemv_max_t && fast_fp8 && lw.attn_q_fp4.fp4 && lw.attn_k_fp4.fp4 && lw.attn_v_fp4.fp4 && lw.idx_qk_fp4.fp4 && (D % 32) == 0) {
                launch_qwen4_nvfp4_gemv_4way(
                    d_mixed,
                    lw.attn_q_fp4.fp4, lw.attn_q_fp4.sc, q_dim * 2, d_attn_qproj,
                    lw.attn_k_fp4.fp4, lw.attn_k_fp4.sc, kv_dim, d_attn_k,
                    lw.attn_v_fp4.fp4, lw.attn_v_fp4.sc, nullptr, kv_dim, d_attn_v,
                    lw.idx_qk_fp4.fp4, lw.idx_qk_fp4.sc, nullptr, idx_qk_dim, d_idx_qk,
                    T, D, stream,
                    lw.attn_q_fp4.global_scale, lw.attn_k_fp4.global_scale, lw.attn_v_fp4.global_scale, lw.idx_qk_fp4.global_scale);
            } else if (lw.attn_qkvi_proj) {
                int n_tot = q_dim * 2 + 2 * kv_dim + idx_qk_dim;
                gemm_bf16(T, n_tot, D, d_mixed, lw.attn_qkvi_proj, d_attn_qkvi);
                launch_qwen4_split_4way(d_attn_qkvi, d_attn_qproj, q_dim * 2, d_attn_k, kv_dim,
                                        d_attn_v, kv_dim, d_idx_qk, idx_qk_dim, T, stream);
            } else {
                linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
                linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);
            }
            sync_mark(prof.full_proj_ms, ev0, ev1);

            mark_start();
            // QK prep writes only the new rows, at their absolute positions.
            // Sparse decode defers the history read until the selector has run.
            __hip_bfloat16* kc = sl.k_cache[lw.full_idx];
            __hip_bfloat16* vc = sl.v_cache[lw.full_idx];
            if (kv_stream) {
                kc = d_k_stage; vc = d_v_stage;
                if (!gather_history && start_pos == first_pos && first_pos > 0) {
                    if (prefetch) Q4_HIP_CHECK(hipStreamWaitEvent(stream, kv_stage_ready, 0));
                    else load_history(lw.full_idx, stream);
                }
            }
            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_attn_qk_prep_and_cache_fp8(
                    d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate,
                    sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                    sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                    T, start_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
            } else {
                launch_qwen4_attn_qk_prep_and_cache(
                    d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate, kc, vc,
                    T, start_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
            }
            if (kv_stream) {
                const size_t row = (size_t)kv_heads_loc * cfg.head_dim;
                Q4_HIP_CHECK(hipMemcpyAsync(sl.k_mirror[lw.full_idx] + row * (size_t)start_pos,
                    kc + row * (size_t)start_pos, sizeof(__hip_bfloat16) * row * (size_t)T, hipMemcpyDeviceToHost, stream));
                Q4_HIP_CHECK(hipMemcpyAsync(sl.v_mirror[lw.full_idx] + row * (size_t)start_pos,
                    vc + row * (size_t)start_pos, sizeof(__hip_bfloat16) * row * (size_t)T, hipMemcpyDeviceToHost, stream));
            }
            launch_qwen4_qsa_prep_and_compress(
                d_idx_qk, lw.idx_q_norm, lw.idx_k_norm,
                d_idx_q, sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                T, start_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, stream,
                save_verify_snaps ? sl.verify_qsa_tail_snaps[lw.full_idx] : nullptr);
            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_sparse_attn_fp8(
                    d_attn_q, d_attn_gate,
                    sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                    sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel, d_attn_out,
                    T, start_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream);
            } else {
                launch_qwen4_sparse_attn(
                    d_attn_q, d_attn_gate, kc, vc,
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel, d_attn_out,
                    T, start_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream, gather_history ? &sl.mapped_kv[lw.full_idx] : nullptr, decode_scratch);
            }
            if (start_pos + T == first_pos + count) prefetch_history(lw.full_idx + 1);
            sync_mark(prof.full_attn_ms, ev0, ev1);

            mark_start();
            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
            sync_mark(prof.full_proj_ms, ev0, ev1);
        }

        run_hc_pre(lw.mlp_hc, true, true);

        mark_start();
        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        const bool use_expert_pool = (expert_pool_ != nullptr && tp_size == 1 && expert_pool_->has_peer_for_layer(l));
        const bool mapped = !use_expert_pool && T == 1 && lw.moe_cold && !lw.moe_is_fp8 && d_mapped_route && !save_verify_snaps && !df2.loaded;
        auto* route_ids = mapped ? d_mapped_route : d_topk_ids;
        launch_qwen4_moe_router(d_router_logits, route_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
        bool pool_remote_ok = false;
        bool pool_shared_done = false;
        if (use_expert_pool) {
            const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
            const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
            h_pool_act_in_.resize(act_elems);
            h_pool_ids_.resize(route_elems);
            h_pool_wts_.resize(route_elems);
            h_pool_out_.resize(act_elems);
            Q4_HIP_CHECK(hipMemcpyAsync(h_pool_act_in_.data(), d_mixed, act_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(h_pool_ids_.data(), route_ids, route_elems * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(h_pool_wts_.data(), d_topk_weights, route_elems * sizeof(float), hipMemcpyDeviceToHost, stream));
            Q4_HIP_CHECK(hipStreamSynchronize(stream));
            uint64_t pool_seq = expert_pool_->submit_async(l, T, K, h_pool_act_in_.data(), h_pool_ids_.data(), h_pool_wts_.data());
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj, lw.shared_up_fp4, d_shared_up);
            launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
            linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
            gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
            pool_shared_done = true;
            if (expert_pool_->await_or_fallback(pool_seq, h_pool_out_.data(), expert_pool_deadline_ms_)) {
                Q4_HIP_CHECK(hipMemcpyAsync(d_sub_out, h_pool_out_.data(), act_elems * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
                launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
                launch_qwen4_hc_inject(cur_hyper, d_sub_out, cur_hc_inj, cur_hyper, T, hc, D, stream);
                pool_remote_ok = true;
                sync_mark(prof.moe_ms, ev0, ev1);
            }
        }
        if (pool_remote_ok) {
        } else if (lw.moe_cold) {
            auto* pool_ids = mapped ? d_mapped_route : d_topk_pool_ids;
            stage_cold_moe(lw, l, T, route_ids, pool_ids);
            if (T <= 8 && (D % 32) == 0 && (inter % 32) == 0 && (sh_inter % 8) == 0) {
                if (lw.moe_is_fp8) {
                    launch_qwen4_moe_shared_fp8(
                        d_mixed, pool_ids, d_topk_weights,
                        pool_w_gate, reinterpret_cast<const float*>(pool_w_gate_sc),
                        pool_w_up,   reinterpret_cast<const float*>(pool_w_up_sc),
                        pool_w_down, reinterpret_cast<const float*>(pool_w_down_sc),
                        lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                        d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                        cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, 0, cold_pool_slots,
                        fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                        fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                        fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
                } else {
                    launch_qwen4_moe_shared_nvfp4(
                        d_mixed, pool_ids, d_topk_weights,
                        pool_w_gate, pool_w_gate_sc, pool_w_gate_gs,
                        pool_w_up,   pool_w_up_sc,   pool_w_up_gs,
                        pool_w_down, pool_w_down_sc, pool_w_down_gs,
                        lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                        d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                        cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, 0, cold_pool_slots);
                }
            } else if (T >= 32) {
                if (lw.moe_is_fp8) {
                    launch_qwen4_moe_fp8_prefill(
                        d_mixed, pool_ids, d_topk_weights,
                        pool_w_gate, reinterpret_cast<const float*>(pool_w_gate_sc),
                        pool_w_up,   reinterpret_cast<const float*>(pool_w_up_sc),
                        pool_w_down, reinterpret_cast<const float*>(pool_w_down_sc),
                        d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                        d_moe_sorted_tk, d_moe_tk_to_sorted,
                        d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                        d_sub_out, T, cold_pool_slots, D, inter, K, stream, 0, cold_pool_slots, d_moe_tile_buf);
                } else {
                    launch_qwen4_moe_nvfp4_prefill(
                        d_mixed, pool_ids, d_topk_weights,
                        pool_w_gate, pool_w_gate_sc, pool_w_gate_gs,
                        pool_w_up,   pool_w_up_sc,   pool_w_up_gs,
                        pool_w_down, pool_w_down_sc, pool_w_down_gs,
                        d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                        d_moe_sorted_tk, d_moe_tk_to_sorted,
                        d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                        d_sub_out, T, cold_pool_slots, D, inter, K, stream, 0, cold_pool_slots, d_moe_tile_buf,
                        static_cast<int>(cold_unique.size()));
                }
            } else {
                if (lw.moe_is_fp8) {
                    launch_qwen4_moe_fp8(
                        d_mixed, pool_ids, d_topk_weights,
                        pool_w_gate, reinterpret_cast<const float*>(pool_w_gate_sc),
                        pool_w_up,   reinterpret_cast<const float*>(pool_w_up_sc),
                        pool_w_down, reinterpret_cast<const float*>(pool_w_down_sc),
                        d_moe_act, d_sub_out, T, D, inter, K, stream, 0, cold_pool_slots);
                } else {
                    launch_qwen4_moe_nvfp4(
                        d_mixed, pool_ids, d_topk_weights,
                        pool_w_gate, pool_w_gate_sc, pool_w_gate_gs,
                        pool_w_up,   pool_w_up_sc,   pool_w_up_gs,
                        pool_w_down, pool_w_down_sc, pool_w_down_gs,
                        d_moe_act, d_sub_out, T, D, inter, K, stream, 0, cold_pool_slots);
                }
            }
            sync_mark(prof.moe_ms, ev0, ev1);
        } else if (T <= 8 && (D % 32) == 0 && (inter % 32) == 0 && (sh_inter % 8) == 0) {
            if (lw.moe_is_fp8) {
                launch_qwen4_moe_shared_fp8(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                    lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                    lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                    lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                    d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                    cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, e_start_loc, e_count_loc,
                    fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                    fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                    fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
            } else {
                launch_qwen4_moe_shared_nvfp4(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                    lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                    lw.w_down, lw.w_down_sc, lw.w_down_gs,
                    lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                    d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                    cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, e_start_loc, e_count_loc,
                    fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                    fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                    fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
            }
            sync_mark(prof.moe_ms, ev0, ev1);
        } else {
            if (T >= 32) {
                if (lw.moe_is_fp8) {
                    launch_qwen4_moe_fp8_prefill(
                        d_mixed, d_topk_ids, d_topk_weights,
                        lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                        lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                        lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                        d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                        d_moe_sorted_tk, d_moe_tk_to_sorted,
                        d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                        d_sub_out, T, E, D, inter, K, stream, e_start_loc, e_count_loc, d_moe_tile_buf);
                } else {
                    launch_qwen4_moe_nvfp4_prefill(
                        d_mixed, d_topk_ids, d_topk_weights,
                        lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                        lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                        lw.w_down, lw.w_down_sc, lw.w_down_gs,
                        d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                        d_moe_sorted_tk, d_moe_tk_to_sorted,
                        d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                        d_sub_out, T, E, D, inter, K, stream, e_start_loc, e_count_loc, d_moe_tile_buf);
                }
            } else {
                if (lw.moe_is_fp8) {
                    launch_qwen4_moe_fp8(
                        d_mixed, d_topk_ids, d_topk_weights,
                        lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                        lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                        lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                        d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
                } else {
                    launch_qwen4_moe_nvfp4(
                        d_mixed, d_topk_ids, d_topk_weights,
                        lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                        lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                        lw.w_down, lw.w_down_sc, lw.w_down_gs,
                        d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
                }
            }
            sync_mark(prof.moe_ms, ev0, ev1);
        }

        // Shared expert + HC inject: the fused kernel (T<=8 resident, or any cold
        // T<=8) already folds both in; run them separately only when the routed
        // MoE launch above did not (cold middle path and resident middle path).
        if (!pool_remote_ok && !(T <= 8 && (D % 32) == 0 && (inter % 32) == 0 && (sh_inter % 8) == 0)) {
            mark_start();
            if (pool_shared_done) {
                launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
            } else if (T <= 8 && !fast_fp8 && (D % 8) == 0 && (sh_inter % 8) == 0) {
                launch_qwen4_shared_gate_up_swiglu(
                    d_mixed, lw.shared_gate_proj, lw.shared_up_proj, lw.shared_expert_gate,
                    d_shared_gate, d_shared_glogit, T, sh_inter, D, stream);
                launch_qwen4_shared_down_add(
                    d_shared_gate, lw.shared_down_proj, d_shared_glogit, d_sub_out,
                    T, D, sh_inter, stream);
            } else {
                linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
                linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj, lw.shared_up_fp4, d_shared_up);
                launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
                linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
                gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
                launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
            }
            sync_mark(prof.shared_ms, ev0, ev1);

            mark_start();
            launch_qwen4_hc_inject(cur_hyper, d_sub_out, cur_hc_inj, cur_hyper, T, hc, D, stream);
            sync_mark(prof.hc_ms, ev0, ev1);
        }

        if (df2.loaded && d_aux_taps && tap_mode != 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l) {
                    __hip_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    if (tap_mode == 0) {
                        launch_qwen4_hc_mean(cur_hyper, dst, T, hc, D, stream);
                    } else {
                        for (int t = 0; t < T; ++t) {
                            Q4_HIP_CHECK(hipMemcpyAsync(dst + (size_t)t * D, cur_hyper + (size_t)t * hc_D,
                                                        sizeof(__hip_bfloat16) * D, hipMemcpyDeviceToDevice, stream));
                        }
                    }
                }
            }
        }
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        if (!grouped) {
            run_layer(l);
            continue;
        }
        // Advance each layer in causal order. Its linear recurrence, PLE
        // history and KV prefix carry over to the next chunk in place.
        for (int off = 0; off < count; off += max_batch_tokens) {
            start_pos = first_pos + off;
            T = std::min(max_batch_tokens, count - off);
            h_tokens = tokens + off;
            auto* state = off == 0 ? d_hyper : d_prefill_hyper + (size_t)(off - max_batch_tokens) * hc_D;
            cur_hyper = state;
            alt_hyper = d_hyper_alt;
            cur_hc_inj = d_hc_inj;
            alt_hc_inj = d_hc_inj_alt;
            run_layer(l);
            // A tail of 1..4 tokens can swap buffers in the fused HC path.
            if (cur_hyper != state) {
                Q4_HIP_CHECK(hipMemcpyAsync(state, cur_hyper, (size_t)T * hc_D * sizeof(__hip_bfloat16),
                                             hipMemcpyDeviceToDevice, stream));
                cur_hyper = state;
            }
        }
    }
    // Only the final chunk needs logits. All chunks have already committed
    // their attention, convolution and recurrent state.
    run_hc_pre(final_hc, false);
    if (!save_verify_snaps && slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
        slot_prefilled_pos[slot_id] = start_pos + T;
    }
    if (profile_stages) {
        (void)hipEventDestroy(ev0);
        (void)hipEventDestroy(ev1);
    }
    return T;
}

void Qwen4Model::forward_decode_step_gpu(int slot_id) {
    const int T = 1;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int inter = cfg.moe_intermediate_size;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    __hip_bfloat16* cur_hyper = d_hyper;
    __hip_bfloat16* alt_hyper = d_hyper_alt;
    __hip_bfloat16* cur_hc_inj = d_hc_inj;
    __hip_bfloat16* alt_hc_inj = d_hc_inj_alt;
    launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
    launch_qwen4_repeat_hc(d_embed, cur_hyper, T, hc, D, stream);

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject, bool fuse_prev_inject = false) {
        if (fast_fp8 && w.down_fp4.fp4 && w.up_fp4.fp4 && hc == 4 && D == 2048 && (cfg.hc_lowrank % 16) == 0 && cfg.hc_lowrank <= 512) {
            __hip_bfloat16* next_inj = compute_inject ? (fuse_prev_inject ? alt_hc_inj : cur_hc_inj) : nullptr;
            launch_qwen4_hc_rmsnorm_down_silu_inj_nvfp4(
                cur_hyper, fuse_prev_inject ? alt_hyper : nullptr,
                w.hc_norm, w.down_fp4.fp4, w.down_fp4.sc,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hyper_norm, d_hc_down, next_inj,
                T, hc, D, cfg.hc_lowrank, cfg.rms_norm_eps, 1.0f / (float)hc, stream,
                fuse_prev_inject ? d_sub_out : nullptr,
                fuse_prev_inject ? cur_hc_inj : nullptr,
                w.down_fp4.global_scale);
            if (fuse_prev_inject) {
                std::swap(cur_hyper, alt_hyper);
                if (compute_inject) std::swap(cur_hc_inj, alt_hc_inj);
            }
            launch_qwen4_hc_up_mix_nvfp4(
                d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_hyper_norm, d_mixed,
                T, hc, D, cfg.hc_lowrank, stream,
                w.up_fp4.global_scale);
        } else if (!fast_fp8 && (D % 8) == 0 && (cfg.hc_lowrank % 8) == 0) {
            __hip_bfloat16* next_inj = compute_inject ? (fuse_prev_inject ? alt_hc_inj : cur_hc_inj) : nullptr;
            launch_qwen4_hc_rmsnorm_down_silu_inj(
                cur_hyper, fuse_prev_inject ? alt_hyper : nullptr,
                w.hc_norm, w.input_mix_weight_down,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hyper_norm, d_hc_down, next_inj,
                T, hc, D, cfg.hc_lowrank, cfg.rms_norm_eps, 1.0f / (float)hc, stream,
                fuse_prev_inject ? d_sub_out : nullptr,
                fuse_prev_inject ? cur_hc_inj : nullptr);
            if (fuse_prev_inject) {
                std::swap(cur_hyper, alt_hyper);
                if (compute_inject) std::swap(cur_hc_inj, alt_hc_inj);
            }
            launch_qwen4_hc_up_mix(
                d_hc_down, w.input_mix_weight_up, d_hyper_norm, d_mixed,
                T, hc, D, cfg.hc_lowrank, stream);
        } else {
            if (fuse_prev_inject) {
                launch_qwen4_hc_inject(cur_hyper, d_sub_out, cur_hc_inj, cur_hyper, T, hc, D, stream);
            }
            launch_qwen4_rmsnorm(cur_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
            launch_qwen4_hc_silu_scale(d_hc_down, cfg.hc_lowrank, 1.0f / (float)hc, stream);
            if (w.up_swz_weight && hc == 4 && (D % 16) == 0 && (cfg.hc_lowrank % 32) == 0 && T >= 8 && T <= 128) {
                launch_qwen4_hc_up_mix_mfma(d_hc_down, w.up_swz_weight, d_hyper_norm, d_mixed, T, hc, D, cfg.hc_lowrank, stream);
            } else {
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            }
            if (compute_inject) {
                gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, cur_hc_inj);
            }
        }
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];
        if (lw.ple.present) {
            if (ple_nvme_enabled) {
                throw std::runtime_error("PLE NVMe staging: graph-captured decode step "
                                         "reached with staging active (graphs must be off)");
            }
            launch_qwen4_ple_ngram_lookup(
                d_tokens, T, cfg.eos_token_id, sl.ple_tok_hist,
                lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                d_ple_emb, stream);
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(cur_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_bf16_add_inplace(cur_hyper, d_ple_gv, hc_D, stream);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, cur_hyper, lw.ple.conv1d_w, sl.ple_conv_state, cur_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream, nullptr);
        }

        run_hc_pre(lw.attn_hc, true);
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __hip_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_HIP_CHECK(hipMemcpyAsync(dst, d_mixed, sizeof(__hip_bfloat16) * (size_t)D,
                                                hipMemcpyDeviceToDevice, stream));
                }
            }
        }

        if (lw.is_linear) {
            if (!fast_fp8 && (D % 8) == 0) {
                launch_qwen4_bf16_gemv_4way(
                    d_mixed,
                    lw.lin_in_proj_qkv, lin_conv_dim, d_lin_qkv,
                    lw.lin_in_proj_z, val_dim, d_lin_z,
                    lw.lin_in_proj_a, lin_vh_loc, d_lin_a,
                    lw.lin_in_proj_b, lin_vh_loc, d_lin_b,
                    T, D, stream);
            } else if (fast_fp8 && lw.lin_qkv_fp4.fp4 && lw.lin_z_fp4.fp4 && (D % 32) == 0) {
                launch_qwen4_nvfp4_gemv_4way(
                    d_mixed,
                    lw.lin_qkv_fp4.fp4, lw.lin_qkv_fp4.sc, lin_conv_dim, d_lin_qkv,
                    lw.lin_z_fp4.fp4, lw.lin_z_fp4.sc, val_dim, d_lin_z,
                    nullptr, nullptr, lw.lin_in_proj_a, lin_vh_loc, d_lin_a,
                    nullptr, nullptr, lw.lin_in_proj_b, lin_vh_loc, d_lin_b,
                    T, D, stream,
                    lw.lin_qkv_fp4.global_scale, lw.lin_z_fp4.global_scale, 1.0f, 1.0f);
            } else {
                linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
                linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z);
                gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
                gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, d_lin_b);
            }
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            if (cfg.linear_value_head_dim == 128 && cfg.linear_conv_kernel_dim == 4 &&
                (lin_vh_loc % lin_kh_loc) == 0 && rocm_is_wave64()) {
                launch_qwen4_deltanet_fused_c1(
                    d_lin_qkv, d_lin_z, d_lin_a, d_lin_b,
                    lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx],
                    lw.lin_A_log, lw.lin_dt_bias, sl.lin_ssm_state[lw.linear_idx],
                    lw.lin_norm_w, d_lin_out,
                    lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim,
                    cfg.rms_norm_eps, use_sig, stream,
                    reinterpret_cast<float*>(d_lin_qkv_conv));
            } else {
                launch_qwen4_causal_conv1d_silu(
                    d_lin_qkv, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], d_lin_qkv_conv,
                    T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream);
                launch_qwen4_gated_delta_rule(
                    d_lin_qkv_conv, d_lin_a, d_lin_b, lw.lin_A_log, lw.lin_dt_bias,
                    sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                    T, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream);
                launch_qwen4_rmsnorm_gated(
                    d_lin_out, d_lin_z, lw.lin_norm_w, d_lin_out,
                    lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);
            }
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
        } else {
            if (!fast_fp8 && (D % 8) == 0) {
                launch_qwen4_bf16_gemv_4way(
                    d_mixed,
                    lw.attn_q_proj, q_dim * 2, d_attn_qproj,
                    lw.attn_k_proj, kv_dim, d_attn_k,
                    lw.attn_v_proj, kv_dim, d_attn_v,
                    lw.idx_qk_proj, idx_qk_dim, d_idx_qk,
                    T, D, stream);
            } else if (fast_fp8 && lw.attn_q_fp4.fp4 && lw.attn_k_fp4.fp4 && lw.attn_v_fp4.fp4 && lw.idx_qk_fp4.fp4 && (D % 32) == 0) {
                launch_qwen4_nvfp4_gemv_4way(
                    d_mixed,
                    lw.attn_q_fp4.fp4, lw.attn_q_fp4.sc, q_dim * 2, d_attn_qproj,
                    lw.attn_k_fp4.fp4, lw.attn_k_fp4.sc, kv_dim, d_attn_k,
                    lw.attn_v_fp4.fp4, lw.attn_v_fp4.sc, nullptr, kv_dim, d_attn_v,
                    lw.idx_qk_fp4.fp4, lw.idx_qk_fp4.sc, nullptr, idx_qk_dim, d_idx_qk,
                    T, D, stream,
                    lw.attn_q_fp4.global_scale, lw.attn_k_fp4.global_scale, lw.attn_v_fp4.global_scale, lw.idx_qk_fp4.global_scale);
            } else {
                linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
                linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);
            }

            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_attn_qk_prep_dpos_fp8(
                    d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate,
                    sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                    sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                    1, d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
            } else {
                launch_qwen4_attn_qk_prep_decode_dpos(
                    d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                    d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
            }

            launch_qwen4_qsa_prep_and_compress_dpos(
                d_idx_qk, lw.idx_q_norm, lw.idx_k_norm,
                d_idx_q, sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                1, d_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                cfg.indexer_compress_ratio, cfg.indexer_budget, cfg.rope_theta, cfg.rms_norm_eps, stream);

            int max_groups_stride = max_seq_len / cfg.indexer_compress_ratio + 2;
            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_sparse_attn_dpos_fp8(
                    d_attn_q, d_attn_gate,
                    sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                    sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel, d_attn_out,
                    1, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream, d_attn_split);
            } else {
                launch_qwen4_sparse_attn_dpos(
                    d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel, d_attn_out,
                    1, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream, d_attn_split);
            }

            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
        }

        run_hc_pre(lw.mlp_hc, true, true);

        if (lw.moe_cold) {
            throw std::runtime_error("Cold-MoE: graph-captured MoE path reached with "
                                     "cold streaming active (graphs must be off)");
        }
        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
        if ((D % 32) == 0 && (inter % 32) == 0 && (sh_inter % 8) == 0) {
            if (lw.moe_is_fp8) {
                launch_qwen4_moe_shared_fp8(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                    lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                    lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                    lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                    d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                    cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, e_start_loc, e_count_loc,
                    fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                    fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                    fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
            } else {
                launch_qwen4_moe_shared_nvfp4(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                    lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                    lw.w_down, lw.w_down_sc, lw.w_down_gs,
                    lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                    d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                    cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, e_start_loc, e_count_loc,
                    fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                    fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                    fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
            }
        } else {
            if (lw.moe_is_fp8) {
                launch_qwen4_moe_fp8(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                    lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                    lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                    d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
            } else {
                launch_qwen4_moe_nvfp4(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                    lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                    lw.w_down, lw.w_down_sc, lw.w_down_gs,
                    d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
            }
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj, lw.shared_up_fp4, d_shared_up);
            launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, sh_inter, stream);
            linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
            gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
            launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
            launch_qwen4_hc_inject(cur_hyper, d_sub_out, cur_hc_inj, cur_hyper, T, hc, D, stream);
        }

        if (df2.loaded && d_aux_taps && tap_mode != 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l) {
                    __hip_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    if (tap_mode == 0) {
                        launch_qwen4_hc_mean(cur_hyper, dst, T, hc, D, stream);
                    } else {
                        Q4_HIP_CHECK(hipMemcpyAsync(dst, cur_hyper,
                                                    sizeof(__hip_bfloat16) * (size_t)D,
                                                    hipMemcpyDeviceToDevice, stream));
                    }
                }
            }
        }
    }

    run_hc_pre(final_hc, false);
    linear_proj(1, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    launch_qwen4_argmax(d_logits, cfg.vocab_size, d_argmax, stream);
}

int32_t Qwen4Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    ngram_observe(slot_id, start_pos, h_tokens, T);
    bool graph_ok = (T == 1 && use_cuda_graph && !profile_stages);
    if (graph_ok) {
        Q4_HIP_CHECK(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
            slot_prefilled_pos[slot_id] = start_pos + 1;
        }
        if (!decode_graph_warmed[slot_id]) {
            forward_decode_step_gpu(slot_id);
            decode_graph_warmed[slot_id] = true;
        } else {
            if (!decode_graph_ready[slot_id]) {
                hipGraph_t graph = nullptr;
                Q4_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                forward_decode_step_gpu(slot_id);
                Q4_HIP_CHECK(hipStreamEndCapture(stream, &graph));
                Q4_HIP_CHECK(hipGraphInstantiate(&decode_graphs[slot_id], graph, nullptr, nullptr, 0));
                Q4_HIP_CHECK(hipGraphDestroy(graph));
                decode_graph_ready[slot_id] = true;
            }
            Q4_HIP_CHECK(hipGraphLaunch(decode_graphs[slot_id], stream));
        }
        int32_t tok = 0;
        Q4_HIP_CHECK(hipMemcpyAsync(&tok, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        Q4_HIP_CHECK(hipStreamSynchronize(stream));
        return tok;
    }

    const int rows = forward_hidden(h_tokens, T, start_pos, slot_id);
    const __hip_bfloat16* last_h = d_mixed + (size_t)(rows - 1) * cfg.hidden_size;
    hipEvent_t h0 = nullptr, h1 = nullptr;
    if (profile_stages) {
        Q4_HIP_CHECK(hipEventCreate(&h0));
        Q4_HIP_CHECK(hipEventCreate(&h1));
        Q4_HIP_CHECK(hipEventRecord(h0, stream));
    }
    linear_proj(1, cfg.vocab_size, cfg.hidden_size, last_h, lm_head_w, lm_head_fp4, d_logits);
    launch_qwen4_argmax(d_logits, cfg.vocab_size, d_argmax, stream);
    if (profile_stages) {
        Q4_HIP_CHECK(hipEventRecord(h1, stream));
        Q4_HIP_CHECK(hipEventSynchronize(h1));
        float ms = 0.0f;
        Q4_HIP_CHECK(hipEventElapsedTime(&ms, h0, h1));
        prof.head_ms += ms;
        (void)hipEventDestroy(h0);
        (void)hipEventDestroy(h1);
    }
    int32_t tok = 0;
    Q4_HIP_CHECK(hipMemcpyAsync(&tok, d_argmax, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
    return tok;
}

void Qwen4Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    ngram_observe(slot_id, start_pos, h_tokens, T);
    const int rows = forward_hidden(h_tokens, T, start_pos, slot_id);
    const __hip_bfloat16* last_h = d_mixed + (size_t)(rows - 1) * cfg.hidden_size;
    linear_proj(1, cfg.vocab_size, cfg.hidden_size, last_h, lm_head_w, lm_head_fp4, d_logits);
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, cfg.vocab_size, stream);
    h_logits.resize(cfg.vocab_size);
    Q4_HIP_CHECK(hipMemcpyAsync(h_logits.data(), d_logits_f32, sizeof(float) * cfg.vocab_size, hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
}

void Qwen4Model::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (spec_ngram && slot_id >= 0 && slot_id < static_cast<int>(ngram_drafters.size()) && count > 0) {
        if (slot_last_draft_ngram[static_cast<size_t>(slot_id)]) {
            ngram_drafters[static_cast<size_t>(slot_id)].on_commit(start_pos, count);
            slot_last_draft_ngram[static_cast<size_t>(slot_id)] = false;
        }
    }
    if (!df2.loaded || !d_aux_taps || count <= 0) return;
    df2.store_context_kv(d_aux_taps + (size_t)aux_tok_offset * cfg.hidden_size, max_batch_tokens, count, start_pos, slot_id);
}

bool Qwen4Model::spec_seed_history(int slot_id, const int32_t* h_tokens, int count) {
    if (!spec_ngram || !h_tokens || count <= 0) return false;
    if (slot_id < 0 || slot_id >= static_cast<int>(ngram_drafters.size())) return false;
    auto& nd = ngram_drafters[static_cast<size_t>(slot_id)];
    nd.reset();
    nd.observe(0, h_tokens, count);
    slot_last_draft_ngram[static_cast<size_t>(slot_id)] = false;
    return !df2.loaded;
}

void Qwen4Model::ngram_observe(int slot_id, int start_pos, const int32_t* h_tokens, int count) {
    if (!spec_ngram || !h_tokens || count <= 0) return;
    if (slot_id < 0 || slot_id >= static_cast<int>(ngram_drafters.size())) return;
    ngram_drafters[static_cast<size_t>(slot_id)].observe(start_pos, h_tokens, count);
}

int Qwen4Model::try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    if (num_draft <= 0 || !h_out_drafts) return 0;
    if (spec_ngram && slot_id >= 0 && slot_id < static_cast<int>(ngram_drafters.size())) {
        auto& nd = ngram_drafters[static_cast<size_t>(slot_id)];
        int n_suf = df2.loaded
            ? select_hybrid_suffix_draft(nd, anchor_tok, anchor_pos, num_draft, h_out_drafts, 2)
            : nd.try_draft(anchor_tok, anchor_pos, num_draft, h_out_drafts, true);
        if (n_suf > 0) {
            slot_last_draft_ngram[static_cast<size_t>(slot_id)] = true;
            return n_suf;
        }
        slot_last_draft_ngram[static_cast<size_t>(slot_id)] = false;
    }
    if (!df2.loaded) return 0;
    df2.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
    return num_draft;
}

void Qwen4Model::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                              const DFlash2SelectParams*, DraftTokenDist* h_out_q) {
    if (num_draft <= 0 || !h_out_drafts) return;
    if (spec_ngram && slot_id >= 0 && slot_id < static_cast<int>(ngram_drafters.size())) {
        auto& nd = ngram_drafters[static_cast<size_t>(slot_id)];
        int min_req = h_out_q ? 2 : num_draft;
        int n_suf = select_hybrid_suffix_draft(nd, anchor_tok, anchor_pos, num_draft, h_out_drafts, min_req);
        if (n_suf >= min_req) {
            slot_last_draft_ngram[static_cast<size_t>(slot_id)] = true;
            if (h_out_q) {
                for (int j = 0; j < num_draft; ++j) {
                    if (j < n_suf) {
                        h_out_q[j].count = 1;
                        h_out_q[j].ids[0] = h_out_drafts[j];
                        h_out_q[j].probs[0] = 1.0f;
                        h_out_q[j].pre_conf = 1.0f;
                    } else {
                        h_out_drafts[j] = anchor_tok;
                        h_out_q[j].count = 1;
                        h_out_q[j].ids[0] = anchor_tok;
                        h_out_q[j].probs[0] = 1.0f;
                        h_out_q[j].pre_conf = 0.0f;
                    }
                }
            }
            return;
        }
        slot_last_draft_ngram[static_cast<size_t>(slot_id)] = false;
    }
    if (!df2.loaded) return;
    df2.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id);
    if (h_out_q) {
        for (int j = 0; j < num_draft; ++j) {
            h_out_q[j].count = 1;
            h_out_q[j].ids[0] = h_out_drafts[j];
            h_out_q[j].probs[0] = 1.0f;
            h_out_q[j].pre_conf = 1.0f;
        }
    }
}

void Qwen4Model::forward_verify_step_gpu(int slot_id, int L) {
    const int T = L;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int inter = cfg.moe_intermediate_size;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    __hip_bfloat16* cur_hyper = d_hyper;
    __hip_bfloat16* alt_hyper = d_hyper_alt;
    __hip_bfloat16* cur_hc_inj = d_hc_inj;
    __hip_bfloat16* alt_hc_inj = d_hc_inj_alt;
    launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
    launch_qwen4_repeat_hc(d_embed, cur_hyper, T, hc, D, stream);

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject, bool fuse_prev_inject = false) {
        if (T <= 8 && fast_fp8 && w.down_fp4.fp4 && w.up_fp4.fp4 && hc == 4 && D == 2048 && (cfg.hc_lowrank % 16) == 0 && cfg.hc_lowrank <= 512) {
            __hip_bfloat16* next_inj = compute_inject ? (fuse_prev_inject ? alt_hc_inj : cur_hc_inj) : nullptr;
            launch_qwen4_hc_rmsnorm_down_silu_inj_nvfp4(
                cur_hyper, fuse_prev_inject ? alt_hyper : nullptr,
                w.hc_norm, w.down_fp4.fp4, w.down_fp4.sc,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hyper_norm, d_hc_down, next_inj,
                T, hc, D, cfg.hc_lowrank, cfg.rms_norm_eps, 1.0f / (float)hc, stream,
                fuse_prev_inject ? d_sub_out : nullptr,
                fuse_prev_inject ? cur_hc_inj : nullptr,
                w.down_fp4.global_scale);
            if (fuse_prev_inject) {
                std::swap(cur_hyper, alt_hyper);
                if (compute_inject) std::swap(cur_hc_inj, alt_hc_inj);
            }
            launch_qwen4_hc_up_mix_nvfp4(
                d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_hyper_norm, d_mixed,
                T, hc, D, cfg.hc_lowrank, stream,
                w.up_fp4.global_scale);
        } else if (T <= 8 && !fast_fp8 && (D % 8) == 0 && (cfg.hc_lowrank % 8) == 0) {
            __hip_bfloat16* next_inj = compute_inject ? (fuse_prev_inject ? alt_hc_inj : cur_hc_inj) : nullptr;
            launch_qwen4_hc_rmsnorm_down_silu_inj(
                cur_hyper, fuse_prev_inject ? alt_hyper : nullptr,
                w.hc_norm, w.input_mix_weight_down,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hyper_norm, d_hc_down, next_inj,
                T, hc, D, cfg.hc_lowrank, cfg.rms_norm_eps, 1.0f / (float)hc, stream,
                fuse_prev_inject ? d_sub_out : nullptr,
                fuse_prev_inject ? cur_hc_inj : nullptr);
            if (fuse_prev_inject) {
                std::swap(cur_hyper, alt_hyper);
                if (compute_inject) std::swap(cur_hc_inj, alt_hc_inj);
            }
            launch_qwen4_hc_up_mix(
                d_hc_down, w.input_mix_weight_up, d_hyper_norm, d_mixed,
                T, hc, D, cfg.hc_lowrank, stream);
        } else {
            if (fuse_prev_inject) {
                launch_qwen4_hc_inject_rmsnorm(cur_hyper, d_sub_out, cur_hc_inj, w.hc_norm, d_hyper_norm, T, hc, D, cfg.rms_norm_eps, stream);
            } else {
                launch_qwen4_rmsnorm(cur_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            }
            if (compute_inject && w.down_inj_swz && T >= 8 && T <= 128 && (hc_D % 512) == 0) {
                launch_qwen4_hc_down_silu_inj_mfma(
                    d_hyper_norm, w.down_inj_swz, d_hc_down_part, d_hc_down, cur_hc_inj,
                    T, hc, D, cfg.hc_lowrank, 1.0f / (float)hc, stream);
            } else if (compute_inject && w.down_inj_weight) {
                int n_pad = (cfg.hc_lowrank + hc + 15) & ~15;
                gemm_bf16(T, n_pad, hc_D, d_hyper_norm, w.down_inj_weight, d_hc_down_inj);
                launch_qwen4_hc_silu_scale_split_inj(d_hc_down_inj, d_hc_down, cur_hc_inj, T, cfg.hc_lowrank, hc, 1.0f / (float)hc, stream, n_pad);
            } else {
                linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
                launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
                if (compute_inject) {
                    gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, cur_hc_inj);
                }
            }
            if (w.up_swz_weight && hc == 4 && (D % 16) == 0 && (cfg.hc_lowrank % 32) == 0 && T >= 8 && T <= 128) {
                launch_qwen4_hc_up_mix_mfma(d_hc_down, w.up_swz_weight, d_hyper_norm, d_mixed, T, hc, D, cfg.hc_lowrank, stream);
            } else {
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            }
        }
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];
        if (lw.ple.present) {
            if (ple_nvme_enabled) {
                throw std::runtime_error("PLE NVMe staging: graph-captured verify step "
                                         "reached with staging active (graphs must be off)");
            }
            launch_qwen4_ple_ngram_lookup(
                d_tokens, T, cfg.eos_token_id, sl.ple_tok_hist,
                lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                d_ple_emb, stream);
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(cur_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_bf16_add_inplace(cur_hyper, d_ple_gv, T * hc_D, stream);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, cur_hyper, lw.ple.conv1d_w, sl.ple_conv_state, cur_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream, sl.verify_ple_conv_snaps);
        }

        run_hc_pre(lw.attn_hc, true);
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __hip_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_HIP_CHECK(hipMemcpyAsync(dst, d_mixed, sizeof(__hip_bfloat16) * (size_t)T * D,
                                                hipMemcpyDeviceToDevice, stream));
                }
            }
        }

        if (lw.is_linear) {
            __hip_bfloat16* v_qkv_conv = sl.verify_lin_qkv_conv[lw.linear_idx];
            __hip_bfloat16* v_a = sl.verify_lin_a[lw.linear_idx];
            __hip_bfloat16* v_b = sl.verify_lin_b[lw.linear_idx];
            if (T <= 8 && !fast_fp8 && (D % 8) == 0) {
                launch_qwen4_bf16_gemv_4way(
                    d_mixed,
                    lw.lin_in_proj_qkv, lin_conv_dim, d_lin_qkv,
                    lw.lin_in_proj_z, val_dim, d_lin_z,
                    lw.lin_in_proj_a, lin_vh_loc, v_a,
                    lw.lin_in_proj_b, lin_vh_loc, v_b,
                    T, D, stream);
            } else if (T <= 8 && fast_fp8 && lw.lin_qkv_fp4.fp4 && lw.lin_z_fp4.fp4 && (D % 32) == 0) {
                launch_qwen4_nvfp4_gemv_4way(
                    d_mixed,
                    lw.lin_qkv_fp4.fp4, lw.lin_qkv_fp4.sc, lin_conv_dim, d_lin_qkv,
                    lw.lin_z_fp4.fp4, lw.lin_z_fp4.sc, val_dim, d_lin_z,
                    nullptr, nullptr, lw.lin_in_proj_a, lin_vh_loc, v_a,
                    nullptr, nullptr, lw.lin_in_proj_b, lin_vh_loc, v_b,
                    T, D, stream,
                    lw.lin_qkv_fp4.global_scale, lw.lin_z_fp4.global_scale, 1.0f, 1.0f);
            } else {
                linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
                linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z);
                gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, v_a);
                gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, v_b);
            }
            launch_qwen4_causal_conv1d_silu(
                d_lin_qkv, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], v_qkv_conv,
                T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream, sl.verify_conv_snaps[lw.linear_idx]);
            launch_qwen4_gated_delta_rule(
                v_qkv_conv, v_a, v_b, lw.lin_A_log, lw.lin_dt_bias,
                sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                T, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream,
                sl.verify_ssm_snaps[lw.linear_idx]);
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            launch_qwen4_rmsnorm_gated(
                d_lin_out, d_lin_z, lw.lin_norm_w, d_lin_out,
                T * lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
        } else {
            if (T <= 8 && !fast_fp8 && (D % 8) == 0) {
                launch_qwen4_bf16_gemv_4way(
                    d_mixed,
                    lw.attn_q_proj, q_dim * 2, d_attn_qproj,
                    lw.attn_k_proj, kv_dim, d_attn_k,
                    lw.attn_v_proj, kv_dim, d_attn_v,
                    lw.idx_qk_proj, idx_qk_dim, d_idx_qk,
                    T, D, stream);
            } else if (T <= 8 && fast_fp8 && lw.attn_q_fp4.fp4 && lw.attn_k_fp4.fp4 && lw.attn_v_fp4.fp4 && lw.idx_qk_fp4.fp4 && (D % 32) == 0) {
                launch_qwen4_nvfp4_gemv_4way(
                    d_mixed,
                    lw.attn_q_fp4.fp4, lw.attn_q_fp4.sc, q_dim * 2, d_attn_qproj,
                    lw.attn_k_fp4.fp4, lw.attn_k_fp4.sc, kv_dim, d_attn_k,
                    lw.attn_v_fp4.fp4, lw.attn_v_fp4.sc, nullptr, kv_dim, d_attn_v,
                    lw.idx_qk_fp4.fp4, lw.idx_qk_fp4.sc, nullptr, idx_qk_dim, d_idx_qk,
                    T, D, stream,
                    lw.attn_q_fp4.global_scale, lw.attn_k_fp4.global_scale, lw.attn_v_fp4.global_scale, lw.idx_qk_fp4.global_scale);
            } else {
                linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
                linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);
            }

            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_attn_qk_prep_dpos_fp8(
                    d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate,
                    sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                    sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                    T, d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
            } else {
                launch_qwen4_attn_qk_prep_dpos(
                    d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                    T, d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
            }

            launch_qwen4_qsa_prep_and_compress_dpos(
                d_idx_qk, lw.idx_q_norm, lw.idx_k_norm,
                d_idx_q, sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                T, d_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                cfg.indexer_compress_ratio, cfg.indexer_budget, cfg.rope_theta, cfg.rms_norm_eps, stream,
                sl.verify_qsa_tail_snaps[lw.full_idx]);

            int max_groups_stride = max_seq_len / cfg.indexer_compress_ratio + 2;
            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_sparse_attn_dpos_fp8(
                    d_attn_q, d_attn_gate,
                    sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                    sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel, d_attn_out,
                    T, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream, d_attn_split);
            } else {
                launch_qwen4_sparse_attn_dpos(
                    d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel, d_attn_out,
                    T, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream, d_attn_split);
            }

            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
        }

        run_hc_pre(lw.mlp_hc, true, true);

        if (lw.moe_cold) {
            throw std::runtime_error("Cold-MoE: graph-captured MoE path reached with "
                                     "cold streaming active (graphs must be off)");
        }
        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
        if (T <= 8 && (D % 32) == 0 && (inter % 32) == 0 && (sh_inter % 8) == 0) {
            if (lw.moe_is_fp8) {
                launch_qwen4_moe_shared_fp8(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                    lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                    lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                    lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                    d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                    cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, e_start_loc, e_count_loc,
                    fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                    fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                    fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
            } else {
                launch_qwen4_moe_shared_nvfp4(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                    lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                    lw.w_down, lw.w_down_sc, lw.w_down_gs,
                    lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                    d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                    cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, e_start_loc, e_count_loc,
                    fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                    fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                    fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
            }
        } else {
            if (lw.moe_is_fp8) {
                launch_qwen4_moe_fp8(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                    lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                    lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                    d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
            } else {
                launch_qwen4_moe_nvfp4(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                    lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                    lw.w_down, lw.w_down_sc, lw.w_down_gs,
                    d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
            }
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj, lw.shared_up_fp4, d_shared_up);
            launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
            linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
            gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
            launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
            launch_qwen4_hc_inject(cur_hyper, d_sub_out, cur_hc_inj, cur_hyper, T, hc, D, stream);
        }

        if (df2.loaded && d_aux_taps && tap_mode != 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l) {
                    __hip_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    if (tap_mode == 0) {
                        launch_qwen4_hc_mean(cur_hyper, dst, T, hc, D, stream);
                    } else {
                        for (int t = 0; t < T; ++t) {
                            Q4_HIP_CHECK(hipMemcpyAsync(dst + (size_t)t * D, cur_hyper + (size_t)t * hc_D,
                                                        sizeof(__hip_bfloat16) * (size_t)D,
                                                        hipMemcpyDeviceToDevice, stream));
                        }
                    }
                }
            }
        }
    }

    run_hc_pre(final_hc, false);
    linear_proj(T, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    launch_qwen4_argmax_batch(d_logits, T, cfg.vocab_size, d_verify_argmax, stream);
}

void Qwen4Model::forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id) {
    ngram_observe(slot_id, start_pos, h_tokens, L);
    auto& sl = slots[slot_id];
    Q4_HIP_CHECK(hipMemcpyAsync(sl.h_ple_hist_pre, sl.ple_tok_hist, sizeof(sl.h_ple_hist_pre), hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
    sl.last_verify_L = L;
    for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[i];

    bool graph_ok = (use_cuda_graph && !profile_stages && L >= 2 && L <= 8 && !sl.verify_conv_snaps.empty());
    if (graph_ok) {
        Q4_HIP_CHECK(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * L, hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!verify_graph_warmed[slot_id][L]) {
            forward_verify_step_gpu(slot_id, L);
            verify_graph_warmed[slot_id][L] = true;
        } else {
            if (!verify_graphs[slot_id][L]) {
                hipGraph_t graph = nullptr;
                Q4_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                forward_verify_step_gpu(slot_id, L);
                Q4_HIP_CHECK(hipStreamEndCapture(stream, &graph));
                Q4_HIP_CHECK(hipGraphInstantiate(&verify_graphs[slot_id][L], graph, nullptr, nullptr, 0));
                Q4_HIP_CHECK(hipGraphDestroy(graph));
            }
            Q4_HIP_CHECK(hipGraphLaunch(verify_graphs[slot_id][L], stream));
        }
        Q4_HIP_CHECK(hipMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * L, hipMemcpyDeviceToHost, stream));
        Q4_HIP_CHECK(hipStreamSynchronize(stream));
        return;
    }

    forward_hidden(h_tokens, L, start_pos, slot_id, !sl.verify_conv_snaps.empty());
    linear_proj(L, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    launch_qwen4_argmax_batch(d_logits, L, cfg.vocab_size, d_verify_argmax, stream);
    Q4_HIP_CHECK(hipMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * L, hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
}

SpecVerifyResult Qwen4Model::forward_verify_sampled(
    const int32_t* h_tokens, int L, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker,
    int slot_id) {
    ngram_observe(slot_id, start_pos, h_tokens, L);
    auto& sl = slots[slot_id];
    Q4_HIP_CHECK(hipMemcpyAsync(sl.h_ple_hist_pre, sl.ple_tok_hist, sizeof(sl.h_ple_hist_pre), hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
    sl.last_verify_L = L;
    for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[i];

    bool graph_ok = (use_cuda_graph && !profile_stages && L >= 2 && L <= 8 && !sl.verify_conv_snaps.empty());
    if (graph_ok) {
        Q4_HIP_CHECK(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * L, hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!verify_graph_warmed[slot_id][L]) {
            forward_verify_step_gpu(slot_id, L);
            verify_graph_warmed[slot_id][L] = true;
        } else {
            if (!verify_graphs[slot_id][L]) {
                hipGraph_t graph = nullptr;
                Q4_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                forward_verify_step_gpu(slot_id, L);
                Q4_HIP_CHECK(hipStreamEndCapture(stream, &graph));
                Q4_HIP_CHECK(hipGraphInstantiate(&verify_graphs[slot_id][L], graph, nullptr, nullptr, 0));
                Q4_HIP_CHECK(hipGraphDestroy(graph));
            }
            Q4_HIP_CHECK(hipGraphLaunch(verify_graphs[slot_id][L], stream));
        }
    } else {
        forward_hidden(h_tokens, L, start_pos, slot_id, !sl.verify_conv_snaps.empty());
        linear_proj(L, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    }

    size_t n_logits = (size_t)L * (size_t)cfg.vocab_size;
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);

    if (L <= kSampledVerifyMaxRows && min_p <= 0.0f) {
        SampledVerifyExtractArgs args{};
        int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
        std::vector<SparseDryEntry> h_dry_entries;
        fill_verify_row_args(args, 0, L - 1, h_tokens + 1, temp, top_p, think_tracker, top_k);
        const bool dry_ok = pack_sparse_dry_block(dry_tracker, h_tokens + 1, L - 1, 0, h_dry_offsets, h_dry_entries);
        if (dry_ok) {
            const SparseDryEntry* dry_ent_ptr = nullptr;
            const int32_t* dry_off_ptr = nullptr;
            if (!h_dry_entries.empty()) {
                Q4_HIP_CHECK(hipMemcpyAsync(d_dry_entries, h_dry_entries.data(),
                                            h_dry_entries.size() * sizeof(SparseDryEntry),
                                            hipMemcpyHostToDevice, stream));
                Q4_HIP_CHECK(hipMemcpyAsync(d_dry_offsets, h_dry_offsets,
                                            (size_t)(L + 1) * sizeof(int32_t),
                                            hipMemcpyHostToDevice, stream));
                dry_ent_ptr = d_dry_entries;
                dry_off_ptr = d_dry_offsets;
            }
            launch_sampled_verify_extract(
                d_logits_f32, d_sampled_summaries, d_sampled_cands,
                L, 0, cfg.vocab_size, 0, cfg.vocab_size,
                cfg.final_logit_softcapping, args, stream, dry_ent_ptr, dry_off_ptr);
            Q4_HIP_CHECK(hipMemcpyAsync(h_sampled_sums_pin, d_sampled_summaries,
                                        (size_t)L * sizeof(SampledRowSummary), hipMemcpyDeviceToHost, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(h_sampled_cands_pin, d_sampled_cands,
                                        (size_t)L * kSampledVerifyMaxCand * sizeof(SampledCand), hipMemcpyDeviceToHost, stream));
            Q4_HIP_CHECK(hipStreamSynchronize(stream));

            SpecVerifyResult res{};
            if (speculative_verify_from_shards(
                    h_sampled_sums_pin, h_sampled_cands_pin, 1, L, 0, L - 1,
                    cfg.vocab_size, h_tokens + 1, temp, top_p, rng, res, top_k, draft_dists)) {
                return res;
            }
        }
    }

    h_verify_logits_f32.resize(n_logits);
    Q4_HIP_CHECK(hipMemcpyAsync(h_verify_logits_f32.data(), d_logits_f32,
                                sizeof(float) * n_logits, hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));

    return speculative_verify_sequence(
        h_verify_logits_f32.data(), L - 1, cfg.vocab_size, h_tokens + 1,
        temp, top_p, rng, 0.0f, draft_dists, think_tracker, top_k, min_p, dry_tracker);
}

void Qwen4Model::rollback_conv_states(int accepted_len, int slot_id) {
    auto& sl = slots[slot_id];
    if (spec_ngram && slot_id >= 0 && slot_id < static_cast<int>(ngram_drafters.size())) {
        auto& nd = ngram_drafters[static_cast<size_t>(slot_id)];
        int drop = std::max(0, sl.last_verify_L - accepted_len);
        if (drop > 0 && nd.size() >= static_cast<size_t>(drop)) {
            nd.truncate(nd.size() - static_cast<size_t>(drop));
        }
    }
    if (accepted_len <= 0 || accepted_len >= sl.last_verify_L || sl.verify_conv_snaps.empty()) return;
    int idx = accepted_len - 1;
    int lin_conv_dim = lin_conv_dim_loc;
    size_t conv_one = sizeof(__hip_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
    int ssm_elems = lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];
        if (!lw.is_linear) continue;
        int i = lw.linear_idx;
        Q4_HIP_CHECK(hipMemcpyAsync(sl.lin_conv_state[i],
                                    sl.verify_conv_snaps[i] + (size_t)idx * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim,
                                    conv_one, hipMemcpyDeviceToDevice, stream));
        // Restore S_pre and replay exact accepted_len steps from saved (qkv_conv, a, b)!
        Q4_HIP_CHECK(hipMemcpyAsync(sl.lin_ssm_state[i],
                                    sl.verify_ssm_snaps[i],
                                    sizeof(float) * ssm_elems, hipMemcpyDeviceToDevice, stream));
        launch_qwen4_gated_delta_rule(
            sl.verify_lin_qkv_conv[i], sl.verify_lin_a[i], sl.verify_lin_b[i],
            lw.lin_A_log, lw.lin_dt_bias,
            sl.lin_ssm_state[i], d_lin_out,
            accepted_len, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream, nullptr);
    }
    size_t qsa_tail_one = sizeof(__hip_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (size_t i = 0; i < sl.idx_k_tail.size() && i < sl.verify_qsa_tail_snaps.size(); ++i) {
        Q4_HIP_CHECK(hipMemcpyAsync(sl.idx_k_tail[i],
                                    sl.verify_qsa_tail_snaps[i] + (size_t)idx * cfg.indexer_compress_ratio * cfg.indexer_head_dim,
                                    qsa_tail_one, hipMemcpyDeviceToDevice, stream));
    }
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    int hc_D = cfg.hc_count * cfg.hidden_size;
    Q4_HIP_CHECK(hipMemcpyAsync(sl.ple_conv_state, sl.verify_ple_conv_snaps + (size_t)idx * ple_conv_state_len * hc_D,
                                sizeof(__hip_bfloat16) * ple_conv_state_len * hc_D, hipMemcpyDeviceToDevice, stream));
    int64_t new_hist[2];
    if (accepted_len >= 2) {
        new_hist[0] = sl.h_verify_tokens[accepted_len - 2];
        new_hist[1] = sl.h_verify_tokens[accepted_len - 1];
    } else {
        new_hist[0] = sl.h_ple_hist_pre[1];
        new_hist[1] = sl.h_verify_tokens[0];
    }
    Q4_HIP_CHECK(hipMemcpyAsync(sl.ple_tok_hist, new_hist, sizeof(new_hist), hipMemcpyHostToDevice, stream));
}

void Qwen4Model::forward_batch_hidden(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, bool save_verify_snaps) {
    last_batch_decode_slots.clear();
    if (kv_stream) {
        // Each slot owns a host KV mirror, but there is just one device stage.
        // Process slots in reverse so forward_hidden can reuse rows [0,L)
        // without overwriting the completed rows for the batched LM head.
        if (L <= 0 || B > max_slots || B > max_batch_tokens / L)
            throw std::out_of_range("Qwen4 streamed batch exceeds slot or token capacity");
        const size_t elems = (size_t)L * cfg.hidden_size;
        for (int b = B - 1; b >= 0; --b) {
            forward_hidden(h_tokens + b * L, L, h_positions[b], h_slots[b], save_verify_snaps);
            if (b == 0) break;
            auto save_rows = [&](auto* base) {
                Q4_HIP_CHECK(hipMemcpyAsync(base + b * elems, base, elems * sizeof(*base),
                                             hipMemcpyDeviceToDevice, stream));
            };
            save_rows(d_mixed);
            if (df2.loaded && d_aux_taps) {
                for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti)
                    save_rows(d_aux_taps + ti * (size_t)max_batch_tokens * cfg.hidden_size);
            }
        }
        return;
    }
    const int T = B * L;
    const int n_lin = cfg.num_linear_layers();
    const int n_full = cfg.num_full_layers();

    Q4_HIP_CHECK(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * T, hipMemcpyHostToDevice, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(d_batch_pos, h_positions, sizeof(int32_t) * B, hipMemcpyHostToDevice, stream));

    auto& h_conv_ptrs = h_batch_conv_ptrs;
    auto& h_conv_snap_ptrs = h_batch_conv_snap_ptrs;
    auto& h_ssm_ptrs = h_batch_ssm_ptrs;
    auto& h_ssm_snap_ptrs = h_batch_ssm_snap_ptrs;
    auto& h_k_ptrs = h_batch_k_ptrs;
    auto& h_v_ptrs = h_batch_v_ptrs;
    auto& h_qsa_tail_ptrs = h_batch_qsa_tail_ptrs;
    auto& h_qsa_comp_ptrs = h_batch_qsa_comp_ptrs;
    auto& h_qsa_snap_ptrs = h_batch_qsa_snap_ptrs;

    bool all_dense_attn = true;
    for (int b = 0; b < B; ++b) {
        int sid = h_slots[b];
        auto& sl = slots[sid];
        if (h_positions[b] + L > cfg.indexer_budget) all_dense_attn = false;
        h_batch_ple_hist_ptrs[b] = sl.ple_tok_hist;
        h_batch_ple_conv_ptrs[b] = sl.ple_conv_state;
        for (int i = 0; i < n_lin; ++i) {
            h_conv_ptrs[i * max_slots + b] = sl.lin_conv_state[i];
            h_ssm_ptrs[i * max_slots + b] = sl.lin_ssm_state[i];
            if (save_verify_snaps && !sl.verify_conv_snaps.empty()) {
                h_conv_snap_ptrs[i * max_slots + b] = sl.verify_conv_snaps[i];
                h_ssm_snap_ptrs[i * max_slots + b] = sl.verify_ssm_snaps[i];
            }
        }
        for (int i = 0; i < n_full; ++i) {
            if (kv_dtype == KvDtype::FP8) {
                h_batch_k_fp8_ptrs[i * max_slots + b] = sl.k_cache_fp8[i];
                h_batch_v_fp8_ptrs[i * max_slots + b] = sl.v_cache_fp8[i];
                h_batch_ks_ptrs[i * max_slots + b] = sl.k_scale[i];
                h_batch_vs_ptrs[i * max_slots + b] = sl.v_scale[i];
            } else {
                h_k_ptrs[i * max_slots + b] = sl.k_cache[i];
                h_v_ptrs[i * max_slots + b] = sl.v_cache[i];
            }
            h_qsa_tail_ptrs[i * max_slots + b] = sl.idx_k_tail[i];
            h_qsa_comp_ptrs[i * max_slots + b] = sl.idx_comp_k[i];
            if (save_verify_snaps && !sl.verify_qsa_tail_snaps.empty()) {
                h_qsa_snap_ptrs[i * max_slots + b] = sl.verify_qsa_tail_snaps[i];
            }
        }
    }

    Q4_HIP_CHECK(hipMemcpyAsync(d_batch_ple_hist_ptrs, h_batch_ple_hist_ptrs.data(), sizeof(int64_t*) * B, hipMemcpyHostToDevice, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(d_batch_ple_conv_ptrs, h_batch_ple_conv_ptrs.data(), sizeof(__hip_bfloat16*) * B, hipMemcpyHostToDevice, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(d_batch_conv_ptrs, h_conv_ptrs.data(), sizeof(__hip_bfloat16*) * h_conv_ptrs.size(), hipMemcpyHostToDevice, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(d_batch_ssm_ptrs, h_ssm_ptrs.data(), sizeof(float*) * h_ssm_ptrs.size(), hipMemcpyHostToDevice, stream));
    if (kv_dtype == KvDtype::FP8) {
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_k_fp8_ptrs, h_batch_k_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_k_fp8_ptrs.size(), hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_v_fp8_ptrs, h_batch_v_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_v_fp8_ptrs.size(), hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_ks_ptrs, h_batch_ks_ptrs.data(), sizeof(float*) * h_batch_ks_ptrs.size(), hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_vs_ptrs, h_batch_vs_ptrs.data(), sizeof(float*) * h_batch_vs_ptrs.size(), hipMemcpyHostToDevice, stream));
    } else {
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_k_ptrs, h_k_ptrs.data(), sizeof(__hip_bfloat16*) * h_k_ptrs.size(), hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_v_ptrs, h_v_ptrs.data(), sizeof(__hip_bfloat16*) * h_v_ptrs.size(), hipMemcpyHostToDevice, stream));
    }
    Q4_HIP_CHECK(hipMemcpyAsync(d_batch_qsa_tail_ptrs, h_qsa_tail_ptrs.data(), sizeof(__hip_bfloat16*) * h_qsa_tail_ptrs.size(), hipMemcpyHostToDevice, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(d_batch_qsa_comp_ptrs, h_qsa_comp_ptrs.data(), sizeof(__hip_bfloat16*) * h_qsa_comp_ptrs.size(), hipMemcpyHostToDevice, stream));
    if (save_verify_snaps) {
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_conv_snap_ptrs, h_conv_snap_ptrs.data(), sizeof(__hip_bfloat16*) * h_conv_snap_ptrs.size(), hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_ssm_snap_ptrs, h_ssm_snap_ptrs.data(), sizeof(float*) * h_ssm_snap_ptrs.size(), hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_qsa_snap_ptrs, h_qsa_snap_ptrs.data(), sizeof(__hip_bfloat16*) * h_qsa_snap_ptrs.size(), hipMemcpyHostToDevice, stream));
    }
    forward_batch_hidden_gpu(B, L, save_verify_snaps, all_dense_attn, h_slots, h_positions, h_tokens);
}

void Qwen4Model::forward_batch_hidden_gpu(
    int B, int L, bool save_verify_snaps, bool all_dense_attn,
    const int32_t* h_slots, const int32_t* h_positions,
    const int32_t* h_tokens) {
    const int T = B * L;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int inter = cfg.moe_intermediate_size;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    const bool batch_fp8 = (fast_fp8 && d_act_fp8 && d_fp8_one && T >= 8 && T <= 128 && L == 1 && !save_verify_snaps &&
                            hc == 4 && (D % 16) == 0 && (cfg.hc_lowrank % 32) == 0 && final_hc.up_swz_weight != nullptr);

    __hip_bfloat16* cur_hyper = d_hyper;
    __hip_bfloat16* alt_hyper = d_hyper_alt;
    __hip_bfloat16* cur_hc_inj = d_hc_inj;
    __hip_bfloat16* alt_hc_inj = d_hc_inj_alt;
    launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
    launch_qwen4_repeat_hc(d_embed, cur_hyper, T, hc, D, stream);

    auto sync_mark = [&](double& accum, hipEvent_t ev0, hipEvent_t ev1) {
        if (!profile_stages) return;
        Q4_HIP_CHECK(hipEventRecord(ev1, stream));
        Q4_HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        Q4_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        accum += ms;
    };
    hipEvent_t ev0 = nullptr, ev1 = nullptr;
    if (profile_stages) {
        Q4_HIP_CHECK(hipEventCreate(&ev0));
        Q4_HIP_CHECK(hipEventCreate(&ev1));
        prof.steps++;
    }
    auto mark_start = [&]() {
        if (profile_stages) Q4_HIP_CHECK(hipEventRecord(ev0, stream));
    };

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject, bool fuse_prev_inject = false) {
        mark_start();
        const int gemv_max_t = rocm_is_wave64() ? 4 : 8;
        if (T <= gemv_max_t && fast_fp8 && w.down_fp4.fp4 && w.up_fp4.fp4 && hc == 4 && D == 2048 && (cfg.hc_lowrank % 16) == 0 && cfg.hc_lowrank <= 512) {
            __hip_bfloat16* next_inj = compute_inject ? (fuse_prev_inject ? alt_hc_inj : cur_hc_inj) : nullptr;
            launch_qwen4_hc_rmsnorm_down_silu_inj_nvfp4(
                cur_hyper, fuse_prev_inject ? alt_hyper : nullptr,
                w.hc_norm, w.down_fp4.fp4, w.down_fp4.sc,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hyper_norm, d_hc_down, next_inj,
                T, hc, D, cfg.hc_lowrank, cfg.rms_norm_eps, 1.0f / (float)hc, stream,
                fuse_prev_inject ? d_sub_out : nullptr,
                fuse_prev_inject ? cur_hc_inj : nullptr,
                w.down_fp4.global_scale);
            if (fuse_prev_inject) {
                std::swap(cur_hyper, alt_hyper);
                if (compute_inject) std::swap(cur_hc_inj, alt_hc_inj);
            }
            launch_qwen4_hc_up_mix_nvfp4(
                d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_hyper_norm, d_mixed,
                T, hc, D, cfg.hc_lowrank, stream,
                w.up_fp4.global_scale);
        } else if (T <= gemv_max_t && !fast_fp8 && (D % 8) == 0 && (cfg.hc_lowrank % 8) == 0) {
            __hip_bfloat16* next_inj = compute_inject ? (fuse_prev_inject ? alt_hc_inj : cur_hc_inj) : nullptr;
            launch_qwen4_hc_rmsnorm_down_silu_inj(
                cur_hyper, fuse_prev_inject ? alt_hyper : nullptr,
                w.hc_norm, w.input_mix_weight_down,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hyper_norm, d_hc_down, next_inj,
                T, hc, D, cfg.hc_lowrank, cfg.rms_norm_eps, 1.0f / (float)hc, stream,
                fuse_prev_inject ? d_sub_out : nullptr,
                fuse_prev_inject ? cur_hc_inj : nullptr);
            if (fuse_prev_inject) {
                std::swap(cur_hyper, alt_hyper);
                if (compute_inject) std::swap(cur_hc_inj, alt_hc_inj);
            }
            launch_qwen4_hc_up_mix(
                d_hc_down, w.input_mix_weight_up, d_hyper_norm, d_mixed,
                T, hc, D, cfg.hc_lowrank, stream);
        } else {
            const bool hc_fp8 = (batch_fp8 && compute_inject && w.down_inj_fp8_swz && w.up_fp8_swz &&
                                 hc == 4 && (hc_D % 1024) == 0 && (D % 16) == 0 && (cfg.hc_lowrank % 128) == 0);
            if (fuse_prev_inject) {
                launch_qwen4_hc_inject_rmsnorm(cur_hyper, d_sub_out, cur_hc_inj, w.hc_norm, d_hyper_norm, T, hc, D, cfg.rms_norm_eps, stream,
                                               hc_fp8 ? d_act_fp8 : nullptr);
            } else {
                launch_qwen4_rmsnorm(cur_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream,
                                     hc_fp8 ? d_act_fp8 : nullptr);
            }
            if (hc_fp8) {
                uint8_t* hc_down_fp8 = reinterpret_cast<uint8_t*>(d_hc_down_inj);
                launch_qwen4_hc_down_silu_inj_fp8_mfma(
                    d_act_fp8, w.down_inj_fp8_swz, w.down_inj_fp8_scale, d_hc_down_part,
                    d_hc_down, hc_down_fp8, cur_hc_inj,
                    T, hc, D, cfg.hc_lowrank, 1.0f / (float)hc, stream);
                launch_qwen4_hc_up_mix_fp8_mfma(
                    hc_down_fp8, w.up_fp8_swz, w.up_fp8_scale, d_hyper_norm, d_mixed,
                    T, hc, D, cfg.hc_lowrank, stream, d_act_fp8);
            } else {
                if (compute_inject && w.down_inj_swz && T >= 8 && T <= 128 && (hc_D % 512) == 0) {
                    launch_qwen4_hc_down_silu_inj_mfma(
                        d_hyper_norm, w.down_inj_swz, d_hc_down_part, d_hc_down, cur_hc_inj,
                        T, hc, D, cfg.hc_lowrank, 1.0f / (float)hc, stream);
                } else if (compute_inject && w.down_inj_weight) {
                    int n_pad = (cfg.hc_lowrank + hc + 15) & ~15;
                    gemm_bf16(T, n_pad, hc_D, d_hyper_norm, w.down_inj_weight, d_hc_down_inj);
                    launch_qwen4_hc_silu_scale_split_inj(d_hc_down_inj, d_hc_down, cur_hc_inj, T, cfg.hc_lowrank, hc, 1.0f / (float)hc, stream, n_pad);
                } else {
                    linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
                    launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
                    if (compute_inject) {
                        gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, cur_hc_inj);
                    }
                }
                if (w.up_swz_weight && hc == 4 && (D % 16) == 0 && (cfg.hc_lowrank % 32) == 0 && T >= 8 && T <= 128) {
                    launch_qwen4_hc_up_mix_mfma(d_hc_down, w.up_swz_weight, d_hyper_norm, d_mixed, T, hc, D, cfg.hc_lowrank, stream,
                                                batch_fp8 ? d_act_fp8 : nullptr);
                } else {
                    linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                    launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
                }
            }
        }
        sync_mark(prof.hc_ms, ev0, ev1);
    };

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];

        if (lw.ple.present) {
            mark_start();
            if (ple_nvme_enabled) {
                if (!h_tokens) {
                    throw std::runtime_error("PLE NVMe staging requires host tokens; "
                                             "graph-captured batch decode is not supported with staging");
                }
                stage_ple_nvme(lw.ple, h_tokens, B * L, h_slots, B, L);
                launch_qwen4_ple_dequant_staged(lw.ple.d_staged, B * L * 16,
                                                lw.ple.ngram_weight_scale, d_ple_emb, stream);
                launch_qwen4_ple_update_hist_batch(d_tokens, B, L, d_batch_ple_hist_ptrs, stream);
            } else {
                launch_qwen4_ple_ngram_lookup_batch(
                    d_tokens, B, L, cfg.eos_token_id, d_batch_ple_hist_ptrs,
                    lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                    lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                    d_ple_emb, stream);
            }
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(cur_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_bf16_add_inplace(cur_hyper, d_ple_gv, T * hc_D, stream);
            if (!save_verify_snaps) {
                launch_qwen4_dilated_conv1d_silu_add_batch(
                    d_ple_gv_norm, cur_hyper, lw.ple.conv1d_w, d_batch_ple_conv_ptrs, cur_hyper,
                    B, L, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream, nullptr);
            } else {
                for (int b = 0; b < B; ++b) {
                    auto& sl = slots[h_slots[b]];
                    size_t off = (size_t)b * L * hc_D;
                    launch_qwen4_dilated_conv1d_silu_add(
                        d_ple_gv_norm + off, cur_hyper + off, lw.ple.conv1d_w, sl.ple_conv_state, cur_hyper + off,
                        L, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream,
                        sl.verify_ple_conv_snaps);
                }
            }
            sync_mark(prof.ple_ms, ev0, ev1);
        }

        run_hc_pre(lw.attn_hc, true);
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __hip_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_HIP_CHECK(hipMemcpyAsync(dst, d_mixed, sizeof(__hip_bfloat16) * (size_t)T * D,
                                                hipMemcpyDeviceToDevice, stream));
                }
            }
        }

        if (lw.is_linear) {
            mark_start();
            bool lin_stacked_direct = false;
            int lin_n_tot = lin_conv_dim + val_dim + 2 * lin_vh_loc;
            const int gemv_max_t = rocm_is_wave64() ? 4 : 8;
            if (T <= gemv_max_t && !fast_fp8 && (D % 8) == 0) {
                launch_qwen4_bf16_gemv_4way(
                    d_mixed,
                    lw.lin_in_proj_qkv, lin_conv_dim, d_lin_qkv,
                    lw.lin_in_proj_z, val_dim, d_lin_z,
                    lw.lin_in_proj_a, lin_vh_loc, d_lin_a,
                    lw.lin_in_proj_b, lin_vh_loc, d_lin_b,
                    T, D, stream);
            } else if (T <= gemv_max_t && fast_fp8 && lw.lin_qkv_fp4.fp4 && lw.lin_z_fp4.fp4 && (D % 32) == 0) {
                launch_qwen4_nvfp4_gemv_4way(
                    d_mixed,
                    lw.lin_qkv_fp4.fp4, lw.lin_qkv_fp4.sc, lin_conv_dim, d_lin_qkv,
                    lw.lin_z_fp4.fp4, lw.lin_z_fp4.sc, val_dim, d_lin_z,
                    nullptr, nullptr, lw.lin_in_proj_a, lin_vh_loc, d_lin_a,
                    nullptr, nullptr, lw.lin_in_proj_b, lin_vh_loc, d_lin_b,
                    T, D, stream,
                    lw.lin_qkv_fp4.global_scale, lw.lin_z_fp4.global_scale, 1.0f, 1.0f);
            } else if (lw.lin_in_proj_qkvzab) {
                if (!batch_fp8 || !gemm_fp8(T, lin_n_tot, D, d_act_fp8, d_fp8_one, lw.lin_qkvzab_fp8, d_lin_qkvzab)) {
                    gemm_bf16(T, lin_n_tot, D, d_mixed, lw.lin_in_proj_qkvzab, d_lin_qkvzab);
                }
                if (save_verify_snaps) {
                    launch_qwen4_split_4way(d_lin_qkvzab, d_lin_qkv, lin_conv_dim, d_lin_z, val_dim,
                                            d_lin_a, lin_vh_loc, d_lin_b, lin_vh_loc, T, stream);
                } else {
                    lin_stacked_direct = true;
                }
            } else {
                linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
                linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z);
                gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
                gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, d_lin_b);
            }
            sync_mark(prof.lin_proj_ms, ev0, ev1);
            mark_start();
            int lbase = lw.linear_idx * max_slots;
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            if (L == 1 && !save_verify_snaps && lin_stacked_direct &&
                cfg.linear_value_head_dim == 128 && cfg.linear_conv_kernel_dim == 4 &&
                (lin_vh_loc % lin_kh_loc) == 0 && rocm_is_wave64()) {
                launch_qwen4_deltanet_fused_l1_batch(
                    d_lin_qkvzab, lw.lin_conv1d_w, d_batch_conv_ptrs + lbase,
                    lw.lin_A_log, lw.lin_dt_bias, d_batch_ssm_ptrs + lbase,
                    lw.lin_norm_w, d_lin_out,
                    B, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, cfg.linear_conv_kernel_dim,
                    cfg.rms_norm_eps, use_sig, lin_n_tot, stream,
                    batch_fp8 ? d_act_fp8 : nullptr,
                    reinterpret_cast<float*>(d_lin_qkv_conv));
            } else {
                launch_qwen4_causal_conv1d_silu_batch(
                    lin_stacked_direct ? d_lin_qkvzab : d_lin_qkv,
                    lw.lin_conv1d_w, d_batch_conv_ptrs + lbase, d_lin_qkv_conv,
                    B, L, lin_conv_dim, cfg.linear_conv_kernel_dim, stream,
                    save_verify_snaps ? (d_batch_conv_snap_ptrs + lbase) : nullptr,
                    lin_stacked_direct ? lin_n_tot : 0);
                if (save_verify_snaps && L <= 8) {
                    for (int b = 0; b < B; ++b) {
                        auto& bsl = slots[h_slots[b]];
                        if (!bsl.verify_lin_qkv_conv.empty()) {
                            Q4_HIP_CHECK(hipMemcpyAsync(bsl.verify_lin_qkv_conv[lw.linear_idx],
                                                        d_lin_qkv_conv + (size_t)b * L * lin_conv_dim,
                                                        sizeof(__hip_bfloat16) * (size_t)L * lin_conv_dim, hipMemcpyDeviceToDevice, stream));
                            Q4_HIP_CHECK(hipMemcpyAsync(bsl.verify_lin_a[lw.linear_idx],
                                                        d_lin_a + (size_t)b * L * lin_vh_loc,
                                                        sizeof(__hip_bfloat16) * (size_t)L * lin_vh_loc, hipMemcpyDeviceToDevice, stream));
                            Q4_HIP_CHECK(hipMemcpyAsync(bsl.verify_lin_b[lw.linear_idx],
                                                        d_lin_b + (size_t)b * L * lin_vh_loc,
                                                        sizeof(__hip_bfloat16) * (size_t)L * lin_vh_loc, hipMemcpyDeviceToDevice, stream));
                        }
                    }
                }
                launch_qwen4_gated_delta_rule_batch(
                    d_lin_qkv_conv,
                    lin_stacked_direct ? (d_lin_qkvzab + lin_conv_dim + val_dim) : d_lin_a,
                    lin_stacked_direct ? (d_lin_qkvzab + lin_conv_dim + val_dim + lin_vh_loc) : d_lin_b,
                    lw.lin_A_log, lw.lin_dt_bias,
                    d_batch_ssm_ptrs + lbase, d_lin_out,
                    B, L, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream,
                    save_verify_snaps ? (d_batch_ssm_snap_ptrs + lbase) : nullptr,
                    lin_stacked_direct ? lin_n_tot : 0);
                launch_qwen4_rmsnorm_gated(
                    d_lin_out,
                    lin_stacked_direct ? (d_lin_qkvzab + lin_conv_dim) : d_lin_z,
                    lw.lin_norm_w, d_lin_out,
                    T * lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream,
                    lin_stacked_direct ? lin_n_tot : 0, lin_stacked_direct ? lin_vh_loc : 0);
            }
            sync_mark(prof.deltanet_ms, ev0, ev1);
            mark_start();
            if (!(batch_fp8 && lin_stacked_direct && cfg.linear_value_head_dim == 128 &&
                  cfg.linear_conv_kernel_dim == 4 && (lin_vh_loc % lin_kh_loc) == 0 && rocm_is_wave64() &&
                  gemm_fp8(T, D, val_dim, d_act_fp8, d_fp8_one, lw.lin_out_fp8_w, d_sub_out))) {
                linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
            }
            sync_mark(prof.lin_proj_ms, ev0, ev1);
        } else {
            mark_start();
            bool attn_stacked_direct = false;
            int attn_n_tot = q_dim * 2 + 2 * kv_dim + idx_qk_dim;
            const int gemv_max_t = rocm_is_wave64() ? 4 : 8;
            if (T <= gemv_max_t && !fast_fp8 && (D % 8) == 0) {
                launch_qwen4_bf16_gemv_4way(
                    d_mixed,
                    lw.attn_q_proj, q_dim * 2, d_attn_qproj,
                    lw.attn_k_proj, kv_dim, d_attn_k,
                    lw.attn_v_proj, kv_dim, d_attn_v,
                    lw.idx_qk_proj, idx_qk_dim, d_idx_qk,
                    T, D, stream);
            } else if (T <= gemv_max_t && fast_fp8 && lw.attn_q_fp4.fp4 && lw.attn_k_fp4.fp4 && lw.attn_v_fp4.fp4 && lw.idx_qk_fp4.fp4 && (D % 32) == 0) {
                launch_qwen4_nvfp4_gemv_4way(
                    d_mixed,
                    lw.attn_q_fp4.fp4, lw.attn_q_fp4.sc, q_dim * 2, d_attn_qproj,
                    lw.attn_k_fp4.fp4, lw.attn_k_fp4.sc, kv_dim, d_attn_k,
                    lw.attn_v_fp4.fp4, lw.attn_v_fp4.sc, nullptr, kv_dim, d_attn_v,
                    lw.idx_qk_fp4.fp4, lw.idx_qk_fp4.sc, nullptr, idx_qk_dim, d_idx_qk,
                    T, D, stream,
                    lw.attn_q_fp4.global_scale, lw.attn_k_fp4.global_scale, lw.attn_v_fp4.global_scale, lw.idx_qk_fp4.global_scale);
            } else if (lw.attn_qkvi_proj) {
                if (!batch_fp8 || !gemm_fp8(T, attn_n_tot, D, d_act_fp8, d_fp8_one, lw.attn_qkvi_fp8, d_attn_qkvi)) {
                    gemm_bf16(T, attn_n_tot, D, d_mixed, lw.attn_qkvi_proj, d_attn_qkvi);
                }
                if (all_dense_attn) {
                    attn_stacked_direct = true;
                } else {
                    launch_qwen4_split_4way(d_attn_qkvi, d_attn_qproj, q_dim * 2, d_attn_k, kv_dim,
                                            d_attn_v, kv_dim, d_idx_qk, idx_qk_dim, T, stream);
                }
            } else {
                linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
                linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);
            }
            sync_mark(prof.full_proj_ms, ev0, ev1);

            mark_start();
            int fbase = lw.full_idx * max_slots;
            if (kv_dtype == KvDtype::BF16 && all_dense_attn && L == 1 && !save_verify_snaps && attn_stacked_direct &&
                cfg.head_dim >= cfg.indexer_head_dim) {
                launch_qwen4_attn_qk_prep_and_qsa_l1_batch(
                    d_attn_qkvi, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate, d_batch_k_ptrs + fbase, d_batch_v_ptrs + fbase,
                    lw.idx_k_norm, d_batch_qsa_tail_ptrs + fbase, d_batch_qsa_comp_ptrs + fbase,
                    B, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                    cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps,
                    attn_n_tot, stream);
                launch_qwen4_dense_attn_batch(
                    d_attn_q, d_attn_gate, d_batch_k_ptrs + fbase, d_batch_v_ptrs + fbase,
                    d_attn_out, B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim, stream,
                    d_attn_split, attn_split_cap_ts, batch_fp8 ? d_act_fp8 : nullptr);
            } else {
                if (kv_dtype == KvDtype::FP8) {
                    launch_qwen4_attn_qk_prep_batch_fp8(
                        attn_stacked_direct ? d_attn_qkvi : d_attn_qproj,
                        attn_stacked_direct ? (d_attn_qkvi + q_dim * 2) : d_attn_k,
                        attn_stacked_direct ? (d_attn_qkvi + q_dim * 2 + kv_dim) : d_attn_v,
                        lw.attn_q_norm, lw.attn_k_norm,
                        d_attn_q, d_attn_gate,
                        d_batch_k_fp8_ptrs + fbase, d_batch_v_fp8_ptrs + fbase,
                        d_batch_ks_ptrs + fbase, d_batch_vs_ptrs + fbase,
                        B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                        cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream,
                        attn_stacked_direct ? attn_n_tot : 0);
                } else {
                    launch_qwen4_attn_qk_prep_batch(
                        attn_stacked_direct ? d_attn_qkvi : d_attn_qproj,
                        attn_stacked_direct ? (d_attn_qkvi + q_dim * 2) : d_attn_k,
                        attn_stacked_direct ? (d_attn_qkvi + q_dim * 2 + kv_dim) : d_attn_v,
                        lw.attn_q_norm, lw.attn_k_norm,
                        d_attn_q, d_attn_gate, d_batch_k_ptrs + fbase, d_batch_v_ptrs + fbase,
                        B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                        cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream,
                        attn_stacked_direct ? attn_n_tot : 0);
                }

                if (all_dense_attn) {
                    launch_qwen4_qsa_k_compress_batch(
                        attn_stacked_direct ? (d_attn_qkvi + q_dim * 2 + 2 * kv_dim) : d_idx_qk,
                        lw.idx_k_norm, d_batch_qsa_tail_ptrs + fbase, d_batch_qsa_comp_ptrs + fbase,
                        B, L, d_batch_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                        cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, stream,
                        save_verify_snaps ? (d_batch_qsa_snap_ptrs + fbase) : nullptr,
                        attn_stacked_direct ? attn_n_tot : 0);
                    if (kv_dtype == KvDtype::FP8) {
                        launch_qwen4_dense_attn_batch_fp8(
                            d_attn_q, d_attn_gate,
                            d_batch_k_fp8_ptrs + fbase, d_batch_v_fp8_ptrs + fbase,
                            d_batch_ks_ptrs + fbase, d_batch_vs_ptrs + fbase,
                            d_attn_out, B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim, stream,
                            d_attn_split, attn_split_cap_ts, batch_fp8 ? d_act_fp8 : nullptr);
                    } else {
                        launch_qwen4_dense_attn_batch(
                            d_attn_q, d_attn_gate, d_batch_k_ptrs + fbase, d_batch_v_ptrs + fbase,
                            d_attn_out, B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim, stream,
                            d_attn_split, attn_split_cap_ts);
                    }
                } else {
                    for (int b = 0; b < B; ++b) {
                        auto& sl = slots[h_slots[b]];
                        size_t tok_off = (size_t)b * L;
                        launch_qwen4_qsa_prep_and_compress(
                            d_idx_qk + tok_off * idx_qk_dim, lw.idx_q_norm, lw.idx_k_norm,
                            d_idx_q + tok_off * cfg.indexer_n_heads * cfg.indexer_head_dim,
                            sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                            L, h_positions[b], cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                            cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, stream,
                            save_verify_snaps ? sl.verify_qsa_tail_snaps[lw.full_idx] : nullptr);
                        if (kv_dtype == KvDtype::FP8) {
                            launch_qwen4_sparse_attn_fp8(
                                d_attn_q + tok_off * q_dim, d_attn_gate + tok_off * q_dim,
                                sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                                sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                                d_idx_q + tok_off * cfg.indexer_n_heads * cfg.indexer_head_dim,
                                sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel,
                                d_attn_out + tok_off * q_dim,
                                L, h_positions[b], q_heads_loc, kv_heads_loc, cfg.head_dim,
                                cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                                stream);
                        } else {
                            launch_qwen4_sparse_attn(
                                d_attn_q + tok_off * q_dim, d_attn_gate + tok_off * q_dim,
                                sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                                d_idx_q + tok_off * cfg.indexer_n_heads * cfg.indexer_head_dim,
                                sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel,
                                d_attn_out + tok_off * q_dim,
                                L, h_positions[b], q_heads_loc, kv_heads_loc, cfg.head_dim,
                                cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                                stream);
                        }
                    }
                }
            }

            sync_mark(prof.full_attn_ms, ev0, ev1);
            mark_start();
            if (!(batch_fp8 && all_dense_attn && attn_stacked_direct && cfg.head_dim == 256 && q_heads_loc == kv_heads_loc * 8 &&
                  gemm_fp8(T, D, q_dim, d_act_fp8, d_fp8_one, lw.attn_o_fp8_w, d_sub_out))) {
                linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
            }
            sync_mark(prof.full_proj_ms, ev0, ev1);
        }

        run_hc_pre(lw.mlp_hc, true, true);

        mark_start();
        if (T >= 8 && T <= 128 && e_count_loc <= 256 && lw.w_gu_swz && lw.shared_gu_glogit &&
            (D % 64) == 0 && (inter % 64) == 0 && (sh_inter % 8) == 0) {
            int n_pad = (E + 2 * sh_inter + 1 + 15) & ~15;
            if (!batch_fp8 || !gemm_fp8(T, n_pad, D, d_act_fp8, d_fp8_one, lw.shared_gu_glogit_fp8, d_lin_qkvzab)) {
                gemm_bf16(T, n_pad, D, d_mixed, lw.shared_gu_glogit, d_lin_qkvzab);
            }
            launch_qwen4_router_and_shared_swiglu(
                d_lin_qkvzab, d_topk_ids, d_topk_weights, d_shared_gate, d_shared_glogit,
                T, E, K, cfg.norm_topk_prob, sh_inter, n_pad, stream);
            bool fuse_shared_down = (lw.shared_down_swz != nullptr && (D % 16) == 0 && (sh_inter % 32) == 0);
            if (!fuse_shared_down) {
                gemm_bf16(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, d_shared_out);
            }
            if (fast_fp8 && d_act_fp8 && (D % 128) == 0 && (inter % 128) == 0) {
                launch_qwen4_moe_nvfp4_grouped_bm16_fp8(
                    d_mixed, batch_fp8 ? d_act_fp8 : nullptr, d_act_fp8,
                    d_topk_ids, d_topk_weights,
                    lw.w_gu_swz, lw.w_gu_sc_swz, lw.w_gate_gs, lw.w_up_gs,
                    lw.w_down_swz, lw.w_down_sc_swz, lw.w_down_gs,
                    d_moe_exp_offsets, d_moe_sorted_tk, d_moe_tk_to_sorted, d_moe_tile_buf,
                    reinterpret_cast<uint8_t*>(d_moe_act), d_moe_down_sorted, nullptr,
                    fuse_shared_down ? nullptr : d_shared_out, d_shared_glogit,
                    cur_hyper, cur_hc_inj, hc,
                    T, E, D, inter, K, stream, e_start_loc, e_count_loc,
                    fuse_shared_down ? d_shared_gate : nullptr,
                    fuse_shared_down ? lw.shared_down_swz : nullptr,
                    fuse_shared_down ? sh_inter : 0);
            } else {
                launch_qwen4_moe_nvfp4_grouped_bm16(
                    d_mixed, d_topk_ids, d_topk_weights,
                    lw.w_gu_swz, lw.w_gu_sc_swz, lw.w_gate_gs, lw.w_up_gs,
                    lw.w_down_swz, lw.w_down_sc_swz, lw.w_down_gs,
                    d_moe_exp_offsets, d_moe_sorted_tk, d_moe_tk_to_sorted, d_moe_tile_buf,
                    d_moe_act, d_moe_down_sorted, nullptr,
                    fuse_shared_down ? nullptr : d_shared_out, d_shared_glogit,
                    cur_hyper, cur_hc_inj, hc,
                    T, E, D, inter, K, stream, e_start_loc, e_count_loc,
                    fuse_shared_down ? d_shared_gate : nullptr,
                    fuse_shared_down ? lw.shared_down_swz : nullptr,
                    fuse_shared_down ? sh_inter : 0);
            }
            sync_mark(prof.moe_ms, ev0, ev1);
        } else {
            gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
            launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
            if (lw.moe_cold) {
                stage_cold_moe(lw, l, T, d_topk_ids, d_topk_pool_ids);
                if (T <= 64 && (D % 32) == 0 && (inter % 32) == 0 && (sh_inter % 8) == 0) {
                    if (lw.moe_is_fp8) {
                        launch_qwen4_moe_shared_fp8(
                            d_mixed, d_topk_pool_ids, d_topk_weights,
                            pool_w_gate, reinterpret_cast<const float*>(pool_w_gate_sc),
                            pool_w_up,   reinterpret_cast<const float*>(pool_w_up_sc),
                            pool_w_down, reinterpret_cast<const float*>(pool_w_down_sc),
                            lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                            d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                            cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, 0, cold_pool_slots,
                            fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                            fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                            fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
                    } else {
                        launch_qwen4_moe_shared_nvfp4(
                            d_mixed, d_topk_pool_ids, d_topk_weights,
                            pool_w_gate, pool_w_gate_sc, pool_w_gate_gs,
                            pool_w_up,   pool_w_up_sc,   pool_w_up_gs,
                            pool_w_down, pool_w_down_sc, pool_w_down_gs,
                            lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                            d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                            cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, 0, cold_pool_slots);
                    }
                } else if (T >= 32) {
                    if (lw.moe_is_fp8) {
                        launch_qwen4_moe_fp8_prefill(
                            d_mixed, d_topk_pool_ids, d_topk_weights,
                            pool_w_gate, reinterpret_cast<const float*>(pool_w_gate_sc),
                            pool_w_up,   reinterpret_cast<const float*>(pool_w_up_sc),
                            pool_w_down, reinterpret_cast<const float*>(pool_w_down_sc),
                            d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                            d_moe_sorted_tk, d_moe_tk_to_sorted,
                            d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                            d_sub_out, T, cold_pool_slots, D, inter, K, stream, 0, cold_pool_slots, d_moe_tile_buf);
                    } else {
                        launch_qwen4_moe_nvfp4_prefill(
                            d_mixed, d_topk_pool_ids, d_topk_weights,
                            pool_w_gate, pool_w_gate_sc, pool_w_gate_gs,
                            pool_w_up,   pool_w_up_sc,   pool_w_up_gs,
                            pool_w_down, pool_w_down_sc, pool_w_down_gs,
                            d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                            d_moe_sorted_tk, d_moe_tk_to_sorted,
                            d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                            d_sub_out, T, cold_pool_slots, D, inter, K, stream, 0, cold_pool_slots, d_moe_tile_buf,
                            static_cast<int>(cold_unique.size()));
                    }
                } else {
                    if (lw.moe_is_fp8) {
                        launch_qwen4_moe_fp8(
                            d_mixed, d_topk_pool_ids, d_topk_weights,
                            pool_w_gate, reinterpret_cast<const float*>(pool_w_gate_sc),
                            pool_w_up,   reinterpret_cast<const float*>(pool_w_up_sc),
                            pool_w_down, reinterpret_cast<const float*>(pool_w_down_sc),
                            d_moe_act, d_sub_out, T, D, inter, K, stream, 0, cold_pool_slots);
                    } else {
                        launch_qwen4_moe_nvfp4(
                            d_mixed, d_topk_pool_ids, d_topk_weights,
                            pool_w_gate, pool_w_gate_sc, pool_w_gate_gs,
                            pool_w_up,   pool_w_up_sc,   pool_w_up_gs,
                            pool_w_down, pool_w_down_sc, pool_w_down_gs,
                            d_moe_act, d_sub_out, T, D, inter, K, stream, 0, cold_pool_slots);
                    }
                }
                sync_mark(prof.moe_ms, ev0, ev1);
            } else if (T <= 64 && (D % 32) == 0 && (inter % 32) == 0 && (sh_inter % 8) == 0) {
                if (lw.moe_is_fp8) {
                    launch_qwen4_moe_shared_fp8(
                        d_mixed, d_topk_ids, d_topk_weights,
                        lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                        lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                        lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                        lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                        d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                        cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, e_start_loc, e_count_loc,
                        fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                        fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                        fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
                } else {
                    launch_qwen4_moe_shared_nvfp4(
                        d_mixed, d_topk_ids, d_topk_weights,
                        lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                        lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                        lw.w_down, lw.w_down_sc, lw.w_down_gs,
                        lw.shared_gate_proj, lw.shared_up_proj, lw.shared_down_proj, lw.shared_expert_gate,
                        d_moe_act, d_shared_gate, d_shared_glogit, nullptr,
                        cur_hyper, cur_hc_inj, hc, T, D, inter, sh_inter, K, stream, e_start_loc, e_count_loc,
                        fast_fp8 ? lw.shared_gate_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_gate_fp4.sc : nullptr, lw.shared_gate_fp4.global_scale,
                        fast_fp8 ? lw.shared_up_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_up_fp4.sc : nullptr, lw.shared_up_fp4.global_scale,
                        fast_fp8 ? lw.shared_down_fp4.fp4 : nullptr, fast_fp8 ? lw.shared_down_fp4.sc : nullptr, lw.shared_down_fp4.global_scale);
                }
                sync_mark(prof.moe_ms, ev0, ev1);
            } else {
                if (T >= 32) {
                    if (lw.moe_is_fp8) {
                        launch_qwen4_moe_fp8_prefill(
                            d_mixed, d_topk_ids, d_topk_weights,
                            lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                            lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                            lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                            d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                            d_moe_sorted_tk, d_moe_tk_to_sorted,
                            d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                            d_sub_out, T, E, D, inter, K, stream, e_start_loc, e_count_loc, d_moe_tile_buf);
                    } else {
                        launch_qwen4_moe_nvfp4_prefill(
                            d_mixed, d_topk_ids, d_topk_weights,
                            lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                            lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                            lw.w_down, lw.w_down_sc, lw.w_down_gs,
                            d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                            d_moe_sorted_tk, d_moe_tk_to_sorted,
                            d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                            d_sub_out, T, E, D, inter, K, stream, e_start_loc, e_count_loc, d_moe_tile_buf);
                    }
                } else {
                    if (lw.moe_is_fp8) {
                        launch_qwen4_moe_fp8(
                            d_mixed, d_topk_ids, d_topk_weights,
                            lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                            lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                            lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                            d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
                    } else {
                        launch_qwen4_moe_nvfp4(
                            d_mixed, d_topk_ids, d_topk_weights,
                            lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
                            lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
                            lw.w_down, lw.w_down_sc, lw.w_down_gs,
                            d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
                    }
                }
                sync_mark(prof.moe_ms, ev0, ev1);
            }

            // Shared expert + HC inject: run whenever the fused T<=64 kernel did not run
            // (covers both cold-MoE T>64 and resident T>64 / non-aligned dims).
            if (!(T <= 64 && (D % 32) == 0 && (inter % 32) == 0 && (sh_inter % 8) == 0)) {
                mark_start();
                if (T <= 8 && !fast_fp8 && (D % 8) == 0 && (sh_inter % 8) == 0) {
                    launch_qwen4_shared_gate_up_swiglu(
                        d_mixed, lw.shared_gate_proj, lw.shared_up_proj, lw.shared_expert_gate,
                        d_shared_gate, d_shared_glogit, T, sh_inter, D, stream);
                    launch_qwen4_shared_down_add(
                        d_shared_gate, lw.shared_down_proj, d_shared_glogit, d_sub_out,
                        T, D, sh_inter, stream);
                } else {
                    linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
                    linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj, lw.shared_up_fp4, d_shared_up);
                    launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
                    linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
                    gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
                    launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
                }
                sync_mark(prof.shared_ms, ev0, ev1);
                mark_start();
                launch_qwen4_hc_inject(cur_hyper, d_sub_out, cur_hc_inj, cur_hyper, T, hc, D, stream);
                sync_mark(prof.hc_ms, ev0, ev1);
            }
        }

        if (df2.loaded && d_aux_taps && tap_mode != 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l) {
                    __hip_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    if (tap_mode == 0) {
                        launch_qwen4_hc_mean(cur_hyper, dst, T, hc, D, stream);
                    } else {
                        for (int t = 0; t < T; ++t) {
                            Q4_HIP_CHECK(hipMemcpyAsync(dst + (size_t)t * D, cur_hyper + (size_t)t * hc_D,
                                                        sizeof(__hip_bfloat16) * D, hipMemcpyDeviceToDevice, stream));
                        }
                    }
                }
            }
        }
    }

    run_hc_pre(final_hc, false);
    if (profile_stages) {
        Q4_HIP_CHECK(hipEventDestroy(ev0));
        Q4_HIP_CHECK(hipEventDestroy(ev1));
    }
}

void Qwen4Model::forward_batch_decode_step_gpu(int B) {
    forward_batch_hidden_gpu(B, 1, false, true);
    if (!(fast_fp8 && d_act_fp8 && d_fp8_one && B >= 8 && B <= 128 &&
          gemm_fp8(B, cfg.vocab_size, cfg.hidden_size, d_act_fp8, d_fp8_one, lm_head_fp8_w, d_logits))) {
        linear_proj(B, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    }
}

void Qwen4Model::forward_batch_decode_step(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B) {
    bool all_dense_attn = true;
    for (int b = 0; b < B; ++b) {
        if (h_positions[b] + 1 > cfg.indexer_budget) all_dense_attn = false;
    }
    bool graph_ok = (use_cuda_graph && !profile_stages && all_dense_attn && B >= 2 && B <= max_slots);
    if (graph_ok) {
        const int n_lin = cfg.num_linear_layers();
        const int n_full = cfg.num_full_layers();
        Q4_HIP_CHECK(hipMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * B, hipMemcpyHostToDevice, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(d_batch_pos, h_positions, sizeof(int32_t) * B, hipMemcpyHostToDevice, stream));
        bool same_slots = (last_batch_decode_slots.size() == (size_t)B &&
                           std::memcmp(last_batch_decode_slots.data(), h_slots, sizeof(int32_t) * B) == 0);
        if (!same_slots) {
            for (int b = 0; b < B; ++b) {
                auto& sl = slots[h_slots[b]];
                h_batch_ple_hist_ptrs[b] = sl.ple_tok_hist;
                h_batch_ple_conv_ptrs[b] = sl.ple_conv_state;
                for (int i = 0; i < n_lin; ++i) {
                    h_batch_conv_ptrs[i * max_slots + b] = sl.lin_conv_state[i];
                    h_batch_ssm_ptrs[i * max_slots + b] = sl.lin_ssm_state[i];
                }
                for (int i = 0; i < n_full; ++i) {
                    if (kv_dtype == KvDtype::FP8) {
                        h_batch_k_fp8_ptrs[i * max_slots + b] = sl.k_cache_fp8[i];
                        h_batch_v_fp8_ptrs[i * max_slots + b] = sl.v_cache_fp8[i];
                        h_batch_ks_ptrs[i * max_slots + b] = sl.k_scale[i];
                        h_batch_vs_ptrs[i * max_slots + b] = sl.v_scale[i];
                    } else {
                        h_batch_k_ptrs[i * max_slots + b] = sl.k_cache[i];
                        h_batch_v_ptrs[i * max_slots + b] = sl.v_cache[i];
                    }
                    h_batch_qsa_tail_ptrs[i * max_slots + b] = sl.idx_k_tail[i];
                    h_batch_qsa_comp_ptrs[i * max_slots + b] = sl.idx_comp_k[i];
                }
            }
            Q4_HIP_CHECK(hipMemcpyAsync(d_batch_ple_hist_ptrs, h_batch_ple_hist_ptrs.data(), sizeof(int64_t*) * B, hipMemcpyHostToDevice, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(d_batch_ple_conv_ptrs, h_batch_ple_conv_ptrs.data(), sizeof(__hip_bfloat16*) * B, hipMemcpyHostToDevice, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(d_batch_conv_ptrs, h_batch_conv_ptrs.data(), sizeof(__hip_bfloat16*) * h_batch_conv_ptrs.size(), hipMemcpyHostToDevice, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(d_batch_ssm_ptrs, h_batch_ssm_ptrs.data(), sizeof(float*) * h_batch_ssm_ptrs.size(), hipMemcpyHostToDevice, stream));
            if (kv_dtype == KvDtype::FP8) {
                Q4_HIP_CHECK(hipMemcpyAsync(d_batch_k_fp8_ptrs, h_batch_k_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_k_fp8_ptrs.size(), hipMemcpyHostToDevice, stream));
                Q4_HIP_CHECK(hipMemcpyAsync(d_batch_v_fp8_ptrs, h_batch_v_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_v_fp8_ptrs.size(), hipMemcpyHostToDevice, stream));
                Q4_HIP_CHECK(hipMemcpyAsync(d_batch_ks_ptrs, h_batch_ks_ptrs.data(), sizeof(float*) * h_batch_ks_ptrs.size(), hipMemcpyHostToDevice, stream));
                Q4_HIP_CHECK(hipMemcpyAsync(d_batch_vs_ptrs, h_batch_vs_ptrs.data(), sizeof(float*) * h_batch_vs_ptrs.size(), hipMemcpyHostToDevice, stream));
            } else {
                Q4_HIP_CHECK(hipMemcpyAsync(d_batch_k_ptrs, h_batch_k_ptrs.data(), sizeof(__hip_bfloat16*) * h_batch_k_ptrs.size(), hipMemcpyHostToDevice, stream));
                Q4_HIP_CHECK(hipMemcpyAsync(d_batch_v_ptrs, h_batch_v_ptrs.data(), sizeof(__hip_bfloat16*) * h_batch_v_ptrs.size(), hipMemcpyHostToDevice, stream));
            }
            Q4_HIP_CHECK(hipMemcpyAsync(d_batch_qsa_tail_ptrs, h_batch_qsa_tail_ptrs.data(), sizeof(__hip_bfloat16*) * h_batch_qsa_tail_ptrs.size(), hipMemcpyHostToDevice, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(d_batch_qsa_comp_ptrs, h_batch_qsa_comp_ptrs.data(), sizeof(__hip_bfloat16*) * h_batch_qsa_comp_ptrs.size(), hipMemcpyHostToDevice, stream));
            last_batch_decode_slots.assign(h_slots, h_slots + B);
        }
        if (!batch_decode_graph_warmed[B]) {
            forward_batch_decode_step_gpu(B);
            batch_decode_graph_warmed[B] = true;
        } else {
            if (!batch_decode_graphs[B]) {
                hipGraph_t graph = nullptr;
                Q4_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                forward_batch_decode_step_gpu(B);
                Q4_HIP_CHECK(hipStreamEndCapture(stream, &graph));
                Q4_HIP_CHECK(hipGraphInstantiate(&batch_decode_graphs[B], graph, nullptr, nullptr, 0));
                (void)hipGraphDestroy(graph);
            }
            Q4_HIP_CHECK(hipGraphLaunch(batch_decode_graphs[B], stream));
        }
    } else {
        forward_batch_hidden(h_tokens, h_slots, h_positions, B, 1, false);
        hipEvent_t ev0 = nullptr, ev1 = nullptr;
        if (profile_stages) {
            Q4_HIP_CHECK(hipEventCreate(&ev0));
            Q4_HIP_CHECK(hipEventCreate(&ev1));
            Q4_HIP_CHECK(hipEventRecord(ev0, stream));
        }
        if (!(!kv_stream && fast_fp8 && d_act_fp8 && d_fp8_one && B >= 8 && B <= 128 &&
              cfg.hc_count == 4 && (cfg.hidden_size % 16) == 0 && (cfg.hc_lowrank % 32) == 0 && final_hc.up_swz_weight != nullptr &&
              gemm_fp8(B, cfg.vocab_size, cfg.hidden_size, d_act_fp8, d_fp8_one, lm_head_fp8_w, d_logits))) {
            linear_proj(B, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        }
        if (profile_stages) {
            Q4_HIP_CHECK(hipEventRecord(ev1, stream));
            Q4_HIP_CHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            Q4_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            prof.head_ms += ms;
            Q4_HIP_CHECK(hipEventDestroy(ev0));
            Q4_HIP_CHECK(hipEventDestroy(ev1));
        }
    }
}

void Qwen4Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        h_out_tokens[0] = forward_and_greedy(&h_tokens[0], 1, h_positions[0], h_slots[0]);
        return;
    }
    if (expert_pool_ != nullptr) {
        for (int b = 0; b < B; ++b) {
            h_out_tokens[b] = forward_and_greedy(&h_tokens[b], 1, h_positions[b], h_slots[b]);
        }
        return;
    }
    for (int b = 0; b < B; ++b) {
        ngram_observe(h_slots[b], h_positions[b], &h_tokens[b], 1);
    }
    forward_batch_decode_step(h_tokens, h_slots, h_positions, B);
    launch_qwen4_argmax_batch(d_logits, B, cfg.vocab_size, d_verify_argmax, stream);
    Q4_HIP_CHECK(hipMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * B, hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
}

void Qwen4Model::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits_flat) {
    if (B <= 0) return;
    if (B == 1) {
        forward_logits(&h_tokens[0], 1, h_positions[0], h_logits_flat, h_slots[0]);
        return;
    }
    if (expert_pool_ != nullptr) {
        h_logits_flat.resize(static_cast<size_t>(B) * static_cast<size_t>(cfg.vocab_size));
        std::vector<float> row;
        for (int b = 0; b < B; ++b) {
            forward_logits(&h_tokens[b], 1, h_positions[b], row, h_slots[b]);
            std::memcpy(h_logits_flat.data() + static_cast<size_t>(b) * static_cast<size_t>(cfg.vocab_size),
                        row.data(), static_cast<size_t>(cfg.vocab_size) * sizeof(float));
        }
        return;
    }
    for (int b = 0; b < B; ++b) {
        ngram_observe(h_slots[b], h_positions[b], &h_tokens[b], 1);
    }
    forward_batch_decode_step(h_tokens, h_slots, h_positions, B);
    size_t n_logits = (size_t)B * (size_t)cfg.vocab_size;
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);
    h_logits_flat.resize(n_logits);
    Q4_HIP_CHECK(hipMemcpyAsync(h_logits_flat.data(), d_logits_f32, sizeof(float) * n_logits, hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
}

void Qwen4Model::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    for (int b = 0; b < B; ++b) {
        ngram_observe(h_slots[b], h_positions[b], &h_tokens[b], 1);
    }
    if (B == 1) {
        int slot_id = h_slots[0];
        int start_pos = h_positions[0];
        bool graph_ok = (use_cuda_graph && !profile_stages);
        if (graph_ok) {
            Q4_HIP_CHECK(hipMemcpyAsync(d_tokens, &h_tokens[0], sizeof(int32_t), hipMemcpyHostToDevice, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
            if (slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
                slot_prefilled_pos[slot_id] = start_pos + 1;
            }
            if (!decode_graph_warmed[slot_id]) {
                forward_decode_step_gpu(slot_id);
                decode_graph_warmed[slot_id] = true;
            } else {
                if (!decode_graph_ready[slot_id]) {
                    hipGraph_t graph = nullptr;
                    Q4_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                    forward_decode_step_gpu(slot_id);
                    Q4_HIP_CHECK(hipStreamEndCapture(stream, &graph));
                    Q4_HIP_CHECK(hipGraphInstantiate(&decode_graphs[slot_id], graph, nullptr, nullptr, 0));
                    (void)hipGraphDestroy(graph);
                    decode_graph_ready[slot_id] = true;
                }
                Q4_HIP_CHECK(hipGraphLaunch(decode_graphs[slot_id], stream));
            }
        } else {
            forward_hidden(&h_tokens[0], 1, start_pos, slot_id);
            linear_proj(1, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        }
    } else {
        forward_batch_decode_step(h_tokens, h_slots, h_positions, B);
    }

    size_t n_logits = (size_t)B * (size_t)cfg.vocab_size;
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);

    bool seq_force_cpu[kMaxDFlash2Slots] = {};
    bool seq_ok[kMaxDFlash2Slots] = {};
    bool any_fallback = false;
    if (B <= kMaxDFlash2Slots && B <= kSampledVerifyMaxRows) {
        SampledVerifyExtractArgs args{};
        int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
        std::vector<SparseDryEntry> h_dry_entries;
        for (int b = 0; b < B; ++b) {
            fill_verify_row_args(
                args, b, 0, nullptr,
                temps[b], top_ps[b],
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0);
            float mp = min_ps ? min_ps[b] : 0.0f;
            const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
            bool dry_ok = pack_sparse_dry_block(dt, nullptr, 0, b, h_dry_offsets, h_dry_entries);
            seq_force_cpu[b] = (mp > 0.0f) || !dry_ok;
        }
        const SparseDryEntry* dry_ent_ptr = nullptr;
        const int32_t* dry_off_ptr = nullptr;
        if (!h_dry_entries.empty()) {
            Q4_HIP_CHECK(hipMemcpyAsync(d_dry_entries, h_dry_entries.data(),
                                        h_dry_entries.size() * sizeof(SparseDryEntry),
                                        hipMemcpyHostToDevice, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(d_dry_offsets, h_dry_offsets,
                                        (size_t)(B + 1) * sizeof(int32_t),
                                        hipMemcpyHostToDevice, stream));
            dry_ent_ptr = d_dry_entries;
            dry_off_ptr = d_dry_offsets;
        }
        launch_sampled_verify_extract(
            d_logits_f32, d_sampled_summaries, d_sampled_cands,
            B, 0, cfg.vocab_size, 0, cfg.vocab_size,
            cfg.final_logit_softcapping, args, stream, dry_ent_ptr, dry_off_ptr);
        Q4_HIP_CHECK(hipMemcpyAsync(h_sampled_sums_pin, d_sampled_summaries,
                                    (size_t)B * sizeof(SampledRowSummary), hipMemcpyDeviceToHost, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(h_sampled_cands_pin, d_sampled_cands,
                                    (size_t)B * kSampledVerifyMaxCand * sizeof(SampledCand), hipMemcpyDeviceToHost, stream));
        Q4_HIP_CHECK(hipStreamSynchronize(stream));

        for (int b = 0; b < B; ++b) {
            if (!seq_force_cpu[b]) {
                SpecVerifyResult sr{};
                seq_ok[b] = speculative_verify_from_shards(
                    h_sampled_sums_pin, h_sampled_cands_pin, 1, B, b, 0,
                    cfg.vocab_size, nullptr,
                    temps[b], top_ps[b], *rngs[b], sr,
                    top_ks ? top_ks[b] : 0, nullptr);
                if (seq_ok[b]) h_out_tokens[b] = sr.next_token;
            }
            if (!seq_ok[b]) any_fallback = true;
        }
    } else {
        any_fallback = true;
    }

    if (any_fallback) {
        std::vector<float> h_logits_flat(n_logits);
        Q4_HIP_CHECK(hipMemcpyAsync(h_logits_flat.data(), d_logits_f32, sizeof(float) * n_logits, hipMemcpyDeviceToHost, stream));
        Q4_HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<std::pair<int32_t, float>> dry_pens;
        for (int b = 0; b < B; ++b) {
            if (b < kMaxDFlash2Slots && seq_ok[b]) continue;
            float tb = think_trackers && think_trackers[b] ? think_trackers[b]->end_message_bias() : 0.0f;
            int32_t btok = (tb > 0.0f && think_trackers && think_trackers[b]) ? think_trackers[b]->end_message_id : -1;
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                dry_pens.clear();
                dry_trackers[b]->compute_penalties(nullptr, 0, dry_pens);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            h_out_tokens[b] = sample_token(
                h_logits_flat.data() + (size_t)b * (size_t)cfg.vocab_size, cfg.vocab_size,
                temps[b], top_ps[b], *rngs[b], cfg.final_logit_softcapping, btok, tb,
                top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f, dp);
        }
    }
}

void Qwen4Model::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    for (int b = 0; b < B; ++b) {
        commit_dspark_context(counts[b], start_pos[b], slot_ids[b], aux_tok_offsets[b]);
    }
}

void Qwen4Model::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
    int B, int num_draft, int32_t* h_out_drafts_flat,
    const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q_flat) {
    for (int b = 0; b < B; ++b) {
        draft_tokens(
            h_anchors[b], h_pos[b], num_draft,
            h_out_drafts_flat + (size_t)b * num_draft, h_slots[b],
            h_sel_params ? &h_sel_params[b] : nullptr,
            h_out_q_flat ? (h_out_q_flat + (size_t)b * num_draft) : nullptr);
    }
}

void Qwen4Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        forward_verify_greedy(h_tokens, L, h_positions[0], h_out_tokens, h_slots[0]);
        return;
    }
    for (int b = 0; b < B; ++b) {
        ngram_observe(h_slots[b], h_positions[b], h_tokens + (size_t)b * L, L);
        auto& sl = slots[h_slots[b]];
        Q4_HIP_CHECK(hipMemcpyAsync(sl.h_ple_hist_pre, sl.ple_tok_hist, sizeof(sl.h_ple_hist_pre), hipMemcpyDeviceToHost, stream));
        sl.last_verify_L = L;
        for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[b * L + i];
    }
    Q4_HIP_CHECK(hipStreamSynchronize(stream));

    int T = B * L;
    forward_batch_hidden(h_tokens, h_slots, h_positions, B, L, true);
    linear_proj(T, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    launch_qwen4_argmax_batch(d_logits, T, cfg.vocab_size, d_verify_argmax, stream);
    Q4_HIP_CHECK(hipMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * T, hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
}

void Qwen4Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    if (B == 1) {
        h_out_results[0] = forward_verify_sampled(
            h_tokens, L, h_positions[0], temps[0], top_ps[0], *rngs[0],
            think_trackers ? think_trackers[0] : nullptr,
            top_ks ? top_ks[0] : 0,
            draft_dists ? draft_dists[0] : nullptr,
            min_ps ? min_ps[0] : 0.0f,
            dry_trackers ? dry_trackers[0] : nullptr,
            h_slots[0]);
        return;
    }
    for (int b = 0; b < B; ++b) {
        ngram_observe(h_slots[b], h_positions[b], h_tokens + (size_t)b * L, L);
        auto& sl = slots[h_slots[b]];
        Q4_HIP_CHECK(hipMemcpyAsync(sl.h_ple_hist_pre, sl.ple_tok_hist, sizeof(sl.h_ple_hist_pre), hipMemcpyDeviceToHost, stream));
        sl.last_verify_L = L;
        for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[b * L + i];
    }
    Q4_HIP_CHECK(hipStreamSynchronize(stream));

    int T = B * L;
    forward_batch_hidden(h_tokens, h_slots, h_positions, B, L, true);
    linear_proj(T, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    size_t n_logits = (size_t)T * (size_t)cfg.vocab_size;
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);

    bool seq_ok[kMaxDFlash2Slots] = {};
    bool any_fallback = false;
    if (B <= kMaxDFlash2Slots && T <= kSampledVerifyMaxRows) {
        SampledVerifyExtractArgs args{};
        int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
        std::vector<SparseDryEntry> h_dry_entries;
        bool seq_force_cpu[kMaxDFlash2Slots] = {};
        for (int b = 0; b < B; ++b) {
            fill_verify_row_args(
                args, b * L, L - 1, h_tokens + b * L + 1,
                temps[b], top_ps[b],
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0);
            float mp = min_ps ? min_ps[b] : 0.0f;
            const DryRepetitionTracker* dt = dry_trackers ? dry_trackers[b] : nullptr;
            bool dry_ok = pack_sparse_dry_block(dt, h_tokens + b * L + 1, L - 1, b * L, h_dry_offsets, h_dry_entries);
            seq_force_cpu[b] = (mp > 0.0f) || !dry_ok;
        }
        const SparseDryEntry* dry_ent_ptr = nullptr;
        const int32_t* dry_off_ptr = nullptr;
        if (!h_dry_entries.empty()) {
            Q4_HIP_CHECK(hipMemcpyAsync(d_dry_entries, h_dry_entries.data(),
                                        h_dry_entries.size() * sizeof(SparseDryEntry),
                                        hipMemcpyHostToDevice, stream));
            Q4_HIP_CHECK(hipMemcpyAsync(d_dry_offsets, h_dry_offsets,
                                        (size_t)(T + 1) * sizeof(int32_t),
                                        hipMemcpyHostToDevice, stream));
            dry_ent_ptr = d_dry_entries;
            dry_off_ptr = d_dry_offsets;
        }
        launch_sampled_verify_extract(
            d_logits_f32, d_sampled_summaries, d_sampled_cands,
            T, 0, cfg.vocab_size, 0, cfg.vocab_size,
            cfg.final_logit_softcapping, args, stream, dry_ent_ptr, dry_off_ptr);
        Q4_HIP_CHECK(hipMemcpyAsync(h_sampled_sums_pin, d_sampled_summaries,
                                    (size_t)T * sizeof(SampledRowSummary), hipMemcpyDeviceToHost, stream));
        Q4_HIP_CHECK(hipMemcpyAsync(h_sampled_cands_pin, d_sampled_cands,
                                    (size_t)T * kSampledVerifyMaxCand * sizeof(SampledCand), hipMemcpyDeviceToHost, stream));
        Q4_HIP_CHECK(hipStreamSynchronize(stream));

        for (int b = 0; b < B; ++b) {
            if (!seq_force_cpu[b]) {
                SpecVerifyResult sr{};
                seq_ok[b] = speculative_verify_from_shards(
                    h_sampled_sums_pin, h_sampled_cands_pin, 1, T, b * L, L - 1,
                    cfg.vocab_size, h_tokens + b * L + 1,
                    temps[b], top_ps[b], *rngs[b], sr,
                    top_ks ? top_ks[b] : 0,
                    draft_dists ? draft_dists[b] : nullptr);
                if (seq_ok[b]) h_out_results[b] = sr;
            }
            if (!seq_ok[b]) any_fallback = true;
        }
    } else {
        any_fallback = true;
    }

    if (any_fallback) {
        h_verify_logits_f32.resize(n_logits);
        Q4_HIP_CHECK(hipMemcpyAsync(h_verify_logits_f32.data(), d_logits_f32, sizeof(float) * n_logits, hipMemcpyDeviceToHost, stream));
        Q4_HIP_CHECK(hipStreamSynchronize(stream));

        for (int b = 0; b < B; ++b) {
            if (b < kMaxDFlash2Slots && seq_ok[b]) continue;
            const float* row_logits = h_verify_logits_f32.data() + (size_t)b * L * cfg.vocab_size;
            h_out_results[b] = speculative_verify_sequence(
                row_logits, L - 1, cfg.vocab_size, h_tokens + b * L + 1,
                temps[b], top_ps[b], *rngs[b], 0.0f,
                draft_dists ? draft_dists[b] : nullptr,
                think_trackers ? think_trackers[b] : nullptr,
                top_ks ? top_ks[b] : 0,
                min_ps ? min_ps[b] : 0.0f,
                dry_trackers ? dry_trackers[b] : nullptr);
        }
    }
}

void Qwen4Model::rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B) {
    for (int b = 0; b < B; ++b) {
        rollback_conv_states(h_accepted_lens[b], h_slot_ids[b]);
    }
}

void Qwen4Model::set_expert_pool(ExpertPoolClient* pool, int deadline_ms) {
    expert_pool_ = pool;
    expert_pool_deadline_ms_ = (deadline_ms > 0) ? deadline_ms : kExpertPoolDefaultDeadlineMs;
    if (expert_pool_ != nullptr) {
        use_cuda_graph = false;
    }
}

std::string Qwen4Model::expert_pool_quant_format() const {
    if (layers.empty()) return "nvfp4";
    return layers[0].moe_is_fp8 ? "fp8" : "nvfp4";
}

bool Qwen4Model::eval_routed_experts(
    int layer_idx, int T, int K,
    const uint16_t* act_bf16, const int32_t* ids, const float* weights,
    uint16_t* out_bf16) {
    if (!act_bf16 || !ids || !weights || !out_bf16) return false;
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers.size())) return false;
    if (T <= 0 || T > max_batch_tokens || K <= 0 || K != cfg.num_experts_per_tok) return false;
    if (tp_size > 1) return false;
    const auto& lw = layers[static_cast<size_t>(layer_idx)];
    if (lw.moe_cold) return false;
    std::lock_guard<std::mutex> lk(expert_pool_eval_mu_);
    const int D = cfg.hidden_size;
    const int inter = cfg.moe_intermediate_size;
    const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
    const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
    Q4_HIP_CHECK(hipMemcpyAsync(d_mixed, act_bf16, act_elems * sizeof(uint16_t), hipMemcpyHostToDevice, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(d_topk_ids, ids, route_elems * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    Q4_HIP_CHECK(hipMemcpyAsync(d_topk_weights, weights, route_elems * sizeof(float), hipMemcpyHostToDevice, stream));
    if (lw.moe_is_fp8) {
        launch_qwen4_moe_fp8(
            d_mixed, d_topk_ids, d_topk_weights,
            lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
            lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
            lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
            d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
    } else {
        launch_qwen4_moe_nvfp4(
            d_mixed, d_topk_ids, d_topk_weights,
            lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
            lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
            lw.w_down, lw.w_down_sc, lw.w_down_gs,
            d_moe_act, d_sub_out, T, D, inter, K, stream, e_start_loc, e_count_loc);
    }
    Q4_HIP_CHECK(hipMemcpyAsync(out_bf16, d_sub_out, act_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, stream));
    Q4_HIP_CHECK(hipStreamSynchronize(stream));
    return true;
}

} // namespace ink
