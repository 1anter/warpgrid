#include "models/muse_glimmer/rocm/dflash2.hpp"
#include "models/muse_glimmer/config.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace ink {

#define MGDF_CHECK_HIP(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        throw std::runtime_error(std::string("MuseGlimmerDF2 HIP error: ") + hipGetErrorString(_e)); \
    } \
} while (0)

#define MGDF_CHECK_HIPBLAS(call) do { \
    hipblasStatus_t _s = (call); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("MuseGlimmerDF2 hipBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

MuseGlimmerDf2Nvfp4Rocm MuseGlimmerDFlash2Rocm::load_nvfp4(SafetensorsFile& st, const std::string& prefix, int N, int K) {
    const std::string w_name = prefix + ".weight";
    const std::string sc_name = prefix + ".weight_scale";
    const std::string gs_name = prefix + ".weight_scale_2";
    const auto& wi = st.info(w_name);
    const auto& sci = st.info(sc_name);
    const auto& gsi = st.info(gs_name);
    MuseGlimmerDf2Nvfp4Rocm w;
    w.N = N;
    w.K = K;

    std::vector<uint8_t> hw(wi.nbytes);
    st.read_into(w_name, hw.data(), hw.size());
    w.fp4 = reinterpret_cast<uint8_t*>(engine.gpu_alloc(hw.size()));
    MGDF_CHECK_HIP(hipMemcpy(w.fp4, hw.data(), hw.size(), hipMemcpyHostToDevice));

    std::vector<uint8_t> hsc(sci.nbytes);
    st.read_into(sc_name, hsc.data(), hsc.size());
    w.sc = reinterpret_cast<uint8_t*>(engine.gpu_alloc(hsc.size()));
    MGDF_CHECK_HIP(hipMemcpy(w.sc, hsc.data(), hsc.size(), hipMemcpyHostToDevice));

    if (gsi.dtype == "F32") {
        st.read_into(gs_name, &w.global_scale, sizeof(float));
    } else if (gsi.dtype == "BF16") {
        uint16_t u16 = 0;
        st.read_into(gs_name, &u16, sizeof(uint16_t));
        uint32_t bits = (uint32_t)u16 << 16;
        std::memcpy(&w.global_scale, &bits, sizeof(float));
    } else {
        throw std::runtime_error("MuseGlimmerDFlash2Rocm: unsupported weight_scale_2 dtype " + gsi.dtype);
    }
    return w;
}

void MuseGlimmerDFlash2Rocm::nvfp4_linear(
    const __hip_bfloat16* X, const MuseGlimmerDf2Nvfp4Rocm& W, __hip_bfloat16* Y, int M, hipStream_t st) {
    if (muse_glimmer_rocm_use_fused_nvfp4_gemv(M)) {
        launch_mg_nvfp4_gemv(X, W.fp4, W.sc, W.global_scale, Y, M, W.N, W.K, st,
                             d_splitk_scratch, splitk_scratch_floats);
        return;
    }
    launch_mg_dequant_nvfp4_to_bf16(W.fp4, W.sc, 1.0f, d_dequant_scratch, W.N, W.K, st);
    const float alpha = W.global_scale;
    const float beta = 0.0f;
    MGDF_CHECK_HIPBLAS(hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        W.N, M, W.K,
        &alpha,
        d_dequant_scratch, HIP_R_16BF, W.K,
        X, HIP_R_16BF, W.K,
        &beta,
        Y, HIP_R_16BF, W.N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

void MuseGlimmerDFlash2Rocm::load(
    const std::string& df2_dir,
    const uint8_t* embed_fp4,
    const uint8_t* embed_sc,
    float embed_gscale,
    const uint8_t* lm_head_fp4,
    const uint8_t* lm_head_sc,
    float lm_head_gscale,
    int target_vocab_size,
    float output_mult,
    float logit_softcap,
    float target_eps,
    hipblasHandle_t shared_hipblas,
    hipStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots) {
    target_embed_fp4 = embed_fp4;
    target_embed_sc = embed_sc;
    target_embed_gscale = embed_gscale;
    target_rms_eps = target_eps;
    target_output_mult = output_mult;
    target_logit_softcap = logit_softcap;
    vocab_size = target_vocab_size;
    hipblas = shared_hipblas;
    stream = shared_stream;

    auto pre_cfg = DFlash2Config::load_from_dir(df2_dir, DFlash2Config::muse_glimmer_defaults());

    DFlash2RocmLoadOptions opts;
    opts.df2_dir = df2_dir;
    opts.defaults = DFlash2Config::muse_glimmer_defaults();
    opts.target_vocab_size = target_vocab_size;
    opts.override_kv_cap = MuseGlimmerConfig::dflash2_kv_cap_for(pre_cfg.sliding_window);
    opts.hipblas = shared_hipblas;
    opts.stream = shared_stream;
    opts.max_ctx_chunk = max_ctx_chunk;
    opts.ctx_cap_limit = 256;
    opts.n_slots = n_slots;
    opts.use_bf16_default_weights = false;
    opts.allocate_default_mlp_scratch = false;
    opts.max_graph_block = 16;

    DFlash2RocmTargetHooks hooks;
    hooks.load_weights = [this](SafetensorsFile& st, const DFlash2Config& c) {
        const int n_taps = (int)c.target_layer_ids.size();
        const int D = c.hidden_size;
        const int q_dim = c.num_heads * c.head_dim;
        const int kv_dim = c.num_kv_heads * c.head_dim;
        df2_fc = load_nvfp4(st, "fc", D, n_taps * D);
        if (c.has_candidate_selector) {
            df2_sel_hproj = engine.load_bf16("candidate_selector.hidden_projection.weight");
        }
        layers.resize((size_t)c.num_layers);
        for (int l = 0; l < c.num_layers; ++l) {
            auto& lw = layers[(size_t)l];
            const std::string p = "layers." + std::to_string(l) + ".";
            if (c.has_dynamic_conv) {
                lw.attn_conv_proj = engine.load_bf16(p + "attention_conv.kernel_projection.weight");
                lw.mlp_conv_proj = engine.load_bf16(p + "mlp_conv.kernel_projection.weight");
            }
            lw.q_proj = load_nvfp4(st, p + "self_attn.q_proj", q_dim, D);
            lw.k_proj = load_nvfp4(st, p + "self_attn.k_proj", kv_dim, D);
            lw.v_proj = load_nvfp4(st, p + "self_attn.v_proj", kv_dim, D);
            lw.o_proj = load_nvfp4(st, p + "self_attn.o_proj", D, q_dim);
            lw.gate_proj = load_nvfp4(st, p + "mlp.gate_proj", c.intermediate_size, D);
            lw.up_proj = load_nvfp4(st, p + "mlp.up_proj", c.intermediate_size, D);
            lw.down_proj = load_nvfp4(st, p + "mlp.down_proj", D, c.intermediate_size);
        }
    };

    hooks.embed_block = [this](const int32_t* d_anchor_tok, int32_t mid, __hip_bfloat16* d_res, int B, int, hipStream_t st) {
        dflash2_rocm::launch_fill_block_tokens(d_anchor_tok, mid, engine.d_df2_tokens, B, st);
        launch_mg_embed_norm_nvfp4(
            engine.d_df2_tokens, target_embed_fp4, target_embed_sc, target_embed_gscale,
            d_res, B, hidden_size, vocab_size, -1.0f, st);
    };
    hooks.fc_proj = [this](const __hip_bfloat16* X, __hip_bfloat16* Y, int M, hipStream_t st) {
        nvfp4_linear(X, df2_fc, Y, M, st);
    };
    hooks.attn_conv_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Y, int M, hipStream_t) {
        engine.bf16_linear(X, layers[(size_t)l].attn_conv_proj, Y, M, engine.cfg.dyn_conv_dim(), hidden_size);
    };
    hooks.mlp_conv_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Y, int M, hipStream_t) {
        engine.bf16_linear(X, layers[(size_t)l].mlp_conv_proj, Y, M, engine.cfg.dyn_conv_dim(), hidden_size);
    };
    hooks.qkv_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Q, __hip_bfloat16* K, __hip_bfloat16* V, int M, hipStream_t st) {
        const auto& lw = layers[(size_t)l];
        if (muse_glimmer_rocm_use_fused_nvfp4_gemv(M)) {
            launch_mg_nvfp4_gemv_qkvg(
                X,
                lw.q_proj.fp4, lw.q_proj.sc, lw.q_proj.global_scale, lw.q_proj.N, Q,
                lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, lw.k_proj.N, K,
                lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, lw.v_proj.N, V,
                nullptr, nullptr, 0.0f, 0, nullptr,
                M, lw.q_proj.K, st);
            return;
        }
        nvfp4_linear(X, lw.q_proj, Q, M, st);
        nvfp4_linear(X, lw.k_proj, K, M, st);
        nvfp4_linear(X, lw.v_proj, V, M, st);
    };
    hooks.kv_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* K, __hip_bfloat16* V, int M, hipStream_t st) {
        const auto& lw = layers[(size_t)l];
        if (muse_glimmer_rocm_use_fused_nvfp4_gemv(M)) {
            launch_mg_nvfp4_gemv_qkvg(
                X,
                lw.k_proj.fp4, lw.k_proj.sc, lw.k_proj.global_scale, lw.k_proj.N, K,
                lw.v_proj.fp4, lw.v_proj.sc, lw.v_proj.global_scale, lw.v_proj.N, V,
                nullptr, nullptr, 0.0f, 0, nullptr,
                nullptr, nullptr, 0.0f, 0, nullptr,
                M, lw.k_proj.K, st);
            return;
        }
        nvfp4_linear(X, lw.k_proj, K, M, st);
        nvfp4_linear(X, lw.v_proj, V, M, st);
    };
    hooks.o_proj = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Y, int M, hipStream_t st) {
        nvfp4_linear(X, layers[(size_t)l].o_proj, Y, M, st);
    };
    hooks.mlp_forward = [this](int l, const __hip_bfloat16* X, __hip_bfloat16* Y, int B, hipStream_t st) {
        const auto& lw = layers[(size_t)l];
        if (muse_glimmer_rocm_use_fused_nvfp4_gemv(B)) {
            launch_mg_nvfp4_gate_up_swiglu(
                X,
                lw.gate_proj.fp4, lw.gate_proj.sc, lw.gate_proj.global_scale,
                lw.up_proj.fp4, lw.up_proj.sc, lw.up_proj.global_scale,
                d_mlp_act, B, inter_size, hidden_size, st);
        } else {
            nvfp4_linear(X, lw.gate_proj, d_mlp_act, B, st);
            nvfp4_linear(X, lw.up_proj, d_mlp_up, B, st);
            launch_mg_swiglu(d_mlp_act, d_mlp_up, d_mlp_act, B * inter_size, st);
        }
        nvfp4_linear(d_mlp_act, lw.down_proj, Y, B, st);
    };
    hooks.block_attn = [this](int, const __hip_bfloat16* Q, const __hip_bfloat16* K, const __hip_bfloat16* V,
                              const __hip_bfloat16* kc, const __hip_bfloat16* vc, __hip_bfloat16* out,
                              const int32_t* d_ap, int B, int cap, int win, hipStream_t st) {
        if (win > 0) {
            launch_dflash2_block_attn(
                Q, K, V, kc, vc, out, 0, B, cap, win,
                num_heads, num_kv_heads, head_dim, st, d_ap);
        } else {
            dflash2_rocm::launch_block_attn(
                Q, K, V, kc, vc, out, d_ap, B, cap, 0,
                num_heads, num_kv_heads, head_dim, st);
        }
    };
    hooks.lm_head_and_topk = [this](const __hip_bfloat16* d_x, int nd, float* d_top_v, int32_t* d_top_i, hipStream_t st) {
        launch_mg_nvfp4_lm_head_softcap(
            d_x, pruned_lm_head.fp4, pruned_lm_head.sc, pruned_lm_head.global_scale,
            1.0f, 0.0f, d_logits_f32, nd, draft_vocab_size, hidden_size, st);
        if (engine.cfg.selector_top_k == 16) {
            launch_dflash2_topk16(d_logits_f32, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, st);
        } else {
            dflash2_rocm::launch_topk_f32(d_logits_f32, d_top_v, d_top_i, d_draft_to_target, nd, draft_vocab_size, engine.cfg.selector_top_k, st);
        }
    };
    hooks.sel_hproj = [this](const __hip_bfloat16* d_x, __hip_bfloat16* d_h_sel, int nd, hipStream_t) {
        engine.bf16_linear(d_x, df2_sel_hproj, d_h_sel, nd, sel_rank, hidden_size);
    };
    hooks.resolve_select_params = [this](const DFlash2SelectParams* in) {
        return muse_glimmer_resolve_dflash2_select_params(in, target_output_mult, target_logit_softcap);
    };
    hooks.select_path = [](const int32_t* d_at, const float* d_top_v, const int32_t* d_top_i,
                           const __hip_bfloat16* d_h_sel, const __hip_bfloat16* d_pred_cb, const __hip_bfloat16* d_succ_cb,
                           int32_t* d_dt, const DFlash2SelectParams* d_sp, DraftTokenDist* d_qo,
                           int nd, int sr, int tk, hipStream_t st) {
        dflash2_rocm::launch_select_path(d_at, d_top_v, d_top_i, d_h_sel, d_pred_cb, d_succ_cb, d_dt, d_qo, nd, sr, tk, st, d_sp);
    };

    engine.use_hip_graph = use_hip_graph;
    engine.load(opts, std::move(hooks));

    num_layers = engine.cfg.num_layers;
    hidden_size = engine.cfg.hidden_size;
    num_heads = engine.cfg.num_heads;
    num_kv_heads = engine.cfg.num_kv_heads;
    head_dim = engine.cfg.head_dim;
    inter_size = engine.cfg.intermediate_size;
    block_size = engine.cfg.block_size;
    window_size = engine.cfg.sliding_window;
    kv_cap = engine.max_kv_cap;
    group_size = engine.cfg.conv_group_size;
    sel_rank = engine.cfg.selector_rank;
    mask_id = engine.cfg.mask_token_id;
    rope_theta = engine.cfg.rope_theta;
    rms_norm_eps = engine.cfg.rms_norm_eps;
    target_layer_ids = engine.cfg.target_layer_ids;
    max_slots = engine.max_slots;
    use_hip_graph = engine.use_hip_graph;

    const int D = hidden_size;
    const int n_taps = (int)target_layer_ids.size();
    auto hot_map = dflash2_build_simple_hot_vocab_map(vocab_size, 65536, 200000);
    draft_vocab_size = (int)hot_map.size();
    d_draft_to_target = reinterpret_cast<int32_t*>(engine.gpu_alloc((size_t)draft_vocab_size * sizeof(int32_t)));
    MGDF_CHECK_HIP(hipMemcpy(d_draft_to_target, hot_map.data(), (size_t)draft_vocab_size * sizeof(int32_t), hipMemcpyHostToDevice));

    const int fp4_row = D / 2;
    const int sc_row = D / 16;
    const size_t fp4_bytes = (size_t)draft_vocab_size * (size_t)fp4_row;
    const size_t sc_bytes = (size_t)draft_vocab_size * (size_t)sc_row;
    pruned_lm_head.N = draft_vocab_size;
    pruned_lm_head.K = D;
    pruned_lm_head.global_scale = lm_head_gscale;
    pruned_lm_head.fp4 = reinterpret_cast<uint8_t*>(engine.gpu_alloc(fp4_bytes));
    pruned_lm_head.sc = reinterpret_cast<uint8_t*>(engine.gpu_alloc(sc_bytes));
    dflash2_rocm::launch_gather_rows_u8(lm_head_fp4, d_draft_to_target, pruned_lm_head.fp4, draft_vocab_size, fp4_row, stream);
    dflash2_rocm::launch_gather_rows_u8(lm_head_sc, d_draft_to_target, pruned_lm_head.sc, draft_vocab_size, sc_row, stream);

    const size_t max_w_elems = std::max((size_t)D * (size_t)(n_taps * D), (size_t)inter_size * (size_t)D);
    d_dequant_scratch = reinterpret_cast<__hip_bfloat16*>(engine.gpu_alloc(sizeof(__hip_bfloat16) * max_w_elems));
    d_mlp_act = reinterpret_cast<__hip_bfloat16*>(engine.gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)inter_size));
    d_mlp_up = reinterpret_cast<__hip_bfloat16*>(engine.gpu_alloc(sizeof(__hip_bfloat16) * (size_t)block_size * (size_t)inter_size));
    splitk_scratch_floats = 16u * (size_t)std::max(inter_size, D);
    d_splitk_scratch = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * splitk_scratch_floats));
    d_logits_f32 = reinterpret_cast<float*>(engine.gpu_alloc(sizeof(float) * (size_t)block_size * (size_t)draft_vocab_size));

    MGDF_CHECK_HIP(hipStreamSynchronize(stream));
    loaded = true;
    fprintf(stderr,
            "[warpgrid] MuseGlimmer DFlash2 ROCm loaded (%d layers, block=%d, mask=%d, hot_vocab=%d, nvfp4=1)\n",
            num_layers, block_size, mask_id, draft_vocab_size);
}

void MuseGlimmerDFlash2Rocm::reset_slot(int slot_id) {
    engine.reset_slot(slot_id);
}

void MuseGlimmerDFlash2Rocm::store_context_kv(
    const __hip_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    engine.store_context_kv(aux_taps, aux_stride, T, start_pos, slot_id);
}

int MuseGlimmerDFlash2Rocm::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    engine.use_hip_graph = use_hip_graph;
    return engine.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
}

}
