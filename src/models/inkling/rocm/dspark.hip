#include "models/inkling/rocm/dspark.hpp"
#include "models/inkling/rocm/kernels.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>

#define CHECK_HIP_DF(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        throw std::runtime_error(std::string("HIP error: ") + hipGetErrorString(_e)); \
    } \
} while (0)

#define CHECK_HIPBLAS_DF(x) do { \
    hipblasStatus_t _s = (x); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("hipBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

namespace ink {

namespace {
struct Df2LtKey {
    int m, n, k, out_fp32;
    bool operator==(const Df2LtKey& o) const {
        return m == o.m && n == o.n && k == o.k && out_fp32 == o.out_fp32;
    }
};
struct Df2LtKeyHash {
    size_t operator()(const Df2LtKey& x) const {
        size_t h = (size_t)x.m * 2654435761u;
        h ^= (size_t)x.n * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)x.k * 3266489917u + (size_t)x.out_fp32;
        return h;
    }
};
struct Df2LtPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a_desc = nullptr;
    hipblasLtMatrixLayout_t b_desc = nullptr;
    hipblasLtMatrixLayout_t c_desc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    bool valid = false;
};
static std::unordered_map<Df2LtKey, Df2LtPlan, Df2LtKeyHash>& df2_lt_cache() {
    static std::unordered_map<Df2LtKey, Df2LtPlan, Df2LtKeyHash> cache;
    return cache;
}
static bool run_df2_lt_bf16(
    hipblasLtHandle_t lt, void* ws, size_t ws_bytes, hipStream_t stream,
    int m, int n, int k, const void* W, const void* X, void* Y, bool out_fp32)
{
    if (!lt) return false;
    Df2LtKey key{m, n, k, out_fp32 ? 1 : 0};
    auto& cache = df2_lt_cache();
    auto it = cache.find(key);
    if (it == cache.end()) {
        Df2LtPlan plan{};
        hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
        hipDataType out_type = out_fp32 ? HIP_R_32F : HIP_R_16BF;
        if (hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS) {
            (void)hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
            (void)hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
            if (hipblasLtMatrixLayoutCreate(&plan.a_desc, HIP_R_16BF, (uint64_t)k, (uint64_t)m, k) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&plan.b_desc, HIP_R_16BF, (uint64_t)k, (uint64_t)n, k) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&plan.c_desc, out_type, (uint64_t)m, (uint64_t)n, m) == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulPreference_t pref = nullptr;
                if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
                    uint64_t wsb = ws ? ws_bytes : 0;
                    (void)hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
                    hipblasLtMatmulHeuristicResult_t res{};
                    int ret = 0;
                    if (hipblasLtMatmulAlgoGetHeuristic(lt, plan.desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                                                        pref, 1, &res, &ret) == HIPBLAS_STATUS_SUCCESS &&
                        ret > 0 && res.state == HIPBLAS_STATUS_SUCCESS) {
                        plan.algo = res.algo;
                        plan.valid = true;
                    }
                    (void)hipblasLtMatmulPreferenceDestroy(pref);
                }
            }
        }
        if (!plan.valid) {
            if (plan.desc) (void)hipblasLtMatmulDescDestroy(plan.desc);
            if (plan.a_desc) (void)hipblasLtMatrixLayoutDestroy(plan.a_desc);
            if (plan.b_desc) (void)hipblasLtMatrixLayoutDestroy(plan.b_desc);
            if (plan.c_desc) (void)hipblasLtMatrixLayoutDestroy(plan.c_desc);
            plan = Df2LtPlan{};
        }
        it = cache.emplace(key, plan).first;
    }
    if (!it->second.valid) return false;
    float alpha = 1.0f, beta = 0.0f;
    return hipblasLtMatmul(lt, it->second.desc, &alpha, W, it->second.a_desc, X, it->second.b_desc,
                           &beta, Y, it->second.c_desc, Y, it->second.c_desc,
                           &it->second.algo, ws, ws ? ws_bytes : 0, stream) == HIPBLAS_STATUS_SUCCESS;
}
} // namespace

DSparkDrafterRocm::~DSparkDrafterRocm() {
    if (lt_handle) (void)hipblasLtDestroy(lt_handle);
    for (int s = 0; s < kMaxDFlash2Slots; ++s) {
        for (int k = 0; k < 8; ++k) {
            if (draft_graphs[s][k]) (void)hipGraphExecDestroy(draft_graphs[s][k]);
        }
    }
    for (int b = 0; b <= kMaxDFlash2Slots; ++b) {
        for (int k = 0; k < 8; ++k) {
            if (batch_draft_graphs[b][k]) (void)hipGraphExecDestroy(batch_draft_graphs[b][k]);
        }
    }
    for (void* p : host_allocs) {
        if (p) (void)hipHostFree(p);
    }
    for (void* p : pageable_host_allocs) {
        if (p) std::free(p);
    }
    for (void* p : allocs) {
        if (p) (void)hipFree(p);
    }
}

void* DSparkDrafterRocm::alloc_gpu(size_t bytes) {
    void* p = nullptr;
    CHECK_HIP_DF(hipMalloc(&p, bytes));
    allocs.push_back(p);
    return p;
}

void DSparkDrafterRocm::linear_bf16(
    const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y, int M, int N, int K)
{
    if (rocm_is_wave64() && M <= 2 && (K & 7) == 0) {
        launch_bf16_gemv(X, W, Y, M, N, K, stream);
        return;
    }
    if (run_df2_lt_bf16(lt_handle, d_lt_workspace, kDf2LtWorkspaceBytes, stream, N, M, K, W, X, Y, false)) {
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_HIPBLAS_DF(hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K, &alpha,
        W, HIP_R_16BF, K,
        X, HIP_R_16BF, K,
        &beta,
        Y, HIP_R_16BF, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

void DSparkDrafterRocm::linear_bf16_to_fp32(
    const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y, int M, int N, int K)
{
    if (rocm_is_wave64() && M <= 2 && (K & 7) == 0) {
        launch_bf16_gemv_fp32(X, W, Y, M, N, K, stream);
        return;
    }
    if (run_df2_lt_bf16(lt_handle, d_lt_workspace, kDf2LtWorkspaceBytes, stream, N, M, K, W, X, Y, true)) {
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    CHECK_HIPBLAS_DF(hipblasGemmEx(
        hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        N, M, K, &alpha,
        W, HIP_R_16BF, K,
        X, HIP_R_16BF, K,
        &beta,
        Y, HIP_R_32F, N,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
}

void DSparkDrafterRocm::load_dflash2(
    const std::string& df2_dir,
    const __hip_bfloat16* embed_w,
    const __hip_bfloat16* embed_norm_w,
    const __hip_bfloat16* unembed_w,
    hipblasHandle_t shared_hipblas,
    hipStream_t shared_stream,
    int max_ctx_chunk,
    const std::string& draft_vocab_file,
    int n_dspark_slots)
{
    auto t0 = std::chrono::steady_clock::now();
    target_embed_w = embed_w;
    target_embed_norm_w = embed_norm_w;
    target_unembed_w = unembed_w;
    hipblas = shared_hipblas;
    stream = shared_stream;
    if (hipblasLtCreate(&lt_handle) == HIPBLAS_STATUS_SUCCESS) {
        d_lt_workspace = alloc_gpu(kDf2LtWorkspaceBytes);
    }
    max_dspark_slots = std::max(1, n_dspark_slots);

    st.open(df2_dir + "/model.safetensors");
    std::vector<uint8_t> scratch;

    df2_fc = (__hip_bfloat16*)st.load_to_gpu("fc.weight", scratch);
    df2_hidden_norm = (__hip_bfloat16*)st.load_to_gpu("hidden_norm.weight", scratch);
    df2_final_norm = (__hip_bfloat16*)st.load_to_gpu("norm.weight", scratch);
    df2_sel_hproj = (__hip_bfloat16*)st.load_to_gpu("candidate_selector.hidden_projection.weight", scratch);
    df2_sel_pred_cb = (__hip_bfloat16*)st.load_to_gpu("candidate_selector.predecessor_codebook", scratch);
    df2_sel_succ_cb = (__hip_bfloat16*)st.load_to_gpu("candidate_selector.successor_codebook", scratch);

    int q_dim = df2_heads * df2_head_dim;
    int kv_dim = df2_kv_heads * df2_head_dim;
    df2_layers.resize(df2_num_layers);
    for (int i = 0; i < df2_num_layers; ++i) {
        auto& lw = df2_layers[i];
        std::string p = "layers." + std::to_string(i) + ".";
        lw.input_ln = (__hip_bfloat16*)st.load_to_gpu(p + "input_layernorm.weight", scratch);
        lw.post_ln = (__hip_bfloat16*)st.load_to_gpu(p + "post_attention_layernorm.weight", scratch);
        lw.q_norm = (__hip_bfloat16*)st.load_to_gpu(p + "self_attn.q_norm.weight", scratch);
        lw.k_norm = (__hip_bfloat16*)st.load_to_gpu(p + "self_attn.k_norm.weight", scratch);
        lw.attn_conv_base = (__hip_bfloat16*)st.load_to_gpu(p + "attention_conv.base_kernel", scratch);
        lw.attn_conv_proj = (__hip_bfloat16*)st.load_to_gpu(p + "attention_conv.kernel_projection.weight", scratch);
        lw.mlp_conv_base = (__hip_bfloat16*)st.load_to_gpu(p + "mlp_conv.base_kernel", scratch);
        lw.mlp_conv_proj = (__hip_bfloat16*)st.load_to_gpu(p + "mlp_conv.kernel_projection.weight", scratch);
        lw.q_proj = (__hip_bfloat16*)st.load_to_gpu(p + "self_attn.q_proj.weight", scratch);
        lw.k_proj = (__hip_bfloat16*)st.load_to_gpu(p + "self_attn.k_proj.weight", scratch);
        lw.v_proj = (__hip_bfloat16*)st.load_to_gpu(p + "self_attn.v_proj.weight", scratch);
        lw.o_proj = (__hip_bfloat16*)st.load_to_gpu(p + "self_attn.o_proj.weight", scratch);
        lw.gate_proj = (__hip_bfloat16*)st.load_to_gpu(p + "mlp.gate_proj.weight", scratch);
        lw.up_proj = (__hip_bfloat16*)st.load_to_gpu(p + "mlp.up_proj.weight", scratch);
        lw.down_proj = (__hip_bfloat16*)st.load_to_gpu(p + "mlp.down_proj.weight", scratch);
    }

    if (!draft_vocab_file.empty()) {
        std::ifstream vf(draft_vocab_file, std::ios::binary | std::ios::ate);
        if (!vf) throw std::runtime_error("Cannot open draft vocab file: " + draft_vocab_file);
        size_t nbytes = (size_t)vf.tellg();
        vf.seekg(0);
        draft_vocab_size = (int)(nbytes / sizeof(int32_t));
        std::vector<int32_t> h_map(draft_vocab_size);
        vf.read(reinterpret_cast<char*>(h_map.data()), (std::streamsize)nbytes);
        d_draft_to_target = (int32_t*)alloc_gpu(nbytes);
        CHECK_HIP_DF(hipMemcpy(d_draft_to_target, h_map.data(), nbytes, hipMemcpyHostToDevice));
        d_pruned_unembed = (__hip_bfloat16*)alloc_gpu((size_t)draft_vocab_size * hidden_size * sizeof(__hip_bfloat16));
        launch_gather_bf16(target_unembed_w, d_draft_to_target, d_pruned_unembed, draft_vocab_size, hidden_size, stream);
    } else {
        draft_vocab_size = vocab_size;
        d_pruned_unembed = const_cast<__hip_bfloat16*>(target_unembed_w);
        d_draft_to_target = nullptr;
    }

    df2_kv_cap = df2_window + df2_block + 16;
    for (int i = 0; i < df2_num_layers; ++i) {
        size_t sz = (size_t)max_dspark_slots * df2_kv_cap * kv_dim * sizeof(__hip_bfloat16);
        df2_k_cache[i] = (__hip_bfloat16*)alloc_gpu(sz);
        df2_v_cache[i] = (__hip_bfloat16*)alloc_gpu(sz);
        CHECK_HIP_DF(hipMemsetAsync(df2_k_cache[i], 0, sz, stream));
        CHECK_HIP_DF(hipMemsetAsync(df2_v_cache[i], 0, sz, stream));
    }

    df2_ctx_cap = std::max(max_ctx_chunk, df2_window);
    df2_ctx_cat = (__hip_bfloat16*)alloc_gpu((size_t)df2_ctx_cap * 4 * hidden_size * sizeof(__hip_bfloat16));
    df2_ctx_fc = (__hip_bfloat16*)alloc_gpu((size_t)df2_ctx_cap * hidden_size * sizeof(__hip_bfloat16));
    df2_ctx_norm = (__hip_bfloat16*)alloc_gpu((size_t)df2_ctx_cap * hidden_size * sizeof(__hip_bfloat16));
    df2_ctx_k = (__hip_bfloat16*)alloc_gpu((size_t)df2_ctx_cap * kv_dim * sizeof(__hip_bfloat16));
    df2_ctx_v = (__hip_bfloat16*)alloc_gpu((size_t)df2_ctx_cap * kv_dim * sizeof(__hip_bfloat16));
    d_ctx_aux_idx = (int32_t*)alloc_gpu((size_t)df2_ctx_cap * sizeof(int32_t));
    d_ctx_slots = (int32_t*)alloc_gpu((size_t)df2_ctx_cap * sizeof(int32_t));
    d_ctx_pos = (int32_t*)alloc_gpu((size_t)df2_ctx_cap * sizeof(int32_t));

    int dyn_dim = 4 * (hidden_size / df2_group_size);
    int max_b = max_dspark_slots * df2_block;
    df2_res = (__hip_bfloat16*)alloc_gpu((size_t)max_b * hidden_size * sizeof(__hip_bfloat16));
    df2_x = (__hip_bfloat16*)alloc_gpu((size_t)max_b * hidden_size * sizeof(__hip_bfloat16));
    df2_xc = (__hip_bfloat16*)alloc_gpu((size_t)max_b * hidden_size * sizeof(__hip_bfloat16));
    df2_dyn = (__hip_bfloat16*)alloc_gpu((size_t)max_b * dyn_dim * sizeof(__hip_bfloat16));
    df2_q = (__hip_bfloat16*)alloc_gpu((size_t)max_b * q_dim * sizeof(__hip_bfloat16));
    df2_k = (__hip_bfloat16*)alloc_gpu((size_t)max_b * kv_dim * sizeof(__hip_bfloat16));
    df2_v = (__hip_bfloat16*)alloc_gpu((size_t)max_b * kv_dim * sizeof(__hip_bfloat16));
    df2_attn_out = (__hip_bfloat16*)alloc_gpu((size_t)max_b * q_dim * sizeof(__hip_bfloat16));
    df2_proj_out = (__hip_bfloat16*)alloc_gpu((size_t)max_b * hidden_size * sizeof(__hip_bfloat16));
    df2_mlp_g = (__hip_bfloat16*)alloc_gpu((size_t)max_b * df2_inter * sizeof(__hip_bfloat16));
    df2_mlp_u = (__hip_bfloat16*)alloc_gpu((size_t)max_b * df2_inter * sizeof(__hip_bfloat16));
    df2_h_sel = (__hip_bfloat16*)alloc_gpu((size_t)max_b * df2_sel_rank * sizeof(__hip_bfloat16));
    df2_logits = (float*)alloc_gpu((size_t)max_b * draft_vocab_size * sizeof(float));
    df2_top_v = (float*)alloc_gpu((size_t)max_b * 16 * sizeof(float));
    df2_top_i = (int32_t*)alloc_gpu((size_t)max_b * 16 * sizeof(int32_t));
    d_blk_toks = (int32_t*)alloc_gpu((size_t)max_b * sizeof(int32_t));
    d_draft_tok = (int32_t*)alloc_gpu((size_t)max_b * sizeof(int32_t));
    d_anchor_tok = (int32_t*)alloc_gpu((size_t)max_dspark_slots * sizeof(int32_t));
    d_anchor_pos = (int32_t*)alloc_gpu((size_t)max_dspark_slots * sizeof(int32_t));
    d_slot_ids = (int32_t*)alloc_gpu((size_t)max_dspark_slots * sizeof(int32_t));
    d_df2_sel_params = (DFlash2SelectParams*)alloc_gpu((size_t)max_dspark_slots * sizeof(DFlash2SelectParams));
    d_df2_q_out = (DraftTokenDist*)alloc_gpu((size_t)max_b * sizeof(DraftTokenDist));

    CHECK_HIP_DF(hipStreamSynchronize(stream));
    loaded = true;
    df2_mode = true;
    double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid-rocm] Loaded DFlash 2 drafter (%d layers, vocab=%d, slots=%d) in %.2f s\n",
            df2_num_layers, draft_vocab_size, max_dspark_slots, s);
}

void DSparkDrafterRocm::alloc_df2_snapshots(int num_snaps, bool host_backed) {
    if (!loaded || num_snaps <= 0) return;
    df2_num_snapshots = num_snaps;
    df2_snaps_host_backed = host_backed;
    df2_snaps_host_pinned = host_backed;
    int kv_dim = df2_kv_heads * df2_head_dim;
    size_t sz = (size_t)num_snaps * df2_kv_cap * kv_dim * sizeof(__hip_bfloat16);
    auto alloc_snap = [&](size_t bytes) -> void* {
        if (!host_backed) return alloc_gpu(bytes);
        const size_t alloc_bytes = std::max<size_t>(bytes, 64u);
        void* p = nullptr;
        if (df2_snaps_host_pinned) {
            hipError_t err = hipHostMalloc(&p, alloc_bytes, hipHostMallocDefault);
            if (err == hipSuccess && p) {
                try {
                    host_allocs.push_back(p);
                } catch (...) {
                    (void)hipHostFree(p);
                    throw;
                }
                return p;
            }
            (void)hipGetLastError();
            df2_snaps_host_pinned = false;
            fprintf(stderr, "[warpgrid-rocm] DFlash2 HiCache: hipHostMalloc(%.1f MiB) fell back to pageable RAM (%s)\n",
                    static_cast<double>(alloc_bytes) / (1024.0 * 1024.0), hipGetErrorString(err));
        }
        p = std::malloc(alloc_bytes);
        if (!p) {
            throw std::runtime_error("DFlash2 HiCache host RAM allocation failed (" + std::to_string(alloc_bytes) + " bytes)");
        }
        try {
            pageable_host_allocs.push_back(p);
        } catch (...) {
            std::free(p);
            throw;
        }
        return p;
    };
    for (int i = 0; i < df2_num_layers; ++i) {
        df2_k_snap[i] = (__hip_bfloat16*)alloc_snap(sz);
        df2_v_snap[i] = (__hip_bfloat16*)alloc_snap(sz);
    }
}

void DSparkDrafterRocm::save_df2_snapshot(int slot_id, int snap_id, hipStream_t s) {
    if (!loaded || snap_id < 0 || snap_id >= df2_num_snapshots || slot_id < 0 || slot_id >= max_dspark_slots) return;
    int kv_dim = df2_kv_heads * df2_head_dim;
    size_t slot_bytes = (size_t)df2_kv_cap * kv_dim * sizeof(__hip_bfloat16);
    const hipMemcpyKind kind = df2_snaps_host_backed ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice;
    for (int i = 0; i < df2_num_layers; ++i) {
        CHECK_HIP_DF(hipMemcpyAsync(
            df2_k_snap[i] + (size_t)snap_id * df2_kv_cap * kv_dim,
            df2_k_cache[i] + (size_t)slot_id * df2_kv_cap * kv_dim,
            slot_bytes, kind, s));
        CHECK_HIP_DF(hipMemcpyAsync(
            df2_v_snap[i] + (size_t)snap_id * df2_kv_cap * kv_dim,
            df2_v_cache[i] + (size_t)slot_id * df2_kv_cap * kv_dim,
            slot_bytes, kind, s));
    }
}

void DSparkDrafterRocm::restore_df2_snapshot(int slot_id, int snap_id, hipStream_t s) {
    if (!loaded || snap_id < 0 || snap_id >= df2_num_snapshots || slot_id < 0 || slot_id >= max_dspark_slots) return;
    int kv_dim = df2_kv_heads * df2_head_dim;
    size_t slot_bytes = (size_t)df2_kv_cap * kv_dim * sizeof(__hip_bfloat16);
    const hipMemcpyKind kind = df2_snaps_host_backed ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice;
    for (int i = 0; i < df2_num_layers; ++i) {
        CHECK_HIP_DF(hipMemcpyAsync(
            df2_k_cache[i] + (size_t)slot_id * df2_kv_cap * kv_dim,
            df2_k_snap[i] + (size_t)snap_id * df2_kv_cap * kv_dim,
            slot_bytes, kind, s));
        CHECK_HIP_DF(hipMemcpyAsync(
            df2_v_cache[i] + (size_t)slot_id * df2_kv_cap * kv_dim,
            df2_v_snap[i] + (size_t)snap_id * df2_kv_cap * kv_dim,
            slot_bytes, kind, s));
    }
}

void DSparkDrafterRocm::store_context_kv_batch(
    const __hip_bfloat16* aux_states, int aux_stride,
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B)
{
    if (!loaded || B <= 0) return;
    if (B == 1) {
        store_context_kv(aux_states + (int64_t)aux_tok_offsets[0] * hidden_size, aux_stride, counts[0], start_pos[0], slot_ids[0]);
        return;
    }
    int total_T = 0;
    for (int b = 0; b < B; ++b) {
        if (counts[b] > 0 && slot_ids[b] >= 0 && slot_ids[b] < max_dspark_slots) total_T += counts[b];
    }
    if (total_T <= 0) return;
    if (total_T > df2_ctx_cap) {
        for (int b = 0; b < B; ++b) {
            store_context_kv(aux_states + (int64_t)aux_tok_offsets[b] * hidden_size, aux_stride, counts[b], start_pos[b], slot_ids[b]);
        }
        return;
    }
    std::vector<int32_t> h_aux(total_T), h_sl(total_T), h_po(total_T);
    int idx = 0;
    for (int b = 0; b < B; ++b) {
        int c = counts[b];
        int sl = slot_ids[b];
        if (c <= 0 || sl < 0 || sl >= max_dspark_slots) continue;
        for (int j = 0; j < c; ++j) {
            h_aux[idx] = aux_tok_offsets[b] + j;
            h_sl[idx] = sl;
            h_po[idx] = start_pos[b] + j;
            ++idx;
        }
    }
    CHECK_HIP_DF(hipMemcpyAsync(d_ctx_aux_idx, h_aux.data(), (size_t)total_T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    CHECK_HIP_DF(hipMemcpyAsync(d_ctx_slots, h_sl.data(), (size_t)total_T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    CHECK_HIP_DF(hipMemcpyAsync(d_ctx_pos, h_po.data(), (size_t)total_T * sizeof(int32_t), hipMemcpyHostToDevice, stream));

    int D = hidden_size;
    int kv_dim = df2_kv_heads * df2_head_dim;
    launch_dflash2_concat_taps_indexed(aux_states, aux_stride, d_ctx_aux_idx, df2_ctx_cat, total_T, D, stream);
    linear_bf16(df2_ctx_cat, df2_fc, df2_ctx_fc, total_T, D, 4 * D);
    launch_rmsnorm(df2_ctx_fc, df2_hidden_norm, df2_ctx_norm, total_T, D, df2_eps, stream);
    for (int i = 0; i < df2_num_layers; ++i) {
        const auto& lw = df2_layers[i];
        linear_bf16(df2_ctx_norm, lw.k_proj, df2_ctx_k, total_T, kv_dim, D);
        linear_bf16(df2_ctx_norm, lw.v_proj, df2_ctx_v, total_T, kv_dim, D);
        launch_dflash2_k_norm_rope_indexed(df2_ctx_k, lw.k_norm, d_ctx_pos, total_T, df2_kv_heads, df2_head_dim, df2_rope_theta, df2_eps, stream);
        launch_dflash2_write_ctx_kv_indexed(df2_ctx_k, df2_ctx_v, df2_k_cache[i], df2_v_cache[i], d_ctx_slots, d_ctx_pos, total_T, df2_kv_cap, df2_kv_heads, df2_head_dim, stream);
    }
}

void DSparkDrafterRocm::store_context_kv(
    const __hip_bfloat16* aux_states, int aux_stride,
    int T, int start_pos, int slot_id)
{
    if (!loaded || T <= 0 || slot_id < 0 || slot_id >= max_dspark_slots) return;
    int D = hidden_size;
    int kv_dim = df2_kv_heads * df2_head_dim;
    int offset = 0;
    while (offset < T) {
        int chunk = std::min(T - offset, df2_ctx_cap);
        launch_dflash2_concat_taps(aux_states + (int64_t)offset * D, aux_stride, df2_ctx_cat, chunk, D, stream);
        linear_bf16(df2_ctx_cat, df2_fc, df2_ctx_fc, chunk, D, 4 * D);
        launch_rmsnorm(df2_ctx_fc, df2_hidden_norm, df2_ctx_norm, chunk, D, df2_eps, stream);
        int64_t slot_off = (int64_t)slot_id * df2_kv_cap * kv_dim;
        for (int i = 0; i < df2_num_layers; ++i) {
            const auto& lw = df2_layers[i];
            linear_bf16(df2_ctx_norm, lw.k_proj, df2_ctx_k, chunk, kv_dim, D);
            linear_bf16(df2_ctx_norm, lw.v_proj, df2_ctx_v, chunk, kv_dim, D);
            launch_dflash2_qk_norm_rope(
                nullptr, df2_ctx_k, nullptr, lw.k_norm,
                start_pos + offset, chunk, df2_heads, df2_kv_heads, df2_head_dim,
                df2_rope_theta, df2_eps, stream);
            launch_dflash2_write_ctx_kv(
                df2_ctx_k, df2_ctx_v,
                df2_k_cache[i] + slot_off, df2_v_cache[i] + slot_off,
                start_pos + offset, chunk, df2_kv_cap, df2_kv_heads, df2_head_dim, stream);
        }
        offset += chunk;
    }
}

void DSparkDrafterRocm::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft,
    int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q)
{
    int nd = std::max(1, std::min(df2_block - 1, num_draft));
    int B = nd + 1;
    int D = hidden_size;
    int q_dim = df2_heads * df2_head_dim;
    int kv_dim = df2_kv_heads * df2_head_dim;
    int dyn_dim = 4 * (D / df2_group_size);

    int32_t h_blk[8];
    h_blk[0] = anchor_tok;
    for (int j = 1; j < B; ++j) h_blk[j] = df2_mask_id;
    CHECK_HIP_DF(hipMemcpyAsync(d_blk_toks, h_blk, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    CHECK_HIP_DF(hipMemcpyAsync(d_anchor_tok, &anchor_tok, sizeof(int32_t), hipMemcpyHostToDevice, stream));
    CHECK_HIP_DF(hipMemcpyAsync(d_anchor_pos, &anchor_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));

    DFlash2SelectParams sp{};
    if (sel_params) {
        sp = *sel_params;
    } else {
        sp.inv_temp = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.softcap = softcap;
    }
    CHECK_HIP_DF(hipMemcpyAsync(d_df2_sel_params, &sp, sizeof(sp), hipMemcpyHostToDevice, stream));

    auto run_body = [&]() {
        launch_embed_norm(d_blk_toks, target_embed_w, target_embed_norm_w, df2_res, B, D, df2_eps, stream);

        for (int i = 0; i < df2_num_layers; ++i) {
            const auto& lw = df2_layers[i];
            int64_t slot_off = (int64_t)slot_id * df2_kv_cap * kv_dim;

            launch_rmsnorm(df2_res, lw.input_ln, df2_x, B, D, df2_eps, stream);
            linear_bf16(df2_x, lw.attn_conv_proj, df2_dyn, B, dyn_dim, D);
            launch_dflash2_grouped_dyn_conv(df2_x, lw.attn_conv_base, df2_dyn, df2_xc, B, D, df2_group_size, 0, stream);

            linear_bf16(df2_xc, lw.q_proj, df2_q, B, q_dim, D);
            linear_bf16(df2_xc, lw.k_proj, df2_k, B, kv_dim, D);
            linear_bf16(df2_xc, lw.v_proj, df2_v, B, kv_dim, D);

            launch_dflash2_qk_norm_rope(
                df2_q, df2_k, lw.q_norm, lw.k_norm,
                anchor_pos, B, df2_heads, df2_kv_heads, df2_head_dim,
                df2_rope_theta, df2_eps, stream, d_anchor_pos);

            launch_dflash2_block_attn(
                df2_q, df2_k, df2_v,
                df2_k_cache[i] + slot_off, df2_v_cache[i] + slot_off,
                df2_attn_out, anchor_pos, B, df2_kv_cap, df2_window,
                df2_heads, df2_kv_heads, df2_head_dim, stream, d_anchor_pos);

            linear_bf16(df2_attn_out, lw.o_proj, df2_proj_out, B, D, q_dim);
            launch_dflash2_grouped_dyn_conv(df2_proj_out, lw.attn_conv_base + 2 * D, df2_dyn, df2_res, B, D, df2_group_size, 1, stream, df2_res);

            launch_rmsnorm(df2_res, lw.post_ln, df2_x, B, D, df2_eps, stream);
            linear_bf16(df2_x, lw.mlp_conv_proj, df2_dyn, B, dyn_dim, D);
            launch_dflash2_grouped_dyn_conv(df2_x, lw.mlp_conv_base, df2_dyn, df2_xc, B, D, df2_group_size, 0, stream);

            linear_bf16(df2_xc, lw.gate_proj, df2_mlp_g, B, df2_inter, D);
            linear_bf16(df2_xc, lw.up_proj, df2_mlp_u, B, df2_inter, D);
            launch_dflash2_silu_mul(df2_mlp_g, df2_mlp_u, df2_mlp_g, B * df2_inter, stream);
            linear_bf16(df2_mlp_g, lw.down_proj, df2_proj_out, B, D, df2_inter);

            launch_dflash2_grouped_dyn_conv(df2_proj_out, lw.mlp_conv_base + 2 * D, df2_dyn, df2_res, B, D, df2_group_size, 1, stream, df2_res);
        }

        launch_rmsnorm(df2_res + D, df2_final_norm, df2_x, nd, D, df2_eps, stream);
        linear_bf16_to_fp32(df2_x, d_pruned_unembed, df2_logits, nd, draft_vocab_size, D);
        linear_bf16(df2_x, df2_sel_hproj, df2_h_sel, nd, df2_sel_rank, D);
        launch_dflash2_topk16(df2_logits, df2_top_v, df2_top_i, d_draft_to_target, nd, draft_vocab_size, stream);
        launch_dflash2_select_path(
            d_anchor_tok, df2_top_v, df2_top_i, df2_h_sel,
            df2_sel_pred_cb, df2_sel_succ_cb, d_draft_tok, nd, df2_sel_rank,
            stream, d_df2_sel_params, d_df2_q_out);
    };

    if (use_hip_graph && slot_id >= 0 && slot_id < kMaxDFlash2Slots && nd >= 1 && nd < 8) {
        if (!draft_graphs[slot_id][nd]) {
            if (!draft_warmed[slot_id][nd]) {
                run_body();
                draft_warmed[slot_id][nd] = true;
            } else {
                hipGraph_t graph = nullptr;
                CHECK_HIP_DF(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                run_body();
                CHECK_HIP_DF(hipStreamEndCapture(stream, &graph));
                CHECK_HIP_DF(hipGraphInstantiate(&draft_graphs[slot_id][nd], graph, nullptr, nullptr, 0));
                CHECK_HIP_DF(hipGraphDestroy(graph));
                CHECK_HIP_DF(hipGraphLaunch(draft_graphs[slot_id][nd], stream));
            }
        } else {
            CHECK_HIP_DF(hipGraphLaunch(draft_graphs[slot_id][nd], stream));
        }
    } else {
        run_body();
    }

    CHECK_HIP_DF(hipMemcpyAsync(h_out_drafts, d_draft_tok, (size_t)nd * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
    if (h_out_q) {
        CHECK_HIP_DF(hipMemcpyAsync(h_out_q, d_df2_q_out, (size_t)nd * sizeof(DraftTokenDist), hipMemcpyDeviceToHost, stream));
    }
    last_df2_q_stride = nd;
    CHECK_HIP_DF(hipStreamSynchronize(stream));
}

void DSparkDrafterRocm::draft_tokens_batch(
    const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
    const int32_t* h_slot_ids, int B_seq, int num_draft,
    int32_t* h_out_drafts,
    const DFlash2SelectParams* h_sel_params,
    DraftTokenDist* h_out_q)
{
    if (B_seq <= 0) return;
    if (B_seq == 1) {
        draft_tokens(h_anchor_toks[0], h_anchor_pos[0], num_draft, h_out_drafts, h_slot_ids[0], h_sel_params, h_out_q);
        return;
    }
    int nd = std::max(1, std::min(df2_block - 1, num_draft));
    int blk = nd + 1;
    int B_tot = B_seq * blk;
    int nd_tot = B_seq * nd;
    int D = hidden_size;
    int q_dim = df2_heads * df2_head_dim;
    int kv_dim = df2_kv_heads * df2_head_dim;
    int dyn_dim = 4 * (D / df2_group_size);

    std::vector<int32_t> h_blk(B_tot, df2_mask_id);
    for (int b = 0; b < B_seq; ++b) h_blk[b * blk] = h_anchor_toks[b];
    CHECK_HIP_DF(hipMemcpyAsync(d_blk_toks, h_blk.data(), (size_t)B_tot * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    CHECK_HIP_DF(hipMemcpyAsync(d_anchor_tok, h_anchor_toks, (size_t)B_seq * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    CHECK_HIP_DF(hipMemcpyAsync(d_anchor_pos, h_anchor_pos, (size_t)B_seq * sizeof(int32_t), hipMemcpyHostToDevice, stream));
    CHECK_HIP_DF(hipMemcpyAsync(d_slot_ids, h_slot_ids, (size_t)B_seq * sizeof(int32_t), hipMemcpyHostToDevice, stream));

    std::vector<DFlash2SelectParams> sp_vec(B_seq);
    for (int b = 0; b < B_seq; ++b) {
        if (h_sel_params) {
            sp_vec[b] = h_sel_params[b];
        } else {
            sp_vec[b].inv_temp = 0.0f;
            sp_vec[b].top_p = 1.0f;
            sp_vec[b].top_k = 0;
            sp_vec[b].softcap = softcap;
        }
    }
    CHECK_HIP_DF(hipMemcpyAsync(d_df2_sel_params, sp_vec.data(), (size_t)B_seq * sizeof(DFlash2SelectParams), hipMemcpyHostToDevice, stream));

    auto run_body = [&]() {
        launch_embed_norm(d_blk_toks, target_embed_w, target_embed_norm_w, df2_res, B_tot, D, df2_eps, stream);

        for (int i = 0; i < df2_num_layers; ++i) {
            const auto& lw = df2_layers[i];
            launch_rmsnorm(df2_res, lw.input_ln, df2_x, B_tot, D, df2_eps, stream);
            linear_bf16(df2_x, lw.attn_conv_proj, df2_dyn, B_tot, dyn_dim, D);
            launch_dflash2_grouped_dyn_conv_batched(df2_x, lw.attn_conv_base, df2_dyn, df2_xc, B_seq, blk, D, df2_group_size, 0, stream);

            linear_bf16(df2_xc, lw.q_proj, df2_q, B_tot, q_dim, D);
            linear_bf16(df2_xc, lw.k_proj, df2_k, B_tot, kv_dim, D);
            linear_bf16(df2_xc, lw.v_proj, df2_v, B_tot, kv_dim, D);

            launch_dflash2_qk_norm_rope_batched(
                df2_q, df2_k, lw.q_norm, lw.k_norm,
                d_anchor_pos, B_seq, blk, df2_heads, df2_kv_heads, df2_head_dim,
                df2_rope_theta, df2_eps, stream);

            launch_dflash2_block_attn_batched(
                df2_q, df2_k, df2_v, df2_k_cache[i], df2_v_cache[i], df2_attn_out,
                d_slot_ids, d_anchor_pos, B_seq, blk, df2_kv_cap, df2_window,
                df2_heads, df2_kv_heads, df2_head_dim, stream);

            linear_bf16(df2_attn_out, lw.o_proj, df2_proj_out, B_tot, D, q_dim);
            launch_dflash2_grouped_dyn_conv_batched(df2_proj_out, lw.attn_conv_base + 2 * D, df2_dyn, df2_res, B_seq, blk, D, df2_group_size, 1, stream, df2_res);

            launch_rmsnorm(df2_res, lw.post_ln, df2_x, B_tot, D, df2_eps, stream);
            linear_bf16(df2_x, lw.mlp_conv_proj, df2_dyn, B_tot, dyn_dim, D);
            launch_dflash2_grouped_dyn_conv_batched(df2_x, lw.mlp_conv_base, df2_dyn, df2_xc, B_seq, blk, D, df2_group_size, 0, stream);

            linear_bf16(df2_xc, lw.gate_proj, df2_mlp_g, B_tot, df2_inter, D);
            linear_bf16(df2_xc, lw.up_proj, df2_mlp_u, B_tot, df2_inter, D);
            launch_dflash2_silu_mul(df2_mlp_g, df2_mlp_u, df2_mlp_g, B_tot * df2_inter, stream);
            linear_bf16(df2_mlp_g, lw.down_proj, df2_proj_out, B_tot, D, df2_inter);

            launch_dflash2_grouped_dyn_conv_batched(df2_proj_out, lw.mlp_conv_base + 2 * D, df2_dyn, df2_res, B_seq, blk, D, df2_group_size, 1, stream, df2_res);
        }

        launch_dflash2_extract_draft_rows(df2_res, df2_xc, B_seq, blk, nd, D, stream);
        launch_rmsnorm(df2_xc, df2_final_norm, df2_x, nd_tot, D, df2_eps, stream);
        linear_bf16_to_fp32(df2_x, d_pruned_unembed, df2_logits, nd_tot, draft_vocab_size, D);
        linear_bf16(df2_x, df2_sel_hproj, df2_h_sel, nd_tot, df2_sel_rank, D);
        launch_dflash2_topk16(df2_logits, df2_top_v, df2_top_i, d_draft_to_target, nd_tot, draft_vocab_size, stream);
        launch_dflash2_select_path_batched(
            d_anchor_tok, df2_top_v, df2_top_i, df2_h_sel,
            df2_sel_pred_cb, df2_sel_succ_cb, d_draft_tok, B_seq, nd, df2_sel_rank,
            stream, d_df2_sel_params, d_df2_q_out);
    };

    if (use_hip_graph && B_seq >= 2 && B_seq <= kMaxDFlash2Slots && nd >= 1 && nd < 8) {
        if (!batch_draft_graphs[B_seq][nd]) {
            if (!batch_draft_warmed[B_seq][nd]) {
                run_body();
                batch_draft_warmed[B_seq][nd] = true;
            } else {
                hipGraph_t graph = nullptr;
                CHECK_HIP_DF(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                run_body();
                CHECK_HIP_DF(hipStreamEndCapture(stream, &graph));
                CHECK_HIP_DF(hipGraphInstantiate(&batch_draft_graphs[B_seq][nd], graph, nullptr, nullptr, 0));
                CHECK_HIP_DF(hipGraphDestroy(graph));
                CHECK_HIP_DF(hipGraphLaunch(batch_draft_graphs[B_seq][nd], stream));
            }
        } else {
            CHECK_HIP_DF(hipGraphLaunch(batch_draft_graphs[B_seq][nd], stream));
        }
    } else {
        run_body();
    }

    CHECK_HIP_DF(hipMemcpyAsync(h_out_drafts, d_draft_tok, (size_t)nd_tot * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
    if (h_out_q) {
        CHECK_HIP_DF(hipMemcpyAsync(h_out_q, d_df2_q_out, (size_t)nd_tot * sizeof(DraftTokenDist), hipMemcpyDeviceToHost, stream));
    }
    last_df2_q_stride = nd;
    CHECK_HIP_DF(hipStreamSynchronize(stream));
}

}
