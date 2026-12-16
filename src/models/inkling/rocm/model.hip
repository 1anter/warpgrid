#include "models/inkling/rocm/model.hpp"
#include "models/inkling/rocm/kernels.hpp"
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#define CHECK_HIP(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        throw std::runtime_error(std::string("HIP error: ") + hipGetErrorString(_e)); \
    } \
} while (0)

#define CHECK_HIPBLAS(x) do { \
    hipblasStatus_t _s = (x); \
    if (_s != HIPBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("hipBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

namespace ink {

struct LayerWeightsRocm {
    bool is_local = true;
    bool is_loop_core = false;
    bool is_mxfp8 = false;

    __hip_bfloat16* attn_norm = nullptr;
    __hip_bfloat16* mlp_norm = nullptr;

    __hip_bfloat16* w_qrgs = nullptr;
    __hip_bfloat16* w_kv = nullptr;
    __hip_bfloat16* wq = nullptr;
    __hip_bfloat16* wk = nullptr;
    __hip_bfloat16* wv = nullptr;
    __hip_bfloat16* wr = nullptr;
    __hip_bfloat16* wo = nullptr;
    __hip_bfloat16* gate_attn = nullptr;
    __hip_bfloat16* sink_proj = nullptr;

    __hip_bfloat16* q_clip_scale = nullptr;
    __hip_bfloat16* rel_clip_scale = nullptr;
    __hip_bfloat16* rel_proj = nullptr;

    __hip_bfloat16* k_sconv_w = nullptr;
    __hip_bfloat16* k_sconv_proj = nullptr;
    __hip_bfloat16* v_sconv_w = nullptr;
    __hip_bfloat16* v_sconv_proj = nullptr;
    __hip_bfloat16* attn_sconv_w = nullptr;
    __hip_bfloat16* mlp_sconv_w = nullptr;

    __hip_bfloat16* ctrl_down[4] = {};
    __hip_bfloat16* ctrl_gain[4] = {};
    __hip_bfloat16* ctrl_forget[4] = {};

    __hip_bfloat16* gate_weight = nullptr;
    float* gate_bias = nullptr;

    uint8_t* w13_weight = nullptr;
    uint8_t* w13_scale = nullptr;
    float* w13_amax = nullptr;
    float* w13_denom = nullptr;
    uint8_t* w2_weight = nullptr;
    uint8_t* w2_scale = nullptr;
    float* w2_amax = nullptr;
    float* w2_denom = nullptr;

    __hip_bfloat16* gate_swz = nullptr;
    uint8_t* w13_swz = nullptr;
    uint8_t* w13_sc_swz = nullptr;
    uint8_t* w2_swz = nullptr;
    uint8_t* w2_sc_swz = nullptr;
    bool has_moe_nvfp4_swz = false;
    bool has_moe_mxfp8_swz = false;

    uint8_t* w_qrgs_fp4 = nullptr;
    uint8_t* w_qrgs_fp4_sc = nullptr;
    uint8_t* w_kv_fp4 = nullptr;
    uint8_t* w_kv_fp4_sc = nullptr;
    uint8_t* wk_fp4 = nullptr;
    uint8_t* wk_fp4_sc = nullptr;
    uint8_t* wv_fp4 = nullptr;
    uint8_t* wv_fp4_sc = nullptr;
    uint8_t* wo_fp4 = nullptr;
    uint8_t* wo_fp4_sc = nullptr;

    uint8_t* w13_k128 = nullptr;
    uint8_t* s13_k128 = nullptr;
    uint8_t* w2_k128 = nullptr;
    uint8_t* s2_k128 = nullptr;

    uint8_t* w_qrgskv_fp8 = nullptr;
    float* w_qrgskv_fp8_sc = nullptr;
    int qrgskv_pad = 0;
    uint8_t* w_qrgs_fp8 = nullptr;
    float* w_qrgs_fp8_sc = nullptr;
    int qrgs_pad = 0;
    uint8_t* w_kv_fp8 = nullptr;
    float* w_kv_fp8_sc = nullptr;
    uint8_t* wk_fp8 = nullptr;
    float* wk_fp8_sc = nullptr;
    uint8_t* wv_fp8 = nullptr;
    float* wv_fp8_sc = nullptr;
    uint8_t* wo_fp8 = nullptr;
    float* wo_fp8_sc = nullptr;
};

struct VisitCacheRocm {
    int cap = 0;
    bool is_local = true;
    __hip_bfloat16* k_cache = nullptr;
    __hip_bfloat16* v_cache = nullptr;
    uint8_t* k_cache_fp8 = nullptr;
    uint8_t* v_cache_fp8 = nullptr;
    float* k_scale_fp8 = nullptr;
    float* v_scale_fp8 = nullptr;

    __hip_bfloat16* k_conv_state = nullptr;
    __hip_bfloat16* v_conv_state = nullptr;
    __hip_bfloat16* attn_conv_state = nullptr;
    __hip_bfloat16* mlp_conv_state = nullptr;

    __hip_bfloat16* k_conv_snap = nullptr;
    __hip_bfloat16* v_conv_snap = nullptr;
    __hip_bfloat16* attn_conv_snap = nullptr;
    __hip_bfloat16* mlp_conv_snap = nullptr;

    __hip_bfloat16* k_snap = nullptr;
    __hip_bfloat16* v_snap = nullptr;
    uint8_t* k_snap_fp8 = nullptr;
    uint8_t* v_snap_fp8 = nullptr;
    float* k_scale_snap = nullptr;
    float* v_scale_snap = nullptr;
    __hip_bfloat16* k_cs_snap = nullptr;
    __hip_bfloat16* v_cs_snap = nullptr;
    __hip_bfloat16* attn_cs_snap = nullptr;
    __hip_bfloat16* mlp_cs_snap = nullptr;
};

struct LtGemmKey {
    int m, n, k;
    int transA, transB;
    int out_fp32;
    int is_fp8;
    bool operator==(const LtGemmKey& o) const {
        return m == o.m && n == o.n && k == o.k &&
               transA == o.transA && transB == o.transB &&
               out_fp32 == o.out_fp32 && is_fp8 == o.is_fp8;
    }
};

struct LtGemmKeyHash {
    size_t operator()(const LtGemmKey& x) const {
        size_t h = (size_t)x.m * 2654435761u;
        h ^= (size_t)x.n * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)x.k * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)((x.transA << 3) | (x.transB << 2) | (x.out_fp32 << 1) | x.is_fp8);
        return h;
    }
};

struct LtGemmPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a_desc = nullptr;
    hipblasLtMatrixLayout_t b_desc = nullptr;
    hipblasLtMatrixLayout_t c_desc = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    bool valid = false;
};

struct Inkling2Model::Impl {
    hipStream_t stream = nullptr;
    hipblasHandle_t hipblas = nullptr;
    hipblasLtHandle_t lt_handle = nullptr;
    void* d_lt_workspace = nullptr;
    static constexpr size_t kLtWorkspaceBytes = 32 * 1024 * 1024;
    std::unordered_map<LtGemmKey, LtGemmPlan, LtGemmKeyHash> lt_cache;

    __hip_bfloat16* embed_w = nullptr;
    __hip_bfloat16* embed_norm_w = nullptr;
    __hip_bfloat16* final_norm_w = nullptr;
    __hip_bfloat16* unembed_w = nullptr;
    uint8_t* unembed_w_fp8 = nullptr;
    float* unembed_w_fp8_sc = nullptr;
    uint8_t* unembed_fp4 = nullptr;
    uint8_t* unembed_fp4_sc = nullptr;
    uint8_t* unembed_fp4_swz = nullptr;
    uint8_t* unembed_fp4_sc_swz = nullptr;
    int max_T_alloc = 0;
    uint8_t* d_act_fp8 = nullptr;
    uint8_t* d_attn_in_fp8 = nullptr;
    uint8_t* d_attn_raw_fp8 = nullptr;
    uint8_t* d_mlp_in_fp8 = nullptr;
    float* d_fp8_one = nullptr;

    std::vector<float*> attn_queries;
    std::vector<float*> mlp_queries;
    float* output_query = nullptr;
    float* message_queries = nullptr;

    std::vector<LayerWeightsRocm> layers;
    std::vector<std::pair<int, int>> visits;
    std::vector<VisitCacheRocm> caches;
    DSparkDrafterRocm dspark;

    int32_t* d_tokens = nullptr;
    int32_t* d_single_pos = nullptr;
    int32_t* d_slot_ids = nullptr;
    int32_t* d_positions = nullptr;
    int32_t* d_block_tables = nullptr;
    int32_t* d_out_tokens = nullptr;

    std::vector<hipGraphExec_t> decode1_graphs;
    std::vector<bool> decode1_warmed;
    hipGraphExec_t verify_graphs[9] = {};
    bool verify_warmed[9] = {};
    hipGraphExec_t batch_verify_graphs[kMaxDFlash2Slots + 1][9] = {};
    bool batch_verify_warmed[kMaxDFlash2Slots + 1][9] = {};
    std::vector<hipGraphExec_t> batch_decode_graphs;
    std::vector<int> batch_decode_hits;

    __hip_bfloat16** d_reset_conv_ptrs = nullptr;
    __hip_bfloat16* d_stack = nullptr;
    __hip_bfloat16* d_prelude_part = nullptr;
    __hip_bfloat16* d_bank = nullptr;
    float* d_prelude_dest = nullptr;
    float* d_messages = nullptr;
    float* d_fp32_mix = nullptr;
    __hip_bfloat16* d_pair_buf = nullptr;
    __hip_bfloat16* d_ctrl_h = nullptr;
    float* d_ctrl_tmp = nullptr;

    __hip_bfloat16* d_attn_in = nullptr;
    __hip_bfloat16* d_qrgs = nullptr;
    __hip_bfloat16* d_kv_out = nullptr;
    __hip_bfloat16* d_Q = nullptr;
    __hip_bfloat16* d_K = nullptr;
    __hip_bfloat16* d_V = nullptr;
    __hip_bfloat16* d_R = nullptr;
    __hip_bfloat16* d_gate = nullptr;
    __hip_bfloat16* d_sinks = nullptr;
    __hip_bfloat16* d_K_conv = nullptr;
    __hip_bfloat16* d_V_conv = nullptr;
    __hip_bfloat16* d_dyn_w = nullptr;
    __hip_bfloat16* d_rel_logits = nullptr;
    __hip_bfloat16* d_attn_raw = nullptr;
    __hip_bfloat16* d_attn_proj = nullptr;
    __hip_bfloat16* d_attn_out = nullptr;
    float* d_attn_split_scratch = nullptr;

    __hip_bfloat16* d_mlp_in = nullptr;
    float* d_router_logits = nullptr;
    int32_t* d_router_done = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_weights = nullptr;
    float* d_moe_act = nullptr;
    __hip_bfloat16* d_mlp_raw = nullptr;
    __hip_bfloat16* d_mlp_out = nullptr;

    static constexpr int kMoeStreams = 8;
    hipStream_t moe_streams[kMoeStreams] = {};
    hipblasHandle_t moe_blas[kMoeStreams] = {};
    hipEvent_t moe_fork_ev = nullptr;
    hipEvent_t moe_join_ev[kMoeStreams] = {};
    __hip_bfloat16* d_moe_w13_pool[kMoeStreams] = {};
    __hip_bfloat16* d_moe_w2_pool[kMoeStreams] = {};
    __hip_bfloat16* d_moe_x_gather = nullptr;
    uint8_t* d_moe_x_fp8 = nullptr;
    uint8_t* d_moe_x_sc = nullptr;
    __hip_bfloat16* d_moe_gu = nullptr;
    __hip_bfloat16* d_moe_act_bf16 = nullptr;
    uint8_t* d_moe_act_fp8 = nullptr;
    uint8_t* d_moe_act_sc = nullptr;
    __hip_bfloat16* d_moe_y_exp = nullptr;
    float* d_moe_out_fp32 = nullptr;
    int32_t* d_moe_idx = nullptr;
    int32_t* d_moe_inv_idx = nullptr;
    float* d_moe_gammas = nullptr;
    int32_t* d_moe_tile_exp = nullptr;
    int32_t* d_moe_tile_off = nullptr;
    int32_t* d_moe_tile_len = nullptr;
    int32_t* d_moe_num_tiles = nullptr;
    int32_t* h_moe_ids_pin = nullptr;
    float* h_moe_w_pin = nullptr;
    int32_t* h_moe_toks_pin = nullptr;
    float* h_moe_gammas_pin = nullptr;
    int32_t* h_moe_tile_exp_pin = nullptr;
    int32_t* h_moe_tile_off_pin = nullptr;
    int32_t* h_moe_tile_len_pin = nullptr;

    __hip_bfloat16* d_aux_states = nullptr;
    __hip_bfloat16* d_ragged_aux_save = nullptr;
    float* d_logits = nullptr;
    SampledRowSummary* d_sampled_summaries = nullptr;
    SampledCand* d_sampled_cands = nullptr;
    SampledRowSummary* h_sampled_summaries_pin = nullptr;
    SampledCand* h_sampled_cands_pin = nullptr;
    SparseDryEntry* d_dry_entries = nullptr;
    int32_t* d_dry_offsets = nullptr;

    std::vector<void*> gpu_allocs;
    std::vector<void*> host_allocs;
    std::vector<void*> pageable_host_allocs;
    bool hicache_host_backed = false;
    bool hicache_host_pinned = false;
    bool save_conv_snaps = false;

    double prof_attn_res_ctrl_ms = 0.0;
    double prof_dense_proj_ms = 0.0;
    double prof_attn_sconv_ms = 0.0;
    double prof_router_ms = 0.0;
    double prof_moe_ms = 0.0;
    double prof_lm_head_ms = 0.0;
    int prof_steps = 0;

    ~Impl() {
        for (auto g : decode1_graphs) {
            if (g) (void)hipGraphExecDestroy(g);
        }
        for (int i = 0; i < 9; ++i) {
            if (verify_graphs[i]) (void)hipGraphExecDestroy(verify_graphs[i]);
        }
        for (int b = 0; b <= kMaxDFlash2Slots; ++b) {
            for (int l = 0; l < 9; ++l) {
                if (batch_verify_graphs[b][l]) (void)hipGraphExecDestroy(batch_verify_graphs[b][l]);
            }
        }
        for (auto g : batch_decode_graphs) {
            if (g) (void)hipGraphExecDestroy(g);
        }
        if (h_sampled_summaries_pin) (void)hipHostFree(h_sampled_summaries_pin);
        if (h_sampled_cands_pin) (void)hipHostFree(h_sampled_cands_pin);
        if (h_moe_ids_pin) (void)hipHostFree(h_moe_ids_pin);
        if (h_moe_w_pin) (void)hipHostFree(h_moe_w_pin);
        if (h_moe_toks_pin) (void)hipHostFree(h_moe_toks_pin);
        if (h_moe_gammas_pin) (void)hipHostFree(h_moe_gammas_pin);
        if (h_moe_tile_exp_pin) (void)hipHostFree(h_moe_tile_exp_pin);
        if (h_moe_tile_off_pin) (void)hipHostFree(h_moe_tile_off_pin);
        if (h_moe_tile_len_pin) (void)hipHostFree(h_moe_tile_len_pin);
        for (void* p : host_allocs) {
            if (p) (void)hipHostFree(p);
        }
        for (void* p : pageable_host_allocs) {
            if (p) std::free(p);
        }
        for (void* p : gpu_allocs) {
            if (p) (void)hipFree(p);
        }
        if (moe_fork_ev) (void)hipEventDestroy(moe_fork_ev);
        for (int s = 0; s < kMoeStreams; ++s) {
            if (moe_join_ev[s]) (void)hipEventDestroy(moe_join_ev[s]);
            if (moe_blas[s]) (void)hipblasDestroy(moe_blas[s]);
            if (moe_streams[s]) (void)hipStreamDestroy(moe_streams[s]);
        }
        for (auto& kv : lt_cache) {
            if (kv.second.desc) (void)hipblasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.a_desc) (void)hipblasLtMatrixLayoutDestroy(kv.second.a_desc);
            if (kv.second.b_desc) (void)hipblasLtMatrixLayoutDestroy(kv.second.b_desc);
            if (kv.second.c_desc) (void)hipblasLtMatrixLayoutDestroy(kv.second.c_desc);
        }
        lt_cache.clear();
        if (lt_handle) (void)hipblasLtDestroy(lt_handle);
        if (hipblas) (void)hipblasDestroy(hipblas);
        if (stream) (void)hipStreamDestroy(stream);
    }

    void* alloc_gpu(size_t bytes) {
        void* p = nullptr;
        CHECK_HIP(hipMalloc(&p, bytes));
        gpu_allocs.push_back(p);
        return p;
    }

    void* alloc_hicache_host(size_t bytes) {
        const size_t alloc_bytes = std::max<size_t>(bytes, 64u);
        void* p = nullptr;
        if (hicache_host_pinned) {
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
            hicache_host_pinned = false;
            fprintf(stderr, "[warpgrid-rocm] HiCache: hipHostMalloc(%.1f MiB) fell back to pageable RAM (%s)\n",
                    static_cast<double>(alloc_bytes) / (1024.0 * 1024.0), hipGetErrorString(err));
        }
        p = std::malloc(alloc_bytes);
        if (!p) {
            throw std::runtime_error("HiCache host RAM allocation failed (" + std::to_string(alloc_bytes) + " bytes)");
        }
        try {
            pageable_host_allocs.push_back(p);
        } catch (...) {
            std::free(p);
            throw;
        }
        return p;
    }

    bool use_gemv = true;

    bool run_lt_bf16_gemm(
        hipblasOperation_t opA, hipblasOperation_t opB,
        int m, int n, int k,
        const void* A, int lda,
        const void* B, int ldb,
        void* C, int ldc,
        bool out_fp32)
    {
        if (!lt_handle) return false;
        LtGemmKey key{m, n, k, (int)opA, (int)opB, out_fp32 ? 1 : 0, 0};
        auto it = lt_cache.find(key);
        if (it == lt_cache.end()) {
            LtGemmPlan plan{};
            hipDataType out_type = out_fp32 ? HIP_R_32F : HIP_R_16BF;
            hipblasStatus_t st = hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            if (st == HIPBLAS_STATUS_SUCCESS) {
                (void)hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                (void)hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                uint64_t a_rows = (opA == HIPBLAS_OP_T) ? (uint64_t)k : (uint64_t)m;
                uint64_t a_cols = (opA == HIPBLAS_OP_T) ? (uint64_t)m : (uint64_t)k;
                uint64_t b_rows = (opB == HIPBLAS_OP_T) ? (uint64_t)n : (uint64_t)k;
                uint64_t b_cols = (opB == HIPBLAS_OP_T) ? (uint64_t)k : (uint64_t)n;
                st = hipblasLtMatrixLayoutCreate(&plan.a_desc, HIP_R_16BF, a_rows, a_cols, lda);
                if (st == HIPBLAS_STATUS_SUCCESS)
                    st = hipblasLtMatrixLayoutCreate(&plan.b_desc, HIP_R_16BF, b_rows, b_cols, ldb);
                if (st == HIPBLAS_STATUS_SUCCESS)
                    st = hipblasLtMatrixLayoutCreate(&plan.c_desc, out_type, (uint64_t)m, (uint64_t)n, ldc);
                if (st == HIPBLAS_STATUS_SUCCESS) {
                    hipblasLtMatmulPreference_t pref = nullptr;
                    if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
                        uint64_t ws = d_lt_workspace ? kLtWorkspaceBytes : 0;
                        (void)hipblasLtMatmulPreferenceSetAttribute(
                            pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
                        const bool tune_n = (n == 1 || n == 8 || n == 16 || n == 32 || n == 64 ||
                                             n == 128 || n == 256 || n == 512 || n == 1024 || n == 2048);
                        constexpr int kMaxCand = 16;
                        int req_cand = tune_n ? kMaxCand : 1;
                        hipblasLtMatmulHeuristicResult_t res[kMaxCand] = {};
                        int returned = 0;
                        if (hipblasLtMatmulAlgoGetHeuristic(
                                lt_handle, plan.desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                                pref, req_cand, res, &returned) == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                            int best_i = -1;
                            for (int ci = 0; ci < returned; ++ci) {
                                if (res[ci].state == HIPBLAS_STATUS_SUCCESS) { best_i = ci; break; }
                            }
                            hipStreamCaptureStatus cap_st = hipStreamCaptureStatusActive;
                            (void)hipStreamIsCapturing(stream, &cap_st);
                            if (tune_n && best_i >= 0 && returned > 1 && cap_st == hipStreamCaptureStatusNone) {
                                hipEvent_t e0 = nullptr, e1 = nullptr;
                                if (hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess) {
                                    float alpha_t = 1.0f, beta_t = 0.0f;
                                    float best_ms = 1e30f;
                                    for (int ci = 0; ci < returned; ++ci) {
                                        if (res[ci].state != HIPBLAS_STATUS_SUCCESS) continue;
                                        if (hipblasLtMatmul(lt_handle, plan.desc, &alpha_t, A, plan.a_desc, B, plan.b_desc,
                                                            &beta_t, C, plan.c_desc, C, plan.c_desc, &res[ci].algo,
                                                            d_lt_workspace, ws, stream) != HIPBLAS_STATUS_SUCCESS) continue;
                                        (void)hipEventRecord(e0, stream);
                                        bool ok = true;
                                        for (int r = 0; r < 4; ++r) {
                                            if (hipblasLtMatmul(lt_handle, plan.desc, &alpha_t, A, plan.a_desc, B, plan.b_desc,
                                                                &beta_t, C, plan.c_desc, C, plan.c_desc, &res[ci].algo,
                                                                d_lt_workspace, ws, stream) != HIPBLAS_STATUS_SUCCESS) {
                                                ok = false; break;
                                            }
                                        }
                                        (void)hipEventRecord(e1, stream);
                                        (void)hipEventSynchronize(e1);
                                        if (ok) {
                                            float ms = 0.0f;
                                            if (hipEventElapsedTime(&ms, e0, e1) == hipSuccess && ms < best_ms) {
                                                best_ms = ms;
                                                best_i = ci;
                                            }
                                        }
                                    }
                                }
                                if (e0) (void)hipEventDestroy(e0);
                                if (e1) (void)hipEventDestroy(e1);
                            }
                            if (best_i >= 0) {
                                plan.algo = res[best_i].algo;
                                plan.valid = true;
                            }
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
                plan = LtGemmPlan{};
            }
            it = lt_cache.emplace(key, plan).first;
        }
        if (!it->second.valid) return false;
        float alpha = 1.0f, beta = 0.0f;
        hipblasStatus_t st = hipblasLtMatmul(
            lt_handle, it->second.desc,
            &alpha, A, it->second.a_desc,
            B, it->second.b_desc,
            &beta, C, it->second.c_desc,
            C, it->second.c_desc,
            &it->second.algo,
            d_lt_workspace, d_lt_workspace ? kLtWorkspaceBytes : 0,
            stream);
        return st == HIPBLAS_STATUS_SUCCESS;
    }

    bool run_lt_fp8_gemm(
        int m, int n, int k,
        const uint8_t* W_fp8, const float* d_w_scale,
        const uint8_t* X_fp8, void* C, bool out_fp32 = false)
    {
        if (!lt_handle || !W_fp8 || !d_w_scale || !X_fp8 || !d_fp8_one) return false;
        int n_use = n;
        if (!out_fp32 && n <= 128 && max_T_alloc >= 128) {
            if (n <= 8) n_use = 8;
            else if (n <= 16) n_use = 16;
            else if (n <= 32) n_use = 32;
            else if (n <= 64) n_use = 64;
            else n_use = 128;
        }
        LtGemmKey key{m, n_use, k, (int)HIPBLAS_OP_T, (int)HIPBLAS_OP_N, out_fp32 ? 1 : 0, 1};
        auto it = lt_cache.find(key);
        if (it == lt_cache.end()) {
            LtGemmPlan plan{};
            hipblasOperation_t opA = HIPBLAS_OP_T, opB = HIPBLAS_OP_N;
            hipblasStatus_t st = hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
            if (st == HIPBLAS_STATUS_SUCCESS) {
                (void)hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
                (void)hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
                (void)hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
                (void)hipblasLtMatmulDescSetAttribute(plan.desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_fp8_one, sizeof(d_fp8_one));
                st = hipblasLtMatrixLayoutCreate(&plan.a_desc, HIP_R_8F_E4M3, (uint64_t)k, (uint64_t)m, k);
                if (st == HIPBLAS_STATUS_SUCCESS)
                    st = hipblasLtMatrixLayoutCreate(&plan.b_desc, HIP_R_8F_E4M3, (uint64_t)k, (uint64_t)n_use, k);
                if (st == HIPBLAS_STATUS_SUCCESS)
                    st = hipblasLtMatrixLayoutCreate(&plan.c_desc, out_fp32 ? HIP_R_32F : HIP_R_16BF, (uint64_t)m, (uint64_t)n_use, m);
                if (st == HIPBLAS_STATUS_SUCCESS) {
                    hipblasLtMatmulPreference_t pref = nullptr;
                    if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS) {
                        uint64_t ws = d_lt_workspace ? kLtWorkspaceBytes : 0;
                        (void)hipblasLtMatmulPreferenceSetAttribute(
                            pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
                        const bool tune_n = (!out_fp32) || (n_use == 16 || n_use == 32 || n_use == 64 || n_use == 128);
                        constexpr int kMaxCand = 12;
                        int req_cand = tune_n ? kMaxCand : 1;
                        hipblasLtMatmulHeuristicResult_t res[kMaxCand] = {};
                        int returned = 0;
                        if (hipblasLtMatmulAlgoGetHeuristic(
                                lt_handle, plan.desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                                pref, req_cand, res, &returned) == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                            int best_i = -1;
                            for (int ci = 0; ci < returned; ++ci) {
                                if (res[ci].state == HIPBLAS_STATUS_SUCCESS) { best_i = ci; break; }
                            }
                            hipStreamCaptureStatus cap_st = hipStreamCaptureStatusActive;
                            (void)hipStreamIsCapturing(stream, &cap_st);
                            if (tune_n && best_i >= 0 && returned > 1 && cap_st == hipStreamCaptureStatusNone) {
                                hipEvent_t e0 = nullptr, e1 = nullptr;
                                if (hipEventCreate(&e0) == hipSuccess && hipEventCreate(&e1) == hipSuccess) {
                                    float alpha_t = 1.0f, beta_t = 0.0f;
                                    float best_ms = 1e30f;
                                    for (int ci = 0; ci < returned; ++ci) {
                                        if (res[ci].state != HIPBLAS_STATUS_SUCCESS) continue;
                                        if (hipblasLtMatmul(lt_handle, plan.desc, &alpha_t, W_fp8, plan.a_desc, X_fp8, plan.b_desc,
                                                            &beta_t, C, plan.c_desc, C, plan.c_desc, &res[ci].algo,
                                                            d_lt_workspace, ws, stream) != HIPBLAS_STATUS_SUCCESS) continue;
                                        (void)hipEventRecord(e0, stream);
                                        bool ok = true;
                                        for (int r = 0; r < 4; ++r) {
                                            if (hipblasLtMatmul(lt_handle, plan.desc, &alpha_t, W_fp8, plan.a_desc, X_fp8, plan.b_desc,
                                                                &beta_t, C, plan.c_desc, C, plan.c_desc, &res[ci].algo,
                                                                d_lt_workspace, ws, stream) != HIPBLAS_STATUS_SUCCESS) {
                                                ok = false; break;
                                            }
                                        }
                                        (void)hipEventRecord(e1, stream);
                                        (void)hipEventSynchronize(e1);
                                        if (ok) {
                                            float ms = 0.0f;
                                            if (hipEventElapsedTime(&ms, e0, e1) == hipSuccess && ms < best_ms) {
                                                best_ms = ms;
                                                best_i = ci;
                                            }
                                        }
                                    }
                                }
                                if (e0) (void)hipEventDestroy(e0);
                                if (e1) (void)hipEventDestroy(e1);
                            }
                            if (best_i >= 0) {
                                plan.algo = res[best_i].algo;
                                plan.valid = true;
                            }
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
                plan = LtGemmPlan{};
            }
            it = lt_cache.emplace(key, plan).first;
        }
        if (!it->second.valid) return false;
        (void)hipblasLtMatmulDescSetAttribute(it->second.desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_scale, sizeof(d_w_scale));
        (void)hipblasLtMatmulDescSetAttribute(it->second.desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_fp8_one, sizeof(d_fp8_one));
        float alpha = 1.0f, beta = 0.0f;
        hipblasStatus_t st = hipblasLtMatmul(
            lt_handle, it->second.desc,
            &alpha, W_fp8, it->second.a_desc,
            X_fp8, it->second.b_desc,
            &beta, C, it->second.c_desc,
            C, it->second.c_desc,
            &it->second.algo,
            d_lt_workspace, d_lt_workspace ? kLtWorkspaceBytes : 0,
            stream);
        return st == HIPBLAS_STATUS_SUCCESS;
    }

    void linear_bf16(const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y, int M, int N, int K) {
        if (use_gemv && rocm_is_wave64() && M == 1 && (K & 7) == 0) {
            launch_bf16_gemv(X, W, Y, M, N, K, stream);
            return;
        }
        if (run_lt_bf16_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K, W, K, X, K, Y, N, false)) {
            return;
        }
        float alpha = 1.0f, beta = 0.0f;
        CHECK_HIPBLAS(hipblasGemmEx(
            hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            N, M, K, &alpha,
            W, HIP_R_16BF, K,
            X, HIP_R_16BF, K,
            &beta,
            Y, HIP_R_16BF, N,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }

    void linear_bf16_to_fp32(const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y, int M, int N, int K) {
        if (use_gemv && rocm_is_wave64() && M == 1 && (K & 7) == 0) {
            launch_bf16_gemv_fp32(X, W, Y, M, N, K, stream);
            return;
        }
        if (run_lt_bf16_gemm(HIPBLAS_OP_T, HIPBLAS_OP_N, N, M, K, W, K, X, K, Y, N, true)) {
            return;
        }
        float alpha = 1.0f, beta = 0.0f;
        CHECK_HIPBLAS(hipblasGemmEx(
            hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
            N, M, K, &alpha,
            W, HIP_R_16BF, K,
            X, HIP_R_16BF, K,
            &beta,
            Y, HIP_R_32F, N,
            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    }

    void linear_dense(const __hip_bfloat16* X, const __hip_bfloat16* W,
                      const uint8_t* W_fp4, const uint8_t* W_sc,
                      __hip_bfloat16* Y, int M, int N, int K) {
        if (W_fp4 && rocm_is_wave64() && M <= 4 && (K & 15) == 0) {
            launch_nvfp4_gemv(X, W_fp4, W_sc, Y, M, N, K, stream);
            return;
        }
        linear_bf16(X, W, Y, M, N, K);
    }

    void linear_head(const __hip_bfloat16* X, float* Y, int M, int V, int D) {
        if (unembed_fp4 && rocm_is_wave64() && M <= 2 && (D & 15) == 0) {
            launch_nvfp4_gemv_fp32(X, unembed_fp4, unembed_fp4_sc, Y, M, V, D, stream);
            return;
        }
        if (unembed_fp4_swz && rocm_is_gfx950() && M >= 3 && M <= 8 && (D & 31) == 0) {
            launch_inkling_nvfp4_head_mfma_fp32(X, unembed_fp4_swz, unembed_fp4_sc_swz, Y, M, V, D, stream);
            return;
        }
        if (unembed_w_fp8 && rocm_is_gfx950() && M >= 9 && M <= max_T_alloc && d_act_fp8) {
            launch_inkling_cast_bf16_to_fp8_unit(X, d_act_fp8, (size_t)M * D, stream);
            if (run_lt_fp8_gemm(V, M, D, unembed_w_fp8, unembed_w_fp8_sc, d_act_fp8, Y, true)) return;
        }
        linear_bf16_to_fp32(X, unembed_w, Y, M, V, D);
    }

    void run_controller(
        const LayerWeightsRocm& lw, int s,
        const float* dest, const float* msg,
        const __hip_bfloat16* norm_w, __hip_bfloat16* out,
        int T, int D, int rank, float eps,
        bool skip_pair_rms = false,
        uint8_t* out_fp8 = nullptr)
    {
        if (!skip_pair_rms) {
            launch_pair_rms_norm(dest, msg, d_pair_buf, T, D, 1e-6f, stream);
        }
        linear_bf16(d_pair_buf, lw.ctrl_down[s], d_ctrl_h, T, rank, 2 * D);
        if (T > 64) {
            __hip_bfloat16* g_bf16 = reinterpret_cast<__hip_bfloat16*>(d_moe_gu);
            __hip_bfloat16* f_bf16 = g_bf16 + (int64_t)T * D;
            linear_bf16(d_ctrl_h, lw.ctrl_gain[s], g_bf16, T, D, rank);
            linear_bf16(d_ctrl_h, lw.ctrl_forget[s], f_bf16, T, D, rank);
            launch_ctrl_blend_rmsnorm_bf16_gf(g_bf16, f_bf16, dest, msg, norm_w, out, T, D, eps, stream);
        } else {
            launch_fused_ctrl_blend_rmsnorm(
                d_ctrl_h, lw.ctrl_gain[s], lw.ctrl_forget[s],
                dest, msg, norm_w, out, T, D, rank, eps, stream, d_ctrl_tmp, false, out_fp8);
        }
    }

    void run_moe_grouped_smallm(
        const LayerWeightsRocm& lw, const __hip_bfloat16* x, __hip_bfloat16* out,
        int T, const InklingConfig& cfg)
    {
        int E = cfg.n_routed_experts;
        int K = cfg.num_experts_per_tok;
        int D = cfg.hidden_size;
        int inter = cfg.intermediate_size;
        int TK = T * K;
        int max_tiles = std::min(TK, TK / 16 + E);

    // Clean up dead K128 fallback inside run_moe_grouped_smallm
        CHECK_HIP(hipMemsetAsync(d_moe_out_fp32, 0, (size_t)T * D * sizeof(float), stream));
        launch_moe_build_tiles_gpu(
            d_topk_ids, d_topk_weights, d_moe_idx, d_moe_gammas,
            d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles,
            T, K, E, 16, stream);
        launch_gather_bf16(x, d_moe_idx, d_moe_x_gather, TK, D, stream);
        if (lw.is_mxfp8) {
            launch_moe_mxfp8_grouped_smallm(
                d_moe_x_gather, d_moe_idx, d_moe_gammas,
                d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles, max_tiles,
                lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                d_moe_act_bf16, d_moe_out_fp32, D, inter,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else {
            launch_moe_nvfp4_grouped_smallm(
                d_moe_x_gather, d_moe_idx, d_moe_gammas,
                d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles, max_tiles,
                lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                d_moe_act_bf16, d_moe_out_fp32, D, inter,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        }
        launch_fp32_to_bf16(d_moe_out_fp32, out, T * D, stream);
    }

    void run_moe_prefill_hipblas(
        const LayerWeightsRocm& lw, const __hip_bfloat16* x, __hip_bfloat16* out,
        int T, const InklingConfig& cfg)
    {
        int E = cfg.n_routed_experts;
        int K = cfg.num_experts_per_tok;
        int D = cfg.hidden_size;
        int inter = cfg.intermediate_size;
        int TK = T * K;

        launch_moe_build_tiles_gpu(
            d_topk_ids, d_topk_weights, d_moe_idx, d_moe_gammas,
            d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles,
            T, K, E, TK, stream);
        launch_gather_bf16(x, d_moe_idx, d_moe_x_gather, TK, D, stream);

        int32_t h_nt = 0;
        CHECK_HIP(hipMemcpyAsync(&h_nt, d_moe_num_tiles, sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        CHECK_HIP(hipMemcpyAsync(h_moe_tile_exp_pin, d_moe_tile_exp, (size_t)E * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        CHECK_HIP(hipMemcpyAsync(h_moe_tile_off_pin, d_moe_tile_off, (size_t)E * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        CHECK_HIP(hipMemcpyAsync(h_moe_tile_len_pin, d_moe_tile_len, (size_t)E * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        CHECK_HIP(hipStreamSynchronize(stream));

        CHECK_HIP(hipEventRecord(moe_fork_ev, stream));
        int used_streams = std::min(h_nt, kMoeStreams);
        for (int s = 0; s < used_streams; ++s) {
            CHECK_HIP(hipStreamWaitEvent(moe_streams[s], moe_fork_ev, 0));
        }

        float alpha = 1.0f, beta = 0.0f;
        for (int ti = 0; ti < h_nt; ++ti) {
            int e = h_moe_tile_exp_pin[ti];
            int off = h_moe_tile_off_pin[ti];
            int len = h_moe_tile_len_pin[ti];
            if (len <= 0) continue;
            int s = ti % kMoeStreams;
            hipStream_t ms = moe_streams[s];
            hipblasHandle_t mb = moe_blas[s];
            __hip_bfloat16* w13_buf = d_moe_w13_pool[s];
            __hip_bfloat16* w2_buf = d_moe_w2_pool[s];

            if (lw.is_mxfp8) {
                launch_dequant_mxfp8_matrix(lw.w13_weight, lw.w13_scale, e, w13_buf, 2 * inter, D, ms);
            } else {
                launch_dequant_nvfp4_matrix(lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom, e, w13_buf, 2 * inter, D, ms);
            }
            CHECK_HIPBLAS(hipblasGemmEx(
                mb, HIPBLAS_OP_T, HIPBLAS_OP_N,
                2 * inter, len, D, &alpha,
                w13_buf, HIP_R_16BF, D,
                d_moe_x_gather + (int64_t)off * D, HIP_R_16BF, D,
                &beta,
                d_moe_gu + (int64_t)off * (2 * inter), HIP_R_16BF, 2 * inter,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));

            launch_swiglu_softcap_bf16(
                d_moe_gu + (int64_t)off * (2 * inter),
                d_moe_gammas + off,
                d_moe_act_bf16 + (int64_t)off * inter,
                len, inter, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, ms);

            if (lw.is_mxfp8) {
                launch_dequant_mxfp8_matrix(lw.w2_weight, lw.w2_scale, e, w2_buf, D, inter, ms);
            } else {
                launch_dequant_nvfp4_matrix(lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom, e, w2_buf, D, inter, ms);
            }
            CHECK_HIPBLAS(hipblasGemmEx(
                mb, HIPBLAS_OP_T, HIPBLAS_OP_N,
                D, len, inter, &alpha,
                w2_buf, HIP_R_16BF, inter,
                d_moe_act_bf16 + (int64_t)off * inter, HIP_R_16BF, inter,
                &beta,
                d_moe_y_exp + (int64_t)off * D, HIP_R_16BF, D,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
        }

        for (int s = 0; s < used_streams; ++s) {
            CHECK_HIP(hipEventRecord(moe_join_ev[s], moe_streams[s]));
            CHECK_HIP(hipStreamWaitEvent(stream, moe_join_ev[s], 0));
        }

    // Clean up dead K128 fallback inside run_moe_grouped_smallm
        CHECK_HIP(hipMemsetAsync(d_moe_out_fp32, 0, (size_t)T * D * sizeof(float), stream));
        launch_scatter_add_bf16_to_fp32(d_moe_y_exp, d_moe_idx, d_moe_out_fp32, TK, D, stream);
        launch_fp32_to_bf16(d_moe_out_fp32, out, T * D, stream);
    }

    void run_moe_grouped_prefill(
        const LayerWeightsRocm& lw, const __hip_bfloat16* x, __hip_bfloat16* out,
        int T, const InklingConfig& cfg,
        const __hip_bfloat16* sconv_w = nullptr, __hip_bfloat16* sconv_state_pool = nullptr,
        const int32_t* d_slot_ids_arg = nullptr,
        const __hip_bfloat16* add_a = nullptr, const __hip_bfloat16* add_b = nullptr)
    {
        int E = cfg.n_routed_experts;
        int K = cfg.num_experts_per_tok;
        int D = cfg.hidden_size;
        int inter = cfg.intermediate_size;
        int TK = T * K;
        int max_tiles = TK / 64 + E;

        if (rocm_is_gfx950() && (D & 127) == 0 && (inter & 127) == 0 && d_moe_x_fp8 && d_moe_inv_idx) {
            int mt = (!lw.is_mxfp8 && T >= 1024) ? 128 : ((!lw.is_mxfp8 && T <= 128) ? 16 : ((!lw.is_mxfp8 && T <= 256) ? 32 : 64));
            int mt_max = std::min(TK, TK / mt + E);
            launch_moe_build_tiles_gpu(
                d_topk_ids, d_topk_weights, d_moe_idx, d_moe_gammas,
                d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles,
                T, K, E, mt, stream, d_moe_inv_idx);
            launch_gather_bf16_to_fp8_128(x, d_moe_idx, d_moe_x_fp8, d_moe_x_sc, TK, D, stream);
            if (lw.is_mxfp8) {
                launch_moe_mxfp8_grouped_fp8_mfma(
                    d_moe_x_fp8, d_moe_x_sc, d_moe_gammas,
                    d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles, mt_max,
                    lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                    d_moe_act_bf16, d_moe_act_fp8, d_moe_act_sc, d_moe_y_exp,
                    TK, D, inter, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            } else {
                launch_moe_nvfp4_grouped_fp8_mfma(
                    d_moe_x_fp8, d_moe_x_sc, d_moe_gammas,
                    d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles, mt_max,
                    lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                    lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                    d_moe_act_bf16, d_moe_act_fp8, d_moe_act_sc, d_moe_y_exp,
                    TK, D, inter, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream, mt);
            }
            launch_moe_reduce_topk_bf16(d_moe_y_exp, d_moe_inv_idx, out, T, D, K, stream,
                                        sconv_w, sconv_state_pool, d_slot_ids_arg, add_a, add_b);
            return;
        }

    // Clean up dead K128 fallback inside run_moe_grouped_smallm
        CHECK_HIP(hipMemsetAsync(d_moe_out_fp32, 0, (size_t)T * D * sizeof(float), stream));
        launch_moe_build_tiles_gpu(
            d_topk_ids, d_topk_weights, d_moe_idx, d_moe_gammas,
            d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles,
            T, K, E, 64, stream);
        launch_gather_bf16(x, d_moe_idx, d_moe_x_gather, TK, D, stream);
        if (lw.is_mxfp8) {
            launch_moe_mxfp8_grouped_mfma(
                d_moe_x_gather, d_moe_idx, d_moe_gammas,
                d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles, max_tiles,
                lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                d_moe_act_bf16, d_moe_out_fp32, D, inter,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else {
            launch_moe_nvfp4_grouped_mfma(
                d_moe_x_gather, d_moe_idx, d_moe_gammas,
                d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles, max_tiles,
                lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                d_moe_act_bf16, d_moe_out_fp32, D, inter,
                cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        }
        launch_fp32_to_bf16(d_moe_out_fp32, out, T * D, stream);
    }

    void run_moe_direct_mfma(
        const LayerWeightsRocm& lw, const __hip_bfloat16* x, __hip_bfloat16* out,
        int T, const InklingConfig& cfg,
        const __hip_bfloat16* sconv_w = nullptr, __hip_bfloat16* sconv_state_pool = nullptr,
        const int32_t* d_slot_ids_arg = nullptr,
        const __hip_bfloat16* add_a = nullptr, const __hip_bfloat16* add_b = nullptr,
        const uint8_t* x_fp8_pre = nullptr)
    {
        int E = cfg.n_routed_experts;
        int K = cfg.num_experts_per_tok;
        int D = cfg.hidden_size;
        int inter = cfg.intermediate_size;
        int TK = T * K;
        int mt_max = std::min(TK, TK / 16 + E);

        if (lw.w13_k128 && lw.w2_k128 && d_act_fp8 && d_moe_act_fp8 &&
            T >= 2 && (D & 127) == 0 && (inter & 127) == 0) {
            const uint8_t* x_fp8 = x_fp8_pre;
            if (!x_fp8) {
                launch_inkling_cast_bf16_to_fp8_unit(x, d_act_fp8, (size_t)T * D, stream);
                x_fp8 = d_act_fp8;
            }
            launch_inkling_moe_nvfp4_fp8_k128_mfma(
                x_fp8, d_moe_idx, d_moe_gammas,
                d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles, mt_max,
                lw.w13_k128, lw.s13_k128, lw.w13_amax, lw.w13_denom,
                lw.w2_k128, lw.s2_k128, lw.w2_amax, lw.w2_denom,
                d_moe_act_fp8, d_moe_y_exp,
                D, inter, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else if (lw.has_moe_nvfp4_swz) {
            launch_inkling_moe_nvfp4_direct_mfma(
                x, d_moe_idx, d_moe_gammas,
                d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles, mt_max,
                lw.w13_swz, lw.w13_sc_swz, lw.w13_amax, lw.w13_denom,
                lw.w2_swz, lw.w2_sc_swz, lw.w2_amax, lw.w2_denom,
                d_moe_act_bf16, d_moe_y_exp,
                D, inter, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        } else {
            launch_inkling_moe_mxfp8_direct_mfma(
                x, d_moe_idx, d_moe_gammas,
                d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len, d_moe_num_tiles, mt_max,
                lw.w13_swz, lw.w13_sc_swz,
                lw.w2_swz, lw.w2_sc_swz,
                d_moe_act_bf16, d_moe_y_exp,
                D, inter, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
        }
        launch_moe_reduce_topk_bf16(d_moe_y_exp, d_moe_inv_idx, out, T, D, K, stream,
                                    sconv_w, sconv_state_pool, d_slot_ids_arg, add_a, add_b);
    }

    void forward_single(
        const InklingConfig& cfg, int max_batch_tokens, int max_blocks_per_seq,
        int moe_group_thresh, bool profile_stages,
        const int32_t* h_tokens, int T, int start_pos, int slot_id, bool compute_all_logits,
        const int32_t* d_pos_override = nullptr, bool skip_h2d_tokens = false)
    {
        if (T > max_batch_tokens) throw std::runtime_error("T exceeds max_batch_tokens");
        if (!skip_h2d_tokens) {
            CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        }

        int D = cfg.hidden_size;
        int stack_stride = max_batch_tokens * D;
        int q_dim = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        int r_dim = cfg.num_attention_heads * cfg.d_rel;
        int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;

        hipEvent_t ev0 = nullptr, ev1 = nullptr;
        if (profile_stages) {
            CHECK_HIP(hipEventCreate(&ev0));
            CHECK_HIP(hipEventCreate(&ev1));
        }
        auto mark_start = [&]() { if (profile_stages) (void)hipEventRecord(ev0, stream); };
        auto mark_end = [&](double& acc) {
            if (profile_stages) {
                (void)hipEventRecord(ev1, stream);
                (void)hipEventSynchronize(ev1);
                float ms = 0.0f;
                (void)hipEventElapsedTime(&ms, ev0, ev1);
                acc += ms;
            }
        };

        launch_embed_norm(d_tokens, embed_w, embed_norm_w, d_stack, T, D, cfg.rms_norm_eps, stream);

        int num_blocks = 0;
        int prelude_blocks = 0;
        bool have_prelude_dest = false;

        for (size_t v = 0; v < visits.size(); ++v) {
            int i = visits[v].first;
            int pass_idx = visits[v].second;
            bool looped = (pass_idx > 0);
            const auto& lw = layers[i];
            auto& vc = caches[v];

            const int n_core = cfg.loop_core_end - cfg.loop_core_start;
            const bool batch_messages = (n_core > 0 && T <= 512);
            if (i == cfg.loop_core_start && !looped) {
                prelude_blocks = num_blocks;
                CHECK_HIP(hipMemcpyAsync(
                    d_prelude_part, d_stack + (int64_t)num_blocks * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                have_prelude_dest = false;
            } else if (i == cfg.loop_core_start && looped) {
                CHECK_HIP(hipMemcpyAsync(
                    d_bank, d_stack + (int64_t)(prelude_blocks + 1) * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(
                    d_bank + stack_stride, d_stack + (int64_t)(prelude_blocks + 2) * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                num_blocks = prelude_blocks;
                CHECK_HIP(hipMemcpyAsync(
                    d_stack + (int64_t)num_blocks * stack_stride, d_prelude_part,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                if (batch_messages) {
                    launch_attn_res(
                        d_bank, 1, stack_stride,
                        d_bank + stack_stride, nullptr,
                        message_queries, 4 * n_core, nullptr, nullptr, d_messages,
                        T, D, cfg.rms_norm_eps, stream);
                }
                if (!have_prelude_dest) {
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride,
                        d_prelude_part, nullptr,
                        attn_queries[i - 1], 1, nullptr,
                        nullptr, d_prelude_dest,
                        T, D, cfg.rms_norm_eps, stream);
                    have_prelude_dest = true;
                }
            }

            __hip_bfloat16* partial = d_stack + (int64_t)num_blocks * stack_stride;

            if (dspark.loaded) {
                int aux_slot = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
                if (aux_slot >= 0) {
                    CHECK_HIP(hipMemcpyAsync(
                        d_aux_states + (int64_t)aux_slot * stack_stride, partial,
                        (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                }
            }

            mark_start();
            const __hip_bfloat16* q_in = nullptr;
            const __hip_bfloat16* k_in = nullptr;
            const __hip_bfloat16* v_in = nullptr;
            const float* layer_msg = (looped && batch_messages)
                ? (d_messages + (int64_t)(i - cfg.loop_core_start) * 4 * T * D)
                : d_messages;
            if (looped) {
                const float* mq = message_queries + (int64_t)(i - cfg.loop_core_start) * 4 * D;
                const __hip_bfloat16* nw_q = lw.attn_norm;
                const __hip_bfloat16* nw_k = lw.is_local ? lw.attn_norm : (lw.attn_norm + D);
                const __hip_bfloat16* nw_v = lw.is_local ? lw.attn_norm : (lw.attn_norm + 2 * D);
                if (!batch_messages) {
                    launch_attn_res(
                        d_bank, 1, stack_stride,
                        d_bank + stack_stride, nullptr,
                        mq, 4, nullptr, nullptr, d_messages, T, D, cfg.rms_norm_eps, stream);
                }

                const float* dest_q = nullptr;
                const float* dest_k = nullptr;
                const float* dest_v = nullptr;
                bool use_ctrl_3x = (rocm_is_wave64() && T <= 64 && T * 3 <= max_batch_tokens && cfg.loop_gate_rank == 64 && (D & 3) == 0);
                bool fused_qkv_pair = false;
                if (i == cfg.loop_core_start) {
                    dest_q = dest_k = dest_v = d_prelude_dest;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    fused_qkv_pair = (use_ctrl_3x && !lw.is_local);
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride,
                        partial, nullptr, attn_queries[i - 1], nq, nullptr,
                        nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream,
                        fused_qkv_pair ? layer_msg : nullptr,
                        fused_qkv_pair ? d_pair_buf : nullptr);
                    dest_q = d_fp32_mix;
                    dest_k = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)T * D);
                    dest_v = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)2 * T * D);
                }
                if (use_ctrl_3x) {
                    launch_ctrl_qkv_3x(
                        dest_q, dest_k, dest_v, layer_msg,
                        lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                        lw.ctrl_gain[0], lw.ctrl_gain[1], lw.ctrl_gain[2],
                        lw.ctrl_forget[0], lw.ctrl_forget[1], lw.ctrl_forget[2],
                        nw_q, nw_k, nw_v,
                        d_pair_buf, d_ctrl_h, d_ctrl_tmp, d_attn_in,
                        T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream, fused_qkv_pair, false);
                } else {
                    run_controller(lw, 0, dest_q, layer_msg + (int64_t)0 * T * D, nw_q, d_attn_in + (int64_t)0 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                    run_controller(lw, 1, dest_k, layer_msg + (int64_t)1 * T * D, nw_k, d_attn_in + (int64_t)1 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                    run_controller(lw, 2, dest_v, layer_msg + (int64_t)2 * T * D, nw_v, d_attn_in + (int64_t)2 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                }
                q_in = d_attn_in + (int64_t)0 * T * D;
                k_in = d_attn_in + (int64_t)1 * T * D;
                v_in = d_attn_in + (int64_t)2 * T * D;
            } else if (i == 0) {
                launch_rmsnorm(partial, lw.attn_norm, d_attn_in, T, D, cfg.rms_norm_eps, stream);
                q_in = k_in = v_in = d_attn_in;
            } else {
                int nq = lw.is_local ? 1 : 3;
                launch_attn_res(
                    d_stack, num_blocks, stack_stride,
                    partial, nullptr, attn_queries[i - 1], nq, lw.attn_norm,
                    d_attn_in, nullptr, T, D, cfg.rms_norm_eps, stream);
                q_in = d_attn_in;
                k_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)T * D);
                v_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)2 * T * D);
            }
            mark_end(prof_attn_res_ctrl_ms);

            bool fuse_qrgs_prep_rel = (rocm_is_wave64() && T <= 8 && cfg.head_dim == 128 && cfg.d_rel <= 64);
            bool fuse_local_kv = (fuse_qrgs_prep_rel && lw.is_local && (k_in == v_in || T == 1));
            mark_start();
            bool stacked_qrgskv = false;
            int qrgskv_dim = qrgs_dim + 2 * kv_dim;
            if (q_in == k_in && k_in == v_in && lw.w_qrgs_fp4 && lw.w_kv_fp4 && rocm_is_wave64() && T <= 4 && (D & 15) == 0) {
                launch_nvfp4_gemv_dual(
                    q_in,
                    lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, qrgs_dim,
                    lw.w_kv_fp4, lw.w_kv_fp4_sc, d_kv_out, 2 * kv_dim,
                    T, D, stream);
                if (!fuse_qrgs_prep_rel) {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
                }
                if (!fuse_local_kv) {
                    launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
                }
            } else if (k_in != v_in && lw.w_qrgs_fp4 && lw.wk_fp4 && lw.wv_fp4 && rocm_is_wave64() && T <= 4 && (D & 15) == 0) {
                launch_nvfp4_gemv_triple(
                    q_in, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, qrgs_dim,
                    k_in, lw.wk_fp4, lw.wk_fp4_sc, d_K, kv_dim,
                    v_in, lw.wv_fp4, lw.wv_fp4_sc, d_V, kv_dim,
                    T, D, stream);
                if (!fuse_qrgs_prep_rel) {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
                }
            } else if (q_in == k_in && k_in == v_in && !lw.w_qrgs_fp4 && use_gemv && rocm_is_wave64() && T == 1 && (D & 7) == 0) {
                launch_bf16_gemv_dual(
                    q_in,
                    lw.w_qrgs, d_qrgs, qrgs_dim,
                    lw.w_kv, d_kv_out, 2 * kv_dim,
                    1, D, stream);
                if (!fuse_qrgs_prep_rel) {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
                }
                if (!fuse_local_kv) {
                    launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
                }
            } else if (k_in != v_in && !lw.w_qrgs_fp4 && use_gemv && rocm_is_wave64() && T == 1 && (D & 7) == 0) {
                launch_bf16_gemv_triple(
                    q_in, lw.w_qrgs, d_qrgs, qrgs_dim,
                    k_in, lw.wk, d_K, kv_dim,
                    v_in, lw.wv, d_V, kv_dim,
                    1, D, stream);
                if (!fuse_qrgs_prep_rel) {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
                }
            } else if (q_in == k_in && k_in == v_in && fuse_local_kv) {
                stacked_qrgskv = true;
                linear_dense(q_in, lw.w_qrgs, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, T, qrgskv_dim, D);
            } else if (k_in != v_in && rocm_is_gfx950() && T >= 5 && T <= 32 && (D & 127) == 0) {
                launch_bf16_gemm_triple_mfma_gfx950(
                    q_in, lw.w_qrgs, d_qrgs, qrgs_dim,
                    k_in, lw.wk, d_K, kv_dim,
                    v_in, lw.wv, d_V, kv_dim,
                    T, D, stream);
                if (!fuse_qrgs_prep_rel) {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
                }
            } else {
                linear_dense(q_in, lw.w_qrgs, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, T, qrgs_dim, D);
                if (!fuse_qrgs_prep_rel) {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
                }
                if (k_in == v_in) {
                    linear_dense(k_in, lw.w_kv, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_kv_out, T, 2 * kv_dim, D);
                    if (!fuse_local_kv) {
                        launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
                    }
                } else {
                    linear_dense(k_in, lw.wk, lw.wk_fp4, lw.wk_fp4_sc, d_K, T, kv_dim, D);
                    linear_dense(v_in, lw.wv, lw.wv_fp4, lw.wv_fp4_sc, d_V, T, kv_dim, D);
                }
            }
            mark_end(prof_dense_proj_ms);

            mark_start();
            int64_t kv_slot_off = (int64_t)slot_id * vc.cap * kv_dim;
            __hip_bfloat16* slot_k_cache = vc.k_cache ? (vc.k_cache + kv_slot_off) : nullptr;
            __hip_bfloat16* slot_v_cache = vc.v_cache ? (vc.v_cache + kv_slot_off) : nullptr;
            int64_t sc_slot_off = (int64_t)slot_id * vc.cap * cfg.num_key_value_heads;
            uint8_t* slot_k_fp8 = (vc.k_cache_fp8 && lw.is_local) ? (vc.k_cache_fp8 + kv_slot_off) : vc.k_cache_fp8;
            uint8_t* slot_v_fp8 = (vc.v_cache_fp8 && lw.is_local) ? (vc.v_cache_fp8 + kv_slot_off) : vc.v_cache_fp8;
            float* slot_k_sc = (vc.k_scale_fp8 && lw.is_local) ? (vc.k_scale_fp8 + sc_slot_off) : vc.k_scale_fp8;
            float* slot_v_sc = (vc.v_scale_fp8 && lw.is_local) ? (vc.v_scale_fp8 + sc_slot_off) : vc.v_scale_fp8;
            const int32_t* slot_bt = (!lw.is_local) ? (d_block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;

            __hip_bfloat16* slot_k_cs = vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim;
            __hip_bfloat16* slot_v_cs = vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim;
            __hip_bfloat16* slot_attn_cs = vc.attn_conv_state + (int64_t)slot_id * 3 * D;
            __hip_bfloat16* slot_mlp_cs = vc.mlp_conv_state + (int64_t)slot_id * 3 * D;

            __hip_bfloat16* k_snap = save_conv_snaps ? (vc.k_conv_snap + (int64_t)slot_id * 8 * 3 * kv_dim) : nullptr;
            __hip_bfloat16* v_snap = save_conv_snaps ? (vc.v_conv_snap + (int64_t)slot_id * 8 * 3 * kv_dim) : nullptr;
            __hip_bfloat16* attn_snap = save_conv_snaps ? (vc.attn_conv_snap + (int64_t)slot_id * 8 * 3 * D) : nullptr;
            __hip_bfloat16* mlp_snap = save_conv_snaps ? (vc.mlp_conv_snap + (int64_t)slot_id * 8 * 3 * D) : nullptr;

            if (fuse_local_kv) {
                launch_qrgs_kv_local_prep_fused(
                    d_qrgs, lw.q_clip_scale, lw.rel_clip_scale, lw.rel_proj,
                    d_Q, d_gate, d_sinks, d_rel_logits,
                    stacked_qrgskv ? (d_qrgs + qrgs_dim) : ((k_in == v_in) ? d_kv_out : d_K),
                    (stacked_qrgskv || k_in == v_in) ? nullptr : d_V,
                    lw.k_sconv_w, slot_k_cs, lw.v_sconv_w, slot_v_cs,
                    slot_k_cache, slot_v_cache,
                    start_pos, d_pos_override, T, vc.cap,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.d_rel, cfg.rel_extent,
                    cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                    cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                    k_snap, v_snap, slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc,
                    stacked_qrgskv ? qrgskv_dim : 0, stacked_qrgskv ? qrgskv_dim : 0, true);
            } else if (!lw.is_local && fuse_qrgs_prep_rel && T == 1 && !k_snap && !v_snap && (D & 7) == 0 && max_batch_tokens >= 2) {
                launch_qrgs_kv_global_prep_fused(
                    k_in, lw.k_sconv_proj, v_in, lw.v_sconv_proj, d_dyn_w,
                    d_qrgs, lw.q_clip_scale, lw.rel_clip_scale, lw.rel_proj,
                    d_Q, d_gate, d_sinks, d_rel_logits,
                    d_K, d_V, lw.k_sconv_w, slot_k_cs, lw.v_sconv_w, slot_v_cs,
                    slot_k_cache, slot_v_cache,
                    start_pos, d_pos_override, vc.cap,
                    D, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.d_rel, cfg.rel_extent,
                    cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                    cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                    slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt, true);
            } else {
                if (lw.is_local) {
                    launch_sconv_static_kv(d_K, lw.k_sconv_w, slot_k_cs, d_K_conv,
                                           d_V, lw.v_sconv_w, slot_v_cs, d_V_conv,
                                           T, kv_dim, stream, k_snap, v_snap);
                } else {
                    int dyn_dim = cfg.num_key_value_heads * 4;
                    linear_bf16(k_in, lw.k_sconv_proj, d_dyn_w, T, dyn_dim, D);
                    launch_sconv_dynamic(d_K, lw.k_sconv_w, d_dyn_w, slot_k_cs, d_K_conv,
                                         T, cfg.num_key_value_heads, cfg.head_dim, stream, k_snap);
                    linear_bf16(v_in, lw.v_sconv_proj, d_dyn_w, T, dyn_dim, D);
                    launch_sconv_dynamic(d_V, lw.v_sconv_w, d_dyn_w, slot_v_cs, d_V_conv,
                                         T, cfg.num_key_value_heads, cfg.head_dim, stream, v_snap);
                }

                bool use_direct_bf16_kv = (rocm_is_wave64() && slot_k_fp8 != nullptr && start_pos == 0 && d_pos_override == nullptr && T >= 256 && cfg.head_dim == 128 && cfg.d_rel <= 64);
                if (fuse_qrgs_prep_rel) {
                    launch_qrgs_prep_rel_fused(
                        d_qrgs, lw.q_clip_scale, lw.rel_clip_scale, lw.rel_proj,
                        d_Q, d_gate, d_sinks, d_rel_logits,
                        start_pos, d_pos_override, T, lw.is_local,
                        cfg.num_attention_heads, cfg.d_rel, cfg.rel_extent,
                        cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                        cfg.log_scaling_n_floor, cfg.log_scaling_alpha, stream);
                    launch_attn_prep_kv_only(
                        d_K_conv, d_V_conv, slot_k_cache, slot_v_cache,
                        start_pos, d_pos_override, T, vc.cap, lw.is_local,
                        cfg.num_key_value_heads, cfg.head_dim,
                        cfg.qk_l2_clip_threshold, cfg.rms_norm_eps, stream,
                        slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt,
                        nullptr, nullptr, true);
                } else {
                    launch_attn_prep(
                        d_Q, d_K_conv, d_V_conv, d_R,
                        lw.q_clip_scale, lw.rel_clip_scale,
                        slot_k_cache, slot_v_cache,
                        start_pos, d_pos_override, T, vc.cap, lw.is_local,
                        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                        cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                        cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                        slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt,
                        use_direct_bf16_kv ? d_K : nullptr, use_direct_bf16_kv ? d_V : nullptr, true);

                    if (!run_lt_bf16_gemm(HIPBLAS_OP_N, HIPBLAS_OP_N,
                                          cfg.rel_extent, T * cfg.num_attention_heads, cfg.d_rel,
                                          lw.rel_proj, cfg.rel_extent,
                                          d_R, cfg.d_rel,
                                          d_rel_logits, cfg.rel_extent, false)) {
                        float alpha = 1.0f, beta = 0.0f;
                        CHECK_HIPBLAS(hipblasGemmEx(
                            hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                            cfg.rel_extent, T * cfg.num_attention_heads, cfg.d_rel,
                            &alpha,
                            lw.rel_proj, HIP_R_16BF, cfg.rel_extent,
                            d_R, HIP_R_16BF, cfg.d_rel,
                            &beta,
                            d_rel_logits, HIP_R_16BF, cfg.rel_extent,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                    }
                }
            }

            if (!fuse_local_kv && !fuse_qrgs_prep_rel && rocm_is_wave64() && slot_k_fp8 != nullptr && start_pos == 0 && d_pos_override == nullptr && T >= 256 && cfg.head_dim == 128 && cfg.d_rel <= 64) {
                launch_attention(
                    d_Q, d_K, d_V, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                    d_attn_split_scratch, 0, nullptr, T, T, lw.is_local, cfg.sliding_window_size,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                    nullptr, nullptr, nullptr, nullptr, nullptr);
            } else {
                launch_attention(
                    d_Q, slot_k_cache, slot_v_cache, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                    d_attn_split_scratch, start_pos, d_pos_override, T, vc.cap, lw.is_local, cfg.sliding_window_size,
                    cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                    slot_k_fp8, slot_v_fp8, slot_k_sc, slot_v_sc, slot_bt, true);
            }
            mark_end(prof_attn_sconv_ms);

            mark_start();
            bool fused_wo_sconv = (T == 1 && !attn_snap && rocm_is_wave64() &&
                                   ((lw.wo_fp4 && (q_dim & 15) == 0) || (!lw.wo_fp4 && use_gemv && (q_dim & 7) == 0)));
            if (fused_wo_sconv) {
                if (lw.wo_fp4) {
                    launch_nvfp4_gemv(d_attn_raw, lw.wo_fp4, lw.wo_fp4_sc, d_attn_out, 1, D, q_dim, stream, lw.attn_sconv_w, slot_attn_cs);
                } else {
                    launch_bf16_gemv(d_attn_raw, lw.wo, d_attn_out, 1, D, q_dim, stream, lw.attn_sconv_w, slot_attn_cs);
                }
            } else {
                linear_dense(d_attn_raw, lw.wo, lw.wo_fp4, lw.wo_fp4_sc, d_attn_proj, T, D, q_dim);
            }
            mark_end(prof_dense_proj_ms);

            mark_start();
            if (!fused_wo_sconv) {
                launch_sconv_static(d_attn_proj, lw.attn_sconv_w, slot_attn_cs, d_attn_out, T, D, stream, attn_snap);
            }
            mark_end(prof_attn_sconv_ms);

            mark_start();
            bool first = (i % cfg.n_layers_per_attn_res_block == 0);
            int mlp_n_stack = num_blocks + (first ? 1 : 0);
            const __hip_bfloat16* mlp_last = first ? d_attn_out : partial;
            const __hip_bfloat16* mlp_add = first ? nullptr : d_attn_out;

            const bool s_attn_res_fp8_ok = (rocm_is_wave64() && D <= 2560 && (D & 7) == 0 && mlp_n_stack >= 1 && mlp_n_stack <= 7);
            const bool s_ctrl_fp8_ok = (rocm_is_wave64() && cfg.loop_gate_rank == 64 && (D & 3) == 0);
            bool emit_s_mlp_fp8 = (T == 1 && rocm_is_gfx950() && lw.w13_k128 && lw.w2_k128 &&
                                   d_mlp_in_fp8 && d_moe_act_fp8 &&
                                   (D & 127) == 0 && (cfg.intermediate_size & 127) == 0 &&
                                   (looped ? s_ctrl_fp8_ok : s_attn_res_fp8_ok));
            if (looped) {
                const float* mlp_msg = layer_msg + (int64_t)3 * T * D;
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride,
                    mlp_last, mlp_add, mlp_queries[i], 1, nullptr,
                    nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream,
                    mlp_msg, d_pair_buf);
                run_controller(lw, 3, d_fp32_mix, mlp_msg, lw.mlp_norm, d_mlp_in, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, true,
                               emit_s_mlp_fp8 ? d_mlp_in_fp8 : nullptr);
            } else {
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride,
                    mlp_last, mlp_add, mlp_queries[i], 1, lw.mlp_norm,
                    d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream,
                    nullptr, nullptr, emit_s_mlp_fp8 ? d_mlp_in_fp8 : nullptr);
            }
            mark_end(prof_attn_res_ctrl_ms);

            mark_start();
            bool used_direct_moe_tiles = false;
            if (T == 1 && rocm_is_wave64() && cfg.n_routed_experts == 128 && cfg.num_experts_per_tok <= 16) {
                launch_inkling_router_b1(
                    d_mlp_in, lw.gate_weight, lw.gate_bias,
                    d_router_logits, d_topk_ids, d_topk_weights,
                    D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream, d_router_done);
            } else if (T >= 2 && T <= 128 && rocm_is_gfx950() && lw.gate_swz &&
                       (lw.has_moe_nvfp4_swz || lw.has_moe_mxfp8_swz) &&
                       cfg.n_routed_experts == 128 && cfg.num_experts_per_tok <= 16 && d_moe_inv_idx) {
                used_direct_moe_tiles = true;
                launch_inkling_router_mfma_topk_tiles(
                    d_mlp_in, lw.gate_swz, lw.gate_bias,
                    d_router_logits, d_topk_ids, d_topk_weights,
                    d_moe_idx, d_moe_gammas,
                    d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len,
                    d_moe_num_tiles, d_moe_inv_idx,
                    T, D, cfg.n_routed_experts, cfg.num_experts_per_tok, 16, cfg.route_scale, stream, d_router_done);
            } else if (T >= 16) {
                linear_bf16_to_fp32(d_mlp_in, lw.gate_weight, d_router_logits, T, cfg.n_routed_experts, D);
                launch_moe_router_topk_only(
                    d_router_logits, lw.gate_bias, d_topk_ids, d_topk_weights,
                    T, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
            } else {
                launch_moe_router(
                    d_mlp_in, lw.gate_weight, lw.gate_bias,
                    d_router_logits, d_topk_ids, d_topk_weights,
                    T, D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
            }
            mark_end(prof_router_ms);

            mark_start();
            bool fused_mlp_sconv = false;
            if (used_direct_moe_tiles) {
                run_moe_direct_mfma(lw, d_mlp_in, d_mlp_raw, T, cfg);
            } else if (T == 1 && rocm_is_gfx950() && (lw.has_moe_nvfp4_swz || lw.has_moe_mxfp8_swz) && cfg.num_experts_per_tok <= 8) {
                __hip_bfloat16* dst_out = d_mlp_raw;
                const __hip_bfloat16* sc_w = nullptr;
                __hip_bfloat16* sc_st = nullptr;
                const __hip_bfloat16* add_a = nullptr;
                const __hip_bfloat16* add_b = nullptr;
                if (!mlp_snap) {
                    fused_mlp_sconv = true;
                    dst_out = first ? (d_stack + (int64_t)(num_blocks + 1) * stack_stride) : partial;
                    sc_w = lw.mlp_sconv_w;
                    sc_st = slot_mlp_cs;
                    add_a = first ? d_attn_out : partial;
                    add_b = first ? nullptr : d_attn_out;
                }
                if (emit_s_mlp_fp8) {
                    launch_inkling_moe_mxfp4_b1_k128(
                        d_mlp_in_fp8, d_topk_ids, d_topk_weights,
                        lw.w13_k128, lw.s13_k128, lw.w13_amax, lw.w13_denom,
                        lw.w2_k128, lw.s2_k128, lw.w2_amax, lw.w2_denom,
                        d_moe_act_fp8, d_moe_y_exp, dst_out,
                        D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream,
                        sc_w, sc_st, add_a, add_b);
                } else if (lw.has_moe_nvfp4_swz) {
                    launch_inkling_moe_nvfp4_b1_swz(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_swz, lw.w13_sc_swz, lw.w13_amax, lw.w13_denom,
                        lw.w2_swz, lw.w2_sc_swz, lw.w2_amax, lw.w2_denom,
                        d_moe_act_bf16, dst_out, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream,
                        sc_w, sc_st, add_a, add_b);
                } else {
                    launch_inkling_moe_mxfp8_b1_swz(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_swz, lw.w13_sc_swz, lw.w2_swz, lw.w2_sc_swz,
                        d_moe_act_bf16, dst_out, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream,
                        sc_w, sc_st, add_a, add_b);
                }
            } else if (T >= 128 || (T >= 2 && rocm_is_gfx950() && !lw.is_mxfp8 && d_moe_x_fp8 && d_moe_inv_idx)) {
                if (rocm_is_gfx950()) {
                    run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, T, cfg);
                } else {
                    run_moe_prefill_hipblas(lw, d_mlp_in, d_mlp_raw, T, cfg);
                }
            } else if (T >= 2) {
                run_moe_grouped_smallm(lw, d_mlp_in, d_mlp_raw, T, cfg);
            } else if (T == 1 && rocm_is_gfx950() && lw.w13_k128 && lw.w2_k128 && d_act_fp8 && d_moe_act_fp8 &&
                       (D & 127) == 0 && (cfg.intermediate_size & 127) == 0) {
                launch_inkling_cast_bf16_to_fp8_unit(d_mlp_in, d_act_fp8, (size_t)D, stream);
                launch_inkling_moe_mxfp4_b1_k128(
                    d_act_fp8, d_topk_ids, d_topk_weights,
                    lw.w13_k128, lw.s13_k128, lw.w13_amax, lw.w13_denom,
                    lw.w2_k128, lw.s2_k128, lw.w2_amax, lw.w2_denom,
                    d_moe_act_fp8, d_moe_y_exp, d_mlp_raw,
                    D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            } else if (lw.is_mxfp8) {
                launch_moe_mxfp8(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                    d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            } else {
                if (T == 1 && !mlp_snap && cfg.num_experts_per_tok <= 16) {
                    fused_mlp_sconv = true;
                    __hip_bfloat16* dst_part = first ? (d_stack + (int64_t)(num_blocks + 1) * stack_stride) : partial;
                    const __hip_bfloat16* add_a = first ? d_attn_out : partial;
                    const __hip_bfloat16* add_b = first ? nullptr : d_attn_out;
                    launch_moe_nvfp4(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                        lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                        d_moe_act, dst_part, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream,
                        lw.mlp_sconv_w, slot_mlp_cs, add_a, add_b);
                } else {
                    launch_moe_nvfp4(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                        lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                        d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                }
            }
            mark_end(prof_moe_ms);

            mark_start();
            if (first) {
                num_blocks += 1;
                if (!fused_mlp_sconv) {
                    __hip_bfloat16* new_part = d_stack + (int64_t)num_blocks * stack_stride;
                    launch_sconv_static(d_mlp_raw, lw.mlp_sconv_w, slot_mlp_cs, new_part, T, D, stream, mlp_snap, d_attn_out, nullptr);
                }
            } else if (!fused_mlp_sconv) {
                launch_sconv_static(d_mlp_raw, lw.mlp_sconv_w, slot_mlp_cs, partial, T, D, stream, mlp_snap, partial, d_attn_out);
            }
            mark_end(prof_attn_sconv_ms);
        }

        mark_start();
        __hip_bfloat16* final_part = d_stack + (int64_t)num_blocks * stack_stride;
        launch_attn_res(
            d_stack, num_blocks, stack_stride,
            final_part, nullptr, output_query, 1, final_norm_w,
            d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);

        if (dspark.loaded) {
            CHECK_HIP(hipMemcpyAsync(
                d_aux_states + (int64_t)3 * stack_stride, d_mlp_in,
                (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
        }

        if (compute_all_logits) {
            linear_head(d_mlp_in, d_logits, T, cfg.unpadded_vocab_size, D);
        } else {
            const __hip_bfloat16* last_h = d_mlp_in + (int64_t)(T - 1) * D;
            linear_head(last_h, d_logits, 1, cfg.unpadded_vocab_size, D);
        }
        mark_end(prof_lm_head_ms);

        if (profile_stages) {
            prof_steps += 1;
            (void)hipEventDestroy(ev0);
            (void)hipEventDestroy(ev1);
        }
    }

    void forward_batched(
        const InklingConfig& cfg, int max_batch_tokens, int max_blocks_per_seq,
        int moe_group_thresh,
        const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
        int B, int L, bool save_snaps, bool skip_h2d_inputs = false, bool last_tok_only = false)
    {
        int T = B * L;
        if (T > max_batch_tokens) throw std::runtime_error("Batched T exceeds max_batch_tokens");
        if (!skip_h2d_inputs) {
            CHECK_HIP(hipMemcpyAsync(d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            CHECK_HIP(hipMemcpyAsync(d_slot_ids, h_slots, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            CHECK_HIP(hipMemcpyAsync(d_positions, h_positions, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        }

        int D = cfg.hidden_size;
        int stack_stride = max_batch_tokens * D;
        int q_dim = cfg.num_attention_heads * cfg.head_dim;
        int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        int r_dim = cfg.num_attention_heads * cfg.d_rel;
        int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;

        launch_embed_norm(d_tokens, embed_w, embed_norm_w, d_stack, T, D, cfg.rms_norm_eps, stream);

        int num_blocks = 0;
        int prelude_blocks = 0;
        bool have_prelude_dest = false;

        for (size_t v = 0; v < visits.size(); ++v) {
            int i = visits[v].first;
            int pass_idx = visits[v].second;
            bool looped = (pass_idx > 0);
            const auto& lw = layers[i];
            auto& vc = caches[v];

            const int n_core = cfg.loop_core_end - cfg.loop_core_start;
            const bool batch_messages = (n_core > 0 && T <= 512);
            if (i == cfg.loop_core_start && !looped) {
                prelude_blocks = num_blocks;
                CHECK_HIP(hipMemcpyAsync(
                    d_prelude_part, d_stack + (int64_t)num_blocks * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                have_prelude_dest = false;
            } else if (i == cfg.loop_core_start && looped) {
                CHECK_HIP(hipMemcpyAsync(
                    d_bank, d_stack + (int64_t)(prelude_blocks + 1) * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                CHECK_HIP(hipMemcpyAsync(
                    d_bank + stack_stride, d_stack + (int64_t)(prelude_blocks + 2) * stack_stride,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                num_blocks = prelude_blocks;
                CHECK_HIP(hipMemcpyAsync(
                    d_stack + (int64_t)num_blocks * stack_stride, d_prelude_part,
                    (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                if (batch_messages) {
                    launch_attn_res(
                        d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                        message_queries, 4 * n_core, nullptr, nullptr, d_messages,
                        T, D, cfg.rms_norm_eps, stream);
                }
                if (!have_prelude_dest) {
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride, d_prelude_part, nullptr,
                        attn_queries[i - 1], 1, nullptr, nullptr, d_prelude_dest,
                        T, D, cfg.rms_norm_eps, stream);
                    have_prelude_dest = true;
                }
            }

            __hip_bfloat16* partial = d_stack + (int64_t)num_blocks * stack_stride;

            if (dspark.loaded) {
                int aux_slot = (v == 5) ? 0 : (v == 23 ? 1 : (v == 41 ? 2 : -1));
                if (aux_slot >= 0) {
                    CHECK_HIP(hipMemcpyAsync(
                        d_aux_states + (int64_t)aux_slot * stack_stride, partial,
                        (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
                }
            }

            const __hip_bfloat16* q_in = nullptr;
            const __hip_bfloat16* k_in = nullptr;
            const __hip_bfloat16* v_in = nullptr;
            const uint8_t* q_in_fp8 = nullptr;
            const uint8_t* k_in_fp8 = nullptr;
            const uint8_t* v_in_fp8 = nullptr;
            bool emit_attn_fp8 = (rocm_is_gfx950() && T >= 8 && T <= 64 && d_attn_in_fp8 != nullptr && lw.w_qrgs_fp8 != nullptr);
            const float* layer_msg = (looped && batch_messages)
                ? (d_messages + (int64_t)(i - cfg.loop_core_start) * 4 * T * D)
                : d_messages;
            if (looped) {
                const float* mq = message_queries + (int64_t)(i - cfg.loop_core_start) * 4 * D;
                const __hip_bfloat16* nw_q = lw.attn_norm;
                const __hip_bfloat16* nw_k = lw.is_local ? lw.attn_norm : (lw.attn_norm + D);
                const __hip_bfloat16* nw_v = lw.is_local ? lw.attn_norm : (lw.attn_norm + 2 * D);
                if (!batch_messages) {
                    launch_attn_res(
                        d_bank, 1, stack_stride, d_bank + stack_stride, nullptr,
                        mq, 4, nullptr, nullptr, d_messages, T, D, cfg.rms_norm_eps, stream);
                }
                const float* dest_q = nullptr;
                const float* dest_k = nullptr;
                const float* dest_v = nullptr;
                bool use_ctrl_3x = (rocm_is_wave64() && T <= 64 && T * 3 <= max_batch_tokens && cfg.loop_gate_rank == 64 && (D & 3) == 0);
                bool fused_qkv_pair = false;
                if (i == cfg.loop_core_start) {
                    dest_q = dest_k = dest_v = d_prelude_dest;
                } else {
                    int nq = lw.is_local ? 1 : 3;
                    fused_qkv_pair = (use_ctrl_3x && !lw.is_local);
                    launch_attn_res(
                        d_stack, num_blocks, stack_stride, partial, nullptr,
                        attn_queries[i - 1], nq, nullptr, nullptr, d_fp32_mix,
                        T, D, cfg.rms_norm_eps, stream,
                        fused_qkv_pair ? layer_msg : nullptr,
                        fused_qkv_pair ? d_pair_buf : nullptr);
                    dest_q = d_fp32_mix;
                    dest_k = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)T * D);
                    dest_v = lw.is_local ? d_fp32_mix : (d_fp32_mix + (int64_t)2 * T * D);
                }
                if (use_ctrl_3x) {
                    launch_ctrl_qkv_3x(
                        dest_q, dest_k, dest_v, layer_msg,
                        lw.ctrl_down[0], lw.ctrl_down[1], lw.ctrl_down[2],
                        lw.ctrl_gain[0], lw.ctrl_gain[1], lw.ctrl_gain[2],
                        lw.ctrl_forget[0], lw.ctrl_forget[1], lw.ctrl_forget[2],
                        nw_q, nw_k, nw_v,
                        d_pair_buf, d_ctrl_h, d_ctrl_tmp, d_attn_in,
                        T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, stream, fused_qkv_pair, false,
                        emit_attn_fp8 ? d_attn_in_fp8 : nullptr);
                } else {
                    run_controller(lw, 0, dest_q, layer_msg + (int64_t)0 * T * D, nw_q, d_attn_in + (int64_t)0 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                    run_controller(lw, 1, dest_k, layer_msg + (int64_t)1 * T * D, nw_k, d_attn_in + (int64_t)1 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                    run_controller(lw, 2, dest_v, layer_msg + (int64_t)2 * T * D, nw_v, d_attn_in + (int64_t)2 * T * D, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps);
                }
                q_in = d_attn_in + (int64_t)0 * T * D;
                k_in = d_attn_in + (int64_t)1 * T * D;
                v_in = d_attn_in + (int64_t)2 * T * D;
                if (emit_attn_fp8 && use_ctrl_3x) {
                    q_in_fp8 = d_attn_in_fp8 + (int64_t)0 * T * D;
                    k_in_fp8 = d_attn_in_fp8 + (int64_t)1 * T * D;
                    v_in_fp8 = d_attn_in_fp8 + (int64_t)2 * T * D;
                }
            } else if (i == 0) {
                launch_rmsnorm(partial, lw.attn_norm, d_attn_in, T, D, cfg.rms_norm_eps, stream,
                               emit_attn_fp8 ? d_attn_in_fp8 : nullptr);
                q_in = k_in = v_in = d_attn_in;
                if (emit_attn_fp8) q_in_fp8 = k_in_fp8 = v_in_fp8 = d_attn_in_fp8;
            } else {
                int nq = lw.is_local ? 1 : 3;
                launch_attn_res(
                    d_stack, num_blocks, stack_stride, partial, nullptr,
                    attn_queries[i - 1], nq, lw.attn_norm, d_attn_in, nullptr,
                    T, D, cfg.rms_norm_eps, stream, nullptr, nullptr,
                    emit_attn_fp8 ? d_attn_in_fp8 : nullptr);
                q_in = d_attn_in;
                k_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)T * D);
                v_in = lw.is_local ? d_attn_in : (d_attn_in + (int64_t)2 * T * D);
                if (emit_attn_fp8 && rocm_is_wave64() && D <= 2560 && (D & 7) == 0 && num_blocks >= 1 && num_blocks <= 7) {
                    q_in_fp8 = d_attn_in_fp8;
                    k_in_fp8 = lw.is_local ? d_attn_in_fp8 : (d_attn_in_fp8 + (int64_t)T * D);
                    v_in_fp8 = lw.is_local ? d_attn_in_fp8 : (d_attn_in_fp8 + (int64_t)2 * T * D);
                }
            }

            bool fuse_b_qrgs = (rocm_is_wave64() && L == 1 && cfg.head_dim == 128 && cfg.d_rel <= 64);
            bool fuse_b_local_kv = (fuse_b_qrgs && lw.is_local && !save_snaps);
            int qrgskv_dim = qrgs_dim + 2 * kv_dim;
            bool stacked_b_qrgskv = (q_in == k_in && k_in == v_in && fuse_b_local_kv);
            int cur_qrgs_stride = 0;
            bool use_lt_fp8 = (rocm_is_gfx950() && T >= 8 && T <= 128 && d_act_fp8 != nullptr && lw.w_qrgs_fp8 != nullptr);
            if (stacked_b_qrgskv && use_lt_fp8 && lw.w_qrgskv_fp8) {
                const uint8_t* q8 = q_in_fp8;
                if (!q8) { launch_inkling_cast_bf16_to_fp8_unit(q_in, d_act_fp8, (size_t)T * D, stream); q8 = d_act_fp8; }
                if (run_lt_fp8_gemm(lw.qrgskv_pad, T, D, lw.w_qrgskv_fp8, lw.w_qrgskv_fp8_sc, q8, d_qrgs)) {
                    cur_qrgs_stride = lw.qrgskv_pad;
                } else {
                    linear_dense(q_in, lw.w_qrgs, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, T, qrgskv_dim, D);
                }
            } else if (stacked_b_qrgskv) {
                linear_dense(q_in, lw.w_qrgs, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, T, qrgskv_dim, D);
            } else if (use_lt_fp8 && fuse_b_qrgs) {
                const uint8_t* q8 = q_in_fp8;
                if (!q8) { launch_inkling_cast_bf16_to_fp8_unit(q_in, d_act_fp8, (size_t)T * D, stream); q8 = d_act_fp8; }
                if (run_lt_fp8_gemm(lw.qrgs_pad, T, D, lw.w_qrgs_fp8, lw.w_qrgs_fp8_sc, q8, d_qrgs)) {
                    cur_qrgs_stride = lw.qrgs_pad;
                } else {
                    linear_dense(q_in, lw.w_qrgs, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, T, qrgs_dim, D);
                }
                if (k_in == v_in) {
                    const uint8_t* k8 = k_in_fp8;
                    if (!k8) {
                        if (k_in == q_in) k8 = q8;
                        else { launch_inkling_cast_bf16_to_fp8_unit(k_in, d_act_fp8, (size_t)T * D, stream); k8 = d_act_fp8; }
                    }
                    if (!run_lt_fp8_gemm(2 * kv_dim, T, D, lw.w_kv_fp8, lw.w_kv_fp8_sc, k8, d_kv_out)) {
                        linear_dense(k_in, lw.w_kv, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_kv_out, T, 2 * kv_dim, D);
                    }
                    if (!fuse_b_local_kv) {
                        launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
                    }
                } else {
                    const uint8_t* k8 = k_in_fp8;
                    if (!k8) { launch_inkling_cast_bf16_to_fp8_unit(k_in, d_act_fp8, (size_t)T * D, stream); k8 = d_act_fp8; }
                    if (!run_lt_fp8_gemm(kv_dim, T, D, lw.wk_fp8, lw.wk_fp8_sc, k8, d_K)) {
                        linear_dense(k_in, lw.wk, lw.wk_fp4, lw.wk_fp4_sc, d_K, T, kv_dim, D);
                    }
                    const uint8_t* v8 = v_in_fp8;
                    if (!v8) { launch_inkling_cast_bf16_to_fp8_unit(v_in, d_act_fp8, (size_t)T * D, stream); v8 = d_act_fp8; }
                    if (!run_lt_fp8_gemm(kv_dim, T, D, lw.wv_fp8, lw.wv_fp8_sc, v8, d_V)) {
                        linear_dense(v_in, lw.wv, lw.wv_fp4, lw.wv_fp4_sc, d_V, T, kv_dim, D);
                    }
                }
            } else if (k_in != v_in && rocm_is_gfx950() && T >= 5 && T <= 32 && (D & 127) == 0) {
                launch_bf16_gemm_triple_mfma_gfx950(
                    q_in, lw.w_qrgs, d_qrgs, qrgs_dim,
                    k_in, lw.wk, d_K, kv_dim,
                    v_in, lw.wv, d_V, kv_dim,
                    T, D, stream);
                if (!fuse_b_qrgs) {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
                }
            } else {
                linear_dense(q_in, lw.w_qrgs, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, d_qrgs, T, qrgs_dim, D);
                if (!fuse_b_qrgs) {
                    launch_split_qrgs(d_qrgs, d_Q, d_R, d_gate, d_sinks, T, q_dim, r_dim, cfg.num_attention_heads, stream);
                }
                if (k_in == v_in) {
                    linear_dense(k_in, lw.w_kv, lw.w_kv_fp4, lw.w_kv_fp4_sc, d_kv_out, T, 2 * kv_dim, D);
                    if (!fuse_b_local_kv) {
                        launch_split_kv(d_kv_out, d_K, d_V, T, kv_dim, stream);
                    }
                } else {
                    linear_dense(k_in, lw.wk, lw.wk_fp4, lw.wk_fp4_sc, d_K, T, kv_dim, D);
                    linear_dense(v_in, lw.wv, lw.wv_fp4, lw.wv_fp4_sc, d_V, T, kv_dim, D);
                }
            }

            if (fuse_b_local_kv) {
                int eff_qrgs_stride = (cur_qrgs_stride > 0) ? cur_qrgs_stride : (stacked_b_qrgskv ? qrgskv_dim : 0);
                launch_qrgs_kv_local_prep_batched_fused(
                    d_qrgs, eff_qrgs_stride,
                    lw.q_clip_scale, lw.rel_clip_scale, lw.rel_proj,
                    d_Q, d_gate, d_sinks, d_rel_logits,
                    stacked_b_qrgskv ? (d_qrgs + qrgs_dim) : ((k_in == v_in) ? d_kv_out : d_K),
                    stacked_b_qrgskv ? eff_qrgs_stride : 0,
                    (stacked_b_qrgskv || k_in == v_in) ? nullptr : d_V,
                    lw.k_sconv_w, vc.k_conv_state, lw.v_sconv_w, vc.v_conv_state,
                    vc.k_cache, vc.v_cache, d_slot_ids, d_positions,
                    B, vc.cap, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.d_rel, cfg.rel_extent,
                    cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.rms_norm_eps, stream,
                    vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8, true);
            } else {
                if (lw.is_local) {
                    launch_sconv_static_batch_verify(
                        d_K, lw.k_sconv_w, vc.k_conv_state, save_snaps ? vc.k_conv_snap : nullptr,
                        d_slot_ids, d_K_conv, B, L, kv_dim, stream);
                    launch_sconv_static_batch_verify(
                        d_V, lw.v_sconv_w, vc.v_conv_state, save_snaps ? vc.v_conv_snap : nullptr,
                        d_slot_ids, d_V_conv, B, L, kv_dim, stream);
                } else {
                    int dyn_dim = cfg.num_key_value_heads * 4;
                    linear_bf16(k_in, lw.k_sconv_proj, d_dyn_w, T, dyn_dim, D);
                    launch_sconv_dynamic_batch_verify(
                        d_K, lw.k_sconv_w, d_dyn_w, vc.k_conv_state, save_snaps ? vc.k_conv_snap : nullptr,
                        d_slot_ids, d_K_conv, B, L, cfg.num_key_value_heads, cfg.head_dim, stream);
                    linear_bf16(v_in, lw.v_sconv_proj, d_dyn_w, T, dyn_dim, D);
                    launch_sconv_dynamic_batch_verify(
                        d_V, lw.v_sconv_w, d_dyn_w, vc.v_conv_state, save_snaps ? vc.v_conv_snap : nullptr,
                        d_slot_ids, d_V_conv, B, L, cfg.num_key_value_heads, cfg.head_dim, stream);
                }

                if (fuse_b_qrgs) {
                    launch_qrgs_prep_rel_batched(
                        d_qrgs, lw.q_clip_scale, lw.rel_clip_scale, lw.rel_proj,
                        d_Q, d_gate, d_sinks, d_rel_logits,
                        d_positions, B, L, lw.is_local,
                        cfg.num_attention_heads, cfg.d_rel, cfg.rel_extent,
                        cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                        cfg.log_scaling_n_floor, cfg.log_scaling_alpha, stream, cur_qrgs_stride);
                    launch_attn_prep_batched(
                        nullptr, d_K_conv, d_V_conv, nullptr,
                        lw.q_clip_scale, lw.rel_clip_scale,
                        vc.k_cache, vc.v_cache, d_slot_ids, d_positions,
                        B, L, vc.cap, lw.is_local,
                        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                        cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                        cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                        vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                        d_block_tables, max_blocks_per_seq, true);
                } else {
                    launch_attn_prep_batched(
                        d_Q, d_K_conv, d_V_conv, d_R,
                        lw.q_clip_scale, lw.rel_clip_scale,
                        vc.k_cache, vc.v_cache, d_slot_ids, d_positions,
                        B, L, vc.cap, lw.is_local,
                        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.d_rel,
                        cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold,
                        cfg.log_scaling_n_floor, cfg.log_scaling_alpha, cfg.rms_norm_eps, stream,
                        vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                        d_block_tables, max_blocks_per_seq, true);

                    if (!run_lt_bf16_gemm(HIPBLAS_OP_N, HIPBLAS_OP_N,
                                          cfg.rel_extent, T * cfg.num_attention_heads, cfg.d_rel,
                                          lw.rel_proj, cfg.rel_extent,
                                          d_R, cfg.d_rel,
                                          d_rel_logits, cfg.rel_extent, false)) {
                        float alpha = 1.0f, beta = 0.0f;
                        CHECK_HIPBLAS(hipblasGemmEx(
                            hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                            cfg.rel_extent, T * cfg.num_attention_heads, cfg.d_rel,
                            &alpha,
                            lw.rel_proj, HIP_R_16BF, cfg.rel_extent,
                            d_R, HIP_R_16BF, cfg.d_rel,
                            &beta,
                            d_rel_logits, HIP_R_16BF, cfg.rel_extent,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
                    }
                }
            }

            bool emit_attn_raw_fp8 = (rocm_is_gfx950() && rocm_is_wave64() && L == 1 && T >= 8 && T <= 128 &&
                                      cfg.head_dim == 128 && cfg.num_attention_heads == 3 * cfg.num_key_value_heads &&
                                      lw.wo_fp8 && d_attn_raw_fp8 && d_attn_split_scratch != nullptr);
            launch_attention_batched(
                d_Q, vc.k_cache, vc.v_cache, d_rel_logits, d_gate, d_sinks, d_attn_raw,
                d_slot_ids, d_positions, B, L, vc.cap, lw.is_local, cfg.sliding_window_size,
                cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent, stream,
                vc.k_cache_fp8, vc.v_cache_fp8, vc.k_scale_fp8, vc.v_scale_fp8,
                d_block_tables, max_blocks_per_seq, d_attn_split_scratch, true,
                emit_attn_raw_fp8 ? d_attn_raw_fp8 : nullptr);

            if (rocm_is_gfx950() && T >= 8 && T <= 128 && lw.wo_fp8 && d_act_fp8) {
                const uint8_t* wo_x8 = emit_attn_raw_fp8 ? d_attn_raw_fp8 : d_act_fp8;
                if (!emit_attn_raw_fp8) launch_inkling_cast_bf16_to_fp8_unit(d_attn_raw, d_act_fp8, (size_t)T * q_dim, stream);
                if (!run_lt_fp8_gemm(D, T, q_dim, lw.wo_fp8, lw.wo_fp8_sc, wo_x8, d_attn_proj)) {
                    linear_dense(d_attn_raw, lw.wo, lw.wo_fp4, lw.wo_fp4_sc, d_attn_proj, T, D, q_dim);
                }
            } else {
                linear_dense(d_attn_raw, lw.wo, lw.wo_fp4, lw.wo_fp4_sc, d_attn_proj, T, D, q_dim);
            }
            launch_sconv_static_batch_verify(
                d_attn_proj, lw.attn_sconv_w, vc.attn_conv_state, save_snaps ? vc.attn_conv_snap : nullptr,
                d_slot_ids, d_attn_out, B, L, D, stream);

            bool first = (i % cfg.n_layers_per_attn_res_block == 0);
            int mlp_n_stack = num_blocks + (first ? 1 : 0);
            const __hip_bfloat16* mlp_last = first ? d_attn_out : partial;
            const __hip_bfloat16* mlp_add = first ? nullptr : d_attn_out;
            const bool b_ctrl_fp8_ok = (rocm_is_wave64() && cfg.loop_gate_rank == 64 && (D & 3) == 0);
            const bool b_attn_res_fp8_ok = (rocm_is_wave64() && D <= 2560 && (D & 7) == 0 && mlp_n_stack >= 1 && mlp_n_stack <= 7);
            bool emit_mlp_fp8 = (rocm_is_gfx950() && T >= 1 && T <= 64 && lw.w13_k128 != nullptr && d_mlp_in_fp8 != nullptr &&
                                 (looped ? b_ctrl_fp8_ok : b_attn_res_fp8_ok));
            const uint8_t* mlp_in_fp8 = nullptr;
            if (looped) {
                const float* mlp_msg = layer_msg + (int64_t)3 * T * D;
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                    mlp_queries[i], 1, nullptr, nullptr, d_fp32_mix, T, D, cfg.rms_norm_eps, stream,
                    mlp_msg, d_pair_buf);
                run_controller(lw, 3, d_fp32_mix, mlp_msg, lw.mlp_norm, d_mlp_in, T, D, cfg.loop_gate_rank, cfg.rms_norm_eps, true,
                               emit_mlp_fp8 ? d_mlp_in_fp8 : nullptr);
                if (emit_mlp_fp8) mlp_in_fp8 = d_mlp_in_fp8;
            } else {
                launch_attn_res(
                    d_stack, mlp_n_stack, stack_stride, mlp_last, mlp_add,
                    mlp_queries[i], 1, lw.mlp_norm, d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream,
                    nullptr, nullptr, emit_mlp_fp8 ? d_mlp_in_fp8 : nullptr);
                if (emit_mlp_fp8) mlp_in_fp8 = d_mlp_in_fp8;
            }

            bool used_b_direct_moe_tiles = false;
            if (T == 1 && rocm_is_wave64() && cfg.n_routed_experts == 128 && cfg.num_experts_per_tok <= 16) {
                launch_inkling_router_b1(
                    d_mlp_in, lw.gate_weight, lw.gate_bias,
                    d_router_logits, d_topk_ids, d_topk_weights,
                    D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream, d_router_done);
            } else if (T >= 2 && T <= 128 && rocm_is_gfx950() && lw.gate_swz &&
                       (lw.has_moe_nvfp4_swz || lw.has_moe_mxfp8_swz) &&
                       cfg.n_routed_experts == 128 && cfg.num_experts_per_tok <= 16 && d_moe_inv_idx) {
                used_b_direct_moe_tiles = true;
                launch_inkling_router_mfma_topk_tiles(
                    d_mlp_in, lw.gate_swz, lw.gate_bias,
                    d_router_logits, d_topk_ids, d_topk_weights,
                    d_moe_idx, d_moe_gammas,
                    d_moe_tile_exp, d_moe_tile_off, d_moe_tile_len,
                    d_moe_num_tiles, d_moe_inv_idx,
                    T, D, cfg.n_routed_experts, cfg.num_experts_per_tok, 16, cfg.route_scale, stream, d_router_done);
            } else if (T >= 16) {
                linear_bf16_to_fp32(d_mlp_in, lw.gate_weight, d_router_logits, T, cfg.n_routed_experts, D);
                launch_moe_router_topk_only(
                    d_router_logits, lw.gate_bias, d_topk_ids, d_topk_weights,
                    T, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
            } else {
                launch_moe_router(
                    d_mlp_in, lw.gate_weight, lw.gate_bias,
                    d_router_logits, d_topk_ids, d_topk_weights,
                    T, D, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, stream);
            }

            bool fused_b_mlp_sconv = false;
            if (used_b_direct_moe_tiles) {
                if (L == 1 && !save_snaps) {
                    fused_b_mlp_sconv = true;
                    __hip_bfloat16* dst_part = first ? (d_stack + (int64_t)(num_blocks + 1) * stack_stride) : partial;
                    const __hip_bfloat16* add_a = first ? d_attn_out : partial;
                    const __hip_bfloat16* add_b = first ? nullptr : d_attn_out;
                    run_moe_direct_mfma(lw, d_mlp_in, dst_part, T, cfg,
                                        lw.mlp_sconv_w, vc.mlp_conv_state, d_slot_ids, add_a, add_b, mlp_in_fp8);
                } else {
                    run_moe_direct_mfma(lw, d_mlp_in, d_mlp_raw, T, cfg, nullptr, nullptr, nullptr, nullptr, nullptr, mlp_in_fp8);
                }
            } else if (T == 1 && rocm_is_gfx950() && (lw.has_moe_nvfp4_swz || lw.has_moe_mxfp8_swz) && cfg.num_experts_per_tok <= 8) {
                if (mlp_in_fp8 && lw.w13_k128 && lw.w2_k128 && d_moe_act_fp8 && (D & 127) == 0 && (cfg.intermediate_size & 127) == 0) {
                    launch_inkling_moe_mxfp4_b1_k128(
                        mlp_in_fp8, d_topk_ids, d_topk_weights,
                        lw.w13_k128, lw.s13_k128, lw.w13_amax, lw.w13_denom,
                        lw.w2_k128, lw.s2_k128, lw.w2_amax, lw.w2_denom,
                        d_moe_act_fp8, d_moe_y_exp, d_mlp_raw,
                        D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                } else if (lw.has_moe_nvfp4_swz) {
                    launch_inkling_moe_nvfp4_b1_swz(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_swz, lw.w13_sc_swz, lw.w13_amax, lw.w13_denom,
                        lw.w2_swz, lw.w2_sc_swz, lw.w2_amax, lw.w2_denom,
                        d_moe_act_bf16, d_mlp_raw, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                } else {
                    launch_inkling_moe_mxfp8_b1_swz(
                        d_mlp_in, d_topk_ids, d_topk_weights,
                        lw.w13_swz, lw.w13_sc_swz, lw.w2_swz, lw.w2_sc_swz,
                        d_moe_act_bf16, d_mlp_raw, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                        cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
                }
            } else if (T >= 128 || (T >= 2 && rocm_is_gfx950() && !lw.is_mxfp8 && d_moe_x_fp8 && d_moe_inv_idx)) {
                if (rocm_is_gfx950()) {
                    if (L == 1 && !save_snaps && (D & 127) == 0 && (cfg.intermediate_size & 127) == 0 && d_moe_x_fp8 && d_moe_inv_idx) {
                        fused_b_mlp_sconv = true;
                        __hip_bfloat16* dst_part = first ? (d_stack + (int64_t)(num_blocks + 1) * stack_stride) : partial;
                        const __hip_bfloat16* add_a = first ? d_attn_out : partial;
                        const __hip_bfloat16* add_b = first ? nullptr : d_attn_out;
                        run_moe_grouped_prefill(lw, d_mlp_in, dst_part, T, cfg,
                                                lw.mlp_sconv_w, vc.mlp_conv_state, d_slot_ids, add_a, add_b);
                    } else {
                        run_moe_grouped_prefill(lw, d_mlp_in, d_mlp_raw, T, cfg);
                    }
                } else {
                    run_moe_prefill_hipblas(lw, d_mlp_in, d_mlp_raw, T, cfg);
                }
            } else if (T >= 2) {
                run_moe_grouped_smallm(lw, d_mlp_in, d_mlp_raw, T, cfg);
            } else if (T == 1 && rocm_is_gfx950() && lw.w13_k128 && lw.w2_k128 && d_act_fp8 && d_moe_act_fp8 &&
                       (D & 127) == 0 && (cfg.intermediate_size & 127) == 0) {
                launch_inkling_cast_bf16_to_fp8_unit(d_mlp_in, d_act_fp8, (size_t)D, stream);
                launch_inkling_moe_mxfp4_b1_k128(
                    d_act_fp8, d_topk_ids, d_topk_weights,
                    lw.w13_k128, lw.s13_k128, lw.w13_amax, lw.w13_denom,
                    lw.w2_k128, lw.s2_k128, lw.w2_amax, lw.w2_denom,
                    d_moe_act_fp8, d_moe_y_exp, d_mlp_raw,
                    D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            } else if (lw.is_mxfp8) {
                launch_moe_mxfp8(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w2_weight, lw.w2_scale,
                    d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            } else {
                launch_moe_nvfp4(
                    d_mlp_in, d_topk_ids, d_topk_weights,
                    lw.w13_weight, lw.w13_scale, lw.w13_amax, lw.w13_denom,
                    lw.w2_weight, lw.w2_scale, lw.w2_amax, lw.w2_denom,
                    d_moe_act, d_mlp_raw, T, D, cfg.intermediate_size, cfg.num_experts_per_tok,
                    cfg.mlp_gate_softcap, cfg.mlp_up_softcap, stream);
            }

            if (first) {
                num_blocks += 1;
                if (!fused_b_mlp_sconv) {
                    __hip_bfloat16* new_part = d_stack + (int64_t)num_blocks * stack_stride;
                    launch_sconv_static_batch_verify(
                        d_mlp_raw, lw.mlp_sconv_w, vc.mlp_conv_state, save_snaps ? vc.mlp_conv_snap : nullptr,
                        d_slot_ids, new_part, B, L, D, stream, d_attn_out, nullptr);
                }
            } else if (!fused_b_mlp_sconv) {
                launch_sconv_static_batch_verify(
                    d_mlp_raw, lw.mlp_sconv_w, vc.mlp_conv_state, save_snaps ? vc.mlp_conv_snap : nullptr,
                    d_slot_ids, partial, B, L, D, stream, partial, d_attn_out);
            }
        }

        __hip_bfloat16* final_part = d_stack + (int64_t)num_blocks * stack_stride;
        launch_attn_res(
            d_stack, num_blocks, stack_stride, final_part, nullptr,
            output_query, 1, final_norm_w, d_mlp_in, nullptr, T, D, cfg.rms_norm_eps, stream);

        if (dspark.loaded) {
            CHECK_HIP(hipMemcpyAsync(
                d_aux_states + (int64_t)3 * stack_stride, d_mlp_in,
                (size_t)T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, stream));
        }

        if (last_tok_only && L > 1) {
            std::vector<int32_t> last_idx(B);
            for (int b = 0; b < B; ++b) last_idx[b] = b * L + (L - 1);
            CHECK_HIP(hipMemcpyAsync(d_moe_idx, last_idx.data(), (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            launch_gather_bf16(d_mlp_in, d_moe_idx, d_attn_proj, B, D, stream);
            linear_head(d_attn_proj, d_logits, B, cfg.unpadded_vocab_size, D);
        } else {
            linear_head(d_mlp_in, d_logits, T, cfg.unpadded_vocab_size, D);
        }
    }
};

Inkling2Model::Inkling2Model() : impl_(std::make_unique<Impl>()) {}
Inkling2Model::~Inkling2Model() = default;

void Inkling2Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
    max_seq_len = max_seq;
    max_slots = clamp_max_slots(n_slots);
    max_batch_tokens = std::max(max_chunk, max_slots * 8);

    cfg = InklingConfig::load(model_dir + "/config.json");
    st.open_dir(model_dir);

    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    fprintf(stderr, "[warpgrid-rocm] Device: %s (%s, warpSize=%d, HBM=%.1f GiB)\n",
            prop.name, prop.gcnArchName, prop.warpSize,
            (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

    impl_->use_gemv = use_bf16_gemv;
    CHECK_HIP(hipStreamCreate(&impl_->stream));
    CHECK_HIPBLAS(hipblasCreate(&impl_->hipblas));
    CHECK_HIPBLAS(hipblasSetStream(impl_->hipblas, impl_->stream));
    if (hipblasLtCreate(&impl_->lt_handle) == HIPBLAS_STATUS_SUCCESS) {
        impl_->d_lt_workspace = impl_->alloc_gpu(Impl::kLtWorkspaceBytes);
    }
    CHECK_HIP(hipEventCreateWithFlags(&impl_->moe_fork_ev, hipEventDisableTiming));
    for (int s = 0; s < Impl::kMoeStreams; ++s) {
        CHECK_HIP(hipStreamCreateWithFlags(&impl_->moe_streams[s], hipStreamNonBlocking));
        CHECK_HIPBLAS(hipblasCreate(&impl_->moe_blas[s]));
        CHECK_HIPBLAS(hipblasSetStream(impl_->moe_blas[s], impl_->moe_streams[s]));
        CHECK_HIP(hipEventCreateWithFlags(&impl_->moe_join_ev[s], hipEventDisableTiming));
    }

    std::vector<uint8_t> scratch;
    scratch.reserve(256 * 1024 * 1024);

    int D = cfg.hidden_size;
    int q_dim = cfg.num_attention_heads * cfg.head_dim;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int r_dim = cfg.num_attention_heads * cfg.d_rel;
    int qrgs_dim = 2 * q_dim + r_dim + cfg.num_attention_heads;

    impl_->embed_w = (__hip_bfloat16*)st.load_to_gpu("model.llm.embed.weight", scratch);
    impl_->embed_norm_w = (__hip_bfloat16*)st.load_to_gpu("model.llm.embed_norm.weight", scratch);
    impl_->final_norm_w = (__hip_bfloat16*)st.load_to_gpu("model.llm.norm.weight", scratch);
    impl_->unembed_w = (__hip_bfloat16*)st.load_to_gpu("model.llm.unembed.weight", scratch);
    if (head_nvfp4 && (D & 15) == 0) {
        impl_->unembed_fp4 = (uint8_t*)impl_->alloc_gpu((size_t)cfg.unpadded_vocab_size * (D >> 1));
        impl_->unembed_fp4_sc = (uint8_t*)impl_->alloc_gpu((size_t)cfg.unpadded_vocab_size * (D >> 4));
        launch_quantize_bf16_to_nvfp4(impl_->unembed_w, impl_->unembed_fp4, impl_->unembed_fp4_sc,
                                      cfg.unpadded_vocab_size, D, impl_->stream);
        if (rocm_is_gfx950() && (D & 31) == 0) {
            size_t n_pairs = (size_t)((cfg.unpadded_vocab_size + 31) >> 5);
            impl_->unembed_fp4_swz = (uint8_t*)impl_->alloc_gpu(n_pairs * (size_t)(D >> 5) * 64 * sizeof(uint2));
            impl_->unembed_fp4_sc_swz = (uint8_t*)impl_->alloc_gpu(n_pairs * (size_t)(D >> 4) * 16 * sizeof(uint16_t));
            launch_inkling_swizzle_nvfp4_dense_mfma(
                impl_->unembed_fp4, impl_->unembed_fp4_sc,
                impl_->unembed_fp4_swz, impl_->unembed_fp4_sc_swz,
                cfg.unpadded_vocab_size, D, impl_->stream);
            impl_->unembed_w_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)cfg.unpadded_vocab_size * D);
            impl_->unembed_w_fp8_sc = (float*)impl_->alloc_gpu(sizeof(float));
            launch_inkling_quantize_bf16_to_fp8_pertensor(
                impl_->unembed_w, impl_->unembed_w_fp8, impl_->unembed_w_fp8_sc,
                cfg.unpadded_vocab_size, cfg.unpadded_vocab_size, D, impl_->stream);
        }
    }

    float inv_sqrt_d = 1.0f / std::sqrt((float)D);
    auto load_scaled_query = [&](const std::string& name) -> float* {
        std::vector<uint8_t> raw;
        st.load_to_host(name, raw);
        size_t n = raw.size() / sizeof(float);
        float* fp = reinterpret_cast<float*>(raw.data());
        for (size_t i = 0; i < n; ++i) fp[i] *= inv_sqrt_d;
        float* d_p = (float*)impl_->alloc_gpu(raw.size());
        CHECK_HIP(hipMemcpy(d_p, raw.data(), raw.size(), hipMemcpyHostToDevice));
        return d_p;
    };

    impl_->attn_queries.resize(cfg.num_hidden_layers - 1);
    for (int i = 0; i < cfg.num_hidden_layers - 1; ++i) {
        impl_->attn_queries[i] = load_scaled_query("model.llm.attn_res.attn_queries." + std::to_string(i));
    }
    impl_->mlp_queries.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        impl_->mlp_queries[i] = load_scaled_query("model.llm.attn_res.mlp_queries." + std::to_string(i));
    }
    impl_->output_query = load_scaled_query("model.llm.attn_res.output_query");

    {
        int n_core = cfg.loop_core_end - cfg.loop_core_start;
        std::vector<uint8_t> q_raw, kv_raw;
        st.load_to_host("model.llm.middle_cycle_cross_pass_queries", q_raw);
        st.load_to_host("model.llm.middle_cycle_cross_pass_kv_queries", kv_raw);
        const float* q_f = reinterpret_cast<const float*>(q_raw.data());
        const float* kv_f = reinterpret_cast<const float*>(kv_raw.data());
        std::vector<float> stacked((size_t)n_core * 4 * D);
        for (int c = 0; c < n_core; ++c) {
            const float* q_attn = q_f + (c * 2 + 0) * D;
            const float* q_mlp = q_f + (c * 2 + 1) * D;
            const float* q_k = kv_f + (c * 2 + 0) * D;
            const float* q_v = kv_f + (c * 2 + 1) * D;
            float* dst = stacked.data() + (size_t)c * 4 * D;
            for (int d = 0; d < D; ++d) {
                dst[0 * D + d] = q_attn[d] * inv_sqrt_d;
                dst[1 * D + d] = q_k[d] * inv_sqrt_d;
                dst[2 * D + d] = q_v[d] * inv_sqrt_d;
                dst[3 * D + d] = q_mlp[d] * inv_sqrt_d;
            }
        }
        impl_->message_queries = (float*)impl_->alloc_gpu(stacked.size() * sizeof(float));
        CHECK_HIP(hipMemcpy(impl_->message_queries, stacked.data(), stacked.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    impl_->layers.resize(cfg.num_hidden_layers);
    for (int i = 0; i < cfg.num_hidden_layers; ++i) {
        auto& lw = impl_->layers[i];
        std::string p = "model.llm.layers." + std::to_string(i) + ".";
        lw.is_local = cfg.is_local(i);
        lw.is_loop_core = cfg.is_loop_core(i);

        if (lw.is_local) {
            lw.attn_norm = (__hip_bfloat16*)st.load_to_gpu(p + "attn_norm.weight", scratch);
        } else {
            lw.attn_norm = (__hip_bfloat16*)impl_->alloc_gpu(3 * D * sizeof(__hip_bfloat16));
            const char* nnames[3] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
            for (int j = 0; j < 3; ++j) {
                std::vector<uint8_t> raw;
                st.load_to_host(p + nnames[j], raw);
                CHECK_HIP(hipMemcpy(lw.attn_norm + j * D, raw.data(), raw.size(), hipMemcpyHostToDevice));
            }
        }
        lw.mlp_norm = (__hip_bfloat16*)st.load_to_gpu(p + "mlp_norm.weight", scratch);

        lw.w_qrgs = (__hip_bfloat16*)impl_->alloc_gpu((size_t)(qrgs_dim + 2 * kv_dim) * D * sizeof(__hip_bfloat16));
        lw.wq = lw.w_qrgs;
        lw.wr = lw.w_qrgs + (int64_t)q_dim * D;
        lw.gate_attn = lw.w_qrgs + (int64_t)(q_dim + r_dim) * D;
        lw.sink_proj = lw.w_qrgs + (int64_t)(2 * q_dim + r_dim) * D;
        auto copy_tensor = [&](const std::string& name, __hip_bfloat16* dst) {
            std::vector<uint8_t> raw;
            st.load_to_host(name, raw);
            CHECK_HIP(hipMemcpy(dst, raw.data(), raw.size(), hipMemcpyHostToDevice));
        };
        copy_tensor(p + "attn.wq_du.weight", lw.wq);
        copy_tensor(p + "attn.wr_du.weight", lw.wr);
        copy_tensor(p + "attn.gate_attn.weight", lw.gate_attn);
        copy_tensor(p + "attn.attn_sink_proj.weight", lw.sink_proj);

        lw.w_kv = lw.w_qrgs + (int64_t)qrgs_dim * D;
        lw.wk = lw.w_kv;
        lw.wv = lw.w_kv + (int64_t)kv_dim * D;
        copy_tensor(p + "attn.wk_dv.weight", lw.wk);
        copy_tensor(p + "attn.wv_dv.weight", lw.wv);

        lw.wo = (__hip_bfloat16*)st.load_to_gpu(p + "attn.wo_ud.weight", scratch);
        if (dense_nvfp4 && (D & 15) == 0 && (q_dim & 15) == 0) {
            int qrgskv_dim = qrgs_dim + 2 * kv_dim;
            lw.w_qrgs_fp4 = (uint8_t*)impl_->alloc_gpu((size_t)qrgskv_dim * (D >> 1));
            lw.w_qrgs_fp4_sc = (uint8_t*)impl_->alloc_gpu((size_t)qrgskv_dim * (D >> 4));
            launch_quantize_bf16_to_nvfp4(lw.w_qrgs, lw.w_qrgs_fp4, lw.w_qrgs_fp4_sc, qrgskv_dim, D, impl_->stream);
            lw.w_kv_fp4 = lw.w_qrgs_fp4 + (size_t)qrgs_dim * (D >> 1);
            lw.w_kv_fp4_sc = lw.w_qrgs_fp4_sc + (size_t)qrgs_dim * (D >> 4);
            lw.wk_fp4 = lw.w_kv_fp4;
            lw.wk_fp4_sc = lw.w_kv_fp4_sc;
            lw.wv_fp4 = lw.w_kv_fp4 + (size_t)kv_dim * (D >> 1);
            lw.wv_fp4_sc = lw.w_kv_fp4_sc + (size_t)kv_dim * (D >> 4);
            lw.wo_fp4 = (uint8_t*)impl_->alloc_gpu((size_t)D * (q_dim >> 1));
            lw.wo_fp4_sc = (uint8_t*)impl_->alloc_gpu((size_t)D * (q_dim >> 4));
            launch_quantize_bf16_to_nvfp4(lw.wo, lw.wo_fp4, lw.wo_fp4_sc, D, q_dim, impl_->stream);
            if (rocm_is_gfx950() && (D & 15) == 0 && (q_dim & 15) == 0 && (kv_dim & 15) == 0) {
                auto quant_fp8 = [&](const __hip_bfloat16* w_bf16, int N_dim, int K_dim,
                                     uint8_t*& dst_fp8, float*& dst_sc, int* out_pad = nullptr) {
                    int N_pad = (N_dim + 15) & ~15;
                    dst_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)N_pad * K_dim);
                    dst_sc = (float*)impl_->alloc_gpu(sizeof(float));
                    launch_inkling_quantize_bf16_to_fp8_pertensor(w_bf16, dst_fp8, dst_sc, N_dim, N_pad, K_dim, impl_->stream);
                    if (out_pad) *out_pad = N_pad;
                };
                quant_fp8(lw.w_qrgs, qrgskv_dim, D, lw.w_qrgskv_fp8, lw.w_qrgskv_fp8_sc, &lw.qrgskv_pad);
                quant_fp8(lw.w_qrgs, qrgs_dim, D, lw.w_qrgs_fp8, lw.w_qrgs_fp8_sc, &lw.qrgs_pad);
                quant_fp8(lw.w_kv, 2 * kv_dim, D, lw.w_kv_fp8, lw.w_kv_fp8_sc);
                quant_fp8(lw.wk, kv_dim, D, lw.wk_fp8, lw.wk_fp8_sc);
                quant_fp8(lw.wv, kv_dim, D, lw.wv_fp8, lw.wv_fp8_sc);
                quant_fp8(lw.wo, D, q_dim, lw.wo_fp8, lw.wo_fp8_sc);
            }
        }
        lw.q_clip_scale = (__hip_bfloat16*)st.load_to_gpu(p + "attn.q_l2_clip.scale", scratch);
        lw.rel_clip_scale = (__hip_bfloat16*)st.load_to_gpu(p + "attn.rel_l2_clip.scale", scratch);
        lw.rel_proj = (__hip_bfloat16*)st.load_to_gpu(p + "attn.rel_logits_proj.proj", scratch);

        if (lw.is_local) {
            lw.k_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn.k_sconv.weight", scratch);
            lw.v_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn.v_sconv.weight", scratch);
        } else {
            lw.k_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn.k_sconv.static_w", scratch);
            lw.k_sconv_proj = (__hip_bfloat16*)st.load_to_gpu(p + "attn.k_sconv.weight_proj", scratch);
            lw.v_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn.v_sconv.static_w", scratch);
            lw.v_sconv_proj = (__hip_bfloat16*)st.load_to_gpu(p + "attn.v_sconv.weight_proj", scratch);
        }
        lw.attn_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "attn_sconv.weight", scratch);
        lw.mlp_sconv_w = (__hip_bfloat16*)st.load_to_gpu(p + "mlp_sconv.weight", scratch);

        if (lw.is_loop_core) {
            const char* snames[4] = {"attn", "k", "v", "mlp"};
            for (int s = 0; s < 4; ++s) {
                std::string cp = p + "controllers." + snames[s] + ".";
                lw.ctrl_down[s] = (__hip_bfloat16*)st.load_to_gpu(cp + "down_weight", scratch);
                lw.ctrl_gain[s] = (__hip_bfloat16*)st.load_to_gpu(cp + "gain_weight", scratch);
                lw.ctrl_forget[s] = (__hip_bfloat16*)st.load_to_gpu(cp + "forget_weight", scratch);
            }
        }

        lw.gate_weight = (__hip_bfloat16*)st.load_to_gpu(p + "mlp.gate.weight", scratch);
        lw.gate_bias = (float*)st.load_to_gpu(p + "mlp.gate.bias", scratch);
        lw.is_mxfp8 = (st.info(p + "mlp.experts.w13_weight").dtype == "F8_E4M3");
        lw.w13_weight = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w13_weight", scratch);
        lw.w13_scale = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w13_weight_scale", scratch);
        lw.w2_weight = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w2_weight", scratch);
        lw.w2_scale = (uint8_t*)st.load_to_gpu(p + "mlp.experts.w2_weight_scale", scratch);
        if (!lw.is_mxfp8) {
            lw.w13_amax = (float*)st.load_to_gpu(p + "mlp.experts.w13_weight_amax", scratch);
            lw.w13_denom = (float*)st.load_to_gpu(p + "mlp.experts.w13_weight_outer_scale_denominator", scratch);
            lw.w2_amax = (float*)st.load_to_gpu(p + "mlp.experts.w2_weight_amax", scratch);
            lw.w2_denom = (float*)st.load_to_gpu(p + "mlp.experts.w2_weight_outer_scale_denominator", scratch);
        }
    }

    // Pre-swizzle MoE expert weights & router gate on MI350X gfx950 when ample HBM is available
    {
        size_t free_before_swz = 0, total_before_swz = 0;
        CHECK_HIP(hipMemGetInfo(&free_before_swz, &total_before_swz));
        int E = cfg.n_routed_experts;
        int inter = cfg.intermediate_size;
        if (rocm_is_gfx950() && free_before_swz > (48ULL << 30) &&
            (E & 15) == 0 && (D & 31) == 0 && (inter & 31) == 0) {
            uint8_t* tmp_w13_fp4 = nullptr;
            uint8_t* tmp_sc13 = nullptr;
            uint8_t* tmp_w2_fp4 = nullptr;
            uint8_t* tmp_sc2 = nullptr;
            if (moe_nvfp4) {
                CHECK_HIP(hipMalloc(&tmp_w13_fp4, (size_t)E * (2 * inter) * (D >> 1)));
                CHECK_HIP(hipMalloc(&tmp_sc13, (size_t)E * (2 * inter) * (D >> 4)));
                CHECK_HIP(hipMalloc(&tmp_w2_fp4, (size_t)E * D * (inter >> 1)));
                CHECK_HIP(hipMalloc(&tmp_sc2, (size_t)E * D * (inter >> 4)));
            }
            for (int i = 0; i < cfg.num_hidden_layers; ++i) {
                auto& lw = impl_->layers[i];
                lw.gate_swz = (__hip_bfloat16*)impl_->alloc_gpu((size_t)E * D * sizeof(__hip_bfloat16));
                launch_inkling_swizzle_bf16_mfma(lw.gate_weight, lw.gate_swz, E, D, impl_->stream);

                if (!lw.is_mxfp8) {
                    lw.w13_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 5) * 64 * sizeof(uint2));
                    lw.w13_sc_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 4) * 16 * sizeof(uint16_t));
                    lw.w2_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 5) * 64 * sizeof(uint2));
                    lw.w2_sc_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 4) * 16 * sizeof(uint16_t));
                    launch_inkling_swizzle_nvfp4_w13_mfma(lw.w13_weight, lw.w13_scale, lw.w13_swz, lw.w13_sc_swz, E, inter, D, impl_->stream);
                    launch_inkling_swizzle_nvfp4_w2_mfma(lw.w2_weight, lw.w2_scale, lw.w2_swz, lw.w2_sc_swz, E, D, inter, impl_->stream);
                    lw.has_moe_nvfp4_swz = true;
                    if (moe_nvfp4 && (D & 127) == 0 && (inter & 127) == 0) {
                        lw.w13_k128 = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 7) * 128 * sizeof(uint4));
                        lw.s13_k128 = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 7) * 64 * sizeof(uint32_t));
                        lw.w2_k128  = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 7) * 128 * sizeof(uint4));
                        lw.s2_k128  = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 7) * 64 * sizeof(uint32_t));
                        launch_inkling_swizzle_nvfp4_w13_fp8_k128(lw.w13_weight, lw.w13_scale, lw.w13_k128, lw.s13_k128, E, inter, D, impl_->stream);
                        launch_inkling_swizzle_nvfp4_w2_fp8_k128(lw.w2_weight, lw.w2_scale, lw.w2_k128, lw.s2_k128, E, D, inter, impl_->stream);
                    }
                } else if (moe_nvfp4) {
                    lw.w13_amax = (float*)impl_->alloc_gpu((size_t)E * sizeof(float));
                    lw.w13_denom = (float*)impl_->alloc_gpu(sizeof(float));
                    lw.w2_amax = (float*)impl_->alloc_gpu((size_t)E * sizeof(float));
                    lw.w2_denom = (float*)impl_->alloc_gpu(sizeof(float));
                    launch_inkling_quantize_mxfp8_to_nvfp4(lw.w13_weight, lw.w13_scale, tmp_w13_fp4, tmp_sc13, lw.w13_amax, lw.w13_denom, E, 2 * inter, D, impl_->stream);
                    launch_inkling_quantize_mxfp8_to_nvfp4(lw.w2_weight, lw.w2_scale, tmp_w2_fp4, tmp_sc2, lw.w2_amax, lw.w2_denom, E, D, inter, impl_->stream);
                    lw.w13_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 5) * 64 * sizeof(uint2));
                    lw.w13_sc_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 4) * 16 * sizeof(uint16_t));
                    lw.w2_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 5) * 64 * sizeof(uint2));
                    lw.w2_sc_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 4) * 16 * sizeof(uint16_t));
                    launch_inkling_swizzle_nvfp4_w13_mfma(tmp_w13_fp4, tmp_sc13, lw.w13_swz, lw.w13_sc_swz, E, inter, D, impl_->stream);
                    launch_inkling_swizzle_nvfp4_w2_mfma(tmp_w2_fp4, tmp_sc2, lw.w2_swz, lw.w2_sc_swz, E, D, inter, impl_->stream);
                    lw.has_moe_nvfp4_swz = true;
                    if ((D & 127) == 0 && (inter & 127) == 0) {
                        lw.w13_k128 = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 7) * 128 * sizeof(uint4));
                        lw.s13_k128 = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 7) * 64 * sizeof(uint32_t));
                        lw.w2_k128  = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 7) * 128 * sizeof(uint4));
                        lw.s2_k128  = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 7) * 64 * sizeof(uint32_t));
                        launch_inkling_swizzle_nvfp4_w13_fp8_k128(tmp_w13_fp4, tmp_sc13, lw.w13_k128, lw.s13_k128, E, inter, D, impl_->stream);
                        launch_inkling_swizzle_nvfp4_w2_fp8_k128(tmp_w2_fp4, tmp_sc2, lw.w2_k128, lw.s2_k128, E, D, inter, impl_->stream);
                    }
                } else {
                    lw.w13_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 5) * 64 * sizeof(uint4));
                    lw.w13_sc_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (inter >> 4) * (D >> 5) * 16 * sizeof(uint16_t));
                    lw.w2_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 5) * 64 * sizeof(uint4));
                    lw.w2_sc_swz = (uint8_t*)impl_->alloc_gpu((size_t)E * (D >> 5) * (inter >> 5) * 16 * sizeof(uint16_t));
                    launch_inkling_swizzle_mxfp8_w13_mfma(lw.w13_weight, lw.w13_scale, lw.w13_swz, lw.w13_sc_swz, E, inter, D, impl_->stream);
                    launch_inkling_swizzle_mxfp8_w2_mfma(lw.w2_weight, lw.w2_scale, lw.w2_swz, lw.w2_sc_swz, E, D, inter, impl_->stream);
                    lw.has_moe_mxfp8_swz = true;
                }
            }
            CHECK_HIP(hipStreamSynchronize(impl_->stream));
            if (tmp_w13_fp4) CHECK_HIP(hipFree(tmp_w13_fp4));
            if (tmp_sc13) CHECK_HIP(hipFree(tmp_sc13));
            if (tmp_w2_fp4) CHECK_HIP(hipFree(tmp_w2_fp4));
            if (tmp_sc2) CHECK_HIP(hipFree(tmp_sc2));
        }
    }

    impl_->visits.clear();
    for (int i = 0; i < cfg.loop_core_start; ++i) impl_->visits.push_back({i, 0});
    for (int pass = 0; pass < cfg.loop_num_passes; ++pass) {
        for (int i = cfg.loop_core_start; i < cfg.loop_core_end; ++i) impl_->visits.push_back({i, pass});
    }
    for (int i = cfg.loop_core_end; i < cfg.num_hidden_layers; ++i) impl_->visits.push_back({i, 0});

    max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    int local_cap = cfg.sliding_window_size + max_batch_tokens + 7;
    size_t free_mem = 0, total_mem = 0;
    CHECK_HIP(hipMemGetInfo(&free_mem, &total_mem));
    int num_global_visits = 0;
    size_t per_snap_bytes = 0;
    size_t mandatory_kv_bytes = 0;
    for (size_t v = 0; v < impl_->visits.size(); ++v) {
        if (impl_->layers[impl_->visits[v].first].is_local) {
            size_t kv_elem = local_kv_fp8 ? 1 : sizeof(__hip_bfloat16);
            size_t sc_bytes = local_kv_fp8 ? ((size_t)local_cap * cfg.num_key_value_heads * sizeof(float) * 2) : 0;
            size_t per_slot_local = (size_t)local_cap * kv_dim * kv_elem * 2 + sc_bytes;
            per_snap_bytes += per_slot_local;
            mandatory_kv_bytes += (size_t)max_slots * per_slot_local;
        } else {
            ++num_global_visits;
        }
        size_t per_slot_conv = (size_t)(2 * 3 * kv_dim + 2 * 3 * D) * sizeof(__hip_bfloat16);
        per_snap_bytes += per_slot_conv;
        mandatory_kv_bytes += (size_t)max_slots * per_slot_conv;
    }
    if (!dflash2_dir.empty()) {
        per_snap_bytes += 5u * 2072u * 2u * (size_t)kv_dim * sizeof(__hip_bfloat16);
    }
    {
        constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
        const char* pc_env = std::getenv("WARPGRID_PREFIX_CACHE");
        bool pc_off = (pc_env && (std::strcmp(pc_env, "0") == 0 || std::strcmp(pc_env, "false") == 0));
        const size_t bytes_per_blk = (size_t)std::max(1, num_global_visits) *
            global_kv_block_bytes(cfg.num_key_value_heads, cfg.head_dim, false);
        const size_t mandatory_global_blocks = (kv_budget_gb <= 0.0 && max_slots <= 8)
            ? ((size_t)max_slots * (size_t)max_blocks_per_seq)
            : (size_t)max_blocks_per_seq;
        const double one_snap_gib = (double)per_snap_bytes / kGiB;
        const double free_gib = (double)free_mem / kGiB;
        const double mandatory_kv_gib = (double)(mandatory_kv_bytes + mandatory_global_blocks * bytes_per_blk) / kGiB;
        const double headroom_gib = (kv_budget_gb > 0.0)
            ? std::max(0.0, std::min(kv_budget_gb, free_gib - 2.0) - mandatory_kv_gib)
            : std::max(0.0, free_gib - mandatory_kv_gib - 2.0);
        const int base_snaps = std::min(16, std::max(8, max_slots * 2));
        const int vram_budgeted_snaps = compute_budgeted_num_snapshots(headroom_gib * 0.75, one_snap_gib, base_snaps, 128, 0.25);

        int hip_dev = 0;
        int hip_integrated = 0;
        (void)hipGetDevice(&hip_dev);
        (void)hipDeviceGetAttribute(&hip_integrated, hipDeviceAttributeIntegrated, hip_dev);
        const double vram_total_gib = static_cast<double>(total_mem) / kGiB;
        const double eff_hicache_ram_gb = resolve_hicache_ram_gb_from_env(hicache_ram_gb, nullptr);
        const double hicache_headroom_gb = resolve_hicache_headroom_gb_from_env(nullptr);
        bool mem_ok = false;
        HiCacheBudgetRequest hc_req{};
        hc_req.low_mem = (vram_total_gib <= 16.5);
        hc_req.unified_memory = (hip_integrated != 0);
        hc_req.snapshots_only_host = true;
        hc_req.vram_total_gib = vram_total_gib;
        hc_req.host_mem_avail_gib = read_host_mem_available_gib(&mem_ok);
        hc_req.host_mem_known = mem_ok;
        hc_req.requested_ram_gb = eff_hicache_ram_gb;
        hc_req.os_headroom_gb = hicache_headroom_gb;
        hc_req.max_slots = max_slots;
        hc_req.max_seq_len = max_seq_len;
        hc_req.bytes_per_block = bytes_per_blk;
        hc_req.bytes_per_snapshot = per_snap_bytes;
        hc_req.prefix_cache_env = pc_off ? 0 : -1;
        HiCachePlan hc_plan = compute_hicache_plan(hc_req);
        if (hip_integrated != 0 && eff_hicache_ram_gb > 0.0) {
            fprintf(stderr, "[warpgrid-rocm] HiCache Tier-2 Host RAM bypassed on UMA APU (zero-copy unified memory)\n");
        }
        if (pc_off) {
            num_snapshots = 0;
            impl_->hicache_host_backed = false;
        } else if (hc_plan.enabled && hc_plan.host_backed) {
            num_snapshots = hc_plan.num_snapshots;
            impl_->hicache_host_backed = true;
            impl_->hicache_host_pinned = true;
            fprintf(stderr, "[warpgrid-rocm] HiCache Tier-2 (Host RAM): %d boundary snapshots (%.2f GiB, 0 B VRAM)\n",
                    num_snapshots, hc_plan.snap_pool_gib);
        } else if (hc_plan.enabled) {
            impl_->hicache_host_backed = false;
            num_snapshots = vram_budgeted_snaps;
        } else {
            impl_->hicache_host_backed = false;
            num_snapshots = (eff_hicache_ram_gb > 0.0) ? 0 : vram_budgeted_snaps;
            if (eff_hicache_ram_gb > 0.0) {
                fprintf(stderr, "[warpgrid-rocm] HiCache Tier-2 skipped: %s\n", hc_plan.reason.c_str());
            }
        }
    }

    size_t fixed_kv_bytes = 0;
    const int vram_snap_count = impl_->hicache_host_backed ? 0 : num_snapshots;
    for (size_t v = 0; v < impl_->visits.size(); ++v) {
        if (impl_->layers[impl_->visits[v].first].is_local) {
            size_t kv_elem = local_kv_fp8 ? 1 : sizeof(__hip_bfloat16);
            size_t sc_bytes = local_kv_fp8 ? ((size_t)(max_slots + vram_snap_count) * local_cap * cfg.num_key_value_heads * sizeof(float) * 2) : 0;
            fixed_kv_bytes += (size_t)(max_slots + vram_snap_count) * local_cap * kv_dim * kv_elem * 2 + sc_bytes;
        }
    }
    num_kv_blocks = compute_paged_kv_blocks(
        max_slots, max_seq_len, num_global_visits,
        cfg.num_key_value_heads, cfg.head_dim,
        kv_budget_gb, fixed_kv_bytes, free_mem);
    if (num_kv_blocks < max_blocks_per_seq) num_kv_blocks = max_blocks_per_seq;

    impl_->d_block_tables = (int32_t*)impl_->alloc_gpu((size_t)max_slots * max_blocks_per_seq * sizeof(int32_t));
    {
        std::vector<int32_t> init_bt((size_t)max_slots * max_blocks_per_seq);
        for (int s = 0; s < max_slots; ++s) {
            for (int b = 0; b < max_blocks_per_seq; ++b) {
                init_bt[(size_t)s * max_blocks_per_seq + b] = (s * max_blocks_per_seq + b) % num_kv_blocks;
            }
        }
        CHECK_HIP(hipMemcpy(impl_->d_block_tables, init_bt.data(), init_bt.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    }

    auto alloc_snap = [&](size_t bytes) -> void* {
        return impl_->hicache_host_backed ? impl_->alloc_hicache_host(bytes) : impl_->alloc_gpu(bytes);
    };
    impl_->caches.resize(impl_->visits.size());
    int global_total_tokens = num_kv_blocks * kKvBlockSize;
    for (size_t v = 0; v < impl_->visits.size(); ++v) {
        auto& vc = impl_->caches[v];
        vc.is_local = impl_->layers[impl_->visits[v].first].is_local;
        if (vc.is_local) {
            vc.cap = local_cap;
            if (local_kv_fp8) {
                size_t kv_bytes = (size_t)max_slots * vc.cap * kv_dim;
                size_t sc_bytes = (size_t)max_slots * vc.cap * cfg.num_key_value_heads * sizeof(float);
                vc.k_cache_fp8 = (uint8_t*)impl_->alloc_gpu(kv_bytes);
                vc.v_cache_fp8 = (uint8_t*)impl_->alloc_gpu(kv_bytes);
                vc.k_scale_fp8 = (float*)impl_->alloc_gpu(sc_bytes);
                vc.v_scale_fp8 = (float*)impl_->alloc_gpu(sc_bytes);
                if (num_snapshots > 0) {
                    vc.k_snap_fp8 = (uint8_t*)alloc_snap((size_t)num_snapshots * vc.cap * kv_dim);
                    vc.v_snap_fp8 = (uint8_t*)alloc_snap((size_t)num_snapshots * vc.cap * kv_dim);
                    vc.k_scale_snap = (float*)alloc_snap((size_t)num_snapshots * vc.cap * cfg.num_key_value_heads * sizeof(float));
                    vc.v_scale_snap = (float*)alloc_snap((size_t)num_snapshots * vc.cap * cfg.num_key_value_heads * sizeof(float));
                }
            } else {
                size_t kv_bytes = (size_t)max_slots * vc.cap * kv_dim * sizeof(__hip_bfloat16);
                vc.k_cache = (__hip_bfloat16*)impl_->alloc_gpu(kv_bytes);
                vc.v_cache = (__hip_bfloat16*)impl_->alloc_gpu(kv_bytes);
                if (num_snapshots > 0) {
                    vc.k_snap = (__hip_bfloat16*)alloc_snap((size_t)num_snapshots * vc.cap * kv_dim * sizeof(__hip_bfloat16));
                    vc.v_snap = (__hip_bfloat16*)alloc_snap((size_t)num_snapshots * vc.cap * kv_dim * sizeof(__hip_bfloat16));
                }
            }
        } else {
            vc.cap = max_seq_len;
            size_t kv_bytes = (size_t)global_total_tokens * kv_dim;
            size_t sc_bytes = (size_t)global_total_tokens * cfg.num_key_value_heads * sizeof(float);
            vc.k_cache_fp8 = (uint8_t*)impl_->alloc_gpu(kv_bytes);
            vc.v_cache_fp8 = (uint8_t*)impl_->alloc_gpu(kv_bytes);
            vc.k_scale_fp8 = (float*)impl_->alloc_gpu(sc_bytes);
            vc.v_scale_fp8 = (float*)impl_->alloc_gpu(sc_bytes);
        }

        vc.k_conv_state = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.v_conv_state = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.attn_conv_state = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 3 * D * sizeof(__hip_bfloat16));
        vc.mlp_conv_state = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 3 * D * sizeof(__hip_bfloat16));

        vc.k_conv_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 8 * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.v_conv_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 8 * 3 * kv_dim * sizeof(__hip_bfloat16));
        vc.attn_conv_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 8 * 3 * D * sizeof(__hip_bfloat16));
        vc.mlp_conv_snap = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_slots * 8 * 3 * D * sizeof(__hip_bfloat16));

        if (num_snapshots > 0) {
            vc.k_cs_snap = (__hip_bfloat16*)alloc_snap((size_t)num_snapshots * 3 * kv_dim * sizeof(__hip_bfloat16));
            vc.v_cs_snap = (__hip_bfloat16*)alloc_snap((size_t)num_snapshots * 3 * kv_dim * sizeof(__hip_bfloat16));
            vc.attn_cs_snap = (__hip_bfloat16*)alloc_snap((size_t)num_snapshots * 3 * D * sizeof(__hip_bfloat16));
            vc.mlp_cs_snap = (__hip_bfloat16*)alloc_snap((size_t)num_snapshots * 3 * D * sizeof(__hip_bfloat16));
        }
    }

    {
        std::vector<__hip_bfloat16*> h_ptrs(impl_->caches.size() * 4);
        for (size_t v = 0; v < impl_->caches.size(); ++v) {
            h_ptrs[v * 4 + 0] = impl_->caches[v].k_conv_state;
            h_ptrs[v * 4 + 1] = impl_->caches[v].v_conv_state;
            h_ptrs[v * 4 + 2] = impl_->caches[v].attn_conv_state;
            h_ptrs[v * 4 + 3] = impl_->caches[v].mlp_conv_state;
        }
        impl_->d_reset_conv_ptrs = (__hip_bfloat16**)impl_->alloc_gpu(h_ptrs.size() * sizeof(__hip_bfloat16*));
        CHECK_HIP(hipMemcpy(impl_->d_reset_conv_ptrs, h_ptrs.data(), h_ptrs.size() * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
    }

    int max_T = max_batch_tokens;
    impl_->max_T_alloc = max_T;
    int max_stack = 8;
    impl_->d_tokens = (int32_t*)impl_->alloc_gpu((size_t)max_T * sizeof(int32_t));
    impl_->d_single_pos = (int32_t*)impl_->alloc_gpu(sizeof(int32_t));
    impl_->d_slot_ids = (int32_t*)impl_->alloc_gpu((size_t)max_slots * sizeof(int32_t));
    impl_->d_positions = (int32_t*)impl_->alloc_gpu((size_t)max_slots * sizeof(int32_t));
    impl_->d_out_tokens = (int32_t*)impl_->alloc_gpu((size_t)max_T * sizeof(int32_t));
    impl_->decode1_graphs.assign(max_slots, nullptr);
    impl_->decode1_warmed.assign(max_slots, false);
    impl_->batch_decode_graphs.assign(max_slots + 1, nullptr);
    impl_->batch_decode_hits.assign(max_slots + 1, 0);

    impl_->d_stack = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_stack * max_T * D * sizeof(__hip_bfloat16));
    impl_->d_prelude_part = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_bank = (__hip_bfloat16*)impl_->alloc_gpu((size_t)2 * max_T * D * sizeof(__hip_bfloat16));
    impl_->d_prelude_dest = (float*)impl_->alloc_gpu((size_t)max_T * D * sizeof(float));
    int n_core_msg = std::max(1, cfg.loop_core_end - cfg.loop_core_start);
    size_t msg_rows = std::max((size_t)4 * max_T, (size_t)4 * n_core_msg * std::min(max_T, 512));
    impl_->d_messages = (float*)impl_->alloc_gpu(msg_rows * D * sizeof(float));
    impl_->d_fp32_mix = (float*)impl_->alloc_gpu((size_t)3 * max_T * D * sizeof(float));
    impl_->d_pair_buf = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * 2 * D * sizeof(__hip_bfloat16));
    impl_->d_ctrl_h = (__hip_bfloat16*)impl_->alloc_gpu((size_t)24 * max_T * cfg.loop_gate_rank * sizeof(__hip_bfloat16));
    impl_->d_ctrl_tmp = (float*)impl_->alloc_gpu((size_t)max_T * D * sizeof(float));

    impl_->d_attn_in = (__hip_bfloat16*)impl_->alloc_gpu((size_t)3 * max_T * D * sizeof(__hip_bfloat16));
    impl_->d_qrgs = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * (qrgs_dim + 2 * kv_dim + 16) * sizeof(__hip_bfloat16));
    if (rocm_is_gfx950() && (dense_nvfp4 || moe_nvfp4)) {
        impl_->d_act_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)max_T * std::max(D, q_dim));
        impl_->d_attn_in_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)3 * max_T * D);
        impl_->d_attn_raw_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)max_T * q_dim);
        impl_->d_mlp_in_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)max_T * D);
        impl_->d_fp8_one = (float*)impl_->alloc_gpu(sizeof(float));
        float one = 1.0f;
        CHECK_HIP(hipMemcpy(impl_->d_fp8_one, &one, sizeof(float), hipMemcpyHostToDevice));
    }
    impl_->d_kv_out = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * 2 * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_Q = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * q_dim * sizeof(__hip_bfloat16));
    impl_->d_K = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_V = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_R = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * r_dim * sizeof(__hip_bfloat16));
    impl_->d_gate = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * q_dim * sizeof(__hip_bfloat16));
    impl_->d_sinks = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * cfg.num_attention_heads * sizeof(__hip_bfloat16));
    impl_->d_K_conv = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_V_conv = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * kv_dim * sizeof(__hip_bfloat16));
    impl_->d_dyn_w = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * cfg.num_key_value_heads * 4 * sizeof(__hip_bfloat16));
    impl_->d_rel_logits = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * cfg.num_attention_heads * cfg.rel_extent * sizeof(__hip_bfloat16));
    impl_->d_attn_raw = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * q_dim * sizeof(__hip_bfloat16));
    impl_->d_attn_proj = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_attn_out = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_attn_split_scratch = (float*)impl_->alloc_gpu((size_t)64 * cfg.num_attention_heads * 32 * (cfg.head_dim + 2) * sizeof(float));

    impl_->d_mlp_in = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_router_logits = (float*)impl_->alloc_gpu((size_t)max_T * cfg.n_routed_experts * sizeof(float));
    impl_->d_router_done = (int32_t*)impl_->alloc_gpu(sizeof(int32_t));
    CHECK_HIP(hipMemset(impl_->d_router_done, 0, sizeof(int32_t)));
    impl_->d_topk_ids = (int32_t*)impl_->alloc_gpu((size_t)max_T * cfg.num_experts_per_tok * sizeof(int32_t));
    impl_->d_topk_weights = (float*)impl_->alloc_gpu((size_t)max_T * cfg.num_experts_per_tok * sizeof(float));
    impl_->d_moe_act = (float*)impl_->alloc_gpu((size_t)max_T * cfg.num_experts_per_tok * cfg.intermediate_size * sizeof(float));
    impl_->d_mlp_raw = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));
    impl_->d_mlp_out = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_T * D * sizeof(__hip_bfloat16));

    int max_TK = max_T * cfg.num_experts_per_tok;
    for (int s = 0; s < Impl::kMoeStreams; ++s) {
        impl_->d_moe_w13_pool[s] = (__hip_bfloat16*)impl_->alloc_gpu((size_t)2 * cfg.intermediate_size * D * sizeof(__hip_bfloat16));
        impl_->d_moe_w2_pool[s] = (__hip_bfloat16*)impl_->alloc_gpu((size_t)D * cfg.intermediate_size * sizeof(__hip_bfloat16));
    }
    impl_->d_moe_x_gather = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_TK * D * sizeof(__hip_bfloat16));
    impl_->d_moe_x_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)max_TK * D);
    impl_->d_moe_x_sc = (uint8_t*)impl_->alloc_gpu((size_t)max_TK * ((D + 127) / 128));
    impl_->d_moe_gu = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_TK * 2 * cfg.intermediate_size * sizeof(__hip_bfloat16));
    impl_->d_moe_act_bf16 = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_TK * cfg.intermediate_size * sizeof(__hip_bfloat16));
    impl_->d_moe_act_fp8 = (uint8_t*)impl_->alloc_gpu((size_t)max_TK * cfg.intermediate_size);
    impl_->d_moe_act_sc = (uint8_t*)impl_->alloc_gpu((size_t)max_TK * ((cfg.intermediate_size + 127) / 128));
    impl_->d_moe_y_exp = (__hip_bfloat16*)impl_->alloc_gpu((size_t)max_TK * D * sizeof(__hip_bfloat16));
    impl_->d_moe_out_fp32 = (float*)impl_->alloc_gpu((size_t)max_T * D * sizeof(float));
    int max_moe_tiles = max_TK / 16 + cfg.n_routed_experts + 16;
    impl_->d_moe_idx = (int32_t*)impl_->alloc_gpu((size_t)max_TK * sizeof(int32_t));
    impl_->d_moe_inv_idx = (int32_t*)impl_->alloc_gpu((size_t)max_TK * sizeof(int32_t));
    impl_->d_moe_gammas = (float*)impl_->alloc_gpu((size_t)max_TK * sizeof(float));
    impl_->d_moe_tile_exp = (int32_t*)impl_->alloc_gpu((size_t)max_moe_tiles * sizeof(int32_t));
    impl_->d_moe_tile_off = (int32_t*)impl_->alloc_gpu((size_t)max_moe_tiles * sizeof(int32_t));
    impl_->d_moe_tile_len = (int32_t*)impl_->alloc_gpu((size_t)max_moe_tiles * sizeof(int32_t));
    impl_->d_moe_num_tiles = (int32_t*)impl_->alloc_gpu(sizeof(int32_t));
    CHECK_HIP(hipHostMalloc(&impl_->h_moe_ids_pin, (size_t)max_TK * sizeof(int32_t)));
    CHECK_HIP(hipHostMalloc(&impl_->h_moe_w_pin, (size_t)max_TK * sizeof(float)));
    CHECK_HIP(hipHostMalloc(&impl_->h_moe_toks_pin, (size_t)max_TK * sizeof(int32_t)));
    CHECK_HIP(hipHostMalloc(&impl_->h_moe_gammas_pin, (size_t)max_TK * sizeof(float)));
    CHECK_HIP(hipHostMalloc(&impl_->h_moe_tile_exp_pin, (size_t)max_moe_tiles * sizeof(int32_t)));
    CHECK_HIP(hipHostMalloc(&impl_->h_moe_tile_off_pin, (size_t)max_moe_tiles * sizeof(int32_t)));
    CHECK_HIP(hipHostMalloc(&impl_->h_moe_tile_len_pin, (size_t)max_moe_tiles * sizeof(int32_t)));

    impl_->d_aux_states = (__hip_bfloat16*)impl_->alloc_gpu((size_t)4 * max_T * D * sizeof(__hip_bfloat16));
    int max_logits_rows = std::max(max_slots * 8, 64);
    impl_->d_logits = (float*)impl_->alloc_gpu((size_t)max_logits_rows * cfg.unpadded_vocab_size * sizeof(float));
    impl_->d_sampled_summaries = (SampledRowSummary*)impl_->alloc_gpu((size_t)kSampledVerifyMaxRows * sizeof(SampledRowSummary));
    impl_->d_sampled_cands = (SampledCand*)impl_->alloc_gpu((size_t)kSampledVerifyMaxRows * kSampledVerifyMaxCand * sizeof(SampledCand));
    CHECK_HIP(hipHostMalloc(&impl_->h_sampled_summaries_pin, (size_t)kSampledVerifyMaxRows * sizeof(SampledRowSummary)));
    CHECK_HIP(hipHostMalloc(&impl_->h_sampled_cands_pin, (size_t)kSampledVerifyMaxRows * kSampledVerifyMaxCand * sizeof(SampledCand)));
    impl_->d_dry_entries = (SparseDryEntry*)impl_->alloc_gpu((size_t)kMaxGpuDryTotal * sizeof(SparseDryEntry));
    impl_->d_dry_offsets = (int32_t*)impl_->alloc_gpu((size_t)(kSampledVerifyMaxRows + 1) * sizeof(int32_t));

    if (!dflash2_dir.empty()) {
        int df2_slots = std::min(max_slots, kMaxDFlash2Slots);
        impl_->d_ragged_aux_save = (__hip_bfloat16*)impl_->alloc_gpu((size_t)4 * max_T * D * sizeof(__hip_bfloat16));
        impl_->dspark.load_dflash2(
            dflash2_dir, impl_->embed_w, impl_->embed_norm_w, impl_->unembed_w,
            impl_->hipblas, impl_->stream, max_T, draft_vocab_file, df2_slots);
        impl_->dspark.use_hip_graph = use_cuda_graph;
        impl_->dspark.alloc_df2_snapshots(num_snapshots, impl_->hicache_host_backed);
    } else if (draft_k > 0) {
        throw std::runtime_error("--draft-k without --dflash2 is not supported on the ROCm backend; pass --dflash2 <dir>");
    }

    for (int s = 0; s < max_slots; ++s) reset_cache(s);
    {
        float alpha = 1.0f, beta = 0.0f;
        int warm_ms[3] = {8, 64, std::min(512, max_batch_tokens)};
        for (int wm : warm_ms) {
            if (wm > max_batch_tokens) continue;
            (void)hipblasGemmEx(
                impl_->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                qrgs_dim, wm, D, &alpha,
                impl_->layers[0].w_qrgs, HIP_R_16BF, D,
                impl_->d_attn_in, HIP_R_16BF, D,
                &beta, impl_->d_qrgs, HIP_R_16BF, qrgs_dim,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            (void)hipblasGemmEx(
                impl_->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                2 * kv_dim, wm, D, &alpha,
                impl_->layers[0].w_kv, HIP_R_16BF, D,
                impl_->d_attn_in, HIP_R_16BF, D,
                &beta, impl_->d_kv_out, HIP_R_16BF, 2 * kv_dim,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            (void)hipblasGemmEx(
                impl_->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                D, wm, q_dim, &alpha,
                impl_->layers[0].wo, HIP_R_16BF, q_dim,
                impl_->d_attn_raw, HIP_R_16BF, q_dim,
                &beta, impl_->d_attn_proj, HIP_R_16BF, D,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            (void)hipblasGemmEx(
                impl_->hipblas, HIPBLAS_OP_N, HIPBLAS_OP_N,
                cfg.rel_extent, wm * cfg.num_attention_heads, cfg.d_rel, &alpha,
                impl_->layers[0].rel_proj, HIP_R_16BF, cfg.rel_extent,
                impl_->d_R, HIP_R_16BF, cfg.d_rel,
                &beta, impl_->d_rel_logits, HIP_R_16BF, cfg.rel_extent,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (wm <= 64) {
                (void)hipblasGemmEx(
                    impl_->hipblas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                    cfg.unpadded_vocab_size, wm, D, &alpha,
                    impl_->unembed_w, HIP_R_16BF, D,
                    impl_->d_mlp_in, HIP_R_16BF, D,
                    &beta, impl_->d_logits, HIP_R_32F, cfg.unpadded_vocab_size,
                    HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            }
        }
        if (rocm_is_gfx950() && dense_nvfp4 && impl_->d_act_fp8) {
            int fp8_ms[4] = {8, 16, 32, 64};
            const auto& l0 = impl_->layers[0];
            const auto& lcore = impl_->layers[std::min((size_t)cfg.loop_core_start, impl_->layers.size() - 1)];
            for (int wm : fp8_ms) {
                if (wm > max_batch_tokens) continue;
                if (l0.w_qrgskv_fp8) (void)impl_->run_lt_fp8_gemm(l0.qrgskv_pad, wm, D, l0.w_qrgskv_fp8, l0.w_qrgskv_fp8_sc, impl_->d_act_fp8, impl_->d_qrgs);
                if (l0.w_qrgs_fp8) (void)impl_->run_lt_fp8_gemm(l0.qrgs_pad, wm, D, l0.w_qrgs_fp8, l0.w_qrgs_fp8_sc, impl_->d_act_fp8, impl_->d_qrgs);
                if (l0.w_kv_fp8) (void)impl_->run_lt_fp8_gemm(2 * kv_dim, wm, D, l0.w_kv_fp8, l0.w_kv_fp8_sc, impl_->d_act_fp8, impl_->d_kv_out);
                if (lcore.wk_fp8) (void)impl_->run_lt_fp8_gemm(kv_dim, wm, D, lcore.wk_fp8, lcore.wk_fp8_sc, impl_->d_act_fp8, impl_->d_K);
                if (l0.wo_fp8) (void)impl_->run_lt_fp8_gemm(D, wm, q_dim, l0.wo_fp8, l0.wo_fp8_sc, impl_->d_act_fp8, impl_->d_attn_proj);
                if (wm >= 16 && wm <= max_logits_rows && impl_->unembed_w_fp8) {
                    (void)impl_->run_lt_fp8_gemm(cfg.unpadded_vocab_size, wm, D, impl_->unembed_w_fp8, impl_->unembed_w_fp8_sc, impl_->d_act_fp8, impl_->d_logits, true);
                }
            }
        }
    }
    CHECK_HIP(hipStreamSynchronize(impl_->stream));

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid-rocm] Loaded Inkling-2-Mini (%zu visits, max_seq=%d, slots=%d) in %.2f s\n",
            impl_->visits.size(), max_seq_len, max_slots, elapsed);
}

void Inkling2Model::reset_cache(int slot_id) {
    if (slot_id < 0 || slot_id >= max_slots) return;
    int D = cfg.hidden_size;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    if (impl_->d_reset_conv_ptrs && !impl_->caches.empty()) {
        launch_reset_conv_states_slot(impl_->d_reset_conv_ptrs, slot_id, kv_dim, D, (int)impl_->caches.size(), impl_->stream);
        return;
    }
    for (auto& vc : impl_->caches) {
        CHECK_HIP(hipMemsetAsync(vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim, 0, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), impl_->stream));
        CHECK_HIP(hipMemsetAsync(vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim, 0, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), impl_->stream));
        CHECK_HIP(hipMemsetAsync(vc.attn_conv_state + (int64_t)slot_id * 3 * D, 0, (size_t)3 * D * sizeof(__hip_bfloat16), impl_->stream));
        CHECK_HIP(hipMemsetAsync(vc.mlp_conv_state + (int64_t)slot_id * 3 * D, 0, (size_t)3 * D * sizeof(__hip_bfloat16), impl_->stream));
    }
}

void Inkling2Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;
    int D = cfg.hidden_size;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const hipMemcpyKind copy_kind = impl_->hicache_host_backed ? hipMemcpyDeviceToHost : hipMemcpyDeviceToDevice;
    for (auto& vc : impl_->caches) {
        CHECK_HIP(hipMemcpyAsync(vc.k_cs_snap + (int64_t)snap_id * 3 * kv_dim, vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), copy_kind, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.v_cs_snap + (int64_t)snap_id * 3 * kv_dim, vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), copy_kind, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.attn_cs_snap + (int64_t)snap_id * 3 * D, vc.attn_conv_state + (int64_t)slot_id * 3 * D, (size_t)3 * D * sizeof(__hip_bfloat16), copy_kind, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.mlp_cs_snap + (int64_t)snap_id * 3 * D, vc.mlp_conv_state + (int64_t)slot_id * 3 * D, (size_t)3 * D * sizeof(__hip_bfloat16), copy_kind, impl_->stream));
        if (vc.is_local) {
            if (vc.k_cache_fp8) {
                size_t kv_b = (size_t)vc.cap * kv_dim;
                size_t sc_b = (size_t)vc.cap * cfg.num_key_value_heads * sizeof(float);
                CHECK_HIP(hipMemcpyAsync(vc.k_snap_fp8 + (int64_t)snap_id * vc.cap * kv_dim, vc.k_cache_fp8 + (int64_t)slot_id * vc.cap * kv_dim, kv_b, copy_kind, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_snap_fp8 + (int64_t)snap_id * vc.cap * kv_dim, vc.v_cache_fp8 + (int64_t)slot_id * vc.cap * kv_dim, kv_b, copy_kind, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.k_scale_snap + (int64_t)snap_id * vc.cap * cfg.num_key_value_heads, vc.k_scale_fp8 + (int64_t)slot_id * vc.cap * cfg.num_key_value_heads, sc_b, copy_kind, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_scale_snap + (int64_t)snap_id * vc.cap * cfg.num_key_value_heads, vc.v_scale_fp8 + (int64_t)slot_id * vc.cap * cfg.num_key_value_heads, sc_b, copy_kind, impl_->stream));
            } else {
                size_t kv_b = (size_t)vc.cap * kv_dim * sizeof(__hip_bfloat16);
                CHECK_HIP(hipMemcpyAsync(vc.k_snap + (int64_t)snap_id * vc.cap * kv_dim, vc.k_cache + (int64_t)slot_id * vc.cap * kv_dim, kv_b, copy_kind, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_snap + (int64_t)snap_id * vc.cap * kv_dim, vc.v_cache + (int64_t)slot_id * vc.cap * kv_dim, kv_b, copy_kind, impl_->stream));
            }
        }
    }
    impl_->dspark.save_df2_snapshot(slot_id, snap_id, impl_->stream);
}

void Inkling2Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;
    int D = cfg.hidden_size;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    const hipMemcpyKind copy_kind = impl_->hicache_host_backed ? hipMemcpyHostToDevice : hipMemcpyDeviceToDevice;
    for (auto& vc : impl_->caches) {
        CHECK_HIP(hipMemcpyAsync(vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim, vc.k_cs_snap + (int64_t)snap_id * 3 * kv_dim, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), copy_kind, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim, vc.v_cs_snap + (int64_t)snap_id * 3 * kv_dim, (size_t)3 * kv_dim * sizeof(__hip_bfloat16), copy_kind, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.attn_conv_state + (int64_t)slot_id * 3 * D, vc.attn_cs_snap + (int64_t)snap_id * 3 * D, (size_t)3 * D * sizeof(__hip_bfloat16), copy_kind, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(vc.mlp_conv_state + (int64_t)slot_id * 3 * D, vc.mlp_cs_snap + (int64_t)snap_id * 3 * D, (size_t)3 * D * sizeof(__hip_bfloat16), copy_kind, impl_->stream));
        if (vc.is_local) {
            if (vc.k_cache_fp8) {
                size_t kv_b = (size_t)vc.cap * kv_dim;
                size_t sc_b = (size_t)vc.cap * cfg.num_key_value_heads * sizeof(float);
                CHECK_HIP(hipMemcpyAsync(vc.k_cache_fp8 + (int64_t)slot_id * vc.cap * kv_dim, vc.k_snap_fp8 + (int64_t)snap_id * vc.cap * kv_dim, kv_b, copy_kind, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_cache_fp8 + (int64_t)slot_id * vc.cap * kv_dim, vc.v_snap_fp8 + (int64_t)snap_id * vc.cap * kv_dim, kv_b, copy_kind, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.k_scale_fp8 + (int64_t)slot_id * vc.cap * cfg.num_key_value_heads, vc.k_scale_snap + (int64_t)snap_id * vc.cap * cfg.num_key_value_heads, sc_b, copy_kind, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_scale_fp8 + (int64_t)slot_id * vc.cap * cfg.num_key_value_heads, vc.v_scale_snap + (int64_t)snap_id * vc.cap * cfg.num_key_value_heads, sc_b, copy_kind, impl_->stream));
            } else {
                size_t kv_b = (size_t)vc.cap * kv_dim * sizeof(__hip_bfloat16);
                CHECK_HIP(hipMemcpyAsync(vc.k_cache + (int64_t)slot_id * vc.cap * kv_dim, vc.k_snap + (int64_t)snap_id * vc.cap * kv_dim, kv_b, copy_kind, impl_->stream));
                CHECK_HIP(hipMemcpyAsync(vc.v_cache + (int64_t)slot_id * vc.cap * kv_dim, vc.v_snap + (int64_t)snap_id * vc.cap * kv_dim, kv_b, copy_kind, impl_->stream));
            }
        }
    }
    impl_->dspark.restore_df2_snapshot(slot_id, snap_id, impl_->stream);
}

void Inkling2Model::save_prefill_snapshot(int slot_id) { save_boundary_snapshot(slot_id, 0); }
void Inkling2Model::restore_prefill_snapshot(int slot_id) { restore_boundary_snapshot(slot_id, 0); }

void Inkling2Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (slot_id < 0 || slot_id >= max_slots || num_blocks <= 0) return;
    int n = std::min(num_blocks, max_blocks_per_seq);
    CHECK_HIP(hipMemcpyAsync(
        impl_->d_block_tables + (int64_t)slot_id * max_blocks_per_seq,
        blocks, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
}

int32_t Inkling2Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    impl_->save_conv_snaps = false;
    if (use_cuda_graph && !profile_stages && T == 1 && T < moe_group_thresh && slot_id >= 0 && slot_id < max_slots) {
        CHECK_HIP(hipMemcpyAsync(impl_->d_tokens, h_tokens, sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(impl_->d_single_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        if (!impl_->decode1_graphs[slot_id]) {
            if (!impl_->decode1_warmed[slot_id]) {
                impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, false,
                                      h_tokens, 1, start_pos, slot_id, false, impl_->d_single_pos, true);
                launch_softcap_argmax(impl_->d_logits, impl_->d_out_tokens, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, impl_->stream);
                impl_->decode1_warmed[slot_id] = true;
            } else {
                hipGraph_t graph = nullptr;
                CHECK_HIP(hipStreamBeginCapture(impl_->stream, hipStreamCaptureModeThreadLocal));
                impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, false,
                                      h_tokens, 1, start_pos, slot_id, false, impl_->d_single_pos, true);
                launch_softcap_argmax(impl_->d_logits, impl_->d_out_tokens, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, impl_->stream);
                CHECK_HIP(hipStreamEndCapture(impl_->stream, &graph));
                CHECK_HIP(hipGraphInstantiate(&impl_->decode1_graphs[slot_id], graph, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphDestroy(graph));
                CHECK_HIP(hipGraphLaunch(impl_->decode1_graphs[slot_id], impl_->stream));
            }
        } else {
            CHECK_HIP(hipGraphLaunch(impl_->decode1_graphs[slot_id], impl_->stream));
        }
        int32_t out_tok = 0;
        CHECK_HIP(hipMemcpyAsync(&out_tok, impl_->d_out_tokens, sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
        CHECK_HIP(hipStreamSynchronize(impl_->stream));
        return out_tok;
    }
    impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, profile_stages, h_tokens, T, start_pos, slot_id, false);
    launch_softcap_argmax(impl_->d_logits, impl_->d_out_tokens, cfg.unpadded_vocab_size, cfg.final_logit_softcapping, impl_->stream);
    int32_t out_tok = 0;
    CHECK_HIP(hipMemcpyAsync(&out_tok, impl_->d_out_tokens, sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
    return out_tok;
}

void Inkling2Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    impl_->save_conv_snaps = false;
    impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, profile_stages, h_tokens, T, start_pos, slot_id, false);
    h_logits.resize(cfg.unpadded_vocab_size);
    CHECK_HIP(hipMemcpyAsync(h_logits.data(), impl_->d_logits, (size_t)cfg.unpadded_vocab_size * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_batch_decode_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int32_t* h_out_tokens)
{
    if (use_cuda_graph && B >= 1 && B <= max_slots) {
        CHECK_HIP(hipMemcpyAsync(impl_->d_tokens, h_tokens, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(impl_->d_slot_ids, h_slots, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(impl_->d_positions, h_positions, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        if (!impl_->batch_decode_graphs[B]) {
            if (++impl_->batch_decode_hits[B] < 2) {
                impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh,
                                       h_tokens, h_slots, h_positions, B, 1, false, true);
                launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, B, cfg.unpadded_vocab_size, impl_->stream);
            } else {
                hipGraph_t graph = nullptr;
                CHECK_HIP(hipStreamBeginCapture(impl_->stream, hipStreamCaptureModeThreadLocal));
                impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh,
                                       h_tokens, h_slots, h_positions, B, 1, false, true);
                launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, B, cfg.unpadded_vocab_size, impl_->stream);
                CHECK_HIP(hipStreamEndCapture(impl_->stream, &graph));
                CHECK_HIP(hipGraphInstantiate(&impl_->batch_decode_graphs[B], graph, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphDestroy(graph));
                CHECK_HIP(hipGraphLaunch(impl_->batch_decode_graphs[B], impl_->stream));
            }
        } else {
            CHECK_HIP(hipGraphLaunch(impl_->batch_decode_graphs[B], impl_->stream));
        }
        CHECK_HIP(hipMemcpyAsync(h_out_tokens, impl_->d_out_tokens, (size_t)B * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
        CHECK_HIP(hipStreamSynchronize(impl_->stream));
        return;
    }
    impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, h_tokens, h_slots, h_positions, B, 1, false);
    launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, B, cfg.unpadded_vocab_size, impl_->stream);
    CHECK_HIP(hipMemcpyAsync(h_out_tokens, impl_->d_out_tokens, (size_t)B * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_batch_decode_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, std::vector<float>& h_logits)
{
    impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, h_tokens, h_slots, h_positions, B, 1, false);
    h_logits.resize((size_t)B * cfg.unpadded_vocab_size);
    CHECK_HIP(hipMemcpyAsync(h_logits.data(), impl_->d_logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_ragged_prefill_greedy(
    const int32_t* h_tokens, const int32_t*, const int32_t* h_tok_pos,
    const int32_t* h_slots, const int32_t* h_offsets,
    int B, int, int32_t* h_out_tokens,
    const float* temps, const float* top_ps, const int* top_ks, std::mt19937* const* rngs, const float* min_ps)
{
    int max_grp_toks = max_batch_tokens;
    int D = cfg.hidden_size;
    int V = cfg.unpadded_vocab_size;
    int stack_stride = max_batch_tokens * D;
    __hip_bfloat16* aux_save = (impl_->dspark.loaded && impl_->d_ragged_aux_save) ? impl_->d_ragged_aux_save : nullptr;
    int total_T = h_offsets[B];
    bool multi_group = false;
    std::vector<float> logits_row;

    std::vector<bool> done(B, false);
    for (int b = 0; b < B; ++b) {
        if (done[b]) continue;
        int off0 = h_offsets[b];
        int len0 = h_offsets[b + 1] - off0;
        if (len0 <= 0) { done[b] = true; continue; }
        std::vector<int> grp;
        grp.push_back(b);
        done[b] = true;
        if (len0 < 256) {
            for (int j = b + 1; j < B; ++j) {
                if (done[j]) continue;
                int offj = h_offsets[j];
                int lenj = h_offsets[j + 1] - offj;
                if (lenj == len0 && ((int)grp.size() + 1) * len0 <= max_grp_toks && ((int)grp.size() + 1) <= max_slots) {
                    grp.push_back(j);
                    done[j] = true;
                }
            }
        }
        int gB = (int)grp.size();
        if (gB < B) multi_group = true;
        if (gB == 1) {
            if (temps && temps[b] > 0.0f && rngs && rngs[b]) {
                forward_logits(h_tokens + off0, len0, h_tok_pos[off0], logits_row, h_slots[b]);
                h_out_tokens[b] = sample_token(
                    logits_row, temps[b], top_ps ? top_ps[b] : 1.0f, *rngs[b],
                    cfg.final_logit_softcapping, -1, 0.0f, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f);
            } else {
                h_out_tokens[b] = forward_and_greedy(h_tokens + off0, len0, h_tok_pos[off0], h_slots[b]);
            }
            if (aux_save && multi_group) {
                for (int tap = 0; tap < 4; ++tap) {
                    CHECK_HIP(hipMemcpyAsync(
                        aux_save + (int64_t)tap * stack_stride + (int64_t)off0 * D,
                        impl_->d_aux_states + (int64_t)tap * stack_stride,
                        (size_t)len0 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
                }
            }
        } else {
            std::vector<int32_t> g_toks((size_t)gB * len0);
            std::vector<int32_t> g_slots(gB), g_pos(gB), g_out((size_t)gB * len0);
            bool grp_stoch = false;
            for (int k = 0; k < gB; ++k) {
                int idx = grp[k];
                int offk = h_offsets[idx];
                std::memcpy(g_toks.data() + (size_t)k * len0, h_tokens + offk, (size_t)len0 * sizeof(int32_t));
                g_slots[k] = h_slots[idx];
                g_pos[k] = h_tok_pos[offk];
                if (temps && temps[idx] > 0.0f && rngs && rngs[idx]) grp_stoch = true;
            }
            impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh,
                                   g_toks.data(), g_slots.data(), g_pos.data(), gB, len0, false, false, true);
            launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, gB, V, impl_->stream);
            if (aux_save && multi_group) {
                for (int k = 0; k < gB; ++k) {
                    int offk = h_offsets[grp[k]];
                    for (int tap = 0; tap < 4; ++tap) {
                        CHECK_HIP(hipMemcpyAsync(
                            aux_save + (int64_t)tap * stack_stride + (int64_t)offk * D,
                            impl_->d_aux_states + (int64_t)tap * stack_stride + (int64_t)k * len0 * D,
                            (size_t)len0 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
                    }
                }
            }
            CHECK_HIP(hipMemcpyAsync(g_out.data(), impl_->d_out_tokens, (size_t)gB * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
            CHECK_HIP(hipStreamSynchronize(impl_->stream));
            if (grp_stoch) logits_row.resize((size_t)V);
            for (int k = 0; k < gB; ++k) {
                int idx = grp[k];
                if (temps && temps[idx] > 0.0f && rngs && rngs[idx]) {
                    CHECK_HIP(hipMemcpyAsync(logits_row.data(), impl_->d_logits + (size_t)k * V,
                                             (size_t)V * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
                    CHECK_HIP(hipStreamSynchronize(impl_->stream));
                    h_out_tokens[idx] = sample_token(
                        logits_row.data(), V, temps[idx], top_ps ? top_ps[idx] : 1.0f, *rngs[idx],
                        cfg.final_logit_softcapping, -1, 0.0f, top_ks ? top_ks[idx] : 0, min_ps ? min_ps[idx] : 0.0f);
                } else {
                    h_out_tokens[idx] = g_out[k];
                }
            }
        }
    }
    if (aux_save && multi_group && total_T > 0) {
        for (int tap = 0; tap < 4; ++tap) {
            CHECK_HIP(hipMemcpyAsync(
                impl_->d_aux_states + (int64_t)tap * stack_stride,
                aux_save + (int64_t)tap * stack_stride,
                (size_t)total_T * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        }
    }
}

void Inkling2Model::forward_verify_greedy(const int32_t* h_tokens, int T, int start_pos, int32_t* h_out_tokens) {
    if (use_cuda_graph && !profile_stages && T >= 1 && T <= 8 && T < moe_group_thresh) {
        CHECK_HIP(hipMemcpyAsync(impl_->d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(impl_->d_single_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        if (!impl_->verify_graphs[T]) {
            if (!impl_->verify_warmed[T]) {
                impl_->save_conv_snaps = true;
                impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, false,
                                      h_tokens, T, start_pos, 0, true, impl_->d_single_pos, true);
                impl_->save_conv_snaps = false;
                launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, T, cfg.unpadded_vocab_size, impl_->stream);
                impl_->verify_warmed[T] = true;
            } else {
                hipGraph_t graph = nullptr;
                CHECK_HIP(hipStreamBeginCapture(impl_->stream, hipStreamCaptureModeThreadLocal));
                impl_->save_conv_snaps = true;
                impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, false,
                                      h_tokens, T, start_pos, 0, true, impl_->d_single_pos, true);
                impl_->save_conv_snaps = false;
                launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, T, cfg.unpadded_vocab_size, impl_->stream);
                CHECK_HIP(hipStreamEndCapture(impl_->stream, &graph));
                CHECK_HIP(hipGraphInstantiate(&impl_->verify_graphs[T], graph, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphDestroy(graph));
                CHECK_HIP(hipGraphLaunch(impl_->verify_graphs[T], impl_->stream));
            }
        } else {
            CHECK_HIP(hipGraphLaunch(impl_->verify_graphs[T], impl_->stream));
        }
        CHECK_HIP(hipMemcpyAsync(h_out_tokens, impl_->d_out_tokens, (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
        CHECK_HIP(hipStreamSynchronize(impl_->stream));
        return;
    }
    impl_->save_conv_snaps = true;
    impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, profile_stages, h_tokens, T, start_pos, 0, true);
    impl_->save_conv_snaps = false;
    launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, T, cfg.unpadded_vocab_size, impl_->stream);
    CHECK_HIP(hipMemcpyAsync(h_out_tokens, impl_->d_out_tokens, (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_verify_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits) {
    impl_->save_conv_snaps = true;
    impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, profile_stages, h_tokens, T, start_pos, 0, true);
    impl_->save_conv_snaps = false;
    h_logits.resize((size_t)T * cfg.unpadded_vocab_size);
    CHECK_HIP(hipMemcpyAsync(h_logits.data(), impl_->d_logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

SpecVerifyResult Inkling2Model::forward_verify_sampled(
    const int32_t* h_tokens, int T, int start_pos,
    float temp, float top_p, std::mt19937& rng,
    const ThinkingBudgetTracker* think_tracker,
    int top_k,
    const std::vector<std::vector<std::pair<double, int32_t>>>* draft_dists,
    float min_p,
    const DryRepetitionTracker* dry_tracker)
{
    if (T <= 0 || T > 8) {
        std::vector<float> h_logits;
        forward_verify_logits(h_tokens, T, start_pos, h_logits);
        return speculative_verify_sequence(
            h_logits.data(), T - 1, cfg.unpadded_vocab_size,
            h_tokens + 1, temp, top_p, rng, cfg.final_logit_softcapping,
            draft_dists, think_tracker, top_k, min_p, dry_tracker);
    }

    int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
    std::vector<SparseDryEntry> h_dry_entries;
    const bool dry_packed = pack_sparse_dry_block(dry_tracker, h_tokens + 1, T - 1, 0, h_dry_offsets, h_dry_entries);
    const bool force_cpu = (min_p > 0.0f) || !dry_packed;

    const SparseDryEntry* dry_ent_ptr = nullptr;
    const int32_t* dry_off_ptr = nullptr;
    if (!h_dry_entries.empty()) {
        CHECK_HIP(hipMemcpyAsync(
            impl_->d_dry_entries, h_dry_entries.data(),
            h_dry_entries.size() * sizeof(SparseDryEntry),
            hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(
            impl_->d_dry_offsets, h_dry_offsets,
            (size_t)(T + 1) * sizeof(int32_t),
            hipMemcpyHostToDevice, impl_->stream));
        dry_ent_ptr = impl_->d_dry_entries;
        dry_off_ptr = impl_->d_dry_offsets;
    }

    if (use_cuda_graph && !profile_stages && T >= 1 && T <= 8 && T < moe_group_thresh) {
        CHECK_HIP(hipMemcpyAsync(impl_->d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(impl_->d_single_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        if (!impl_->verify_graphs[T]) {
            if (!impl_->verify_warmed[T]) {
                impl_->save_conv_snaps = true;
                impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, false,
                                      h_tokens, T, start_pos, 0, true, impl_->d_single_pos, true);
                impl_->save_conv_snaps = false;
                launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, T, cfg.unpadded_vocab_size, impl_->stream);
                impl_->verify_warmed[T] = true;
            } else {
                hipGraph_t graph = nullptr;
                CHECK_HIP(hipStreamBeginCapture(impl_->stream, hipStreamCaptureModeThreadLocal));
                impl_->save_conv_snaps = true;
                impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, false,
                                      h_tokens, T, start_pos, 0, true, impl_->d_single_pos, true);
                impl_->save_conv_snaps = false;
                launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, T, cfg.unpadded_vocab_size, impl_->stream);
                CHECK_HIP(hipStreamEndCapture(impl_->stream, &graph));
                CHECK_HIP(hipGraphInstantiate(&impl_->verify_graphs[T], graph, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphDestroy(graph));
                CHECK_HIP(hipGraphLaunch(impl_->verify_graphs[T], impl_->stream));
            }
        } else {
            CHECK_HIP(hipGraphLaunch(impl_->verify_graphs[T], impl_->stream));
        }
    } else {
        impl_->save_conv_snaps = true;
        impl_->forward_single(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, profile_stages, h_tokens, T, start_pos, 0, true);
        impl_->save_conv_snaps = false;
    }

    if (!force_cpu) {
        SampledVerifyExtractArgs args{};
        fill_verify_row_args(args, 0, T - 1, h_tokens + 1, temp, top_p, think_tracker, top_k);
        launch_sampled_verify_extract(
            impl_->d_logits, impl_->d_sampled_summaries, impl_->d_sampled_cands,
            T, 0, cfg.unpadded_vocab_size, 0, cfg.unpadded_vocab_size,
            cfg.final_logit_softcapping, args, impl_->stream, dry_ent_ptr, dry_off_ptr);
        CHECK_HIP(hipMemcpyAsync(
            impl_->h_sampled_summaries_pin, impl_->d_sampled_summaries,
            (size_t)T * sizeof(SampledRowSummary), hipMemcpyDeviceToHost, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(
            impl_->h_sampled_cands_pin, impl_->d_sampled_cands,
            (size_t)T * kSampledVerifyMaxCand * sizeof(SampledCand), hipMemcpyDeviceToHost, impl_->stream));
        CHECK_HIP(hipStreamSynchronize(impl_->stream));
        SpecVerifyResult res{};
        if (speculative_verify_from_shards(
                impl_->h_sampled_summaries_pin, impl_->h_sampled_cands_pin,
                1, T, 0, T - 1, cfg.unpadded_vocab_size, h_tokens + 1,
                temp, top_p, rng, res, top_k, draft_dists)) {
            return res;
        }
    }

    std::vector<float> h_logits((size_t)T * cfg.unpadded_vocab_size);
    CHECK_HIP(hipMemcpyAsync(h_logits.data(), impl_->d_logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
    return speculative_verify_sequence(
        h_logits.data(), T - 1, cfg.unpadded_vocab_size,
        h_tokens + 1, temp, top_p, rng, cfg.final_logit_softcapping,
        draft_dists, think_tracker, top_k, min_p, dry_tracker);
}

void Inkling2Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens)
{
    int T = B * L;
    int max_logits_rows = std::max(max_slots * 8, 64);
    if (use_cuda_graph && !profile_stages && B >= 1 && B <= kMaxDFlash2Slots && L >= 1 && L <= 8 &&
        T <= max_logits_rows && (T < 128 || rocm_is_gfx950())) {
        CHECK_HIP(hipMemcpyAsync(impl_->d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(impl_->d_slot_ids, h_slots, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(impl_->d_positions, h_positions, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        if (!impl_->batch_verify_graphs[B][L]) {
            if (!impl_->batch_verify_warmed[B][L]) {
                impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh,
                                       h_tokens, h_slots, h_positions, B, L, true, true);
                impl_->batch_verify_warmed[B][L] = true;
            } else {
                hipGraph_t graph = nullptr;
                CHECK_HIP(hipStreamBeginCapture(impl_->stream, hipStreamCaptureModeThreadLocal));
                impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh,
                                       h_tokens, h_slots, h_positions, B, L, true, true);
                CHECK_HIP(hipStreamEndCapture(impl_->stream, &graph));
                CHECK_HIP(hipGraphInstantiate(&impl_->batch_verify_graphs[B][L], graph, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphDestroy(graph));
                CHECK_HIP(hipGraphLaunch(impl_->batch_verify_graphs[B][L], impl_->stream));
            }
        } else {
            CHECK_HIP(hipGraphLaunch(impl_->batch_verify_graphs[B][L], impl_->stream));
        }
    } else {
        impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, h_tokens, h_slots, h_positions, B, L, true);
    }
    launch_batched_argmax(impl_->d_logits, impl_->d_out_tokens, T, cfg.unpadded_vocab_size, impl_->stream);
    CHECK_HIP(hipMemcpyAsync(h_out_tokens, impl_->d_out_tokens, (size_t)T * sizeof(int32_t), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_batch_verify_logits(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, std::vector<float>& h_logits)
{
    int T = B * L;
    impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, h_tokens, h_slots, h_positions, B, L, true);
    h_logits.resize((size_t)T * cfg.unpadded_vocab_size);
    CHECK_HIP(hipMemcpyAsync(h_logits.data(), impl_->d_logits, h_logits.size() * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));
}

void Inkling2Model::forward_batch_verify_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L,
    const float* temps, const float* top_ps,
    std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers,
    SpecVerifyResult* h_out_results,
    const int* top_ks,
    const std::vector<std::vector<std::pair<double, int32_t>>>* const* draft_dists,
    const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers)
{
    int T = B * L;
    size_t V = (size_t)cfg.unpadded_vocab_size;
    int max_logits_rows = std::max(max_slots * 8, 64);

    if (T <= 0 || T > kSampledVerifyMaxRows || B > kMaxDFlash2Slots) {
        std::vector<float> h_logits;
        forward_batch_verify_logits(h_tokens, h_slots, h_positions, B, L, h_logits);
        for (int b = 0; b < B; ++b) {
            const float* seq_logits = h_logits.data() + (size_t)b * L * V;
            const int32_t* seq_toks = h_tokens + (size_t)b * L;
            int tk = top_ks ? top_ks[b] : 0;
            float mp = min_ps ? min_ps[b] : 0.0f;
            const auto* dd = draft_dists ? draft_dists[b] : nullptr;
            const auto* tt = think_trackers ? think_trackers[b] : nullptr;
            const auto* dt = dry_trackers ? dry_trackers[b] : nullptr;
            h_out_results[b] = speculative_verify_sequence(
                seq_logits, L - 1, cfg.unpadded_vocab_size,
                seq_toks + 1, temps[b], top_ps[b], *rngs[b], cfg.final_logit_softcapping,
                dd, tt, tk, mp, dt);
        }
        return;
    }

    bool seq_force_cpu[kMaxDFlash2Slots] = {};
    int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
    std::vector<SparseDryEntry> h_dry_entries;
    SampledVerifyExtractArgs args{};
    for (int b = 0; b < B; ++b) {
        float mp = min_ps ? min_ps[b] : 0.0f;
        int tk = top_ks ? top_ks[b] : 0;
        const auto* tt = think_trackers ? think_trackers[b] : nullptr;
        const auto* dt = dry_trackers ? dry_trackers[b] : nullptr;
        bool dry_ok = pack_sparse_dry_block(dt, h_tokens + (size_t)b * L + 1, L - 1, b * L, h_dry_offsets, h_dry_entries);
        seq_force_cpu[b] = (mp > 0.0f) || !dry_ok;
        fill_verify_row_args(args, b * L, L - 1, h_tokens + (size_t)b * L + 1, temps[b], top_ps[b], tt, tk);
    }

    const SparseDryEntry* dry_ent_ptr = nullptr;
    const int32_t* dry_off_ptr = nullptr;
    if (!h_dry_entries.empty()) {
        CHECK_HIP(hipMemcpyAsync(
            impl_->d_dry_entries, h_dry_entries.data(),
            h_dry_entries.size() * sizeof(SparseDryEntry),
            hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(
            impl_->d_dry_offsets, h_dry_offsets,
            (size_t)(T + 1) * sizeof(int32_t),
            hipMemcpyHostToDevice, impl_->stream));
        dry_ent_ptr = impl_->d_dry_entries;
        dry_off_ptr = impl_->d_dry_offsets;
    }

    if (use_cuda_graph && !profile_stages && B >= 1 && B <= kMaxDFlash2Slots && L >= 1 && L <= 8 &&
        T <= max_logits_rows && (T < 128 || rocm_is_gfx950())) {
        CHECK_HIP(hipMemcpyAsync(impl_->d_tokens, h_tokens, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(impl_->d_slot_ids, h_slots, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(impl_->d_positions, h_positions, (size_t)B * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
        if (!impl_->batch_verify_graphs[B][L]) {
            if (!impl_->batch_verify_warmed[B][L]) {
                impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh,
                                       h_tokens, h_slots, h_positions, B, L, true, true);
                impl_->batch_verify_warmed[B][L] = true;
            } else {
                hipGraph_t graph = nullptr;
                CHECK_HIP(hipStreamBeginCapture(impl_->stream, hipStreamCaptureModeThreadLocal));
                impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh,
                                       h_tokens, h_slots, h_positions, B, L, true, true);
                CHECK_HIP(hipStreamEndCapture(impl_->stream, &graph));
                CHECK_HIP(hipGraphInstantiate(&impl_->batch_verify_graphs[B][L], graph, nullptr, nullptr, 0));
                CHECK_HIP(hipGraphDestroy(graph));
                CHECK_HIP(hipGraphLaunch(impl_->batch_verify_graphs[B][L], impl_->stream));
            }
        } else {
            CHECK_HIP(hipGraphLaunch(impl_->batch_verify_graphs[B][L], impl_->stream));
        }
    } else {
        impl_->forward_batched(cfg, max_batch_tokens, max_blocks_per_seq, moe_group_thresh, h_tokens, h_slots, h_positions, B, L, true);
    }

    launch_sampled_verify_extract(
        impl_->d_logits, impl_->d_sampled_summaries, impl_->d_sampled_cands,
        T, 0, cfg.unpadded_vocab_size, 0, cfg.unpadded_vocab_size,
        cfg.final_logit_softcapping, args, impl_->stream, dry_ent_ptr, dry_off_ptr);
    CHECK_HIP(hipMemcpyAsync(
        impl_->h_sampled_summaries_pin, impl_->d_sampled_summaries,
        (size_t)T * sizeof(SampledRowSummary), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipMemcpyAsync(
        impl_->h_sampled_cands_pin, impl_->d_sampled_cands,
        (size_t)T * kSampledVerifyMaxCand * sizeof(SampledCand), hipMemcpyDeviceToHost, impl_->stream));
    CHECK_HIP(hipStreamSynchronize(impl_->stream));

    std::vector<int> fallback_bs;
    for (int b = 0; b < B; ++b) {
        const int32_t* seq_toks = h_tokens + (size_t)b * L;
        int tk = top_ks ? top_ks[b] : 0;
        const auto* dd = draft_dists ? draft_dists[b] : nullptr;
        SpecVerifyResult res{};
        bool ok = !seq_force_cpu[b] && speculative_verify_from_shards(
            impl_->h_sampled_summaries_pin, impl_->h_sampled_cands_pin,
            1, T, b * L, L - 1, cfg.unpadded_vocab_size,
            seq_toks + 1, temps[b], top_ps[b], *rngs[b], res, tk, dd);
        if (ok) {
            h_out_results[b] = res;
        } else {
            fallback_bs.push_back(b);
        }
    }
    if (!fallback_bs.empty()) {
        size_t row_elems = (size_t)L * V;
        std::vector<float> fb_logits(fallback_bs.size() * row_elems);
        for (size_t fi = 0; fi < fallback_bs.size(); ++fi) {
            int b = fallback_bs[fi];
            CHECK_HIP(hipMemcpyAsync(
                fb_logits.data() + fi * row_elems, impl_->d_logits + (size_t)b * row_elems,
                row_elems * sizeof(float), hipMemcpyDeviceToHost, impl_->stream));
        }
        CHECK_HIP(hipStreamSynchronize(impl_->stream));
        for (size_t fi = 0; fi < fallback_bs.size(); ++fi) {
            int b = fallback_bs[fi];
            const int32_t* seq_toks = h_tokens + (size_t)b * L;
            int tk = top_ks ? top_ks[b] : 0;
            float mp = min_ps ? min_ps[b] : 0.0f;
            const auto* dd = draft_dists ? draft_dists[b] : nullptr;
            const auto* tt = think_trackers ? think_trackers[b] : nullptr;
            const auto* dt = dry_trackers ? dry_trackers[b] : nullptr;
            h_out_results[b] = speculative_verify_sequence(
                fb_logits.data() + fi * row_elems, L - 1, cfg.unpadded_vocab_size,
                seq_toks + 1, temps[b], top_ps[b], *rngs[b], cfg.final_logit_softcapping,
                dd, tt, tk, mp, dt);
        }
    }
}

void Inkling2Model::rollback_conv_states(int accepted_len, int slot_id) {
    if (accepted_len <= 0 || accepted_len > 8 || slot_id < 0 || slot_id >= max_slots) return;
    int idx = accepted_len - 1;
    int D = cfg.hidden_size;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (auto& vc : impl_->caches) {
        CHECK_HIP(hipMemcpyAsync(
            vc.k_conv_state + (int64_t)slot_id * 3 * kv_dim,
            vc.k_conv_snap + ((int64_t)slot_id * 8 + idx) * 3 * kv_dim,
            (size_t)3 * kv_dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(
            vc.v_conv_state + (int64_t)slot_id * 3 * kv_dim,
            vc.v_conv_snap + ((int64_t)slot_id * 8 + idx) * 3 * kv_dim,
            (size_t)3 * kv_dim * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(
            vc.attn_conv_state + (int64_t)slot_id * 3 * D,
            vc.attn_conv_snap + ((int64_t)slot_id * 8 + idx) * 3 * D,
            (size_t)3 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
        CHECK_HIP(hipMemcpyAsync(
            vc.mlp_conv_state + (int64_t)slot_id * 3 * D,
            vc.mlp_conv_snap + ((int64_t)slot_id * 8 + idx) * 3 * D,
            (size_t)3 * D * sizeof(__hip_bfloat16), hipMemcpyDeviceToDevice, impl_->stream));
    }
}

void Inkling2Model::rollback_conv_states_batch(const int32_t* h_accepted_lens, const int32_t* h_slot_ids, int B) {
    if (B <= 0) return;
    if (B == 1) {
        rollback_conv_states(h_accepted_lens[0], h_slot_ids[0]);
        return;
    }
    int n = std::min(B, max_slots);
    CHECK_HIP(hipMemcpyAsync(impl_->d_positions, h_accepted_lens, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
    CHECK_HIP(hipMemcpyAsync(impl_->d_slot_ids, h_slot_ids, (size_t)n * sizeof(int32_t), hipMemcpyHostToDevice, impl_->stream));
    int D = cfg.hidden_size;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    for (auto& vc : impl_->caches) {
        launch_rollback_conv_states_batch(
            vc.k_conv_state, vc.k_conv_snap,
            vc.v_conv_state, vc.v_conv_snap,
            vc.attn_conv_state, vc.attn_conv_snap,
            vc.mlp_conv_state, vc.mlp_conv_snap,
            impl_->d_positions, impl_->d_slot_ids, n, kv_dim, D, impl_->stream);
    }
}

void Inkling2Model::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (!impl_->dspark.loaded || count <= 0) return;
    int D = cfg.hidden_size;
    int stack_stride = max_batch_tokens * D;
    impl_->dspark.store_context_kv(impl_->d_aux_states + (int64_t)aux_tok_offset * D, stack_stride, count, start_pos, slot_id);
}

void Inkling2Model::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B)
{
    if (!impl_->dspark.loaded || B <= 0) return;
    int D = cfg.hidden_size;
    int stack_stride = max_batch_tokens * D;
    impl_->dspark.store_context_kv_batch(impl_->d_aux_states, stack_stride, counts, start_pos, slot_ids, aux_tok_offsets, B);
}

int Inkling2Model::max_dspark_slots() const {
    return impl_->dspark.loaded ? impl_->dspark.max_dspark_slots : 0;
}

void Inkling2Model::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q)
{
    impl_->dspark.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
}

void Inkling2Model::draft_tokens_batch(
    const int32_t* h_anchor_toks, const int32_t* h_anchor_pos,
    const int32_t* h_slot_ids, int B, int num_draft,
    int32_t* h_out_drafts, const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q)
{
    impl_->dspark.draft_tokens_batch(h_anchor_toks, h_anchor_pos, h_slot_ids, B, num_draft, h_out_drafts, h_sel_params, h_out_q);
}

void Inkling2Model::reset_profile() {
    impl_->prof_attn_res_ctrl_ms = 0.0;
    impl_->prof_dense_proj_ms = 0.0;
    impl_->prof_attn_sconv_ms = 0.0;
    impl_->prof_router_ms = 0.0;
    impl_->prof_moe_ms = 0.0;
    impl_->prof_lm_head_ms = 0.0;
    impl_->prof_steps = 0;
}

void Inkling2Model::print_profile() const {
    if (impl_->prof_steps <= 0) return;
    double n = (double)impl_->prof_steps;
    double tot = impl_->prof_attn_res_ctrl_ms + impl_->prof_dense_proj_ms + impl_->prof_attn_sconv_ms +
                 impl_->prof_router_ms + impl_->prof_moe_ms + impl_->prof_lm_head_ms;
    fprintf(stderr, "[profile-rocm] %d steps, avg %.2f ms/step: attn_res/ctrl=%.2f dense=%.2f attn/sconv=%.2f router=%.2f moe=%.2f lm_head=%.2f\n",
            impl_->prof_steps, tot / n,
            impl_->prof_attn_res_ctrl_ms / n, impl_->prof_dense_proj_ms / n,
            impl_->prof_attn_sconv_ms / n, impl_->prof_router_ms / n,
            impl_->prof_moe_ms / n, impl_->prof_lm_head_ms / n);
}

}
