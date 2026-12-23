#include "telemetry.hpp"
#include "cold_moe_cache.hpp"
#include "models/qwen4/cuda/model.hpp"
#include "runtime_profile.hpp"
#include "memory_budget.hpp"
#include "metal/metal_smallbox.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <stdexcept>
#include <thread>

namespace ink {

#define Q4_CUDA_CHECK(call)                                                                          \
    do {                                                                                             \
        cudaError_t _e = (call);                                                                     \
        if (_e != cudaSuccess) {                                                                     \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +                \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(_e));      \
        }                                                                                            \
    } while (0)

#define Q4_CUBLAS_CHECK(call)                                                                        \
    do {                                                                                             \
        cublasStatus_t _s = (call);                                                                  \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                           \
            throw std::runtime_error(std::string("cuBLAS error at ") + __FILE__ + ":" +              \
                                     std::to_string(__LINE__) + ": code " + std::to_string((int)_s));\
        }                                                                                            \
    } while (0)

static void q4_bcast_cmd(TpNcclComm& tp_comm, const TpStepCmd& cmd,
                         const int32_t* toks = nullptr, int n_toks = 0,
                         const int32_t* slots = nullptr, int n_slots = 0,
                         const int32_t* pos = nullptr, int n_pos = 0) {
    std::vector<int32_t> vt(toks ? toks : nullptr, toks ? toks + n_toks : nullptr);
    std::vector<int32_t> vs(slots ? slots : nullptr, slots ? slots + n_slots : nullptr);
    std::vector<int32_t> vp(pos ? pos : nullptr, pos ? pos + n_pos : nullptr);
    tp_comm.ctrl.broadcast_cmd(cmd, vt, vs, vp);
}

/** Runs fn(i) for i in [0, n) on up to max_threads threads (the caller included) and rethrows the first error. */
template <typename Fn>
static void q4_parallel_for(int n, int max_threads, Fn fn) {
    const int nthreads = std::max(1, std::min(max_threads, n));
    std::atomic<int> next{0};
    std::exception_ptr err = nullptr;
    std::atomic<bool> failed{false};
    auto drain = [&]() {
        for (int i = next.fetch_add(1); i < n && !failed.load(); i = next.fetch_add(1)) {
            try {
                fn(i);
            } catch (...) {
                if (!failed.exchange(true)) err = std::current_exception();
            }
        }
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < nthreads; ++t) pool.emplace_back(drain);
    drain();
    for (auto& th : pool) th.join();
    if (err) std::rethrow_exception(err);
}

static double q4_ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

__global__ static void qwen4_bf16_add_inplace_kernel(__nv_bfloat16* dst, const __nv_bfloat16* src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

Qwen4Model::~Qwen4Model() {
    if (stream) cudaStreamSynchronize(stream);
    if (aux_stream) cudaStreamSynchronize(aux_stream);
    save_xstream_freq_profile();
    if (d_imatrix_moe) { cudaFree(d_imatrix_moe); d_imatrix_moe = nullptr; }
    if (d_imatrix_attn) { cudaFree(d_imatrix_attn); d_imatrix_attn = nullptr; }
    for (auto& sl : slots) {
        if (sl.d_vis_embeds) { cudaFree(sl.d_vis_embeds); sl.d_vis_embeds = nullptr; }
        if (sl.d_vis_pos) { cudaFree(sl.d_vis_pos); sl.d_vis_pos = nullptr; }
        if (sl.d_mrope_pos) { cudaFree(sl.d_mrope_pos); sl.d_mrope_pos = nullptr; }
        sl.vis_count = 0;
        sl.mrope_prompt_len = 0;
        sl.mrope_delta = 0;
    }
    for (auto& g : decode_graphs) {
        if (g) cudaGraphExecDestroy(g);
    }
    decode_graphs.clear();
    for (auto& g : stream_lin_pre_graphs) {
        if (g) cudaGraphExecDestroy(g);
    }
    stream_lin_pre_graphs.clear();
    for (auto& vg : verify_graphs) {
        for (auto& g : vg) {
            if (g) cudaGraphExecDestroy(g);
        }
    }
    verify_graphs.clear();
    for (auto& rg : rollback_graphs) {
        for (auto& g : rg) {
            if (g) cudaGraphExecDestroy(g);
        }
    }
    rollback_graphs.clear();
    for (auto& bvg : batch_verify_graphs) {
        for (auto& g : bvg) {
            if (g) cudaGraphExecDestroy(g);
        }
    }
    batch_verify_graphs.clear();
    for (auto& bsg : batch_sparse_graphs) {
        for (auto& g : bsg) {
            if (g) cudaGraphExecDestroy(g);
        }
    }
    batch_sparse_graphs.clear();
    tier_mgr.shutdown();
    moe_tier_pool.release();
    if (h_embed_pinned) { cudaFreeHost(h_embed_pinned); h_embed_pinned = nullptr; }
    if (h_ple_pinned) { cudaFreeHost(h_ple_pinned); h_ple_pinned = nullptr; }
    if (head_screen_state.h_meta_pinned) {
        cudaFreeHost(head_screen_state.h_meta_pinned);
        head_screen_state.h_meta_pinned = nullptr;
    }
    if (head_screen_state.h_packed_surv_pinned) {
        cudaFreeHost(head_screen_state.h_packed_surv_pinned);
        head_screen_state.h_packed_surv_pinned = nullptr;
    }
    if (head_screen_state.h_surv_logits_pinned) {
        cudaFreeHost(head_screen_state.h_surv_logits_pinned);
        head_screen_state.h_surv_logits_pinned = nullptr;
    }
    for (auto& lg : decode_loop_graphs) {
        if (lg.g0) cudaGraphExecDestroy(lg.g0);
        if (lg.g1) cudaGraphExecDestroy(lg.g1);
        if (lg.g2) cudaGraphExecDestroy(lg.g2);
        if (lg.grestore) cudaGraphExecDestroy(lg.grestore);
        if (lg.gcoda) cudaGraphExecDestroy(lg.gcoda);
    }
    decode_loop_graphs.clear();
    for (auto& tg : tiered_decode_graphs) {
        destroy_tiered_decode_graphs(tg);
    }
    tiered_decode_graphs.clear();
    tp_comm.shutdown();
    for (void* p : owned_allocs) {
        if (p) cudaFree(p);
    }
    owned_allocs.clear();
    if (xstream.spec_ev) cudaEventDestroy(xstream.spec_ev);
    for (void* p : xstream.pinned) {
        if (p) cudaFreeHost(p);
    }
    xstream.pinned.clear();
    for (void* p : owned_host_allocs) {
        if (p) cudaFreeHost(p);
    }
    owned_host_allocs.clear();
    for (void* p : owned_pageable_host_allocs) {
        if (p) std::free(p);
    }
    owned_pageable_host_allocs.clear();
    if (hicache_io_ev) { cudaEventDestroy(hicache_io_ev); hicache_io_ev = nullptr; }
    if (h_sampled_sums_pin) { cudaFreeHost(h_sampled_sums_pin); h_sampled_sums_pin = nullptr; }
    if (h_sampled_cands_pin) { cudaFreeHost(h_sampled_cands_pin); h_sampled_cands_pin = nullptr; }
    for (auto& kv : mxfp8_plan_cache) {
        if (kv.second.layoutA) cublasLtMatrixLayoutDestroy(kv.second.layoutA);
        if (kv.second.layoutB) cublasLtMatrixLayoutDestroy(kv.second.layoutB);
        if (kv.second.layoutD) cublasLtMatrixLayoutDestroy(kv.second.layoutD);
    }
    mxfp8_plan_cache.clear();
    if (mxfp8_desc) cublasLtMatmulDescDestroy(mxfp8_desc);
    if (cublas_lt) cublasLtDestroy(cublas_lt);
    if (cublas) cublasDestroy(cublas);
    if (join_ev) cudaEventDestroy(join_ev);
    if (fork_ev) cudaEventDestroy(fork_ev);
    if (aux_stream) cudaStreamDestroy(aux_stream);
    if (stream) cudaStreamDestroy(stream);
}

void* Qwen4Model::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    Q4_CUDA_CHECK(cudaMalloc(&p, bytes));
    owned_allocs.push_back(p);
    return p;
}

void* Qwen4Model::pinned_alloc(size_t bytes, bool mapped) {
    void* p = nullptr;
    Q4_CUDA_CHECK(cudaHostAlloc(&p, bytes, mapped ? cudaHostAllocMapped : cudaHostAllocDefault));
    xstream.pinned.push_back(p);
    return p;
}

void Qwen4Model::release_weight(const void* p) {
    if (p == nullptr || st.release_gpu(p)) return;
    auto it = std::find(owned_allocs.begin(), owned_allocs.end(), p);
    if (it == owned_allocs.end()) return;
    cudaFree(*it);
    owned_allocs.erase(it);
}

void* Qwen4Model::hicache_host_alloc(size_t bytes) {
    const size_t sz = std::max<size_t>(bytes, 64u);
    void* p = nullptr;
    if (hicache_host_pinned) {
        cudaError_t err = cudaHostAlloc(&p, sz, cudaHostAllocDefault);
        if (err == cudaSuccess && p) {
            struct PinnedGuard {
                void* ptr;
                ~PinnedGuard() { if (ptr) cudaFreeHost(ptr); }
            } guard{p};
            std::memset(p, 0, sz);
            owned_host_allocs.push_back(p);
            guard.ptr = nullptr;
            return p;
        }
        (void)cudaGetLastError();
        hicache_host_pinned = false;
        fprintf(stderr, "[warpgrid-qwen4] HiCache: cudaHostAlloc(%.1f MiB) fell back to pageable DDR5 RAM (%s)\n",
                (double)sz / (1024.0 * 1024.0), cudaGetErrorString(err));
    }
    p = std::calloc(1, sz);
    if (!p) throw std::bad_alloc();
    struct PageableGuard {
        void* ptr;
        ~PageableGuard() { if (ptr) std::free(ptr); }
    } guard{p};
    owned_pageable_host_allocs.push_back(p);
    guard.ptr = nullptr;
    return p;
}

Qwen4CudaSsdLayout Qwen4Model::build_ssd_layout() const {
    Qwen4CudaSsdLayout lay{};
    lay.fp8_kv = (kv_dtype == KvDtype::FP8);
    lay.n_full = cfg.num_full_layers();
    lay.n_lin = cfg.num_linear_layers();
    lay.kv_heads_loc = kv_heads_loc;
    lay.head_dim = cfg.head_dim;
    lay.hidden_size = cfg.hidden_size;
    lay.indexer_compress_ratio = cfg.indexer_compress_ratio;
    lay.indexer_head_dim = cfg.indexer_head_dim;
    lay.max_seq_len = max_seq_len;

    const size_t blk_kv_elems = (size_t)kKvBlockSize * (size_t)kv_heads_loc * (size_t)cfg.head_dim;
    const size_t blk_sc_elems = (size_t)kKvBlockSize * (size_t)kv_heads_loc;
    const size_t blk_idx_elems = (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * (size_t)cfg.indexer_head_dim;
    lay.blk_kv_bytes = (lay.fp8_kv ? sizeof(uint8_t) : sizeof(__nv_bfloat16)) * blk_kv_elems;
    lay.blk_sc_bytes = lay.fp8_kv ? (sizeof(float) * blk_sc_elems) : 0u;
    lay.blk_idx_bytes = sizeof(__nv_bfloat16) * blk_idx_elems;

    lay.conv_bytes = sizeof(__nv_bfloat16) * (size_t)(cfg.linear_conv_kernel_dim - 1) * (size_t)lin_conv_dim_loc;
    lay.ssm_bytes = sizeof(float) * (size_t)lin_vh_loc * (size_t)cfg.linear_key_head_dim * (size_t)cfg.linear_value_head_dim;
    lay.tail_bytes = sizeof(__nv_bfloat16) * (size_t)cfg.indexer_compress_ratio * (size_t)cfg.indexer_head_dim;
    lay.ple_tok_hist_bytes = sizeof(int64_t) * (size_t)(cfg.ngram_size - 1);
    const int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    lay.ple_conv_bytes = sizeof(__nv_bfloat16) * (size_t)ple_conv_state_len * (size_t)cfg.hc_count * (size_t)cfg.hidden_size;
    return lay;
}

Qwen4CudaHostPoolView Qwen4Model::build_host_pool_view(int snap_id) const {
    Qwen4CudaHostPoolView v{};
    const bool fp8_kv = (kv_dtype == KvDtype::FP8);
    const int n_full = cfg.num_full_layers();
    const int n_lin = cfg.num_linear_layers();
    v.kv_k.resize(n_full);
    v.kv_v.resize(n_full);
    v.kv_idx.resize(n_full);
    if (fp8_kv) {
        v.kv_k_scale.resize(n_full);
        v.kv_v_scale.resize(n_full);
    }
    for (int fi = 0; fi < n_full; ++fi) {
        if (fp8_kv) {
            v.kv_k[fi] = reinterpret_cast<uint8_t*>(kv_pool_k_fp8[fi]);
            v.kv_v[fi] = reinterpret_cast<uint8_t*>(kv_pool_v_fp8[fi]);
            v.kv_k_scale[fi] = reinterpret_cast<uint8_t*>(kv_pool_k_scale[fi]);
            v.kv_v_scale[fi] = reinterpret_cast<uint8_t*>(kv_pool_v_scale[fi]);
        } else {
            v.kv_k[fi] = reinterpret_cast<uint8_t*>(kv_pool_k[fi]);
            v.kv_v[fi] = reinterpret_cast<uint8_t*>(kv_pool_v[fi]);
        }
        v.kv_idx[fi] = reinterpret_cast<uint8_t*>(kv_pool_idx_comp_k[fi]);
    }
    const auto& sn = snapshots[snap_id];
    v.snap_pos = sn.pos;
    v.snap_lin_conv.resize(n_lin);
    v.snap_lin_ssm.resize(n_lin);
    for (int li = 0; li < n_lin; ++li) {
        v.snap_lin_conv[li] = reinterpret_cast<uint8_t*>(sn.lin_conv_state[li]);
        v.snap_lin_ssm[li] = reinterpret_cast<uint8_t*>(sn.lin_ssm_state[li]);
    }
    v.snap_idx_tail.resize(n_full);
    for (int fi = 0; fi < n_full; ++fi) {
        v.snap_idx_tail[fi] = reinterpret_cast<uint8_t*>(sn.idx_k_tail[fi]);
    }
    v.snap_ple_tok_hist = reinterpret_cast<uint8_t*>(sn.ple_tok_hist);
    v.snap_ple_conv = reinterpret_cast<uint8_t*>(sn.ple_conv_state);
    return v;
}

Qwen4Nvfp4Weight Qwen4Model::quantize_nvfp4(const __nv_bfloat16* w_bf16, int N, int K, bool force) {
    Qwen4Nvfp4Weight q;
    if ((!fast_fp8 && !force) || !w_bf16 || (K % 16) != 0) return q;
    q.N = N;
    q.K = K;
    q.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 2)));
    q.sc  = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 16)));
    launch_quantize_bf16_to_nvfp4(w_bf16, q.fp4, q.sc, N, K, stream);
    return q;
}

Qwen4Mxfp8Weight Qwen4Model::quantize_mxfp8(const __nv_bfloat16* w_bf16, int N, int K) {
    Qwen4Mxfp8Weight q;
    if (!fast_fp8 || !has_blackwell_tc || !w_bf16 || (K % 128) != 0) return q;
    int N_pad = ((N + 15) / 16) * 16;
    int N_s_pad = ((N_pad + 127) / 128) * 128;
    int K_s = K / 32;
    q.N = N;
    q.N_pad = N_pad;
    q.K = K;
    q.fp8 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N_pad * K));
    q.sc  = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N_s_pad * K_s));
    launch_quantize_bf16_to_mxfp8(w_bf16, q.fp8, q.sc, N, N_pad, K, stream);
    return q;
}

void Qwen4Model::gemm_mxfp8(int M, const Qwen4Mxfp8Weight& W, const __nv_bfloat16* A, __nv_bfloat16* C,
                            bool reuse_quant_x, const uint8_t* ext_x, const uint8_t* ext_sc) {
    int M_pad = ((M + 15) / 16) * 16;
    int N_pad = W.N_pad;
    int K = W.K;
    const uint8_t* bx = ext_x ? ext_x : d_mxfp8_x;
    const uint8_t* bsc = ext_sc ? ext_sc : d_mxfp8_sc;
    if (!reuse_quant_x && !ext_x) {
        launch_quantize_bf16_to_mxfp8(A, d_mxfp8_x, d_mxfp8_sc, M, M_pad, K, stream);
    }
    Q4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        mxfp8_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W.sc, sizeof(W.sc)));
    Q4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        mxfp8_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &bsc, sizeof(bsc)));

    uint64_t key = ((uint64_t)M_pad << 32) | ((uint64_t)N_pad << 16) | (uint64_t)K;
    auto it = mxfp8_plan_cache.find(key);
    if (it == mxfp8_plan_cache.end()) {
        Mxfp8Plan plan;
        Q4_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layoutA, CUDA_R_8F_E4M3, K, N_pad, K));
        Q4_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layoutB, CUDA_R_8F_E4M3, K, M_pad, K));
        Q4_CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&plan.layoutD, CUDA_R_16BF, N_pad, M_pad, N_pad));
        cublasLtMatmulPreference_t pref;
        Q4_CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        size_t ws_bytes = kLtWorkspaceBytes;
        Q4_CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t heur;
        int returned = 0;
        Q4_CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            cublas_lt, mxfp8_desc, plan.layoutA, plan.layoutB, plan.layoutD, plan.layoutD,
            pref, 1, &heur, &returned));
        cublasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            cublasLtMatrixLayoutDestroy(plan.layoutA);
            cublasLtMatrixLayoutDestroy(plan.layoutB);
            cublasLtMatrixLayoutDestroy(plan.layoutD);
            throw std::runtime_error("cuBLASLt Qwen4 MXFP8: no heuristic found");
        }
        plan.algo = heur.algo;
        it = mxfp8_plan_cache.emplace(key, plan).first;
    }

    const Mxfp8Plan& plan = it->second;
    float alpha = 1.0f, beta = 0.0f;
    Q4_CUBLAS_CHECK(cublasLtMatmul(
        cublas_lt, mxfp8_desc, &alpha,
        W.fp8, plan.layoutA, bx, plan.layoutB,
        &beta, C, plan.layoutD, C, plan.layoutD,
        &plan.algo, d_lt_workspace, kLtWorkspaceBytes, stream));
}

void Qwen4Model::gemm_bf16(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C) {
    if (M == 1 && (K % 8) == 0) {
        launch_qwen4_bf16_gemv(A, B, C, N, K, stream);
        return;
    }
    if (M >= 2 && M <= 4 && N >= 64 && (K % 8) == 0) {
        launch_qwen4_bf16_gemm_small_m_wide(A, B, C, M, N, K, stream);
        return;
    }
    if (M >= 2 && M <= (num_sms <= 64 ? 16 : 8) && N <= 256 && (K % 8) == 0) {
        launch_qwen4_bf16_gemm_small_mn(A, B, C, M, N, K, stream);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    Q4_CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B, CUDA_R_16BF, K,
        A, CUDA_R_16BF, K,
        &beta,
        C, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void Qwen4Model::run_dense_nvfp4_tc_slice(
    int M, int N, int K, const __nv_bfloat16* A,
    const uint8_t* w_fp4, const uint8_t* w_sc, float gs,
    __nv_bfloat16* C, int ldc) {
    float alpha = gs, beta = 0.0f;
    if (tc_dtype == TcDtype::BF16) {
        auto* W_bf16 = reinterpret_cast<__nv_bfloat16*>(d_dense_dequant_scratch);
        launch_qwen4_dequant_nvfp4_to_bf16(w_fp4, w_sc, W_bf16, N, K, stream);
        Q4_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            W_bf16, CUDA_R_16BF, K,
            A, CUDA_R_16BF, K,
            &beta,
            C, CUDA_R_16BF, ldc,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (tc_dtype == TcDtype::FP16) {
        auto* W_fp16 = reinterpret_cast<__half*>(d_dense_dequant_scratch);
        auto* A_fp16 = reinterpret_cast<__half*>(d_dense_act_scratch);
        launch_qwen4_dequant_nvfp4_to_fp16(w_fp4, w_sc, W_fp16, N, K, stream);
        Q4_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            W_fp16, CUDA_R_16F, K,
            A_fp16, CUDA_R_16F, K,
            &beta,
            reinterpret_cast<float*>(C), CUDA_R_32F, ldc,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        auto* W_f32 = reinterpret_cast<float*>(d_dense_dequant_scratch);
        auto* A_f32 = reinterpret_cast<float*>(d_dense_act_scratch);
        launch_qwen4_dequant_nvfp4_to_f32(w_fp4, w_sc, W_f32, N, K, stream);
        Q4_CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha,
            W_f32, CUDA_R_32F, K,
            A_f32, CUDA_R_32F, K,
            &beta,
            reinterpret_cast<float*>(C), CUDA_R_32F, ldc,
            CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

void Qwen4Model::linear_proj(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B_bf16,
                             const Qwen4Nvfp4Weight& B_fp4, __nv_bfloat16* C,
                             const Qwen4Mxfp8Weight* B_mxfp8, bool reuse_quant_x) {
    // Pre-quantized NVFP4 dense weight (or explicit custom global_scale): SPEC-14A unlocked TC,
    // sm_87 scaled LUT GEMV (stream_experts), or exact FP32-acc GS GEMM.
    // On-the-fly quantized weights (launch_quantize_bf16_to_nvfp4) carry kNvfp4ScaleBoost even when
    // B_bf16 is released (nullptr), so they must stay on launch_nvfp4_w4a16_gemm.
    if (B_fp4.fp4 && (B_fp4.prequant || B_fp4.has_custom_gs || B_fp4.global_scale != 1.0f)) {
        const bool is_dual = (B_fp4.split_row > 0 && B_fp4.split_row < N);
        const int n1 = is_dual ? B_fp4.split_row : N;
        const int n2 = is_dual ? (N - B_fp4.split_row) : 0;
        const size_t max_slice_elems = static_cast<size_t>(std::max(n1, n2)) * static_cast<size_t>(K);
        const bool act_out_ok = (tc_dtype == TcDtype::BF16) ||
            (d_dense_act_scratch != nullptr && d_dense_out_f32 != nullptr &&
             (size_t)M * (size_t)K <= dense_act_max_elems &&
             (size_t)M * (size_t)N <= dense_out_max_elems);
        const int tc_min_m = 16;
        if (tc_dtype != TcDtype::OFF && M >= tc_min_m && d_dense_dequant_scratch != nullptr &&
            max_slice_elems <= dense_dequant_max_elems && act_out_ok) {
            if (tc_dtype == TcDtype::BF16) {
                run_dense_nvfp4_tc_slice(M, n1, K, A, B_fp4.fp4, B_fp4.sc, B_fp4.global_scale, C, N);
                if (is_dual) {
                    run_dense_nvfp4_tc_slice(
                        M, n2, K, A,
                        B_fp4.fp4 + (size_t)n1 * (size_t)(K >> 1),
                        B_fp4.sc  + (size_t)n1 * (size_t)(K >> 4),
                        B_fp4.global_scale_2,
                        C + n1, N);
                }
            } else {
                if (tc_dtype == TcDtype::FP16) {
                    launch_qwen4_bf16_to_fp16(A, reinterpret_cast<__half*>(d_dense_act_scratch), M * K, stream);
                } else {
                    launch_qwen4_bf16_to_f32(A, reinterpret_cast<float*>(d_dense_act_scratch), M * K, stream);
                }
                run_dense_nvfp4_tc_slice(
                    M, n1, K, A, B_fp4.fp4, B_fp4.sc, B_fp4.global_scale,
                    reinterpret_cast<__nv_bfloat16*>(d_dense_out_f32), N);
                if (is_dual) {
                    run_dense_nvfp4_tc_slice(
                        M, n2, K, A,
                        B_fp4.fp4 + (size_t)n1 * (size_t)(K >> 1),
                        B_fp4.sc  + (size_t)n1 * (size_t)(K >> 4),
                        B_fp4.global_scale_2,
                        reinterpret_cast<__nv_bfloat16*>(d_dense_out_f32 + n1), N);
                }
                launch_qwen4_f32_to_bf16(d_dense_out_f32, C, M * N, stream);
            }
        } else if (stream_experts && !is_dual && M <= 32) {
            launch_qwen4_nvfp4_w4a16_scaled(A, B_fp4.fp4, B_fp4.sc, B_fp4.global_scale, C, M, N, K, stream);
        } else {
            launch_qwen4_nvfp4_gs_gemm(A, B_fp4.fp4, B_fp4.sc, B_fp4.global_scale, C, M, N, K, stream,
                                       B_fp4.split_row, B_fp4.global_scale_2);
        }
        return;
    }
    if (fast_fp8 && has_blackwell_tc && B_mxfp8 && B_mxfp8->fp8 && B_mxfp8->N == B_mxfp8->N_pad && M >= 33) {
        gemm_mxfp8(M, *B_mxfp8, A, C, reuse_quant_x);
    } else if (B_fp4.fp4 && has_blackwell_tc && M >= 32 && M <= 192 && (K % 128) == 0) {
        launch_nvfp4_w4a4_gemm(A, B_fp4.fp4, B_fp4.sc, C, nullptr, M, N, K, stream);
    } else if (B_fp4.fp4 && has_blackwell_tc &&
               M >= (num_sms >= 128 ? 8 : 9) && M <= 31 && (K % 128) == 0 && (N % 32) == 0 && K <= 8192) {
        launch_qwen4_nvfp4_w4a4_small_gemm(A, B_fp4.fp4, B_fp4.sc, C, M, N, K, stream);
    } else if (B_fp4.fp4 && (M <= 32 || (M <= 64 && (K % 32) == 0))) {
        launch_nvfp4_w4a16_gemm(A, B_fp4.fp4, B_fp4.sc, C, nullptr, M, N, K, stream);
    } else if (B_bf16 != nullptr) {
        gemm_bf16(M, N, K, A, B_bf16, C);
    } else if (fast_fp8 && B_fp4.fp4) {
        for (int m0 = 0; m0 < M; m0 += 32) {
            const int rows = std::min(32, M - m0);
            launch_nvfp4_w4a16_gemm(A + (size_t)m0 * K, B_fp4.fp4, B_fp4.sc, C + (size_t)m0 * N, nullptr, rows, N, K, stream);
        }
    } else {
        throw std::runtime_error("Qwen4 linear_proj: weight has neither BF16 nor NVFP4 data");
    }
}

void Qwen4Model::compute_lm_head_logits(int M, const __nv_bfloat16* A, __nv_bfloat16* C) {
    if (lm_head_w != nullptr || lm_head_fp4.fp4 != nullptr) {
        linear_proj(M, cfg.vocab_size, cfg.hidden_size, A, lm_head_w, lm_head_fp4, C);
        return;
    }
    if (!head_screen_state.host_offload || head_screen_state.h_lm_head_bf16.empty() || !head_screen_state.d_chunk_bf16) {
        throw std::runtime_error("Qwen4Model::compute_lm_head_logits: lm_head weights unavailable");
    }
    // Safe chunked BF16 fallback for sampling/batch/fallback when lm_head BF16 lives in Host RAM.
    const int V = cfg.vocab_size;
    const int K = cfg.hidden_size;
    const int chunk_rows = head_screen_state.chunk_rows;
    for (int r0 = 0; r0 < V; r0 += chunk_rows) {
        const int nr = std::min(chunk_rows, V - r0);
        const size_t bytes = static_cast<size_t>(nr) * static_cast<size_t>(K) * sizeof(uint16_t);
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            head_screen_state.d_chunk_bf16,
            head_screen_state.h_lm_head_bf16.data() + static_cast<size_t>(r0) * static_cast<size_t>(K),
            bytes, cudaMemcpyHostToDevice, stream));
        if (M == 1) {
            launch_qwen4_bf16_gemv(A, head_screen_state.d_chunk_bf16, C + r0, nr, K, stream);
        } else {
            // Compute [M, nr] with strided output into C[m, r0..r0+nr)
            const float alpha = 1.0f, beta = 0.0f;
            Q4_CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                nr, M, K,
                &alpha,
                head_screen_state.d_chunk_bf16, CUDA_R_16BF, K,
                A, CUDA_R_16BF, K,
                &beta,
                C + r0, CUDA_R_16BF, V,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
    }
}

int32_t Qwen4Model::compute_lm_head_greedy_screened(const __nv_bfloat16* last_h) {
    auto& hs = head_screen_state;
    const int V = cfg.vocab_size;
    const int K = cfg.hidden_size;
    constexpr int S_max = Qwen4HeadScreenState::kMaxSurvivors;
    ++hs.stats.calls;

    // Pass 0 + 1 + 2: Certified Q6_G64 or Q8 screening on GPU
    if (hs.bits == 6) {
        launch_qwen4_head_screen_q6_g64(
            last_h, hs.d_q6, hs.d_scale_f16, hs.d_err_l2,
            hs.d_yhat, hs.d_x_norm, hs.d_lmax_ord,
            hs.d_survivors, hs.d_surv_count, hs.d_nonfinite,
            V, K, S_max, stream);
    } else {
        launch_qwen4_lm_head_q8_screen(
            last_h, hs.d_q, hs.d_scale, hs.d_err_l2,
            hs.d_yhat, hs.d_x_norm, hs.d_lmax_ord,
            hs.d_survivors, hs.d_surv_count, hs.d_nonfinite,
            V, K, S_max, stream);
    }

    if (!hs.host_offload) {
        // VRAM mode: exact BF16 refinement (or early-exit if |S|==1) runs entirely on GPU!
        launch_qwen4_lm_head_screen_refine_vram(
            last_h, lm_head_w,
            hs.d_survivors, hs.d_surv_count, hs.d_nonfinite,
            hs.d_surv_logits, d_argmax, hs.d_need_fallback,
            K, S_max, stream);
        Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[0], hs.d_need_fallback, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[1], hs.d_surv_count,    sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[2], d_argmax,           sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        const int32_t need_fb = hs.h_meta_pinned[0];
        const int32_t sc = hs.h_meta_pinned[1];
        if (need_fb == 0 && sc >= 1 && sc <= S_max) {
            hs.stats.survivors_sum += static_cast<uint64_t>(sc);
            if (sc == 1) ++hs.stats.early_exit_1;
            else ++hs.stats.refined_multi;
            return hs.h_meta_pinned[2];
        }
    } else {
        // Host-offload mode: copy survivor count + nonfinite + up to S_max survivor indices (<= 2 KiB D2H)
        Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[0], hs.d_nonfinite,  sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[1], hs.d_surv_count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[4], hs.d_survivors,  sizeof(int32_t) * S_max, cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        const int32_t nf = hs.h_meta_pinned[0];
        const int32_t sc = hs.h_meta_pinned[1];
        if (nf == 0 && sc == 1) {
            hs.stats.survivors_sum += 1;
            ++hs.stats.early_exit_1;
            return hs.h_meta_pinned[4];
        }
        if (nf == 0 && sc >= 2 && sc <= S_max) {
            hs.stats.survivors_sum += static_cast<uint64_t>(sc);
            ++hs.stats.refined_multi;
            const size_t row_elems = static_cast<size_t>(K);
            for (int i = 0; i < sc; ++i) {
                const int32_t r = hs.h_meta_pinned[4 + i];
                std::memcpy(
                    hs.h_packed_surv_pinned + static_cast<size_t>(i) * row_elems,
                    hs.h_lm_head_bf16.data() + static_cast<size_t>(r) * row_elems,
                    row_elems * sizeof(uint16_t));
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                hs.d_packed_surv_bf16, hs.h_packed_surv_pinned,
                static_cast<size_t>(sc) * row_elems * sizeof(uint16_t),
                cudaMemcpyHostToDevice, stream));
            launch_qwen4_lm_head_screen_refine_packed(
                last_h, hs.d_packed_surv_bf16, hs.d_survivors, sc,
                hs.d_surv_logits, d_argmax, K, stream);
            int32_t tok = 0;
            Q4_CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            return tok;
        }
    }

    // Fail-closed exact fallback (non-finite input, 0 survivors, or |S| > S_max)
    ++hs.stats.fallbacks;
    hs.stats.survivors_sum += static_cast<uint64_t>(V);
    compute_lm_head_logits(1, last_h, d_logits);
    launch_qwen4_argmax(d_logits, V, d_argmax, stream);
    int32_t tok = 0;
    Q4_CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    return tok;
}

bool Qwen4Model::compute_lm_head_sampled_screened_dist(
    const __nv_bfloat16* last_h, float temp, float top_p,
    int32_t bias_tok, float bias_val, int top_k, float min_p,
    const std::vector<std::pair<int32_t, float>>* dry_penalties,
    std::vector<std::pair<double, int32_t>>& out_dist) {
    out_dist.clear();
    auto& hs = head_screen_state;
    if (!hs.active || !(temp > 0.0f) || !std::isfinite(temp)) return false;
    const bool tail_mass_mode = (top_k <= 0 && min_p <= 0.0f);
    if (tail_mass_mode && !(top_p < 1.0f)) return false;

    const int V = cfg.vocab_size;
    const int K = cfg.hidden_size;
    constexpr int S_max = Qwen4HeadScreenState::kMaxSurvivors;

    const bool has_bias = (bias_tok >= 0 && bias_tok < V && bias_val != 0.0f);
    if (has_bias && !std::isfinite(bias_val)) return false;

    // Validate DRY contract (all penalties must be finite and non-negative; otherwise fail closed).
    float max_dry_pen = 0.0f;
    uint64_t demoted_extra = (has_bias && bias_val < 0.0f) ? 1ULL : 0ULL;
    if (dry_penalties != nullptr) {
        for (const auto& kv : *dry_penalties) {
            if (!std::isfinite(kv.second) || kv.second < 0.0f) {
                return false;
            }
            if (kv.second > max_dry_pen) max_dry_pen = kv.second;
        }
        demoted_extra += static_cast<uint64_t>(dry_penalties->size());
    }
    const int top_k_eff = (top_k > 0)
        ? static_cast<int>(std::min<uint64_t>(
              static_cast<uint64_t>(V),
              static_cast<uint64_t>(top_k) + demoted_extra))
        : 0;
    const float neg_bias_shift = (has_bias && bias_val < 0.0f) ? (-bias_val) : 0.0f;
    const float dry_lmax_shift = max_dry_pen + neg_bias_shift;
    if (!std::isfinite(dry_lmax_shift)) return false;
    const int32_t force_tok = has_bias ? bias_tok : -1;

    ++hs.stats.calls;

    if (hs.bits == 6) {
        launch_qwen4_head_screen_q6_g64_sampled(
            last_h, hs.d_q6, hs.d_scale_f16, hs.d_err_l2,
            hs.d_yhat, hs.d_x_norm, hs.d_lmax_ord,
            hs.d_hist, hs.d_thresh_f32, hs.d_lmax_safe_f32, hs.d_pruned_mass_ub,
            hs.d_need_fallback,
            hs.d_survivors, hs.d_surv_count, hs.d_nonfinite,
            V, K, S_max, temp, top_p, top_k_eff, min_p, dry_lmax_shift, force_tok, stream);
    } else {
        launch_qwen4_lm_head_q8_screen_sampled(
            last_h, hs.d_q, hs.d_scale, hs.d_err_l2,
            hs.d_yhat, hs.d_x_norm, hs.d_lmax_ord,
            hs.d_hist, hs.d_thresh_f32, hs.d_lmax_safe_f32, hs.d_pruned_mass_ub,
            hs.d_need_fallback,
            hs.d_survivors, hs.d_surv_count, hs.d_nonfinite,
            V, K, S_max, temp, top_p, top_k_eff, min_p, dry_lmax_shift, force_tok, stream);
    }

    Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[0], hs.d_nonfinite, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[1], hs.d_surv_count, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[2], hs.d_need_fallback, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_meta_pinned[4], hs.d_survivors, sizeof(int32_t) * S_max, cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_surv_logits_pinned[S_max], hs.d_pruned_mass_ub, sizeof(float), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(&hs.h_surv_logits_pinned[S_max + 1], hs.d_thresh_f32, sizeof(float), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t nf = hs.h_meta_pinned[0];
    const int32_t sc = hs.h_meta_pinned[1];
    const bool tail_tightened = (hs.h_meta_pinned[2] != 0);
    const double pruned_mass_ub = static_cast<double>(hs.h_surv_logits_pinned[S_max]);
    const float tail_tau = hs.h_surv_logits_pinned[S_max + 1];
    const int min_req = (top_k > 0 && !tail_tightened) ? std::min(top_k, V) : 1;

    if (nf == 0 && sc >= min_req && sc <= S_max && std::isfinite(pruned_mass_ub) && pruned_mass_ub >= 0.0) {
        if (!hs.host_offload) {
            launch_qwen4_lm_head_screen_refine_vram_logits(
                last_h, lm_head_w, hs.d_survivors, sc, hs.d_surv_logits, K, stream);
        } else {
            const size_t row_elems = static_cast<size_t>(K);
            for (int i = 0; i < sc; ++i) {
                const int32_t r = hs.h_meta_pinned[4 + i];
                std::memcpy(
                    hs.h_packed_surv_pinned + static_cast<size_t>(i) * row_elems,
                    hs.h_lm_head_bf16.data() + static_cast<size_t>(r) * row_elems,
                    row_elems * sizeof(uint16_t));
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                hs.d_packed_surv_bf16, hs.h_packed_surv_pinned,
                static_cast<size_t>(sc) * row_elems * sizeof(uint16_t),
                cudaMemcpyHostToDevice, stream));
            launch_qwen4_lm_head_screen_refine_packed_logits(
                last_h, hs.d_packed_surv_bf16, sc, hs.d_surv_logits, K, stream);
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            hs.h_surv_logits_pinned, hs.d_surv_logits,
            static_cast<size_t>(sc) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

        bool certified_ok = false;
        out_dist = screen::build_filtered_distribution_from_survivors(
            hs.h_meta_pinned + 4, hs.h_surv_logits_pinned, sc,
            V, temp, top_p, top_k, min_p, bias_tok, bias_val, dry_penalties,
            pruned_mass_ub, certified_ok, tail_tightened, tail_tau);
        if (certified_ok && !out_dist.empty()) {
            hs.stats.survivors_sum += static_cast<uint64_t>(sc);
            if (sc == 1) ++hs.stats.early_exit_1;
            else ++hs.stats.refined_multi;
            return true;
        }
    }

    // Fail-closed: caller executes exact full-vocab BF16 logits without advancing RNG.
    out_dist.clear();
    ++hs.stats.fallbacks;
    hs.stats.survivors_sum += static_cast<uint64_t>(V);
    return false;
}

bool Qwen4Model::compute_lm_head_sampled_screened(
    const __nv_bfloat16* last_h, float temp, float top_p, std::mt19937& rng,
    int32_t bias_tok, float bias_val, int top_k, float min_p,
    const std::vector<std::pair<int32_t, float>>* dry_penalties, int32_t& out_tok) {
    std::vector<std::pair<double, int32_t>> dist;
    if (!compute_lm_head_sampled_screened_dist(
            last_h, temp, top_p, bias_tok, bias_val, top_k, min_p, dry_penalties, dist)) {
        return false;
    }
    out_tok = sample_from_distribution(dist, rng);
    return true;
}

void Qwen4Model::ngram_observe(int slot_id, int start_pos, const int32_t* h_tokens, int count) {
    if (!spec_ngram || df2.loaded || !h_tokens || count <= 0) return;
    if (slot_id < 0 || slot_id >= static_cast<int>(ngram_drafters.size())) return;
    ngram_drafters[static_cast<size_t>(slot_id)].observe(start_pos, h_tokens, count);
}

void Qwen4Model::print_ngram_stats() const {
    if (!spec_ngram || df2.loaded || ngram_drafters.empty()) return;
    uint64_t lookups = 0, hits = 0, misses = 0, gated = 0, drafted = 0, accepted = 0, steps = 0;
    uint64_t ord[7] = {};
    for (const auto& d : ngram_drafters) {
        const auto& s = d.stats();
        lookups += s.lookups;
        hits += s.hits;
        misses += s.misses;
        gated += s.gated_skips;
        drafted += s.drafted_tokens;
        accepted += s.accepted_tokens;
        steps += s.verify_steps;
        for (int o = 2; o <= 6; ++o) ord[o] += s.order_hits[o];
    }
    if (lookups == 0) return;
    fprintf(stderr,
            "[warpgrid-qwen4] SPEC-21 N-gram stats: lookups=%llu hits=%llu (%.1f%%) misses=%llu gated=%llu | "
            "verify_steps=%llu accept=%llu/%llu (%.1f%%) | orders[2..6]=%llu/%llu/%llu/%llu/%llu\n",
            (unsigned long long)lookups, (unsigned long long)hits,
            100.0 * (double)hits / (double)lookups,
            (unsigned long long)misses, (unsigned long long)gated,
            (unsigned long long)steps, (unsigned long long)accepted, (unsigned long long)drafted,
            drafted > 0 ? (100.0 * (double)accepted / (double)drafted) : 0.0,
            (unsigned long long)ord[2], (unsigned long long)ord[3], (unsigned long long)ord[4],
            (unsigned long long)ord[5], (unsigned long long)ord[6]);
}

void Qwen4Model::linear_proj_on_stream(int M, int N, int K, const __nv_bfloat16* A, const __nv_bfloat16* B_bf16,
                                       const Qwen4Nvfp4Weight& B_fp4, __nv_bfloat16* C, cudaStream_t s) {
    if (!B_fp4.fp4 && !B_bf16) {
        throw std::runtime_error("Qwen4Model::linear_proj_on_stream: both B_fp4 and B_bf16 weights are null");
    }
    if (B_fp4.fp4 && (B_fp4.prequant || B_fp4.has_custom_gs || B_fp4.global_scale != 1.0f)) {
        const bool is_dual = (B_fp4.split_row > 0 && B_fp4.split_row < N);
        if (stream_experts && !is_dual) {
            launch_qwen4_nvfp4_w4a16_scaled(A, B_fp4.fp4, B_fp4.sc, B_fp4.global_scale, C, M, N, K, s);
        } else {
            launch_qwen4_nvfp4_gs_gemm(A, B_fp4.fp4, B_fp4.sc, B_fp4.global_scale, C, M, N, K, s,
                                       B_fp4.split_row, B_fp4.global_scale_2);
        }
    } else if (B_fp4.fp4) {
        launch_nvfp4_w4a16_gemm(A, B_fp4.fp4, B_fp4.sc, C, nullptr, M, N, K, s);
    } else if (M == 1) {
        launch_qwen4_bf16_gemv(A, B_bf16, C, N, K, s);
    } else {
        launch_qwen4_bf16_gemm_small_mn(A, B_bf16, C, M, N, K, s);
    }
}

void Qwen4Model::run_embed_lookup(const int32_t* h_tokens, int T) {
    const int D = cfg.hidden_size;
    if (!nvme_embed_active) {
        launch_qwen4_embed(embed_w, d_tokens, d_embed, T, D, stream);
        return;
    }
    const size_t row_bytes = (size_t)D * sizeof(uint16_t);
    for (int t = 0; t < T; ++t) {
        int32_t tid = h_tokens[t];
        if (tid < 0 || tid >= cfg.vocab_size) tid = 0;
        uint8_t* dst = reinterpret_cast<uint8_t*>(h_embed_pinned + (size_t)t * D);
        if (embed_mmap_ptr) {
            std::memcpy(dst, embed_mmap_ptr + (size_t)tid * row_bytes, row_bytes);
        } else {
            st.pread_slice("model.language_model.embed_tokens.weight", (size_t)tid * row_bytes, dst, row_bytes);
        }
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_embed, h_embed_pinned, (size_t)T * row_bytes, cudaMemcpyHostToDevice, stream));
}

void Qwen4Model::run_ple_ngram_lookup_single(const Qwen4PLEWeights& ple, const int32_t* h_tokens, int T, int slot_id) {
    if (!ple.nvme_mode) {
        launch_qwen4_ple_ngram_lookup(
            d_tokens, T, cfg.eos_token_id, slots[slot_id].ple_tok_hist,
            ple.d_layer_multipliers, ple.d_head_vocab_sizes, ple.d_head_offsets,
            ple.d_shard_ptrs, ple.rows_per_shard, ple.ngram_weight_scale,
            d_ple_emb, stream);
        return;
    }
    if (slot_id < 0 || slot_id >= (int)h_ple_tok_hist.size()) {
        throw std::invalid_argument("run_ple_ngram_lookup_single: slot_id out of bounds");
    }
    auto& hist = h_ple_tok_hist[slot_id];
    if (ple.offload) {
        if (!ple.offload->lookup_and_dequant_to_bf16(
                h_tokens, T, cfg.eos_token_id, hist.data(), slot_id, 0, d_ple_emb, stream)) {
            throw std::runtime_error("run_ple_ngram_lookup_single: PLE offload lookup failed");
        }
        if (T >= 2) {
            hist[0] = (int64_t)h_tokens[T - 2];
            hist[1] = (int64_t)h_tokens[T - 1];
        } else if (T == 1) {
            hist[0] = hist[1];
            hist[1] = (int64_t)h_tokens[0];
        }
        return;
    }
    auto get_hist = [&](int idx) -> int64_t {
        if (idx < 2) return hist[idx];
        return (int64_t)h_tokens[idx - 2];
    };
    uint8_t row_fp8[128];
    for (int t = 0; t < T; ++t) {
        int cur_idx = t + 2;
        int64_t s0 = get_hist(cur_idx);
        int64_t prev1 = get_hist(cur_idx - 1);
        int64_t prev2 = get_hist(cur_idx - 2);
        int64_t s1 = (prev1 == (int64_t)cfg.eos_token_id) ? (int64_t)cfg.eos_token_id : prev1;
        int64_t s2 = (prev1 == (int64_t)cfg.eos_token_id || prev2 == (int64_t)cfg.eos_token_id)
                         ? (int64_t)cfg.eos_token_id : prev2;
        int64_t m01 = (s0 * ple.h_layer_multipliers[0]) ^ (s1 * ple.h_layer_multipliers[1]);
        int64_t m2  = s2 * ple.h_layer_multipliers[2];
        uint16_t* out_t = h_ple_pinned + (size_t)t * 2048;
        for (int h = 0; h < 16; ++h) {
            int64_t mixed = (h >= 8) ? (m01 ^ m2) : m01;
            int64_t vs = ple.h_head_vocab_sizes[h];
            if (vs <= 0 || ple.rows_per_shard <= 0) {
                throw std::runtime_error("run_ple_ngram_lookup_single: invalid PLE head vocab size or rows_per_shard");
            }
            int64_t r = mixed % vs;
            if (r < 0) r += vs;
            int64_t global_row = r + ple.h_head_offsets[h];
            int64_t shard = global_row / ple.rows_per_shard;
            int64_t local_row = global_row % ple.rows_per_shard;
            if (global_row < 0 || shard < 0 || shard >= (int64_t)ple.shard_names.size() ||
                local_row < 0 || local_row >= ple.shard_rows[(size_t)shard]) {
                throw std::out_of_range("run_ple_ngram_lookup_single: PLE shard/row index out of range");
            }
            const uint8_t* src = nullptr;
            if (ple.shard_mmaps[(size_t)shard]) {
                src = ple.shard_mmaps[(size_t)shard] + (size_t)local_row * 128;
            } else {
                st.pread_slice(ple.shard_names[(size_t)shard], (size_t)local_row * 128, row_fp8, 128);
                src = row_fp8;
            }
            uint16_t* dst = out_t + h * 128;
            for (int d = 0; d < 128; ++d) {
                dst[d] = ple.fp8_to_bf16_lut[src[d]];
            }
        }
    }
    if (T >= 2) {
        hist[0] = (int64_t)h_tokens[T - 2];
        hist[1] = (int64_t)h_tokens[T - 1];
    } else if (T == 1) {
        hist[0] = hist[1];
        hist[1] = (int64_t)h_tokens[0];
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_pinned, (size_t)T * 2048 * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
}

void Qwen4Model::run_ple_ngram_lookup_batch(const Qwen4PLEWeights& ple, const int32_t* h_tokens, const int32_t* h_slots, int B, int L) {
    if (!ple.nvme_mode) {
        launch_qwen4_ple_ngram_lookup_batch(
            d_tokens, B, L, cfg.eos_token_id, d_batch_ple_hist_ptrs,
            ple.d_layer_multipliers, ple.d_head_vocab_sizes, ple.d_head_offsets,
            ple.d_shard_ptrs, ple.rows_per_shard, ple.ngram_weight_scale,
            d_ple_emb, stream);
        return;
    }
    if (ple.offload) {
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            if (sid < 0 || sid >= (int)h_ple_tok_hist.size()) {
                throw std::invalid_argument("run_ple_ngram_lookup_batch: slot_id out of bounds");
            }
            auto& hist = h_ple_tok_hist[sid];
            const int32_t* toks_b = h_tokens + (size_t)b * L;
            if (!ple.offload->lookup_and_dequant_to_bf16(
                    toks_b, L, cfg.eos_token_id, hist.data(), sid, 0,
                    d_ple_emb + (size_t)b * L * 2048, stream)) {
                throw std::runtime_error("run_ple_ngram_lookup_batch: PLE offload lookup failed");
            }
            if (L >= 2) {
                hist[0] = (int64_t)toks_b[L - 2];
                hist[1] = (int64_t)toks_b[L - 1];
            } else if (L == 1) {
                hist[0] = hist[1];
                hist[1] = (int64_t)toks_b[0];
            }
        }
        return;
    }
    uint8_t row_fp8[128];
    for (int b = 0; b < B; ++b) {
        int sid = h_slots[b];
        if (sid < 0 || sid >= (int)h_ple_tok_hist.size()) {
            throw std::invalid_argument("run_ple_ngram_lookup_batch: slot_id out of bounds");
        }
        auto& hist = h_ple_tok_hist[sid];
        const int32_t* toks_b = h_tokens + (size_t)b * L;
        auto get_hist = [&](int idx) -> int64_t {
            if (idx < 2) return hist[idx];
            return (int64_t)toks_b[idx - 2];
        };
        for (int t = 0; t < L; ++t) {
            int cur_idx = t + 2;
            int64_t s0 = get_hist(cur_idx);
            int64_t prev1 = get_hist(cur_idx - 1);
            int64_t prev2 = get_hist(cur_idx - 2);
            int64_t s1 = (prev1 == (int64_t)cfg.eos_token_id) ? (int64_t)cfg.eos_token_id : prev1;
            int64_t s2 = (prev1 == (int64_t)cfg.eos_token_id || prev2 == (int64_t)cfg.eos_token_id)
                             ? (int64_t)cfg.eos_token_id : prev2;
            int64_t m01 = (s0 * ple.h_layer_multipliers[0]) ^ (s1 * ple.h_layer_multipliers[1]);
            int64_t m2  = s2 * ple.h_layer_multipliers[2];
            uint16_t* out_t = h_ple_pinned + (size_t)(b * L + t) * 2048;
            for (int h = 0; h < 16; ++h) {
                int64_t mixed = (h >= 8) ? (m01 ^ m2) : m01;
                int64_t vs = ple.h_head_vocab_sizes[h];
                if (vs <= 0 || ple.rows_per_shard <= 0) {
                    throw std::runtime_error("run_ple_ngram_lookup_batch: invalid PLE head vocab size or rows_per_shard");
                }
                int64_t r = mixed % vs;
                if (r < 0) r += vs;
                int64_t global_row = r + ple.h_head_offsets[h];
                int64_t shard = global_row / ple.rows_per_shard;
                int64_t local_row = global_row % ple.rows_per_shard;
                if (global_row < 0 || shard < 0 || shard >= (int64_t)ple.shard_names.size() ||
                    local_row < 0 || local_row >= ple.shard_rows[(size_t)shard]) {
                    throw std::out_of_range("run_ple_ngram_lookup_batch: PLE shard/row index out of range");
                }
                const uint8_t* src = nullptr;
                if (ple.shard_mmaps[(size_t)shard]) {
                    src = ple.shard_mmaps[(size_t)shard] + (size_t)local_row * 128;
                } else {
                    st.pread_slice(ple.shard_names[(size_t)shard], (size_t)local_row * 128, row_fp8, 128);
                    src = row_fp8;
                }
                uint16_t* dst = out_t + h * 128;
                for (int d = 0; d < 128; ++d) {
                    dst[d] = ple.fp8_to_bf16_lut[src[d]];
                }
            }
        }
        if (L >= 2) {
            hist[0] = (int64_t)toks_b[L - 2];
            hist[1] = (int64_t)toks_b[L - 1];
        } else if (L == 1) {
            hist[0] = hist[1];
            hist[1] = (int64_t)toks_b[0];
        }
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_ple_emb, h_ple_pinned, (size_t)(B * L) * 2048 * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
}

void Qwen4Model::run_moe_layer(int l, int T, cudaStream_t s, bool handoff_pre_exported) {
    const auto& lw = layers[l];
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int D = cfg.hidden_size;
    const int inter = cfg.moe_intermediate_size;
    if (tiered_moe_q3) {
        moe_tier_pool.execute_layer(l, d_mixed, d_topk_ids, d_topk_weights, d_moe_act, d_sub_out, T, s,
                                    nullptr, nullptr, cublas, handoff_pre_exported);
    } else if (tier_mgr.active()) {
        tier_mgr.forward_layer(l, d_mixed, d_topk_ids, d_topk_weights, d_moe_act, d_sub_out, T, s);
    } else if (checkpoint_moe_fp8) {
        if (T >= 6) {
            launch_qwen4_moe_fp8_b128_prefill(
                d_mixed, d_topk_ids, d_topk_weights,
                lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                d_moe_sorted_tk, d_moe_tk_to_sorted,
                d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                d_sub_out, T, E, D, inter, K, s, e_start_loc, e_count_loc, fast_fp8 && has_blackwell_tc);
        } else {
            launch_qwen4_moe_fp8_b128(
                d_mixed, d_topk_ids, d_topk_weights,
                lw.w_gate, reinterpret_cast<const float*>(lw.w_gate_sc),
                lw.w_up,   reinterpret_cast<const float*>(lw.w_up_sc),
                lw.w_down, reinterpret_cast<const float*>(lw.w_down_sc),
                d_moe_act, d_sub_out, T, D, inter, K, s, e_start_loc, e_count_loc);
        }
    } else if (checkpoint_moe_q3) {
        launch_qwen4_moe_q3_resident(
            d_mixed, d_topk_ids, d_topk_weights,
            lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
            lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
            lw.w_down, lw.w_down_sc, lw.w_down_gs,
            d_moe_act, d_sub_out, T, D, inter, K, s, e_start_loc, e_count_loc);
    } else if (T >= (num_sms >= 128 ? 16 : 32)) {
        launch_qwen4_moe_nvfp4_prefill(
            d_mixed, d_topk_ids, d_topk_weights,
            lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
            lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
            lw.w_down, lw.w_down_sc, lw.w_down_gs,
            d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
            d_moe_sorted_tk, d_moe_tk_to_sorted,
            d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
            d_sub_out, T, E, D, inter, K, s, e_start_loc, e_count_loc, fast_fp8);
    } else {
        launch_qwen4_moe_nvfp4(
            d_mixed, d_topk_ids, d_topk_weights,
            lw.w_gate, lw.w_gate_sc, lw.w_gate_gs,
            lw.w_up,   lw.w_up_sc,   lw.w_up_gs,
            lw.w_down, lw.w_down_sc, lw.w_down_gs,
            d_moe_act, d_sub_out, T, D, inter, K, s, e_start_loc, e_count_loc);
    }
}

void Qwen4Model::allreduce_hc_inject_rmsnorm(
    __nv_bfloat16* sub_out, const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* hyper_norm_out, int T,
    uint8_t* mxfp8_out, uint8_t* mxfp8_sc_out,
    const __nv_bfloat16* shared_out, const __nv_bfloat16* shared_glogit) {
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const size_t count = (size_t)T * D;
    void* d_send = nullptr;
    const void* d_recv = nullptr;
    RdmaCtrlBlock* d_ctrl = nullptr;
    size_t slot_bytes = 0;
    if (shared_out && shared_glogit && !(tp_size == 1 && D == 2048 && next_norm_w != nullptr)) {
        launch_qwen4_add_gated_shared(sub_out, shared_out, shared_glogit, T, D, stream);
        shared_out = nullptr;
        shared_glogit = nullptr;
    }
    if (tp_size == 2 && D == 2048 && next_norm_w != nullptr &&
        tp_comm.get_gpu_rdma_ptrs(d_send, d_recv, d_ctrl, slot_bytes) &&
        count * 2 <= slot_bytes) {
        launch_qwen4_rdma_exchange_bf16(sub_out, d_send, d_ctrl, count, slot_bytes, stream);
        launch_qwen4_hc_inject_rmsnorm(d_hyper, sub_out, d_hc_inj, next_norm_w,
                                       hyper_norm_out, T, hc, D, cfg.rms_norm_eps, stream,
                                       mxfp8_out, mxfp8_sc_out,
                                       d_recv, d_ctrl, slot_bytes);
        return;
    }
    if (tp_size > 1) {
        if (tp_size == 2 && tp_comm.get_gpu_rdma_ptrs(d_send, d_recv, d_ctrl, slot_bytes) &&
            count * 2 <= slot_bytes) {
            launch_qwen4_rdma_exchange_bf16(sub_out, d_send, d_ctrl, count, slot_bytes, stream);
            launch_qwen4_rdma_add_bf16(sub_out, d_recv, d_ctrl, count, slot_bytes, stream);
        } else {
            tp_comm.allreduce_bf16_sum(sub_out, count, stream);
        }
    }
    if (next_norm_w) {
        launch_qwen4_hc_inject_rmsnorm(d_hyper, sub_out, d_hc_inj, next_norm_w,
                                       hyper_norm_out, T, hc, D, cfg.rms_norm_eps, stream,
                                       mxfp8_out, mxfp8_sc_out, nullptr, nullptr, 0,
                                       shared_out, shared_glogit);
    } else {
        launch_qwen4_hc_inject(d_hyper, sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
    }
}

void Qwen4Model::load(const std::string& model_dir, int max_seq, int max_chunk, int n_slots) {
    auto t0 = std::chrono::steady_clock::now();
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

    if (tp_size < 1 || tp_size > 2 || tp_rank < 0 || tp_rank >= tp_size) {
        throw std::runtime_error("Qwen4Model supports tp_size in {1, 2}");
    }
    if (tp_size > 1) {
        tp_comm.init(tp_size, tp_rank, tp_master);
        uint32_t mask_len = (tp_rank == 0) ? static_cast<uint32_t>(peer_owned_layers.size()) : 0u;
        if (tp_rank == 0) {
            tp_comm.ctrl.broadcast_bytes(&mask_len, sizeof(mask_len));
            if (mask_len > 0u) {
                std::vector<uint8_t> mb(mask_len, 0u);
                for (uint32_t i = 0; i < mask_len; ++i) mb[i] = peer_owned_layers[i] ? 1u : 0u;
                tp_comm.ctrl.broadcast_bytes(mb.data(), mb.size());
            }
        } else {
            tp_comm.ctrl.recv_bytes(&mask_len, sizeof(mask_len));
            peer_owned_layers.assign(mask_len, false);
            if (mask_len > 0u) {
                std::vector<uint8_t> mb(mask_len, 0u);
                tp_comm.ctrl.recv_bytes(mb.data(), mb.size());
                for (uint32_t i = 0; i < mask_len; ++i) peer_owned_layers[i] = (mb[i] != 0u);
            }
        }
        if (!tp_comm.has_gpu_rdma()) {
            use_cuda_graph = false;
        }
    }

    lin_kh_loc       = cfg.linear_num_key_heads / tp_size;
    lin_vh_loc       = cfg.linear_num_value_heads / tp_size;
    lin_conv_dim_loc = lin_kh_loc * cfg.linear_key_head_dim * 2 + lin_vh_loc * cfg.linear_value_head_dim;
    val_dim_loc      = lin_vh_loc * cfg.linear_value_head_dim;
    q_heads_loc      = cfg.num_attention_heads / tp_size;
    kv_heads_loc     = cfg.num_key_value_heads / tp_size;
    q_dim_loc        = q_heads_loc * cfg.head_dim;
    kv_dim_loc       = kv_heads_loc * cfg.head_dim;
    sh_inter_loc     = cfg.shared_expert_intermediate_size / tp_size;
    e_count_loc      = cfg.num_experts / tp_size;
    e_start_loc      = tp_rank * e_count_loc;

    fprintf(stderr, "[warpgrid-qwen4] Loading %s (rank %d/%d, layers=%d: %d linear + %d full, E=%d (%d local) top-%d, hc=%d, max_seq=%d, slots=%d)\n",
            model_dir.c_str(), tp_rank, tp_size, cfg.num_hidden_layers, cfg.num_linear_layers(), cfg.num_full_layers(),
            cfg.num_experts, e_count_loc, cfg.num_experts_per_tok, cfg.hc_count, max_seq_len, max_slots);

    Q4_CUDA_CHECK(cudaStreamCreate(&stream));
    Q4_CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking));
    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming));
    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming));
    Q4_CUBLAS_CHECK(cublasCreate(&cublas));
    Q4_CUBLAS_CHECK(cublasSetStream(cublas, stream));
    {
        int dev = 0, cc_major = 0;
        Q4_CUDA_CHECK(cudaGetDevice(&dev));
        Q4_CUDA_CHECK(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev));
        Q4_CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));
        has_blackwell_tc = (cc_major >= 10);
        if (has_blackwell_tc && fast_fp8) {
            Q4_CUBLAS_CHECK(cublasLtCreate(&cublas_lt));
            Q4_CUBLAS_CHECK(cublasLtMatmulDescCreate(&mxfp8_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
            cublasLtMatmulMatrixScale_t sm8 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
            Q4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(mxfp8_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
            Q4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(mxfp8_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));
            Q4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(mxfp8_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm8, sizeof(sm8)));
            Q4_CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(mxfp8_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm8, sizeof(sm8)));
            d_lt_workspace = gpu_alloc(kLtWorkspaceBytes);
        }
        if (has_blackwell_tc && (fast_fp8 || head_nvfp4)) {
            init_nvfp4_w4a4_scratch();
            init_qwen4_w4a4_scratch();
        }
    }

    st.open(model_dir);

    // Detect checkpoint quantization format per layer (NVFP4=0, Q3_G32=1, Q2_G32=2) and dense NVFP4_MIXED
    {
        layer_moe_fmt.assign(cfg.num_hidden_layers, 0);
        num_q3_layers = 0;
        num_q2_layers = 0;
        num_fp8_layers = 0;
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            std::string ep0 = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.0.gate_proj";
            if (st.has(ep0 + ".weight_q3")) {
                layer_moe_fmt[(size_t)l] = 1;
                ++num_q3_layers;
            } else if (st.has(ep0 + ".weight_q2")) {
                layer_moe_fmt[(size_t)l] = 2;
                ++num_q2_layers;
            } else if (st.has(ep0 + ".weight_scale_inv")) {
                layer_moe_fmt[(size_t)l] = 3;
                ++num_fp8_layers;
            }
        }
        checkpoint_moe_q3 = (num_q3_layers > 0 && num_q2_layers == 0);
        checkpoint_moe_q2 = (num_q2_layers > 0 && num_q3_layers == 0);
        checkpoint_moe_fp8 = (num_fp8_layers > 0 && num_q3_layers == 0 && num_q2_layers == 0);
        checkpoint_moe_mixed_q3_q2 = (num_q3_layers > 0 && num_q2_layers > 0);
        std::string hc0 = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight";
        dense_nvfp4_prequant = (st.has(hc0) && st.info(hc0).dtype == "U8");
    }

    size_t vram_free_init = 0, vram_total_init = 0;
    Q4_CUDA_CHECK(cudaMemGetInfo(&vram_free_init, &vram_total_init));
    const double vram_free_gib = (double)vram_free_init / (1024.0 * 1024.0 * 1024.0);
    const double vram_total_gib = (double)vram_total_init / (1024.0 * 1024.0 * 1024.0);

    {
        int dev = 0, integrated = 0;
        Q4_CUDA_CHECK(cudaGetDevice(&dev));
        Q4_CUDA_CHECK(cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev));
        const size_t mem_avail = read_mem_available_bytes();
        const uint64_t avail = (integrated && mem_avail > 0) ? mem_avail : vram_free_init;
        uint64_t file_bytes = 0;
        for (const auto& de : std::filesystem::directory_iterator(model_dir)) {
            if (de.is_regular_file() && de.path().extension() == ".safetensors") file_bytes += de.file_size();
        }
        xstream.mapped = integrated != 0;
        // On integrated/unified-memory GPUs (e.g., Jetson Orin Nano), prefer the single-pool
        // zero-copy NVMe expert streamer (supports both NVFP4 and Q3_G32_SYM_FP8) instead of
        // 3-tier VRAM+RAM/CPU staging (which duplicates memory). Passing --ram-budget opts into 3-tier.
        stream_experts = (integrated != 0) && (ram_budget_gb <= 0.0) &&
            qwen4_should_stream_experts(true, tp_size, hybrid_moe, no_hybrid_moe, file_bytes, avail);
        if (stream_experts) {
            if (tp_size != 1) throw std::runtime_error("Qwen4 expert streaming needs tp_size 1");
            if (cfg.tie_word_embeddings) throw std::runtime_error("Qwen4 expert streaming needs an untied lm_head");
            fast_fp8 = true;
            use_cuda_graph = false;
            max_slots = 1;
            max_batch_tokens = std::min(max_batch_tokens, 512);
            num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
            if (!dflash2_dir.empty()) {
                fprintf(stderr, "[warpgrid-qwen4] Enabling UMA streaming DFlash2 (NVFP4 draft + NVMe embed + NVFP4 lm_head)\n");
            }
            fprintf(stderr, "[warpgrid-qwen4] Streaming experts, PLE rows and embeddings from storage (weights %.1f GiB, %.1f GiB available, max_chunk=%d)\n",
                    (double)file_bytes / (1ull << 30), (double)avail / (1ull << 30), max_batch_tokens);
        }
    }

    const size_t fp8_d_blk_est = ((size_t)cfg.hidden_size + 127u) / 128u;
    const size_t fp8_inter_blk_est = ((size_t)cfg.moe_intermediate_size + 127u) / 128u;
    const size_t expert_bytes_est = checkpoint_moe_fp8
        ? (3u * (size_t)cfg.hidden_size * (size_t)cfg.moe_intermediate_size +
           3u * fp8_d_blk_est * fp8_inter_blk_est * sizeof(float))
        : Qwen4ExpertLayout::make(checkpoint_moe_q3, cfg.hidden_size, cfg.moe_intermediate_size).off.slot_stride;
    const double moe_total_gib = ((double)cfg.num_hidden_layers * (double)e_count_loc * (double)expert_bytes_est) / (1024.0 * 1024.0 * 1024.0);

    if (!stream_experts && vram_total_gib <= 16.5 && !low_mem) {
        fprintf(stderr, "[warpgrid-qwen4] GPU VRAM %.2f GiB <= 16 GiB; auto-enabling --low-mem mode\n", vram_total_gib);
        low_mem = true;
    }
    const bool use_hybrid_3tier = (!stream_experts) && (!no_hybrid_moe) && (
        hybrid_moe || vram_budget_gb > 0.0 || ram_budget_gb > 0.0 ||
        (moe_total_gib > vram_free_gib * 0.65));
    tiered_moe_q3 = (use_hybrid_3tier && checkpoint_moe_q3);

    if (checkpoint_moe_fp8 && (use_hybrid_3tier || stream_experts)) {
        throw std::runtime_error(
            "Qwen4Model CUDA: FP8_B128 checkpoints require resident VRAM/UMA (disable --hybrid or increase available memory)");
    }

    if (tp_size > 1 && (dense_nvfp4_prequant || use_hybrid_3tier)) {
        throw std::runtime_error(
            "Qwen4Model CUDA: pre-quantized NVFP4_MIXED dense checkpoints and 3-tier hybrid MoE currently require --tp-size 1");
    }

    if (use_hybrid_3tier && !hybrid_moe) {
        fprintf(stderr, "[warpgrid-qwen4] Model MoE weights (%.2f GiB %s) exceed 65%% of free VRAM (%.2f GiB); auto-enabling --hybrid 3-tier mode\n",
                moe_total_gib, checkpoint_moe_q3 ? "Q3_G32" : "NVFP4", vram_free_gib);
        hybrid_moe = true;
    }
    if (low_mem || use_hybrid_3tier) {
        if (vram_total_gib <= 16.5) {
            if (!max_slots_explicit && max_slots > 1) {
                fprintf(stderr, "[warpgrid-qwen4-tier] Small GPU (%.1f GiB VRAM): clamping default --max-slots %d -> 1 (pass --max-slots to override)\n",
                        vram_total_gib, max_slots);
                max_slots = 1;
            }
            const int default_chunk_cap = tiered_moe_q3 ? 1024 : 256;
            if (!max_chunk_explicit && max_batch_tokens > default_chunk_cap) {
                fprintf(stderr, "[warpgrid-qwen4-tier] Small GPU (%.1f GiB VRAM): clamping default --max-chunk %d -> %d (pass --max-chunk to override)\n",
                        vram_total_gib, max_batch_tokens, default_chunk_cap);
                max_batch_tokens = default_chunk_cap;
            }
            num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
        }
        nvme_ple_active = !cfg.ple_layer_ids.empty() && (vram_free_gib < 28.0 || low_mem);
        if (nvme_ple_active && cfg.ple_embed_dim != 2048) {
            throw std::runtime_error("Qwen4Model NVMe PLE expects ple_embed_dim == 2048 (16 heads x 128)");
        }
        nvme_embed_active = (vram_free_gib < 16.0 || low_mem) && !cfg.tie_word_embeddings;
        if (nvme_embed_active) {
            const auto& em = st.info("model.language_model.embed_tokens.weight");
            const size_t expected_bytes = (size_t)cfg.vocab_size * (size_t)cfg.hidden_size * sizeof(uint16_t);
            if (em.dtype != "BF16" || em.nbytes != expected_bytes) {
                throw std::runtime_error(
                    "Qwen4Model NVMe embed requires BF16 embed_tokens.weight of shape [vocab, hidden_size]");
            }
        }
        if (use_hybrid_3tier || nvme_ple_active || nvme_embed_active) {
            use_cuda_graph = false; // dynamic 3-tier CPU/GPU routing & host NVMe lookups
        }
    }

    std::vector<uint8_t> scratch;
    std::vector<uint8_t> shard_buf;
    auto load_bf16 = [&](const std::string& name) -> __nv_bfloat16* {
        return reinterpret_cast<__nv_bfloat16*>(st.load_to_gpu(name, scratch));
    };
    auto load_global_scale = [&](const std::string& base_name) -> float {
        std::string gs_name = base_name + "_scale_2";
        if (!st.has(gs_name)) return 1.0f;
        const auto& m = st.info(gs_name);
        if (m.dtype == "F32" && m.nbytes == 4) {
            float gs = 1.0f;
            st.read_into(gs_name, &gs, sizeof(float));
            return gs;
        }
        if (m.dtype == "BF16" && m.nbytes == 2) {
            uint16_t u = 0;
            st.read_into(gs_name, &u, sizeof(u));
            return q4_cpu::bf16_to_f32_u16(u);
        }
        return 1.0f;
    };
    auto is_prequant_nvfp4 = [&](const std::string& name) -> bool {
        return st.has(name) && st.info(name).dtype == "U8" && st.has(name + "_scale");
    };
    auto load_prequant_nvfp4 = [&](const std::string& name, int N, int K) -> Qwen4Nvfp4Weight {
        Qwen4Nvfp4Weight q;
        q.N = N;
        q.K = K;
        q.prequant = true;
        q.fp4 = reinterpret_cast<uint8_t*>(st.load_to_gpu(name, scratch));
        q.sc  = reinterpret_cast<uint8_t*>(st.load_to_gpu(name + "_scale", scratch));
        q.global_scale = load_global_scale(name);
        q.has_custom_gs = true;
        return q;
    };
    // SPEC-15A.3: Zero-extra-VRAM dual-gscale U8 stacking (single contiguous GPU alloc + zero-copy views)
    auto load_prequant_nvfp4_pair = [&](const std::string& name1, int N1,
                                        const std::string& name2, int N2, int K,
                                        Qwen4Nvfp4Weight& w1, Qwen4Nvfp4Weight& w2,
                                        Qwen4Nvfp4Weight& w_stacked) {
        const size_t fp4_row = static_cast<size_t>(K >> 1);
        const size_t sc_row  = static_cast<size_t>(K >> 4);
        const size_t fp4_1 = static_cast<size_t>(N1) * fp4_row;
        const size_t fp4_2 = static_cast<size_t>(N2) * fp4_row;
        const size_t sc_1  = static_cast<size_t>(N1) * sc_row;
        const size_t sc_2  = static_cast<size_t>(N2) * sc_row;

        uint8_t* d_fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(fp4_1 + fp4_2));
        uint8_t* d_sc  = reinterpret_cast<uint8_t*>(gpu_alloc(sc_1 + sc_2));

        scratch.resize(std::max(fp4_1, fp4_2));
        st.read_into(name1, scratch.data(), fp4_1);
        Q4_CUDA_CHECK(cudaMemcpy(d_fp4, scratch.data(), fp4_1, cudaMemcpyHostToDevice));
        st.read_into(name2, scratch.data(), fp4_2);
        Q4_CUDA_CHECK(cudaMemcpy(d_fp4 + fp4_1, scratch.data(), fp4_2, cudaMemcpyHostToDevice));

        scratch.resize(std::max(sc_1, sc_2));
        st.read_into(name1 + "_scale", scratch.data(), sc_1);
        Q4_CUDA_CHECK(cudaMemcpy(d_sc, scratch.data(), sc_1, cudaMemcpyHostToDevice));
        st.read_into(name2 + "_scale", scratch.data(), sc_2);
        Q4_CUDA_CHECK(cudaMemcpy(d_sc + sc_1, scratch.data(), sc_2, cudaMemcpyHostToDevice));

        float gs1 = load_global_scale(name1);
        float gs2 = load_global_scale(name2);

        w1 = Qwen4Nvfp4Weight{d_fp4, d_sc, gs1, true, 0, 0.0f, N1, K};
        w2 = Qwen4Nvfp4Weight{d_fp4 + fp4_1, d_sc + sc_1, gs2, true, 0, 0.0f, N2, K};
        w_stacked = Qwen4Nvfp4Weight{
            d_fp4, d_sc, gs1, true, (gs1 == gs2) ? 0 : N1, gs2, N1 + N2, K};
    };
    auto load_bf16_rows = [&](const std::string& name, int row_start, int row_count, int cols) -> __nv_bfloat16* {
        if (tp_size == 1) return load_bf16(name);
        const auto& info = st.info(name);
        scratch.resize(info.nbytes);
        st.read_into(name, scratch.data(), info.nbytes);
        size_t bytes = (size_t)row_count * cols * sizeof(__nv_bfloat16);
        size_t off = (size_t)row_start * cols * sizeof(__nv_bfloat16);
        void* p = gpu_alloc(bytes);
        Q4_CUDA_CHECK(cudaMemcpy(p, scratch.data() + off, bytes, cudaMemcpyHostToDevice));
        return reinterpret_cast<__nv_bfloat16*>(p);
    };
    auto load_bf16_cols = [&](const std::string& name, int rows, int col_start, int col_count, int total_cols) -> __nv_bfloat16* {
        if (tp_size == 1) return load_bf16(name);
        const auto& info = st.info(name);
        scratch.resize(info.nbytes);
        st.read_into(name, scratch.data(), info.nbytes);
        size_t row_bytes = (size_t)col_count * sizeof(__nv_bfloat16);
        size_t tot_bytes = (size_t)rows * row_bytes;
        shard_buf.resize(tot_bytes);
        const uint8_t* src = scratch.data();
        for (int r = 0; r < rows; ++r) {
            std::memcpy(shard_buf.data() + (size_t)r * row_bytes,
                        src + ((size_t)r * total_cols + col_start) * sizeof(__nv_bfloat16),
                        row_bytes);
        }
        void* p = gpu_alloc(tot_bytes);
        Q4_CUDA_CHECK(cudaMemcpy(p, shard_buf.data(), tot_bytes, cudaMemcpyHostToDevice));
        return reinterpret_cast<__nv_bfloat16*>(p);
    };
    auto load_bf16_lin_qkv = [&](const std::string& name, int cols) -> __nv_bfloat16* {
        if (tp_size == 1) return load_bf16(name);
        const auto& info = st.info(name);
        scratch.resize(info.nbytes);
        st.read_into(name, scratch.data(), info.nbytes);
        int kd_full = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
        int kd_loc  = lin_kh_loc * cfg.linear_key_head_dim;
        size_t elem_row = (size_t)cols * sizeof(__nv_bfloat16);
        shard_buf.resize((size_t)lin_conv_dim_loc * elem_row);
        uint8_t* dst = shard_buf.data();
        const uint8_t* src = scratch.data();
        // Q slice
        std::memcpy(dst, src + (size_t)(tp_rank * kd_loc) * elem_row, (size_t)kd_loc * elem_row);
        // K slice
        std::memcpy(dst + (size_t)kd_loc * elem_row,
                    src + (size_t)(kd_full + tp_rank * kd_loc) * elem_row, (size_t)kd_loc * elem_row);
        // V slice
        std::memcpy(dst + (size_t)(2 * kd_loc) * elem_row,
                    src + (size_t)(2 * kd_full + tp_rank * val_dim_loc) * elem_row, (size_t)val_dim_loc * elem_row);
        void* p = gpu_alloc(shard_buf.size());
        Q4_CUDA_CHECK(cudaMemcpy(p, shard_buf.data(), shard_buf.size(), cudaMemcpyHostToDevice));
        return reinterpret_cast<__nv_bfloat16*>(p);
    };

    // Embed tokens: xstream NVMe pread on UMA, Host RAM/NVMe zero-VRAM lookup in low-mem mode, else resident in VRAM
    if (stream_experts) {
        xstream.embed_slice = st.resolve("model.language_model.embed_tokens.weight");
    } else if (nvme_embed_active) {
        embed_mmap_ptr = st.tensor_ptr("model.language_model.embed_tokens.weight");
        Q4_CUDA_CHECK(cudaMallocHost(&h_embed_pinned, sizeof(uint16_t) * (size_t)max_batch_tokens * cfg.hidden_size));
        fprintf(stderr, "[warpgrid-qwen4] embed_tokens kept in Host/%s (0 MiB VRAM saved 970 MiB)\n",
                embed_mmap_ptr ? "mmap" : "NVMe-pread");
    } else {
        embed_w = load_bf16("model.language_model.embed_tokens.weight");
    }
    vocab_start_loc = (tp_size == 1 || tp_rank == 0) ? 0 : (cfg.vocab_size / 2);
    vocab_count_loc = (tp_size == 1) ? cfg.vocab_size
                                     : ((tp_rank == 0) ? (cfg.vocab_size / 2) : (cfg.vocab_size - cfg.vocab_size / 2));
    const std::string hname = "lm_head.weight";
    const bool lm_head_prequant = !cfg.tie_word_embeddings && is_prequant_nvfp4(hname);
    if (const char* hs_env = std::getenv("WARPGRID_HEAD_SCREEN"); hs_env && hs_env[0] == '1') {
        head_screen = true;
    }
    if (const char* hso_env = std::getenv("WARPGRID_HEAD_SCREEN_OFFLOAD"); hso_env && hso_env[0] == '1') {
        head_screen_offload = true;
        head_screen = true;
    }
    if (head_screen_bits == 0) {
        if (const char* hsb_env = std::getenv("WARPGRID_HEAD_SCREEN_BITS"); hsb_env && hsb_env[0]) {
            if (std::strcmp(hsb_env, "6") == 0) head_screen_bits = 6;
            else if (std::strcmp(hsb_env, "8") == 0) head_screen_bits = 8;
            else fprintf(stderr, "[warpgrid-qwen4] WARNING: ignoring invalid WARPGRID_HEAD_SCREEN_BITS='%s' (expected 6 or 8)\n", hsb_env);
        }
    }
    if (head_screen_offload) head_screen = true;
    if (lm_head_prequant && tp_size > 1) {
        throw std::runtime_error("Qwen4Model CUDA: pre-quantized NVFP4 lm_head.weight requires --tp-size 1");
    }
    if (tp_rank == 0) {
        const bool can_screen = head_screen && !lm_head_prequant && !head_nvfp4 &&
                                !cfg.tie_word_embeddings && tp_size == 1 && (cfg.hidden_size % 16) == 0;
        const bool want_offload = can_screen && head_screen_offload;
        int resolved_screen_bits = 8;
        if (can_screen) {
            const bool k_mult64 = (cfg.hidden_size % screen::kQ6GroupSize) == 0;
            if (head_screen_bits == 6) {
                if (k_mult64) {
                    resolved_screen_bits = 6;
                } else {
                    fprintf(stderr, "[warpgrid-qwen4] WARNING: --head-screen-bits 6 requires hidden_size (%d) multiple of 64; falling back to Q8\n",
                            cfg.hidden_size);
                    resolved_screen_bits = 8;
                }
            } else if (head_screen_bits == 8) {
                resolved_screen_bits = 8;
            } else {
                // Auto (0): use Q6_G64 when low_mem && head_screen_offload && (K % 64) == 0, else Q8
                resolved_screen_bits = (low_mem && want_offload && k_mult64) ? 6 : 8;
            }
        }
        if (head_screen && !can_screen) {
            fprintf(stderr, "[warpgrid-qwen4] WARNING: --head-screen disabled (requires tp=1, BF16 untied lm_head, !head-nvfp4)\n");
        }
        if (lm_head_prequant) {
            lm_head_fp4 = load_prequant_nvfp4(hname, cfg.vocab_size, cfg.hidden_size);
            lm_head_w = nullptr;
            lm_head_w_loc = nullptr;
            lm_head_fp4_loc = lm_head_fp4;
            lm_head_fp4_loc.N = vocab_count_loc;
            fprintf(stderr, "[warpgrid-qwen4] lm_head loaded as pre-quantized NVFP4 in VRAM (%.0f MiB)\n",
                    ((double)cfg.vocab_size * ((double)cfg.hidden_size * 0.5625)) / (1024.0 * 1024.0));
        } else if (want_offload) {
            // SPEC-16A / SPEC-20A Host-Offload mode: keep exact BF16 lm_head in Host RAM and ONLY the certified screen in VRAM!
            const int V = cfg.vocab_size;
            const int K = cfg.hidden_size;
            auto& hs = head_screen_state;
            hs.active = true;
            hs.host_offload = true;
            hs.bits = resolved_screen_bits;
            hs.chunk_rows = low_mem ? Qwen4HeadScreenState::kLowMemChunkRows : Qwen4HeadScreenState::kChunkRows;
            static_assert(Qwen4HeadScreenState::kLowMemChunkRows >= Qwen4HeadScreenState::kMaxSurvivors,
                          "kLowMemChunkRows must be >= kMaxSurvivors so d_packed_surv_bf16 can alias d_chunk_bf16");
            hs.stats.vocab_size = static_cast<uint64_t>(V);
            use_cuda_graph = false;

            const size_t total_elems = static_cast<size_t>(V) * static_cast<size_t>(K);
            hs.h_lm_head_bf16.resize(total_elems);
            st.pread_slice(hname, 0, hs.h_lm_head_bf16.data(), total_elems * sizeof(uint16_t));

            size_t screen_weight_bytes = 0;
            if (hs.bits == 6) {
                const size_t G = static_cast<size_t>(K / screen::kQ6GroupSize);
                const size_t q6_bytes = static_cast<size_t>(V) * G * static_cast<size_t>(screen::kQ6BytesPerGroup);
                const size_t sc_bytes = static_cast<size_t>(V) * G * sizeof(uint16_t);
                hs.d_q6 = reinterpret_cast<uint8_t*>(gpu_alloc(q6_bytes));
                hs.d_scale_f16 = reinterpret_cast<uint16_t*>(gpu_alloc(sc_bytes));
                screen_weight_bytes = q6_bytes + sc_bytes;
            } else {
                hs.d_q = reinterpret_cast<int8_t*>(gpu_alloc(total_elems));
                hs.d_scale = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(V) * sizeof(float)));
                screen_weight_bytes = total_elems + static_cast<size_t>(V) * sizeof(float);
            }
            hs.d_err_l2 = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(V) * sizeof(float)));
            hs.d_yhat = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(V) * sizeof(float)));
            hs.d_x_norm = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
            hs.d_lmax_ord = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
            hs.d_survivors = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * Qwen4HeadScreenState::kMaxSurvivors));
            hs.d_surv_count = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
            hs.d_nonfinite = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
            hs.d_surv_logits = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * Qwen4HeadScreenState::kMaxSurvivors));
            hs.d_need_fallback = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
            hs.d_hist = reinterpret_cast<uint32_t*>(gpu_alloc(sizeof(uint32_t) * 256));
            hs.d_thresh_f32 = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
            hs.d_lmax_safe_f32 = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
            hs.d_pruned_mass_ub = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
            const size_t chunk_bytes = static_cast<size_t>(hs.chunk_rows) * static_cast<size_t>(K) * sizeof(__nv_bfloat16);
            hs.d_chunk_bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(chunk_bytes));
            // Safe alias: d_packed_surv_bf16 and d_chunk_bf16 are never used concurrently on stream.
            hs.d_packed_surv_bf16 = hs.d_chunk_bf16;
            Q4_CUDA_CHECK(cudaMallocHost(&hs.h_meta_pinned, sizeof(int32_t) * (4 + Qwen4HeadScreenState::kMaxSurvivors)));
            Q4_CUDA_CHECK(cudaMallocHost(&hs.h_packed_surv_pinned,
                static_cast<size_t>(Qwen4HeadScreenState::kMaxSurvivors) * K * sizeof(uint16_t)));
            Q4_CUDA_CHECK(cudaMallocHost(&hs.h_surv_logits_pinned,
                sizeof(float) * (Qwen4HeadScreenState::kMaxSurvivors + 2)));

            const size_t G = static_cast<size_t>(K / screen::kQ6GroupSize);
            const size_t q6_row_bytes = G * static_cast<size_t>(screen::kQ6BytesPerGroup);
            for (int r0 = 0; r0 < V; r0 += hs.chunk_rows) {
                const int nr = std::min(hs.chunk_rows, V - r0);
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    hs.d_chunk_bf16,
                    hs.h_lm_head_bf16.data() + static_cast<size_t>(r0) * K,
                    static_cast<size_t>(nr) * K * sizeof(uint16_t),
                    cudaMemcpyHostToDevice, stream));
                if (hs.bits == 6) {
                    launch_qwen4_quantize_bf16_to_q6_g64_certified(
                        hs.d_chunk_bf16,
                        hs.d_q6 + static_cast<size_t>(r0) * q6_row_bytes,
                        hs.d_scale_f16 + static_cast<size_t>(r0) * G,
                        hs.d_err_l2 + r0,
                        nr, K, stream);
                } else {
                    launch_qwen4_quantize_bf16_to_q8_certified(
                        hs.d_chunk_bf16,
                        hs.d_q + static_cast<size_t>(r0) * K,
                        hs.d_scale + r0,
                        hs.d_err_l2 + r0,
                        nr, K, stream);
                }
            }
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            lm_head_w = nullptr;
            lm_head_w_loc = nullptr;
            lm_head_fp4 = Qwen4Nvfp4Weight{};
            lm_head_fp4_loc = Qwen4Nvfp4Weight{};
            const double mib = 1024.0 * 1024.0;
            const double bf16_mib = static_cast<double>(total_elems * 2u) / mib;
            const double total_vram_mib = static_cast<double>(screen_weight_bytes + static_cast<size_t>(V) * 8u + chunk_bytes) / mib;
            const double saved_vs_bf16_mib = bf16_mib - total_vram_mib;
            if (hs.bits == 6) {
                const double q8_ref_mib = static_cast<double>(
                    total_elems + static_cast<size_t>(V) * 12u +
                    static_cast<size_t>(Qwen4HeadScreenState::kChunkRows + Qwen4HeadScreenState::kMaxSurvivors) * static_cast<size_t>(K) * 2u) / mib;
                fprintf(stderr,
                        "[warpgrid-qwen4] SPEC-20A Certified LM-Head Screen (Q6_G64 + Host BF16 offload) active: "
                        "%.1f MiB VRAM (net saved %.1f MiB vs %.1f MiB BF16, %.1f MiB vs Q8 offload)\n",
                        total_vram_mib, saved_vs_bf16_mib, bf16_mib, q8_ref_mib - total_vram_mib);
            } else {
                fprintf(stderr,
                        "[warpgrid-qwen4] SPEC-16A Certified LM-Head Screen (Q8_sym_row + Host BF16 offload) active: "
                        "%.1f MiB VRAM (net saved %.1f MiB vs %.1f MiB BF16)\n",
                        total_vram_mib, saved_vs_bf16_mib, bf16_mib);
            }
        } else if ((low_mem || stream_experts) && (head_nvfp4 || fast_fp8) && dflash2_dir.empty() &&
                   !cfg.tie_word_embeddings && tp_size == 1 && (cfg.hidden_size % 16) == 0) {
            // Opt-in (--head-nvfp4 / --fast-fp8) under --low-mem or stream_experts without DFlash2:
            // chunk-quantize BF16 lm_head directly from host into NVFP4 without holding a BF16 copy in VRAM.
            const int N = cfg.vocab_size;
            const int K = cfg.hidden_size;
            lm_head_fp4.N = N;
            lm_head_fp4.K = K;
            lm_head_fp4.global_scale = 1.0f;
            lm_head_fp4.fp4 = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 2)));
            lm_head_fp4.sc  = reinterpret_cast<uint8_t*>(gpu_alloc((size_t)N * (K / 16)));
            const int chunk_rows = 8192;
            const size_t row_bytes = (size_t)K * sizeof(__nv_bfloat16);
            std::vector<uint8_t> h_chunk((size_t)chunk_rows * row_bytes);
            __nv_bfloat16* d_lm_chunk = nullptr;
            Q4_CUDA_CHECK(cudaMalloc(&d_lm_chunk, (size_t)chunk_rows * row_bytes));
            struct CudaFreeGuard {
                void* p;
                ~CudaFreeGuard() { if (p) cudaFree(p); }
            } lm_chunk_guard{d_lm_chunk};
            for (int r0 = 0; r0 < N; r0 += chunk_rows) {
                int nr = std::min(chunk_rows, N - r0);
                st.pread_slice(hname, (size_t)r0 * row_bytes, h_chunk.data(), (size_t)nr * row_bytes);
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_lm_chunk, h_chunk.data(), (size_t)nr * row_bytes,
                                              cudaMemcpyHostToDevice, stream));
                launch_quantize_bf16_to_nvfp4(
                    d_lm_chunk,
                    lm_head_fp4.fp4 + (size_t)r0 * (K / 2),
                    lm_head_fp4.sc  + (size_t)r0 * (K / 16),
                    nr, K, stream);
                Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            lm_head_w = nullptr;
            lm_head_w_loc = nullptr;
            lm_head_fp4_loc = lm_head_fp4;
            lm_head_fp4_loc.N = vocab_count_loc;
            const double bf16_mib = ((double)cfg.vocab_size * (double)cfg.hidden_size * 2.0) / (1024.0 * 1024.0);
            fprintf(stderr, "[warpgrid-qwen4] lm_head quantized to NVFP4 in VRAM (%.0f MiB, saved %.0f MiB BF16)\n",
                    ((double)cfg.vocab_size * ((double)cfg.hidden_size * 0.5625)) / (1024.0 * 1024.0), bf16_mib);
        } else {
            lm_head_w = cfg.tie_word_embeddings ? embed_w : load_bf16(hname);
            lm_head_fp4 = quantize_nvfp4(lm_head_w, cfg.vocab_size, cfg.hidden_size, head_nvfp4 || stream_experts);
            if (stream_experts && !cfg.tie_word_embeddings) {
                Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
                release_weight(lm_head_w);
                lm_head_w = nullptr;
            }
            lm_head_w_loc = lm_head_w;
            lm_head_fp4_loc = lm_head_fp4;
            lm_head_fp4_loc.N = vocab_count_loc;
            if (can_screen && lm_head_w != nullptr && lm_head_fp4.fp4 == nullptr) {
                // SPEC-16A / SPEC-20A VRAM mode: keep exact BF16 lm_head_w in VRAM and build certified Q6_G64 or Q8 screen beside it.
                const int V = cfg.vocab_size;
                const int K = cfg.hidden_size;
                auto& hs = head_screen_state;
                hs.active = true;
                hs.host_offload = false;
                hs.bits = resolved_screen_bits;
                hs.stats.vocab_size = static_cast<uint64_t>(V);
                use_cuda_graph = false;

                const size_t total_elems = static_cast<size_t>(V) * static_cast<size_t>(K);
                size_t screen_weight_bytes = 0;
                if (hs.bits == 6) {
                    const size_t G = static_cast<size_t>(K / screen::kQ6GroupSize);
                    const size_t q6_bytes = static_cast<size_t>(V) * G * static_cast<size_t>(screen::kQ6BytesPerGroup);
                    const size_t sc_bytes = static_cast<size_t>(V) * G * sizeof(uint16_t);
                    hs.d_q6 = reinterpret_cast<uint8_t*>(gpu_alloc(q6_bytes));
                    hs.d_scale_f16 = reinterpret_cast<uint16_t*>(gpu_alloc(sc_bytes));
                    screen_weight_bytes = q6_bytes + sc_bytes;
                } else {
                    hs.d_q = reinterpret_cast<int8_t*>(gpu_alloc(total_elems));
                    hs.d_scale = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(V) * sizeof(float)));
                    screen_weight_bytes = total_elems + static_cast<size_t>(V) * sizeof(float);
                }
                hs.d_err_l2 = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(V) * sizeof(float)));
                hs.d_yhat = reinterpret_cast<float*>(gpu_alloc(static_cast<size_t>(V) * sizeof(float)));
                hs.d_x_norm = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
                hs.d_lmax_ord = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
                hs.d_survivors = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * Qwen4HeadScreenState::kMaxSurvivors));
                hs.d_surv_count = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
                hs.d_nonfinite = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
                hs.d_surv_logits = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * Qwen4HeadScreenState::kMaxSurvivors));
                hs.d_need_fallback = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
                hs.d_hist = reinterpret_cast<uint32_t*>(gpu_alloc(sizeof(uint32_t) * 256));
                hs.d_thresh_f32 = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
                hs.d_lmax_safe_f32 = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
                hs.d_pruned_mass_ub = reinterpret_cast<float*>(gpu_alloc(sizeof(float)));
                Q4_CUDA_CHECK(cudaMallocHost(&hs.h_meta_pinned, sizeof(int32_t) * (4 + Qwen4HeadScreenState::kMaxSurvivors)));
                Q4_CUDA_CHECK(cudaMallocHost(&hs.h_surv_logits_pinned,
                    sizeof(float) * (Qwen4HeadScreenState::kMaxSurvivors + 2)));

                if (hs.bits == 6) {
                    launch_qwen4_quantize_bf16_to_q6_g64_certified(
                        lm_head_w, hs.d_q6, hs.d_scale_f16, hs.d_err_l2, V, K, stream);
                } else {
                    launch_qwen4_quantize_bf16_to_q8_certified(
                        lm_head_w, hs.d_q, hs.d_scale, hs.d_err_l2, V, K, stream);
                }
                Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
                const double mib = 1024.0 * 1024.0;
                const double screen_mib = static_cast<double>(screen_weight_bytes + static_cast<size_t>(V) * 8u) / mib;
                if (hs.bits == 6) {
                    const double q8_mib = static_cast<double>(total_elems + static_cast<size_t>(V) * 12u) / mib;
                    fprintf(stderr,
                            "[warpgrid-qwen4] SPEC-20A Certified LM-Head Screen (Q6_G64 + VRAM BF16) active: "
                            "%.1f MiB screen (saved %.1f MiB vs Q8)\n",
                            screen_mib, q8_mib - screen_mib);
                } else {
                    fprintf(stderr,
                            "[warpgrid-qwen4] SPEC-16A Certified LM-Head Screen (Q8_sym_row + VRAM BF16) active: %.1f MiB screen\n",
                            screen_mib);
                }
            }
        }
    } else {
        lm_head_w_loc = cfg.tie_word_embeddings
            ? (embed_w + (size_t)vocab_start_loc * cfg.hidden_size)
            : load_bf16_rows("lm_head.weight", vocab_start_loc, vocab_count_loc, cfg.hidden_size);
        lm_head_fp4_loc = quantize_nvfp4(lm_head_w_loc, vocab_count_loc, cfg.hidden_size, head_nvfp4);
    }

    std::vector<const void*> stream_release;
    auto flush_release = [&]() {
        if (stream_release.empty()) return;
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (const void* p : stream_release) release_weight(p);
        stream_release.clear();
    };
    auto load_hc = [&](const std::string& prefix, bool with_inject) -> Qwen4HCWeights {
        Qwen4HCWeights hc;
        hc.hc_norm = load_bf16(prefix + ".hc_norm.weight");
        const std::string dn_name = prefix + ".input_mix_weight_down.weight";
        const std::string up_name = prefix + ".input_mix_weight_up.weight";
        if (is_prequant_nvfp4(dn_name)) {
            hc.down_fp4 = load_prequant_nvfp4(dn_name, cfg.hc_lowrank, cfg.hc_count * cfg.hidden_size);
        } else {
            hc.input_mix_weight_down = load_bf16(dn_name);
            hc.down_fp4 = quantize_nvfp4(hc.input_mix_weight_down, cfg.hc_lowrank, cfg.hc_count * cfg.hidden_size);
        }
        if (is_prequant_nvfp4(up_name)) {
            hc.up_fp4 = load_prequant_nvfp4(up_name, cfg.hc_count * cfg.hidden_size, cfg.hc_lowrank);
        } else {
            hc.input_mix_weight_up = load_bf16(up_name);
            hc.up_fp4 = quantize_nvfp4(hc.input_mix_weight_up, cfg.hc_count * cfg.hidden_size, cfg.hc_lowrank);
        }
        if (stream_experts) {
            if (hc.input_mix_weight_down) {
                stream_release.push_back(hc.input_mix_weight_down);
                hc.input_mix_weight_down = nullptr;
            }
            if (hc.input_mix_weight_up) {
                stream_release.push_back(hc.input_mix_weight_up);
                hc.input_mix_weight_up = nullptr;
            }
            if (with_inject) hc.block_inject_weight = load_bf16(prefix + ".block_inject_weight.weight");
            return hc;
        }
        if (with_inject) {
            hc.block_inject_weight = load_bf16(prefix + ".block_inject_weight.weight");
            if (hc.input_mix_weight_down != nullptr) {
                size_t down_elems = (size_t)cfg.hc_lowrank * cfg.hc_count * cfg.hidden_size;
                size_t inj_elems  = (size_t)cfg.hc_count * cfg.hc_count * cfg.hidden_size;
                hc.down_inj_weight = reinterpret_cast<__nv_bfloat16*>(
                    gpu_alloc(sizeof(__nv_bfloat16) * (down_elems + inj_elems)));
                Q4_CUDA_CHECK(cudaMemcpyAsync(hc.down_inj_weight, hc.input_mix_weight_down,
                                              sizeof(__nv_bfloat16) * down_elems, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(hc.down_inj_weight + down_elems, hc.block_inject_weight,
                                              sizeof(__nv_bfloat16) * inj_elems, cudaMemcpyDeviceToDevice, stream));
                hc.down_inj_mxfp8 = quantize_mxfp8(hc.down_inj_weight, cfg.hc_lowrank + cfg.hc_count, cfg.hc_count * cfg.hidden_size);
            }
        }
        return hc;
    };

    final_hc = load_hc("model.language_model.hyper_connection_mixer", false);
    flush_release();

    int lin_counter = 0;
    int full_counter = 0;
    layers.resize(cfg.num_hidden_layers);

    const int E = cfg.num_experts;
    const int Eloc = e_count_loc;
    const int D = cfg.hidden_size;
    const int inter = cfg.moe_intermediate_size;
    const size_t fp8_d_blk = ((size_t)D + 127u) / 128u;
    const size_t fp8_inter_blk = ((size_t)inter + 127u) / 128u;
    const size_t gate_w_one  = checkpoint_moe_fp8 ? ((size_t)inter * (size_t)D)
                             : (checkpoint_moe_q3 ? ((size_t)inter * ((size_t)D / 8u * 3u)) : ((size_t)inter * ((size_t)D / 2u)));
    const size_t gate_sc_one = checkpoint_moe_fp8 ? (fp8_inter_blk * fp8_d_blk * sizeof(float))
                             : (checkpoint_moe_q3 ? ((size_t)inter * ((size_t)D / 32u))     : ((size_t)inter * ((size_t)D / 16u)));
    const size_t down_w_one  = checkpoint_moe_fp8 ? ((size_t)D * (size_t)inter)
                             : (checkpoint_moe_q3 ? ((size_t)D * ((size_t)inter / 8u * 3u)) : ((size_t)D * ((size_t)inter / 2u)));
    const size_t down_sc_one = checkpoint_moe_fp8 ? (fp8_d_blk * fp8_inter_blk * sizeof(float))
                             : (checkpoint_moe_q3 ? ((size_t)D * ((size_t)inter / 32u))     : ((size_t)D * ((size_t)inter / 16u)));

    std::vector<uint8_t> h_wg, h_wg_sc, h_wu, h_wu_sc, h_wd, h_wd_sc;
    std::vector<float> h_wg_gs, h_wu_gs, h_wd_gs;
    if (!use_hybrid_3tier && !stream_experts) {
        h_wg.resize((size_t)Eloc * gate_w_one);
        h_wg_sc.resize((size_t)Eloc * gate_sc_one);
        h_wg_gs.resize(Eloc);
        h_wu.resize((size_t)Eloc * gate_w_one);
        h_wu_sc.resize((size_t)Eloc * gate_sc_one);
        h_wu_gs.resize(Eloc);
        h_wd.resize((size_t)Eloc * down_w_one);
        h_wd_sc.resize((size_t)Eloc * down_sc_one);
        h_wd_gs.resize(Eloc);
    }

    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        auto& lw = layers[l];
        std::string lp = "model.language_model.layers." + std::to_string(l);
        lw.is_linear = cfg.is_linear(l);
        if (lw.is_linear) lw.linear_idx = lin_counter++;
        else lw.full_idx = full_counter++;

        lw.attn_hc = load_hc(lp + ".attn_hyper_connection", true);
        lw.mlp_hc = load_hc(lp + ".mlp_hyper_connection", true);

        // PLE (layer 1 when ple_layer_ids = [2])
        int ple_idx = cfg.ple_index_for_layer(l);
        if (ple_idx >= 0) {
            lw.ple.present = true;
            lw.ple.ple_index = ple_idx;
            std::string pp = lp + ".ple";
            lw.ple.conv1d_w = load_bf16(pp + ".conv1d.weight");
            if (is_prequant_nvfp4(pp + ".key_proj.weight")) {
                lw.ple.key_proj_fp4 = load_prequant_nvfp4(pp + ".key_proj.weight", cfg.hc_count * D, cfg.ple_embed_dim);
            } else {
                lw.ple.key_proj = load_bf16(pp + ".key_proj.weight");
                lw.ple.key_proj_fp4 = quantize_nvfp4(lw.ple.key_proj, cfg.hc_count * D, cfg.ple_embed_dim);
            }
            if (is_prequant_nvfp4(pp + ".value_proj.weight")) {
                lw.ple.value_proj_fp4 = load_prequant_nvfp4(pp + ".value_proj.weight", D, cfg.ple_embed_dim);
            } else {
                lw.ple.value_proj = load_bf16(pp + ".value_proj.weight");
                lw.ple.value_proj_fp4 = quantize_nvfp4(lw.ple.value_proj, D, cfg.ple_embed_dim);
            }
            lw.ple.norm_conv = load_bf16(pp + ".norm_conv.weight");
            lw.ple.norm_key = load_bf16(pp + ".norm_key.weight");
            lw.ple.norm_query = load_bf16(pp + ".norm_query.weight");

            std::string ep = pp + ".ple_embedding";
            if (st.has(ep + ".ngram_embedding.weight_scale")) {
                const auto& ws_info = st.info(ep + ".ngram_embedding.weight_scale");
                if (ws_info.dtype == "BF16" && ws_info.nbytes == 2u) {
                    uint16_t raw_bf = 0;
                    st.read_into(ep + ".ngram_embedding.weight_scale", &raw_bf, sizeof(uint16_t));
                    uint32_t bits = static_cast<uint32_t>(raw_bf) << 16;
                    std::memcpy(&lw.ple.ngram_weight_scale, &bits, sizeof(float));
                } else if (ws_info.dtype == "F16" && ws_info.nbytes == 2u) {
                    uint16_t raw_f16 = 0;
                    st.read_into(ep + ".ngram_embedding.weight_scale", &raw_f16, sizeof(uint16_t));
                    __half_raw hr;
                    hr.x = raw_f16;
                    lw.ple.ngram_weight_scale = __half2float(__half(hr));
                } else {
                    st.read_into(ep + ".ngram_embedding.weight_scale", &lw.ple.ngram_weight_scale, sizeof(float));
                }
            }
            if (stream_experts) {
                st.read_into(ep + ".layer_multipliers", lw.ple.h_layer_multipliers, sizeof(lw.ple.h_layer_multipliers));
                st.read_into(ep + ".ngram_heads_vocab_sizes", lw.ple.h_head_vocab_sizes, sizeof(lw.ple.h_head_vocab_sizes));
                st.read_into(ep + ".ngram_heads_offsets", lw.ple.h_head_offsets, sizeof(lw.ple.h_head_offsets));
                lw.ple.shard_slices.resize(cfg.split_ngram_parts);
                for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                    std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                    if (s == 0) lw.ple.rows_per_shard = st.info(sname).shape[0];
                    lw.ple.shard_slices[s] = st.resolve(sname);
                }
                if (lw.ple.key_proj) { stream_release.push_back(lw.ple.key_proj); lw.ple.key_proj = nullptr; }
                if (lw.ple.value_proj) { stream_release.push_back(lw.ple.value_proj); lw.ple.value_proj = nullptr; }
                fprintf(stderr, "[warpgrid-qwen4] PLE n-gram table stays on storage: %d FP8 shards read per token\n",
                        cfg.split_ngram_parts);
            } else if (nvme_ple_active) {
                lw.ple.nvme_mode = true;
                st.read_into(ep + ".layer_multipliers", lw.ple.h_layer_multipliers, sizeof(lw.ple.h_layer_multipliers));
                st.read_into(ep + ".ngram_heads_vocab_sizes", lw.ple.h_head_vocab_sizes, sizeof(lw.ple.h_head_vocab_sizes));
                st.read_into(ep + ".ngram_heads_offsets", lw.ple.h_head_offsets, sizeof(lw.ple.h_head_offsets));
                lw.ple.shard_names.resize(cfg.split_ngram_parts);
                lw.ple.shard_mmaps.resize(cfg.split_ngram_parts, nullptr);
                lw.ple.shard_rows.resize(cfg.split_ngram_parts, 0);
                int mmapped = 0;
                for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                    std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                    const auto& m = st.info(sname);
                    if (m.shape.size() < 2 || m.shape[1] != 128) {
                        throw std::runtime_error("Qwen4Model NVMe PLE: unexpected shard shape for " + sname);
                    }
                    if (s == 0) {
                        lw.ple.rows_per_shard = m.shape[0];
                    }
                    lw.ple.shard_rows[s] = m.shape[0];
                    lw.ple.shard_names[s] = sname;
                    lw.ple.shard_mmaps[s] = st.tensor_ptr(sname);
                    if (lw.ple.shard_mmaps[s]) ++mmapped;
                }
                const float* fp8 = q4_cpu::fp8_e4m3_lut();
                for (int b = 0; b < 256; ++b) {
                    lw.ple.fp8_to_bf16_lut[b] = q4_cpu::f32_to_bf16_u16(fp8[b] * lw.ple.ngram_weight_scale);
                }
                if (!h_ple_pinned) {
                    Q4_CUDA_CHECK(cudaMallocHost(&h_ple_pinned, sizeof(uint16_t) * (size_t)max_batch_tokens * 2048));
                }
                lw.ple.offload = std::make_unique<Qwen4PleOffload>();
                lw.ple.offload->init(st, ep, cfg.split_ngram_parts, max_batch_tokens, true);
                fprintf(stderr, "[warpgrid-qwen4] PLE n-gram %d shards kept on NVMe (io=%s, 0 MiB VRAM, saved ~19.3 GiB, scale=%.6f)\n",
                        cfg.split_ngram_parts, lw.ple.offload->io_path().c_str(), lw.ple.ngram_weight_scale);
            } else {
                lw.ple.d_layer_multipliers = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".layer_multipliers", scratch));
                lw.ple.d_head_vocab_sizes = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".ngram_heads_vocab_sizes", scratch));
                lw.ple.d_head_offsets = reinterpret_cast<int64_t*>(st.load_to_gpu(ep + ".ngram_heads_offsets", scratch));
                size_t free_vram = 0, total_vram = 0;
                cudaMemGetInfo(&free_vram, &total_vram);
                bool ple_host_mapped = low_mem || (total_vram < (size_t)46ULL * 1024 * 1024 * 1024);
                fprintf(stderr, "[warpgrid-qwen4] Loading %d FP8 PLE n-gram shards (scale=%.6f, placement=%s)...\n",
                        cfg.split_ngram_parts, lw.ple.ngram_weight_scale,
                        ple_host_mapped ? "pinned-host-mapped" : "gpu-vram");
                lw.ple.h_shard_ptrs.resize(cfg.split_ngram_parts);
                for (int s = 0; s < cfg.split_ngram_parts; ++s) {
                    std::string sname = ep + ".ngram_embedding.shard_" + std::to_string(s) + ".weight";
                    const auto& m = st.info(sname);
                    if (s == 0) {
                        lw.ple.rows_per_shard = m.shape[0];
                    }
                    if (ple_host_mapped) {
                        void* h_ptr = nullptr;
                        void* d_ptr = nullptr;
                        Q4_CUDA_CHECK(cudaHostAlloc(&h_ptr, m.nbytes, cudaHostAllocMapped));
                        owned_host_allocs.push_back(h_ptr);
                        st.read_slice(sname, 0, h_ptr, m.nbytes);
                        Q4_CUDA_CHECK(cudaHostGetDevicePointer(&d_ptr, h_ptr, 0));
                        lw.ple.h_shard_ptrs[s] = reinterpret_cast<uint8_t*>(d_ptr);
                    } else {
                        lw.ple.h_shard_ptrs[s] = reinterpret_cast<uint8_t*>(st.load_to_gpu(sname, scratch));
                    }
                }
                lw.ple.d_shard_ptrs = reinterpret_cast<uint8_t**>(gpu_alloc(sizeof(uint8_t*) * cfg.split_ngram_parts));
                Q4_CUDA_CHECK(cudaMemcpy(lw.ple.d_shard_ptrs, lw.ple.h_shard_ptrs.data(),
                                         sizeof(uint8_t*) * cfg.split_ngram_parts, cudaMemcpyHostToDevice));
            }
        }

        if (lw.is_linear) {
            std::string ap = lp + ".linear_attn";
            lw.lin_A_log = load_bf16_rows(ap + ".A_log", tp_rank * lin_vh_loc, lin_vh_loc, 1);
            lw.lin_dt_bias = load_bf16_rows(ap + ".dt_bias", tp_rank * lin_vh_loc, lin_vh_loc, 1);
            lw.lin_conv1d_w = load_bf16_lin_qkv(ap + ".conv1d.weight", cfg.linear_conv_kernel_dim);
            if (tp_size == 1 && is_prequant_nvfp4(ap + ".in_proj_qkv.weight") &&
                is_prequant_nvfp4(ap + ".in_proj_z.weight")) {
                load_prequant_nvfp4_pair(
                    ap + ".in_proj_qkv.weight", lin_conv_dim_loc,
                    ap + ".in_proj_z.weight", val_dim_loc, D,
                    lw.lin_qkv_fp4, lw.lin_z_fp4, lw.lin_qkvz_fp4);
            } else if (tp_size == 1 && is_prequant_nvfp4(ap + ".in_proj_qkv.weight")) {
                lw.lin_qkv_fp4 = load_prequant_nvfp4(ap + ".in_proj_qkv.weight", lin_conv_dim_loc, D);
                lw.lin_z_fp4   = load_prequant_nvfp4(ap + ".in_proj_z.weight", val_dim_loc, D);
            } else {
                lw.lin_in_proj_qkv = load_bf16_lin_qkv(ap + ".in_proj_qkv.weight", D);
                lw.lin_in_proj_z = load_bf16_rows(ap + ".in_proj_z.weight", tp_rank * val_dim_loc, val_dim_loc, D);
                lw.lin_in_proj_qkvz = reinterpret_cast<__nv_bfloat16*>(
                    gpu_alloc(sizeof(__nv_bfloat16) * (size_t)(lin_conv_dim_loc + val_dim_loc) * D));
                Q4_CUDA_CHECK(cudaMemcpyAsync(lw.lin_in_proj_qkvz, lw.lin_in_proj_qkv,
                                              sizeof(__nv_bfloat16) * (size_t)lin_conv_dim_loc * D,
                                              cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(lw.lin_in_proj_qkvz + (size_t)lin_conv_dim_loc * D, lw.lin_in_proj_z,
                                              sizeof(__nv_bfloat16) * (size_t)val_dim_loc * D,
                                              cudaMemcpyDeviceToDevice, stream));
                lw.lin_qkvz_fp4 = quantize_nvfp4(lw.lin_in_proj_qkvz, lin_conv_dim_loc + val_dim_loc, D);
                lw.lin_qkv_mxfp8 = quantize_mxfp8(lw.lin_in_proj_qkv, lin_conv_dim_loc, D);
                lw.lin_z_mxfp8   = quantize_mxfp8(lw.lin_in_proj_z, val_dim_loc, D);
            }
            lw.lin_in_proj_a = load_bf16_rows(ap + ".in_proj_a.weight", tp_rank * lin_vh_loc, lin_vh_loc, D);
            lw.lin_in_proj_b = load_bf16_rows(ap + ".in_proj_b.weight", tp_rank * lin_vh_loc, lin_vh_loc, D);
            lw.lin_in_proj_ab = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * (size_t)(2 * lin_vh_loc) * D));
            Q4_CUDA_CHECK(cudaMemcpyAsync(lw.lin_in_proj_ab, lw.lin_in_proj_a,
                                          sizeof(__nv_bfloat16) * (size_t)lin_vh_loc * D,
                                          cudaMemcpyDeviceToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(lw.lin_in_proj_ab + (size_t)lin_vh_loc * D, lw.lin_in_proj_b,
                                          sizeof(__nv_bfloat16) * (size_t)lin_vh_loc * D,
                                          cudaMemcpyDeviceToDevice, stream));
            lw.lin_norm_w = load_bf16(ap + ".norm.weight");
            if (tp_size == 1 && is_prequant_nvfp4(ap + ".out_proj.weight")) {
                lw.lin_out_fp4 = load_prequant_nvfp4(ap + ".out_proj.weight", D, val_dim_loc);
            } else {
                lw.lin_out_proj = load_bf16_cols(ap + ".out_proj.weight", D, tp_rank * val_dim_loc, val_dim_loc,
                                                 cfg.linear_num_value_heads * cfg.linear_value_head_dim);
                lw.lin_out_fp4 = quantize_nvfp4(lw.lin_out_proj, D, val_dim_loc);
                lw.lin_out_mxfp8 = quantize_mxfp8(lw.lin_out_proj, D, val_dim_loc);
            }
            if (stream_experts) {
                for (__nv_bfloat16** w : {&lw.lin_in_proj_qkv, &lw.lin_in_proj_z, &lw.lin_in_proj_qkvz, &lw.lin_out_proj}) {
                    if (*w) {
                        stream_release.push_back(*w);
                        *w = nullptr;
                    }
                }
                if (lw.lin_qkvz_fp4.fp4 != nullptr) {
                    for (__nv_bfloat16** w : {&lw.lin_in_proj_a, &lw.lin_in_proj_b}) {
                        if (*w) {
                            stream_release.push_back(*w);
                            *w = nullptr;
                        }
                    }
                } else if (lw.lin_in_proj_ab) {
                    stream_release.push_back(lw.lin_in_proj_ab);
                    lw.lin_in_proj_ab = nullptr;
                }
            }
        } else {
            std::string ap = lp + ".self_attn";
            int idx_qk_dim_l = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
            bool idx_qk_loaded = false;
            if (tp_size == 1 && is_prequant_nvfp4(ap + ".q_proj.weight")) {
                const bool can_quad = is_prequant_nvfp4(ap + ".k_proj.weight") &&
                                      is_prequant_nvfp4(ap + ".v_proj.weight") &&
                                      is_prequant_nvfp4(ap + ".indexer.index_qk_proj.weight");
                if (can_quad) {
                    // SPEC-20B: Zero-extra-VRAM contiguous 4-segment stack [Q; K; V; IdxQK]
                    const int n0 = q_dim_loc * 2;
                    const int n1 = kv_dim_loc;
                    const int n2 = kv_dim_loc;
                    const int n3 = idx_qk_dim_l;
                    const int n_tot = n0 + n1 + n2 + n3;
                    const size_t fp4_row = static_cast<size_t>(D >> 1);
                    const size_t sc_row  = static_cast<size_t>(D >> 4);
                    const size_t fp4_0 = static_cast<size_t>(n0) * fp4_row;
                    const size_t fp4_1 = static_cast<size_t>(n1) * fp4_row;
                    const size_t fp4_2 = static_cast<size_t>(n2) * fp4_row;
                    const size_t fp4_3 = static_cast<size_t>(n3) * fp4_row;
                    const size_t sc_0  = static_cast<size_t>(n0) * sc_row;
                    const size_t sc_1  = static_cast<size_t>(n1) * sc_row;
                    const size_t sc_2  = static_cast<size_t>(n2) * sc_row;
                    const size_t sc_3  = static_cast<size_t>(n3) * sc_row;

                    uint8_t* d_fp4 = reinterpret_cast<uint8_t*>(gpu_alloc(fp4_0 + fp4_1 + fp4_2 + fp4_3));
                    uint8_t* d_sc  = reinterpret_cast<uint8_t*>(gpu_alloc(sc_0 + sc_1 + sc_2 + sc_3));

                    const std::string nm0 = ap + ".q_proj.weight";
                    const std::string nm1 = ap + ".k_proj.weight";
                    const std::string nm2 = ap + ".v_proj.weight";
                    const std::string nm3 = ap + ".indexer.index_qk_proj.weight";

                    scratch.resize(std::max({fp4_0, fp4_1, fp4_2, fp4_3}));
                    st.read_into(nm0, scratch.data(), fp4_0);
                    Q4_CUDA_CHECK(cudaMemcpy(d_fp4, scratch.data(), fp4_0, cudaMemcpyHostToDevice));
                    st.read_into(nm1, scratch.data(), fp4_1);
                    Q4_CUDA_CHECK(cudaMemcpy(d_fp4 + fp4_0, scratch.data(), fp4_1, cudaMemcpyHostToDevice));
                    st.read_into(nm2, scratch.data(), fp4_2);
                    Q4_CUDA_CHECK(cudaMemcpy(d_fp4 + fp4_0 + fp4_1, scratch.data(), fp4_2, cudaMemcpyHostToDevice));
                    st.read_into(nm3, scratch.data(), fp4_3);
                    Q4_CUDA_CHECK(cudaMemcpy(d_fp4 + fp4_0 + fp4_1 + fp4_2, scratch.data(), fp4_3, cudaMemcpyHostToDevice));

                    scratch.resize(std::max({sc_0, sc_1, sc_2, sc_3}));
                    st.read_into(nm0 + "_scale", scratch.data(), sc_0);
                    Q4_CUDA_CHECK(cudaMemcpy(d_sc, scratch.data(), sc_0, cudaMemcpyHostToDevice));
                    st.read_into(nm1 + "_scale", scratch.data(), sc_1);
                    Q4_CUDA_CHECK(cudaMemcpy(d_sc + sc_0, scratch.data(), sc_1, cudaMemcpyHostToDevice));
                    st.read_into(nm2 + "_scale", scratch.data(), sc_2);
                    Q4_CUDA_CHECK(cudaMemcpy(d_sc + sc_0 + sc_1, scratch.data(), sc_2, cudaMemcpyHostToDevice));
                    st.read_into(nm3 + "_scale", scratch.data(), sc_3);
                    Q4_CUDA_CHECK(cudaMemcpy(d_sc + sc_0 + sc_1 + sc_2, scratch.data(), sc_3, cudaMemcpyHostToDevice));

                    const float gs0 = load_global_scale(nm0);
                    const float gs1 = load_global_scale(nm1);
                    const float gs2 = load_global_scale(nm2);
                    const float gs3 = load_global_scale(nm3);

                    lw.attn_q_fp4 = Qwen4Nvfp4Weight{d_fp4, d_sc, gs0, true, 0, 0.0f, n0, D};
                    lw.attn_k_fp4 = Qwen4Nvfp4Weight{d_fp4 + fp4_0, d_sc + sc_0, gs1, true, 0, 0.0f, n1, D};
                    lw.attn_v_fp4 = Qwen4Nvfp4Weight{d_fp4 + fp4_0 + fp4_1, d_sc + sc_0 + sc_1, gs2, true, 0, 0.0f, n2, D};
                    lw.attn_kv_fp4 = Qwen4Nvfp4Weight{
                        d_fp4 + fp4_0, d_sc + sc_0, gs1, true, (gs1 == gs2) ? 0 : n1, gs2, n1 + n2, D};
                    lw.idx_qk_fp4 = Qwen4Nvfp4Weight{
                        d_fp4 + fp4_0 + fp4_1 + fp4_2, d_sc + sc_0 + sc_1 + sc_2, gs3, true, 0, 0.0f, n3, D};
                    lw.attn_qkvi_fp4 = Qwen4Nvfp4Weight{d_fp4, d_sc, gs0, true, 0, 0.0f, n_tot, D};
                    lw.attn_qkvi_qs = Qwen4Nvfp4QuadScale{n0, n0 + n1, n0 + n1 + n2, gs0, gs1, gs2, gs3};
                    idx_qk_loaded = true;
                } else {
                    lw.attn_q_fp4 = load_prequant_nvfp4(ap + ".q_proj.weight", q_dim_loc * 2, D);
                    if (is_prequant_nvfp4(ap + ".k_proj.weight") && is_prequant_nvfp4(ap + ".v_proj.weight")) {
                        load_prequant_nvfp4_pair(
                            ap + ".k_proj.weight", kv_dim_loc,
                            ap + ".v_proj.weight", kv_dim_loc, D,
                            lw.attn_k_fp4, lw.attn_v_fp4, lw.attn_kv_fp4);
                    } else {
                        lw.attn_k_fp4 = load_prequant_nvfp4(ap + ".k_proj.weight", kv_dim_loc, D);
                        lw.attn_v_fp4 = load_prequant_nvfp4(ap + ".v_proj.weight", kv_dim_loc, D);
                    }
                }
                lw.attn_o_fp4 = load_prequant_nvfp4(ap + ".o_proj.weight", D, q_dim_loc);
            } else {
                lw.attn_q_proj = load_bf16_rows(ap + ".q_proj.weight", tp_rank * q_dim_loc * 2, q_dim_loc * 2, D);
                lw.attn_k_proj = load_bf16_rows(ap + ".k_proj.weight", tp_rank * kv_dim_loc, kv_dim_loc, D);
                lw.attn_v_proj = load_bf16_rows(ap + ".v_proj.weight", tp_rank * kv_dim_loc, kv_dim_loc, D);
                lw.attn_o_proj = load_bf16_cols(ap + ".o_proj.weight", D, tp_rank * q_dim_loc, q_dim_loc,
                                                cfg.num_attention_heads * cfg.head_dim);
                lw.attn_q_fp4 = quantize_nvfp4(lw.attn_q_proj, q_dim_loc * 2, D);
                lw.attn_k_fp4 = quantize_nvfp4(lw.attn_k_proj, kv_dim_loc, D);
                lw.attn_v_fp4 = quantize_nvfp4(lw.attn_v_proj, kv_dim_loc, D);
                lw.attn_o_fp4 = quantize_nvfp4(lw.attn_o_proj, D, q_dim_loc);
                lw.attn_q_mxfp8  = quantize_mxfp8(lw.attn_q_proj, q_dim_loc * 2, D);
                lw.attn_k_mxfp8  = quantize_mxfp8(lw.attn_k_proj, kv_dim_loc, D);
                lw.attn_v_mxfp8  = quantize_mxfp8(lw.attn_v_proj, kv_dim_loc, D);
                lw.attn_o_mxfp8  = quantize_mxfp8(lw.attn_o_proj, D, q_dim_loc);
            }
            lw.attn_q_norm = load_bf16(ap + ".q_norm.weight");
            lw.attn_k_norm = load_bf16(ap + ".k_norm.weight");
            if (!idx_qk_loaded) {
                if (is_prequant_nvfp4(ap + ".indexer.index_qk_proj.weight")) {
                    lw.idx_qk_fp4 = load_prequant_nvfp4(ap + ".indexer.index_qk_proj.weight", idx_qk_dim_l, D);
                } else {
                    lw.idx_qk_proj = load_bf16(ap + ".indexer.index_qk_proj.weight");
                    lw.idx_qk_fp4 = quantize_nvfp4(lw.idx_qk_proj, idx_qk_dim_l, D);
                    lw.idx_qk_mxfp8 = quantize_mxfp8(lw.idx_qk_proj, idx_qk_dim_l, D);
                }
            }
            lw.idx_q_norm = load_bf16(ap + ".indexer.q_layernorm.weight");
            lw.idx_k_norm = load_bf16(ap + ".indexer.k_layernorm.weight");
            if (stream_experts) {
                for (__nv_bfloat16** w : {&lw.attn_q_proj, &lw.attn_k_proj, &lw.attn_v_proj, &lw.attn_o_proj, &lw.idx_qk_proj}) {
                    if (*w) {
                        stream_release.push_back(*w);
                        *w = nullptr;
                    }
                }
            }
        }

        // MoE router + sharded shared expert
        std::string mp = lp + ".mlp";
        lw.moe_gate = load_bf16(mp + ".gate.weight");
        if (tp_size == 1 && is_prequant_nvfp4(mp + ".shared_expert.gate_proj.weight") &&
            is_prequant_nvfp4(mp + ".shared_expert.up_proj.weight")) {
            load_prequant_nvfp4_pair(
                mp + ".shared_expert.gate_proj.weight", sh_inter_loc,
                mp + ".shared_expert.up_proj.weight", sh_inter_loc, D,
                lw.shared_gate_fp4, lw.shared_up_fp4, lw.shared_gate_up_fp4);
            lw.shared_down_fp4 = load_prequant_nvfp4(mp + ".shared_expert.down_proj.weight", D, sh_inter_loc);
        } else if (tp_size == 1 && is_prequant_nvfp4(mp + ".shared_expert.gate_proj.weight")) {
            lw.shared_gate_fp4 = load_prequant_nvfp4(mp + ".shared_expert.gate_proj.weight", sh_inter_loc, D);
            lw.shared_up_fp4   = load_prequant_nvfp4(mp + ".shared_expert.up_proj.weight", sh_inter_loc, D);
            lw.shared_down_fp4 = load_prequant_nvfp4(mp + ".shared_expert.down_proj.weight", D, sh_inter_loc);
        } else {
            lw.shared_gate_proj = load_bf16_rows(mp + ".shared_expert.gate_proj.weight", tp_rank * sh_inter_loc, sh_inter_loc, D);
            lw.shared_up_proj = load_bf16_rows(mp + ".shared_expert.up_proj.weight", tp_rank * sh_inter_loc, sh_inter_loc, D);
            lw.shared_gate_up_proj = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * (size_t)(2 * sh_inter_loc) * D));
            Q4_CUDA_CHECK(cudaMemcpyAsync(lw.shared_gate_up_proj, lw.shared_gate_proj,
                                          sizeof(__nv_bfloat16) * (size_t)sh_inter_loc * D,
                                          cudaMemcpyDeviceToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(lw.shared_gate_up_proj + (size_t)sh_inter_loc * D, lw.shared_up_proj,
                                          sizeof(__nv_bfloat16) * (size_t)sh_inter_loc * D,
                                          cudaMemcpyDeviceToDevice, stream));
            lw.shared_down_proj = load_bf16_cols(mp + ".shared_expert.down_proj.weight", D, tp_rank * sh_inter_loc, sh_inter_loc,
                                                 cfg.shared_expert_intermediate_size);
            lw.shared_gate_up_fp4 = quantize_nvfp4(lw.shared_gate_up_proj, 2 * sh_inter_loc, D);
            lw.shared_down_fp4 = quantize_nvfp4(lw.shared_down_proj, D, sh_inter_loc);
            lw.shared_gate_up_mxfp8 = quantize_mxfp8(lw.shared_gate_up_proj, 2 * sh_inter_loc, D);
            lw.shared_down_mxfp8 = quantize_mxfp8(lw.shared_down_proj, D, sh_inter_loc);
        }
        lw.shared_expert_gate = load_bf16(mp + ".shared_expert_gate.weight");
        if (stream_experts) {
            for (__nv_bfloat16** w : {&lw.shared_gate_proj, &lw.shared_up_proj, &lw.shared_gate_up_proj, &lw.shared_down_proj}) {
                if (*w) {
                    stream_release.push_back(*w);
                    *w = nullptr;
                }
            }
            flush_release();
            continue;
        }

        // Resident VRAM MoE upload only when 3-Tier Hybrid MoE is NOT active
        if (!use_hybrid_3tier) {
            const std::string w_suf  = checkpoint_moe_q3 ? ".weight_q3" : ".weight";
            const std::string sc_suf = checkpoint_moe_fp8 ? ".weight_scale_inv" : (checkpoint_moe_q3 ? ".weight_q3_scale" : ".weight_scale");
            const std::string gs_suf = checkpoint_moe_q3 ? ".weight_q3_scale_2" : ".weight_scale_2";
            for (int el = 0; el < Eloc; ++el) {
                int e = e_start_loc + el;
                std::string ep = mp + ".experts." + std::to_string(e);
                st.read_into(ep + ".gate_proj" + w_suf,  h_wg.data() + (size_t)el * gate_w_one, gate_w_one);
                st.read_into(ep + ".gate_proj" + sc_suf, h_wg_sc.data() + (size_t)el * gate_sc_one, gate_sc_one);
                if (checkpoint_moe_fp8) h_wg_gs[el] = 1.0f;
                else st.read_into(ep + ".gate_proj" + gs_suf, &h_wg_gs[el], sizeof(float));

                st.read_into(ep + ".up_proj" + w_suf,  h_wu.data() + (size_t)el * gate_w_one, gate_w_one);
                st.read_into(ep + ".up_proj" + sc_suf, h_wu_sc.data() + (size_t)el * gate_sc_one, gate_sc_one);
                if (checkpoint_moe_fp8) h_wu_gs[el] = 1.0f;
                else st.read_into(ep + ".up_proj" + gs_suf, &h_wu_gs[el], sizeof(float));

                st.read_into(ep + ".down_proj" + w_suf,  h_wd.data() + (size_t)el * down_w_one, down_w_one);
                st.read_into(ep + ".down_proj" + sc_suf, h_wd_sc.data() + (size_t)el * down_sc_one, down_sc_one);
                if (checkpoint_moe_fp8) h_wd_gs[el] = 1.0f;
                else st.read_into(ep + ".down_proj" + gs_suf, &h_wd_gs[el], sizeof(float));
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

            Q4_CUDA_CHECK(cudaMemcpy(lw.w_gate,    h_wg.data(),    h_wg.size(),    cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(lw.w_gate_sc, h_wg_sc.data(), h_wg_sc.size(), cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(lw.w_gate_gs, h_wg_gs.data(), sizeof(float) * Eloc, cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(lw.w_up,      h_wu.data(),    h_wu.size(),    cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(lw.w_up_sc,   h_wu_sc.data(), h_wu_sc.size(), cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(lw.w_up_gs,   h_wu_gs.data(), sizeof(float) * Eloc, cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(lw.w_down,    h_wd.data(),    h_wd.size(),    cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(lw.w_down_sc, h_wd_sc.data(), h_wd_sc.size(), cudaMemcpyHostToDevice));
            Q4_CUDA_CHECK(cudaMemcpy(lw.w_down_gs, h_wd_gs.data(), sizeof(float) * Eloc, cudaMemcpyHostToDevice));
        }
    }

    h_ple_tok_hist.assign(max_slots, {cfg.eos_token_id, cfg.eos_token_id});
    h_ple_tok_hist_pre.assign(max_slots, {cfg.eos_token_id, cfg.eos_token_id});

    // Allocate per-slot state (using per-rank sharded dimensions!)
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
    decode_graph_ready.assign(max_slots, false);
    verify_graphs.assign(max_slots, std::vector<cudaGraphExec_t>(9, nullptr));
    rollback_graphs.assign(max_slots, std::vector<cudaGraphExec_t>(8, nullptr));
    batch_verify_graphs.assign(max_slots + 1, std::vector<cudaGraphExec_t>(9, nullptr));
    batch_sparse_graphs.assign(max_slots + 1, std::vector<cudaGraphExec_t>(9, nullptr));
    for (int s = 0; s < max_slots; ++s) {
        auto& sl = slots[s];
        sl.lin_conv_state.resize(n_lin);
        sl.lin_ssm_state.resize(n_lin);
        for (int i = 0; i < n_lin; ++i) {
            sl.lin_conv_state[i] = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim));
            sl.lin_ssm_state[i] = reinterpret_cast<float*>(
                gpu_alloc(sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim));
        }
        if (kv_dtype == KvDtype::FP8) {
            sl.k_cache_fp8.resize(n_full);
            sl.v_cache_fp8.resize(n_full);
            sl.k_scale.resize(n_full);
            sl.v_scale.resize(n_full);
        } else {
            sl.k_cache.resize(n_full);
            sl.v_cache.resize(n_full);
        }
        sl.idx_k_tail.resize(n_full);
        sl.idx_comp_k.resize(n_full);
        for (int i = 0; i < n_full; ++i) {
            if (kv_dtype == KvDtype::FP8) {
                size_t kv_fp8_bytes = sizeof(uint8_t) * (size_t)max_seq_len * kv_heads_loc * cfg.head_dim;
                size_t kv_sc_bytes  = sizeof(float)   * (size_t)max_seq_len * kv_heads_loc;
                sl.k_cache_fp8[i] = reinterpret_cast<uint8_t*>(gpu_alloc(kv_fp8_bytes));
                sl.v_cache_fp8[i] = reinterpret_cast<uint8_t*>(gpu_alloc(kv_fp8_bytes));
                sl.k_scale[i]     = reinterpret_cast<float*>(gpu_alloc(kv_sc_bytes));
                sl.v_scale[i]     = reinterpret_cast<float*>(gpu_alloc(kv_sc_bytes));
            } else {
                size_t kv_bytes = sizeof(__nv_bfloat16) * (size_t)max_seq_len * kv_heads_loc * cfg.head_dim;
                sl.k_cache[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
                sl.v_cache[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(kv_bytes));
            }
            sl.idx_k_tail[i] = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim));
            sl.idx_comp_k[i] = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_groups * cfg.indexer_head_dim));
        }
        sl.ple_tok_hist = reinterpret_cast<int64_t*>(gpu_alloc(sizeof(int64_t) * (cfg.ngram_size - 1)));
        sl.ple_tok_hist_pre = reinterpret_cast<int64_t*>(gpu_alloc(sizeof(int64_t) * (cfg.ngram_size - 1)));
        sl.ple_conv_state = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * ple_conv_state_len * hc_D));
        // Local cache zeroing without TP broadcast (all ranks execute load() independently)
        size_t conv_bytes = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
        size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        for (int i = 0; i < n_lin; ++i) {
            Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_conv_state[i], 0, conv_bytes, stream));
            Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_ssm_state[i], 0, ssm_bytes, stream));
        }
        size_t tail_bytes = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        for (int i = 0; i < n_full; ++i) Q4_CUDA_CHECK(cudaMemsetAsync(sl.idx_k_tail[i], 0, tail_bytes, stream));
        int64_t init_hist[2] = { cfg.eos_token_id, cfg.eos_token_id };
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist, init_hist, sizeof(init_hist), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.ple_conv_state, 0, sizeof(__nv_bfloat16) * ple_conv_state_len * hc_D, stream));
    }
    if (kv_dtype == KvDtype::FP8) {
        const double bf16_mib = (double)max_slots * n_full * 2.0 * max_seq_len * kv_heads_loc * cfg.head_dim * sizeof(__nv_bfloat16) / (1024.0 * 1024.0);
        const double fp8_mib  = (double)max_slots * n_full * 2.0 * max_seq_len * kv_heads_loc * ((double)cfg.head_dim * sizeof(uint8_t) + sizeof(float)) / (1024.0 * 1024.0);
        const double saved_mib = bf16_mib - fp8_mib;
        const double saved_pct = (bf16_mib > 0.0) ? (100.0 * saved_mib / bf16_mib) : 0.0;
        fprintf(stderr,
                "[warpgrid-qwen4] SPEC-18B Dynamic FP8 E4M3 KV cache enabled: %.1f MiB used (vs %.1f MiB BF16, saved %.1f MiB / %.1f%%; slots=%d, max_seq=%d, full_layers=%d)\n",
                fp8_mib, bf16_mib, saved_mib, saved_pct, max_slots, max_seq_len, n_full);
    }

    // Allocate scratch buffers (padded to multiple of 16 rows for Blackwell MXFP8 cuBLASLt)
    size_t T = (size_t)((max_batch_tokens + 15) / 16) * 16;
    if (has_blackwell_tc && fast_fp8) {
        size_t max_K = (size_t)std::max(hc_D, lin_conv_dim);
        size_t T_s_pad = ((T + 127) / 128) * 128;
        d_mxfp8_x  = reinterpret_cast<uint8_t*>(gpu_alloc(T * max_K));
        d_mxfp8_sc = reinterpret_cast<uint8_t*>(gpu_alloc(T_s_pad * (max_K / 32)));
    }
    d_tokens       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T));
    d_pos          = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_argmax       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
    d_embed        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_hyper        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_hyper_norm   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_hc_down      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.hc_lowrank));
    d_hc_up        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_hc_inj       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.hc_count));
    d_mixed        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_sub_out      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));

    d_ple_emb      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.ple_embed_dim));
    d_ple_key      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_ple_val      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_ple_qnorm    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_ple_gv       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));
    d_ple_gv_norm  = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * hc_D));

    d_lin_qkvz     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * (lin_conv_dim + cfg.linear_num_value_heads * cfg.linear_value_head_dim)));
    d_lin_qkv      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * lin_conv_dim));
    d_lin_qkv_conv = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * lin_conv_dim));
    d_lin_z        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads * cfg.linear_value_head_dim));
    d_lin_ab       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * 2 * cfg.linear_num_value_heads));
    d_lin_a        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads));
    d_lin_b        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads));
    d_lin_out      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.linear_num_value_heads * cfg.linear_value_head_dim));
    {
        size_t dn_chunks = std::max<size_t>(1, T / 64);
        size_t dn_TD = (size_t)lin_vh_loc * T * cfg.linear_value_head_dim;
        size_t dn_CC = (size_t)lin_vh_loc * dn_chunks * 64 * 64;
        d_dn_Q      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * dn_TD));
        d_dn_K      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * dn_TD));
        d_dn_Qs     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * dn_TD));
        d_dn_Ks     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * dn_TD));
        d_dn_Kbg    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * dn_TD));
        d_dn_Vb     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * dn_TD));
        d_dn_S_bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)lin_vh_loc * 128 * 128));
        d_dn_A      = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * dn_CC));
        d_dn_M      = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * dn_CC));
        d_dn_Twy    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * dn_CC));
        d_dn_M_bf16 = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * dn_CC));
        d_dn_G      = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)lin_vh_loc * T));
        d_dn_Glast  = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)lin_vh_loc * dn_chunks));
        d_dn_beta   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)lin_vh_loc * T));
    }

    int q_dim = cfg.num_attention_heads * cfg.head_dim;
    int kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    int idx_q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
    int grp_budget = std::min(max_groups, cfg.indexer_budget / cfg.indexer_compress_ratio);

    d_attn_qproj   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim * 2));
    d_attn_q       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim));
    d_attn_gate    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim));
    d_attn_k       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * kv_dim));
    d_attn_v       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * kv_dim));
    d_attn_kv      = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * 2 * kv_dim));
    d_attn_qkvi    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (q_dim * 2 + 2 * kv_dim + idx_qk_dim)));
    d_attn_out     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * q_dim));
    d_idx_qk       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * idx_qk_dim));
    d_idx_q        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * idx_q_dim));
    d_qsa_scores   = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * T * max_groups));
    d_qsa_sel      = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * grp_budget));
    max_batch_logits = std::max(8, max_slots * 8);
    d_attn_part_o  = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)max_batch_logits * cfg.num_attention_heads * 8 * cfg.head_dim));
    d_attn_part_ml = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)max_batch_logits * cfg.num_attention_heads * 8 * 2));

    d_router_logits = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * E));
    d_topk_ids      = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    d_topk_weights  = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * T * cfg.num_experts_per_tok));
    d_moe_exp_counts  = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * E));
    d_moe_exp_offsets = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (E + 1)));
    d_moe_exp_cursors = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * E));
    d_moe_sorted_tk   = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    d_moe_tk_to_sorted= reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * T * cfg.num_experts_per_tok));
    d_moe_x_sorted    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)T * cfg.num_experts_per_tok * D));
    d_moe_down_sorted = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)T * cfg.num_experts_per_tok * D));
    d_verify_argmax = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_batch_logits));
    d_moe_act       = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.num_experts_per_tok * inter));
    d_shared_gate_up= reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * 2 * cfg.shared_expert_intermediate_size));
    d_shared_gate   = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.shared_expert_intermediate_size));
    d_shared_up     = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * cfg.shared_expert_intermediate_size));
    d_shared_out    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T * D));
    d_shared_glogit = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * T));

    d_logits        = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_batch_logits * (size_t)cfg.vocab_size));
    d_logits_f32    = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)max_batch_logits * (size_t)cfg.vocab_size));
    d_verify_argmax_val = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * 8));
    d_sampled_summaries = reinterpret_cast<SampledRowSummary*>(gpu_alloc(sizeof(SampledRowSummary) * (size_t)kSampledVerifyMaxRows));
    d_sampled_cands     = reinterpret_cast<SampledCand*>(gpu_alloc(sizeof(SampledCand) * (size_t)kSampledVerifyMaxRows * kSampledVerifyMaxCand));
    d_dry_entries       = reinterpret_cast<SparseDryEntry*>(gpu_alloc(sizeof(SparseDryEntry) * (size_t)kMaxGpuDryTotal));
    d_dry_offsets       = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)(kSampledVerifyMaxRows + 1)));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_sampled_sums_pin, sizeof(SampledRowSummary) * (size_t)kSampledVerifyMaxRows, cudaHostAllocDefault));
    Q4_CUDA_CHECK(cudaHostAlloc(&h_sampled_cands_pin, sizeof(SampledCand) * (size_t)kSampledVerifyMaxRows * kSampledVerifyMaxCand, cudaHostAllocDefault));

    // Batched multi-slot pointer tables
    d_batch_pos            = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * max_slots));
    d_batch_conv_ptrs      = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_lin * max_slots));
    d_batch_conv_snap_ptrs = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_lin * max_slots));
    d_batch_ssm_ptrs       = reinterpret_cast<float**>(gpu_alloc(sizeof(float*) * n_lin * max_slots));
    d_batch_ssm_snap_ptrs  = reinterpret_cast<float**>(gpu_alloc(sizeof(float*) * n_lin * max_slots));
    d_batch_k_ptrs         = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    d_batch_v_ptrs         = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    if (kv_dtype == KvDtype::FP8) {
        d_batch_k_fp8_ptrs   = reinterpret_cast<uint8_t**>(gpu_alloc(sizeof(uint8_t*) * n_full * max_slots));
        d_batch_v_fp8_ptrs   = reinterpret_cast<uint8_t**>(gpu_alloc(sizeof(uint8_t*) * n_full * max_slots));
        d_batch_k_scale_ptrs = reinterpret_cast<float**>(gpu_alloc(sizeof(float*) * n_full * max_slots));
        d_batch_v_scale_ptrs = reinterpret_cast<float**>(gpu_alloc(sizeof(float*) * n_full * max_slots));
    }
    d_batch_qsa_tail_ptrs  = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    d_batch_qsa_comp_ptrs  = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    d_batch_qsa_snap_ptrs  = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * n_full * max_slots));
    d_batch_ple_hist_ptrs  = reinterpret_cast<int64_t**>(gpu_alloc(sizeof(int64_t*) * max_slots));
    d_batch_ple_conv_ptrs  = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * max_slots));
    d_batch_ple_snap_ptrs  = reinterpret_cast<__nv_bfloat16**>(gpu_alloc(sizeof(__nv_bfloat16*) * max_slots));
    h_batch_conv_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_conv_snap_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_ssm_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_ssm_snap_ptrs.assign((size_t)n_lin * max_slots, nullptr);
    h_batch_k_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_v_ptrs.assign((size_t)n_full * max_slots, nullptr);
    if (kv_dtype == KvDtype::FP8) {
        h_batch_k_fp8_ptrs.assign((size_t)n_full * max_slots, nullptr);
        h_batch_v_fp8_ptrs.assign((size_t)n_full * max_slots, nullptr);
        h_batch_k_scale_ptrs.assign((size_t)n_full * max_slots, nullptr);
        h_batch_v_scale_ptrs.assign((size_t)n_full * max_slots, nullptr);
    }
    h_batch_qsa_tail_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_qsa_comp_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_qsa_snap_ptrs.assign((size_t)n_full * max_slots, nullptr);
    h_batch_ple_hist_ptrs.assign((size_t)max_slots, nullptr);
    h_batch_ple_conv_ptrs.assign((size_t)max_slots, nullptr);
    h_batch_ple_snap_ptrs.assign((size_t)max_slots, nullptr);

    if (const char* tm = std::getenv("WARPGRID_Q4_TAP_MODE")) {
        tap_mode = std::atoi(tm);
    }
    if (const char* bs = std::getenv("WARPGRID_Q4_BATCH_SPEC")) {
        batch_spec_enabled = (std::atoi(bs) != 0);
    }

    if (!dflash2_dir.empty() || spec_ngram) {
        if (!dflash2_dir.empty()) {
        if (tp_rank == 0) {
            std::string tok_path = model_dir + "/tokenizer-compat/tokenizer.json";
            if (!std::filesystem::exists(tok_path)) tok_path = model_dir + "/tokenizer.json";
            const uint16_t* h_emb = (!embed_w && nvme_embed_active && embed_mmap_ptr)
                ? reinterpret_cast<const uint16_t*>(embed_mmap_ptr) : nullptr;
            const uint16_t* h_unemb = (!lm_head_w && head_screen_state.host_offload && !head_screen_state.h_lm_head_bf16.empty())
                ? head_screen_state.h_lm_head_bf16.data() : nullptr;
            const bool df2_nvfp4 = fast_fp8 || draft_nvfp4 || low_mem || stream_experts;
            if ((embed_w || h_emb) && (lm_head_w || h_unemb)) {
                df2.load(dflash2_dir, embed_w, lm_head_w, cfg.vocab_size, cublas, stream,
                         max_batch_tokens, max_slots, tok_path, df2_nvfp4, h_emb, h_unemb,
                         /*low_mem_diet=*/low_mem);
            } else if (stream_experts && lm_head_fp4.fp4 && lm_head_fp4.sc) {
                SafetensorsFile::ResolvedSlice df2_emb_slice = xstream.embed_slice;
                int emb_D = cfg.hidden_size;
                int emb_V = cfg.vocab_size;
                auto h_emb_buf = std::make_shared<std::vector<__nv_bfloat16>>((size_t)emb_D);
                auto emb_row_fn = [df2_emb_slice, emb_D, emb_V, h_emb_buf, strm = stream](int32_t tok, __nv_bfloat16* d_dst) {
                    if (tok < 0 || tok >= emb_V) throw std::runtime_error("DFlash2 stream embed tok out of range");
                    size_t row_bytes = sizeof(__nv_bfloat16) * (size_t)emb_D;
                    SafetensorsFile::pread_resolved(df2_emb_slice, (size_t)tok * row_bytes, h_emb_buf->data(), row_bytes);
                    Q4_CUDA_CHECK(cudaMemcpyAsync(d_dst, h_emb_buf->data(), row_bytes, cudaMemcpyHostToDevice, strm));
                };
                const float df2_lm_gscale = (lm_head_fp4.prequant || lm_head_fp4.has_custom_gs)
                    ? lm_head_fp4.global_scale : (1.0f / 128.0f);
                df2.load(dflash2_dir, nullptr, nullptr, cfg.vocab_size, cublas, stream,
                         max_batch_tokens, max_slots, tok_path, /*fast_nvfp4=*/true,
                         nullptr, nullptr, /*low_mem_diet=*/true,
                         lm_head_fp4.fp4, lm_head_fp4.sc, df2_lm_gscale,
                         std::move(emb_row_fn), /*free_bf16_after_nvfp4=*/true);
            } else {
                throw std::runtime_error(
                    "Qwen4Model CUDA: --dflash2 requires BF16 embed_tokens/lm_head in VRAM or Host (--low-mem mmap + --head-screen-offload), or UMA stream_experts + NVFP4 lm_head");
            }
            int n_taps = (int)df2.target_layer_ids.size();
            d_aux_taps = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)n_taps * T * D));
            int max_k = std::min(7, std::max(1, df2.block_size - 1));
            if (draft_k <= 0) draft_k = low_mem ? std::min(4, max_k) : std::min(5, max_k);
            if (draft_k > max_k) {
                fprintf(stderr, "[warpgrid-qwen4] Clamping draft_k %d -> %d (block_size=%d)\n",
                        draft_k, max_k, df2.block_size);
                draft_k = max_k;
            }
            fprintf(stderr, "[warpgrid-qwen4] SPEC-17B DFlash2 ready (draft_k=%d, nvfp4=%d, host_embed=%d, host_unembed=%d)\n",
                    draft_k, df2_nvfp4 ? 1 : 0, h_emb ? 1 : 0, h_unemb ? 1 : 0);
        }
        } else {
            // SPEC-21: Zero-VRAM CPU N-gram / Suffix speculative decoding (0 MiB draft weights).
            // On 3-tier CPU-offload GPUs, MoE verify cost scales with unique active experts, so require
            // high-confidence >=4-gram matches (or WARPGRID_NGRAM_MIN_ORDER) with horizon draft_k=7.
            const int default_min_ord = (tiered_moe_q3 && low_mem) ? 4 : 2;
            int min_ord = default_min_ord;
            if (const char* env_ord = std::getenv("WARPGRID_NGRAM_MIN_ORDER")) {
                min_ord = std::atoi(env_ord);
            }
            if (draft_k <= 0) draft_k = (tiered_moe_q3 && low_mem) ? 7 : 5;
            if (draft_k > 7) {
                fprintf(stderr, "[warpgrid-qwen4] Clamping draft_k %d -> 7 for --spec-ngram\n", draft_k);
                draft_k = 7;
            }
            ngram_drafters.resize(static_cast<size_t>(max_slots));
            for (auto& nd : ngram_drafters) {
                nd.set_vocab_size(cfg.vocab_size);
                nd.set_min_order(min_ord);
            }
            fprintf(stderr, "[warpgrid-qwen4] SPEC-21 zero-VRAM N-gram/suffix speculative decoding ready (draft_k=%d, min_order=%d, slots=%d)\n",
                    draft_k, min_ord, batch_spec_enabled ? max_slots : 1);
        }
        size_t ssm_one = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
        size_t conv_one = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
        size_t qsa_tail_one = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        const bool compact_verify_snaps = low_mem && tp_size == 1;
        const bool alloc_dn_replay = use_cuda_graph || compact_verify_snaps || stream_experts;
        const int ssm_snaps = compact_verify_snaps ? 1 : (stream_experts ? std::max(1, draft_k) : 7);
        const int qsa_snaps = (compact_verify_snaps || stream_experts) ? std::max(1, draft_k) : 7;
        const int conv_snaps = (compact_verify_snaps || stream_experts) ? std::max(2, draft_k + 1) : 8;
        int snap_slots = batch_spec_enabled ? max_slots : 1;
        for (int s = 0; s < snap_slots; ++s) {
            auto& sl = slots[s];
            sl.verify_ssm_snaps.resize(n_lin);
            sl.verify_conv_snaps.resize(n_lin);
            sl.verify_ssm_snap_cap = ssm_snaps;
            if (alloc_dn_replay) {
                sl.verify_dn_qkv.resize(n_lin);
                sl.verify_dn_ab.resize(n_lin);
            }
            for (int i = 0; i < n_lin; ++i) {
                sl.verify_ssm_snaps[i] = reinterpret_cast<float*>(gpu_alloc(ssm_one * (size_t)ssm_snaps));
                sl.verify_conv_snaps[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(conv_one * (size_t)conv_snaps));
                if (alloc_dn_replay) {
                    sl.verify_dn_qkv[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * 8 * lin_conv_dim));
                    sl.verify_dn_ab[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * 8 * 2 * lin_vh_loc));
                }
            }
            sl.verify_qsa_tail_snaps.resize(n_full);
            for (int i = 0; i < n_full; ++i) {
                sl.verify_qsa_tail_snaps[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(qsa_tail_one * (size_t)qsa_snaps));
            }
            sl.verify_ple_conv_snaps = reinterpret_cast<__nv_bfloat16*>(
                gpu_alloc(sizeof(__nv_bfloat16) * (size_t)conv_snaps * ple_conv_state_len * hc_D));
        }
        if (compact_verify_snaps) {
            const double full_mib = (double)snap_slots * n_lin * std::max(1, draft_k) * ssm_one / (1024.0 * 1024.0);
            const double diet_mib = (double)snap_slots * n_lin *
                (ssm_one + sizeof(__nv_bfloat16) * 8 * (lin_conv_dim + 2 * lin_vh_loc)) / (1024.0 * 1024.0);
            fprintf(stderr, "[warpgrid-qwen4] SPEC-19A compact verify SSM replay: ssm_snaps=1 (%.1f MiB vs %.1f MiB, saved %.1f MiB)\n",
                    diet_mib, full_mib, std::max(0.0, full_mib - diet_mib));
        }
    } else if (draft_k > 0) {
        fprintf(stderr, "[warpgrid-qwen4] Ignoring --draft-k %d because neither --dflash2 nor --spec-ngram was provided\n", draft_k);
        draft_k = 0;
    }

    decode_loop_graphs.resize(max_slots);
    tiered_decode_graphs.resize(max_slots);
    if (!loop_sidecar_path.empty()) {
        if (kv_dtype == KvDtype::FP8) {
            fprintf(stderr, "[warpgrid-qwen4] Note: disabling --loop-sidecar because --kv-dtype fp8 is active\n");
        } else {
            init_loop_sidecar();
        }
    }
    if (user_no_graph || tp_size > 1 || loop_host.active()) {
        use_tiered_graphs = false;
    }
    if (const char* tg_env = std::getenv("WARPGRID_Q4_TIERED_GRAPHS")) {
        if (std::atoi(tg_env) == 0) use_tiered_graphs = false;
    }

    // SPEC-23: 3-Tier HiCache planning (Tier-1 VRAM on >16.5 GiB GPUs; Tier-2 Host DDR5 RAM on
    // <=16.5 GiB GPUs or when --hicache-ram-gb > 0, deferred until after MoE RAM preload so
    // experts keep 100% first priority on both VRAM slots and DDR5 preload RAM!).
    // Preserve PR #118 Jetson streaming invariant: prefix cache stays disabled when stream_experts is active.
    int prefix_cache_env = (stream_experts || !prefix_cache_enabled) ? 0 : -1;
    if (const char* pc = std::getenv("WARPGRID_Q4_PREFIX_CACHE"); pc && !stream_experts && prefix_cache_enabled) {
        prefix_cache_env = (std::atoi(pc) != 0) ? 1 : 0;
    }
    bool prefix_gb_env_set = false;
    double prefix_gb_env = 0.0;
    if (const char* pg = std::getenv("WARPGRID_Q4_PREFIX_GB")) {
        prefix_gb_env_set = true;
        prefix_gb_env = std::atof(pg);
    }
    const double eff_hicache_ram_gb = resolve_hicache_ram_gb_from_env(hicache_ram_gb);
    const double hicache_headroom_gb = resolve_hicache_headroom_gb_from_env();

    const size_t blk_kv_elems = (size_t)kKvBlockSize * (size_t)kv_heads_loc * (size_t)cfg.head_dim;
    const size_t blk_sc_elems = (size_t)kKvBlockSize * (size_t)kv_heads_loc;
    const size_t blk_idx_elems = (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * (size_t)cfg.indexer_head_dim;
    const size_t bytes_per_kv_block = (kv_dtype == KvDtype::FP8)
        ? ((size_t)n_full * (2 * blk_kv_elems * sizeof(uint8_t) + 2 * blk_sc_elems * sizeof(float) + blk_idx_elems * sizeof(__nv_bfloat16)))
        : ((size_t)n_full * (2 * blk_kv_elems + blk_idx_elems) * sizeof(__nv_bfloat16));
    const size_t hc_conv_bytes = sizeof(__nv_bfloat16) * (size_t)(cfg.linear_conv_kernel_dim - 1) * (size_t)lin_conv_dim;
    const size_t hc_ssm_bytes = sizeof(float) * (size_t)lin_vh_loc * (size_t)cfg.linear_key_head_dim * (size_t)cfg.linear_value_head_dim;
    const size_t hc_tail_bytes = sizeof(__nv_bfloat16) * (size_t)cfg.indexer_compress_ratio * (size_t)cfg.indexer_head_dim;
    const size_t hc_ple_hist_bytes = sizeof(int64_t) * (size_t)(cfg.ngram_size - 1);
    const size_t hc_ple_conv_bytes = sizeof(__nv_bfloat16) * (size_t)ple_conv_state_len * (size_t)hc_D;
    const size_t hc_df2_layer_bytes = (df2.loaded && tp_rank == 0)
        ? (sizeof(__nv_bfloat16) * (size_t)df2.kv_cap * (size_t)df2.num_kv_heads * (size_t)df2.head_dim)
        : 0u;
    const size_t bytes_per_snapshot =
        (size_t)n_lin * (hc_conv_bytes + hc_ssm_bytes) +
        (size_t)n_full * hc_tail_bytes +
        hc_ple_hist_bytes + hc_ple_conv_bytes +
        (df2.loaded && tp_rank == 0 ? (size_t)df2.num_layers * 2u * hc_df2_layer_bytes : 0u);

    auto allocate_prefix_cache_pools = [&](const HiCachePlan& plan) {
        hicache_host_backed = plan.host_backed;
        hicache_host_pinned = plan.host_backed;
        num_kv_blocks = plan.num_kv_blocks;
        num_snapshots = plan.num_snapshots;
        if (!plan.enabled || num_snapshots <= 0) return;

        auto pool_alloc = [&](size_t sz) -> void* {
            return plan.host_backed ? hicache_host_alloc(sz) : gpu_alloc(sz);
        };
        if (kv_dtype == KvDtype::FP8) {
            kv_pool_k_fp8.resize(n_full);
            kv_pool_v_fp8.resize(n_full);
            kv_pool_k_scale.resize(n_full);
            kv_pool_v_scale.resize(n_full);
        } else {
            kv_pool_k.resize(n_full);
            kv_pool_v.resize(n_full);
        }
        kv_pool_idx_comp_k.resize(n_full);
        for (int fi = 0; fi < n_full; ++fi) {
            if (kv_dtype == KvDtype::FP8) {
                kv_pool_k_fp8[fi] = reinterpret_cast<uint8_t*>(
                    pool_alloc(sizeof(uint8_t) * (size_t)num_kv_blocks * blk_kv_elems));
                kv_pool_v_fp8[fi] = reinterpret_cast<uint8_t*>(
                    pool_alloc(sizeof(uint8_t) * (size_t)num_kv_blocks * blk_kv_elems));
                kv_pool_k_scale[fi] = reinterpret_cast<float*>(
                    pool_alloc(sizeof(float) * (size_t)num_kv_blocks * blk_sc_elems));
                kv_pool_v_scale[fi] = reinterpret_cast<float*>(
                    pool_alloc(sizeof(float) * (size_t)num_kv_blocks * blk_sc_elems));
            } else {
                kv_pool_k[fi] = reinterpret_cast<__nv_bfloat16*>(
                    pool_alloc(sizeof(__nv_bfloat16) * (size_t)num_kv_blocks * blk_kv_elems));
                kv_pool_v[fi] = reinterpret_cast<__nv_bfloat16*>(
                    pool_alloc(sizeof(__nv_bfloat16) * (size_t)num_kv_blocks * blk_kv_elems));
            }
            kv_pool_idx_comp_k[fi] = reinterpret_cast<__nv_bfloat16*>(
                pool_alloc(sizeof(__nv_bfloat16) * (size_t)num_kv_blocks * blk_idx_elems));
        }

        snapshots.resize(num_snapshots);
        h_snap_ple_tok_hist.assign(num_snapshots, {cfg.eos_token_id, cfg.eos_token_id});
        if (spec_ngram && !df2.loaded) {
            h_snap_ngram_toks.assign(static_cast<size_t>(num_snapshots), {});
        }
        for (int s = 0; s < num_snapshots; ++s) {
            auto& sn = snapshots[s];
            sn.lin_conv_state.resize(n_lin);
            sn.lin_ssm_state.resize(n_lin);
            for (int li = 0; li < n_lin; ++li) {
                sn.lin_conv_state[li] = reinterpret_cast<__nv_bfloat16*>(pool_alloc(hc_conv_bytes));
                sn.lin_ssm_state[li] = reinterpret_cast<float*>(pool_alloc(hc_ssm_bytes));
            }
            sn.idx_k_tail.resize(n_full);
            for (int fi = 0; fi < n_full; ++fi) {
                sn.idx_k_tail[fi] = reinterpret_cast<__nv_bfloat16*>(pool_alloc(hc_tail_bytes));
            }
            sn.ple_tok_hist = reinterpret_cast<int64_t*>(pool_alloc(hc_ple_hist_bytes));
            sn.ple_conv_state = reinterpret_cast<__nv_bfloat16*>(pool_alloc(hc_ple_conv_bytes));
            if (df2.loaded && tp_rank == 0) {
                sn.df2_k_cache.resize(df2.num_layers);
                sn.df2_v_cache.resize(df2.num_layers);
                for (int l = 0; l < df2.num_layers; ++l) {
                    sn.df2_k_cache[l] = reinterpret_cast<__nv_bfloat16*>(pool_alloc(hc_df2_layer_bytes));
                    sn.df2_v_cache[l] = reinterpret_cast<__nv_bfloat16*>(pool_alloc(hc_df2_layer_bytes));
                }
            }
        }
        if (plan.host_backed) {
            if (!hicache_io_ev) {
                Q4_CUDA_CHECK(cudaEventCreateWithFlags(&hicache_io_ev, cudaEventDisableTiming));
            }
            fprintf(stderr,
                    "[warpgrid-qwen4] HiCache Tier-2 (Host DDR5 RAM, %s): %d KV blocks (%.2f GiB) + "
                    "%d boundary snapshots (%.2f GiB) [0 B VRAM]\n",
                    hicache_host_pinned ? "pinned" : "pageable",
                    num_kv_blocks, plan.kv_pool_gib, num_snapshots, plan.snap_pool_gib);
        } else {
            fprintf(stderr,
                    "[warpgrid-qwen4] RadixPrefixCache enabled: %d KV blocks (%.2f GiB) + "
                    "%d boundary snapshots (%.2f GiB)\n",
                    num_kv_blocks, plan.kv_pool_gib, num_snapshots, plan.snap_pool_gib);
        }
    };

    const bool defer_host_hicache =
        !xstream.mapped &&
        (prefix_cache_env != 0) &&
        ((eff_hicache_ram_gb > 0.0) || (eff_hicache_ram_gb < 0.0 && low_mem && vram_total_gib <= 16.5 && prefix_cache_env != 1));

    if (!defer_host_hicache) {
        HiCacheBudgetRequest pre_req{};
        pre_req.low_mem = low_mem;
        pre_req.unified_memory = xstream.mapped;
        pre_req.vram_total_gib = vram_total_gib;
        pre_req.host_mem_avail_gib = 0.0;
        pre_req.requested_ram_gb = eff_hicache_ram_gb;
        pre_req.os_headroom_gb = hicache_headroom_gb;
        pre_req.max_slots = max_slots;
        pre_req.max_seq_len = max_seq_len;
        pre_req.bytes_per_block = bytes_per_kv_block;
        pre_req.bytes_per_snapshot = bytes_per_snapshot;
        pre_req.prefix_cache_env = prefix_cache_env;
        pre_req.prefix_gb_env_set = prefix_gb_env_set;
        pre_req.prefix_gb_env = prefix_gb_env;
        HiCachePlan pre_plan = compute_hicache_plan(pre_req);
        if (xstream.mapped && eff_hicache_ram_gb > 0.0) {
            fprintf(stderr, "[warpgrid-qwen4] HiCache Tier-2 Host RAM bypassed on UMA GPU (zero-copy unified memory)\n");
        }
        if (pre_plan.enabled && !pre_plan.host_backed) {
            constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
            const double one_snap_gib = (double)bytes_per_snapshot / kGiB;
            if (const char* env_sn = std::getenv("WARPGRID_Q4_SNAPSHOTS")) {
                pre_plan.num_snapshots = std::max(0, std::atoi(env_sn));
            } else if (!low_mem) {
                double free_after_pool_gib = 0.0;
                size_t pc_free = 0, pc_total = 0;
                if (cudaMemGetInfo(&pc_free, &pc_total) == cudaSuccess) {
                    free_after_pool_gib = std::max(0.0, (double)pc_free / kGiB - pre_plan.kv_pool_gib);
                }
                pre_plan.num_snapshots = compute_budgeted_num_snapshots(
                    free_after_pool_gib * 0.75, one_snap_gib, 4, 128, 0.25);
            }
            if (tp_size > 1) {
                int32_t agreed_snaps = static_cast<int32_t>(pre_plan.num_snapshots);
                tp_comm.ctrl.sync_startup_int_min(
                    tp_size, tp_rank, static_cast<int32_t>(pre_plan.num_snapshots), agreed_snaps);
                pre_plan.num_snapshots = std::max(0, static_cast<int>(agreed_snaps));
            }
            if (pre_plan.num_snapshots <= 0) {
                pre_plan.enabled = false;
                pre_plan.num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
                pre_plan.kv_pool_gib = 0.0;
                pre_plan.snap_pool_gib = 0.0;
            } else {
                pre_plan.snap_pool_gib = (double)pre_plan.num_snapshots * one_snap_gib;
            }
        }
        allocate_prefix_cache_pools(pre_plan);
    } else {
        // Logical placeholder until post-preload Tier-2 Host RAM HiCache allocates below (0 B VRAM)
        num_kv_blocks = max_slots * ((max_seq_len + kKvBlockSize - 1) / kKvBlockSize);
        num_snapshots = 0;
    }

    // SPEC-14A + M3: Allocate dense NVFP4 TC dequant scratch only if any custom-gscale dense weights exist
    any_custom_gs_dense = final_hc.down_fp4.has_custom_gs || final_hc.up_fp4.has_custom_gs ||
                          lm_head_fp4.has_custom_gs;
    for (int l = 0; l < cfg.num_hidden_layers && !any_custom_gs_dense; ++l) {
        const auto& lw = layers[l];
        if (lw.attn_hc.down_fp4.has_custom_gs || lw.attn_hc.up_fp4.has_custom_gs ||
            lw.mlp_hc.down_fp4.has_custom_gs || lw.mlp_hc.up_fp4.has_custom_gs ||
            lw.lin_qkv_fp4.has_custom_gs || lw.lin_z_fp4.has_custom_gs || lw.lin_qkvz_fp4.has_custom_gs || lw.lin_out_fp4.has_custom_gs ||
            lw.attn_q_fp4.has_custom_gs || lw.attn_k_fp4.has_custom_gs || lw.attn_v_fp4.has_custom_gs || lw.attn_kv_fp4.has_custom_gs ||
            lw.attn_o_fp4.has_custom_gs || lw.idx_qk_fp4.has_custom_gs ||
            lw.shared_gate_fp4.has_custom_gs || lw.shared_up_fp4.has_custom_gs || lw.shared_gate_up_fp4.has_custom_gs || lw.shared_down_fp4.has_custom_gs ||
            lw.ple.key_proj_fp4.has_custom_gs || lw.ple.value_proj_fp4.has_custom_gs) {
            any_custom_gs_dense = true;
        }
    }
    if (any_custom_gs_dense && tc_dtype != TcDtype::OFF) {
        size_t max_dense_elems = std::max<size_t>({
            (size_t)(lin_conv_dim_loc + val_dim_loc) * (size_t)D,
            (size_t)q_dim_loc * 2ULL * (size_t)D,
            (size_t)2ULL * (size_t)sh_inter_loc * (size_t)D,
            (size_t)hc_D * (size_t)std::max(cfg.hc_lowrank, 2 * cfg.hc_lowrank),
            (size_t)D * (size_t)std::max(val_dim_loc, q_dim_loc)
        });
        size_t elem_bytes = (tc_dtype == TcDtype::TF32) ? sizeof(float) : sizeof(__nv_bfloat16);
        d_dense_dequant_scratch = gpu_alloc(max_dense_elems * elem_bytes);
        dense_dequant_max_elems = max_dense_elems;
        if (tc_dtype != TcDtype::BF16) {
            int idx_qk_dim_l = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
            size_t max_dense_K = (size_t)std::max({D, val_dim_loc, q_dim_loc, sh_inter_loc, hc_D, cfg.ple_embed_dim});
            size_t max_dense_N = (size_t)std::max({D, lin_conv_dim_loc + val_dim_loc, q_dim_loc * 2, 2 * sh_inter_loc, hc_D, idx_qk_dim_l});
            dense_act_max_elems = (size_t)T * max_dense_K;
            dense_out_max_elems = (size_t)T * max_dense_N;
            size_t act_elem_bytes = (tc_dtype == TcDtype::TF32) ? sizeof(float) : sizeof(__half);
            d_dense_act_scratch = gpu_alloc(dense_act_max_elems * act_elem_bytes);
            d_dense_out_f32 = reinterpret_cast<float*>(gpu_alloc(dense_out_max_elems * sizeof(float)));
        }
        const char* tc_name = (tc_dtype == TcDtype::FP16) ? "fp16" : (tc_dtype == TcDtype::TF32 ? "tf32" : "bf16");
        fprintf(stderr, "[warpgrid-qwen4] SPEC-14A dense TC dequant scratch: dtype=%s, dequant=%.1f MiB, act_out=%.1f MiB\n",
                tc_name,
                (double)(max_dense_elems * elem_bytes) / (1024.0 * 1024.0),
                (tc_dtype == TcDtype::BF16) ? 0.0
                    : (double)(dense_act_max_elems * ((tc_dtype == TcDtype::TF32) ? 4ULL : 2ULL) + dense_out_max_elems * 4ULL) / (1024.0 * 1024.0));
    } else if (any_custom_gs_dense && tc_dtype == TcDtype::OFF) {
        fprintf(stderr, "[warpgrid-qwen4] SPEC-14A dense TC dequant scratch: off (exact SIMT GS GEMM)\n");
    }

    if (tiered_moe_q3) {
        Qwen4Q3ExpertSlotLayout layout = Qwen4Q3ExpertSlotLayout::compute(D, inter);
        size_t free_vram = 0, total_vram = 0;
        Q4_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
        size_t reserve = std::max<size_t>(512ULL * 1024 * 1024, (total_vram * 15ULL) / 100ULL);
        size_t usable_vram = (free_vram > reserve) ? (free_vram - reserve) : 0;
        if (vram_budget_gb > 0.0) {
            size_t used_so_far = (total_vram > free_vram) ? (total_vram - free_vram) : 0;
            size_t budget_bytes = static_cast<size_t>(vram_budget_gb * 1024.0 * 1024.0 * 1024.0);
            size_t budget_rem = (budget_bytes > used_so_far) ? (budget_bytes - used_so_far) : 0;
            usable_vram = std::min(usable_vram, budget_rem);
        }

        // Subtract Qwen4MoeTierPool's own VRAM scratch overhead (+ 15A.2 8.25 MiB L2-hot TC scratch)
        size_t moe_tc_bytes = (moe_tc_dtype != Qwen4MoeTierPool::MoeTcDtype::OFF) ? (10ULL * 1024 * 1024) : 0ULL;
        size_t pool_scratch_bytes = static_cast<size_t>(max_batch_tokens) * static_cast<size_t>(cfg.num_experts_per_tok) * static_cast<size_t>(D) * sizeof(float) + 64ULL * 1024 * 1024 + moe_tc_bytes;
        usable_vram = (usable_vram > pool_scratch_bytes) ? (usable_vram - pool_scratch_bytes) : 0;

        const int total_experts = cfg.num_hidden_layers * cfg.num_experts;
        int min_slots = std::max(1, std::min(cfg.num_experts_per_tok, cfg.num_experts));
        int num_vram_slots = ink::expert_slot_count(usable_vram, layout.slot_stride, total_experts);
        if (num_vram_slots < min_slots) {
            throw std::runtime_error("SPEC-10B: Insufficient VRAM for minimum " + std::to_string(min_slots) + " Q3 MoE slots: usable_vram=" +
                                     std::to_string(usable_vram / (1024 * 1024)) + " MiB, slot_stride=" +
                                     std::to_string(layout.slot_stride / 1024) + " KiB");
        }

        bool mem_known = false;
        size_t mem_avail = 24ULL * 1024 * 1024 * 1024;
        {
            FILE* fp = std::fopen("/proc/meminfo", "r");
            if (fp) {
                char line[256];
                while (std::fgets(line, sizeof(line), fp)) {
                    unsigned long val = 0;
                    if (std::sscanf(line, "MemAvailable: %lu kB", &val) == 1) {
                        mem_avail = static_cast<size_t>(val) * 1024ULL;
                        mem_known = true;
                        break;
                    }
                }
                std::fclose(fp);
            }
        }

        int num_ram_slots = 0;
        if (ram_budget_gb > 0.0) {
            size_t ram_bytes = static_cast<size_t>(ram_budget_gb * 1024.0 * 1024.0 * 1024.0);
            num_ram_slots = ink::expert_slot_count(ram_bytes, layout.slot_stride, total_experts);
            if (num_ram_slots < min_slots) {
                throw std::runtime_error("SPEC-10B: Explicit --ram-budget yields " +
                                         std::to_string(num_ram_slots) + " slots, less than minimum required " +
                                         std::to_string(min_slots) + " slots");
            }
        } else {
            size_t avail_usable = (mem_avail > 8ULL * 1024 * 1024 * 1024)
                ? (mem_avail - 8ULL * 1024 * 1024 * 1024) : 0;
            num_ram_slots = ink::expert_slot_count(avail_usable, layout.slot_stride, total_experts);
            if (num_ram_slots < min_slots) {
                if (ink::expert_slot_count(mem_avail, layout.slot_stride, min_slots) < min_slots) {
                    throw std::runtime_error("SPEC-10B: Available host RAM (" +
                                             std::to_string(mem_avail / (1024 * 1024)) +
                                             " MiB) cannot hold minimum " + std::to_string(min_slots) + " slots");
                }
                num_ram_slots = min_slots;
            }
        }
        num_ram_slots = std::min(total_experts, std::max(num_ram_slots, min_slots));

        // SPEC-22: Adaptive safe auto preload_all_ram with 4 GiB OS headroom (overridable via
        // WARPGRID_Q4_PRELOAD_HEADROOM_GB, clamped to [2.0, 1024.0] GiB, overflow-safe subtraction)
        // — eliminates silent cold-NVMe cliffs while preserving OS stability.
        const size_t ram_pool_bytes = static_cast<size_t>(num_ram_slots) * layout.slot_stride;
        const double preload_headroom_gb = hicache_headroom_gb;
        const size_t preload_headroom_bytes = static_cast<size_t>(preload_headroom_gb * 1024.0 * 1024.0 * 1024.0);
        bool preload_all_ram = mem_known &&
                               (num_ram_slots >= total_experts) &&
                               (mem_avail >= preload_headroom_bytes) &&
                               ((mem_avail - preload_headroom_bytes) >= ram_pool_bytes);
        if (const char* pr = std::getenv("WARPGRID_Q4_PRELOAD_RAM")) {
            preload_all_ram = (std::atoi(pr) != 0) && (num_ram_slots >= total_experts);
        }

        if (const char* cm = std::getenv("WARPGRID_Q4_HYBRID_CPU_MISS"); cm && cm[0] == '1') {
            hybrid_cpu_miss = true;
        }
        moe_tier_pool.init(st, cfg.num_hidden_layers, cfg.num_experts, D, inter,
                           num_vram_slots, num_ram_slots, max_batch_tokens, cfg.num_experts_per_tok,
                           /*prefetch_depth=*/0, preload_all_ram, true, moe_tc_dtype, moe_tc_thresh,
                           hybrid_cpu_miss, cpu_threads);

        const char* moe_tc_name = (moe_tc_dtype == Qwen4MoeTierPool::MoeTcDtype::FP16) ? "fp16" :
                                  (moe_tc_dtype == Qwen4MoeTierPool::MoeTcDtype::BF16 ? "bf16" : "off");
        double vram_gib = (double)num_vram_slots * layout.slot_stride / (1024.0 * 1024.0 * 1024.0);
        double ram_gib = (double)num_ram_slots * layout.slot_stride / (1024.0 * 1024.0 * 1024.0);
        double nvme_gib = (double)total_experts * layout.slot_stride / (1024.0 * 1024.0 * 1024.0);
        fprintf(stderr,
                "[warpgrid-qwen4] 3-Tier Q3 MoE pool ready (GPU-direct L2-hot TC + 2-bank async H2D): "
                "VRAM=%d slots (%.2f GiB, soft_pin=%dL, bypass=%d), "
                "RAM=%d slots (%.2f GiB, preload=%s, mem_avail=%.2f GiB), NVMe=%d experts (%.2f GiB), "
                "max_chunk=%d, moe_tc=%s(thresh=%d), cpu_miss=%s\n",
                num_vram_slots, vram_gib, moe_tier_pool.telemetry().soft_pin_layers,
                moe_tier_pool.telemetry().decode_bypass_slots,
                num_ram_slots, ram_gib, preload_all_ram ? "on" : "off",
                (double)mem_avail / (1024.0 * 1024.0 * 1024.0),
                total_experts, nvme_gib, max_batch_tokens, moe_tc_name, moe_tc_thresh,
                hybrid_cpu_miss ? "on" : "off");
    } else if (stream_experts) {
        std::vector<uint8_t>().swap(scratch);
        std::vector<uint8_t>().swap(shard_buf);
        setup_expert_stream();
    } else if (use_hybrid_3tier) {
        size_t free_after = 0, tot_after = 0;
        Q4_CUDA_CHECK(cudaMemGetInfo(&free_after, &tot_after));
        const size_t headroom = (size_t)450ULL * 1024ULL * 1024ULL;
        size_t budget = (free_after > headroom) ? (free_after - headroom) : ((size_t)128ULL * 1024ULL * 1024ULL);
        if (vram_budget_gb > 0.0) {
            size_t req_b = (size_t)(vram_budget_gb * 1024.0 * 1024.0 * 1024.0);
            budget = std::min(budget, req_b);
        }
        tier_mgr.init(&st, checkpoint_moe_q3, cfg.num_hidden_layers, E, D, inter,
                      cfg.num_experts_per_tok, max_batch_tokens, budget, ram_budget_gb, cpu_threads, stream);
    }
    // SPEC-23: Allocate deferred Tier-2 Host DDR5 RAM HiCache AFTER MoE RAM preload finishes so
    // experts always get first priority on both VRAM slots and host DDR5 RAM.
    if (defer_host_hicache) {
        HiCacheBudgetRequest hc_req{};
        hc_req.low_mem = low_mem;
        hc_req.unified_memory = xstream.mapped;
        hc_req.vram_total_gib = vram_total_gib;
        bool mem_ok = false;
        hc_req.host_mem_avail_gib = read_host_mem_available_gib(&mem_ok);
        hc_req.host_mem_known = mem_ok;
        hc_req.requested_ram_gb = eff_hicache_ram_gb;
        hc_req.os_headroom_gb = hicache_headroom_gb;
        hc_req.max_slots = max_slots;
        hc_req.max_seq_len = max_seq_len;
        hc_req.bytes_per_block = bytes_per_kv_block;
        hc_req.bytes_per_snapshot = bytes_per_snapshot;
        hc_req.prefix_cache_env = prefix_cache_env;
        hc_req.prefix_gb_env_set = prefix_gb_env_set;
        hc_req.prefix_gb_env = prefix_gb_env;
        HiCachePlan hc_plan = compute_hicache_plan(hc_req);
        if (hc_plan.enabled) {
            allocate_prefix_cache_pools(hc_plan);
        } else {
            num_kv_blocks = hc_plan.num_kv_blocks;
            num_snapshots = 0;
            fprintf(stderr, "[warpgrid-qwen4] HiCache Tier-2 skipped: %s\n", hc_plan.reason.c_str());
        }
    }

    // SPEC-23: Tier-3 NVMe SSD persistent prefix cache (--ssd-cache <dir>) for tp_size == 1
    if (!ssd_cache_dir.empty()) {
        const bool pool_ready = (num_snapshots > 0) &&
                                !(kv_dtype == KvDtype::FP8 ? kv_pool_k_fp8.empty() : kv_pool_k.empty());
        if (!hicache_should_use_tier3_ssd(ssd_cache_dir, pool_ready, tp_size)) {
            if (tp_size != 1) {
                fprintf(stderr, "[warpgrid-qwen4] NVMe SSD prefix cache skipped: currently supported for tp_size=1 only\n");
            } else {
                fprintf(stderr, "[warpgrid-qwen4] NVMe SSD prefix cache skipped: prefix cache pool is disabled\n");
            }
        } else {
            Sha256Hasher sha;
            const char tag[] = "WG-QWEN4-CUDA-HICACHE-V1";
            sha.update(tag, sizeof(tag) - 1);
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
            hash_i32(cfg.vocab_size);
            hash_i32(static_cast<int32_t>(kv_dtype));
            hash_i32(checkpoint_moe_q3 ? 1 : 0);
            hash_i32(dense_nvfp4_prequant ? 1 : 0);
            hash_i32(fast_fp8 ? 1 : 0);
            hash_i32(static_cast<int32_t>(tc_dtype));
            hicache_hash_checkpoint_files(sha, model_dir);
            const uint64_t fp = sha.finalize_u64();
            ssd_cache.init(ssd_cache_dir, fp, ssd_cache_gb);
            if (ssd_cache.enabled()) {
                fprintf(stderr,
                        "[warpgrid-qwen4] HiCache Tier-3 (NVMe SSD) enabled: %s "
                        "(quota=%.1f GiB, %s+DeltaNet, fp=%016llx)\n",
                        ssd_cache_dir.c_str(), ssd_cache_gb,
                        kv_dtype == KvDtype::FP8 ? "FP8" : "BF16",
                        static_cast<unsigned long long>(ssd_cache.model_fingerprint()));
            }
        }
    }
    if (!disable_vision && cfg.has_vision) {
        std::vector<uint8_t> vis_scratch;
        vision.try_load(st, cfg, vis_scratch);
    } else if (disable_vision && cfg.has_vision) {
        fprintf(stderr, "[warpgrid-qwen4] Vision encoder skipped (--no-vision)\n");
    }

    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    load_time_s = load_s;
    fprintf(stderr, "[warpgrid-qwen4] Loaded in %.2f s\n", load_s);
}

void Qwen4Model::setup_expert_stream() {
    auto& xs = xstream;
    const int L = cfg.num_hidden_layers;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int D = cfg.hidden_size;
    const int inter = cfg.moe_intermediate_size;
    const bool primary_is_q3 = (num_q3_layers > 0);
    xs.primary.gate_w_one = primary_is_q3 ? ((size_t)inter * ((size_t)D / 8u * 3u)) : ((size_t)inter * ((size_t)D / 2u));
    xs.primary.gate_sc_one = primary_is_q3 ? ((size_t)inter * ((size_t)D / 32u)) : ((size_t)inter * ((size_t)D / 16u));
    xs.primary.down_w_one = primary_is_q3 ? ((size_t)D * ((size_t)inter / 8u * 3u)) : ((size_t)D * ((size_t)inter / 2u));
    xs.primary.down_sc_one = primary_is_q3 ? ((size_t)D * ((size_t)inter / 32u)) : ((size_t)D * ((size_t)inter / 16u));
    xs.primary.expert_bytes = 2 * (xs.primary.gate_w_one + xs.primary.gate_sc_one) +
                              xs.primary.down_w_one + xs.primary.down_sc_one + 3 * sizeof(float);

    xs.q2.gate_w_one = (size_t)inter * ((size_t)D / 4u);
    xs.q2.gate_sc_one = (size_t)inter * ((size_t)D / 32u);
    xs.q2.down_w_one = (size_t)D * ((size_t)inter / 4u);
    xs.q2.down_sc_one = (size_t)D * ((size_t)inter / 32u);
    xs.q2.expert_bytes = 2 * (xs.q2.gate_w_one + xs.q2.gate_sc_one) +
                         xs.q2.down_w_one + xs.q2.down_sc_one + 3 * sizeof(float);

    xs.num_experts = E;
    if (xs.mapped) {
        // Round 19: Mixed Q3+Q2 checkpoints achieve 8.40 tok/s with exact top-8 (zero skipping),
        // delivering 6/6 PASS bit-identical without cache-state sensitivity on Q2 layers.
        xs.skip_miss_weight = checkpoint_moe_mixed_q3_q2 ? 0.0f : 0.14f;
        xs.skip_min_k = 4;
#ifdef __linux__
        xs.use_io_uring = true;
        // Round 13: O_DIRECT + io_uring READ_FIXED + REGISTER_FILES eliminates page-cache
        // thrashing and readahead amplification on UMA (-41% NVMe, +11% decode, +54% prefill).
        stream_direct_io = st.direct_io_available();
#else
        stream_direct_io = false;
#endif
    }
    if (const char* v = std::getenv("WARPGRID_Q4_STREAM_THREADS")) xs.io_threads = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("WARPGRID_Q4_STREAM_PREFETCH")) stream_prefetch = std::atoi(v) != 0;
    if (const char* v = std::getenv("WARPGRID_Q4_STREAM_DIRECT_IO")) stream_direct_io = std::atoi(v) != 0;
    if (const char* v = std::getenv("WARPGRID_Q4_SKIP_MISS_WEIGHT")) xs.skip_miss_weight = std::max(0.0f, (float)std::atof(v));
    if (const char* v = std::getenv("WARPGRID_Q4_SKIP_MIN_K")) xs.skip_min_k = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("WARPGRID_Q4_SINGLE_DMA")) xs.single_dma = std::atoi(v) != 0;
    if (const char* v = std::getenv("WARPGRID_Q4_IO_URING")) xs.use_io_uring = std::atoi(v) != 0;
    if (const char* v = std::getenv("WARPGRID_Q4_IO_URING_REG_FILES")) xs.io_uring_reg_files = std::atoi(v) != 0;
    if (const char* v = std::getenv("WARPGRID_Q4_IO_URING_FIXED_BUF")) xs.io_uring_fixed_buf = std::atoi(v) != 0;
    if (const char* v = std::getenv("WARPGRID_Q4_IO_URING_IOPOLL")) xs.io_uring_iopoll = std::atoi(v) != 0;
    if (const char* v = std::getenv("WARPGRID_Q4_IO_URING_DEFER")) xs.io_uring_defer_taskrun = std::atoi(v) != 0;
    xs.io_pool = std::make_unique<Qwen4StreamIoPool>(xs.io_threads);
#ifdef __linux__
    if (xs.use_io_uring) {
        const bool want_iopoll = xs.io_uring_iopoll && stream_direct_io && st.direct_io_available();
        xs.io_ring = std::make_unique<Qwen4IoUringReader>(256, xs.io_uring_defer_taskrun, want_iopoll);
        if (!xs.io_ring->available()) {
            fprintf(stderr, "[warpgrid-qwen4] io_uring unavailable; falling back to preadv thread pool\n");
            xs.io_ring.reset();
            xs.use_io_uring = false;
        }
    }
#else
    xs.use_io_uring = false;
#endif

    // Pre-resolve all expert tensor file slices and preload all 30k global scales (120 KiB) once at load
    // so runtime expert misses do zero string allocations, zero map lookups, and zero 4-byte scale reads.
    static const char* const kPartsNvfp4[6] = {".gate_proj.weight", ".gate_proj.weight_scale", ".up_proj.weight",
                                               ".up_proj.weight_scale", ".down_proj.weight", ".down_proj.weight_scale"};
    static const char* const kPartsQ3[6] = {".gate_proj.weight_q3", ".gate_proj.weight_q3_scale", ".up_proj.weight_q3",
                                            ".up_proj.weight_q3_scale", ".down_proj.weight_q3", ".down_proj.weight_q3_scale"};
    static const char* const kPartsQ2[6] = {".gate_proj.weight_q2", ".gate_proj.weight_q2_scale", ".up_proj.weight_q2",
                                            ".up_proj.weight_q2_scale", ".down_proj.weight_q2", ".down_proj.weight_q2_scale"};
    static const char* const kScalesNvfp4[3] = {".gate_proj.weight_scale_2", ".up_proj.weight_scale_2", ".down_proj.weight_scale_2"};
    static const char* const kScalesQ3[3] = {".gate_proj.weight_q3_scale_2", ".up_proj.weight_q3_scale_2", ".down_proj.weight_q3_scale_2"};
    static const char* const kScalesQ2[3] = {".gate_proj.weight_q2_scale_2", ".up_proj.weight_q2_scale_2", ".down_proj.weight_q2_scale_2"};
    const size_t total_experts = (size_t)L * (size_t)E;
    xs.expert_slices.resize(total_experts);
    xs.expert_contig.resize(total_experts);
    xs.expert_gs.resize(total_experts);
    std::vector<std::array<SafetensorsFile::ResolvedSlice, 3>> gs_slices(total_experts);
    size_t contig_count = 0;
    for (int l = 0; l < L; ++l) {
        const uint8_t lfmt = ((size_t)l < layer_moe_fmt.size()) ? layer_moe_fmt[(size_t)l] : 0;
        const char* const* kPartsL = (lfmt == 2) ? kPartsQ2 : (lfmt == 1 ? kPartsQ3 : kPartsNvfp4);
        const char* const* kScalesL = (lfmt == 2) ? kScalesQ2 : (lfmt == 1 ? kScalesQ3 : kScalesNvfp4);
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
        for (int e = 0; e < E; ++e) {
            const size_t idx = (size_t)l * (size_t)E + (size_t)e;
            const std::string ep = lp + std::to_string(e);
            for (int k = 0; k < 6; ++k) xs.expert_slices[idx][(size_t)k] = st.resolve(ep + kPartsL[k]);
            for (int k = 0; k < 3; ++k) gs_slices[idx][(size_t)k] = st.resolve(ep + kScalesL[k]);
            // Detect whether all 6 tensors of this expert are contiguous (up to <=16B scale_2 gaps) in 1 shard.
            const auto& sls = xs.expert_slices[idx];
            bool same_shard = (sls[0].fd >= 0);
            for (int k = 1; k < 6 && same_shard; ++k) {
                if (sls[(size_t)k].fd != sls[0].fd || sls[(size_t)k].shard_idx != sls[0].shard_idx) same_shard = false;
            }
            if (same_shard) {
                uint8_t ord[6] = {0, 1, 2, 3, 4, 5};
                std::sort(ord, ord + 6, [&](uint8_t a, uint8_t b) {
                    return sls[a].file_offset < sls[b].file_offset;
                });
                bool ok = true;
                Qwen4ContiguousExpert ce{};
                ce.fd = sls[ord[0]].fd;
                ce.fd_direct = sls[ord[0]].fd_direct;
                ce.shard_idx = sls[ord[0]].shard_idx;
                ce.base_offset = static_cast<uint64_t>(sls[ord[0]].file_offset);
                uint64_t cur = ce.base_offset;
                for (int k = 0; k < 6; ++k) {
                    const auto& s = sls[ord[k]];
                    if (static_cast<uint64_t>(s.file_offset) < cur) { ok = false; break; }
                    uint64_t gap = static_cast<uint64_t>(s.file_offset) - cur;
                    if (gap > 16) { ok = false; break; }
                    ce.order[k] = ord[k];
                    ce.gap_before[k] = static_cast<uint8_t>(gap);
                    cur = static_cast<uint64_t>(s.file_offset) + s.nbytes;
                }
                if (ok) {
                    ce.total_span = static_cast<size_t>(cur - ce.base_offset);
                    ce.valid = true;
                    xs.expert_contig[idx] = ce;
                    ++contig_count;
                }
            }
        }
    }
    xs.io_pool->parallel_for(total_experts, [&](size_t idx) {
        for (int k = 0; k < 3; ++k) {
            float v = 1.0f;
            SafetensorsFile::pread_resolved(gs_slices[idx][(size_t)k], 0, &v, sizeof(float));
            xs.expert_gs[idx][(size_t)k] = v;
        }
    });
#ifdef __linux__
    if (xs.use_io_uring && xs.io_ring && xs.io_ring->available()) {
        if (xs.io_uring_reg_files) {
            std::vector<int> unique_fds;
            auto add_fd = [&](int f) {
                if (f < 0) return;
                if (std::find(unique_fds.begin(), unique_fds.end(), f) == unique_fds.end()) unique_fds.push_back(f);
            };
            for (const auto& ce : xs.expert_contig) {
                if (!ce.valid) continue;
                add_fd(ce.fd);
                add_fd(ce.fd_direct);
            }
            if (!unique_fds.empty() && xs.io_ring->register_files(unique_fds)) {
                for (auto& ce : xs.expert_contig) {
                    if (!ce.valid) continue;
                    ce.reg_file_idx = xs.io_ring->lookup_fixed_fd(ce.fd);
                    if (ce.fd_direct >= 0) ce.reg_direct_idx = xs.io_ring->lookup_fixed_fd(ce.fd_direct);
                }
            }
        }
        const bool need_bounce = xs.io_uring_fixed_buf || (stream_direct_io && st.direct_io_available());
        if (need_bounce) {
            size_t max_span = 0;
            for (const auto& ce : xs.expert_contig) {
                if (ce.valid && ce.total_span > max_span) max_span = ce.total_span;
            }
            if (max_span > 0) {
                xs.io_ring->register_bounce_buffers(16, max_span + 4096u);
            }
        }
    }
#endif

    const int TK = max_batch_tokens * K;
    xs.h_ids = static_cast<int32_t*>(pinned_alloc(sizeof(int32_t) * TK, false));
    xs.h_weights = static_cast<float*>(pinned_alloc(sizeof(float) * TK, false));
    xs.h_slots = static_cast<int32_t*>(pinned_alloc(sizeof(int32_t) * TK, false));
    xs.h_spec = static_cast<int32_t*>(pinned_alloc(sizeof(int32_t) * TK, false));
    xs.d_slots = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * TK));
    xs.d_spec = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * TK));
    xs.d_spec_w = static_cast<float*>(gpu_alloc(sizeof(float) * TK));
    xs.d_spec_logits = static_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_batch_tokens * E));
    Q4_CUDA_CHECK(cudaEventCreateWithFlags(&xs.spec_ev, cudaEventDisableTiming));
    xs.h_embed_rows = static_cast<__nv_bfloat16*>(pinned_alloc(sizeof(__nv_bfloat16) * (size_t)max_batch_tokens * D, false));
    xs.h_ple_rows = static_cast<uint8_t*>(pinned_alloc((size_t)max_batch_tokens * 16 * 128, false));
    xs.d_ple_rows = static_cast<uint8_t*>(gpu_alloc((size_t)max_batch_tokens * 16 * 128));
    xs.ple_hist.assign((size_t)max_slots, {(int64_t)cfg.eos_token_id, (int64_t)cfg.eos_token_id});

    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    size_t free_b = 0, total_b = 0;
    Q4_CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const size_t mem_avail = read_mem_available_bytes();
    const uint64_t avail = (xs.mapped && mem_avail > 0) ? mem_avail : free_b;
    const int primary_layers = primary_is_q3 ? num_q3_layers : (L - num_q2_layers);
    const int secondary_layers = num_q2_layers;
    const Qwen4MixedStreamPlan plan = qwen4_plan_mixed_expert_stream(
        avail, 0, xs.primary.expert_bytes, primary_layers, xs.q2.expert_bytes, secondary_layers, E, 1, vram_budget_gb);

    auto alloc_pool_mem = [&](size_t bytes, uint8_t*& h, uint8_t*& d) {
        if (xs.mapped) {
            h = static_cast<uint8_t*>(pinned_alloc(bytes, true));
            void* dp = nullptr;
            Q4_CUDA_CHECK(cudaHostGetDevicePointer(&dp, h, 0));
            d = static_cast<uint8_t*>(dp);
        } else {
            h = nullptr;
            d = static_cast<uint8_t*>(gpu_alloc(bytes));
        }
    };
    auto init_pool_bufs = [&](Qwen4ExpertPoolBufs& pb, int num_slots) {
        pb.slots = num_slots;
        if (num_slots <= 0) return;
        const size_t S = (size_t)num_slots;
        pb.pool = std::make_unique<Qwen4ExpertSlotPool>(num_slots, L, E);
        if (!xs.mapped) {
            xs.stage_experts = 16;
            pb.h_stage = static_cast<uint8_t*>(pinned_alloc(pb.expert_bytes * (size_t)xs.stage_experts, false));
        }
        alloc_pool_mem(S * pb.gate_w_one, pb.h_wg, pb.d_wg);
        alloc_pool_mem(S * pb.gate_sc_one, pb.h_wg_sc, pb.d_wg_sc);
        alloc_pool_mem(S * pb.gate_w_one, pb.h_wu, pb.d_wu);
        alloc_pool_mem(S * pb.gate_sc_one, pb.h_wu_sc, pb.d_wu_sc);
        alloc_pool_mem(S * pb.down_w_one, pb.h_wd, pb.d_wd);
        alloc_pool_mem(S * pb.down_sc_one, pb.h_wd_sc, pb.d_wd_sc);
        uint8_t* gs_h = nullptr;
        uint8_t* gs_d = nullptr;
        alloc_pool_mem(S * 3 * sizeof(float), gs_h, gs_d);
        pb.h_gg = reinterpret_cast<float*>(gs_h);
        pb.h_gu = pb.h_gg ? pb.h_gg + S : nullptr;
        pb.h_gd = pb.h_gg ? pb.h_gg + 2 * S : nullptr;
        pb.d_gg = reinterpret_cast<float*>(gs_d);
        pb.d_gu = pb.d_gg + S;
        pb.d_gd = pb.d_gg + 2 * S;
    };
    init_pool_bufs(xs.primary, plan.primary_slots);
    init_pool_bufs(xs.q2, plan.secondary_slots);

    const int cap = std::max({E, xs.primary.slots, xs.q2.slots});
    d_moe_exp_counts = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * cap));
    d_moe_exp_offsets = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (cap + 1)));
    d_moe_exp_cursors = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * cap));
    xs.prefetch = xs.mapped && stream_prefetch;
    const int total_slots = xs.primary.slots + xs.q2.slots;
    const double pool_gib = ((double)xs.primary.slots * (double)xs.primary.expert_bytes +
                             (double)xs.q2.slots * (double)xs.q2.expert_bytes) / (double)(1ull << 30);
    std::string fmt_desc = checkpoint_moe_mixed_q3_q2
                               ? ("Q3+Q2_G32(" + std::to_string(num_q3_layers) + "L+" + std::to_string(num_q2_layers) +
                                  "L, q3=" + std::to_string(xs.primary.slots) + "+q2=" + std::to_string(xs.q2.slots) + ")")
                               : (checkpoint_moe_q2 ? "Q2_G32" : (checkpoint_moe_q3 ? "Q3_G32" : "NVFP4"));
    std::string uring_desc = "no";
#ifdef __linux__
    if (xs.use_io_uring && xs.io_ring && xs.io_ring->available()) {
        uring_desc = "yes(reg_files=" + std::to_string(xs.io_ring->registered_files_count()) +
                     ",fixed_buf=" + std::to_string(xs.io_ring->has_registered_buffers() ? xs.io_ring->bounce_slots() : 0) +
                     ",coop=" + (xs.io_ring->defer_taskrun() ? "yes" : "no") +
                     ",iopoll=" + (xs.io_ring->iopoll() ? "yes" : "no") + ")";
    }
#endif
    fprintf(stderr,
            "[warpgrid-qwen4] Hybrid MoE active: %d expert slots (%.2f GiB %s, %.1f per layer of %d), fmt=%s, single_dma=%s(%zu/%zu), io_uring=%s, skip_miss_w=%.2f(min_k=%d), prefetch=%s, O_DIRECT=%s, io_threads=%d\n",
            total_slots, pool_gib, xs.mapped ? "host-mapped" : "device",
            (double)total_slots / L, E, fmt_desc.c_str(),
            xs.single_dma ? "yes" : "no", contig_count, total_experts,
            uring_desc.c_str(), xs.skip_miss_weight, xs.skip_min_k,
            xs.prefetch ? "pre-gating" : "off",
            stream_direct_io && st.direct_io_available() ? "yes" : "no",
            xs.io_threads);

    // Persisted Cold-MoE frequency profile & startup prewarm (cold_moe_cache.hpp)
    if (xs.mapped) {
        const uint64_t spec[7] = {
            static_cast<uint64_t>(L),
            static_cast<uint64_t>(E),
            static_cast<uint64_t>(cfg.hidden_size),
            static_cast<uint64_t>(cfg.moe_intermediate_size),
            static_cast<uint64_t>(cfg.vocab_size),
            static_cast<uint64_t>(xs.primary.expert_bytes),
            static_cast<uint64_t>(xs.q2.expert_bytes),
        };
        uint64_t fp = cold_moe_fnv1a_64(spec, sizeof(spec));
        if (!layer_moe_fmt.empty()) {
            fp ^= cold_moe_fnv1a_64(layer_moe_fmt.data(), layer_moe_fmt.size()) * 1099511628211ULL;
        }
        xs.freq_fingerprint = fp;
        xs.freq_profile_path = default_expert_freq_profile_path("", fp);
        if (!xs.freq_profile_path.empty()) {
            ExpertFreqProfileData loaded;
            if (load_expert_freq_profile(xs.freq_profile_path, fp, static_cast<uint32_t>(L),
                                         static_cast<uint32_t>(E), loaded) && !loaded.entries.empty()) {
                const auto pw_t0 = std::chrono::steady_clock::now();
                std::vector<ExpertFreqEntry> prim_entries, q2_entries;
                for (const auto& e : loaded.entries) {
                    if (e.layer >= static_cast<uint32_t>(L) || e.expert >= static_cast<uint32_t>(E)) continue;
                    const uint8_t lfmt = (e.layer < layer_moe_fmt.size()) ? layer_moe_fmt[e.layer] : 0;
                    const uint32_t decayed = std::max(1u, e.count / 2u);
                    if (lfmt == 2 && xs.q2.pool) {
                        q2_entries.push_back(e);
                        xs.q2.pool->seed_freq(static_cast<int>(e.layer), static_cast<int>(e.expert), decayed);
                    } else if (xs.primary.pool) {
                        prim_entries.push_back(e);
                        xs.primary.pool->seed_freq(static_cast<int>(e.layer), static_cast<int>(e.expert), decayed);
                    }
                }
                size_t total_pw = 0;
                if (xs.primary.pool && !prim_entries.empty()) {
                    const uint8_t pfmt = (checkpoint_moe_q3 || checkpoint_moe_mixed_q3_q2) ? 1 : 0;
                    auto top = select_prewarm_experts(prim_entries, xs.primary.slots);
                    std::vector<std::pair<int, int>> pairs;
                    pairs.reserve(top.size());
                    for (const auto& e : top) pairs.emplace_back(static_cast<int>(e.layer), static_cast<int>(e.expert));
                    auto pw_loads = xs.primary.pool->seed_prewarm(pairs);
                    total_pw += pw_loads.size();
                    read_experts(xs.primary, pfmt, pw_loads, false);
                }
                if (xs.q2.pool && !q2_entries.empty()) {
                    auto top = select_prewarm_experts(q2_entries, xs.q2.slots);
                    std::vector<std::pair<int, int>> pairs;
                    pairs.reserve(top.size());
                    for (const auto& e : top) pairs.emplace_back(static_cast<int>(e.layer), static_cast<int>(e.expert));
                    auto pw_loads = xs.q2.pool->seed_prewarm(pairs);
                    total_pw += pw_loads.size();
                    read_experts(xs.q2, 2, pw_loads, false);
                }
                if (total_pw > 0) {
                    const double pw_s = q4_ms_since(pw_t0) / 1000.0;
                    fprintf(stderr, "[warpgrid-qwen4] Prewarmed %zu experts from %s in %.2f s\n",
                            total_pw, xs.freq_profile_path.c_str(), pw_s);
                }
            }
        }
    }
}

void Qwen4Model::save_xstream_freq_profile() {
    auto& xs = xstream;
    if (!stream_experts || !xs.mapped || xs.freq_profile_path.empty() || xs.freq_fingerprint == 0) return;
    uint64_t total_ops = 0;
    if (xs.primary.pool) total_ops += xs.primary.pool->stats().hits + xs.primary.pool->stats().misses;
    if (xs.q2.pool) total_ops += xs.q2.pool->stats().hits + xs.q2.pool->stats().misses;
    if (total_ops == 0) return;
    ExpertFreqProfileData data;
    data.model_fingerprint = xs.freq_fingerprint;
    data.num_layers = static_cast<uint32_t>(cfg.num_hidden_layers);
    data.num_experts = static_cast<uint32_t>(cfg.num_experts);
    auto append_pool = [&](const Qwen4ExpertPoolBufs& pb) {
        if (!pb.pool) return;
        const auto& freq = pb.pool->expert_freq();
        const int L = pb.pool->num_layers();
        const int E = pb.pool->num_experts();
        for (int l = 0; l < L; ++l) {
            for (int e = 0; e < E; ++e) {
                const uint32_t c = freq[static_cast<size_t>(l) * static_cast<size_t>(E) + static_cast<size_t>(e)];
                if (c > 0u) data.entries.push_back(ExpertFreqEntry{static_cast<uint32_t>(l), static_cast<uint32_t>(e), c});
            }
        }
    };
    append_pool(xs.primary);
    append_pool(xs.q2);
    if (!data.entries.empty()) {
        try {
            save_expert_freq_profile(xs.freq_profile_path, data);
            xs.freq_last_saved_ops = total_ops;
        } catch (...) {}
    }
}

void Qwen4Model::read_experts(Qwen4ExpertPoolBufs& pb, uint8_t fmt, const std::vector<Qwen4ExpertLoad>& loads, bool prefetch) {
    if (loads.empty()) return;
    auto& xs = xstream;
    const auto t0 = std::chrono::steady_clock::now();
    const size_t sizes[6] = {pb.gate_w_one, pb.gate_sc_one, pb.gate_w_one, pb.gate_sc_one, pb.down_w_one, pb.down_sc_one};
    static const char* const kPartsNvfp4[6] = {".gate_proj.weight", ".gate_proj.weight_scale", ".up_proj.weight",
                                               ".up_proj.weight_scale", ".down_proj.weight", ".down_proj.weight_scale"};
    static const char* const kPartsQ3[6] = {".gate_proj.weight_q3", ".gate_proj.weight_q3_scale", ".up_proj.weight_q3",
                                            ".up_proj.weight_q3_scale", ".down_proj.weight_q3", ".down_proj.weight_q3_scale"};
    static const char* const kPartsQ2[6] = {".gate_proj.weight_q2", ".gate_proj.weight_q2_scale", ".up_proj.weight_q2",
                                            ".up_proj.weight_q2_scale", ".down_proj.weight_q2", ".down_proj.weight_q2_scale"};
    const char* const* kParts = (fmt == 2) ? kPartsQ2 : (fmt == 1 ? kPartsQ3 : kPartsNvfp4);
    uint8_t* const dev[6] = {pb.d_wg, pb.d_wg_sc, pb.d_wu, pb.d_wu_sc, pb.d_wd, pb.d_wd_sc};
    float* const dev_gs[3] = {pb.d_gg, pb.d_gu, pb.d_gd};
    const size_t step = xs.mapped ? loads.size() : (size_t)xs.stage_experts;
    const bool use_direct = stream_direct_io && st.direct_io_available();
    try {
        for (size_t b = 0; b < loads.size(); b += step) {
            const size_t nb = std::min(step, loads.size() - b);
#ifdef __linux__
            const bool uring_ok = (xs.use_io_uring && xs.io_ring && xs.io_ring->available());
            const bool uring_bounce_ok = (uring_ok && xs.io_ring->bounce_slots() > 0);
            const bool use_uring_fixed = uring_bounce_ok && (use_direct || xs.io_uring_fixed_buf);
            bool all_contig = (xs.single_dma && !xs.expert_contig.empty() && (!use_direct || use_uring_fixed));
            if (all_contig) {
                for (size_t i = 0; i < nb; ++i) {
                    const auto& ld = loads[b + i];
                    const size_t eidx = (size_t)ld.layer * (size_t)xs.num_experts + (size_t)ld.expert;
                    const auto& ce = xs.expert_contig[eidx];
                    if (!ce.valid || (use_direct && ce.fd_direct < 0)) { all_contig = false; break; }
                    if (use_uring_fixed && ce.total_span + 4096u > xs.io_ring->bounce_slot_bytes()) { all_contig = false; break; }
                }
            }
            if (all_contig) {
                struct ContigJob {
                    const Qwen4ContiguousExpert* ce;
                    uint8_t* dst[6];
                    struct iovec iov[11];
                    int niov;
                    uint8_t gap_pad[16];
                };
                std::vector<ContigJob> cjobs(nb);
                for (size_t i = 0; i < nb; ++i) {
                    const auto& ld = loads[b + i];
                    const size_t s = (size_t)ld.slot;
                    const size_t eidx = (size_t)ld.layer * (size_t)xs.num_experts + (size_t)ld.expert;
                    const auto& gs = xs.expert_gs[eidx];
                    auto& cj = cjobs[i];
                    cj.ce = &xs.expert_contig[eidx];
                    if (xs.mapped) {
                        uint8_t* const host[6] = {pb.h_wg, pb.h_wg_sc, pb.h_wu, pb.h_wu_sc, pb.h_wd, pb.h_wd_sc};
                        for (int k = 0; k < 6; ++k) cj.dst[k] = host[k] + s * sizes[k];
                        pb.h_gg[s] = gs[0];
                        pb.h_gu[s] = gs[1];
                        pb.h_gd[s] = gs[2];
                    } else {
                        cj.dst[0] = pb.h_stage + i * pb.expert_bytes;
                        for (int k = 1; k < 6; ++k) cj.dst[k] = cj.dst[k - 1] + sizes[k - 1];
                        float* gb = reinterpret_cast<float*>(cj.dst[5] + sizes[5]);
                        for (int k = 0; k < 3; ++k) gb[k] = gs[(size_t)k];
                    }
                }
                if (cjobs.size() > 1) {
                    std::sort(cjobs.begin(), cjobs.end(), [](const ContigJob& a, const ContigJob& b) {
                        if (a.ce->shard_idx != b.ce->shard_idx) return a.ce->shard_idx < b.ce->shard_idx;
                        return a.ce->base_offset < b.ce->base_offset;
                    });
                }
                if (use_uring_fixed) {
                    const size_t bslots = xs.io_ring->bounce_slots();
                    std::vector<Qwen4IoUringReader::ReadFixedReq> reqs(std::min(nb, bslots));
                    std::vector<size_t> heads(reqs.size());
                    for (size_t base = 0; base < nb; base += bslots) {
                        const size_t cnt = std::min(bslots, nb - base);
                        for (size_t i = 0; i < cnt; ++i) {
                            const auto* ce = cjobs[base + i].ce;
                            const int use_fd = use_direct ? ce->fd_direct : ce->fd;
                            const int use_rfi = use_direct ? ce->reg_direct_idx : ce->reg_file_idx;
                            uint64_t read_off = ce->base_offset;
                            size_t read_len = ce->total_span;
                            size_t head_pad = 0;
                            if (use_direct) {
                                const auto sp = SafetensorsFile::direct_read_span(ce->base_offset, ce->total_span, 512u);
                                read_off = sp.start;
                                read_len = sp.len;
                                head_pad = sp.head;
                            }
                            heads[i] = head_pad;
                            reqs[i] = {use_fd, use_rfi, read_off, xs.io_ring->bounce_ptr(i),
                                       static_cast<uint32_t>(read_len), static_cast<uint16_t>(i),
                                       head_pad + ce->total_span};
                        }
                        xs.io_ring->read_fixed_batch_cb(reqs.data(), cnt, [&](size_t i) {
                            const auto& cj = cjobs[base + i];
                            const uint8_t* src = xs.io_ring->bounce_ptr(i) + heads[i];
                            for (int k = 0; k < 6; ++k) {
                                src += cj.ce->gap_before[k];
                                const uint8_t part = cj.ce->order[k];
                                std::memcpy(cj.dst[part], src, sizes[part]);
                                src += sizes[part];
                            }
                        });
                    }
                } else {
                    for (auto& cj : cjobs) {
                        int ni = 0;
                        for (int k = 0; k < 6; ++k) {
                            if (cj.ce->gap_before[k] > 0) {
                                cj.iov[ni].iov_base = cj.gap_pad;
                                cj.iov[ni].iov_len = cj.ce->gap_before[k];
                                ++ni;
                            }
                            const uint8_t part = cj.ce->order[k];
                            cj.iov[ni].iov_base = cj.dst[part];
                            cj.iov[ni].iov_len = sizes[part];
                            ++ni;
                        }
                        cj.niov = ni;
                    }
                    if (uring_ok) {
                        std::vector<Qwen4IoUringReader::ReadvReq> reqs(nb);
                        for (size_t i = 0; i < nb; ++i) {
                            reqs[i] = {cjobs[i].ce->fd, cjobs[i].ce->reg_file_idx, cjobs[i].ce->base_offset,
                                       cjobs[i].iov, cjobs[i].niov, cjobs[i].ce->total_span};
                        }
                        xs.io_ring->readv_batch(reqs.data(), nb);
                    } else {
                        xs.io_pool->parallel_for(nb, [&](size_t i) {
                            auto& cj = cjobs[i];
                            qwen4_preadv_full(cj.ce->fd, cj.iov, cj.niov, cj.ce->base_offset, cj.ce->total_span);
                        });
                    }
                }
            } else
#endif
            if (!use_direct && xs.io_pool && !xs.expert_slices.empty()) {
                struct FastJob {
                    const SafetensorsFile::ResolvedSlice* sl;
                    uint8_t* dst;
                    size_t n;
                };
                std::vector<FastJob> jobs;
                jobs.reserve(nb * 6);
                for (size_t i = 0; i < nb; ++i) {
                    const auto& ld = loads[b + i];
                    const size_t s = (size_t)ld.slot;
                    const size_t eidx = (size_t)ld.layer * (size_t)xs.num_experts + (size_t)ld.expert;
                    const auto& sls = xs.expert_slices[eidx];
                    const auto& gs = xs.expert_gs[eidx];
                    uint8_t* p[6];
                    if (xs.mapped) {
                        uint8_t* const host[6] = {pb.h_wg, pb.h_wg_sc, pb.h_wu, pb.h_wu_sc, pb.h_wd, pb.h_wd_sc};
                        for (int k = 0; k < 6; ++k) p[k] = host[k] + s * sizes[k];
                        pb.h_gg[s] = gs[0];
                        pb.h_gu[s] = gs[1];
                        pb.h_gd[s] = gs[2];
                    } else {
                        p[0] = pb.h_stage + i * pb.expert_bytes;
                        for (int k = 1; k < 6; ++k) p[k] = p[k - 1] + sizes[k - 1];
                        float* gb = reinterpret_cast<float*>(p[5] + sizes[5]);
                        for (int k = 0; k < 3; ++k) gb[k] = gs[(size_t)k];
                    }
                    for (int k = 0; k < 6; ++k) jobs.push_back({&sls[(size_t)k], p[k], sizes[k]});
                }
                if (jobs.size() > 1) {
                    std::sort(jobs.begin(), jobs.end(), [](const FastJob& a, const FastJob& b) {
                        if (a.sl->shard_idx != b.sl->shard_idx) return a.sl->shard_idx < b.sl->shard_idx;
                        return a.sl->file_offset < b.sl->file_offset;
                    });
                }
                xs.io_pool->parallel_for(jobs.size(), [&](size_t ji) {
                    const auto& j = jobs[ji];
                    SafetensorsFile::pread_resolved(*j.sl, 0, j.dst, j.n);
                });
            } else {
                std::vector<SafetensorsFile::SliceRequest> big;
                big.reserve(nb * 6);
                for (size_t i = 0; i < nb; ++i) {
                    const auto& ld = loads[b + i];
                    const size_t s = (size_t)ld.slot;
                    const size_t eidx = (size_t)ld.layer * (size_t)xs.num_experts + (size_t)ld.expert;
                    const auto& gs = xs.expert_gs[eidx];
                    uint8_t* p[6];
                    if (xs.mapped) {
                        uint8_t* const host[6] = {pb.h_wg, pb.h_wg_sc, pb.h_wu, pb.h_wu_sc, pb.h_wd, pb.h_wd_sc};
                        for (int k = 0; k < 6; ++k) p[k] = host[k] + s * sizes[k];
                        pb.h_gg[s] = gs[0];
                        pb.h_gu[s] = gs[1];
                        pb.h_gd[s] = gs[2];
                    } else {
                        p[0] = pb.h_stage + i * pb.expert_bytes;
                        for (int k = 1; k < 6; ++k) p[k] = p[k - 1] + sizes[k - 1];
                        float* gb = reinterpret_cast<float*>(p[5] + sizes[5]);
                        for (int k = 0; k < 3; ++k) gb[k] = gs[(size_t)k];
                    }
                    const std::string ep = "model.language_model.layers." + std::to_string(ld.layer) + ".mlp.experts." +
                                           std::to_string(ld.expert);
                    for (int k = 0; k < 6; ++k) big.push_back({ep + kParts[k], 0, p[k], sizes[k]});
                }
                st.pread_batch(big, xs.io_threads, stream_direct_io);
            }
            if (!xs.mapped) {
                for (size_t i = 0; i < nb; ++i) {
                    const size_t s = (size_t)loads[b + i].slot;
                    const uint8_t* src = pb.h_stage + i * pb.expert_bytes;
                    for (int k = 0; k < 6; ++k) {
                        Q4_CUDA_CHECK(cudaMemcpy(dev[k] + s * sizes[k], src, sizes[k], cudaMemcpyHostToDevice));
                        src += sizes[k];
                    }
                    for (int k = 0; k < 3; ++k) {
                        Q4_CUDA_CHECK(cudaMemcpy(dev_gs[k] + s, src + k * sizeof(float), sizeof(float), cudaMemcpyHostToDevice));
                    }
                }
            }
        }
    } catch (...) {
        for (const auto& ld : loads) pb.pool->invalidate(ld.slot);
        throw;
    }
    const double ms = q4_ms_since(t0);
    xs.bytes_read += loads.size() * pb.expert_bytes;
    if (prefetch) {
        xs.prefetch_loads += loads.size();
        xs.prefetch_io_ms += ms;
    } else {
        xs.expert_loads += loads.size();
        xs.expert_io_ms += ms;
    }
}

void Qwen4Model::stream_embed(const int32_t* h_tokens, int T) {
    auto& xs = xstream;
    const auto t0 = std::chrono::steady_clock::now();
    const int D = cfg.hidden_size;
    const size_t row = sizeof(__nv_bfloat16) * (size_t)D;
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (T >= 8 && xs.io_pool) {
        xs.io_pool->parallel_for((size_t)T, [&](size_t t) {
            const int32_t tok = h_tokens[t];
            if (tok < 0 || tok >= cfg.vocab_size) throw std::runtime_error("Qwen4 token id out of range");
            SafetensorsFile::pread_resolved(xs.embed_slice, (size_t)tok * row, xs.h_embed_rows + t * (size_t)D, row);
        });
    } else {
        for (int t = 0; t < T; ++t) {
            const int32_t tok = h_tokens[t];
            if (tok < 0 || tok >= cfg.vocab_size) throw std::runtime_error("Qwen4 token id out of range");
            SafetensorsFile::pread_resolved(xs.embed_slice, (size_t)tok * row, xs.h_embed_rows + (size_t)t * D, row);
        }
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_embed, xs.h_embed_rows, row * (size_t)T, cudaMemcpyHostToDevice, stream));
    xs.bytes_read += row * (size_t)T;
    xs.embed_io_ms += q4_ms_since(t0);
}

void Qwen4Model::stream_ple(const Qwen4PLEWeights& ple, int slot_id, const int32_t* h_tokens, int T) {
    auto& xs = xstream;
    const auto t0 = std::chrono::steady_clock::now();
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    auto& hist = xs.ple_hist.at((size_t)slot_id);
    const size_t n_shards = ple.shard_slices.size();
    auto do_ple_tok = [&](size_t t) {
        for (uint32_t h = 0; h < 16; ++h) {
            const Qwen4PleLocation loc = qwen4_ple_ngram_locate(
                h_tokens, hist.data(), ple.h_layer_multipliers, ple.h_head_vocab_sizes,
                ple.h_head_offsets, cfg.eos_token_id, ple.rows_per_shard, (uint32_t)t, h);
            if (loc.shard < 0 || (size_t)loc.shard >= n_shards || loc.local_row < 0 || loc.local_row >= ple.rows_per_shard) {
                throw std::runtime_error("Qwen4 PLE n-gram row out of range");
            }
            SafetensorsFile::pread_resolved(ple.shard_slices[(size_t)loc.shard], (size_t)loc.local_row * 128,
                                            xs.h_ple_rows + (t * 16 + h) * 128, 128);
        }
    };
    if (T >= 8 && xs.io_pool) {
        xs.io_pool->parallel_for((size_t)T, do_ple_tok);
    } else {
        for (size_t t = 0; t < (size_t)T; ++t) do_ple_tok(t);
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(xs.d_ple_rows, xs.h_ple_rows, (size_t)T * 16 * 128, cudaMemcpyHostToDevice, stream));
    launch_qwen4_ple_staged_rows(xs.d_ple_rows, T, ple.ngram_weight_scale, d_ple_emb, stream);
    qwen4_ple_advance_hist(hist.data(), h_tokens, T);
    xs.bytes_read += (size_t)T * 16 * 128;
    xs.ple_io_ms += q4_ms_since(t0);
}

void Qwen4Model::stream_moe(int layer, int T) {
    auto& xs = xstream;
    const auto& lw = layers[layer];
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int D = cfg.hidden_size;
    const int inter = cfg.moe_intermediate_size;
    const int n = T * K;
    const uint8_t fmt = (layer >= 0 && (size_t)layer < layer_moe_fmt.size()) ? layer_moe_fmt[(size_t)layer] : 0;
    Qwen4ExpertPoolBufs& pb = (fmt == 2) ? xs.q2 : xs.primary;
    if (T == 1) {
        launch_qwen4_bf16_gemv(d_mixed, lw.moe_gate, d_router_logits, E, D, stream);
    } else {
        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
    }
    launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
    Q4_CUDA_CHECK(cudaMemcpyAsync(xs.h_ids, d_topk_ids, sizeof(int32_t) * n, cudaMemcpyDeviceToHost, stream));
    // In mixed Q3+Q2 checkpoints, protect critical Q3 edge layers from miss skipping to preserve tool/code quality.
    const float layer_skip_w = (xs.q2.pool && fmt == 1) ? 0.0f : xs.skip_miss_weight;
    const bool do_skip = (layer_skip_w > 0.0f) && (T <= 7);
    if (do_skip) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(xs.h_weights, d_topk_weights, sizeof(float) * n, cudaMemcpyDeviceToHost, stream));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    if (do_skip) {
        int skipped = pb.pool->skip_cold_misses(layer, T, K, xs.h_ids, xs.h_weights, layer_skip_w, xs.skip_min_k);
        if (skipped > 0) {
            xs.skipped_misses += (uint64_t)skipped;
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_topk_weights, xs.h_weights, sizeof(float) * n, cudaMemcpyHostToDevice, stream));
        }
    }
    auto loads = pb.pool->acquire(layer, xs.h_ids, n, xs.h_slots, /*is_prefill=*/T > 7);
    if (layer == cfg.num_hidden_layers - 1 && !xs.freq_profile_path.empty()) {
        uint64_t ops = (xs.primary.pool ? xs.primary.pool->stats().hits + xs.primary.pool->stats().misses : 0) +
                       (xs.q2.pool ? xs.q2.pool->stats().hits + xs.q2.pool->stats().misses : 0);
        if (ops >= xs.freq_last_saved_ops + 8192u) {
            save_xstream_freq_profile();
        }
    }

    // Split hit/miss GPU x NVMe overlap for decode (T == 1):
    // Launch resident hit experts on GPU immediately so they execute in parallel with io_uring miss reads.
    if (T == 1 && !loads.empty() && (fmt == 1 || fmt == 2)) {
        int hit_cnt = 0;
        for (int k = 0; k < K; ++k) {
            const int32_t sl = xs.h_slots[k];
            bool is_miss = false;
            if (sl >= 0) {
                for (const auto& ld : loads) {
                    if (ld.slot == sl) { is_miss = true; break; }
                }
            }
            if (sl >= 0 && !is_miss) {
                xs.h_slots[K + k] = -1;
                ++hit_cnt;
            } else {
                xs.h_slots[K + k] = sl;
                xs.h_slots[k] = -1;
            }
        }
        if (hit_cnt > 0) {
            // Reuse d_moe_down_sorted as an FP32 scratch buffer (D floats = 8 KiB) to avoid intermediate BF16 rounding.
            float* d_fp32_accum = reinterpret_cast<float*>(d_moe_down_sorted);
            Q4_CUDA_CHECK(cudaMemcpyAsync(xs.d_slots, xs.h_slots, sizeof(int32_t) * K, cudaMemcpyHostToDevice, stream));
            if (fmt == 2) {
                launch_qwen4_moe_q2_resident(
                    d_mixed, xs.d_slots, d_topk_weights,
                    pb.d_wg, pb.d_wg_sc, pb.d_gg,
                    pb.d_wu, pb.d_wu_sc, pb.d_gu,
                    pb.d_wd, pb.d_wd_sc, pb.d_gd,
                    d_moe_act, d_sub_out, 1, D, inter, K, stream, 0, pb.slots, /*accumulate=*/false, d_fp32_accum);
            } else {
                launch_qwen4_moe_q3_resident(
                    d_mixed, xs.d_slots, d_topk_weights,
                    pb.d_wg, pb.d_wg_sc, pb.d_gg,
                    pb.d_wu, pb.d_wu_sc, pb.d_gu,
                    pb.d_wd, pb.d_wd_sc, pb.d_gd,
                    d_moe_act, d_sub_out, 1, D, inter, K, stream, 0, pb.slots, /*accumulate=*/false, d_fp32_accum);
            }
            read_experts(pb, fmt, loads, false);
            Q4_CUDA_CHECK(cudaMemcpyAsync(xs.d_slots + K, xs.h_slots + K, sizeof(int32_t) * K, cudaMemcpyHostToDevice, stream));
            if (fmt == 2) {
                launch_qwen4_moe_q2_resident(
                    d_mixed, xs.d_slots + K, d_topk_weights,
                    pb.d_wg, pb.d_wg_sc, pb.d_gg,
                    pb.d_wu, pb.d_wu_sc, pb.d_gu,
                    pb.d_wd, pb.d_wd_sc, pb.d_gd,
                    d_moe_act, d_sub_out, 1, D, inter, K, stream, 0, pb.slots, /*accumulate=*/true, d_fp32_accum);
            } else {
                launch_qwen4_moe_q3_resident(
                    d_mixed, xs.d_slots + K, d_topk_weights,
                    pb.d_wg, pb.d_wg_sc, pb.d_gg,
                    pb.d_wu, pb.d_wu_sc, pb.d_gu,
                    pb.d_wd, pb.d_wd_sc, pb.d_gd,
                    d_moe_act, d_sub_out, 1, D, inter, K, stream, 0, pb.slots, /*accumulate=*/true, d_fp32_accum);
            }
            return;
        } else {
            // All misses: restore h_slots[0..K-1] from h_slots[K..2K-1]
            for (int k = 0; k < K; ++k) xs.h_slots[k] = xs.h_slots[K + k];
        }
    }

    read_experts(pb, fmt, loads, false);
    Q4_CUDA_CHECK(cudaMemcpyAsync(xs.d_slots, xs.h_slots, sizeof(int32_t) * n, cudaMemcpyHostToDevice, stream));

    const bool spec = xs.prefetch && T <= 2 && layer + 1 < cfg.num_hidden_layers;
    if (spec) {
        gemm_bf16(T, E, D, d_mixed, layers[layer + 1].moe_gate, xs.d_spec_logits);
        launch_qwen4_moe_router(xs.d_spec_logits, xs.d_spec, xs.d_spec_w, T, E, K, cfg.norm_topk_prob, stream);
        Q4_CUDA_CHECK(cudaMemcpyAsync(xs.h_spec, xs.d_spec, sizeof(int32_t) * n, cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaEventRecord(xs.spec_ev, stream));
    }
    if (fmt == 2) {
        if (T >= 8) {
            launch_qwen4_moe_q2_prefill(
                d_mixed, xs.d_slots, d_topk_weights,
                pb.d_wg, pb.d_wg_sc, pb.d_gg,
                pb.d_wu, pb.d_wu_sc, pb.d_gu,
                pb.d_wd, pb.d_wd_sc, pb.d_gd,
                d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                d_moe_sorted_tk, d_moe_tk_to_sorted,
                d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                d_sub_out, T, pb.slots, D, inter, K, stream, 0, pb.slots);
        } else {
            launch_qwen4_moe_q2_resident(
                d_mixed, xs.d_slots, d_topk_weights,
                pb.d_wg, pb.d_wg_sc, pb.d_gg,
                pb.d_wu, pb.d_wu_sc, pb.d_gu,
                pb.d_wd, pb.d_wd_sc, pb.d_gd,
                d_moe_act, d_sub_out, T, D, inter, K, stream, 0, pb.slots);
        }
    } else if (fmt == 1) {
        if (T >= 8) {
            launch_qwen4_moe_q3_prefill(
                d_mixed, xs.d_slots, d_topk_weights,
                pb.d_wg, pb.d_wg_sc, pb.d_gg,
                pb.d_wu, pb.d_wu_sc, pb.d_gu,
                pb.d_wd, pb.d_wd_sc, pb.d_gd,
                d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
                d_moe_sorted_tk, d_moe_tk_to_sorted,
                d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
                d_sub_out, T, pb.slots, D, inter, K, stream, 0, pb.slots);
        } else {
            launch_qwen4_moe_q3_resident(
                d_mixed, xs.d_slots, d_topk_weights,
                pb.d_wg, pb.d_wg_sc, pb.d_gg,
                pb.d_wu, pb.d_wu_sc, pb.d_gu,
                pb.d_wd, pb.d_wd_sc, pb.d_gd,
                d_moe_act, d_sub_out, T, D, inter, K, stream, 0, pb.slots);
        }
    } else if (T >= (num_sms >= 128 ? 16 : 32)) {
        launch_qwen4_moe_nvfp4_prefill(
            d_mixed, xs.d_slots, d_topk_weights,
            pb.d_wg, pb.d_wg_sc, pb.d_gg,
            pb.d_wu, pb.d_wu_sc, pb.d_gu,
            pb.d_wd, pb.d_wd_sc, pb.d_gd,
            d_moe_exp_counts, d_moe_exp_offsets, d_moe_exp_cursors,
            d_moe_sorted_tk, d_moe_tk_to_sorted,
            d_moe_x_sorted, d_moe_act, d_moe_down_sorted,
            d_sub_out, T, pb.slots, D, inter, K, stream, 0, pb.slots, fast_fp8 && has_blackwell_tc);
    } else {
        launch_qwen4_moe_nvfp4(
            d_mixed, xs.d_slots, d_topk_weights,
            pb.d_wg, pb.d_wg_sc, pb.d_gg,
            pb.d_wu, pb.d_wu_sc, pb.d_gu,
            pb.d_wd, pb.d_wd_sc, pb.d_gd,
            d_moe_act, d_sub_out, T, D, inter, K, stream, 0, pb.slots);
    }
    if (spec) {
        Q4_CUDA_CHECK(cudaEventSynchronize(xs.spec_ev));
        const uint8_t next_fmt = ((size_t)(layer + 1) < layer_moe_fmt.size()) ? layer_moe_fmt[(size_t)(layer + 1)] : 0;
        Qwen4ExpertPoolBufs& next_pb = (next_fmt == 2) ? xs.q2 : xs.primary;
        read_experts(next_pb, next_fmt, next_pb.pool->prefetch(layer + 1, xs.h_spec, n, n), true);
    }
}

void Qwen4Model::fill_cold_moe_metrics(ColdMoeMetrics& cm) const {
    if (tier_mgr.active()) cm.set_tier_stats(tier_mgr.stats());
}

void Qwen4Model::fill_runtime_profile(RuntimeProfile& p) const {
    constexpr double kMiB = 1024.0 * 1024.0;
    const double bf16_bpt = 2.0 * cfg.num_full_layers() * kv_heads_loc * cfg.head_dim * (double)sizeof(__nv_bfloat16);
    if (kv_dtype == KvDtype::FP8) {
        p.kv_format = "FP8_E4M3";
        p.kv_bytes_per_token = 2.0 * cfg.num_full_layers() * kv_heads_loc * ((double)cfg.head_dim * sizeof(uint8_t) + sizeof(float));
        p.kv_compression_ratio = (p.kv_bytes_per_token > 0.0) ? (bf16_bpt / p.kv_bytes_per_token) : 1.0;
    } else {
        p.kv_format = "BF16";
        p.kv_compression_ratio = 1.0;
        p.kv_bytes_per_token = bf16_bpt;
    }
    p.kv_total_mib = p.kv_bytes_per_token * (double)max_slots * (double)max_seq_len / kMiB;
    const char* fmt_label = checkpoint_moe_fp8 ? "FP8_B128"
                          : (checkpoint_moe_mixed_q3_q2 ? "Q3+Q2_G32"
                          : (checkpoint_moe_q2 ? "Q2_G32" : (checkpoint_moe_q3 ? "Q3_G32" : "NVFP4")));
    p.weight_format = std::string(fmt_label) +
                      (dense_nvfp4_prequant ? "+NVFP4" : "+BF16") +
                      (nvme_ple_active ? "+NVMe-PLE" : (!cfg.ple_layer_ids.empty() ? "+FP8-PLE" : ""));
    p.model_load_s = load_time_s;
    p.low_mem = low_mem;
    p.hybrid_moe = tiered_moe_q3 || tier_mgr.active();
    if (tiered_moe_q3) {
        const auto& mt = moe_tier_pool.telemetry();
        p.vram_expert_slots = mt.num_vram_slots;
        p.total_experts = mt.total_experts;
    } else if (tier_mgr.active()) {
        p.vram_expert_slots = tier_mgr.num_vram_slots();
        p.total_experts = tier_mgr.total_experts();
        p.cal_h2d_ms = tier_mgr.stats().cal_h2d_ms;
        p.cal_cpu_m1_ms = tier_mgr.stats().cal_cpu_m1_ms;
        p.cal_cpu_m4_ms = tier_mgr.stats().cal_cpu_m4_ms;
        p.cpu_pcie_threshold = tier_mgr.cpu_pcie_threshold();
        p.parallel_cpu_split = true;
        p.cpu_threads = tier_mgr.cpu_threads();
    }
    int dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
        p.gpu_name = prop.name;
        p.vram_total_mib = (double)prop.totalGlobalMem / kMiB;
    }
    p.prefix_snapshots = num_snapshots;
    p.ssd_cache_enabled = ssd_cache.enabled();
}

void Qwen4Model::reset_cache(int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ResetCache;
        cmd.slot_id = slot_id;
        q4_bcast_cmd(tp_comm, cmd);
    }
    auto& sl = slots[slot_id];
    int lin_conv_dim = lin_conv_dim_loc;
    size_t conv_bytes = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
    size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (size_t i = 0; i < sl.lin_conv_state.size(); ++i) {
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_conv_state[i], 0, conv_bytes, stream));
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.lin_ssm_state[i], 0, ssm_bytes, stream));
    }
    size_t tail_bytes = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (size_t i = 0; i < sl.idx_k_tail.size(); ++i) {
        Q4_CUDA_CHECK(cudaMemsetAsync(sl.idx_k_tail[i], 0, tail_bytes, stream));
    }
    int64_t init_hist[2] = { cfg.eos_token_id, cfg.eos_token_id };
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist, init_hist, sizeof(init_hist), cudaMemcpyHostToDevice, stream));
    if (slot_id >= 0 && (size_t)slot_id < xstream.ple_hist.size()) {
        xstream.ple_hist[(size_t)slot_id] = {init_hist[0], init_hist[1]};
    }
    if (slot_id >= 0 && slot_id < (int)h_ple_tok_hist.size()) {
        h_ple_tok_hist[slot_id] = { cfg.eos_token_id, cfg.eos_token_id };
    }
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Q4_CUDA_CHECK(cudaMemsetAsync(sl.ple_conv_state, 0,
                                  sizeof(__nv_bfloat16) * ple_conv_state_len * cfg.hc_count * cfg.hidden_size, stream));
    if (slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
        slot_prefilled_pos[slot_id] = 0;
        slot_saved_blocks[slot_id] = 0;
    }
    if (slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[static_cast<size_t>(slot_id)].reset();
    }
    if (sl.d_vis_embeds || sl.d_vis_pos || sl.d_mrope_pos) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (sl.d_vis_embeds) { cudaFree(sl.d_vis_embeds); sl.d_vis_embeds = nullptr; }
        if (sl.d_vis_pos) { cudaFree(sl.d_vis_pos); sl.d_vis_pos = nullptr; }
        if (sl.d_mrope_pos) { cudaFree(sl.d_mrope_pos); sl.d_mrope_pos = nullptr; }
        sl.vis_count = 0;
        sl.mrope_prompt_len = 0;
        sl.mrope_delta = 0;
    }
}

void Qwen4Model::clear_slot_vision(int slot_id) {
    if (slot_id < 0 || slot_id >= (int)slots.size()) return;
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ClearSlotVision;
        cmd.slot_id = slot_id;
        q4_bcast_cmd(tp_comm, cmd);
    }
    auto& sl = slots[slot_id];
    if (sl.d_vis_embeds || sl.d_vis_pos || sl.d_mrope_pos) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (sl.d_vis_embeds) { cudaFree(sl.d_vis_embeds); sl.d_vis_embeds = nullptr; }
        if (sl.d_vis_pos) { cudaFree(sl.d_vis_pos); sl.d_vis_pos = nullptr; }
        if (sl.d_mrope_pos) { cudaFree(sl.d_mrope_pos); sl.d_mrope_pos = nullptr; }
    }
    sl.vis_count = 0;
    sl.mrope_prompt_len = 0;
    sl.mrope_delta = 0;
}

void Qwen4Model::prepare_slot_mrope(
    int slot_id,
    const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id)
{
    if (slot_id < 0 || slot_id >= (int)slots.size()) return;
    auto& sl = slots[slot_id];
    if (sl.d_mrope_pos) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        cudaFree(sl.d_mrope_pos);
        sl.d_mrope_pos = nullptr;
    }
    sl.mrope_prompt_len = 0;
    sl.mrope_delta = 0;
    if (images.empty()) return;
    auto mrope = build_qwen4_mrope_positions(images, prompt_ids, image_token_id);
    if (mrope.prompt_len > 0) {
        Q4_CUDA_CHECK(cudaMalloc(&sl.d_mrope_pos, mrope.pos_thw.size() * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            sl.d_mrope_pos, mrope.pos_thw.data(),
            mrope.pos_thw.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        sl.mrope_prompt_len = mrope.prompt_len;
        sl.mrope_delta = mrope.mrope_delta;
    }
}

void Qwen4Model::prepare_slot_vision(
    int slot_id,
    const std::vector<PreprocessedImage>& images,
    const std::vector<int32_t>& prompt_ids,
    int32_t image_token_id)
{
    if (slot_id < 0 || slot_id >= (int)slots.size()) {
        throw std::runtime_error("prepare_slot_vision: invalid slot_id");
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::PrepareSlotVision;
        cmd.slot_id = slot_id;
        cmd.T = static_cast<int32_t>(images.size());
        cmd.extra = image_token_id;
        tp_comm.ctrl.broadcast_cmd(cmd, prompt_ids, {}, {});
        for (const auto& img : images) {
            int32_t hdr[3] = {
                img.grid_h, img.grid_w,
                static_cast<int32_t>(img.patches_f32.size())
            };
            tp_comm.ctrl.broadcast_bytes(hdr, sizeof(hdr));
            if (hdr[2] > 0) {
                tp_comm.ctrl.broadcast_bytes(
                    img.patches_f32.data(), static_cast<size_t>(hdr[2]) * sizeof(float));
            }
        }
    }
    auto& sl = slots[slot_id];
    if (sl.d_vis_embeds || sl.d_vis_pos || sl.d_mrope_pos) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        if (sl.d_vis_embeds) { cudaFree(sl.d_vis_embeds); sl.d_vis_embeds = nullptr; }
        if (sl.d_vis_pos) { cudaFree(sl.d_vis_pos); sl.d_vis_pos = nullptr; }
        if (sl.d_mrope_pos) { cudaFree(sl.d_mrope_pos); sl.d_mrope_pos = nullptr; }
    }
    sl.vis_count = 0;
    sl.mrope_prompt_len = 0;
    sl.mrope_delta = 0;
    if (images.empty() || !vision.loaded) return;

    std::vector<int32_t> pos_list;
    for (int32_t p = 0; p < static_cast<int32_t>(prompt_ids.size()); ++p) {
        if (prompt_ids[static_cast<size_t>(p)] == image_token_id) {
            pos_list.push_back(p);
        }
    }
    int total_vis = 0;
    for (const auto& img : images) total_vis += img.num_tokens();
    if (static_cast<int>(pos_list.size()) != total_vis) {
        throw std::runtime_error("prepare_slot_vision: image token count mismatch");
    }
    if (total_vis <= 0) return;

    int D = cfg.hidden_size;
    Q4_CUDA_CHECK(cudaMalloc(&sl.d_vis_embeds, (size_t)total_vis * D * sizeof(__nv_bfloat16)));
    Q4_CUDA_CHECK(cudaMalloc(&sl.d_vis_pos, (size_t)total_vis * sizeof(int32_t)));
    Q4_CUDA_CHECK(cudaMemcpyAsync(
        sl.d_vis_pos, pos_list.data(),
        (size_t)total_vis * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    int offset = 0;
    for (const auto& img : images) {
        vision.encode_image(
            img, sl.d_vis_embeds + (int64_t)offset * D, cublas, stream);
        offset += img.num_tokens();
    }
    sl.vis_count = total_vis;

    auto mrope = build_qwen4_mrope_positions(images, prompt_ids, image_token_id);
    if (mrope.prompt_len > 0) {
        Q4_CUDA_CHECK(cudaMalloc(&sl.d_mrope_pos, mrope.pos_thw.size() * sizeof(int32_t)));
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            sl.d_mrope_pos, mrope.pos_thw.data(),
            mrope.pos_thw.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        sl.mrope_prompt_len = mrope.prompt_len;
        sl.mrope_delta = mrope.mrope_delta;
    }
}

void Qwen4Model::set_slot_block_table(int slot_id, const int32_t* blocks, int num_blocks) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::SetBlockTable;
        cmd.slot_id = slot_id;
        cmd.n_toks = num_blocks;
        q4_bcast_cmd(tp_comm, cmd, blocks, num_blocks);
    }
    if (slot_id < 0 || slot_id >= max_slots) return;
    if (blocks && num_blocks > 0) {
        slot_block_table[slot_id].assign(blocks, blocks + num_blocks);
    } else {
        slot_block_table[slot_id].clear();
    }
}

void Qwen4Model::save_boundary_snapshot(int slot_id, int snap_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::SaveSnapshot;
        cmd.slot_id = slot_id;
        cmd.extra = snap_id;
        q4_bcast_cmd(tp_comm, cmd);
    }
    const bool fp8_kv = (kv_dtype == KvDtype::FP8);
    if (num_snapshots <= 0 || (fp8_kv ? kv_pool_k_fp8.empty() : kv_pool_k.empty())) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

    auto& sl = slots[slot_id];
    auto& sn = snapshots[snap_id];
    const auto& blk_tbl = slot_block_table[slot_id];
    const int n_lin = (int)sl.lin_conv_state.size();
    const int n_full = cfg.num_full_layers();

    int n_blocks = std::min(slot_prefilled_pos[slot_id] / kKvBlockSize, (int)blk_tbl.size());
    size_t blk_kv_elems = (size_t)kKvBlockSize * kv_heads_loc * cfg.head_dim;
    size_t blk_sc_elems = (size_t)kKvBlockSize * kv_heads_loc;
    size_t blk_kv_bytes = (fp8_kv ? sizeof(uint8_t) : sizeof(__nv_bfloat16)) * blk_kv_elems;
    size_t blk_sc_bytes = sizeof(float) * blk_sc_elems;
    size_t blk_idx_elems = (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * cfg.indexer_head_dim;
    size_t blk_idx_bytes = sizeof(__nv_bfloat16) * blk_idx_elems;

    const cudaMemcpyKind copy_kind = hicache_host_backed ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice;
    size_t saved_bytes = 0;

    for (int b = slot_saved_blocks[slot_id]; b < n_blocks; ++b) {
        int32_t phys = blk_tbl[b];
        if (phys < 0 || phys >= num_kv_blocks) continue;
        for (int fi = 0; fi < n_full; ++fi) {
            if (fp8_kv) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    kv_pool_k_fp8[fi] + (size_t)phys * blk_kv_elems,
                    sl.k_cache_fp8[fi] + (size_t)b * blk_kv_elems,
                    blk_kv_bytes, copy_kind, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    kv_pool_v_fp8[fi] + (size_t)phys * blk_kv_elems,
                    sl.v_cache_fp8[fi] + (size_t)b * blk_kv_elems,
                    blk_kv_bytes, copy_kind, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    kv_pool_k_scale[fi] + (size_t)phys * blk_sc_elems,
                    sl.k_scale[fi] + (size_t)b * blk_sc_elems,
                    blk_sc_bytes, copy_kind, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    kv_pool_v_scale[fi] + (size_t)phys * blk_sc_elems,
                    sl.v_scale[fi] + (size_t)b * blk_sc_elems,
                    blk_sc_bytes, copy_kind, stream));
                saved_bytes += 2u * blk_kv_bytes + 2u * blk_sc_bytes;
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    kv_pool_k[fi] + (size_t)phys * blk_kv_elems,
                    sl.k_cache[fi] + (size_t)b * blk_kv_elems,
                    blk_kv_bytes, copy_kind, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    kv_pool_v[fi] + (size_t)phys * blk_kv_elems,
                    sl.v_cache[fi] + (size_t)b * blk_kv_elems,
                    blk_kv_bytes, copy_kind, stream));
                saved_bytes += 2u * blk_kv_bytes;
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                kv_pool_idx_comp_k[fi] + (size_t)phys * blk_idx_elems,
                sl.idx_comp_k[fi] + (size_t)b * blk_idx_elems,
                blk_idx_bytes, copy_kind, stream));
            saved_bytes += blk_idx_bytes;
        }
    }
    slot_saved_blocks[slot_id] = n_blocks;
    sn.pos = n_blocks * kKvBlockSize;

    size_t conv_bytes = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim_loc;
    size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (int li = 0; li < n_lin; ++li) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(sn.lin_conv_state[li], sl.lin_conv_state[li], conv_bytes, copy_kind, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sn.lin_ssm_state[li], sl.lin_ssm_state[li], ssm_bytes, copy_kind, stream));
    }
    saved_bytes += (size_t)n_lin * (conv_bytes + ssm_bytes);
    size_t tail_bytes = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (int fi = 0; fi < n_full; ++fi) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(sn.idx_k_tail[fi], sl.idx_k_tail[fi], tail_bytes, copy_kind, stream));
    }
    saved_bytes += (size_t)n_full * tail_bytes;
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Q4_CUDA_CHECK(cudaMemcpyAsync(sn.ple_tok_hist, sl.ple_tok_hist, sizeof(int64_t) * (cfg.ngram_size - 1), copy_kind, stream));
    if (snap_id >= 0 && snap_id < (int)h_snap_ple_tok_hist.size() && slot_id >= 0 && slot_id < (int)h_ple_tok_hist.size()) {
        h_snap_ple_tok_hist[snap_id] = h_ple_tok_hist[slot_id];
    }
    if (spec_ngram && !df2.loaded &&
        snap_id >= 0 && snap_id < (int)h_snap_ngram_toks.size() &&
        slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        const auto& src_toks = ngram_drafters[static_cast<size_t>(slot_id)].tokens();
        const size_t n_keep = std::min(src_toks.size(), static_cast<size_t>(sn.pos));
        h_snap_ngram_toks[static_cast<size_t>(snap_id)].assign(src_toks.begin(), src_toks.begin() + n_keep);
    }
    const size_t ple_conv_bytes = sizeof(__nv_bfloat16) * ple_conv_state_len * cfg.hc_count * cfg.hidden_size;
    Q4_CUDA_CHECK(cudaMemcpyAsync(sn.ple_conv_state, sl.ple_conv_state, ple_conv_bytes, copy_kind, stream));
    saved_bytes += sizeof(int64_t) * (cfg.ngram_size - 1) + ple_conv_bytes;
    if (df2.loaded && tp_rank == 0 && slot_id < max_dspark_slots() && !sn.df2_k_cache.empty()) {
        size_t df2_elems = (size_t)df2.kv_cap * df2.num_kv_heads * df2.head_dim;
        size_t df2_bytes = sizeof(__nv_bfloat16) * df2_elems;
        for (int l = 0; l < df2.num_layers; ++l) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.df2_k_cache[l], df2.k_cache[l] + (size_t)slot_id * df2_elems,
                                          df2_bytes, copy_kind, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.df2_v_cache[l], df2.v_cache[l] + (size_t)slot_id * df2_elems,
                                          df2_bytes, copy_kind, stream));
        }
        saved_bytes += (size_t)df2.num_layers * 2u * df2_bytes;
        sn.df2_valid = true;
    } else {
        sn.df2_valid = false;
    }
    if (hicache_host_backed) {
        if (hicache_io_ev) Q4_CUDA_CHECK(cudaEventRecord(hicache_io_ev, stream));
        hicache_saves++;
        hicache_bytes_saved += saved_bytes;
    }
}

void Qwen4Model::restore_boundary_snapshot(int slot_id, int snap_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::RestoreSnapshot;
        cmd.slot_id = slot_id;
        cmd.extra = snap_id;
        q4_bcast_cmd(tp_comm, cmd);
    }
    const bool fp8_kv = (kv_dtype == KvDtype::FP8);
    if (num_snapshots <= 0 || (fp8_kv ? kv_pool_k_fp8.empty() : kv_pool_k.empty())) return;
    if (slot_id < 0 || slot_id >= max_slots || snap_id < 0 || snap_id >= num_snapshots) return;

    auto& sl = slots[slot_id];
    const auto& sn = snapshots[snap_id];
    const auto& blk_tbl = slot_block_table[slot_id];
    const int n_lin = (int)sl.lin_conv_state.size();
    const int n_full = cfg.num_full_layers();

    int n_blocks = std::min(sn.pos / kKvBlockSize, (int)blk_tbl.size());
    size_t blk_kv_elems = (size_t)kKvBlockSize * kv_heads_loc * cfg.head_dim;
    size_t blk_sc_elems = (size_t)kKvBlockSize * kv_heads_loc;
    size_t blk_kv_bytes = (fp8_kv ? sizeof(uint8_t) : sizeof(__nv_bfloat16)) * blk_kv_elems;
    size_t blk_sc_bytes = sizeof(float) * blk_sc_elems;
    size_t blk_idx_elems = (size_t)(kKvBlockSize / cfg.indexer_compress_ratio) * cfg.indexer_head_dim;
    size_t blk_idx_bytes = sizeof(__nv_bfloat16) * blk_idx_elems;
    const cudaMemcpyKind copy_kind = hicache_host_backed ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice;
    size_t restored_bytes = 0;

    for (int b = 0; b < n_blocks; ++b) {
        int32_t phys = blk_tbl[b];
        if (phys < 0 || phys >= num_kv_blocks) continue;
        for (int fi = 0; fi < n_full; ++fi) {
            if (fp8_kv) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    sl.k_cache_fp8[fi] + (size_t)b * blk_kv_elems,
                    kv_pool_k_fp8[fi] + (size_t)phys * blk_kv_elems,
                    blk_kv_bytes, copy_kind, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    sl.v_cache_fp8[fi] + (size_t)b * blk_kv_elems,
                    kv_pool_v_fp8[fi] + (size_t)phys * blk_kv_elems,
                    blk_kv_bytes, copy_kind, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    sl.k_scale[fi] + (size_t)b * blk_sc_elems,
                    kv_pool_k_scale[fi] + (size_t)phys * blk_sc_elems,
                    blk_sc_bytes, copy_kind, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    sl.v_scale[fi] + (size_t)b * blk_sc_elems,
                    kv_pool_v_scale[fi] + (size_t)phys * blk_sc_elems,
                    blk_sc_bytes, copy_kind, stream));
                restored_bytes += 2u * blk_kv_bytes + 2u * blk_sc_bytes;
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    sl.k_cache[fi] + (size_t)b * blk_kv_elems,
                    kv_pool_k[fi] + (size_t)phys * blk_kv_elems,
                    blk_kv_bytes, copy_kind, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    sl.v_cache[fi] + (size_t)b * blk_kv_elems,
                    kv_pool_v[fi] + (size_t)phys * blk_kv_elems,
                    blk_kv_bytes, copy_kind, stream));
                restored_bytes += 2u * blk_kv_bytes;
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                sl.idx_comp_k[fi] + (size_t)b * blk_idx_elems,
                kv_pool_idx_comp_k[fi] + (size_t)phys * blk_idx_elems,
                blk_idx_bytes, copy_kind, stream));
            restored_bytes += blk_idx_bytes;
        }
    }
    slot_prefilled_pos[slot_id] = n_blocks * kKvBlockSize;
    slot_saved_blocks[slot_id] = n_blocks;

    size_t conv_bytes = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim_loc;
    size_t ssm_bytes = sizeof(float) * lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    for (int li = 0; li < n_lin; ++li) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_conv_state[li], sn.lin_conv_state[li], conv_bytes, copy_kind, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_ssm_state[li], sn.lin_ssm_state[li], ssm_bytes, copy_kind, stream));
    }
    restored_bytes += (size_t)n_lin * (conv_bytes + ssm_bytes);
    size_t tail_bytes = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (int fi = 0; fi < n_full; ++fi) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.idx_k_tail[fi], sn.idx_k_tail[fi], tail_bytes, copy_kind, stream));
    }
    restored_bytes += (size_t)n_full * tail_bytes;
    int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist, sn.ple_tok_hist, sizeof(int64_t) * (cfg.ngram_size - 1), copy_kind, stream));
    if (snap_id >= 0 && snap_id < (int)h_snap_ple_tok_hist.size() && slot_id >= 0 && slot_id < (int)h_ple_tok_hist.size()) {
        h_ple_tok_hist[slot_id] = h_snap_ple_tok_hist[snap_id];
    }
    if (spec_ngram && !df2.loaded &&
        snap_id >= 0 && snap_id < (int)h_snap_ngram_toks.size() &&
        slot_id >= 0 && slot_id < (int)ngram_drafters.size()) {
        ngram_drafters[static_cast<size_t>(slot_id)].restore_history(h_snap_ngram_toks[static_cast<size_t>(snap_id)]);
    }
    const size_t ple_conv_bytes = sizeof(__nv_bfloat16) * ple_conv_state_len * cfg.hc_count * cfg.hidden_size;
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_conv_state, sn.ple_conv_state, ple_conv_bytes, copy_kind, stream));
    restored_bytes += sizeof(int64_t) * (cfg.ngram_size - 1) + ple_conv_bytes;
    if (df2.loaded && tp_rank == 0 && slot_id < max_dspark_slots() && sn.df2_valid && !sn.df2_k_cache.empty()) {
        size_t df2_elems = (size_t)df2.kv_cap * df2.num_kv_heads * df2.head_dim;
        size_t df2_bytes = sizeof(__nv_bfloat16) * df2_elems;
        for (int l = 0; l < df2.num_layers; ++l) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(df2.k_cache[l] + (size_t)slot_id * df2_elems, sn.df2_k_cache[l],
                                          df2_bytes, copy_kind, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(df2.v_cache[l] + (size_t)slot_id * df2_elems, sn.df2_v_cache[l],
                                          df2_bytes, copy_kind, stream));
        }
        restored_bytes += (size_t)df2.num_layers * 2u * df2_bytes;
    }
    if (hicache_host_backed) {
        if (hicache_io_ev) Q4_CUDA_CHECK(cudaEventRecord(hicache_io_ev, stream));
        hicache_restores++;
        hicache_bytes_restored += restored_bytes;
    }
}

bool Qwen4Model::export_prefix_to_ssd(
    int slot_id, const std::vector<int64_t>& tokens,
    int num_blocks, const std::vector<int32_t>& phys_blocks, int snap_id)
{
    (void)slot_id;
    const bool fp8_kv = (kv_dtype == KvDtype::FP8);
    if (!ssd_cache.enabled() || tp_size != 1 || num_snapshots <= 0 ||
        (fp8_kv ? kv_pool_k_fp8.empty() : kv_pool_k.empty())) {
        return false;
    }
    if (snap_id < 0 || snap_id >= num_snapshots) return false;

    const Qwen4CudaSsdLayout lay = build_ssd_layout();
    if (hicache_host_backed) {
        if (hicache_io_ev) Q4_CUDA_CHECK(cudaEventSynchronize(hicache_io_ev));
        else Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        SsdKvPayload payload;
        Qwen4CudaHostPoolView view = build_host_pool_view(snap_id);
        if (!qwen4_cuda_pack_ssd_payload_from_host(lay, view, tokens, num_blocks, num_kv_blocks, phys_blocks, payload)) {
            return false;
        }
        return ssd_cache.save(std::move(payload));
    }

    // Tier-1 VRAM-backed path: stage from GPU pool to host SsdKvPayload
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto& sn = snapshots[snap_id];
    const int max_blocks_per_seq = (max_seq_len + kKvBlockSize - 1) / kKvBlockSize;
    if (num_blocks <= 0 || num_blocks > max_blocks_per_seq ||
        (int)phys_blocks.size() < num_blocks || (int)tokens.size() < num_blocks * kKvBlockSize ||
        sn.pos != num_blocks * kKvBlockSize) {
        return false;
    }
    for (int b = 0; b < num_blocks; ++b) {
        if (phys_blocks[b] < 0 || phys_blocks[b] >= num_kv_blocks) return false;
    }
    const size_t g_bytes = lay.expected_global_bytes(num_blocks);
    const size_t l_bytes = lay.expected_local_bytes();
    if (g_bytes == 0 || l_bytes == 0) return false;

    SsdKvPayload payload;
    payload.hdr.num_blocks        = static_cast<uint32_t>(num_blocks);
    payload.hdr.num_global_visits = static_cast<uint32_t>(lay.n_full);
    payload.hdr.num_local_visits  = static_cast<uint32_t>(lay.n_lin);
    payload.hdr.kv_dim            = static_cast<uint32_t>(lay.kv_heads_loc * lay.head_dim);
    payload.hdr.num_kv_heads      = static_cast<uint32_t>(lay.kv_heads_loc);
    payload.hdr.hidden_size       = static_cast<uint32_t>(lay.hidden_size);
    payload.hdr.local_cap         = static_cast<uint32_t>(lay.indexer_compress_ratio);
    payload.hdr.flags             = lay.expected_flags();
    payload.tokens.assign(tokens.begin(), tokens.begin() + (size_t)num_blocks * kKvBlockSize);

    payload.global_kv_raw.resize(g_bytes);
    size_t g_off = 0;
    for (int fi = 0; fi < lay.n_full; ++fi) {
        for (int b = 0; b < num_blocks; ++b) {
            const size_t phys = static_cast<size_t>(phys_blocks[b]);
            if (fp8_kv) {
                Q4_CUDA_CHECK(cudaMemcpy(payload.global_kv_raw.data() + g_off,
                    reinterpret_cast<const uint8_t*>(kv_pool_k_fp8[fi]) + phys * lay.blk_kv_bytes,
                    lay.blk_kv_bytes, cudaMemcpyDeviceToHost));
                g_off += lay.blk_kv_bytes;
                Q4_CUDA_CHECK(cudaMemcpy(payload.global_kv_raw.data() + g_off,
                    reinterpret_cast<const uint8_t*>(kv_pool_v_fp8[fi]) + phys * lay.blk_kv_bytes,
                    lay.blk_kv_bytes, cudaMemcpyDeviceToHost));
                g_off += lay.blk_kv_bytes;
                Q4_CUDA_CHECK(cudaMemcpy(payload.global_kv_raw.data() + g_off,
                    reinterpret_cast<const uint8_t*>(kv_pool_k_scale[fi]) + phys * lay.blk_sc_bytes,
                    lay.blk_sc_bytes, cudaMemcpyDeviceToHost));
                g_off += lay.blk_sc_bytes;
                Q4_CUDA_CHECK(cudaMemcpy(payload.global_kv_raw.data() + g_off,
                    reinterpret_cast<const uint8_t*>(kv_pool_v_scale[fi]) + phys * lay.blk_sc_bytes,
                    lay.blk_sc_bytes, cudaMemcpyDeviceToHost));
                g_off += lay.blk_sc_bytes;
            } else {
                Q4_CUDA_CHECK(cudaMemcpy(payload.global_kv_raw.data() + g_off,
                    reinterpret_cast<const uint8_t*>(kv_pool_k[fi]) + phys * lay.blk_kv_bytes,
                    lay.blk_kv_bytes, cudaMemcpyDeviceToHost));
                g_off += lay.blk_kv_bytes;
                Q4_CUDA_CHECK(cudaMemcpy(payload.global_kv_raw.data() + g_off,
                    reinterpret_cast<const uint8_t*>(kv_pool_v[fi]) + phys * lay.blk_kv_bytes,
                    lay.blk_kv_bytes, cudaMemcpyDeviceToHost));
                g_off += lay.blk_kv_bytes;
            }
            Q4_CUDA_CHECK(cudaMemcpy(payload.global_kv_raw.data() + g_off,
                reinterpret_cast<const uint8_t*>(kv_pool_idx_comp_k[fi]) + phys * lay.blk_idx_bytes,
                lay.blk_idx_bytes, cudaMemcpyDeviceToHost));
            g_off += lay.blk_idx_bytes;
        }
    }

    payload.local_snap_raw.resize(l_bytes);
    size_t l_off = 0;
    const int32_t sn_pos = sn.pos;
    std::memcpy(payload.local_snap_raw.data() + l_off, &sn_pos, sizeof(int32_t));
    l_off += sizeof(int32_t);
    for (int li = 0; li < lay.n_lin; ++li) {
        Q4_CUDA_CHECK(cudaMemcpy(payload.local_snap_raw.data() + l_off, sn.lin_conv_state[li], lay.conv_bytes, cudaMemcpyDeviceToHost));
        l_off += lay.conv_bytes;
        Q4_CUDA_CHECK(cudaMemcpy(payload.local_snap_raw.data() + l_off, sn.lin_ssm_state[li], lay.ssm_bytes, cudaMemcpyDeviceToHost));
        l_off += lay.ssm_bytes;
    }
    for (int fi = 0; fi < lay.n_full; ++fi) {
        Q4_CUDA_CHECK(cudaMemcpy(payload.local_snap_raw.data() + l_off, sn.idx_k_tail[fi], lay.tail_bytes, cudaMemcpyDeviceToHost));
        l_off += lay.tail_bytes;
    }
    Q4_CUDA_CHECK(cudaMemcpy(payload.local_snap_raw.data() + l_off, sn.ple_tok_hist, lay.ple_tok_hist_bytes, cudaMemcpyDeviceToHost));
    l_off += lay.ple_tok_hist_bytes;
    Q4_CUDA_CHECK(cudaMemcpy(payload.local_snap_raw.data() + l_off, sn.ple_conv_state, lay.ple_conv_bytes, cudaMemcpyDeviceToHost));
    l_off += lay.ple_conv_bytes;

    return ssd_cache.save(std::move(payload));
}

bool Qwen4Model::import_prefix_from_ssd(
    const std::vector<int64_t>& prompt_tokens,
    RadixPrefixCache& pcache, PrefixMatch& out_match)
{
    const bool fp8_kv = (kv_dtype == KvDtype::FP8);
    if (!ssd_cache.enabled() || tp_size != 1 || num_snapshots <= 0 ||
        (fp8_kv ? kv_pool_k_fp8.empty() : kv_pool_k.empty())) {
        return false;
    }
    auto t0 = std::chrono::steady_clock::now();
    SsdKvPayload payload;
    if (!ssd_cache.load_longest_match(prompt_tokens, payload)) return false;

    const Qwen4CudaSsdLayout lay = build_ssd_layout();
    int num_blocks = 0;
    if (!qwen4_cuda_validate_ssd_payload(lay, payload, num_blocks)) return false;

    std::vector<int32_t> blocks;
    blocks.reserve(static_cast<size_t>(num_blocks));
    struct BlocksGuard {
        RadixPrefixCache& pc;
        std::vector<int32_t>& blks;
        ~BlocksGuard() {
            if (!blks.empty()) pc.release_slot_blocks(blks);
        }
    } blocks_guard{pcache, blocks};
    for (int b = 0; b < num_blocks; ++b) {
        int32_t blk = pcache.alloc_block();
        if (blk < 0) return false;
        blocks.push_back(blk);
    }
    int32_t sid = pcache.alloc_snapshot();
    if (sid < 0 || sid >= num_snapshots) {
        if (sid >= 0) pcache.recycle_unused_snapshot(sid);
        return false;
    }
    struct SnapGuard {
        RadixPrefixCache& pc;
        int32_t snap = -1;
        ~SnapGuard() {
            if (snap >= 0) pc.recycle_unused_snapshot(snap);
        }
    } snap_guard{pcache, sid};

    auto& sn = snapshots[sid];
    if (hicache_host_backed) {
        // Fence ALL pending D2H saves AND H2D restores on stream before mutating host buffers
        if (hicache_io_ev) Q4_CUDA_CHECK(cudaEventSynchronize(hicache_io_ev));
        else Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        Qwen4CudaHostPoolView dst = build_host_pool_view(sid);
        if (!qwen4_cuda_unpack_ssd_payload_to_host(lay, payload, blocks, num_kv_blocks, dst)) {
            return false;
        }
        sn.pos = dst.snap_pos;
        sn.df2_valid = false;
    } else {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        size_t g_off = 0;
        for (int fi = 0; fi < lay.n_full; ++fi) {
            for (int b = 0; b < num_blocks; ++b) {
                const size_t phys = static_cast<size_t>(blocks[b]);
                if (fp8_kv) {
                    Q4_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(kv_pool_k_fp8[fi]) + phys * lay.blk_kv_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes, cudaMemcpyHostToDevice));
                    g_off += lay.blk_kv_bytes;
                    Q4_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(kv_pool_v_fp8[fi]) + phys * lay.blk_kv_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes, cudaMemcpyHostToDevice));
                    g_off += lay.blk_kv_bytes;
                    Q4_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(kv_pool_k_scale[fi]) + phys * lay.blk_sc_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_sc_bytes, cudaMemcpyHostToDevice));
                    g_off += lay.blk_sc_bytes;
                    Q4_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(kv_pool_v_scale[fi]) + phys * lay.blk_sc_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_sc_bytes, cudaMemcpyHostToDevice));
                    g_off += lay.blk_sc_bytes;
                } else {
                    Q4_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(kv_pool_k[fi]) + phys * lay.blk_kv_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes, cudaMemcpyHostToDevice));
                    g_off += lay.blk_kv_bytes;
                    Q4_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(kv_pool_v[fi]) + phys * lay.blk_kv_bytes,
                        payload.global_kv_raw.data() + g_off, lay.blk_kv_bytes, cudaMemcpyHostToDevice));
                    g_off += lay.blk_kv_bytes;
                }
                Q4_CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(kv_pool_idx_comp_k[fi]) + phys * lay.blk_idx_bytes,
                    payload.global_kv_raw.data() + g_off, lay.blk_idx_bytes, cudaMemcpyHostToDevice));
                g_off += lay.blk_idx_bytes;
            }
        }
        sn.pos = num_blocks * kKvBlockSize;
        sn.df2_valid = false;
        size_t l_off = sizeof(int32_t);
        for (int li = 0; li < lay.n_lin; ++li) {
            Q4_CUDA_CHECK(cudaMemcpy(sn.lin_conv_state[li], payload.local_snap_raw.data() + l_off, lay.conv_bytes, cudaMemcpyHostToDevice));
            l_off += lay.conv_bytes;
            Q4_CUDA_CHECK(cudaMemcpy(sn.lin_ssm_state[li], payload.local_snap_raw.data() + l_off, lay.ssm_bytes, cudaMemcpyHostToDevice));
            l_off += lay.ssm_bytes;
        }
        for (int fi = 0; fi < lay.n_full; ++fi) {
            Q4_CUDA_CHECK(cudaMemcpy(sn.idx_k_tail[fi], payload.local_snap_raw.data() + l_off, lay.tail_bytes, cudaMemcpyHostToDevice));
            l_off += lay.tail_bytes;
        }
        Q4_CUDA_CHECK(cudaMemcpy(sn.ple_tok_hist, payload.local_snap_raw.data() + l_off, lay.ple_tok_hist_bytes, cudaMemcpyHostToDevice));
        l_off += lay.ple_tok_hist_bytes;
        Q4_CUDA_CHECK(cudaMemcpy(sn.ple_conv_state, payload.local_snap_raw.data() + l_off, lay.ple_conv_bytes, cudaMemcpyHostToDevice));
        l_off += lay.ple_conv_bytes;
    }

    // Restore host-side PLE token history mirror and N-gram suffix drafter history from SSD payload
    if (sid < (int)h_snap_ple_tok_hist.size()) {
        const size_t ple_hist_off = sizeof(int32_t)
            + (size_t)lay.n_lin * (lay.conv_bytes + lay.ssm_bytes)
            + (size_t)lay.n_full * lay.tail_bytes;
        if (ple_hist_off + sizeof(int64_t) * 2u <= payload.local_snap_raw.size()) {
            int64_t hist_tmp[2] = {cfg.eos_token_id, cfg.eos_token_id};
            std::memcpy(hist_tmp, payload.local_snap_raw.data() + ple_hist_off, sizeof(hist_tmp));
            h_snap_ple_tok_hist[sid] = {hist_tmp[0], hist_tmp[1]};
        }
    }
    if (spec_ngram && !df2.loaded && sid < (int)h_snap_ngram_toks.size()) {
        auto& dst_ng = h_snap_ngram_toks[static_cast<size_t>(sid)];
        dst_ng.resize(payload.tokens.size());
        for (size_t i = 0; i < payload.tokens.size(); ++i) {
            dst_ng[i] = static_cast<int32_t>(payload.tokens[i]);
        }
    }

    pcache.publish_prefix(payload.tokens, num_blocks, blocks, sid);
    snap_guard.snap = -1; // ownership transferred to RadixPrefixCache (or recycled internally)
    pcache.release_slot_blocks(blocks);
    blocks.clear(); // prevent double-release in blocks_guard
    out_match = pcache.acquire_prefix(prompt_tokens);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[warpgrid-ssd] Rehydrated %d cached prefix tokens (%d blocks, %s) from NVMe SSD in %.1f ms!\n",
            out_match.hit_tokens, num_blocks, fp8_kv ? "FP8" : "BF16", ms);
    return out_match.hit_tokens > 0;
}

void Qwen4Model::enable_imatrix_capture(bool enable) {
    capture_imatrix = enable;
    if (enable) {
        const size_t elems = static_cast<size_t>(cfg.num_hidden_layers) * static_cast<size_t>(cfg.hidden_size);
        const size_t bytes = elems * sizeof(double);
        if (!d_imatrix_moe) Q4_CUDA_CHECK(cudaMalloc(&d_imatrix_moe, bytes));
        if (!d_imatrix_attn) Q4_CUDA_CHECK(cudaMalloc(&d_imatrix_attn, bytes));
        Q4_CUDA_CHECK(cudaMemsetAsync(d_imatrix_moe, 0, bytes, stream));
        Q4_CUDA_CHECK(cudaMemsetAsync(d_imatrix_attn, 0, bytes, stream));
        imatrix_tokens = 0;
    }
}

void Qwen4Model::save_imatrix(const std::string& path) const {
    if (!d_imatrix_moe || !d_imatrix_attn) {
        throw std::runtime_error("Qwen4Model::save_imatrix: capture buffers not initialized");
    }
    if (imatrix_tokens <= 0) {
        throw std::runtime_error("Qwen4Model::save_imatrix: zero calibration tokens observed");
    }
    const uint32_t L = static_cast<uint32_t>(cfg.num_hidden_layers);
    const uint32_t D = static_cast<uint32_t>(cfg.hidden_size);
    const size_t elems = static_cast<size_t>(L) * static_cast<size_t>(D);
    std::vector<double> h_moe(elems), h_attn(elems);
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    Q4_CUDA_CHECK(cudaMemcpy(h_moe.data(), d_imatrix_moe, elems * sizeof(double), cudaMemcpyDeviceToHost));
    Q4_CUDA_CHECK(cudaMemcpy(h_attn.data(), d_imatrix_attn, elems * sizeof(double), cudaMemcpyDeviceToHost));
    const double inv_tok = 1.0 / static_cast<double>(imatrix_tokens);
    std::vector<float> f_moe(elems), f_attn(elems);
    double moe_max = 0.0, moe_sum = 0.0;
    for (size_t i = 0; i < elems; ++i) {
        double vm = h_moe[i] * inv_tok;
        double va = h_attn[i] * inv_tok;
        if (!std::isfinite(vm) || vm < 0.0 || !std::isfinite(va) || va < 0.0) {
            throw std::runtime_error("Qwen4Model::save_imatrix: non-finite or negative activation statistic encountered");
        }
        f_moe[i] = static_cast<float>(vm);
        f_attn[i] = static_cast<float>(va);
        if (!std::isfinite(f_moe[i]) || !std::isfinite(f_attn[i])) {
            throw std::runtime_error("Qwen4Model::save_imatrix: float32 overflow in activation statistic");
        }
        if (vm > moe_max) moe_max = vm;
        moe_sum += vm;
    }
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("Cannot open imatrix output: " + path);
    const char magic[4] = {'W', 'G', 'I', 'M'};
    const uint32_t hdr[3] = {1u, L, D};
    bool ok = (std::fwrite(magic, 1, 4, f) == 4) &&
              (std::fwrite(hdr, sizeof(uint32_t), 3, f) == 3) &&
              (std::fwrite(f_moe.data(), sizeof(float), elems, f) == elems) &&
              (std::fwrite(f_attn.data(), sizeof(float), elems, f) == elems);
    ok = (std::fclose(f) == 0) && ok;
    if (!ok) throw std::runtime_error("Failed writing WGIM imatrix file: " + path);
    const double moe_mean = moe_sum / static_cast<double>(std::max<size_t>(1, elems));
    fprintf(stderr, "[warpgrid-qwen4] SPEC-22 saved WGIM v1 imatrix to %s (L=%u, D=%u, tokens=%lld, moe_mean=%.4f, moe_max=%.2f, outlier_ratio=%.1fx)\n",
            path.c_str(), L, D, (long long)imatrix_tokens, moe_mean, moe_max,
            moe_mean > 0.0 ? (moe_max / moe_mean) : 0.0);
}

void Qwen4Model::reset_profile() {
    prof = StageProfile{};
    if (tiered_moe_q3) {
        moe_tier_pool.reset_telemetry();
    }
    if (head_screen_state.active) {
        const uint64_t vs = head_screen_state.stats.vocab_size;
        head_screen_state.stats = HeadScreenStats{};
        head_screen_state.stats.vocab_size = vs;
    }
}

void Qwen4Model::print_profile() {
    if (prof.steps <= 0) return;
    double inv = 1.0 / (double)prof.steps;
    double tot = (prof.hc_ms + prof.ple_ms + prof.lin_proj_ms + prof.deltanet_ms +
                  prof.full_proj_ms + prof.full_attn_ms + prof.moe_ms + prof.shared_ms + prof.head_ms) * inv;
    fprintf(stderr,
            "[profile-qwen4] steps=%d total=%.2f ms/step | HC=%.2f PLE=%.2f LinProj=%.2f DeltaNet=%.2f "
            "FullProj=%.2f FullAttn=%.2f MoE=%.2f Shared=%.2f LMHead=%.2f\n",
            prof.steps, tot,
            prof.hc_ms * inv, prof.ple_ms * inv, prof.lin_proj_ms * inv, prof.deltanet_ms * inv,
            prof.full_proj_ms * inv, prof.full_attn_ms * inv, prof.moe_ms * inv,
            prof.shared_ms * inv, prof.head_ms * inv);
    if (stream_experts && (xstream.primary.pool || xstream.q2.pool)) {
        uint64_t hits = 0, misses = 0, pf_hits = 0, pf_issued = 0;
        if (xstream.primary.pool) {
            const auto& s = xstream.primary.pool->stats();
            hits += s.hits; misses += s.misses; pf_hits += s.prefetch_hits; pf_issued += s.prefetch_issued;
        }
        if (xstream.q2.pool) {
            const auto& s = xstream.q2.pool->stats();
            hits += s.hits; misses += s.misses; pf_hits += s.prefetch_hits; pf_issued += s.prefetch_issued;
        }
        const uint64_t lookups = hits + misses;
        fprintf(stderr,
                "[profile-qwen4] stream: hit=%.1f%% (%llu/%llu) skipped_misses=%llu prefetch=%llu/%llu loads=%llu io=%.1f ms prefetch_io=%.1f ms "
                "ple_io=%.1f ms embed_io=%.1f ms read=%.2f GiB\n",
                lookups ? 100.0 * (double)hits / (double)lookups : 0.0,
                (unsigned long long)hits, (unsigned long long)lookups,
                (unsigned long long)xstream.skipped_misses,
                (unsigned long long)pf_hits, (unsigned long long)pf_issued,
                (unsigned long long)xstream.expert_loads, xstream.expert_io_ms, xstream.prefetch_io_ms,
                xstream.ple_io_ms, xstream.embed_io_ms, (double)xstream.bytes_read / (1ull << 30));
    }
    if (tiered_moe_q3) {
        const auto& mt = moe_tier_pool.telemetry();
        fprintf(stderr,
                "[profile-qwen4-moe] decode_steps=%lu prefill_waves=%lu vram_hits=%lu ram_hits=%lu cpu_miss=%lu zero_sync=%lu nvme_reads=%lu "
                "bypass=%lu soft_pin_layers=%d tc_exp=%lu simt_exp=%lu prefetch_useful_mb=%.2f prefetch_wasted_mb=%.2f throttles=%lu\n",
                (unsigned long)mt.decode_steps, (unsigned long)mt.prefill_waves,
                (unsigned long)mt.vram_hits, (unsigned long)mt.ram_hits, (unsigned long)mt.cpu_miss_experts,
                (unsigned long)mt.zero_sync_handoffs,
                (unsigned long)mt.nvme_reads,
                (unsigned long)mt.bypass_inserts, mt.soft_pin_layers,
                (unsigned long)mt.tc_experts_executed, (unsigned long)mt.simt_experts_executed,
                (double)mt.prefetch_useful_bytes / (1024.0 * 1024.0),
                (double)mt.prefetch_wasted_bytes / (1024.0 * 1024.0),
                (unsigned long)mt.governor_throttles);
    }
    if (head_screen_state.active) {
        const auto& hs = head_screen_state.stats;
        fprintf(stderr,
                "[profile-qwen4-head-screen] bits=%d calls=%lu early1=%lu refined=%lu fallbacks=%lu avg_surv=%.2f prune_pct=%.3f%% offload=%d\n",
                head_screen_state.bits,
                (unsigned long)hs.calls, (unsigned long)hs.early_exit_1,
                (unsigned long)hs.refined_multi, (unsigned long)hs.fallbacks,
                hs.avg_survivors(), hs.prune_pct(), head_screen_state.host_offload ? 1 : 0);
    }
}

void Qwen4Model::destroy_tiered_decode_graphs(TieredDecodeGraphs& tg) {
    for (auto& g : tg.pre_moe) {
        if (g) {
            cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    tg.pre_moe.clear();
    for (auto& g : tg.shared) {
        if (g) {
            cudaGraphExecDestroy(g);
            g = nullptr;
        }
    }
    tg.shared.clear();
    if (tg.coda) {
        cudaGraphExecDestroy(tg.coda);
        tg.coda = nullptr;
    }
    tg.handoff_captured = false;
    tg.ready = false;
}

void Qwen4Model::capture_tiered_decode_graphs(int slot_id) {
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];
    auto& tg = tiered_decode_graphs[slot_id];

    destroy_tiered_decode_graphs(tg);
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(aux_stream));

    tg.pre_moe.assign(cfg.num_hidden_layers, nullptr);
    tg.shared.assign(cfg.num_hidden_layers, nullptr);
    tg.coda = nullptr;

    auto run_hc_pre_t1 = [&](const Qwen4HCWeights& w, bool compute_inject, bool norm_ready) {
        if (!norm_ready) {
            launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, 1, hc_D, D, cfg.rms_norm_eps, stream);
        }
        const bool hc_unit_fp4 = (w.down_fp4.global_scale == 1.0f && w.up_fp4.global_scale == 1.0f &&
                                  !w.down_fp4.has_custom_gs && !w.up_fp4.has_custom_gs);
        if (w.down_fp4.fp4 && w.up_fp4.fp4 && (w.input_mix_weight_down == nullptr || w.down_fp4.has_custom_gs)) {
            if (cfg.hc_lowrank == 256) {
                launch_qwen4_hc_down_silu_inj_nvfp4(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    compute_inject ? w.block_inject_weight : nullptr,
                    d_hc_down, d_hc_inj, 1, hc, cfg.hc_lowrank, hc_D, stream,
                    w.down_fp4.global_scale);
                launch_qwen4_hc_up_mix_nvfp4(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, 1, hc, cfg.hc_lowrank, D, stream,
                    w.up_fp4.global_scale);
            } else {
                linear_proj(1, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
                launch_qwen4_hc_silu_scale(d_hc_down, cfg.hc_lowrank, 1.0f / (float)hc, stream);
                linear_proj(1, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, 1, hc, D, stream);
                if (compute_inject) {
                    gemm_bf16(1, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
                }
            }
        } else if (fast_fp8 && hc_unit_fp4 && w.down_fp4.fp4 && w.up_fp4.fp4 && cfg.hc_lowrank == 256) {
            launch_qwen4_hc_down_silu_inj_nvfp4(
                d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hc_down, d_hc_inj, 1, hc, cfg.hc_lowrank, hc_D, stream);
            launch_qwen4_hc_up_mix_nvfp4(
                d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                d_mixed, 1, hc, cfg.hc_lowrank, D, stream);
        } else if (!fast_fp8 && w.input_mix_weight_down != nullptr && w.input_mix_weight_up != nullptr &&
                   cfg.hc_lowrank == 256 && (hc_D % 8) == 0) {
            launch_qwen4_hc_down_silu_inj_bf16(
                d_hyper_norm, w.input_mix_weight_down,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hc_down, d_hc_inj, 1, hc, cfg.hc_lowrank, hc_D, stream);
            launch_qwen4_hc_up_mix_bf16(
                d_hyper_norm, d_hc_down, w.input_mix_weight_up,
                d_mixed, 1, hc, cfg.hc_lowrank, D, stream);
        } else {
            linear_proj(1, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
            launch_qwen4_hc_silu_scale(d_hc_down, cfg.hc_lowrank, 1.0f / (float)hc, stream);
            linear_proj(1, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
            launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, 1, hc, D, stream);
            if (compute_inject) {
                gemm_bf16(1, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
            }
        }
    };

    auto cap_graph = [&](cudaStream_t cap_s, cudaGraphExec_t& dst, auto&& fn) {
        cudaGraph_t graph = nullptr;
        Q4_CUDA_CHECK(cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeThreadLocal));
        try {
            fn();
        } catch (...) {
            cudaGraph_t discard = nullptr;
            (void)cudaStreamEndCapture(cap_s, &discard);
            if (discard) cudaGraphDestroy(discard);
            throw;
        }
        Q4_CUDA_CHECK(cudaStreamEndCapture(cap_s, &graph));
        cudaError_t inst_err = cudaGraphInstantiate(&dst, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
        Q4_CUDA_CHECK(inst_err);
    };

    try {
        const int max_groups_stride = max_seq_len / cfg.indexer_compress_ratio + 2;
        const bool use_sig = (cfg.output_gate_type == "sigmoid");
        // SPEC-20B: Cooperative HC fusion benefits >=64-SM GPUs (1-wave resident); on <=20-SM GPUs
        // (e.g. RTX 4050) separate high-occupancy kernels inside the CUDA graph are ~1.2 ms/tok faster.
        bool enable_hc_coop = (num_sms >= 64);
        if (const char* hc_env = std::getenv("WARPGRID_Q4_HC_COOP")) {
            enable_hc_coop = (std::atoi(hc_env) != 0);
        }
        const int hc_coop_blocks = (enable_hc_coop && hc == 4 && D == 2048 && cfg.hc_lowrank == 256)
            ? qwen4_hc_fused_t1_nvfp4_gs_coop_blocks(num_sms) : 0;
        auto can_hc_coop = [&](const Qwen4HCWeights& w) -> bool {
            return hc_coop_blocks > 0 && w.down_fp4.fp4 != nullptr && w.up_fp4.fp4 != nullptr &&
                   (w.input_mix_weight_down == nullptr || w.down_fp4.has_custom_gs);
        };
        const bool zero_sync_cap = tiered_moe_q3 && moe_tier_pool.zero_sync_handoff_active();
        const bool export_cpu_cap = zero_sync_cap && moe_tier_pool.hybrid_cpu_miss_active();
        bool any_quad_qkvi = false;
        bool any_shared_swiglu = false;

        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            const auto& lw = layers[l];

            // Capture pre_moe[l] on stream (any aux_stream fork joins back onto stream before EndCapture)
            cap_graph(stream, tg.pre_moe[l], [&]() {
                bool hc_norm_ready = false;
                bool attn_hc_done = false;
                if (l == 0) {
                    if (!nvme_embed_active) {
                        launch_qwen4_embed(embed_w, d_tokens, d_embed, 1, D, stream);
                    }
                    launch_qwen4_repeat_hc(d_embed, d_hyper, 1, hc, D, stream);
                } else if (!lw.ple.present && can_hc_coop(lw.attn_hc)) {
                    // SPEC-20B: Single cooperative kernel fuses [add_shared + inject + rmsnorm + down + silu + inj + up + mix]
                    launch_qwen4_hc_fused_t1_nvfp4_gs_coop(
                        d_hyper, d_hyper_norm,
                        d_sub_out, d_shared_out, d_shared_glogit,
                        lw.attn_hc.hc_norm,
                        lw.attn_hc.down_fp4.fp4, lw.attn_hc.down_fp4.sc, lw.attn_hc.down_fp4.global_scale,
                        lw.attn_hc.block_inject_weight,
                        lw.attn_hc.up_fp4.fp4, lw.attn_hc.up_fp4.sc, lw.attn_hc.up_fp4.global_scale,
                        d_hc_down, d_hc_inj, d_mixed,
                        hc_coop_blocks, cfg.rms_norm_eps, stream);
                    attn_hc_done = true;
                } else {
                    const __nv_bfloat16* next_norm_w = lw.ple.present ? nullptr : lw.attn_hc.hc_norm;
                    allreduce_hc_inject_rmsnorm(
                        d_sub_out, next_norm_w, next_norm_w ? d_hyper_norm : nullptr, 1,
                        nullptr, nullptr, d_shared_out, d_shared_glogit);
                    hc_norm_ready = (next_norm_w != nullptr);
                }

                if (lw.ple.present) {
                    if (!lw.ple.nvme_mode) {
                        launch_qwen4_ple_ngram_lookup(
                            d_tokens, 1, cfg.eos_token_id, sl.ple_tok_hist,
                            lw.ple.d_layer_multipliers, lw.ple.d_head_vocab_sizes, lw.ple.d_head_offsets,
                            lw.ple.d_shard_ptrs, lw.ple.rows_per_shard, lw.ple.ngram_weight_scale,
                            d_ple_emb, stream);
                    }
                    linear_proj(1, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
                    launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, 1, hc_D, D, cfg.rms_norm_eps, stream);
                    linear_proj(1, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
                    launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, 1, hc_D, D, cfg.rms_norm_eps, stream);
                    launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, 1, hc, D, stream);
                    launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, 1, hc_D, D, cfg.rms_norm_eps, stream);
                    qwen4_bf16_add_inplace_kernel<<<(hc_D + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, hc_D);
                    launch_qwen4_dilated_conv1d_silu_add(
                        d_ple_gv_norm, d_hyper, lw.ple.conv1d_w, sl.ple_conv_state, d_hyper,
                        1, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream, nullptr);
                    hc_norm_ready = false;
                }

                // Attention HC pre-mix
                if (!attn_hc_done) {
                    if (!hc_norm_ready && can_hc_coop(lw.attn_hc)) {
                        launch_qwen4_hc_fused_t1_nvfp4_gs_coop(
                            d_hyper, d_hyper_norm,
                            nullptr, nullptr, nullptr,
                            lw.attn_hc.hc_norm,
                            lw.attn_hc.down_fp4.fp4, lw.attn_hc.down_fp4.sc, lw.attn_hc.down_fp4.global_scale,
                            lw.attn_hc.block_inject_weight,
                            lw.attn_hc.up_fp4.fp4, lw.attn_hc.up_fp4.sc, lw.attn_hc.up_fp4.global_scale,
                            d_hc_down, d_hc_inj, d_mixed,
                            hc_coop_blocks, cfg.rms_norm_eps, stream);
                    } else {
                        run_hc_pre_t1(lw.attn_hc, /*compute_inject=*/true, hc_norm_ready);
                    }
                }

                // Linear Attention (Gated DeltaNet) or Full Attention (QSA)
                if (lw.is_linear) {
                    Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
                    if (lw.lin_in_proj_qkvz != nullptr || lw.lin_qkvz_fp4.fp4 != nullptr) {
                        linear_proj(1, lin_conv_dim + val_dim, D, d_mixed, lw.lin_in_proj_qkvz, lw.lin_qkvz_fp4, d_lin_qkvz);
                    } else {
                        linear_proj(1, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkvz);
                        linear_proj(1, val_dim,      D, d_mixed, lw.lin_in_proj_z,   lw.lin_z_fp4,   d_lin_qkvz + lin_conv_dim);
                    }
                    launch_qwen4_bf16_gemv(d_mixed, lw.lin_in_proj_ab, d_lin_ab, 2 * lin_vh_loc, D, aux_stream);
                    launch_qwen4_causal_conv1d_silu(
                        d_lin_qkvz, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], d_lin_qkv_conv,
                        1, lin_conv_dim, cfg.linear_conv_kernel_dim, stream);
                    Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
                    launch_qwen4_gated_delta_rule(
                        d_lin_qkv_conv, d_lin_ab, d_lin_ab + lin_vh_loc, lw.lin_A_log, lw.lin_dt_bias,
                        sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                        1, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream);
                    launch_qwen4_rmsnorm_gated(
                        d_lin_out, d_lin_qkvz + lin_conv_dim, lw.lin_norm_w, d_lin_out,
                        lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);
                    linear_proj(1, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
                } else {
                    __nv_bfloat16* p_q = d_attn_qproj;
                    __nv_bfloat16* p_k = d_attn_k;
                    __nv_bfloat16* p_v = d_attn_v;
                    __nv_bfloat16* p_idx = d_idx_qk;
                    if (lw.attn_qkvi_fp4.fp4 != nullptr && d_attn_qkvi != nullptr && (D & 31) == 0) {
                        // SPEC-20B: Single quad-gscale NVFP4 GEMV computes Q+K+V+IdxQK reading d_mixed once!
                        launch_qwen4_nvfp4_gs_gemv_quad_t1(
                            d_mixed, lw.attn_qkvi_fp4.fp4, lw.attn_qkvi_fp4.sc,
                            lw.attn_qkvi_qs, d_attn_qkvi,
                            q_dim * 2 + 2 * kv_dim + idx_qk_dim, D, stream);
                        p_q   = d_attn_qkvi;
                        p_k   = d_attn_qkvi + q_dim * 2;
                        p_v   = p_k + kv_dim;
                        p_idx = p_v + kv_dim;
                        any_quad_qkvi = true;
                    } else {
                        Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
                        Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
                        linear_proj(1, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
                        if (lw.attn_kv_fp4.fp4 != nullptr && d_attn_kv != nullptr) {
                            linear_proj_on_stream(1, 2 * kv_dim, D, d_mixed, nullptr, lw.attn_kv_fp4, d_attn_kv, aux_stream);
                            p_k = d_attn_kv;
                            p_v = d_attn_kv + kv_dim;
                        } else {
                            linear_proj_on_stream(1, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k, aux_stream);
                            linear_proj_on_stream(1, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v, aux_stream);
                        }
                        linear_proj_on_stream(1, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk, aux_stream);
                        Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
                        Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
                    }

                    Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
                    if (kv_dtype == KvDtype::FP8) {
                        launch_qwen4_attn_qk_prep_decode_fp8_dpos(
                            p_q, p_k, p_v, lw.attn_q_norm, lw.attn_k_norm,
                            d_attn_q, d_attn_gate,
                            sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                            sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                            d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                            cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
                    } else {
                        launch_qwen4_attn_qk_prep_decode_dpos(
                            p_q, p_k, p_v, lw.attn_q_norm, lw.attn_k_norm,
                            d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                            d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                            cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
                    }
                    launch_qwen4_qsa_prep_and_compress_dpos(
                        p_idx, lw.idx_q_norm, lw.idx_k_norm,
                        d_idx_q, sl.idx_k_tail[lw.full_idx], sl.idx_comp_k[lw.full_idx],
                        1, d_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                        cfg.indexer_compress_ratio, cfg.indexer_budget, cfg.rope_theta, cfg.rms_norm_eps, aux_stream);
                    Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
                    Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));

                    if (kv_dtype == KvDtype::FP8) {
                        launch_qwen4_sparse_attn_fp8_dpos(
                            d_attn_q, d_attn_gate,
                            sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                            sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                            d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel,
                            d_attn_part_o, d_attn_part_ml, d_attn_out,
                            1, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                            cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                            stream);
                    } else {
                        launch_qwen4_sparse_attn_dpos(
                            d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                            d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel,
                            d_attn_part_o, d_attn_part_ml, d_attn_out,
                            1, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                            cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                            stream);
                    }
                    linear_proj(1, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
                }

                // MLP HC inject + RMSNorm + pre-mix
                if (can_hc_coop(lw.mlp_hc)) {
                    launch_qwen4_hc_fused_t1_nvfp4_gs_coop(
                        d_hyper, d_hyper_norm,
                        d_sub_out, nullptr, nullptr,
                        lw.mlp_hc.hc_norm,
                        lw.mlp_hc.down_fp4.fp4, lw.mlp_hc.down_fp4.sc, lw.mlp_hc.down_fp4.global_scale,
                        lw.mlp_hc.block_inject_weight,
                        lw.mlp_hc.up_fp4.fp4, lw.mlp_hc.up_fp4.sc, lw.mlp_hc.up_fp4.global_scale,
                        d_hc_down, d_hc_inj, d_mixed,
                        hc_coop_blocks, cfg.rms_norm_eps, stream);
                } else {
                    launch_qwen4_hc_inject_rmsnorm(
                        d_hyper, d_sub_out, d_hc_inj, lw.mlp_hc.hc_norm,
                        d_hyper_norm, 1, hc, D, cfg.rms_norm_eps, stream);
                    run_hc_pre_t1(lw.mlp_hc, /*compute_inject=*/true, /*norm_ready=*/true);
                }

                // MoE Router (graph-friendly BF16 GEMV + fused router top-K & zero-sync mapped pinned handoff)
                launch_qwen4_bf16_gemv(d_mixed, lw.moe_gate, d_router_logits, E, D, stream);
                if (zero_sync_cap) {
                    launch_qwen4_moe_router_t1_handoff(
                        d_router_logits, d_topk_ids, d_topk_weights,
                        export_cpu_cap ? d_mixed : nullptr,
                        moe_tier_pool.d_handoff_hdr(),
                        export_cpu_cap ? moe_tier_pool.d_handoff_x() : nullptr,
                        moe_tier_pool.d_handoff_gpu_seq(),
                        E, K, D, cfg.norm_topk_prob, export_cpu_cap, stream);
                } else {
                    launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, 1, E, K, cfg.norm_topk_prob, stream);
                }
            });

            // Capture shared[l] on aux_stream (overlapped with dynamic 3-tier MoE on stream)
            cap_graph(aux_stream, tg.shared[l], [&]() {
                if (lw.shared_gate_up_fp4.fp4 != nullptr &&
                    (lw.shared_gate_up_proj == nullptr || lw.shared_gate_up_fp4.has_custom_gs) &&
                    (D & 31) == 0) {
                    const float g_gs = lw.shared_gate_up_fp4.global_scale;
                    const float u_gs = (lw.shared_gate_up_fp4.split_row > 0) ? lw.shared_gate_up_fp4.global_scale_2 : g_gs;
                    launch_qwen4_nvfp4_gate_up_swiglu_t1(
                        d_mixed, lw.shared_gate_up_fp4.fp4, lw.shared_gate_up_fp4.sc,
                        g_gs, u_gs, d_shared_gate, sh_inter, D, aux_stream);
                    any_shared_swiglu = true;
                } else if (lw.shared_gate_up_proj != nullptr || lw.shared_gate_up_fp4.fp4 != nullptr) {
                    linear_proj_on_stream(1, 2 * sh_inter, D, d_mixed, lw.shared_gate_up_proj, lw.shared_gate_up_fp4, d_shared_gate_up, aux_stream);
                    launch_qwen4_swiglu_stacked(d_shared_gate_up, d_shared_gate, 1, sh_inter, aux_stream);
                } else {
                    linear_proj_on_stream(1, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate, aux_stream);
                    linear_proj_on_stream(1, sh_inter, D, d_mixed, lw.shared_up_proj,   lw.shared_up_fp4,   d_shared_up,   aux_stream);
                    launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, sh_inter, aux_stream);
                }
                launch_qwen4_bf16_gemv(d_mixed, lw.shared_expert_gate, d_shared_glogit, 1, D, aux_stream);
                linear_proj_on_stream(1, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out, aux_stream);
            });
        }

        // Capture coda on stream: final layer post-MoE + inject + final_hc -> d_mixed [1, D]
        cap_graph(stream, tg.coda, [&]() {
            if (can_hc_coop(final_hc)) {
                launch_qwen4_hc_fused_t1_nvfp4_gs_coop(
                    d_hyper, d_hyper_norm,
                    d_sub_out, d_shared_out, d_shared_glogit,
                    final_hc.hc_norm,
                    final_hc.down_fp4.fp4, final_hc.down_fp4.sc, final_hc.down_fp4.global_scale,
                    nullptr,
                    final_hc.up_fp4.fp4, final_hc.up_fp4.sc, final_hc.up_fp4.global_scale,
                    d_hc_down, d_hc_inj, d_mixed,
                    hc_coop_blocks, cfg.rms_norm_eps, stream);
            } else {
                allreduce_hc_inject_rmsnorm(
                    d_sub_out, final_hc.hc_norm, d_hyper_norm, 1,
                    nullptr, nullptr, d_shared_out, d_shared_glogit);
                run_hc_pre_t1(final_hc, /*compute_inject=*/false, /*norm_ready=*/true);
            }
        });

        tg.handoff_captured = zero_sync_cap;
        tg.ready = true;
        fprintf(stderr,
                "[warpgrid-qwen4] SPEC-18A+20B tiered dense CUDA sub-graphs captured for slot %d "
                "(%d pre_moe + %d shared + coda; zero_sync=%d hc_coop=%d quad_qkvi=%d sh_swiglu=%d)\n",
                slot_id, cfg.num_hidden_layers, cfg.num_hidden_layers,
                zero_sync_cap ? 1 : 0, hc_coop_blocks, any_quad_qkvi ? 1 : 0, any_shared_swiglu ? 1 : 0);
    } catch (...) {
        destroy_tiered_decode_graphs(tg);
        throw;
    }
}

void Qwen4Model::forward_hidden_tiered_t1_graphed(int32_t tok, int start_pos, int slot_id) {
    auto& tg = tiered_decode_graphs[slot_id];
    if (!tg.ready) {
        capture_tiered_decode_graphs(slot_id);
    }

    // Step 0: Upload dynamic per-token inputs (d_pos, optional d_tokens, optional Host-mmap/NVMe embed)
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (!nvme_embed_active || !nvme_ple_active) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, &tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }
    if (nvme_embed_active) {
        run_embed_lookup(&tok, 1);
    }

    // Per-layer replay: pre_moe[l] -> fork shared[l] on aux_stream || 3-tier MoE on stream -> join
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];
        if (lw.ple.present && lw.ple.nvme_mode) {
            run_ple_ngram_lookup_single(lw.ple, &tok, 1, slot_id);
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(tg.pre_moe[l], stream));
        Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
        Q4_CUDA_CHECK(cudaGraphLaunch(tg.shared[l], aux_stream));
        Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
        run_moe_layer(l, 1, stream, tg.handoff_captured);
        Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
    }

    // Final post-MoE + final_hc -> d_mixed [1, D]
    Q4_CUDA_CHECK(cudaGraphLaunch(tg.coda, stream));
    if (slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
        slot_prefilled_pos[slot_id] = start_pos + 1;
    }
}

void Qwen4Model::forward_hidden(const int32_t* h_tokens, int T, int start_pos, int slot_id, bool save_verify_snaps) {
    if (stream_experts && T > max_batch_tokens) {
        throw std::runtime_error("Qwen4: chunk longer than max_batch_tokens while experts stream from storage");
    }
    ngram_observe(slot_id, start_pos, h_tokens, T);
    if (T == 1 && tiered_moe_q3 && use_tiered_graphs && !user_no_graph &&
        !profile_stages && !capture_imatrix && !save_verify_snaps && tp_size == 1 &&
        !loop_host.active() && !df2.loaded && aux_stream != nullptr &&
        cfg.num_hidden_layers > 0 && (cfg.hidden_size % 8) == 0 && (sh_inter_loc % 8) == 0 &&
        slot_id >= 0 && slot_id < (int)tiered_decode_graphs.size()) {
        if (!tiered_decode_graphs[slot_id].ready) {
            try {
                capture_tiered_decode_graphs(slot_id);
            } catch (const std::exception& e) {
                fprintf(stderr, "[warpgrid-qwen4] warn: SPEC-18A tiered sub-graph capture failed (%s); falling back to eager decode\n", e.what());
                use_tiered_graphs = false;
            }
        }
        if (use_tiered_graphs && tiered_decode_graphs[slot_id].ready) {
            forward_hidden_tiered_t1_graphed(h_tokens[0], start_pos, slot_id);
            return;
        }
    }
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * T, cudaMemcpyHostToDevice, stream));
    if (stream_experts) {
        stream_embed(h_tokens, T);
    } else {
        run_embed_lookup(h_tokens, T);
    }
    if (sl.vis_count > 0 && sl.d_vis_embeds && sl.d_vis_pos) {
        launch_vision_scatter_embeds(d_embed, sl.d_vis_embeds, sl.d_vis_pos, sl.vis_count, start_pos, T, D, stream);
    }
    launch_qwen4_repeat_hc(d_embed, d_hyper, T, hc, D, stream);

    auto sync_mark = [&](double& accum, cudaEvent_t ev0, cudaEvent_t ev1) {
        if (!profile_stages) return;
        cudaEventRecord(ev1, stream);
        cudaEventSynchronize(ev1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, ev0, ev1);
        accum += ms;
    };
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (profile_stages) {
        cudaEventCreate(&ev0);
        cudaEventCreate(&ev1);
        prof.steps++;
    }
    auto mark_start = [&]() {
        if (profile_stages) cudaEventRecord(ev0, stream);
    };

    // Repurpose d_hyper_norm [T, hc*D] BF16 (67 MB at T=4096) to hold compressed MXFP8 x_norm (33.5 MB + 1 MB scales)
    // when fuse_hc_mxfp8 is active, eliminating 67 MB BF16 writes + halving x_norm reads in hc_up_mix_nvfp4_tc!
    const int T_pad16 = ((T + 15) / 16) * 16;
    uint8_t* const d_hc_x8  = reinterpret_cast<uint8_t*>(d_hyper_norm);
    uint8_t* const d_hc_sc8 = d_hc_x8 + (((size_t)T_pad16 * hc_D + 255) & ~size_t(255));

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject, bool norm_ready = false, bool mxfp8_ready = false,
                          bool quant_mixed_mxfp8 = false) {
        mark_start();
        if (!norm_ready) {
            launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
        }
        const bool hc_custom = (w.down_fp4.prequant || w.down_fp4.has_custom_gs || w.down_fp4.global_scale != 1.0f ||
                                w.up_fp4.prequant   || w.up_fp4.has_custom_gs   || w.up_fp4.global_scale != 1.0f);
        const bool hc_unit_fp4 = !hc_custom;
        const float hc_down_scale = (w.down_fp4.prequant || w.down_fp4.has_custom_gs || w.down_fp4.global_scale != 1.0f)
            ? w.down_fp4.global_scale : (1.0f / 128.0f);
        const float hc_up_scale = (w.up_fp4.prequant || w.up_fp4.has_custom_gs || w.up_fp4.global_scale != 1.0f)
            ? w.up_fp4.global_scale : (1.0f / 128.0f);
        if (w.down_fp4.fp4 && w.up_fp4.fp4 && hc_custom) {
            if (T <= 32 && cfg.hc_lowrank == 256) {
                launch_qwen4_hc_down_silu_inj_nvfp4(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    compute_inject ? w.block_inject_weight : nullptr,
                    d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream,
                    hc_down_scale);
                launch_qwen4_hc_up_mix_nvfp4(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, T, hc, cfg.hc_lowrank, D, stream,
                    hc_up_scale);
            } else {
                linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
                launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
                if (compute_inject) {
                    gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
                }
            }
        } else if (fast_fp8 && hc_unit_fp4 && w.down_fp4.fp4 && w.up_fp4.fp4 && cfg.hc_lowrank == 256 && T <= (num_sms >= 128 ? 64 : 32)) {
            if (has_blackwell_tc && T >= 8 && hc == 4 && hc_D == 8192) {
                launch_qwen4_hc_down_silu_w4a4_tc(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    d_hc_down, T, hc, cfg.hc_lowrank, hc_D, stream);
                if (compute_inject) {
                    gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
                }
            } else {
                launch_qwen4_hc_down_silu_inj_nvfp4(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    compute_inject ? w.block_inject_weight : nullptr,
                    d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream, hc_down_scale);
            }
            if (has_blackwell_tc && hc_unit_fp4 && T >= 8 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_nvfp4_tc(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, T, hc, cfg.hc_lowrank, D, stream);
            } else {
                launch_qwen4_hc_up_mix_nvfp4(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, T, hc, cfg.hc_lowrank, D, stream, hc_up_scale);
            }
        } else if (!fast_fp8 && w.input_mix_weight_down != nullptr && w.input_mix_weight_up != nullptr && cfg.hc_lowrank == 256 && T <= 8 && (hc_D % 8) == 0) {
            launch_qwen4_hc_down_silu_inj_bf16(
                d_hyper_norm, w.input_mix_weight_down,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream);
            launch_qwen4_hc_up_mix_bf16(
                d_hyper_norm, d_hc_down, w.input_mix_weight_up,
                d_mixed, T, hc, cfg.hc_lowrank, D, stream);
        } else if (compute_inject && w.down_inj_weight && T >= 32) {
            // Single GEMM for [down(256); block_inject(4)] — avoids reading 67 MB d_hyper_norm twice!
            int down_inj_stride = cfg.hc_lowrank + hc;
            if (fast_fp8 && has_blackwell_tc && w.down_inj_mxfp8.fp8 && T >= 64) {
                gemm_mxfp8(T, w.down_inj_mxfp8, d_hyper_norm, d_hc_up, mxfp8_ready,
                           mxfp8_ready ? d_hc_x8 : nullptr, mxfp8_ready ? d_hc_sc8 : nullptr);
                down_inj_stride = w.down_inj_mxfp8.N_pad;
            } else {
                gemm_bf16(T, cfg.hc_lowrank + hc, hc_D, d_hyper_norm, w.down_inj_weight, d_hc_up);
            }
            launch_qwen4_hc_silu_scale_split_inj(
                d_hc_up, d_hc_down, d_hc_inj, T, cfg.hc_lowrank, hc, 1.0f / (float)hc, stream, down_inj_stride);
            if (fast_fp8 && has_blackwell_tc && w.up_fp4.fp4 && cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_nvfp4_tc(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_mixed, T, hc, cfg.hc_lowrank, D, stream,
                    quant_mixed_mxfp8 ? d_mxfp8_x : nullptr,
                    quant_mixed_mxfp8 ? d_mxfp8_sc : nullptr,
                    mxfp8_ready ? d_hc_x8 : nullptr,
                    mxfp8_ready ? d_hc_sc8 : nullptr);
            } else if (cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_tc(d_hyper_norm, d_hc_down, w.input_mix_weight_up, d_mixed, T, hc, cfg.hc_lowrank, D, stream);
            } else {
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            }
        } else {
            linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
            launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
            if (fast_fp8 && has_blackwell_tc && w.up_fp4.global_scale == 1.0f && w.up_fp4.fp4 && T >= 32 && cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_nvfp4_tc(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_mixed, T, hc, cfg.hc_lowrank, D, stream,
                    quant_mixed_mxfp8 ? d_mxfp8_x : nullptr,
                    quant_mixed_mxfp8 ? d_mxfp8_sc : nullptr,
                    mxfp8_ready ? d_hc_x8 : nullptr,
                    mxfp8_ready ? d_hc_sc8 : nullptr);
            } else if (w.input_mix_weight_up != nullptr && T >= 32 && cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_tc(d_hyper_norm, d_hc_down, w.input_mix_weight_up, d_mixed, T, hc, cfg.hc_lowrank, D, stream);
            } else {
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            }
            if (compute_inject) {
                gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
            }
        }
        sync_mark(prof.hc_ms, ev0, ev1);
    };

    const bool fuse_hc_mxfp8 = (fast_fp8 && has_blackwell_tc && T >= (num_sms >= 128 ? 128 : 64) && D == 2048);
    bool hc_norm_ready = false;
    bool hc_mxfp8_ready = false;
    auto run_layer_range = [&](int start_l, int end_l, bool allow_exit_norm_fusion) {
    for (int l = start_l; l < end_l; ++l) {
        const auto& lw = layers[l];

        // 1. Optional PLE N-gram injection (layer 1)
        if (lw.ple.present) {
            hc_norm_ready = false;
            hc_mxfp8_ready = false;
            mark_start();
            if (stream_experts) {
                stream_ple(lw.ple, slot_id, h_tokens, T);
            } else {
                run_ple_ngram_lookup_single(lw.ple, h_tokens, T, slot_id);
            }
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            // d_hyper += d_ple_gv + dilated_conv1d_silu(d_ple_gv_norm)
            int n_hc = T * hc_D;
            qwen4_bf16_add_inplace_kernel<<<(n_hc + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, n_hc);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, d_hyper, lw.ple.conv1d_w, sl.ple_conv_state, d_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream,
                save_verify_snaps ? sl.verify_ple_conv_snaps : nullptr);
            sync_mark(prof.ple_ms, ev0, ev1);
        }

        // Optional per-layer CUDA Graph for dense linear-attention pre-MoE block (R27, stream_experts T=1 slot 0)
        const bool use_stream_lin_graph = (stream_experts && !user_no_graph && T == 1 && tp_size == 1 && slot_id == 0 &&
                                           !profile_stages && !save_verify_snaps && !df2.loaded &&
                                           l > 0 && lw.is_linear && !lw.ple.present && hc_norm_ready);
        bool capturing_lin_graph = false;
        if (use_stream_lin_graph) {
            if (stream_lin_pre_graphs.size() < (size_t)cfg.num_hidden_layers) {
                stream_lin_pre_graphs.assign(cfg.num_hidden_layers, nullptr);
            }
            if (stream_lin_pre_graphs[l] != nullptr) {
                Q4_CUDA_CHECK(cudaGraphLaunch(stream_lin_pre_graphs[l], stream));
                hc_norm_ready = false;
                hc_mxfp8_ready = false;
            } else {
                Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                capturing_lin_graph = true;
            }
        }
        bool mlp_mixed_mxfp8 = false;
        if (!use_stream_lin_graph || capturing_lin_graph) {
        // 2. Attention Hyper-Connection pre-mix (+ fused d_mixed MXFP8 quant for LinProj/FullProj!)
        bool attn_mixed_mxfp8 = fuse_hc_mxfp8 && (lw.attn_hc.up_fp4.fp4 != nullptr) && (cfg.hc_lowrank == 256) && (hc == 4);
        run_hc_pre(lw.attn_hc, true, hc_norm_ready, hc_mxfp8_ready, attn_mixed_mxfp8);
        if (capture_imatrix && d_imatrix_attn) {
            launch_qwen4_imatrix_accum_bf16(d_mixed, d_imatrix_attn + static_cast<size_t>(l) * D, T, D, stream);
            if (l == 0) imatrix_tokens += T;
        }
        hc_norm_ready = false;
        hc_mxfp8_ready = false;
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(dst, d_mixed, sizeof(__nv_bfloat16) * (size_t)T * D,
                                                  cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        // 3. Linear Attention (Gated DeltaNet) or Full Attention (QSA)
        if (lw.is_linear) {
            mark_start();
            const bool use_ssm_replay = (save_verify_snaps && !sl.verify_dn_qkv.empty() && T <= 8);
            __nv_bfloat16* conv_dst = use_ssm_replay ? sl.verify_dn_qkv[lw.linear_idx] : d_lin_qkv_conv;
            __nv_bfloat16* ab_dst   = use_ssm_replay ? sl.verify_dn_ab[lw.linear_idx]  : d_lin_ab;
            __nv_bfloat16* p_qkv = d_lin_qkv;
            __nv_bfloat16* p_z   = d_lin_z;
            __nv_bfloat16* p_a   = d_lin_a;
            __nv_bfloat16* p_b   = d_lin_b;
            int qkv_stride = 0;
            int z_stride   = 0;
            int ab_stride  = 0;
            const bool has_qkvz_stacked = (lw.lin_in_proj_qkvz != nullptr || lw.lin_qkvz_fp4.fp4 != nullptr);
            if (use_ssm_replay) {
                if (has_qkvz_stacked) {
                    linear_proj(T, lin_conv_dim + val_dim, D, d_mixed, lw.lin_in_proj_qkvz, lw.lin_qkvz_fp4, d_lin_qkvz);
                    p_qkv = d_lin_qkvz;
                    p_z   = d_lin_qkvz + lin_conv_dim;
                    qkv_stride = lin_conv_dim + val_dim;
                    z_stride   = lin_conv_dim + val_dim;
                } else {
                    linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv, &lw.lin_qkv_mxfp8, attn_mixed_mxfp8);
                    linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z, &lw.lin_z_mxfp8, true);
                }
                if (T >= 2 && T <= 8 && (2 * lin_vh_loc) <= 256 && (D % 8) == 0) {
                    launch_qwen4_bf16_gemm_small_mn(d_mixed, lw.lin_in_proj_ab, ab_dst, T, 2 * lin_vh_loc, D, stream);
                } else {
                    gemm_bf16(T, 2 * lin_vh_loc, D, d_mixed, lw.lin_in_proj_ab, ab_dst);
                }
                p_a = ab_dst;
                p_b = ab_dst + lin_vh_loc;
                ab_stride = 2 * lin_vh_loc;
            } else if (T == 1 && has_qkvz_stacked) {
                linear_proj(1, lin_conv_dim + val_dim, D, d_mixed, lw.lin_in_proj_qkvz, lw.lin_qkvz_fp4, d_lin_qkvz);
                gemm_bf16(1, 2 * lin_vh_loc, D, d_mixed, lw.lin_in_proj_ab, d_lin_ab);
                p_qkv = d_lin_qkvz;
                p_z   = d_lin_qkvz + lin_conv_dim;
                p_a   = d_lin_ab;
                p_b   = d_lin_ab + lin_vh_loc;
            } else if ((T <= 8 || stream_experts) && has_qkvz_stacked) {
                linear_proj(T, lin_conv_dim + val_dim, D, d_mixed, lw.lin_in_proj_qkvz, lw.lin_qkvz_fp4, d_lin_qkvz);
                gemm_bf16(T, 2 * lin_vh_loc, D, d_mixed, lw.lin_in_proj_ab, d_lin_ab);
                launch_qwen4_split_2d_bf16(d_lin_qkvz, d_lin_qkv, d_lin_z, T, lin_conv_dim, val_dim, stream);
                launch_qwen4_split_2d_bf16(d_lin_ab, d_lin_a, d_lin_b, T, lin_vh_loc, lin_vh_loc, stream);
            } else {
                const bool fused_lin_fp4 = (T == 1 &&
                    lw.lin_qkv_fp4.fp4 && (lw.lin_qkv_fp4.prequant || lw.lin_qkv_fp4.global_scale != 1.0f) &&
                    lw.lin_z_fp4.fp4   && (lw.lin_z_fp4.prequant   || lw.lin_z_fp4.global_scale != 1.0f));
                if (fused_lin_fp4) {
                    const Qwen4Nvfp4MatDesc mats[2] = {
                        {lw.lin_qkv_fp4.fp4, lw.lin_qkv_fp4.sc, lw.lin_qkv_fp4.global_scale, d_lin_qkv, lin_conv_dim},
                        {lw.lin_z_fp4.fp4,   lw.lin_z_fp4.sc,   lw.lin_z_fp4.global_scale,   d_lin_z,   val_dim},
                    };
                    launch_qwen4_nvfp4_w4a16_scaled_multi_t1(d_mixed, mats, 2, D, stream);
                    gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
                    gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, d_lin_b);
                } else {
                    linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv, &lw.lin_qkv_mxfp8, attn_mixed_mxfp8);
                    linear_proj(T, val_dim, D, d_mixed, lw.lin_in_proj_z, lw.lin_z_fp4, d_lin_z, &lw.lin_z_mxfp8, true);
                    gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_a, d_lin_a);
                    gemm_bf16(T, lin_vh_loc, D, d_mixed, lw.lin_in_proj_b, d_lin_b);
                }
            }
            sync_mark(prof.lin_proj_ms, ev0, ev1);

            mark_start();
            launch_qwen4_causal_conv1d_silu(
                p_qkv, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], conv_dst,
                T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream,
                save_verify_snaps ? sl.verify_conv_snaps[lw.linear_idx] : nullptr,
                qkv_stride);

            if (T >= 64 && !save_verify_snaps && cfg.linear_value_head_dim == 128) {
                constexpr int C = 64;
                constexpr int HD = 128;
                int nc = T / C;
                int T_chunks = nc * C;
                int H = lin_vh_loc;
                float* S_ptr = sl.lin_ssm_state[lw.linear_idx];

                __nv_bfloat16* d_dn_W = d_dn_Q;
                __nv_bfloat16* d_dn_U = d_dn_K;
                __nv_bfloat16* d_dn_O = d_dn_Vb;

                // Fused prep + M=Q@K^T + A=K@K^T + WY solve + W=Twy@Kbg + U=Twy@Vb in ONE TC kernel!
                launch_qwen4_deltanet_chunk_prep_wy_fused_tc(
                    d_lin_qkv_conv, d_lin_a, d_lin_b, lw.lin_A_log, lw.lin_dt_bias,
                    d_dn_W, d_dn_U, d_dn_Qs, d_dn_Ks, d_dn_M_bf16, d_dn_Glast,
                    T_chunks, lin_kh_loc, H, stream);

                // Fused inter-chunk recurrence + O_c += M_c @ U_c (eliminates U_c DRAM write + hoisted batched GEMM!)
                launch_qwen4_deltanet_recurrence_tc(
                    S_ptr, d_dn_U, d_dn_O, d_dn_W, d_dn_Qs, d_dn_Ks, d_dn_Glast, H, nc, stream, d_dn_M_bf16);

                bool use_sig = (cfg.output_gate_type == "sigmoid");
                int rem = T - T_chunks;
                bool fuse_lin_out_mxfp8 = (fast_fp8 && has_blackwell_tc && rem == 0 &&
                                           lw.lin_out_mxfp8.fp8 != nullptr && lw.lin_out_mxfp8.N == lw.lin_out_mxfp8.N_pad);
                launch_qwen4_deltanet_chunk_out_rmsnorm_gated(
                    d_dn_O, p_z, lw.lin_norm_w,
                    fuse_lin_out_mxfp8 ? nullptr : d_lin_out,
                    T_chunks, H, HD, cfg.rms_norm_eps, use_sig, stream,
                    fuse_lin_out_mxfp8 ? d_mxfp8_x : nullptr,
                    fuse_lin_out_mxfp8 ? d_mxfp8_sc : nullptr);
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
                        p_z + (size_t)T_chunks * val_dim,
                        lw.lin_norm_w,
                        d_lin_out + (size_t)T_chunks * val_dim,
                        rem * H, HD, cfg.rms_norm_eps, use_sig, stream);
                }
                sync_mark(prof.deltanet_ms, ev0, ev1);

                mark_start();
                linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out,
                            &lw.lin_out_mxfp8, fuse_lin_out_mxfp8);
                if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
                sync_mark(prof.lin_proj_ms, ev0, ev1);
            } else {
                if (save_verify_snaps && !use_ssm_replay && T > 1 && sl.verify_ssm_snap_cap < T - 1) {
                    throw std::runtime_error("Qwen4Model: verify_ssm_snaps capacity exceeded in forward_hidden");
                }
                launch_qwen4_gated_delta_rule(
                    conv_dst, p_a, p_b, lw.lin_A_log, lw.lin_dt_bias,
                    sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                    T, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream,
                    save_verify_snaps ? sl.verify_ssm_snaps[lw.linear_idx] : nullptr,
                    /*snap_pre_only=*/use_ssm_replay,
                    /*ab_row_stride=*/ab_stride);
                bool use_sig = (cfg.output_gate_type == "sigmoid");
                launch_qwen4_rmsnorm_gated(
                    d_lin_out, p_z, lw.lin_norm_w, d_lin_out,
                    T * lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream,
                    /*z_tok_stride=*/z_stride, /*num_v_heads=*/(z_stride > 0) ? lin_vh_loc : 0);
                sync_mark(prof.deltanet_ms, ev0, ev1);

                mark_start();
                linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out, &lw.lin_out_mxfp8, false);
                if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
                sync_mark(prof.lin_proj_ms, ev0, ev1);
            }
        } else {
            mark_start();
            const bool fused_full_fp4 = (T == 1 &&
                lw.attn_q_fp4.fp4 && (lw.attn_q_fp4.prequant || lw.attn_q_fp4.global_scale != 1.0f) &&
                lw.attn_k_fp4.fp4 && (lw.attn_k_fp4.prequant || lw.attn_k_fp4.global_scale != 1.0f) &&
                lw.attn_v_fp4.fp4 && (lw.attn_v_fp4.prequant || lw.attn_v_fp4.global_scale != 1.0f) &&
                lw.idx_qk_fp4.fp4 && (lw.idx_qk_fp4.prequant || lw.idx_qk_fp4.global_scale != 1.0f));
            if (fused_full_fp4) {
                const Qwen4Nvfp4MatDesc mats[4] = {
                    {lw.attn_q_fp4.fp4, lw.attn_q_fp4.sc, lw.attn_q_fp4.global_scale, d_attn_qproj, q_dim * 2},
                    {lw.attn_k_fp4.fp4, lw.attn_k_fp4.sc, lw.attn_k_fp4.global_scale, d_attn_k,     kv_dim},
                    {lw.attn_v_fp4.fp4, lw.attn_v_fp4.sc, lw.attn_v_fp4.global_scale, d_attn_v,     kv_dim},
                    {lw.idx_qk_fp4.fp4, lw.idx_qk_fp4.sc, lw.idx_qk_fp4.global_scale, d_idx_qk,     idx_qk_dim},
                };
                launch_qwen4_nvfp4_w4a16_scaled_multi_t1(d_mixed, mats, 4, D, stream);
            } else {
                linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj, &lw.attn_q_mxfp8, attn_mixed_mxfp8);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k, &lw.attn_k_mxfp8, true);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v, &lw.attn_v_mxfp8, true);
                linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk, &lw.idx_qk_mxfp8, true);
            }
            sync_mark(prof.full_proj_ms, ev0, ev1);

            mark_start();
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
                    d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                    T, start_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream,
                    sl.d_mrope_pos, sl.mrope_prompt_len, sl.mrope_delta);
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
                    d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel, d_attn_out,
                    T, start_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream);
            }
            sync_mark(prof.full_attn_ms, ev0, ev1);

            mark_start();
            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out, &lw.attn_o_mxfp8, false);
            if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
            sync_mark(prof.full_proj_ms, ev0, ev1);
        }

        // 4. Attention Hyper-Connection inject fused with MLP HC RMSNorm (+ optional MXFP8 quant!)
        mark_start();
        bool want_mlp_mxfp8 = fuse_hc_mxfp8 && (lw.mlp_hc.down_inj_mxfp8.fp8 != nullptr) &&
                              (lw.mlp_hc.up_fp4.fp4 != nullptr) && (cfg.hc_lowrank == 256) && (hc == 4);
        launch_qwen4_hc_inject_rmsnorm(d_hyper, d_sub_out, d_hc_inj, lw.mlp_hc.hc_norm,
                                       want_mlp_mxfp8 ? nullptr : d_hyper_norm,
                                       T, hc, D, cfg.rms_norm_eps, stream,
                                       want_mlp_mxfp8 ? d_hc_x8 : nullptr,
                                       want_mlp_mxfp8 ? d_hc_sc8 : nullptr);
        sync_mark(prof.hc_ms, ev0, ev1);

        // 5. MLP Hyper-Connection pre-mix (norm + MXFP8 already computed; fuse d_mixed MXFP8 for Shared!)
        mlp_mixed_mxfp8 = fuse_hc_mxfp8 && (lw.mlp_hc.up_fp4.fp4 != nullptr) && (cfg.hc_lowrank == 256) && (hc == 4);
        run_hc_pre(lw.mlp_hc, true, true, want_mlp_mxfp8, mlp_mixed_mxfp8);
        if (capturing_lin_graph) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&stream_lin_pre_graphs[l], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
            Q4_CUDA_CHECK(cudaGraphLaunch(stream_lin_pre_graphs[l], stream));
        }
        } // end !use_stream_lin_graph || capturing_lin_graph

        // 6. Sparse MoE (256 experts, top-8: 3-Tier Hybrid, Q3_G32, or NVFP4) + Gated Shared Expert
        // Overlap Shared Expert on aux_stream during stream_experts (T<=7) or SPEC-14C tiered Q3 MoE (T=1)
        const bool tp_pool_layer = (tp_size > 1 && is_peer_owned_layer(l));
        const bool use_expert_pool =
            (tp_size == 1 && expert_pool_ != nullptr && expert_pool_->has_peer_for_layer(l, T)) ||
            tp_pool_layer;
        const bool overlap_shared_stream = (!use_expert_pool && stream_experts && T <= 7 && tp_size == 1 && aux_stream != nullptr);
        const bool overlap_shared_aux =
            (!use_expert_pool && !stream_experts && tiered_moe_q3 && T == 1 && tp_size == 1 && aux_stream != nullptr && (D % 8) == 0 && (sh_inter % 8) == 0);
        const bool overlap_shared = overlap_shared_stream || overlap_shared_aux;
        if (overlap_shared_stream) {
            Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
            if (lw.shared_gate_up_proj != nullptr || lw.shared_gate_up_fp4.fp4 != nullptr) {
                linear_proj_on_stream(T, 2 * sh_inter, D, d_mixed, lw.shared_gate_up_proj, lw.shared_gate_up_fp4, d_shared_gate_up, aux_stream);
                launch_qwen4_swiglu_stacked(d_shared_gate_up, d_shared_gate, T, sh_inter, aux_stream);
            } else {
                linear_proj_on_stream(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate, aux_stream);
                linear_proj_on_stream(T, sh_inter, D, d_mixed, lw.shared_up_proj,   lw.shared_up_fp4,   d_shared_up,   aux_stream);
                launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, aux_stream);
            }
            linear_proj_on_stream(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out, aux_stream);
            if (T == 1) {
                launch_qwen4_bf16_gemv(d_mixed, lw.shared_expert_gate, d_shared_glogit, 1, D, aux_stream);
            } else {
                launch_qwen4_bf16_gemm_small_mn(d_mixed, lw.shared_expert_gate, d_shared_glogit, T, 1, D, aux_stream);
            }
            Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
        }

        mark_start();
        bool pool_shared_done = false;
        if (use_expert_pool) {
            const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
            const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
            uint64_t pool_seq = 0u;
            bool pool_early_routed = false;
            if (tp_rank == 0 && expert_pool_ != nullptr && expert_pool_->has_peer_for_layer(l, T)) {
                gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
                launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
                h_pool_act_in_.resize(act_elems);
                h_pool_ids_.resize(route_elems);
                h_pool_wts_.resize(route_elems);
                h_pool_out_.resize(act_elems);
                Q4_CUDA_CHECK(cudaMemcpyAsync(h_pool_act_in_.data(), d_mixed, act_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(h_pool_ids_.data(), d_topk_ids, route_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(h_pool_wts_.data(), d_topk_weights, route_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
                Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
                pool_seq = expert_pool_->submit_async(l, T, K, h_pool_act_in_.data(), h_pool_ids_.data(), h_pool_wts_.data());
                pool_early_routed = true;
            }
            if (!overlap_shared) {
                if (lw.shared_gate_up_proj != nullptr || lw.shared_gate_up_fp4.fp4 != nullptr) {
                    linear_proj(T, 2 * sh_inter, D, d_mixed, lw.shared_gate_up_proj, lw.shared_gate_up_fp4, d_shared_gate_up, &lw.shared_gate_up_mxfp8, mlp_mixed_mxfp8);
                    launch_qwen4_swiglu_stacked(d_shared_gate_up, d_shared_gate, T, sh_inter, stream);
                } else {
                    linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
                    linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj,   lw.shared_up_fp4,   d_shared_up);
                    launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
                }
                linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out, &lw.shared_down_mxfp8, false);
                gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
                pool_shared_done = true;
            }
            bool remote_moe_ok = false;
            if (tp_size == 1) {
                if (pool_seq != 0u && expert_pool_->await_or_fallback(pool_seq, h_pool_out_.data(), expert_pool_deadline_ms_)) {
                    Q4_CUDA_CHECK(cudaMemcpyAsync(d_sub_out, h_pool_out_.data(), act_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                    remote_moe_ok = true;
                }
            } else {
                uint8_t remote_ok = 0u;
                if (tp_rank == 0) {
                    if (pool_seq != 0u && expert_pool_->await_or_fallback(pool_seq, h_pool_out_.data(), expert_pool_deadline_ms_)) {
                        Q4_CUDA_CHECK(cudaMemcpyAsync(d_sub_out, h_pool_out_.data(), act_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
                        remote_ok = 1u;
                    }
                    tp_comm.ctrl.broadcast_bytes(&remote_ok, 1);
                } else {
                    tp_comm.ctrl.recv_bytes(&remote_ok, 1);
                    if (remote_ok != 0u) {
                        Q4_CUDA_CHECK(cudaMemsetAsync(d_sub_out, 0, act_elems * sizeof(uint16_t), stream));
                    }
                }
                remote_moe_ok = (remote_ok != 0u);
            }
            if (!remote_moe_ok) {
                if (!pool_early_routed) {
                    gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
                    launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
                }
                if (stream_experts) {
                    stream_moe(l, T);
                } else {
                    run_moe_layer(l, T, stream);
                }
            }
        } else if (stream_experts) {
            if (capture_imatrix && d_imatrix_moe) {
                launch_qwen4_imatrix_accum_bf16(d_mixed, d_imatrix_moe + static_cast<size_t>(l) * D, T, D, stream);
            }
            stream_moe(l, T);
        } else {
            gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
            launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
            if (overlap_shared_aux) {
                Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
                Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
                if (lw.shared_gate_up_proj != nullptr || lw.shared_gate_up_fp4.fp4 != nullptr) {
                    linear_proj_on_stream(1, 2 * sh_inter, D, d_mixed, lw.shared_gate_up_proj, lw.shared_gate_up_fp4, d_shared_gate_up, aux_stream);
                    launch_qwen4_swiglu_stacked(d_shared_gate_up, d_shared_gate, 1, sh_inter, aux_stream);
                } else {
                    linear_proj_on_stream(1, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate, aux_stream);
                    linear_proj_on_stream(1, sh_inter, D, d_mixed, lw.shared_up_proj,   lw.shared_up_fp4,   d_shared_up,   aux_stream);
                    launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, sh_inter, aux_stream);
                }
                launch_qwen4_bf16_gemv(d_mixed, lw.shared_expert_gate, d_shared_glogit, 1, D, aux_stream);
                linear_proj_on_stream(1, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out, aux_stream);
                Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
            }
            if (capture_imatrix && d_imatrix_moe) {
                launch_qwen4_imatrix_accum_bf16(d_mixed, d_imatrix_moe + static_cast<size_t>(l) * D, T, D, stream);
            }
            run_moe_layer(l, T, stream);
        }
        sync_mark(prof.moe_ms, ev0, ev1);

        mark_start();
        if (overlap_shared) {
            Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
        } else if (!pool_shared_done) {
            if (lw.shared_gate_up_proj != nullptr || lw.shared_gate_up_fp4.fp4 != nullptr) {
                linear_proj(T, 2 * sh_inter, D, d_mixed, lw.shared_gate_up_proj, lw.shared_gate_up_fp4, d_shared_gate_up, &lw.shared_gate_up_mxfp8, mlp_mixed_mxfp8);
                launch_qwen4_swiglu_stacked(d_shared_gate_up, d_shared_gate, T, sh_inter, stream);
            } else {
                linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
                linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj,   lw.shared_up_fp4,   d_shared_up);
                launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
            }
            linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out, &lw.shared_down_mxfp8, false);
            gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
        }
        launch_qwen4_add_gated_shared(d_sub_out, d_shared_out, d_shared_glogit, T, D, stream);
        if (tp_size > 1) tp_comm.allreduce_bf16_sum(d_sub_out, (size_t)T * D, stream);
        sync_mark(prof.shared_ms, ev0, ev1);

        // 7. MLP Hyper-Connection inject (fused with next layer attn HC RMSNorm or final_hc RMSNorm)
        mark_start();
        const __nv_bfloat16* next_norm_w = nullptr;
        if (l + 1 < end_l) {
            if (!layers[l + 1].ple.present) next_norm_w = layers[l + 1].attn_hc.hc_norm;
        } else if (allow_exit_norm_fusion) {
            if (end_l < cfg.num_hidden_layers) {
                if (!layers[end_l].ple.present) next_norm_w = layers[end_l].attn_hc.hc_norm;
            } else {
                next_norm_w = final_hc.hc_norm;
            }
        }
        if (next_norm_w) {
            bool want_next_mxfp8 = fuse_hc_mxfp8 && (l + 1 < cfg.num_hidden_layers) &&
                                   (layers[l + 1].attn_hc.down_inj_mxfp8.fp8 != nullptr) &&
                                   (layers[l + 1].attn_hc.up_fp4.fp4 != nullptr) &&
                                   (cfg.hc_lowrank == 256) && (hc == 4);
            launch_qwen4_hc_inject_rmsnorm(d_hyper, d_sub_out, d_hc_inj, next_norm_w,
                                           want_next_mxfp8 ? nullptr : d_hyper_norm,
                                           T, hc, D, cfg.rms_norm_eps, stream,
                                           want_next_mxfp8 ? d_hc_x8 : nullptr,
                                           want_next_mxfp8 ? d_hc_sc8 : nullptr);
            hc_norm_ready = true;
            hc_mxfp8_ready = want_next_mxfp8;
        } else {
            launch_qwen4_hc_inject(d_hyper, d_sub_out, d_hc_inj, d_hyper, T, hc, D, stream);
            hc_norm_ready = false;
            hc_mxfp8_ready = false;
        }
        sync_mark(prof.hc_ms, ev0, ev1);

        if (df2.loaded && d_aux_taps && tap_mode != 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    if (tap_mode == 0) {
                        launch_qwen4_hc_mean(d_hyper, dst, T, hc, D, stream);
                    } else {
                        for (int t = 0; t < T; ++t) {
                            Q4_CUDA_CHECK(cudaMemcpyAsync(dst + (size_t)t * D, d_hyper + (size_t)t * hc_D,
                                                          sizeof(__nv_bfloat16) * D, cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }
            }
        }
    }
    }; // end run_layer_range

    if (!loop_host.active()) {
        run_layer_range(0, cfg.num_hidden_layers, true);
    } else {
        const int cs = loop_host.cfg.core_start;
        const int ce = loop_host.cfg.core_end;
        const int eff_T = loop_host.effective_passes;
        const bool use_adapt = loop_host.adaptive;
        const size_t sd_bytes = sizeof(__nv_bfloat16) * (size_t)T * hc_D;

        run_layer_range(0, cs, false);
        hc_norm_ready = false; hc_mxfp8_ready = false;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_anchor, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));
        loop_cache_xfer_single(slot_id, start_pos, T, false, false, false);

        run_layer_range(cs, ce, false);
        hc_norm_ready = false; hc_mxfp8_ready = false;

        std::vector<uint8_t> done1(T, 0), done2(T, 0);
        bool run_extra = true;
        if (use_adapt) {
            launch_qwen4_loop_hc_syndrome(d_hyper, d_loop_syndrome, T, hc, D, stream);
            std::vector<float> syn1(T);
            Q4_CUDA_CHECK(cudaMemcpyAsync(syn1.data(), d_loop_syndrome, sizeof(float) * T, cudaMemcpyDeviceToHost, stream));
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            bool all_done1 = true;
            for (int t = 0; t < T; ++t) {
                if (syn1[t] <= loop_host.cfg.tau_p1) done1[t] = 1;
                else all_done1 = false;
            }
            if (all_done1) {
                for (int t = 0; t < T; ++t) loop_stats.record(1);
                run_extra = false;
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_out_adapt, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }

        if (run_extra) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_s_prev, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));
            loop_cache_xfer_single(slot_id, start_pos, T, false, true, true);

            const bool orig_save_verify = save_verify_snaps;
            save_verify_snaps = false;
            for (int p = 1; p < eff_T; ++p) {
                const int p_idx = p - 1;
                loop_cache_xfer_single(slot_id, start_pos, T, true, false, false);
                run_loop_entry(T, p_idx, d_loop_anchor, d_loop_s_prev, d_hyper);
                hc_norm_ready = false; hc_mxfp8_ready = false;

                int seg_start = cs;
                for (size_t mi = 0; mi < loop_host.cfg.mixer_layers.size(); ++mi) {
                    int m_lid = loop_host.cfg.mixer_layers[mi];
                    if (m_lid < cs || m_lid >= ce) continue;
                    if (m_lid > seg_start) {
                        run_layer_range(seg_start, m_lid, false);
                        hc_norm_ready = false; hc_mxfp8_ready = false;
                    }
                    run_loop_mixer(T, p_idx, (int)mi, d_hyper, d_loop_s_prev);
                    run_layer_range(m_lid, m_lid + 1, false);
                    hc_norm_ready = false; hc_mxfp8_ready = false;
                    seg_start = m_lid + 1;
                }
                if (seg_start < ce) {
                    run_layer_range(seg_start, ce, false);
                    hc_norm_ready = false; hc_mxfp8_ready = false;
                }
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_s_prev, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));

                if (use_adapt) {
                    if (p == 1) {
                        launch_qwen4_loop_hc_syndrome(d_hyper, d_loop_syndrome, T, hc, D, stream);
                        std::vector<float> syn2(T);
                        Q4_CUDA_CHECK(cudaMemcpyAsync(syn2.data(), d_loop_syndrome, sizeof(float) * T, cudaMemcpyDeviceToHost, stream));
                        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
                        std::vector<uint8_t> m1(T, 0);
                        bool all_done12 = true;
                        for (int t = 0; t < T; ++t) {
                            if (!done1[t] && syn2[t] <= loop_host.cfg.tau_p2) {
                                done2[t] = 1;
                                m1[t] = 1;
                            }
                            if (!done1[t] && !done2[t]) all_done12 = false;
                        }
                        Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_mask1, m1.data(), T, cudaMemcpyHostToDevice, stream));
                        launch_qwen4_loop_masked_copy(d_hyper, d_loop_mask1, d_loop_out_adapt, T, hc_D, stream);
                        if (all_done12) {
                            for (int t = 0; t < T; ++t) loop_stats.record(done1[t] ? 1 : 2);
                            break;
                        }
                    } else if (p == 2) {
                        std::vector<uint8_t> m2(T, 0);
                        for (int t = 0; t < T; ++t) {
                            m2[t] = (!done1[t] && !done2[t]) ? 1 : 0;
                            loop_stats.record(done1[t] ? 1 : (done2[t] ? 2 : 3));
                        }
                        Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_mask2, m2.data(), T, cudaMemcpyHostToDevice, stream));
                        launch_qwen4_loop_masked_copy(d_hyper, d_loop_mask2, d_loop_out_adapt, T, hc_D, stream);
                    }
                }
            }

            save_verify_snaps = orig_save_verify;
            if (!use_adapt) {
                for (int t = 0; t < T; ++t) loop_stats.record(eff_T);
            }
            loop_cache_xfer_single(slot_id, start_pos, T, true, true, true);
            if (use_adapt) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_hyper, d_loop_out_adapt, sd_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }

        hc_norm_ready = false; hc_mxfp8_ready = false;
        run_layer_range(ce, cfg.num_hidden_layers, true);
    }

    // Final Hyper-Connection mixer -> d_mixed [T, D]
    run_hc_pre(final_hc, false, hc_norm_ready, hc_mxfp8_ready);
    if (!save_verify_snaps && slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
        slot_prefilled_pos[slot_id] = start_pos + T;
    }
    if (profile_stages) {
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
    }
}

void Qwen4Model::init_loop_sidecar() {
    loop_host.load(loop_sidecar_path, loop_mode, cfg.hc_count, cfg.hidden_size, cfg.num_hidden_layers);
    loop_stats.reset();
    if (!loop_host.loaded) return;
    fprintf(stderr, "[warpgrid-qwen4-cuda] Loaded loop sidecar (%s) | mode=%s T=%d adaptive=%d core=L%d..%d tau=(%.6f, %.6f)\n",
            loop_host.ckpt_path.c_str(), qwen4_loop_mode_str(loop_host.mode),
            loop_host.effective_passes, loop_host.adaptive ? 1 : 0,
            loop_host.cfg.core_start, loop_host.cfg.core_end - 1,
            loop_host.cfg.tau_p1, loop_host.cfg.tau_p2);
    if (!loop_host.active()) return;

    auto upload_f32 = [&](const std::vector<float>& v) -> float* {
        float* p = reinterpret_cast<float*>(gpu_alloc(v.size() * sizeof(float)));
        Q4_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    };
    auto upload_bf16 = [&](const std::vector<uint16_t>& v) -> __nv_bfloat16* {
        __nv_bfloat16* p = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(v.size() * sizeof(uint16_t)));
        Q4_CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        return p;
    };

    d_loop_entry_norm_s_w = upload_f32(loop_host.entry_norm_s_w);
    d_loop_entry_norm_a_w = upload_f32(loop_host.entry_norm_a_w);
    d_loop_entry_a = upload_bf16(loop_host.entry_a_bf16);
    d_loop_entry_b = upload_bf16(loop_host.entry_b_bf16);

    const int n_extra = (int)loop_host.entry_gs_tanh.size();
    d_loop_entry_gs_tanh.resize(n_extra);
    d_loop_entry_gm_eff.resize(n_extra);
    for (int p = 0; p < n_extra; ++p) {
        d_loop_entry_gs_tanh[p] = upload_f32(loop_host.entry_gs_tanh[p]);
        d_loop_entry_gm_eff[p] = upload_f32(loop_host.entry_gm_eff[p]);
    }

    const size_t M = loop_host.cfg.mixer_layers.size();
    d_loop_mixer_norm_w.resize(M);
    d_loop_mixer_a.resize(M);
    d_loop_mixer_b.resize(M);
    for (size_t m = 0; m < M; ++m) {
        d_loop_mixer_norm_w[m] = upload_f32(loop_host.mixer_norm_w[m]);
        d_loop_mixer_a[m] = upload_bf16(loop_host.mixer_a_bf16[m]);
        d_loop_mixer_b[m] = upload_bf16(loop_host.mixer_b_bf16[m]);
    }
    d_loop_mixer_g_eff.assign(n_extra, std::vector<float*>(M, nullptr));
    d_loop_mixer_dk_eff.assign(n_extra, std::vector<float*>(M, nullptr));
    for (int p = 0; p < n_extra; ++p) {
        for (size_t m = 0; m < M; ++m) {
            d_loop_mixer_g_eff[p][m] = upload_f32(loop_host.mixer_g_eff[p][m]);
            d_loop_mixer_dk_eff[p][m] = upload_f32(loop_host.mixer_dk_eff[p][m]);
        }
    }

    const size_t SD = (size_t)loop_host.cfg.stream_dim();
    const size_t max_R = (size_t)std::max(loop_host.cfg.entry_rank, loop_host.cfg.mixer_rank);
    const size_t mT = (size_t)std::max(1, max_batch_tokens);
    d_loop_anchor    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(mT * SD * sizeof(__nv_bfloat16)));
    d_loop_s_prev    = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(mT * SD * sizeof(__nv_bfloat16)));
    d_loop_out_adapt = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(mT * SD * sizeof(__nv_bfloat16)));
    d_loop_cat       = reinterpret_cast<float*>(gpu_alloc(mT * 2 * SD * sizeof(float)));
    d_loop_s_hat     = reinterpret_cast<float*>(gpu_alloc(mT * SD * sizeof(float)));
    d_loop_mid       = reinterpret_cast<float*>(gpu_alloc(mT * max_R * sizeof(float)));
    d_loop_delta     = reinterpret_cast<float*>(gpu_alloc(mT * SD * sizeof(float)));
    d_loop_af_rms    = reinterpret_cast<float*>(gpu_alloc(mT * (size_t)cfg.hc_count * sizeof(float)));
    d_loop_syndrome  = reinterpret_cast<float*>(gpu_alloc(mT * sizeof(float)));
    d_loop_mask1     = reinterpret_cast<uint8_t*>(gpu_alloc(mT));
    d_loop_mask2     = reinterpret_cast<uint8_t*>(gpu_alloc(mT));

    loop_core_lin_ids.clear();
    loop_core_full_ids.clear();
    for (int l = loop_host.cfg.core_start; l < loop_host.cfg.core_end; ++l) {
        if (layers[l].is_linear) loop_core_lin_ids.push_back(layers[l].linear_idx);
        else loop_core_full_ids.push_back(layers[l].full_idx);
    }

    const size_t conv_bytes = sizeof(__nv_bfloat16) * (size_t)(cfg.linear_conv_kernel_dim - 1) * lin_conv_dim_loc;
    const size_t ssm_bytes  = sizeof(float) * (size_t)lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    const size_t tail_bytes = sizeof(__nv_bfloat16) * (size_t)cfg.indexer_compress_ratio * cfg.indexer_head_dim;

    loop_pre_snaps.resize(max_slots);
    loop_p1_snaps.resize(max_slots);
    for (int s = 0; s < max_slots; ++s) {
        loop_pre_snaps[s].lin_conv.resize(loop_core_lin_ids.size());
        loop_pre_snaps[s].lin_ssm.resize(loop_core_lin_ids.size());
        loop_pre_snaps[s].qsa_tail.resize(loop_core_full_ids.size());
        loop_p1_snaps[s].lin_conv.resize(loop_core_lin_ids.size());
        loop_p1_snaps[s].lin_ssm.resize(loop_core_lin_ids.size());
        loop_p1_snaps[s].qsa_tail.resize(loop_core_full_ids.size());
        for (size_t i = 0; i < loop_core_lin_ids.size(); ++i) {
            loop_pre_snaps[s].lin_conv[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(conv_bytes));
            loop_pre_snaps[s].lin_ssm[i]  = reinterpret_cast<float*>(gpu_alloc(ssm_bytes));
            loop_p1_snaps[s].lin_conv[i]  = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(conv_bytes));
            loop_p1_snaps[s].lin_ssm[i]   = reinterpret_cast<float*>(gpu_alloc(ssm_bytes));
        }
        for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
            loop_pre_snaps[s].qsa_tail[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(tail_bytes));
            loop_p1_snaps[s].qsa_tail[i]  = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(tail_bytes));
        }
    }
    loop_p1_k.resize(loop_core_full_ids.size());
    loop_p1_v.resize(loop_core_full_ids.size());
    loop_p1_idx_comp_k.resize(loop_core_full_ids.size());
    for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
        loop_p1_k[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(mT * (size_t)kv_dim_loc * sizeof(__nv_bfloat16)));
        loop_p1_v[i] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(mT * (size_t)kv_dim_loc * sizeof(__nv_bfloat16)));
        loop_p1_idx_comp_k[i] = reinterpret_cast<__nv_bfloat16*>(
            gpu_alloc((mT + (size_t)max_slots) * (size_t)cfg.indexer_head_dim * sizeof(__nv_bfloat16)));
    }
}

void Qwen4Model::run_loop_entry(int T, int p_idx, const __nv_bfloat16* anchor,
                                const __nv_bfloat16* s_prev, __nv_bfloat16* out) {
    const int hc = loop_host.cfg.hc_count;
    const int H = loop_host.cfg.hidden_size;
    const int SD = hc * H;
    const int R = loop_host.cfg.entry_rank;
    launch_qwen4_loop_entry_prep(
        anchor, s_prev, d_loop_entry_norm_s_w, d_loop_entry_norm_a_w,
        d_loop_cat, d_loop_s_hat, d_loop_af_rms,
        T, hc, H, loop_host.cfg.rms_eps, loop_host.cfg.s_hat_mode == "mul_ref_rms", stream);
    launch_qwen4_loop_bf16w_f32io_proj(d_loop_cat, d_loop_entry_a, d_loop_mid, T, R, 2 * SD, stream);
    launch_qwen4_loop_bf16w_f32io_proj(d_loop_mid, d_loop_entry_b, d_loop_delta, T, SD, R, stream);
    launch_qwen4_loop_entry_combine(
        anchor, d_loop_s_hat, d_loop_delta, d_loop_af_rms,
        d_loop_entry_gs_tanh[p_idx], d_loop_entry_gm_eff[p_idx],
        out, T, hc, H, loop_host.cfg.rms_eps, loop_host.cfg.delta_rms_match, stream);
}

void Qwen4Model::run_loop_mixer(int T, int p_idx, int m_idx,
                                __nv_bfloat16* x, const __nv_bfloat16* m_prev) {
    const int hc = loop_host.cfg.hc_count;
    const int H = loop_host.cfg.hidden_size;
    const int SD = hc * H;
    const int R = loop_host.cfg.mixer_rank;
    launch_qwen4_loop_mixer_norm(m_prev, d_loop_mixer_norm_w[m_idx], d_loop_s_hat,
                                 T, hc, H, loop_host.cfg.rms_eps, stream);
    launch_qwen4_loop_bf16w_f32io_proj(d_loop_s_hat, d_loop_mixer_a[m_idx], d_loop_mid, T, R, SD, stream);
    launch_qwen4_loop_bf16w_f32io_proj(d_loop_mid, d_loop_mixer_b[m_idx], d_loop_delta, T, SD, R, stream);
    launch_qwen4_loop_mixer_combine(
        x, d_loop_delta, d_loop_mixer_g_eff[p_idx][m_idx], d_loop_mixer_dk_eff[p_idx][m_idx],
        T, hc, H, loop_host.cfg.rms_eps, loop_host.cfg.delta_rms_match, stream);
}

void Qwen4Model::loop_cache_xfer_single(int slot_id, int start_pos, int T,
                                        bool is_restore, bool use_p1_snap, bool include_kv) {
    auto& sl = slots[slot_id];
    auto& sn = use_p1_snap ? loop_p1_snaps[slot_id] : loop_pre_snaps[slot_id];
    const size_t conv_bytes = sizeof(__nv_bfloat16) * (size_t)(cfg.linear_conv_kernel_dim - 1) * lin_conv_dim_loc;
    const size_t ssm_bytes  = sizeof(float) * (size_t)lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    const size_t tail_bytes = sizeof(__nv_bfloat16) * (size_t)cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (size_t i = 0; i < loop_core_lin_ids.size(); ++i) {
        int li = loop_core_lin_ids[i];
        if (!is_restore) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.lin_conv[i], sl.lin_conv_state[li], conv_bytes, cudaMemcpyDeviceToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.lin_ssm[i],  sl.lin_ssm_state[li],  ssm_bytes,  cudaMemcpyDeviceToDevice, stream));
        } else {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_conv_state[li], sn.lin_conv[i], conv_bytes, cudaMemcpyDeviceToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_ssm_state[li],  sn.lin_ssm[i],  ssm_bytes,  cudaMemcpyDeviceToDevice, stream));
        }
    }
    for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
        int fi = loop_core_full_ids[i];
        if (!is_restore) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.qsa_tail[i], sl.idx_k_tail[fi], tail_bytes, cudaMemcpyDeviceToDevice, stream));
        } else {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sl.idx_k_tail[fi], sn.qsa_tail[i], tail_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        if (include_kv) {
            size_t kv_bytes = sizeof(__nv_bfloat16) * (size_t)T * kv_dim_loc;
            size_t kv_off = (size_t)start_pos * kv_dim_loc;
            int cr = cfg.indexer_compress_ratio;
            int g0 = start_pos / cr;
            int g1 = (start_pos + T - 1) / cr;
            size_t comp_bytes = sizeof(__nv_bfloat16) * (size_t)(g1 - g0 + 1) * cfg.indexer_head_dim;
            size_t comp_off = (size_t)g0 * cfg.indexer_head_dim;
            if (!is_restore) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(loop_p1_k[i], sl.k_cache[fi] + kv_off, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(loop_p1_v[i], sl.v_cache[fi] + kv_off, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(loop_p1_idx_comp_k[i], sl.idx_comp_k[fi] + comp_off, comp_bytes, cudaMemcpyDeviceToDevice, stream));
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(sl.k_cache[fi] + kv_off, loop_p1_k[i], kv_bytes, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(sl.v_cache[fi] + kv_off, loop_p1_v[i], kv_bytes, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(sl.idx_comp_k[fi] + comp_off, loop_p1_idx_comp_k[i], comp_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
}

void Qwen4Model::loop_cache_xfer_dpos(int slot_id, bool is_restore, bool use_p1_snap, bool include_kv) {
    auto& sl = slots[slot_id];
    auto& sn = use_p1_snap ? loop_p1_snaps[slot_id] : loop_pre_snaps[slot_id];
    const size_t conv_bytes = sizeof(__nv_bfloat16) * (size_t)(cfg.linear_conv_kernel_dim - 1) * lin_conv_dim_loc;
    const size_t ssm_bytes  = sizeof(float) * (size_t)lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    const size_t tail_bytes = sizeof(__nv_bfloat16) * (size_t)cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    for (size_t i = 0; i < loop_core_lin_ids.size(); ++i) {
        int li = loop_core_lin_ids[i];
        if (!is_restore) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.lin_conv[i], sl.lin_conv_state[li], conv_bytes, cudaMemcpyDeviceToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.lin_ssm[i],  sl.lin_ssm_state[li],  ssm_bytes,  cudaMemcpyDeviceToDevice, stream));
        } else {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_conv_state[li], sn.lin_conv[i], conv_bytes, cudaMemcpyDeviceToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_ssm_state[li],  sn.lin_ssm[i],  ssm_bytes,  cudaMemcpyDeviceToDevice, stream));
        }
    }
    for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
        int fi = loop_core_full_ids[i];
        if (!is_restore) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sn.qsa_tail[i], sl.idx_k_tail[fi], tail_bytes, cudaMemcpyDeviceToDevice, stream));
        } else {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sl.idx_k_tail[fi], sn.qsa_tail[i], tail_bytes, cudaMemcpyDeviceToDevice, stream));
        }
        if (include_kv) {
            launch_qwen4_loop_kv_snap_dpos(
                sl.k_cache[fi], sl.v_cache[fi], sl.idx_comp_k[fi],
                loop_p1_k[i], loop_p1_v[i], loop_p1_idx_comp_k[i],
                d_pos, kv_dim_loc, cfg.indexer_head_dim, cfg.indexer_compress_ratio,
                is_restore, stream);
        }
    }
}

void Qwen4Model::loop_cache_xfer_batch(const int32_t* h_slots, const int32_t* h_positions, int B, int L,
                                       bool is_restore, bool use_p1_snap, bool include_kv) {
    const size_t conv_bytes = sizeof(__nv_bfloat16) * (size_t)(cfg.linear_conv_kernel_dim - 1) * lin_conv_dim_loc;
    const size_t ssm_bytes  = sizeof(float) * (size_t)lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    const size_t tail_bytes = sizeof(__nv_bfloat16) * (size_t)cfg.indexer_compress_ratio * cfg.indexer_head_dim;
    const int cr = cfg.indexer_compress_ratio;
    for (int b = 0; b < B; ++b) {
        int sid = h_slots[b];
        auto& sl = slots[sid];
        auto& sn = use_p1_snap ? loop_p1_snaps[sid] : loop_pre_snaps[sid];
        for (size_t i = 0; i < loop_core_lin_ids.size(); ++i) {
            int li = loop_core_lin_ids[i];
            if (!is_restore) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(sn.lin_conv[i], sl.lin_conv_state[li], conv_bytes, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(sn.lin_ssm[i],  sl.lin_ssm_state[li],  ssm_bytes,  cudaMemcpyDeviceToDevice, stream));
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_conv_state[li], sn.lin_conv[i], conv_bytes, cudaMemcpyDeviceToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_ssm_state[li],  sn.lin_ssm[i],  ssm_bytes,  cudaMemcpyDeviceToDevice, stream));
            }
        }
        for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
            int fi = loop_core_full_ids[i];
            if (!is_restore) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(sn.qsa_tail[i], sl.idx_k_tail[fi], tail_bytes, cudaMemcpyDeviceToDevice, stream));
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(sl.idx_k_tail[fi], sn.qsa_tail[i], tail_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }
    if (include_kv) {
        for (size_t i = 0; i < loop_core_full_ids.size(); ++i) {
            int fi = loop_core_full_ids[i];
            size_t comp_off_rows = 0;
            for (int b = 0; b < B; ++b) {
                auto& sl = slots[h_slots[b]];
                int spos = h_positions[b];
                size_t kv_bytes = sizeof(__nv_bfloat16) * (size_t)L * kv_dim_loc;
                size_t kv_off = (size_t)spos * kv_dim_loc;
                size_t snap_off = (size_t)b * L * kv_dim_loc;
                int g0 = spos / cr;
                int g1 = (spos + L - 1) / cr;
                size_t comp_rows = (size_t)(g1 - g0 + 1);
                size_t comp_bytes = sizeof(__nv_bfloat16) * comp_rows * cfg.indexer_head_dim;
                if (!is_restore) {
                    Q4_CUDA_CHECK(cudaMemcpyAsync(loop_p1_k[i] + snap_off, sl.k_cache[fi] + kv_off, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(loop_p1_v[i] + snap_off, sl.v_cache[fi] + kv_off, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(loop_p1_idx_comp_k[i] + comp_off_rows * cfg.indexer_head_dim,
                                                  sl.idx_comp_k[fi] + (size_t)g0 * cfg.indexer_head_dim,
                                                  comp_bytes, cudaMemcpyDeviceToDevice, stream));
                } else {
                    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.k_cache[fi] + kv_off, loop_p1_k[i] + snap_off, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.v_cache[fi] + kv_off, loop_p1_v[i] + snap_off, kv_bytes, cudaMemcpyDeviceToDevice, stream));
                    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.idx_comp_k[fi] + (size_t)g0 * cfg.indexer_head_dim,
                                                  loop_p1_idx_comp_k[i] + comp_off_rows * cfg.indexer_head_dim,
                                                  comp_bytes, cudaMemcpyDeviceToDevice, stream));
                }
                comp_off_rows += comp_rows;
            }
        }
    }
}

void Qwen4Model::forward_decode_step_gpu(int slot_id) {
    if (stream_experts) throw std::runtime_error("Qwen4: this path is not available while experts stream from storage");
    forward_decode_loop_segment_gpu(slot_id, -1);
}

void Qwen4Model::forward_decode_loop_segment_gpu(int slot_id, int seg_id) {
    const int T = 1;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    if (seg_id == -1 || seg_id == 0) {
        run_embed_lookup(h_active_tokens.data(), T);
        launch_qwen4_repeat_hc(d_embed, d_hyper, T, hc, D, stream);
    }
    if (seg_id == 3) {
        loop_cache_xfer_dpos(slot_id, /*is_restore=*/true, /*use_p1_snap=*/true, /*include_kv=*/true);
        return;
    }

    const bool fuse_hc_mxfp8 = false;
    uint8_t* const d_hc_x8 = nullptr;
    uint8_t* const d_hc_sc8 = nullptr;
    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject, bool norm_ready = false, bool mxfp8_ready = false) {
        (void)mxfp8_ready;
        if (!norm_ready) {
            launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
        }
        const bool hc_custom = (w.down_fp4.prequant || w.down_fp4.has_custom_gs || w.down_fp4.global_scale != 1.0f ||
                                w.up_fp4.prequant   || w.up_fp4.has_custom_gs   || w.up_fp4.global_scale != 1.0f);
        const bool hc_unit_fp4 = !hc_custom;
        const float hc_down_scale = (w.down_fp4.prequant || w.down_fp4.has_custom_gs || w.down_fp4.global_scale != 1.0f)
            ? w.down_fp4.global_scale : (1.0f / 128.0f);
        const float hc_up_scale = (w.up_fp4.prequant || w.up_fp4.has_custom_gs || w.up_fp4.global_scale != 1.0f)
            ? w.up_fp4.global_scale : (1.0f / 128.0f);
        if (w.down_fp4.fp4 && w.up_fp4.fp4 && cfg.hc_lowrank == 256 &&
            ((fast_fp8 && hc_unit_fp4) || hc_custom)) {
            launch_qwen4_hc_down_silu_inj_nvfp4(
                d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream, hc_down_scale);
            launch_qwen4_hc_up_mix_nvfp4(
                d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                d_mixed, T, hc, cfg.hc_lowrank, D, stream, hc_up_scale);
        } else if (!fast_fp8 && w.input_mix_weight_down != nullptr && w.input_mix_weight_up != nullptr && cfg.hc_lowrank == 256 && (hc_D % 8) == 0) {
            launch_qwen4_hc_down_silu_inj_bf16(
                d_hyper_norm, w.input_mix_weight_down,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream);
            launch_qwen4_hc_up_mix_bf16(
                d_hyper_norm, d_hc_down, w.input_mix_weight_up,
                d_mixed, T, hc, cfg.hc_lowrank, D, stream);
        } else {
            linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
            launch_qwen4_hc_silu_scale(d_hc_down, cfg.hc_lowrank, 1.0f / (float)hc, stream);
            linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
            launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            if (compute_inject) {
                gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
            }
        }
    };

    const bool use_coop_hc = (!dense_nvfp4_prequant && !any_custom_gs_dense && tp_size == 1 && num_sms >= 128 && hc == 4 && D == 2048 && cfg.hc_lowrank == 256);
    auto run_hc_coop = [&](const Qwen4HCWeights& w, bool compute_inject,
                           const __nv_bfloat16* sub_in,
                           const __nv_bfloat16* sh_out, const __nv_bfloat16* sh_glogit) {
        const bool use_fp4 = (fast_fp8 && w.down_fp4.fp4 != nullptr && w.up_fp4.fp4 != nullptr);
        launch_qwen4_hc_fused_t1_coop(
            d_hyper, d_hyper_norm, sub_in, sh_out, sh_glogit, w.hc_norm,
            w.input_mix_weight_down, w.down_fp4.fp4, w.down_fp4.sc,
            compute_inject ? w.block_inject_weight : nullptr,
            w.input_mix_weight_up, w.up_fp4.fp4, w.up_fp4.sc,
            d_hc_down, d_hc_inj, d_mixed,
            num_sms, cfg.rms_norm_eps, use_fp4, stream);
    };

    bool hc_norm_ready = false;
    bool hc_mxfp8_ready = false;
    const __nv_bfloat16* pending_sub = nullptr;
    const __nv_bfloat16* pending_sh = nullptr;
    const __nv_bfloat16* pending_sh_g = nullptr;
    auto run_layer_range = [&](int start_l, int end_l, bool allow_exit_norm_fusion) {
    for (int l = start_l; l < end_l; ++l) {
        const auto& lw = layers[l];
        if (lw.ple.present) {
            hc_norm_ready = false;
            hc_mxfp8_ready = false;
            pending_sub = nullptr;
            pending_sh = nullptr;
            pending_sh_g = nullptr;
            run_ple_ngram_lookup_single(lw.ple, h_active_tokens.data(), T, slot_id);
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            qwen4_bf16_add_inplace_kernel<<<(hc_D + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, hc_D);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, d_hyper, lw.ple.conv1d_w, sl.ple_conv_state, d_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream, nullptr);
        }

        if (use_coop_hc) {
            run_hc_coop(lw.attn_hc, true, pending_sub, pending_sh, pending_sh_g);
            pending_sub = nullptr;
            pending_sh = nullptr;
            pending_sh_g = nullptr;
        } else {
            run_hc_pre(lw.attn_hc, true, hc_norm_ready, hc_mxfp8_ready);
            hc_norm_ready = false;
            hc_mxfp8_ready = false;
        }
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(dst, d_mixed, sizeof(__nv_bfloat16) * (size_t)D,
                                                  cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        auto proj_aux_t1 = [&](int N, int K_in, const __nv_bfloat16* A, const __nv_bfloat16* W_bf16,
                               const Qwen4Nvfp4Weight& W_fp4, __nv_bfloat16* C) {
            linear_proj_on_stream(1, N, K_in, A, W_bf16, W_fp4, C, aux_stream);
        };

        if (lw.is_linear) {
            Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
            if (lw.lin_in_proj_qkvz != nullptr || lw.lin_qkvz_fp4.fp4 != nullptr) {
                linear_proj(T, lin_conv_dim + val_dim, D, d_mixed, lw.lin_in_proj_qkvz, lw.lin_qkvz_fp4, d_lin_qkvz);
            } else {
                linear_proj(1, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkvz);
                linear_proj(1, val_dim,      D, d_mixed, lw.lin_in_proj_z,   lw.lin_z_fp4,   d_lin_qkvz + lin_conv_dim);
            }
            launch_qwen4_bf16_gemv(d_mixed, lw.lin_in_proj_ab, d_lin_ab, 2 * lin_vh_loc, D, aux_stream);
            launch_qwen4_causal_conv1d_silu(
                d_lin_qkvz, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], d_lin_qkv_conv,
                T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream);
            Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
            launch_qwen4_gated_delta_rule(
                d_lin_qkv_conv, d_lin_ab, d_lin_ab + lin_vh_loc, lw.lin_A_log, lw.lin_dt_bias,
                sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                T, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream);
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            launch_qwen4_rmsnorm_gated(
                d_lin_out, d_lin_qkvz + lin_conv_dim, lw.lin_norm_w, d_lin_out,
                lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream);
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
        } else {
            Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
            linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
            proj_aux_t1(kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
            proj_aux_t1(kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
            proj_aux_t1(idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);
            Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));

            Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_attn_qk_prep_decode_fp8_dpos(
                    d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate,
                    sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                    sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                    d_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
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
                cfg.indexer_compress_ratio, cfg.indexer_budget, cfg.rope_theta, cfg.rms_norm_eps, aux_stream);
            Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));

            int max_groups_stride = max_seq_len / cfg.indexer_compress_ratio + 2;
            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_sparse_attn_fp8_dpos(
                    d_attn_q, d_attn_gate,
                    sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                    sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel,
                    d_attn_part_o, d_attn_part_ml, d_attn_out,
                    1, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream);
            } else {
                launch_qwen4_sparse_attn_dpos(
                    d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel,
                    d_attn_part_o, d_attn_part_ml, d_attn_out,
                    1, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream);
            }

            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
        }

        if (use_coop_hc) {
            run_hc_coop(lw.mlp_hc, true, d_sub_out, nullptr, nullptr);
        } else {
            bool mlp_hc_x8 = fuse_hc_mxfp8 && (lw.mlp_hc.down_inj_mxfp8.fp8 != nullptr) && (lw.mlp_hc.up_fp4.fp4 != nullptr);
            allreduce_hc_inject_rmsnorm(d_sub_out, lw.mlp_hc.hc_norm,
                                        mlp_hc_x8 ? nullptr : d_hyper_norm, T,
                                        mlp_hc_x8 ? d_hc_x8 : nullptr,
                                        mlp_hc_x8 ? d_hc_sc8 : nullptr);
            run_hc_pre(lw.mlp_hc, true, true, mlp_hc_x8);
        }

        Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
        if (num_sms >= 128 && E <= 256 && (D % 8) == 0) {
            launch_qwen4_moe_router_fused_t1_coop(
                d_mixed, lw.moe_gate, d_router_logits, d_topk_ids, d_topk_weights,
                E, D, K, cfg.norm_topk_prob, stream);
        } else {
            gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
            launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, stream);
        }
        if (capture_imatrix && d_imatrix_moe) {
            launch_qwen4_imatrix_accum_bf16(d_mixed, d_imatrix_moe + static_cast<size_t>(l) * D, T, D, stream);
        }
        run_moe_layer(l, T, stream);

        if (lw.shared_gate_up_proj != nullptr || lw.shared_gate_up_fp4.fp4 != nullptr) {
            proj_aux_t1(2 * sh_inter, D, d_mixed, lw.shared_gate_up_proj, lw.shared_gate_up_fp4, d_shared_gate_up);
            launch_qwen4_swiglu_stacked(d_shared_gate_up, d_shared_gate, T, sh_inter, aux_stream);
        } else {
            proj_aux_t1(sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
            proj_aux_t1(sh_inter, D, d_mixed, lw.shared_up_proj,   lw.shared_up_fp4,   d_shared_up);
            launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, aux_stream);
        }
        launch_qwen4_bf16_gemv(d_mixed, lw.shared_expert_gate, d_shared_glogit, 1, D, aux_stream);
        proj_aux_t1(D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
        Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
        const __nv_bfloat16* next_norm_w = nullptr;
        if (l + 1 < end_l) {
            if (!layers[l + 1].ple.present) next_norm_w = layers[l + 1].attn_hc.hc_norm;
        } else if (allow_exit_norm_fusion) {
            if (end_l < cfg.num_hidden_layers) {
                if (!layers[end_l].ple.present) next_norm_w = layers[end_l].attn_hc.hc_norm;
            } else {
                next_norm_w = final_hc.hc_norm;
            }
        }
        if (use_coop_hc) {
            if (next_norm_w != nullptr) {
                pending_sub = d_sub_out;
                pending_sh = d_shared_out;
                pending_sh_g = d_shared_glogit;
            } else {
                allreduce_hc_inject_rmsnorm(d_sub_out, nullptr, nullptr, T,
                                            nullptr, nullptr, d_shared_out, d_shared_glogit);
                pending_sub = nullptr;
                pending_sh = nullptr;
                pending_sh_g = nullptr;
            }
        } else {
            bool next_hc_x8 = false;
            if (next_norm_w && fuse_hc_mxfp8 && l + 1 < cfg.num_hidden_layers && !layers[l + 1].ple.present) {
                next_hc_x8 = (layers[l + 1].attn_hc.down_inj_mxfp8.fp8 != nullptr) && (layers[l + 1].attn_hc.up_fp4.fp4 != nullptr);
            }
            allreduce_hc_inject_rmsnorm(d_sub_out, next_norm_w,
                                        next_hc_x8 ? nullptr : d_hyper_norm, T,
                                        next_hc_x8 ? d_hc_x8 : nullptr,
                                        next_hc_x8 ? d_hc_sc8 : nullptr,
                                        d_shared_out, d_shared_glogit);
            hc_norm_ready = (next_norm_w != nullptr);
            hc_mxfp8_ready = next_hc_x8;
        }
    }
    }; // end run_layer_range

    const size_t sd_bytes = sizeof(__nv_bfloat16) * (size_t)hc_D;
    if (seg_id == -1) {
        run_layer_range(0, cfg.num_hidden_layers, true);
    } else if (seg_id == 0) {
        const int cs = loop_host.cfg.core_start;
        const int ce = loop_host.cfg.core_end;
        run_layer_range(0, cs, false);
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_anchor, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));
        loop_cache_xfer_dpos(slot_id, false, false, false);
        run_layer_range(cs, ce, false);
        launch_qwen4_loop_hc_syndrome(d_hyper, d_loop_syndrome, 1, hc, D, stream);
        return;
    } else if (seg_id == 1 || seg_id == 2) {
        const int cs = loop_host.cfg.core_start;
        const int ce = loop_host.cfg.core_end;
        const int p_idx = seg_id - 1;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_s_prev, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));
        if (seg_id == 1) {
            loop_cache_xfer_dpos(slot_id, false, true, true);
        }
        loop_cache_xfer_dpos(slot_id, true, false, false);
        run_loop_entry(1, p_idx, d_loop_anchor, d_loop_s_prev, d_hyper);
        int seg_start = cs;
        for (size_t mi = 0; mi < loop_host.cfg.mixer_layers.size(); ++mi) {
            int m_lid = loop_host.cfg.mixer_layers[mi];
            if (m_lid < cs || m_lid >= ce) continue;
            if (m_lid > seg_start) run_layer_range(seg_start, m_lid, false);
            run_loop_mixer(1, p_idx, (int)mi, d_hyper, d_loop_s_prev);
            run_layer_range(m_lid, m_lid + 1, false);
            seg_start = m_lid + 1;
        }
        if (seg_start < ce) run_layer_range(seg_start, ce, false);
        if (seg_id == 1) {
            launch_qwen4_loop_hc_syndrome(d_hyper, d_loop_syndrome, 1, hc, D, stream);
        }
        return;
    } else if (seg_id == 4) {
        run_layer_range(loop_host.cfg.core_end, cfg.num_hidden_layers, true);
    }

    if (use_coop_hc) {
        run_hc_coop(final_hc, false, pending_sub, pending_sh, pending_sh_g);
    } else {
        run_hc_pre(final_hc, false, hc_norm_ready, hc_mxfp8_ready);
    }
    if (tp_rank == 0) {
        linear_proj(1, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        launch_qwen4_argmax(d_logits, cfg.vocab_size, d_argmax, stream);
    }
}

int32_t Qwen4Model::forward_and_greedy(const int32_t* h_tokens, int T, int start_pos, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardGreedy;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = T;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks);
    }
    bool slot_has_vision = (slot_id >= 0 && slot_id < (int)slots.size() &&
                            (slots[slot_id].vis_count > 0 || slots[slot_id].mrope_prompt_len > 0));
    bool graph_ok = (T == 1 && use_cuda_graph && !profile_stages && !capture_imatrix && !slot_has_vision &&
                     tp_comm.can_capture_graph(1, cfg.hidden_size));
    if (graph_ok) {
        ngram_observe(slot_id, start_pos, h_tokens, 1);
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (slot_id >= 0 && slot_id < (int)slot_prefilled_pos.size()) {
            slot_prefilled_pos[slot_id] = start_pos + 1;
        }
        if (loop_host.active()) {
            auto& lg = decode_loop_graphs[slot_id];
            if (!lg.ready) {
                auto cap = [&](int seg_id, cudaGraphExec_t& dst) {
                    cudaGraph_t graph = nullptr;
                    Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                    forward_decode_loop_segment_gpu(slot_id, seg_id);
                    Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                    Q4_CUDA_CHECK(cudaGraphInstantiate(&dst, graph, nullptr, nullptr, 0));
                    cudaGraphDestroy(graph);
                };
                cap(0, lg.g0);
                cap(1, lg.g1);
                if (loop_host.effective_passes >= 3) cap(2, lg.g2);
                cap(3, lg.grestore);
                cap(4, lg.gcoda);
                lg.ready = true;
            }
            Q4_CUDA_CHECK(cudaGraphLaunch(lg.g0, stream));
            if (loop_host.adaptive) {
                float syn1 = 0.0f;
                Q4_CUDA_CHECK(cudaMemcpyAsync(&syn1, d_loop_syndrome, sizeof(float), cudaMemcpyDeviceToHost, stream));
                Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
                if (syn1 <= loop_host.cfg.tau_p1) {
                    loop_stats.record(1);
                    Q4_CUDA_CHECK(cudaGraphLaunch(lg.gcoda, stream));
                } else {
                    Q4_CUDA_CHECK(cudaGraphLaunch(lg.g1, stream));
                    float syn2 = 0.0f;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(&syn2, d_loop_syndrome, sizeof(float), cudaMemcpyDeviceToHost, stream));
                    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
                    if (syn2 <= loop_host.cfg.tau_p2) {
                        loop_stats.record(2);
                        Q4_CUDA_CHECK(cudaGraphLaunch(lg.grestore, stream));
                        Q4_CUDA_CHECK(cudaGraphLaunch(lg.gcoda, stream));
                    } else {
                        loop_stats.record(3);
                        Q4_CUDA_CHECK(cudaGraphLaunch(lg.g2, stream));
                        Q4_CUDA_CHECK(cudaGraphLaunch(lg.grestore, stream));
                        Q4_CUDA_CHECK(cudaGraphLaunch(lg.gcoda, stream));
                    }
                }
            } else {
                Q4_CUDA_CHECK(cudaGraphLaunch(lg.g1, stream));
                if (loop_host.effective_passes >= 3) {
                    Q4_CUDA_CHECK(cudaGraphLaunch(lg.g2, stream));
                }
                loop_stats.record(loop_host.effective_passes);
                Q4_CUDA_CHECK(cudaGraphLaunch(lg.grestore, stream));
                Q4_CUDA_CHECK(cudaGraphLaunch(lg.gcoda, stream));
            }
        } else {
            if (!decode_graph_ready[slot_id]) {
                cudaGraph_t graph = nullptr;
                Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
                forward_decode_step_gpu(slot_id);
                Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                Q4_CUDA_CHECK(cudaGraphInstantiate(&decode_graphs[slot_id], graph, nullptr, nullptr, 0));
                cudaGraphDestroy(graph);
                decode_graph_ready[slot_id] = true;
            }
            Q4_CUDA_CHECK(cudaGraphLaunch(decode_graphs[slot_id], stream));
        }
        if (tp_rank != 0) {
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            return 0;
        }
        int32_t tok = 0;
        Q4_CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return tok;
    }

    if (stream_experts) {
        while (T > max_batch_tokens) {
            forward_hidden(h_tokens, max_batch_tokens, start_pos, slot_id);
            h_tokens += max_batch_tokens;
            start_pos += max_batch_tokens;
            T -= max_batch_tokens;
        }
    }
    forward_hidden(h_tokens, T, start_pos, slot_id);
    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return 0;
    }
    const __nv_bfloat16* last_h = d_mixed + (size_t)(T - 1) * cfg.hidden_size;
    cudaEvent_t h0 = nullptr, h1 = nullptr;
    if (profile_stages) { cudaEventCreate(&h0); cudaEventCreate(&h1); cudaEventRecord(h0, stream); }
    int32_t tok = 0;
    if (head_screen_state.active) {
        tok = compute_lm_head_greedy_screened(last_h);
    } else {
        compute_lm_head_logits(1, last_h, d_logits);
        launch_qwen4_argmax(d_logits, cfg.vocab_size, d_argmax, stream);
        Q4_CUDA_CHECK(cudaMemcpyAsync(&tok, d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (profile_stages) {
        cudaEventRecord(h1, stream); cudaEventSynchronize(h1);
        float ms = 0.0f; cudaEventElapsedTime(&ms, h0, h1); prof.head_ms += ms;
        cudaEventDestroy(h0); cudaEventDestroy(h1);
    }
    return tok;
}

void Qwen4Model::forward_logits(const int32_t* h_tokens, int T, int start_pos, std::vector<float>& h_logits, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardLogits;
        cmd.T = T;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = T;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks);
    }
    if (stream_experts) {
        while (T > max_batch_tokens) {
            forward_hidden(h_tokens, max_batch_tokens, start_pos, slot_id);
            h_tokens += max_batch_tokens;
            start_pos += max_batch_tokens;
            T -= max_batch_tokens;
        }
    }
    forward_hidden(h_tokens, T, start_pos, slot_id);
    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    const __nv_bfloat16* last_h = d_mixed + (size_t)(T - 1) * cfg.hidden_size;
    compute_lm_head_logits(1, last_h, d_logits);
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, cfg.vocab_size, stream);
    h_logits.resize(cfg.vocab_size);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_logits.data(), d_logits_f32, sizeof(float) * cfg.vocab_size, cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Qwen4Model::commit_dspark_context(int count, int start_pos, int slot_id, int aux_tok_offset) {
    if (!df2.loaded) {
        if (spec_ngram && slot_id >= 0 && slot_id < static_cast<int>(ngram_drafters.size())) {
            ngram_drafters[static_cast<size_t>(slot_id)].on_commit(start_pos, count);
        }
        return;
    }
    if (!d_aux_taps || count <= 0) return;
    df2.store_context_kv(d_aux_taps + (size_t)aux_tok_offset * cfg.hidden_size, max_batch_tokens, count, start_pos, slot_id);
}

int Qwen4Model::try_draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id) {
    if (num_draft <= 0 || !h_out_drafts) return 0;
    if (df2.loaded) {
        df2.use_cuda_graph = !user_no_graph;
        df2.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, nullptr, nullptr);
        return num_draft;
    }
    if (spec_ngram && slot_id >= 0 && slot_id < static_cast<int>(ngram_drafters.size())) {
        return ngram_drafters[static_cast<size_t>(slot_id)].try_draft(
            anchor_tok, anchor_pos, num_draft, h_out_drafts, /*allow_gate=*/true);
    }
    return 0;
}

void Qwen4Model::draft_tokens(int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
                              const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    if (df2.loaded) {
        df2.use_cuda_graph = !user_no_graph;
        df2.draft_tokens(anchor_tok, anchor_pos, num_draft, h_out_drafts, slot_id, sel_params, h_out_q);
        return;
    }
    if (spec_ngram && h_out_drafts && num_draft > 0 && slot_id >= 0 && slot_id < static_cast<int>(ngram_drafters.size())) {
        int got = ngram_drafters[static_cast<size_t>(slot_id)].try_draft(
            anchor_tok, anchor_pos, num_draft, h_out_drafts, /*allow_gate=*/false);
        const int32_t pad = (anchor_tok >= 0 && anchor_tok < cfg.vocab_size) ? anchor_tok : 0;
        for (int j = got; j < num_draft; ++j) h_out_drafts[j] = pad;
        if (h_out_q) {
            for (int j = 0; j < num_draft; ++j) {
                h_out_q[j] = DraftTokenDist{};
                h_out_q[j].ids[0] = h_out_drafts[j];
                h_out_q[j].probs[0] = 1.0f;
                h_out_q[j].count = 1;
                h_out_q[j].pre_conf = (j < got) ? 1.0f : 0.0f;
            }
        }
    }
}

void Qwen4Model::forward_verify_step_gpu(int slot_id, int L) {
    if (stream_experts) throw std::runtime_error("Qwen4: this path is not available while experts stream from storage");
    const int T = L;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    auto& sl = slots[slot_id];

    run_embed_lookup(h_active_tokens.data(), T);
    launch_qwen4_repeat_hc(d_embed, d_hyper, T, hc, D, stream);

    const bool fuse_hc_mxfp8 = false;
    uint8_t* const d_hc_x8 = nullptr;
    uint8_t* const d_hc_sc8 = nullptr;
    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject, bool norm_ready = false, bool mxfp8_ready = false) {
        (void)mxfp8_ready;
        if (!norm_ready) {
            launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
        }
        const bool hc_custom = (w.down_fp4.prequant || w.down_fp4.has_custom_gs || w.down_fp4.global_scale != 1.0f ||
                                w.up_fp4.prequant   || w.up_fp4.has_custom_gs   || w.up_fp4.global_scale != 1.0f);
        const bool hc_unit_fp4 = !hc_custom;
        const float hc_down_scale = (w.down_fp4.prequant || w.down_fp4.has_custom_gs || w.down_fp4.global_scale != 1.0f)
            ? w.down_fp4.global_scale : (1.0f / 128.0f);
        const float hc_up_scale = (w.up_fp4.prequant || w.up_fp4.has_custom_gs || w.up_fp4.global_scale != 1.0f)
            ? w.up_fp4.global_scale : (1.0f / 128.0f);
        if (w.down_fp4.fp4 && w.up_fp4.fp4 && hc_custom) {
            if (T <= 32 && cfg.hc_lowrank == 256) {
                launch_qwen4_hc_down_silu_inj_nvfp4(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    compute_inject ? w.block_inject_weight : nullptr,
                    d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream,
                    hc_down_scale);
                launch_qwen4_hc_up_mix_nvfp4(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, T, hc, cfg.hc_lowrank, D, stream,
                    hc_up_scale);
            } else {
                linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
                launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
                if (compute_inject) {
                    gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
                }
            }
        } else if (fast_fp8 && hc_unit_fp4 && w.down_fp4.fp4 && w.up_fp4.fp4 && cfg.hc_lowrank == 256 && T <= (num_sms >= 128 ? 64 : 32)) {
            if (has_blackwell_tc && T >= 8 && hc == 4 && hc_D == 8192) {
                launch_qwen4_hc_down_silu_w4a4_tc(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    d_hc_down, T, hc, cfg.hc_lowrank, hc_D, stream);
                if (compute_inject) {
                    gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
                }
            } else {
                launch_qwen4_hc_down_silu_inj_nvfp4(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    compute_inject ? w.block_inject_weight : nullptr,
                    d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream, hc_down_scale);
            }
            if (has_blackwell_tc && hc_unit_fp4 && T >= 8 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_nvfp4_tc(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, T, hc, cfg.hc_lowrank, D, stream);
            } else {
                launch_qwen4_hc_up_mix_nvfp4(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, T, hc, cfg.hc_lowrank, D, stream, hc_up_scale);
            }
        } else if (!fast_fp8 && w.input_mix_weight_down != nullptr && w.input_mix_weight_up != nullptr && cfg.hc_lowrank == 256 && T <= 8 && (hc_D % 8) == 0) {
            launch_qwen4_hc_down_silu_inj_bf16(
                d_hyper_norm, w.input_mix_weight_down,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream);
            launch_qwen4_hc_up_mix_bf16(
                d_hyper_norm, d_hc_down, w.input_mix_weight_up,
                d_mixed, T, hc, cfg.hc_lowrank, D, stream);
        } else if (compute_inject && w.down_inj_weight && T >= 32) {
            // Single GEMM for [down(256); block_inject(4)] — avoids reading 67 MB d_hyper_norm twice!
            int down_inj_stride = cfg.hc_lowrank + hc;
            if (fast_fp8 && has_blackwell_tc && w.down_inj_mxfp8.fp8 && T >= 64) {
                gemm_mxfp8(T, w.down_inj_mxfp8, d_hyper_norm, d_hc_up, false);
                down_inj_stride = w.down_inj_mxfp8.N_pad;
            } else {
                gemm_bf16(T, cfg.hc_lowrank + hc, hc_D, d_hyper_norm, w.down_inj_weight, d_hc_up);
            }
            launch_qwen4_hc_silu_scale_split_inj(
                d_hc_up, d_hc_down, d_hc_inj, T, cfg.hc_lowrank, hc, 1.0f / (float)hc, stream, down_inj_stride);
            if (fast_fp8 && has_blackwell_tc && w.up_fp4.fp4 && cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_nvfp4_tc(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_mixed,
                    T, hc, cfg.hc_lowrank, D, stream);
            } else if (cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_tc(d_hyper_norm, d_hc_down, w.input_mix_weight_up, d_mixed, T, hc, cfg.hc_lowrank, D, stream);
            } else {
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            }
        } else {
            linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
            launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
            if (fast_fp8 && has_blackwell_tc && w.up_fp4.global_scale == 1.0f && w.up_fp4.fp4 && T >= 32 && cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_nvfp4_tc(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_mixed,
                    T, hc, cfg.hc_lowrank, D, stream);
            } else if (w.input_mix_weight_up != nullptr && T >= 32 && cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_tc(d_hyper_norm, d_hc_down, w.input_mix_weight_up, d_mixed, T, hc, cfg.hc_lowrank, D, stream);
            } else {
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            }
            if (compute_inject) {
                gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
            }
        }
    };

    bool hc_norm_ready = false;
    bool hc_mxfp8_ready = false;
    for (int l = 0; l < cfg.num_hidden_layers; ++l) {
        const auto& lw = layers[l];
        if (lw.ple.present) {
            hc_norm_ready = false;
            hc_mxfp8_ready = false;
            run_ple_ngram_lookup_single(lw.ple, h_active_tokens.data(), T, slot_id);
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            int n_hc = T * hc_D;
            qwen4_bf16_add_inplace_kernel<<<(n_hc + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, n_hc);
            launch_qwen4_dilated_conv1d_silu_add(
                d_ple_gv_norm, d_hyper, lw.ple.conv1d_w, sl.ple_conv_state, d_hyper,
                T, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream, sl.verify_ple_conv_snaps);
        }

        run_hc_pre(lw.attn_hc, true, hc_norm_ready, hc_mxfp8_ready);
        hc_norm_ready = false;
        hc_mxfp8_ready = false;
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(dst, d_mixed, sizeof(__nv_bfloat16) * (size_t)T * D,
                                                  cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        if (lw.is_linear) {
            __nv_bfloat16* conv_dst = (!sl.verify_dn_qkv.empty()) ? sl.verify_dn_qkv[lw.linear_idx] : d_lin_qkv_conv;
            __nv_bfloat16* ab_dst   = (!sl.verify_dn_ab.empty())  ? sl.verify_dn_ab[lw.linear_idx]  : d_lin_ab;
            Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
            const bool has_qkvz_stacked = (lw.lin_in_proj_qkvz != nullptr || lw.lin_qkvz_fp4.fp4 != nullptr);
            __nv_bfloat16* p_qkv_v = d_lin_qkvz;
            __nv_bfloat16* p_z_v   = d_lin_qkvz + lin_conv_dim;
            int qkv_stride_v = lin_conv_dim + val_dim;
            int z_stride_v   = lin_conv_dim + val_dim;
            if (has_qkvz_stacked) {
                linear_proj(T, lin_conv_dim + val_dim, D, d_mixed, lw.lin_in_proj_qkvz, lw.lin_qkvz_fp4, d_lin_qkvz);
            } else {
                linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
                linear_proj(T, val_dim,      D, d_mixed, lw.lin_in_proj_z,   lw.lin_z_fp4,   d_lin_z);
                p_qkv_v = d_lin_qkv;
                p_z_v   = d_lin_z;
                qkv_stride_v = lin_conv_dim;
                z_stride_v   = val_dim;
            }
            if (T >= 2 && T <= 8 && (2 * lin_vh_loc) <= 256 && (D % 8) == 0) {
                launch_qwen4_bf16_gemm_small_mn(d_mixed, lw.lin_in_proj_ab, ab_dst, T, 2 * lin_vh_loc, D, aux_stream);
            } else {
                gemm_bf16(T, 2 * lin_vh_loc, D, d_mixed, lw.lin_in_proj_ab, ab_dst);
            }
            launch_qwen4_causal_conv1d_silu(
                p_qkv_v, lw.lin_conv1d_w, sl.lin_conv_state[lw.linear_idx], conv_dst,
                T, lin_conv_dim, cfg.linear_conv_kernel_dim, stream, sl.verify_conv_snaps[lw.linear_idx],
                /*x_row_stride=*/qkv_stride_v);
            Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
            launch_qwen4_gated_delta_rule(
                conv_dst, ab_dst, ab_dst + lin_vh_loc, lw.lin_A_log, lw.lin_dt_bias,
                sl.lin_ssm_state[lw.linear_idx], d_lin_out,
                T, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream,
                sl.verify_ssm_snaps[lw.linear_idx], /*snap_pre_only=*/!sl.verify_dn_qkv.empty(),
                /*ab_row_stride=*/2 * lin_vh_loc);
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            launch_qwen4_rmsnorm_gated(
                d_lin_out, p_z_v, lw.lin_norm_w, d_lin_out,
                T * lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream,
                /*z_tok_stride=*/z_stride_v, /*num_v_heads=*/lin_vh_loc);
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
        } else {
            if (fast_fp8 && !dense_nvfp4_prequant && !any_custom_gs_dense &&
                lw.attn_k_fp4.fp4 && !lw.attn_k_fp4.has_custom_gs &&
                lw.attn_v_fp4.fp4 && !lw.attn_v_fp4.has_custom_gs &&
                lw.idx_qk_fp4.fp4 && !lw.idx_qk_fp4.has_custom_gs && T <= 8) {
                Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
                Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
                linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
                launch_nvfp4_w4a16_gemm(d_mixed, lw.attn_k_fp4.fp4, lw.attn_k_fp4.sc, d_attn_k, nullptr, T, kv_dim, D, aux_stream);
                launch_nvfp4_w4a16_gemm(d_mixed, lw.attn_v_fp4.fp4, lw.attn_v_fp4.sc, d_attn_v, nullptr, T, kv_dim, D, aux_stream);
                launch_nvfp4_w4a16_gemm(d_mixed, lw.idx_qk_fp4.fp4, lw.idx_qk_fp4.sc, d_idx_qk, nullptr, T, idx_qk_dim, D, aux_stream);
                Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
                Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
            } else {
                linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
                linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);
            }

            Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_attn_qk_prep_fp8_dpos(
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
                cfg.indexer_compress_ratio, cfg.indexer_budget, cfg.rope_theta, cfg.rms_norm_eps, aux_stream,
                sl.verify_qsa_tail_snaps[lw.full_idx]);
            Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));

            int max_groups_stride = max_seq_len / cfg.indexer_compress_ratio + 2;
            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_sparse_attn_fp8_dpos(
                    d_attn_q, d_attn_gate,
                    sl.k_cache_fp8[lw.full_idx], sl.v_cache_fp8[lw.full_idx],
                    sl.k_scale[lw.full_idx], sl.v_scale[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel,
                    d_attn_part_o, d_attn_part_ml, d_attn_out,
                    T, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream);
            } else {
                launch_qwen4_sparse_attn_dpos(
                    d_attn_q, d_attn_gate, sl.k_cache[lw.full_idx], sl.v_cache[lw.full_idx],
                    d_idx_q, sl.idx_comp_k[lw.full_idx], d_qsa_scores, d_qsa_sel,
                    d_attn_part_o, d_attn_part_ml, d_attn_out,
                    T, d_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                    stream);
            }

            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
        }

        bool mlp_hc_x8 = fuse_hc_mxfp8 && (lw.mlp_hc.down_inj_mxfp8.fp8 != nullptr) && (lw.mlp_hc.up_fp4.fp4 != nullptr);
        allreduce_hc_inject_rmsnorm(d_sub_out, lw.mlp_hc.hc_norm,
                                    mlp_hc_x8 ? nullptr : d_hyper_norm, T,
                                    mlp_hc_x8 ? d_hc_x8 : nullptr,
                                    mlp_hc_x8 ? d_hc_sc8 : nullptr);
        run_hc_pre(lw.mlp_hc, true, true, mlp_hc_x8);

        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
        launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, aux_stream);
        run_moe_layer(l, T, aux_stream);

        if (lw.shared_gate_up_proj != nullptr || lw.shared_gate_up_fp4.fp4 != nullptr) {
            linear_proj(T, 2 * sh_inter, D, d_mixed, lw.shared_gate_up_proj, lw.shared_gate_up_fp4, d_shared_gate_up);
            launch_qwen4_swiglu_stacked(d_shared_gate_up, d_shared_gate, T, sh_inter, stream);
        } else {
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj,   lw.shared_up_fp4,   d_shared_up);
            launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
        }
        gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
        linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
        Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
        const __nv_bfloat16* next_norm_w = nullptr;
        if (l + 1 < cfg.num_hidden_layers) {
            if (!layers[l + 1].ple.present) next_norm_w = layers[l + 1].attn_hc.hc_norm;
        } else {
            next_norm_w = final_hc.hc_norm;
        }
        bool next_hc_x8 = false;
        if (next_norm_w && fuse_hc_mxfp8 && l + 1 < cfg.num_hidden_layers && !layers[l + 1].ple.present) {
            next_hc_x8 = (layers[l + 1].attn_hc.down_inj_mxfp8.fp8 != nullptr) && (layers[l + 1].attn_hc.up_fp4.fp4 != nullptr);
        }
        allreduce_hc_inject_rmsnorm(d_sub_out, next_norm_w,
                                    next_hc_x8 ? nullptr : d_hyper_norm, T,
                                    next_hc_x8 ? d_hc_x8 : nullptr,
                                    next_hc_x8 ? d_hc_sc8 : nullptr,
                                    d_shared_out, d_shared_glogit);
        hc_norm_ready = (next_norm_w != nullptr);
        hc_mxfp8_ready = next_hc_x8;
    }

    run_hc_pre(final_hc, false, hc_norm_ready, hc_mxfp8_ready);
    if (tp_size > 1) {
        linear_proj(T, vocab_count_loc, cfg.hidden_size, d_mixed, lm_head_w_loc, lm_head_fp4_loc, d_logits);
        launch_qwen4_argmax_val_batch(d_logits, T, vocab_count_loc, vocab_start_loc, d_verify_argmax_val, d_verify_argmax, stream);
    } else if (tp_rank == 0) {
        linear_proj(T, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        launch_qwen4_argmax_batch(d_logits, T, cfg.vocab_size, d_verify_argmax, stream);
    }
}

void Qwen4Model::forward_verify_greedy(const int32_t* h_tokens, int L, int start_pos, int32_t* h_out_tokens, int slot_id) {
    if (L <= 0) return;
    if (L == 1) {
        h_out_tokens[0] = forward_and_greedy(h_tokens, 1, start_pos, slot_id);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardVerifyGreedy;
        cmd.T = L;
        cmd.L = L;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = L;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks);
    }
    auto& sl = slots[slot_id];
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist_pre, sl.ple_tok_hist, sizeof(int64_t) * (cfg.ngram_size - 1), cudaMemcpyDeviceToDevice, stream));
    if (slot_id >= 0 && slot_id < (int)h_ple_tok_hist.size()) {
        h_ple_tok_hist_pre[slot_id] = (stream_experts && (size_t)slot_id < xstream.ple_hist.size())
            ? xstream.ple_hist[(size_t)slot_id] : h_ple_tok_hist[slot_id];
    }
    sl.last_verify_L = L;
    for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[i];

    bool graph_ok = (use_cuda_graph && !profile_stages && !loop_host.active() && sl.mrope_prompt_len == 0 && L >= 2 && L <= 8 &&
                     tp_comm.can_capture_graph(L, cfg.hidden_size));
    if (graph_ok) {
        ngram_observe(slot_id, start_pos, h_tokens, L);
        sl.verify_ssm_replay = !sl.verify_dn_qkv.empty();
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * L, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!verify_graphs[slot_id][L]) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_verify_step_gpu(slot_id, L);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&verify_graphs[slot_id][L], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(verify_graphs[slot_id][L], stream));
        if (tp_size > 1) {
            struct ArgmaxPair { float val; int32_t idx; };
            float h_vals[8];
            int32_t h_ids[8];
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_vals, d_verify_argmax_val, sizeof(float) * L, cudaMemcpyDeviceToHost, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_ids, d_verify_argmax, sizeof(int32_t) * L, cudaMemcpyDeviceToHost, stream));
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            ArgmaxPair loc[8], peer[8];
            for (int j = 0; j < L; ++j) { loc[j].val = h_vals[j]; loc[j].idx = h_ids[j]; }
            if (tp_rank == 0) {
                tp_comm.ctrl.recv_from_worker(0, peer, sizeof(ArgmaxPair) * L);
                for (int j = 0; j < L; ++j) {
                    bool loc_wins = (loc[j].val > peer[j].val) ||
                                    (loc[j].val == peer[j].val && loc[j].idx < peer[j].idx);
                    h_out_tokens[j] = loc_wins ? loc[j].idx : peer[j].idx;
                }
            } else {
                tp_comm.ctrl.send_to_master(loc, sizeof(ArgmaxPair) * L);
            }
            return;
        }
        if (tp_rank == 0) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * L, cudaMemcpyDeviceToHost, stream));
        }
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    sl.verify_ssm_replay = (!sl.verify_dn_qkv.empty() && L <= 8);

    forward_hidden(h_tokens, L, start_pos, slot_id, true);
    if (tp_rank == 0) {
        if (head_screen_state.active) {
            for (int j = 0; j < L; ++j) {
                h_out_tokens[j] = compute_lm_head_greedy_screened(d_mixed + (size_t)j * cfg.hidden_size);
            }
        } else {
            compute_lm_head_logits(L, d_mixed, d_logits);
            launch_qwen4_argmax_batch(d_logits, L, cfg.vocab_size, d_verify_argmax, stream);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * L, cudaMemcpyDeviceToHost, stream));
        }
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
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
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardVerifySampled;
        cmd.T = L;
        cmd.L = L;
        cmd.start_pos = start_pos;
        cmd.slot_id = slot_id;
        cmd.n_toks = L;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks);
    }
    auto& sl = slots[slot_id];
    Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist_pre, sl.ple_tok_hist, sizeof(int64_t) * (cfg.ngram_size - 1), cudaMemcpyDeviceToDevice, stream));
    if (slot_id >= 0 && slot_id < (int)h_ple_tok_hist.size()) {
        h_ple_tok_hist_pre[slot_id] = (stream_experts && (size_t)slot_id < xstream.ple_hist.size())
            ? xstream.ple_hist[(size_t)slot_id] : h_ple_tok_hist[slot_id];
    }
    sl.last_verify_L = L;
    for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[i];

    bool graph_ok = (use_cuda_graph && !profile_stages && !loop_host.active() && sl.mrope_prompt_len == 0 && L >= 2 && L <= 8 &&
                     tp_comm.can_capture_graph(L, cfg.hidden_size));
    if (graph_ok) {
        ngram_observe(slot_id, start_pos, h_tokens, L);
        sl.verify_ssm_replay = !sl.verify_dn_qkv.empty();
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * L, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        if (!verify_graphs[slot_id][L]) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_verify_step_gpu(slot_id, L);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&verify_graphs[slot_id][L], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(verify_graphs[slot_id][L], stream));
        if (tp_size > 1 && tp_rank == 0) {
            // Graph computed sharded [L, vocab_count_loc] logits; materialize full [L, vocab_size] for sampled verify
            linear_proj(L, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
        }
    } else if (head_screen_state.active && tp_size == 1 && cfg.final_logit_softcapping == 0.0f) {
        // SPEC-21 + SPEC-20C: 100% lossless certified screened verification for temp > 0 (and think/DRY),
        // avoiding L * 970 MiB PCIe BF16 streaming and early-stopping on first rejection for deterministic drafts.
        sl.verify_ssm_replay = (!sl.verify_dn_qkv.empty() && L <= 8);
        forward_hidden(h_tokens, L, start_pos, slot_id, /*save_verify_snaps=*/L > 1);

        SpecVerifyResult res{};
        const int num_draft = L - 1;
        ThinkingBudgetTracker local_think = think_tracker ? *think_tracker : ThinkingBudgetTracker{};
        const bool use_think_bias = (local_think.budget > 0 && local_think.end_message_id >= 0);
        const int dry_arm_at = (dry_tracker != nullptr && num_draft > 0)
            ? dry_tracker->first_armed_prefix(h_tokens + 1, num_draft)
            : ((dry_tracker != nullptr && dry_tracker->is_armed()) ? 0 : -1);
        const bool use_dry = (dry_arm_at >= 0);

        if (temp <= 0.0f && !use_think_bias && !use_dry) {
            for (int i = 0; i < num_draft; ++i) {
                int32_t t = compute_lm_head_greedy_screened(d_mixed + (size_t)i * cfg.hidden_size);
                if (t == h_tokens[i + 1]) {
                    ++res.accepted;
                } else {
                    res.next_token = t;
                    return res;
                }
            }
            res.next_token = compute_lm_head_greedy_screened(d_mixed + (size_t)num_draft * cfg.hidden_size);
            return res;
        }

        auto get_row_dist = [&](int row_idx, int32_t btok, float bval,
                                const std::vector<std::pair<int32_t, float>>* dp,
                                std::vector<std::pair<double, int32_t>>& out_dist) {
            const __nv_bfloat16* row_h = d_mixed + (size_t)row_idx * cfg.hidden_size;
            if (temp <= 0.0f) {
                if (btok < 0 && dp == nullptr) {
                    int32_t t = compute_lm_head_greedy_screened(row_h);
                    out_dist.assign(1, {1.0, t});
                    return;
                }
            } else {
                if (compute_lm_head_sampled_screened_dist(
                        row_h, temp, top_p, btok, bval, top_k, min_p, dp, out_dist)) {
                    return;
                }
            }
            // Fail-closed exact single-row BF16 fallback (untouched RNG)
            compute_lm_head_logits(1, row_h, d_logits);
            launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, cfg.vocab_size, stream);
            h_verify_logits_f32.resize((size_t)cfg.vocab_size);
            Q4_CUDA_CHECK(cudaMemcpyAsync(h_verify_logits_f32.data(), d_logits_f32,
                                          sizeof(float) * (size_t)cfg.vocab_size, cudaMemcpyDeviceToHost, stream));
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            out_dist = build_filtered_distribution(
                h_verify_logits_f32.data(), cfg.vocab_size, temp, top_p, 0.0f,
                btok, bval, top_k, min_p, dp);
        };

        std::vector<std::pair<int32_t, float>> dry_pens;
        if (draft_dists && (int)draft_dists->size() >= num_draft) {
            std::vector<std::vector<std::pair<double, int32_t>>> target_dists((size_t)num_draft + 1);
            for (int i = 0; i <= num_draft; ++i) {
                float bval = use_think_bias ? local_think.end_message_bias() : 0.0f;
                int32_t btok = (bval > 0.0f) ? local_think.end_message_id : -1;
                const std::vector<std::pair<int32_t, float>>* dp = nullptr;
                if (use_dry && i >= dry_arm_at) {
                    dry_tracker->compute_penalties(h_tokens + 1, i, dry_pens, true);
                    if (!dry_pens.empty()) dp = &dry_pens;
                }
                get_row_dist(i, btok, bval, dp, target_dists[(size_t)i]);
                if (use_think_bias && i < num_draft) local_think.on_token(h_tokens[i + 1]);
            }
            return speculative_block_verify_distributions(target_dists, *draft_dists, h_tokens + 1, num_draft, rng);
        }

        std::vector<std::pair<double, int32_t>> p_i;
        for (int i = 0; i < num_draft; ++i) {
            float bval = use_think_bias ? local_think.end_message_bias() : 0.0f;
            int32_t btok = (bval > 0.0f) ? local_think.end_message_id : -1;
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (use_dry && i >= dry_arm_at) {
                dry_tracker->compute_penalties(h_tokens + 1, i, dry_pens, true);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            get_row_dist(i, btok, bval, dp, p_i);
            int32_t tok = 0;
            if (speculative_accept_or_resample(p_i, h_tokens[i + 1], nullptr, rng, tok)) {
                ++res.accepted;
                if (use_think_bias) local_think.on_token(h_tokens[i + 1]);
            } else {
                res.next_token = tok;
                return res;
            }
        }
        float bval_k = use_think_bias ? local_think.end_message_bias() : 0.0f;
        int32_t btok_k = (bval_k > 0.0f) ? local_think.end_message_id : -1;
        const std::vector<std::pair<int32_t, float>>* dp_k = nullptr;
        if (use_dry && num_draft >= dry_arm_at) {
            dry_tracker->compute_penalties(h_tokens + 1, num_draft, dry_pens, true);
            if (!dry_pens.empty()) dp_k = &dry_pens;
        }
        get_row_dist(num_draft, btok_k, bval_k, dp_k, p_i);
        res.next_token = sample_from_distribution(p_i, rng);
        return res;
    } else {
        sl.verify_ssm_replay = (!sl.verify_dn_qkv.empty() && L <= 8);
        forward_hidden(h_tokens, L, start_pos, slot_id, true);
        if (tp_rank == 0) {
            compute_lm_head_logits(L, d_mixed, d_logits);
        }
    }

    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return SpecVerifyResult{};
    }

    int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
    std::vector<SparseDryEntry> h_dry_entries;
    const bool dry_packed = (L <= kSampledVerifyMaxRows)
        ? pack_sparse_dry_block(dry_tracker, h_tokens + 1, L - 1, 0, h_dry_offsets, h_dry_entries)
        : false;
    const bool force_cpu = (min_p > 0.0f) || !dry_packed || (L > kSampledVerifyMaxRows);
    if (!force_cpu) {
        SampledVerifyExtractArgs args{};
        fill_verify_row_args(args, 0, L - 1, h_tokens + 1, temp, top_p, think_tracker, top_k);
        const SparseDryEntry* dry_ent_ptr = nullptr;
        const int32_t* dry_off_ptr = nullptr;
        if (!h_dry_entries.empty()) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_dry_entries, h_dry_entries.data(),
                                          h_dry_entries.size() * sizeof(SparseDryEntry),
                                          cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_dry_offsets, h_dry_offsets,
                                          (size_t)(L + 1) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
            dry_ent_ptr = d_dry_entries;
            dry_off_ptr = d_dry_offsets;
        }
        launch_sampled_verify_extract_bf16(
            d_logits, d_sampled_summaries, d_sampled_cands,
            L, 0, cfg.vocab_size, 0, cfg.vocab_size,
            0.0f, args, stream, dry_ent_ptr, dry_off_ptr);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_sampled_sums_pin, d_sampled_summaries,
                                      (size_t)L * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_sampled_cands_pin, d_sampled_cands,
                                      (size_t)L * kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

        SpecVerifyResult res{};
        if (speculative_verify_from_shards(
                h_sampled_sums_pin, h_sampled_cands_pin, 1, L, 0, L - 1,
                cfg.vocab_size, h_tokens + 1, temp, top_p, rng, res, top_k, draft_dists)) {
            return res;
        }
    }

    size_t n_logits = (size_t)L * (size_t)cfg.vocab_size;
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);
    h_verify_logits_f32.resize(n_logits);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_verify_logits_f32.data(), d_logits_f32,
                                  sizeof(float) * n_logits, cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

    return speculative_verify_sequence(
        h_verify_logits_f32.data(), L - 1, cfg.vocab_size, h_tokens + 1,
        temp, top_p, rng, 0.0f, draft_dists, think_tracker, top_k, min_p, dry_tracker);
}

void Qwen4Model::rollback_conv_states(int accepted_len, int slot_id) {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::RollbackConv;
        cmd.slot_id = slot_id;
        cmd.extra = accepted_len;
        q4_bcast_cmd(tp_comm, cmd);
    }
    auto& sl = slots[slot_id];
    if (accepted_len <= 0 || accepted_len >= sl.last_verify_L) return;
    int idx = accepted_len - 1;
    int lin_conv_dim = lin_conv_dim_loc;
    size_t conv_one = sizeof(__nv_bfloat16) * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim;
    int ssm_elems = lin_vh_loc * cfg.linear_key_head_dim * cfg.linear_value_head_dim;
    auto run_rollback_gpu = [&]() {
        for (size_t i = 0; i < sl.lin_conv_state.size(); ++i) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_conv_state[i], sl.verify_conv_snaps[i] + (size_t)idx * (cfg.linear_conv_kernel_dim - 1) * lin_conv_dim,
                                          conv_one, cudaMemcpyDeviceToDevice, stream));
            if (sl.verify_ssm_replay && i < sl.verify_dn_qkv.size()) {
                const Qwen4LayerWeights* lw_lin = nullptr;
                for (const auto& lw : layers) {
                    if (lw.is_linear && lw.linear_idx == (int)i) { lw_lin = &lw; break; }
                }
                launch_qwen4_gated_delta_rule_replay(
                    sl.verify_dn_qkv[i], sl.verify_dn_ab[i],
                    lw_lin->lin_A_log, lw_lin->lin_dt_bias,
                    sl.verify_ssm_snaps[i], sl.lin_ssm_state[i],
                    accepted_len, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream);
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(sl.lin_ssm_state[i], sl.verify_ssm_snaps[i] + (size_t)idx * ssm_elems,
                                              sizeof(float) * ssm_elems, cudaMemcpyDeviceToDevice, stream));
            }
        }
        size_t qsa_tail_one = sizeof(__nv_bfloat16) * cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        for (size_t i = 0; i < sl.idx_k_tail.size() && i < sl.verify_qsa_tail_snaps.size(); ++i) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                sl.idx_k_tail[i],
                sl.verify_qsa_tail_snaps[i] + (size_t)idx * cfg.indexer_compress_ratio * cfg.indexer_head_dim,
                qsa_tail_one, cudaMemcpyDeviceToDevice, stream));
        }
        int ple_conv_state_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        int hc_D = cfg.hc_count * cfg.hidden_size;
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_conv_state, sl.verify_ple_conv_snaps + (size_t)idx * ple_conv_state_len * hc_D,
                                      sizeof(__nv_bfloat16) * ple_conv_state_len * hc_D, cudaMemcpyDeviceToDevice, stream));
    };
    if (use_cuda_graph && sl.verify_ssm_replay && slot_id >= 0 && slot_id < (int)rollback_graphs.size() &&
        accepted_len >= 1 && accepted_len <= 7) {
        if (!rollback_graphs[slot_id][accepted_len]) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_rollback_gpu();
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&rollback_graphs[slot_id][accepted_len], graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(rollback_graphs[slot_id][accepted_len], stream));
    } else {
        run_rollback_gpu();
    }
    // Recompute exact 2-token PLE history after `accepted_len` tokens (GPU + host NVMe/stream PLE mirrors)
    if (accepted_len >= 2) {
        sl.h_ple_hist_pre[0] = sl.h_verify_tokens[accepted_len - 2];
        sl.h_ple_hist_pre[1] = sl.h_verify_tokens[accepted_len - 1];
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist, sl.h_ple_hist_pre, sizeof(int64_t) * 2, cudaMemcpyHostToDevice, stream));
        if (slot_id >= 0 && slot_id < (int)h_ple_tok_hist.size()) {
            h_ple_tok_hist[slot_id] = { sl.h_ple_hist_pre[0], sl.h_ple_hist_pre[1] };
        }
        if (slot_id >= 0 && (size_t)slot_id < xstream.ple_hist.size()) {
            xstream.ple_hist[(size_t)slot_id] = { sl.h_ple_hist_pre[0], sl.h_ple_hist_pre[1] };
        }
    } else {
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist, sl.ple_tok_hist_pre + 1, sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
        sl.h_ple_hist_pre[1] = sl.h_verify_tokens[0];
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist + 1, &sl.h_ple_hist_pre[1], sizeof(int64_t), cudaMemcpyHostToDevice, stream));
        if (slot_id >= 0 && slot_id < (int)h_ple_tok_hist.size()) {
            h_ple_tok_hist[slot_id] = { h_ple_tok_hist_pre[slot_id][1], sl.h_ple_hist_pre[1] };
        }
        if (slot_id >= 0 && (size_t)slot_id < xstream.ple_hist.size()) {
            const int64_t prev1 = (slot_id < (int)h_ple_tok_hist_pre.size())
                ? h_ple_tok_hist_pre[slot_id][1] : (int64_t)cfg.eos_token_id;
            xstream.ple_hist[(size_t)slot_id] = { prev1, sl.h_ple_hist_pre[1] };
        }
    }
}

void Qwen4Model::forward_batch_hidden(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, bool save_verify_snaps) {
    last_batch_decode_slots.clear();
    const int T = B * L;
    const int n_lin = cfg.num_linear_layers();
    const int n_full = cfg.num_full_layers();

    // Upload tokens, positions, and per-slot pointer tables in one shot (using pre-allocated host buffers)
    if (spec_ngram && !df2.loaded) {
        for (int b = 0; b < B; ++b) {
            ngram_observe(h_slots[b], h_positions[b], h_tokens + (size_t)b * L, L);
        }
    }
    h_active_tokens.assign(h_tokens, h_tokens + T);
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * T, cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos, h_positions, sizeof(int32_t) * B, cudaMemcpyHostToDevice, stream));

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
        if (save_verify_snaps && L > 1 && !sl.verify_ssm_snaps.empty() && sl.verify_ssm_snap_cap < L - 1) {
            throw std::runtime_error("Qwen4Model: forward_batch_hidden verify_ssm_snaps capacity exceeded");
        }
        if (h_positions[b] + L > cfg.indexer_budget) all_dense_attn = false;
        h_batch_ple_hist_ptrs[b] = sl.ple_tok_hist;
        h_batch_ple_conv_ptrs[b] = sl.ple_conv_state;
        h_batch_ple_snap_ptrs[b] = save_verify_snaps ? sl.verify_ple_conv_snaps : nullptr;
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
                h_batch_k_scale_ptrs[i * max_slots + b] = sl.k_scale[i];
                h_batch_v_scale_ptrs[i * max_slots + b] = sl.v_scale[i];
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

    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_hist_ptrs, h_batch_ple_hist_ptrs.data(), sizeof(int64_t*) * B, cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_conv_ptrs, h_batch_ple_conv_ptrs.data(), sizeof(__nv_bfloat16*) * B, cudaMemcpyHostToDevice, stream));
    if (save_verify_snaps) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_snap_ptrs, h_batch_ple_snap_ptrs.data(), sizeof(__nv_bfloat16*) * B, cudaMemcpyHostToDevice, stream));
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_conv_ptrs, h_conv_ptrs.data(), sizeof(__nv_bfloat16*) * h_conv_ptrs.size(), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ssm_ptrs, h_ssm_ptrs.data(), sizeof(float*) * h_ssm_ptrs.size(), cudaMemcpyHostToDevice, stream));
    if (kv_dtype == KvDtype::FP8) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_fp8_ptrs, h_batch_k_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_k_fp8_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_fp8_ptrs, h_batch_v_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_v_fp8_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_scale_ptrs, h_batch_k_scale_ptrs.data(), sizeof(float*) * h_batch_k_scale_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_scale_ptrs, h_batch_v_scale_ptrs.data(), sizeof(float*) * h_batch_v_scale_ptrs.size(), cudaMemcpyHostToDevice, stream));
    } else {
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_ptrs, h_k_ptrs.data(), sizeof(__nv_bfloat16*) * h_k_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_ptrs, h_v_ptrs.data(), sizeof(__nv_bfloat16*) * h_v_ptrs.size(), cudaMemcpyHostToDevice, stream));
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_tail_ptrs, h_qsa_tail_ptrs.data(), sizeof(__nv_bfloat16*) * h_qsa_tail_ptrs.size(), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_comp_ptrs, h_qsa_comp_ptrs.data(), sizeof(__nv_bfloat16*) * h_qsa_comp_ptrs.size(), cudaMemcpyHostToDevice, stream));
    if (save_verify_snaps) {
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_conv_snap_ptrs, h_conv_snap_ptrs.data(), sizeof(__nv_bfloat16*) * h_conv_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ssm_snap_ptrs, h_ssm_snap_ptrs.data(), sizeof(float*) * h_ssm_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_snap_ptrs, h_qsa_snap_ptrs.data(), sizeof(__nv_bfloat16*) * h_qsa_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
    }

    forward_batch_hidden_gpu(B, L, save_verify_snaps, all_dense_attn, h_slots, h_positions);
}

void Qwen4Model::forward_batch_hidden_gpu(
    int B, int L, bool save_verify_snaps, bool all_dense_attn,
    const int32_t* h_slots, const int32_t* h_positions) {
    if (stream_experts) throw std::runtime_error("Qwen4: this path is not available while experts stream from storage");
    const int T = B * L;
    const int D = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int hc_D = hc * D;
    const int E = cfg.num_experts;
    const int K = cfg.num_experts_per_tok;
    const int sh_inter = sh_inter_loc;
    const int lin_conv_dim = lin_conv_dim_loc;
    const int val_dim = val_dim_loc;
    const int q_dim = q_dim_loc;
    const int kv_dim = kv_dim_loc;
    const int idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;

    run_embed_lookup(h_active_tokens.data(), T);
    launch_qwen4_repeat_hc(d_embed, d_hyper, T, hc, D, stream);

    const int T_pad16 = ((T + 15) / 16) * 16;
    uint8_t* const d_hc_x8  = reinterpret_cast<uint8_t*>(d_hyper_norm);
    uint8_t* const d_hc_sc8 = d_hc_x8 + (((size_t)T_pad16 * hc_D + 255) & ~size_t(255));
    const bool fuse_hc_mxfp8 = (fast_fp8 && has_blackwell_tc && T >= (num_sms >= 128 ? 128 : 64) && D == 2048);

    auto run_hc_pre = [&](const Qwen4HCWeights& w, bool compute_inject, bool norm_ready = false, bool mxfp8_ready = false) {
        if (!norm_ready) {
            launch_qwen4_rmsnorm(d_hyper, w.hc_norm, d_hyper_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
        }
        const bool hc_custom = (w.down_fp4.prequant || w.down_fp4.has_custom_gs || w.down_fp4.global_scale != 1.0f ||
                                w.up_fp4.prequant   || w.up_fp4.has_custom_gs   || w.up_fp4.global_scale != 1.0f);
        const bool hc_unit_fp4 = !hc_custom;
        const float hc_down_scale = (w.down_fp4.prequant || w.down_fp4.has_custom_gs || w.down_fp4.global_scale != 1.0f)
            ? w.down_fp4.global_scale : (1.0f / 128.0f);
        const float hc_up_scale = (w.up_fp4.prequant || w.up_fp4.has_custom_gs || w.up_fp4.global_scale != 1.0f)
            ? w.up_fp4.global_scale : (1.0f / 128.0f);
        if (w.down_fp4.fp4 && w.up_fp4.fp4 && hc_custom) {
            if (T <= 32 && cfg.hc_lowrank == 256) {
                launch_qwen4_hc_down_silu_inj_nvfp4(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    compute_inject ? w.block_inject_weight : nullptr,
                    d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream,
                    hc_down_scale);
                launch_qwen4_hc_up_mix_nvfp4(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, T, hc, cfg.hc_lowrank, D, stream,
                    hc_up_scale);
            } else {
                linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
                launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
                if (compute_inject) {
                    gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
                }
            }
        } else if (fast_fp8 && hc_unit_fp4 && w.down_fp4.fp4 && w.up_fp4.fp4 && cfg.hc_lowrank == 256 && T <= (num_sms >= 128 ? 64 : 32)) {
            if (has_blackwell_tc && T >= 8 && hc == 4 && hc_D == 8192) {
                launch_qwen4_hc_down_silu_w4a4_tc(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    d_hc_down, T, hc, cfg.hc_lowrank, hc_D, stream);
                if (compute_inject) {
                    gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
                }
            } else {
                launch_qwen4_hc_down_silu_inj_nvfp4(
                    d_hyper_norm, w.down_fp4.fp4, w.down_fp4.sc,
                    compute_inject ? w.block_inject_weight : nullptr,
                    d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream, hc_down_scale);
            }
            if (has_blackwell_tc && hc_unit_fp4 && T >= 8 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_nvfp4_tc(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, T, hc, cfg.hc_lowrank, D, stream);
            } else {
                launch_qwen4_hc_up_mix_nvfp4(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc,
                    d_mixed, T, hc, cfg.hc_lowrank, D, stream, hc_up_scale);
            }
        } else if (!fast_fp8 && w.input_mix_weight_down != nullptr && w.input_mix_weight_up != nullptr && cfg.hc_lowrank == 256 && T <= 8 && (hc_D % 8) == 0) {
            launch_qwen4_hc_down_silu_inj_bf16(
                d_hyper_norm, w.input_mix_weight_down,
                compute_inject ? w.block_inject_weight : nullptr,
                d_hc_down, d_hc_inj, T, hc, cfg.hc_lowrank, hc_D, stream);
            launch_qwen4_hc_up_mix_bf16(
                d_hyper_norm, d_hc_down, w.input_mix_weight_up,
                d_mixed, T, hc, cfg.hc_lowrank, D, stream);
        } else if (compute_inject && w.down_inj_weight && T >= 32) {
            // Single GEMM for [down(256); block_inject(4)] — avoids reading 67 MB d_hyper_norm twice!
            int down_inj_stride = cfg.hc_lowrank + hc;
            if (fast_fp8 && has_blackwell_tc && w.down_inj_mxfp8.fp8 && T >= 64) {
                gemm_mxfp8(T, w.down_inj_mxfp8, d_hyper_norm, d_hc_up, mxfp8_ready,
                           mxfp8_ready ? d_hc_x8 : nullptr, mxfp8_ready ? d_hc_sc8 : nullptr);
                down_inj_stride = w.down_inj_mxfp8.N_pad;
            } else {
                gemm_bf16(T, cfg.hc_lowrank + hc, hc_D, d_hyper_norm, w.down_inj_weight, d_hc_up);
            }
            launch_qwen4_hc_silu_scale_split_inj(
                d_hc_up, d_hc_down, d_hc_inj, T, cfg.hc_lowrank, hc, 1.0f / (float)hc, stream, down_inj_stride);
            if (fast_fp8 && has_blackwell_tc && w.up_fp4.fp4 && cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_nvfp4_tc(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_mixed,
                    T, hc, cfg.hc_lowrank, D, stream,
                    nullptr, nullptr,
                    mxfp8_ready ? d_hc_x8 : nullptr,
                    mxfp8_ready ? d_hc_sc8 : nullptr);
            } else if (cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_tc(d_hyper_norm, d_hc_down, w.input_mix_weight_up, d_mixed, T, hc, cfg.hc_lowrank, D, stream);
            } else {
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            }
        } else {
            linear_proj(T, cfg.hc_lowrank, hc_D, d_hyper_norm, w.input_mix_weight_down, w.down_fp4, d_hc_down);
            launch_qwen4_hc_silu_scale(d_hc_down, T * cfg.hc_lowrank, 1.0f / (float)hc, stream);
            if (fast_fp8 && has_blackwell_tc && w.up_fp4.global_scale == 1.0f && w.up_fp4.fp4 && T >= 32 && cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_nvfp4_tc(
                    d_hyper_norm, d_hc_down, w.up_fp4.fp4, w.up_fp4.sc, d_mixed,
                    T, hc, cfg.hc_lowrank, D, stream,
                    nullptr, nullptr,
                    mxfp8_ready ? d_hc_x8 : nullptr,
                    mxfp8_ready ? d_hc_sc8 : nullptr);
            } else if (w.input_mix_weight_up != nullptr && T >= 32 && cfg.hc_lowrank == 256 && hc == 4 && (D & 63) == 0) {
                launch_qwen4_hc_up_mix_tc(d_hyper_norm, d_hc_down, w.input_mix_weight_up, d_mixed, T, hc, cfg.hc_lowrank, D, stream);
            } else {
                linear_proj(T, hc_D, cfg.hc_lowrank, d_hc_down, w.input_mix_weight_up, w.up_fp4, d_hc_up);
                launch_qwen4_hc_mix(d_hyper_norm, d_hc_up, d_mixed, T, hc, D, stream);
            }
            if (compute_inject) {
                gemm_bf16(T, hc, hc_D, d_hyper_norm, w.block_inject_weight, d_hc_inj);
            }
        }
    };

    bool hc_norm_ready = false;
    bool hc_mxfp8_ready = false;
    auto run_layer_range = [&](int start_l, int end_l, bool allow_exit_norm_fusion) {
    for (int l = start_l; l < end_l; ++l) {
        const auto& lw = layers[l];

        if (lw.ple.present) {
            hc_norm_ready = false;
            hc_mxfp8_ready = false;
            run_ple_ngram_lookup_batch(lw.ple, h_active_tokens.data(), h_slots, B, L);
            linear_proj(T, hc_D, cfg.ple_embed_dim, d_ple_emb, lw.ple.key_proj, lw.ple.key_proj_fp4, d_ple_key);
            launch_qwen4_rmsnorm(d_ple_key, lw.ple.norm_key, d_ple_key, T, hc_D, D, cfg.rms_norm_eps, stream);
            linear_proj(T, D, cfg.ple_embed_dim, d_ple_emb, lw.ple.value_proj, lw.ple.value_proj_fp4, d_ple_val);
            launch_qwen4_rmsnorm(d_hyper, lw.ple.norm_query, d_ple_qnorm, T, hc_D, D, cfg.rms_norm_eps, stream);
            launch_qwen4_ple_gate(d_ple_key, d_ple_qnorm, d_ple_val, d_ple_gv, T, hc, D, stream);
            launch_qwen4_rmsnorm(d_ple_gv, lw.ple.norm_conv, d_ple_gv_norm, T, hc_D, D, cfg.rms_norm_eps, stream);
            int n_hc = T * hc_D;
            qwen4_bf16_add_inplace_kernel<<<(n_hc + 255) / 256, 256, 0, stream>>>(d_hyper, d_ple_gv, n_hc);
            launch_qwen4_dilated_conv1d_silu_add_batch(
                d_ple_gv_norm, d_hyper, lw.ple.conv1d_w, d_batch_ple_conv_ptrs, d_hyper,
                B, L, hc_D, cfg.ple_conv_kernel_size, cfg.ngram_size, stream,
                save_verify_snaps ? d_batch_ple_snap_ptrs : nullptr);
        }

        run_hc_pre(lw.attn_hc, true, hc_norm_ready, hc_mxfp8_ready);
        hc_norm_ready = false;
        hc_mxfp8_ready = false;
        if (df2.loaded && d_aux_taps && tap_mode == 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l - 1) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    Q4_CUDA_CHECK(cudaMemcpyAsync(dst, d_mixed, sizeof(__nv_bfloat16) * (size_t)T * D,
                                                  cudaMemcpyDeviceToDevice, stream));
                }
            }
        }

        if (lw.is_linear) {
            int lbase = lw.linear_idx * max_slots;
            const bool has_qkvz_stacked = (lw.lin_in_proj_qkvz != nullptr || lw.lin_qkvz_fp4.fp4 != nullptr);
            __nv_bfloat16* p_qkv_b = d_lin_qkvz;
            __nv_bfloat16* p_z_b   = d_lin_qkvz + lin_conv_dim;
            int qkv_stride_b = lin_conv_dim + val_dim;
            int z_stride_b   = lin_conv_dim + val_dim;
            if (has_qkvz_stacked) {
                linear_proj(T, lin_conv_dim + val_dim, D, d_mixed, lw.lin_in_proj_qkvz, lw.lin_qkvz_fp4, d_lin_qkvz);
            } else {
                linear_proj(T, lin_conv_dim, D, d_mixed, lw.lin_in_proj_qkv, lw.lin_qkv_fp4, d_lin_qkv);
                linear_proj(T, val_dim,      D, d_mixed, lw.lin_in_proj_z,   lw.lin_z_fp4,   d_lin_z);
                p_qkv_b = d_lin_qkv;
                p_z_b   = d_lin_z;
                qkv_stride_b = lin_conv_dim;
                z_stride_b   = val_dim;
            }
            Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
            launch_qwen4_causal_conv1d_silu_batch(
                p_qkv_b, lw.lin_conv1d_w, d_batch_conv_ptrs + lbase, d_lin_qkv_conv,
                B, L, lin_conv_dim, cfg.linear_conv_kernel_dim, aux_stream,
                save_verify_snaps ? (d_batch_conv_snap_ptrs + lbase) : nullptr,
                qkv_stride_b);
            gemm_bf16(T, 2 * lin_vh_loc, D, d_mixed, lw.lin_in_proj_ab, d_lin_ab);
            Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
            launch_qwen4_gated_delta_rule_batch(
                d_lin_qkv_conv, d_lin_ab, d_lin_ab + lin_vh_loc, lw.lin_A_log, lw.lin_dt_bias,
                d_batch_ssm_ptrs + lbase, d_lin_out,
                B, L, lin_kh_loc, lin_vh_loc, cfg.linear_value_head_dim, stream,
                save_verify_snaps ? (d_batch_ssm_snap_ptrs + lbase) : nullptr,
                2 * lin_vh_loc);
            bool use_sig = (cfg.output_gate_type == "sigmoid");
            launch_qwen4_rmsnorm_gated(
                d_lin_out, p_z_b, lw.lin_norm_w, d_lin_out,
                T * lin_vh_loc, cfg.linear_value_head_dim, cfg.rms_norm_eps, use_sig, stream,
                z_stride_b, lin_vh_loc);
            linear_proj(T, D, val_dim, d_lin_out, lw.lin_out_proj, lw.lin_out_fp4, d_sub_out);
        } else {
            if (fast_fp8 && !dense_nvfp4_prequant && !any_custom_gs_dense &&
                lw.attn_k_fp4.fp4 && !lw.attn_k_fp4.has_custom_gs &&
                lw.attn_v_fp4.fp4 && !lw.attn_v_fp4.has_custom_gs &&
                lw.idx_qk_fp4.fp4 && !lw.idx_qk_fp4.has_custom_gs &&
                (T <= 8 || (num_sms > 64 && T < 32))) {
                Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
                Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
                linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
                launch_nvfp4_w4a16_gemm(d_mixed, lw.attn_k_fp4.fp4, lw.attn_k_fp4.sc, d_attn_k, nullptr, T, kv_dim, D, aux_stream);
                launch_nvfp4_w4a16_gemm(d_mixed, lw.attn_v_fp4.fp4, lw.attn_v_fp4.sc, d_attn_v, nullptr, T, kv_dim, D, aux_stream);
                launch_nvfp4_w4a16_gemm(d_mixed, lw.idx_qk_fp4.fp4, lw.idx_qk_fp4.sc, d_idx_qk, nullptr, T, idx_qk_dim, D, aux_stream);
                Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
                Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
            } else {
                linear_proj(T, q_dim * 2, D, d_mixed, lw.attn_q_proj, lw.attn_q_fp4, d_attn_qproj);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_k_proj, lw.attn_k_fp4, d_attn_k);
                linear_proj(T, kv_dim, D, d_mixed, lw.attn_v_proj, lw.attn_v_fp4, d_attn_v);
                linear_proj(T, idx_qk_dim, D, d_mixed, lw.idx_qk_proj, lw.idx_qk_fp4, d_idx_qk);
            }

            int fbase = lw.full_idx * max_slots;
            Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
            if (kv_dtype == KvDtype::FP8) {
                launch_qwen4_attn_qk_prep_batch_fp8(
                    d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate,
                    d_batch_k_fp8_ptrs + fbase, d_batch_v_fp8_ptrs + fbase,
                    d_batch_k_scale_ptrs + fbase, d_batch_v_scale_ptrs + fbase,
                    B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
            } else {
                launch_qwen4_attn_qk_prep_batch(
                    d_attn_qproj, d_attn_k, d_attn_v, lw.attn_q_norm, lw.attn_k_norm,
                    d_attn_q, d_attn_gate, d_batch_k_ptrs + fbase, d_batch_v_ptrs + fbase,
                    B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim,
                    cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps, stream);
            }

            if (all_dense_attn) {
                launch_qwen4_qsa_k_compress_batch(
                    d_idx_qk, lw.idx_k_norm, d_batch_qsa_tail_ptrs + fbase, d_batch_qsa_comp_ptrs + fbase,
                    B, L, d_batch_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                    cfg.indexer_compress_ratio, cfg.rope_theta, cfg.rms_norm_eps, aux_stream,
                    save_verify_snaps ? (d_batch_qsa_snap_ptrs + fbase) : nullptr);
                if (kv_dtype == KvDtype::FP8) {
                    launch_qwen4_dense_attn_batch_fp8(
                        d_attn_q, d_attn_gate,
                        d_batch_k_fp8_ptrs + fbase, d_batch_v_fp8_ptrs + fbase,
                        d_batch_k_scale_ptrs + fbase, d_batch_v_scale_ptrs + fbase,
                        d_attn_part_o, d_attn_part_ml,
                        d_attn_out, B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim, stream);
                } else {
                    launch_qwen4_dense_attn_batch(
                        d_attn_q, d_attn_gate, d_batch_k_ptrs + fbase, d_batch_v_ptrs + fbase,
                        d_attn_part_o, d_attn_part_ml,
                        d_attn_out, B, L, d_batch_pos, q_heads_loc, kv_heads_loc, cfg.head_dim, stream);
                }
                Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
                Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
            } else {
                (void)h_slots;
                (void)h_positions;
                int max_groups_stride = max_seq_len / cfg.indexer_compress_ratio + 2;
                launch_qwen4_qsa_prep_and_compress_batch(
                    d_idx_qk, lw.idx_q_norm, lw.idx_k_norm, d_idx_q,
                    d_batch_qsa_tail_ptrs + fbase, d_batch_qsa_comp_ptrs + fbase,
                    B, L, d_batch_pos, cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.rotary_dim,
                    cfg.indexer_compress_ratio, cfg.indexer_budget, cfg.rope_theta, cfg.rms_norm_eps, aux_stream,
                    save_verify_snaps ? (d_batch_qsa_snap_ptrs + fbase) : nullptr);
                Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
                Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
                if (kv_dtype == KvDtype::FP8) {
                    launch_qwen4_sparse_attn_batch_fp8(
                        d_attn_q, d_attn_gate,
                        d_batch_k_fp8_ptrs + fbase, d_batch_v_fp8_ptrs + fbase,
                        d_batch_k_scale_ptrs + fbase, d_batch_v_scale_ptrs + fbase,
                        d_idx_q, d_batch_qsa_comp_ptrs + fbase, d_qsa_scores, d_qsa_sel,
                        d_attn_part_o, d_attn_part_ml, d_attn_out,
                        B, L, d_batch_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                        cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                        stream);
                } else {
                    launch_qwen4_sparse_attn_batch(
                        d_attn_q, d_attn_gate, d_batch_k_ptrs + fbase, d_batch_v_ptrs + fbase,
                        d_idx_q, d_batch_qsa_comp_ptrs + fbase, d_qsa_scores, d_qsa_sel,
                        d_attn_part_o, d_attn_part_ml, d_attn_out,
                        B, L, d_batch_pos, max_groups_stride, q_heads_loc, kv_heads_loc, cfg.head_dim,
                        cfg.indexer_n_heads, cfg.indexer_head_dim, cfg.indexer_compress_ratio, cfg.indexer_budget,
                        stream);
                }
            }

            linear_proj(T, D, q_dim, d_attn_out, lw.attn_o_proj, lw.attn_o_fp4, d_sub_out);
        }

        bool mlp_hc_x8 = fuse_hc_mxfp8 && (lw.mlp_hc.down_inj_mxfp8.fp8 != nullptr) && (lw.mlp_hc.up_fp4.fp4 != nullptr);
        allreduce_hc_inject_rmsnorm(d_sub_out, lw.mlp_hc.hc_norm,
                                    mlp_hc_x8 ? nullptr : d_hyper_norm, T,
                                    mlp_hc_x8 ? d_hc_x8 : nullptr,
                                    mlp_hc_x8 ? d_hc_sc8 : nullptr);
        run_hc_pre(lw.mlp_hc, true, true, mlp_hc_x8);

        gemm_bf16(T, E, D, d_mixed, lw.moe_gate, d_router_logits);
        Q4_CUDA_CHECK(cudaEventRecord(fork_ev, stream));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
        launch_qwen4_moe_router(d_router_logits, d_topk_ids, d_topk_weights, T, E, K, cfg.norm_topk_prob, aux_stream);
        run_moe_layer(l, T, aux_stream);

        if (lw.shared_gate_up_proj != nullptr || lw.shared_gate_up_fp4.fp4 != nullptr) {
            linear_proj(T, 2 * sh_inter, D, d_mixed, lw.shared_gate_up_proj, lw.shared_gate_up_fp4, d_shared_gate_up);
            launch_qwen4_swiglu_stacked(d_shared_gate_up, d_shared_gate, T, sh_inter, stream);
        } else {
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_gate_proj, lw.shared_gate_fp4, d_shared_gate);
            linear_proj(T, sh_inter, D, d_mixed, lw.shared_up_proj,   lw.shared_up_fp4,   d_shared_up);
            launch_qwen4_swiglu(d_shared_gate, d_shared_up, d_shared_gate, T * sh_inter, stream);
        }
        gemm_bf16(T, 1, D, d_mixed, lw.shared_expert_gate, d_shared_glogit);
        linear_proj(T, D, sh_inter, d_shared_gate, lw.shared_down_proj, lw.shared_down_fp4, d_shared_out);
        Q4_CUDA_CHECK(cudaEventRecord(join_ev, aux_stream));
        Q4_CUDA_CHECK(cudaStreamWaitEvent(stream, join_ev, 0));
        const __nv_bfloat16* next_norm_w = nullptr;
        if (l + 1 < end_l) {
            if (!layers[l + 1].ple.present) next_norm_w = layers[l + 1].attn_hc.hc_norm;
        } else if (allow_exit_norm_fusion) {
            if (end_l < cfg.num_hidden_layers) {
                if (!layers[end_l].ple.present) next_norm_w = layers[end_l].attn_hc.hc_norm;
            } else {
                next_norm_w = final_hc.hc_norm;
            }
        }
        bool next_hc_x8 = false;
        if (next_norm_w && fuse_hc_mxfp8 && l + 1 < cfg.num_hidden_layers && !layers[l + 1].ple.present) {
            next_hc_x8 = (layers[l + 1].attn_hc.down_inj_mxfp8.fp8 != nullptr) && (layers[l + 1].attn_hc.up_fp4.fp4 != nullptr);
        }
        allreduce_hc_inject_rmsnorm(d_sub_out, next_norm_w,
                                    next_hc_x8 ? nullptr : d_hyper_norm, T,
                                    next_hc_x8 ? d_hc_x8 : nullptr,
                                    next_hc_x8 ? d_hc_sc8 : nullptr,
                                    d_shared_out, d_shared_glogit);
        hc_norm_ready = (next_norm_w != nullptr);
        hc_mxfp8_ready = next_hc_x8;

        if (df2.loaded && d_aux_taps && tap_mode != 1) {
            for (size_t ti = 0; ti < df2.target_layer_ids.size(); ++ti) {
                if (df2.target_layer_ids[ti] == l) {
                    __nv_bfloat16* dst = d_aux_taps + ti * (size_t)max_batch_tokens * D;
                    if (tap_mode == 0) {
                        launch_qwen4_hc_mean(d_hyper, dst, T, hc, D, stream);
                    } else {
                        for (int t = 0; t < T; ++t) {
                            Q4_CUDA_CHECK(cudaMemcpyAsync(dst + (size_t)t * D, d_hyper + (size_t)t * hc_D,
                                                          sizeof(__nv_bfloat16) * D, cudaMemcpyDeviceToDevice, stream));
                        }
                    }
                }
            }
        }
    }
    }; // end run_layer_range

    if (!loop_host.active() || h_slots == nullptr || h_positions == nullptr) {
        run_layer_range(0, cfg.num_hidden_layers, true);
    } else {
        const int cs = loop_host.cfg.core_start;
        const int ce = loop_host.cfg.core_end;
        const int eff_T = loop_host.effective_passes;
        const bool use_adapt = loop_host.adaptive;
        const size_t sd_bytes = sizeof(__nv_bfloat16) * (size_t)T * hc_D;

        run_layer_range(0, cs, false);
        hc_norm_ready = false; hc_mxfp8_ready = false;
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_anchor, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));
        loop_cache_xfer_batch(h_slots, h_positions, B, L, false, false, false);

        run_layer_range(cs, ce, false);
        hc_norm_ready = false; hc_mxfp8_ready = false;

        std::vector<uint8_t> done1(T, 0), done2(T, 0);
        bool run_extra = true;
        if (use_adapt) {
            launch_qwen4_loop_hc_syndrome(d_hyper, d_loop_syndrome, T, hc, D, stream);
            std::vector<float> syn1(T);
            Q4_CUDA_CHECK(cudaMemcpyAsync(syn1.data(), d_loop_syndrome, sizeof(float) * T, cudaMemcpyDeviceToHost, stream));
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            bool all_done1 = true;
            for (int t = 0; t < T; ++t) {
                if (syn1[t] <= loop_host.cfg.tau_p1) done1[t] = 1;
                else all_done1 = false;
            }
            if (all_done1) {
                for (int t = 0; t < T; ++t) loop_stats.record(1);
                run_extra = false;
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_out_adapt, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }

        if (run_extra) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_s_prev, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));
            loop_cache_xfer_batch(h_slots, h_positions, B, L, false, true, true);

            const bool orig_save_verify = save_verify_snaps;
            save_verify_snaps = false;
            for (int p = 1; p < eff_T; ++p) {
                const int p_idx = p - 1;
                loop_cache_xfer_batch(h_slots, h_positions, B, L, true, false, false);
                run_loop_entry(T, p_idx, d_loop_anchor, d_loop_s_prev, d_hyper);
                hc_norm_ready = false; hc_mxfp8_ready = false;

                int seg_start = cs;
                for (size_t mi = 0; mi < loop_host.cfg.mixer_layers.size(); ++mi) {
                    int m_lid = loop_host.cfg.mixer_layers[mi];
                    if (m_lid < cs || m_lid >= ce) continue;
                    if (m_lid > seg_start) {
                        run_layer_range(seg_start, m_lid, false);
                        hc_norm_ready = false; hc_mxfp8_ready = false;
                    }
                    run_loop_mixer(T, p_idx, (int)mi, d_hyper, d_loop_s_prev);
                    run_layer_range(m_lid, m_lid + 1, false);
                    hc_norm_ready = false; hc_mxfp8_ready = false;
                    seg_start = m_lid + 1;
                }
                if (seg_start < ce) {
                    run_layer_range(seg_start, ce, false);
                    hc_norm_ready = false; hc_mxfp8_ready = false;
                }
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_s_prev, d_hyper, sd_bytes, cudaMemcpyDeviceToDevice, stream));

                if (use_adapt) {
                    if (p == 1) {
                        launch_qwen4_loop_hc_syndrome(d_hyper, d_loop_syndrome, T, hc, D, stream);
                        std::vector<float> syn2(T);
                        Q4_CUDA_CHECK(cudaMemcpyAsync(syn2.data(), d_loop_syndrome, sizeof(float) * T, cudaMemcpyDeviceToHost, stream));
                        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
                        std::vector<uint8_t> m1(T, 0);
                        bool all_done12 = true;
                        for (int t = 0; t < T; ++t) {
                            if (!done1[t] && syn2[t] <= loop_host.cfg.tau_p2) {
                                done2[t] = 1;
                                m1[t] = 1;
                            }
                            if (!done1[t] && !done2[t]) all_done12 = false;
                        }
                        Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_mask1, m1.data(), T, cudaMemcpyHostToDevice, stream));
                        launch_qwen4_loop_masked_copy(d_hyper, d_loop_mask1, d_loop_out_adapt, T, hc_D, stream);
                        if (all_done12) {
                            for (int t = 0; t < T; ++t) loop_stats.record(done1[t] ? 1 : 2);
                            break;
                        }
                    } else if (p == 2) {
                        std::vector<uint8_t> m2(T, 0);
                        for (int t = 0; t < T; ++t) {
                            m2[t] = (!done1[t] && !done2[t]) ? 1 : 0;
                            loop_stats.record(done1[t] ? 1 : (done2[t] ? 2 : 3));
                        }
                        Q4_CUDA_CHECK(cudaMemcpyAsync(d_loop_mask2, m2.data(), T, cudaMemcpyHostToDevice, stream));
                        launch_qwen4_loop_masked_copy(d_hyper, d_loop_mask2, d_loop_out_adapt, T, hc_D, stream);
                    }
                }
            }

            save_verify_snaps = orig_save_verify;
            if (!use_adapt) {
                for (int t = 0; t < T; ++t) loop_stats.record(eff_T);
            }
            loop_cache_xfer_batch(h_slots, h_positions, B, L, true, true, true);
            if (use_adapt) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_hyper, d_loop_out_adapt, sd_bytes, cudaMemcpyDeviceToDevice, stream));
            }
        }

        hc_norm_ready = false; hc_mxfp8_ready = false;
        run_layer_range(ce, cfg.num_hidden_layers, true);
    }

    run_hc_pre(final_hc, false, hc_norm_ready, hc_mxfp8_ready);
}

void Qwen4Model::forward_batch_decode_step_gpu(int B, bool all_dense_attn) {
    forward_batch_hidden_gpu(B, 1, false, all_dense_attn);
    if (tp_rank == 0) {
        linear_proj(B, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
    }
}

void Qwen4Model::forward_batch_decode_step(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B) {
    bool all_dense_attn = true;
    for (int b = 0; b < B; ++b) {
        if (h_positions[b] + 1 > cfg.indexer_budget) all_dense_attn = false;
    }
    bool graph_ok = (use_cuda_graph && !profile_stages && !loop_host.active() &&
                     B >= 2 && B <= max_slots &&
                     tp_comm.can_capture_graph(B, cfg.hidden_size));
    if (graph_ok) {
        const int n_lin = cfg.num_linear_layers();
        const int n_full = cfg.num_full_layers();
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * B, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos, h_positions, sizeof(int32_t) * B, cudaMemcpyHostToDevice, stream));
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
                        h_batch_k_scale_ptrs[i * max_slots + b] = sl.k_scale[i];
                        h_batch_v_scale_ptrs[i * max_slots + b] = sl.v_scale[i];
                    } else {
                        h_batch_k_ptrs[i * max_slots + b] = sl.k_cache[i];
                        h_batch_v_ptrs[i * max_slots + b] = sl.v_cache[i];
                    }
                    h_batch_qsa_tail_ptrs[i * max_slots + b] = sl.idx_k_tail[i];
                    h_batch_qsa_comp_ptrs[i * max_slots + b] = sl.idx_comp_k[i];
                }
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_hist_ptrs, h_batch_ple_hist_ptrs.data(), sizeof(int64_t*) * B, cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_conv_ptrs, h_batch_ple_conv_ptrs.data(), sizeof(__nv_bfloat16*) * B, cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_conv_ptrs, h_batch_conv_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_conv_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ssm_ptrs, h_batch_ssm_ptrs.data(), sizeof(float*) * h_batch_ssm_ptrs.size(), cudaMemcpyHostToDevice, stream));
            if (kv_dtype == KvDtype::FP8) {
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_fp8_ptrs, h_batch_k_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_k_fp8_ptrs.size(), cudaMemcpyHostToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_fp8_ptrs, h_batch_v_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_v_fp8_ptrs.size(), cudaMemcpyHostToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_scale_ptrs, h_batch_k_scale_ptrs.data(), sizeof(float*) * h_batch_k_scale_ptrs.size(), cudaMemcpyHostToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_scale_ptrs, h_batch_v_scale_ptrs.data(), sizeof(float*) * h_batch_v_scale_ptrs.size(), cudaMemcpyHostToDevice, stream));
            } else {
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_ptrs, h_batch_k_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_k_ptrs.size(), cudaMemcpyHostToDevice, stream));
                Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_ptrs, h_batch_v_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_v_ptrs.size(), cudaMemcpyHostToDevice, stream));
            }
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_tail_ptrs, h_batch_qsa_tail_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_qsa_tail_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_comp_ptrs, h_batch_qsa_comp_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_qsa_comp_ptrs.size(), cudaMemcpyHostToDevice, stream));
            last_batch_decode_slots.assign(h_slots, h_slots + B);
        }
        cudaGraphExec_t& gexec = all_dense_attn ? batch_verify_graphs[B][1] : batch_sparse_graphs[B][1];
        if (!gexec) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_batch_decode_step_gpu(B, all_dense_attn);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(gexec, stream));
    } else {
        forward_batch_hidden(h_tokens, h_slots, h_positions, B, 1, false);
        if (tp_rank == 0) {
            compute_lm_head_logits(B, d_mixed, d_logits);
        }
    }
}

void Qwen4Model::forward_batch_verify_step_gpu(int B, int L, bool all_dense_attn) {
    forward_batch_hidden_gpu(B, L, true, all_dense_attn);
    if (tp_rank == 0) {
        linear_proj(B * L, cfg.vocab_size, cfg.hidden_size, d_mixed, lm_head_w, lm_head_fp4, d_logits);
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
    bool any_mrope = false;
    for (int b = 0; b < B; ++b) {
        if (h_slots[b] >= 0 && h_slots[b] < (int)slots.size() && slots[h_slots[b]].mrope_prompt_len > 0) {
            any_mrope = true;
            break;
        }
    }
    if (any_mrope) {
        for (int b = 0; b < B; ++b) {
            h_out_tokens[b] = forward_and_greedy(&h_tokens[b], 1, h_positions[b], h_slots[b]);
        }
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchDecode;
        cmd.B = B;
        cmd.n_toks = B;
        cmd.n_slots = B;
        cmd.n_pos = B;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks, h_slots, cmd.n_slots, h_positions, cmd.n_pos);
    }
    forward_batch_decode_step(h_tokens, h_slots, h_positions, B);
    if (tp_rank == 0) {
        launch_qwen4_argmax_batch(d_logits, B, cfg.vocab_size, d_verify_argmax, stream);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * B, cudaMemcpyDeviceToHost, stream));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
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
    bool any_mrope = false;
    for (int b = 0; b < B; ++b) {
        if (h_slots[b] >= 0 && h_slots[b] < (int)slots.size() && slots[h_slots[b]].mrope_prompt_len > 0) {
            any_mrope = true;
            break;
        }
    }
    if (any_mrope) {
        h_logits_flat.resize((size_t)B * (size_t)cfg.vocab_size);
        std::vector<float> row;
        for (int b = 0; b < B; ++b) {
            forward_logits(&h_tokens[b], 1, h_positions[b], row, h_slots[b]);
            std::copy(row.begin(), row.end(), h_logits_flat.begin() + (size_t)b * (size_t)cfg.vocab_size);
        }
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchDecode;
        cmd.B = B;
        cmd.n_toks = B;
        cmd.n_slots = B;
        cmd.n_pos = B;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks, h_slots, cmd.n_slots, h_positions, cmd.n_pos);
    }
    forward_batch_decode_step(h_tokens, h_slots, h_positions, B);
    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    size_t n_logits = (size_t)B * (size_t)cfg.vocab_size;
    launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);
    h_logits_flat.resize(n_logits);
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_logits_flat.data(), d_logits_f32, sizeof(float) * n_logits, cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Qwen4Model::forward_batch_decode_sampled(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions, int B,
    const float* temps, const float* top_ps, std::mt19937* const* rngs,
    const ThinkingBudgetTracker* const* think_trackers, int32_t* h_out_tokens,
    const int* top_ks, const float* min_ps,
    const DryRepetitionTracker* const* dry_trackers) {
    if (B <= 0) return;
    if (B == 1) {
        float tb = think_trackers && think_trackers[0] ? think_trackers[0]->end_message_bias() : 0.0f;
        int32_t btok = (tb > 0.0f && think_trackers && think_trackers[0]) ? think_trackers[0]->end_message_id : -1;
        bool has_dry = (dry_trackers && dry_trackers[0] && dry_trackers[0]->is_armed());
        if (temps[0] <= 0.0f && cfg.final_logit_softcapping == 0.0f && btok < 0 && !has_dry &&
            (!df2.loaded || tap_mode == 1)) {
            h_out_tokens[0] = forward_and_greedy(&h_tokens[0], 1, h_positions[0], h_slots[0]);
            return;
        }
        std::vector<std::pair<int32_t, float>> dry_pens;
        const std::vector<std::pair<int32_t, float>>* dp = nullptr;
        if (has_dry) {
            dry_trackers[0]->compute_penalties(nullptr, 0, dry_pens);
            if (!dry_pens.empty()) dp = &dry_pens;
        }
        const int tk = top_ks ? top_ks[0] : 0;
        const float mp = min_ps ? min_ps[0] : 0.0f;
        if (head_screen_state.active && temps[0] > 0.0f && cfg.final_logit_softcapping == 0.0f &&
            tp_size == 1 && (!df2.loaded || tap_mode == 1)) {
            forward_hidden(&h_tokens[0], 1, h_positions[0], h_slots[0]);
            const __nv_bfloat16* last_h = d_mixed;
            int32_t sampled_tok = 0;
            if (compute_lm_head_sampled_screened(
                    last_h, temps[0], top_ps[0], *rngs[0], btok, tb, tk, mp, dp, sampled_tok)) {
                h_out_tokens[0] = sampled_tok;
                return;
            }
            // Fail-closed exact fallback reusing already-computed d_mixed (zero duplicate forward_hidden)
            compute_lm_head_logits(1, last_h, d_logits);
            launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, cfg.vocab_size, stream);
            std::vector<float> logits(cfg.vocab_size);
            Q4_CUDA_CHECK(cudaMemcpyAsync(logits.data(), d_logits_f32, sizeof(float) * cfg.vocab_size,
                                          cudaMemcpyDeviceToHost, stream));
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            h_out_tokens[0] = sample_token(logits.data(), cfg.vocab_size, temps[0], top_ps[0], *rngs[0],
                                           cfg.final_logit_softcapping, btok, tb, tk, mp, dp);
            return;
        }
        std::vector<float> logits;
        forward_logits(&h_tokens[0], 1, h_positions[0], logits, h_slots[0]);
        h_out_tokens[0] = sample_token(logits.data(), cfg.vocab_size, temps[0], top_ps[0], *rngs[0],
                                       cfg.final_logit_softcapping, btok, tb, tk, mp, dp);
        return;
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchDecode;
        cmd.B = B;
        cmd.n_toks = B;
        cmd.n_slots = B;
        cmd.n_pos = B;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks, h_slots, cmd.n_slots, h_positions, cmd.n_pos);
    }
    forward_batch_decode_step(h_tokens, h_slots, h_positions, B);
    if (tp_rank != 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }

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
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_dry_entries, h_dry_entries.data(),
                                          h_dry_entries.size() * sizeof(SparseDryEntry),
                                          cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_dry_offsets, h_dry_offsets,
                                          (size_t)(B + 1) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
            dry_ent_ptr = d_dry_entries;
            dry_off_ptr = d_dry_offsets;
        }
        launch_sampled_verify_extract_bf16(
            d_logits, d_sampled_summaries, d_sampled_cands,
            B, 0, cfg.vocab_size, 0, cfg.vocab_size,
            cfg.final_logit_softcapping, args, stream, dry_ent_ptr, dry_off_ptr);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_sampled_sums_pin, d_sampled_summaries,
                                      (size_t)B * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_sampled_cands_pin, d_sampled_cands,
                                      (size_t)B * kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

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
        size_t n_logits = (size_t)B * (size_t)cfg.vocab_size;
        launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);
        std::vector<float> h_logits_flat(n_logits);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_logits_flat.data(), d_logits_f32, sizeof(float) * n_logits, cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<std::pair<int32_t, float>> dry_pens;
        for (int b = 0; b < B; ++b) {
            if (b < kMaxDFlash2Slots && seq_ok[b]) continue;
            float tb = think_trackers && think_trackers[b] ? think_trackers[b]->end_message_bias() : 0.0f;
            int32_t btok = (tb > 0.0f && think_trackers && think_trackers[b]) ? think_trackers[b]->end_message_id : -1;
            const std::vector<std::pair<int32_t, float>>* dp = nullptr;
            if (dry_trackers && dry_trackers[b] && dry_trackers[b]->is_armed()) {
                dry_trackers[b]->compute_penalties(nullptr, 0, dry_pens);
                if (!dry_pens.empty()) dp = &dry_pens;
            }
            h_out_tokens[b] = sample_token(
                h_logits_flat.data() + (size_t)b * cfg.vocab_size, cfg.vocab_size,
                temps[b], top_ps[b], *rngs[b], cfg.final_logit_softcapping,
                btok, tb, top_ks ? top_ks[b] : 0, min_ps ? min_ps[b] : 0.0f, dp);
        }
    }
}

void Qwen4Model::commit_dspark_context_batch(
    const int32_t* counts, const int32_t* start_pos,
    const int32_t* slot_ids, const int32_t* aux_tok_offsets, int B) {
    if (B <= 0) return;
    if (!df2.loaded) {
        if (spec_ngram) {
            for (int b = 0; b < B; ++b) {
                commit_dspark_context(counts[b], start_pos[b], slot_ids[b], 0);
            }
        }
        return;
    }
    if (!d_aux_taps) return;
    df2.store_context_kv_batch(d_aux_taps, max_batch_tokens, counts, start_pos, slot_ids, aux_tok_offsets, B);
}

void Qwen4Model::draft_tokens_batch(
    const int32_t* h_anchors, const int32_t* h_pos, const int32_t* h_slots,
    int B, int num_draft, int32_t* h_out_drafts_flat,
    const DFlash2SelectParams* h_sel_params, DraftTokenDist* h_out_q_flat) {
    if (B <= 0) return;
    if (!df2.loaded) {
        if (spec_ngram && h_out_drafts_flat && num_draft > 0) {
            for (int b = 0; b < B; ++b) {
                draft_tokens(h_anchors[b], h_pos[b], num_draft,
                             h_out_drafts_flat + (size_t)b * num_draft, h_slots[b],
                             nullptr, h_out_q_flat ? (h_out_q_flat + (size_t)b * num_draft) : nullptr);
            }
        }
        return;
    }
    df2.use_cuda_graph = !user_no_graph;
    df2.draft_tokens_batch(h_anchors, h_pos, h_slots, B, num_draft, h_out_drafts_flat, h_sel_params, h_out_q_flat);
}

void Qwen4Model::forward_batch_verify_greedy(
    const int32_t* h_tokens, const int32_t* h_slots, const int32_t* h_positions,
    int B, int L, int32_t* h_out_tokens) {
    if (B <= 0) return;
    if (B == 1) {
        forward_verify_greedy(h_tokens, L, h_positions[0], h_out_tokens, h_slots[0]);
        return;
    }
    if (L > 1) {
        bool need_serial_replay = false;
        for (int b = 0; b < B; ++b) {
            const auto& sl = slots[h_slots[b]];
            if (!sl.verify_ssm_snaps.empty() && sl.verify_ssm_snap_cap < L - 1) {
                need_serial_replay = true;
                break;
            }
        }
        if (need_serial_replay) {
            const size_t n_taps = (df2.loaded && d_aux_taps &&
                                   (size_t)B * (size_t)L <= (size_t)max_batch_tokens)
                                      ? df2.target_layer_ids.size()
                                      : 0;
            const size_t tap_stride = (size_t)max_batch_tokens * cfg.hidden_size;
            const size_t copy_bytes = sizeof(__nv_bfloat16) * (size_t)L * cfg.hidden_size;
            for (int b = B - 1; b >= 0; --b) {
                forward_verify_greedy(h_tokens + (size_t)b * L, L, h_positions[b],
                                      h_out_tokens + (size_t)b * L, h_slots[b]);
                if (b > 0 && n_taps > 0) {
                    for (size_t ti = 0; ti < n_taps; ++ti) {
                        __nv_bfloat16* tap_base = d_aux_taps + ti * tap_stride;
                        Q4_CUDA_CHECK(cudaMemcpyAsync(
                            tap_base + (size_t)b * L * cfg.hidden_size,
                            tap_base, copy_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
            return;
        }
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchVerify;
        cmd.B = B;
        cmd.L = L;
        cmd.n_toks = B * L;
        cmd.n_slots = B;
        cmd.n_pos = B;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks, h_slots, cmd.n_slots, h_positions, cmd.n_pos);
    }
    bool all_dense_attn = true;
    const int n_lin = cfg.num_linear_layers();
    const int n_full = cfg.num_full_layers();
    for (int b = 0; b < B; ++b) {
        auto& sl = slots[h_slots[b]];
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist_pre, sl.ple_tok_hist, sizeof(int64_t) * (cfg.ngram_size - 1), cudaMemcpyDeviceToDevice, stream));
        if (h_slots[b] >= 0 && h_slots[b] < (int)h_ple_tok_hist.size()) {
            h_ple_tok_hist_pre[h_slots[b]] = (stream_experts && (size_t)h_slots[b] < xstream.ple_hist.size())
                ? xstream.ple_hist[(size_t)h_slots[b]] : h_ple_tok_hist[h_slots[b]];
        }
        sl.last_verify_L = L;
        sl.verify_ssm_replay = false;
        for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[b * L + i];
        if (h_positions[b] + L > cfg.indexer_budget) all_dense_attn = false;
    }

    int T = B * L;
    bool graph_ok = (use_cuda_graph && !profile_stages && !loop_host.active() &&
                     B >= 2 && B <= max_slots && L >= 2 && L <= 8 &&
                     tp_comm.can_capture_graph(T, cfg.hidden_size));
    if (graph_ok) {
        last_batch_decode_slots.clear();
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * T, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos, h_positions, sizeof(int32_t) * B, cudaMemcpyHostToDevice, stream));
        for (int b = 0; b < B; ++b) {
            auto& sl = slots[h_slots[b]];
            h_batch_ple_hist_ptrs[b] = sl.ple_tok_hist;
            h_batch_ple_conv_ptrs[b] = sl.ple_conv_state;
            h_batch_ple_snap_ptrs[b] = sl.verify_ple_conv_snaps;
            for (int i = 0; i < n_lin; ++i) {
                h_batch_conv_ptrs[i * max_slots + b] = sl.lin_conv_state[i];
                h_batch_ssm_ptrs[i * max_slots + b] = sl.lin_ssm_state[i];
                if (!sl.verify_conv_snaps.empty()) {
                    h_batch_conv_snap_ptrs[i * max_slots + b] = sl.verify_conv_snaps[i];
                    h_batch_ssm_snap_ptrs[i * max_slots + b] = sl.verify_ssm_snaps[i];
                }
            }
            for (int i = 0; i < n_full; ++i) {
                if (kv_dtype == KvDtype::FP8) {
                    h_batch_k_fp8_ptrs[i * max_slots + b] = sl.k_cache_fp8[i];
                    h_batch_v_fp8_ptrs[i * max_slots + b] = sl.v_cache_fp8[i];
                    h_batch_k_scale_ptrs[i * max_slots + b] = sl.k_scale[i];
                    h_batch_v_scale_ptrs[i * max_slots + b] = sl.v_scale[i];
                } else {
                    h_batch_k_ptrs[i * max_slots + b] = sl.k_cache[i];
                    h_batch_v_ptrs[i * max_slots + b] = sl.v_cache[i];
                }
                h_batch_qsa_tail_ptrs[i * max_slots + b] = sl.idx_k_tail[i];
                h_batch_qsa_comp_ptrs[i * max_slots + b] = sl.idx_comp_k[i];
                if (!sl.verify_qsa_tail_snaps.empty()) {
                    h_batch_qsa_snap_ptrs[i * max_slots + b] = sl.verify_qsa_tail_snaps[i];
                }
            }
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_hist_ptrs, h_batch_ple_hist_ptrs.data(), sizeof(int64_t*) * B, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_conv_ptrs, h_batch_ple_conv_ptrs.data(), sizeof(__nv_bfloat16*) * B, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_snap_ptrs, h_batch_ple_snap_ptrs.data(), sizeof(__nv_bfloat16*) * B, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_conv_ptrs, h_batch_conv_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_conv_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ssm_ptrs, h_batch_ssm_ptrs.data(), sizeof(float*) * h_batch_ssm_ptrs.size(), cudaMemcpyHostToDevice, stream));
        if (kv_dtype == KvDtype::FP8) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_fp8_ptrs, h_batch_k_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_k_fp8_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_fp8_ptrs, h_batch_v_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_v_fp8_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_scale_ptrs, h_batch_k_scale_ptrs.data(), sizeof(float*) * h_batch_k_scale_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_scale_ptrs, h_batch_v_scale_ptrs.data(), sizeof(float*) * h_batch_v_scale_ptrs.size(), cudaMemcpyHostToDevice, stream));
        } else {
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_ptrs, h_batch_k_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_k_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_ptrs, h_batch_v_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_v_ptrs.size(), cudaMemcpyHostToDevice, stream));
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_tail_ptrs, h_batch_qsa_tail_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_qsa_tail_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_comp_ptrs, h_batch_qsa_comp_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_qsa_comp_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_conv_snap_ptrs, h_batch_conv_snap_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_conv_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ssm_snap_ptrs, h_batch_ssm_snap_ptrs.data(), sizeof(float*) * h_batch_ssm_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_snap_ptrs, h_batch_qsa_snap_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_qsa_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        cudaGraphExec_t& gexec = all_dense_attn ? batch_verify_graphs[B][L] : batch_sparse_graphs[B][L];
        if (!gexec) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_batch_verify_step_gpu(B, L, all_dense_attn);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(gexec, stream));
    } else {
        forward_batch_hidden(h_tokens, h_slots, h_positions, B, L, true);
        if (tp_rank == 0) {
            compute_lm_head_logits(T, d_mixed, d_logits);
        }
    }
    if (tp_rank == 0) {
        launch_qwen4_argmax_batch(d_logits, T, cfg.vocab_size, d_verify_argmax, stream);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_out_tokens, d_verify_argmax, sizeof(int32_t) * T, cudaMemcpyDeviceToHost, stream));
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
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
    if (L > 1) {
        bool need_serial_replay = false;
        for (int b = 0; b < B; ++b) {
            const auto& sl = slots[h_slots[b]];
            if (!sl.verify_ssm_snaps.empty() && sl.verify_ssm_snap_cap < L - 1) {
                need_serial_replay = true;
                break;
            }
        }
        if (need_serial_replay) {
            const size_t n_taps = (df2.loaded && d_aux_taps &&
                                   (size_t)B * (size_t)L <= (size_t)max_batch_tokens)
                                      ? df2.target_layer_ids.size()
                                      : 0;
            const size_t tap_stride = (size_t)max_batch_tokens * cfg.hidden_size;
            const size_t copy_bytes = sizeof(__nv_bfloat16) * (size_t)L * cfg.hidden_size;
            for (int b = B - 1; b >= 0; --b) {
                h_out_results[b] = forward_verify_sampled(
                    h_tokens + (size_t)b * L, L, h_positions[b], temps[b], top_ps[b], *rngs[b],
                    think_trackers ? think_trackers[b] : nullptr,
                    top_ks ? top_ks[b] : 0,
                    draft_dists ? draft_dists[b] : nullptr,
                    min_ps ? min_ps[b] : 0.0f,
                    dry_trackers ? dry_trackers[b] : nullptr,
                    h_slots[b]);
                if (b > 0 && n_taps > 0) {
                    for (size_t ti = 0; ti < n_taps; ++ti) {
                        __nv_bfloat16* tap_base = d_aux_taps + ti * tap_stride;
                        Q4_CUDA_CHECK(cudaMemcpyAsync(
                            tap_base + (size_t)b * L * cfg.hidden_size,
                            tap_base, copy_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
            return;
        }
    }
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::ForwardBatchVerifySampled;
        cmd.B = B;
        cmd.L = L;
        cmd.n_toks = B * L;
        cmd.n_slots = B;
        cmd.n_pos = B;
        q4_bcast_cmd(tp_comm, cmd, h_tokens, cmd.n_toks, h_slots, cmd.n_slots, h_positions, cmd.n_pos);
    }
    bool all_dense_attn = true;
    const int n_lin = cfg.num_linear_layers();
    const int n_full = cfg.num_full_layers();
    for (int b = 0; b < B; ++b) {
        auto& sl = slots[h_slots[b]];
        Q4_CUDA_CHECK(cudaMemcpyAsync(sl.ple_tok_hist_pre, sl.ple_tok_hist, sizeof(int64_t) * (cfg.ngram_size - 1), cudaMemcpyDeviceToDevice, stream));
        if (h_slots[b] >= 0 && h_slots[b] < (int)h_ple_tok_hist.size()) {
            h_ple_tok_hist_pre[h_slots[b]] = (stream_experts && (size_t)h_slots[b] < xstream.ple_hist.size())
                ? xstream.ple_hist[(size_t)h_slots[b]] : h_ple_tok_hist[h_slots[b]];
        }
        sl.last_verify_L = L;
        sl.verify_ssm_replay = false;
        for (int i = 0; i < L && i < 8; ++i) sl.h_verify_tokens[i] = h_tokens[b * L + i];
        if (h_positions[b] + L > cfg.indexer_budget) all_dense_attn = false;
    }

    int T = B * L;
    bool graph_ok = (use_cuda_graph && !profile_stages && !loop_host.active() &&
                     B >= 2 && B <= max_slots && L >= 2 && L <= 8 &&
                     tp_comm.can_capture_graph(T, cfg.hidden_size));
    if (graph_ok) {
        last_batch_decode_slots.clear();
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_tokens, h_tokens, sizeof(int32_t) * T, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_pos, h_positions, sizeof(int32_t) * B, cudaMemcpyHostToDevice, stream));
        for (int b = 0; b < B; ++b) {
            auto& sl = slots[h_slots[b]];
            h_batch_ple_hist_ptrs[b] = sl.ple_tok_hist;
            h_batch_ple_conv_ptrs[b] = sl.ple_conv_state;
            h_batch_ple_snap_ptrs[b] = sl.verify_ple_conv_snaps;
            for (int i = 0; i < n_lin; ++i) {
                h_batch_conv_ptrs[i * max_slots + b] = sl.lin_conv_state[i];
                h_batch_ssm_ptrs[i * max_slots + b] = sl.lin_ssm_state[i];
                if (!sl.verify_conv_snaps.empty()) {
                    h_batch_conv_snap_ptrs[i * max_slots + b] = sl.verify_conv_snaps[i];
                    h_batch_ssm_snap_ptrs[i * max_slots + b] = sl.verify_ssm_snaps[i];
                }
            }
            for (int i = 0; i < n_full; ++i) {
                if (kv_dtype == KvDtype::FP8) {
                    h_batch_k_fp8_ptrs[i * max_slots + b] = sl.k_cache_fp8[i];
                    h_batch_v_fp8_ptrs[i * max_slots + b] = sl.v_cache_fp8[i];
                    h_batch_k_scale_ptrs[i * max_slots + b] = sl.k_scale[i];
                    h_batch_v_scale_ptrs[i * max_slots + b] = sl.v_scale[i];
                } else {
                    h_batch_k_ptrs[i * max_slots + b] = sl.k_cache[i];
                    h_batch_v_ptrs[i * max_slots + b] = sl.v_cache[i];
                }
                h_batch_qsa_tail_ptrs[i * max_slots + b] = sl.idx_k_tail[i];
                h_batch_qsa_comp_ptrs[i * max_slots + b] = sl.idx_comp_k[i];
                if (!sl.verify_qsa_tail_snaps.empty()) {
                    h_batch_qsa_snap_ptrs[i * max_slots + b] = sl.verify_qsa_tail_snaps[i];
                }
            }
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_hist_ptrs, h_batch_ple_hist_ptrs.data(), sizeof(int64_t*) * B, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_conv_ptrs, h_batch_ple_conv_ptrs.data(), sizeof(__nv_bfloat16*) * B, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ple_snap_ptrs, h_batch_ple_snap_ptrs.data(), sizeof(__nv_bfloat16*) * B, cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_conv_ptrs, h_batch_conv_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_conv_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ssm_ptrs, h_batch_ssm_ptrs.data(), sizeof(float*) * h_batch_ssm_ptrs.size(), cudaMemcpyHostToDevice, stream));
        if (kv_dtype == KvDtype::FP8) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_fp8_ptrs, h_batch_k_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_k_fp8_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_fp8_ptrs, h_batch_v_fp8_ptrs.data(), sizeof(uint8_t*) * h_batch_v_fp8_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_scale_ptrs, h_batch_k_scale_ptrs.data(), sizeof(float*) * h_batch_k_scale_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_scale_ptrs, h_batch_v_scale_ptrs.data(), sizeof(float*) * h_batch_v_scale_ptrs.size(), cudaMemcpyHostToDevice, stream));
        } else {
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_k_ptrs, h_batch_k_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_k_ptrs.size(), cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_v_ptrs, h_batch_v_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_v_ptrs.size(), cudaMemcpyHostToDevice, stream));
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_tail_ptrs, h_batch_qsa_tail_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_qsa_tail_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_comp_ptrs, h_batch_qsa_comp_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_qsa_comp_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_conv_snap_ptrs, h_batch_conv_snap_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_conv_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_ssm_snap_ptrs, h_batch_ssm_snap_ptrs.data(), sizeof(float*) * h_batch_ssm_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_batch_qsa_snap_ptrs, h_batch_qsa_snap_ptrs.data(), sizeof(__nv_bfloat16*) * h_batch_qsa_snap_ptrs.size(), cudaMemcpyHostToDevice, stream));
        cudaGraphExec_t& gexec = all_dense_attn ? batch_verify_graphs[B][L] : batch_sparse_graphs[B][L];
        if (!gexec) {
            cudaGraph_t graph = nullptr;
            Q4_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            forward_batch_verify_step_gpu(B, L, all_dense_attn);
            Q4_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            Q4_CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            cudaGraphDestroy(graph);
        }
        Q4_CUDA_CHECK(cudaGraphLaunch(gexec, stream));
        if (tp_rank != 0) {
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            return;
        }
    } else {
        forward_batch_hidden(h_tokens, h_slots, h_positions, B, L, true);
        if (tp_rank != 0) {
            Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
            return;
        }
        compute_lm_head_logits(T, d_mixed, d_logits);
    }

    bool seq_force_cpu[kMaxDFlash2Slots] = {};
    bool seq_ok[kMaxDFlash2Slots] = {};
    bool any_fallback = false;
    if (T <= kSampledVerifyMaxRows && B <= kMaxDFlash2Slots) {
        SampledVerifyExtractArgs args{};
        int32_t h_dry_offsets[kSampledVerifyMaxRows + 1] = {};
        std::vector<SparseDryEntry> h_dry_entries;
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
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_dry_entries, h_dry_entries.data(),
                                          h_dry_entries.size() * sizeof(SparseDryEntry),
                                          cudaMemcpyHostToDevice, stream));
            Q4_CUDA_CHECK(cudaMemcpyAsync(d_dry_offsets, h_dry_offsets,
                                          (size_t)(T + 1) * sizeof(int32_t),
                                          cudaMemcpyHostToDevice, stream));
            dry_ent_ptr = d_dry_entries;
            dry_off_ptr = d_dry_offsets;
        }
        launch_sampled_verify_extract_bf16(
            d_logits, d_sampled_summaries, d_sampled_cands,
            T, 0, cfg.vocab_size, 0, cfg.vocab_size,
            0.0f, args, stream, dry_ent_ptr, dry_off_ptr);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_sampled_sums_pin, d_sampled_summaries,
                                      (size_t)T * sizeof(SampledRowSummary), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_sampled_cands_pin, d_sampled_cands,
                                      (size_t)T * kSampledVerifyMaxCand * sizeof(SampledCand), cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int b = 0; b < B; ++b) {
            if (!seq_force_cpu[b]) {
                seq_ok[b] = speculative_verify_from_shards(
                    h_sampled_sums_pin, h_sampled_cands_pin, 1, T, b * L, L - 1,
                    cfg.vocab_size, h_tokens + b * L + 1,
                    temps[b], top_ps[b], *rngs[b], h_out_results[b],
                    top_ks ? top_ks[b] : 0,
                    draft_dists ? draft_dists[b] : nullptr);
            }
            if (!seq_ok[b]) any_fallback = true;
        }
    } else {
        any_fallback = true;
    }

    if (any_fallback) {
        size_t n_logits = (size_t)T * (size_t)cfg.vocab_size;
        launch_qwen4_bf16_to_f32(d_logits, d_logits_f32, (int)n_logits, stream);
        h_verify_logits_f32.resize(n_logits);
        Q4_CUDA_CHECK(cudaMemcpyAsync(h_verify_logits_f32.data(), d_logits_f32, sizeof(float) * n_logits, cudaMemcpyDeviceToHost, stream));
        Q4_CUDA_CHECK(cudaStreamSynchronize(stream));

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

void Qwen4Model::shutdown_tp_workers() {
    if (tp_size > 1 && tp_rank == 0) {
        TpStepCmd cmd{};
        cmd.op = TpOp::Shutdown;
        q4_bcast_cmd(tp_comm, cmd);
    }
}

void Qwen4Model::run_tp_worker_loop() {
    if (tp_size <= 1 || tp_rank == 0) return;
    fprintf(stderr, "[warpgrid-qwen4-tp] Worker rank %d/%d ready (gpu_rdma=%d, cuda_graph=%d)\n",
            tp_rank, tp_size, tp_comm.has_gpu_rdma() ? 1 : 0, use_cuda_graph ? 1 : 0);
    std::vector<int32_t> toks, s_ids, pos;
    std::vector<int32_t> dummy_out;
    std::vector<float> dummy_logits;
    std::mt19937 dummy_rng(0);
    while (true) {
        TpStepCmd cmd{};
        tp_comm.ctrl.recv_cmd(cmd, toks, s_ids, pos);
        switch (cmd.op) {
            case TpOp::Shutdown:
                fprintf(stderr, "[warpgrid-qwen4-tp] Worker rank %d shutting down\n", tp_rank);
                return;
            case TpOp::ResetCache:
                reset_cache(cmd.slot_id);
                break;
            case TpOp::SetBlockTable:
                set_slot_block_table(cmd.slot_id, toks.data(), cmd.n_toks);
                break;
            case TpOp::SaveSnapshot:
                save_boundary_snapshot(cmd.slot_id, cmd.extra);
                break;
            case TpOp::RestoreSnapshot:
                restore_boundary_snapshot(cmd.slot_id, cmd.extra);
                break;
            case TpOp::ForwardGreedy:
                (void)forward_and_greedy(toks.data(), cmd.T, cmd.start_pos, cmd.slot_id);
                break;
            case TpOp::ForwardLogits:
                forward_logits(toks.data(), cmd.T, cmd.start_pos, dummy_logits, cmd.slot_id);
                break;
            case TpOp::ForwardVerifyGreedy:
                dummy_out.resize(cmd.L);
                forward_verify_greedy(toks.data(), cmd.L, cmd.start_pos, dummy_out.data(), cmd.slot_id);
                break;
            case TpOp::ForwardVerifySampled:
                (void)forward_verify_sampled(toks.data(), cmd.L, cmd.start_pos, 0.0f, 1.0f, dummy_rng,
                                             nullptr, 0, nullptr, 0.0f, nullptr, cmd.slot_id);
                break;
            case TpOp::ForwardBatchDecode:
                dummy_out.resize(cmd.B);
                forward_batch_decode_greedy(toks.data(), s_ids.data(), pos.data(), cmd.B, dummy_out.data());
                break;
            case TpOp::ForwardBatchVerify:
            case TpOp::ForwardBatchVerifySampled:
                dummy_out.resize((size_t)cmd.B * cmd.L);
                forward_batch_verify_greedy(toks.data(), s_ids.data(), pos.data(), cmd.B, cmd.L, dummy_out.data());
                break;
            case TpOp::RollbackConv:
                rollback_conv_states(cmd.extra, cmd.slot_id);
                break;
            case TpOp::ClearSlotVision:
                clear_slot_vision(cmd.slot_id);
                break;
            case TpOp::PrepareSlotVision: {
                std::vector<PreprocessedImage> imgs((size_t)std::max(0, cmd.T));
                for (int i = 0; i < cmd.T; ++i) {
                    int32_t hdr[3] = {0, 0, 0};
                    tp_comm.ctrl.recv_bytes(hdr, sizeof(hdr));
                    imgs[i].grid_h = hdr[0];
                    imgs[i].grid_w = hdr[1];
                    if (hdr[2] > 0) {
                        imgs[i].patches_f32.resize((size_t)hdr[2]);
                        tp_comm.ctrl.recv_bytes(imgs[i].patches_f32.data(), (size_t)hdr[2] * sizeof(float));
                    }
                }
                prepare_slot_vision(cmd.slot_id, imgs, toks, cmd.extra);
                break;
            }
            default:
                break;
        }
    }
}

void Qwen4Model::set_expert_pool(ExpertPoolClient* pool, int deadline_ms) {
    expert_pool_ = pool;
    expert_pool_deadline_ms_ = (deadline_ms > 0) ? deadline_ms : kExpertPoolDefaultDeadlineMs;
    if (expert_pool_ != nullptr) {
        use_cuda_graph = false;
        use_tiered_graphs = false;
    }
}

std::string Qwen4Model::expert_pool_quant_format() const {
    if (checkpoint_moe_fp8) return "fp8";
    if (checkpoint_moe_mixed_q3_q2) return "q3_q2";
    if (checkpoint_moe_q3) return "q3";
    if (checkpoint_moe_q2) return "q2";
    return "nvfp4";
}

bool Qwen4Model::eval_routed_experts(
    int layer_idx, int T, int K,
    const uint16_t* act_bf16, const int32_t* ids, const float* weights,
    uint16_t* out_bf16) {
    if (!act_bf16 || !ids || !weights || !out_bf16) return false;
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layers.size())) return false;
    if (T <= 0 || T > max_batch_tokens || K <= 0 || K != cfg.num_experts_per_tok) return false;
    if (tp_size > 1 || stream_experts) return false;
    std::lock_guard<std::mutex> lk(expert_pool_eval_mu_);
    const size_t act_elems = static_cast<size_t>(T) * static_cast<size_t>(cfg.hidden_size);
    const size_t route_elems = static_cast<size_t>(T) * static_cast<size_t>(K);
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_mixed, act_bf16, act_elems * sizeof(uint16_t), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, ids, route_elems * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_topk_weights, weights, route_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    run_moe_layer(layer_idx, T, stream);
    Q4_CUDA_CHECK(cudaMemcpyAsync(out_bf16, d_sub_out, act_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream));
    Q4_CUDA_CHECK(cudaStreamSynchronize(stream));
    return true;
}

} // namespace ink
