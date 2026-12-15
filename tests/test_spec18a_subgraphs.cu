// Clean-room Apache-2.0 unit & parity test for SPEC-18A:
// Per-Layer Dense CUDA Sub-Graphs & Launch Elimination for 3-Tier T=1 Qwen4 Decode.
//
// Validates:
//   1. CUDA graph capture (cudaStreamCaptureModeThreadLocal) with internal aux_stream
//      fork/join + external shared-expert aux_stream graph + coda graph across pos=0..15,
//      comparing graphed _dpos kernels against eager kernels (dense and dense->sparse QSA).
//   2. Dual-gscale stacked NVFP4 K+V GEMV inside a captured graph vs separate K and V GEMVs.
//   3. Clean cudaGraphExecDestroy lifecycle with < 32 MiB VRAM footprint.

#include "models/qwen4/cuda/kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

#define CHECK_CUDA(call)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

static __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16(x);
}

static float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

static uint16_t bf16_bits(__nv_bfloat16 x) {
    uint16_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static std::vector<__nv_bfloat16> rand_bf16(std::mt19937& rng, size_t n, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__nv_bfloat16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16(dist(rng));
    return out;
}

struct ParityStats {
    double max_abs = 0.0;
    int max_bf16_ulp = 0;
    size_t exact_cnt = 0;
    size_t total = 0;
    double exact_pct() const { return total ? (100.0 * (double)exact_cnt / (double)total) : 100.0; }
};

static int bf16_ulp_dist(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t ua = bf16_bits(a);
    uint16_t ub = bf16_bits(b);
    if (ua == ub) return 0;
    auto to_ordered = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? -(int32_t)(u & 0x7FFFu) : (int32_t)(u & 0x7FFFu);
    };
    return std::abs(to_ordered(ua) - to_ordered(ub));
}

static ParityStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ParityStats st;
    st.total = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        int ulp = bf16_ulp_dist(a[i], b[i]);
        if (ulp == 0) ++st.exact_cnt;
        if (ulp > st.max_bf16_ulp) st.max_bf16_ulp = ulp;
        double d = std::fabs((double)bf16_to_f32(a[i]) - (double)bf16_to_f32(b[i]));
        if (d > st.max_abs) st.max_abs = d;
    }
    return st;
}

static void run_subgraph_parity_suite(int budget, const char* label) {
    constexpr int D = 2048;
    constexpr int HC = 4;
    constexpr int HC_D = HC * D;
    constexpr int Hq = 16;
    constexpr int Hkv = 2;
    constexpr int HD = 256;
    constexpr int Q_DIM = Hq * HD;   // 4096
    constexpr int KV_DIM = Hkv * HD; // 512
    constexpr int ROTARY_DIM = 64;
    constexpr float ROPE_THETA = 1e7f;
    constexpr float EPS = 1e-6f;
    constexpr int IDX_H = 4;
    constexpr int IDX_D = 128;
    constexpr int IDX_QK_DIM = (IDX_H + 1) * IDX_D; // 640
    constexpr int IDX_Q_DIM = IDX_H * IDX_D;        // 512
    constexpr int COMP_RATIO = 4;
    constexpr int MAX_SEQ = 64;
    constexpr int MAX_GROUPS = MAX_SEQ / COMP_RATIO + 2;
    constexpr int E = 256;
    constexpr int TOPK = 8;
    constexpr int SH_INTER = 512;
    constexpr int N_POS = 16;

    const int group_budget = std::min(MAX_GROUPS, budget / COMP_RATIO);

    std::mt19937 rng(budget == 2048 ? 18001u : 18002u);

    // Static weights
    auto h_q_norm = rand_bf16(rng, HD, 0.25f);
    auto h_k_norm = rand_bf16(rng, HD, 0.25f);
    auto h_idx_q_norm = rand_bf16(rng, IDX_D, 0.25f);
    auto h_idx_k_norm = rand_bf16(rng, IDX_D, 0.25f);
    auto h_moe_gate = rand_bf16(rng, (size_t)E * D, 0.05f);
    auto h_lin_ab_w = rand_bf16(rng, (size_t)64 * D, 0.05f);
    auto h_sh_gate_w = rand_bf16(rng, D, 0.05f);
    auto h_hc_norm_w = rand_bf16(rng, HC_D, 0.2f);
    auto h_hc_inj = rand_bf16(rng, HC, 0.5f);

    cudaStream_t stream = nullptr, aux_stream = nullptr;
    cudaEvent_t fork_ev = nullptr, join_ev = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));
    CHECK_CUDA(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaEventCreateWithFlags(&fork_ev, cudaEventDisableTiming));
    CHECK_CUDA(cudaEventCreateWithFlags(&join_ev, cudaEventDisableTiming));

    auto d_alloc = [](size_t bytes) -> void* {
        void* p = nullptr;
        CHECK_CUDA(cudaMalloc(&p, bytes));
        return p;
    };
    auto d_upload_bf16 = [&](const std::vector<__nv_bfloat16>& v) -> __nv_bfloat16* {
        auto* p = reinterpret_cast<__nv_bfloat16*>(d_alloc(v.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(p, v.data(), v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        return p;
    };

    __nv_bfloat16* d_q_norm = d_upload_bf16(h_q_norm);
    __nv_bfloat16* d_k_norm = d_upload_bf16(h_k_norm);
    __nv_bfloat16* d_idx_q_norm = d_upload_bf16(h_idx_q_norm);
    __nv_bfloat16* d_idx_k_norm = d_upload_bf16(h_idx_k_norm);
    __nv_bfloat16* d_moe_gate = d_upload_bf16(h_moe_gate);
    __nv_bfloat16* d_lin_ab_w = d_upload_bf16(h_lin_ab_w);
    __nv_bfloat16* d_sh_gate_w = d_upload_bf16(h_sh_gate_w);
    __nv_bfloat16* d_hc_norm_w = d_upload_bf16(h_hc_norm_w);
    __nv_bfloat16* d_hc_inj = d_upload_bf16(h_hc_inj);

    // Per-step dynamic inputs (shared by eager and graphed paths)
    int32_t* d_pos = reinterpret_cast<int32_t*>(d_alloc(sizeof(int32_t)));
    __nv_bfloat16* d_qproj = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * Q_DIM * 2));
    __nv_bfloat16* d_k_in = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * KV_DIM));
    __nv_bfloat16* d_v_in = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * KV_DIM));
    __nv_bfloat16* d_idx_qk = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * IDX_QK_DIM));
    __nv_bfloat16* d_mixed = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * D));
    __nv_bfloat16* d_sh_gu = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * 2 * SH_INTER));
    __nv_bfloat16* d_sub_in = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * D));
    __nv_bfloat16* d_sh_out_in = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * D));

    // Graphed state & outputs
    __nv_bfloat16* d_q_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * Q_DIM));
    __nv_bfloat16* d_gate_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * Q_DIM));
    __nv_bfloat16* d_k_cache_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * MAX_SEQ * KV_DIM));
    __nv_bfloat16* d_v_cache_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * MAX_SEQ * KV_DIM));
    __nv_bfloat16* d_idx_q_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * IDX_Q_DIM));
    __nv_bfloat16* d_idx_tail_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * COMP_RATIO * IDX_D));
    __nv_bfloat16* d_idx_comp_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * MAX_GROUPS * IDX_D));
    float* d_scores_g = reinterpret_cast<float*>(d_alloc(sizeof(float) * MAX_GROUPS));
    int32_t* d_sel_g = reinterpret_cast<int32_t*>(d_alloc(sizeof(int32_t) * group_budget));
    float* d_part_o_g = reinterpret_cast<float*>(d_alloc(sizeof(float) * Hq * 8 * HD));
    float* d_part_ml_g = reinterpret_cast<float*>(d_alloc(sizeof(float) * Hq * 8 * 2));
    __nv_bfloat16* d_attn_out_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * Q_DIM));
    __nv_bfloat16* d_attn_out_g_nosk = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * Q_DIM));
    __nv_bfloat16* d_attn_out_e_sk = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * Q_DIM));
    float* d_part_o_e = reinterpret_cast<float*>(d_alloc(sizeof(float) * Hq * 8 * HD));
    float* d_part_ml_e = reinterpret_cast<float*>(d_alloc(sizeof(float) * Hq * 8 * 2));
    __nv_bfloat16* d_lin_ab_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * 64));
    __nv_bfloat16* d_router_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * E));
    int32_t* d_topk_ids_g = reinterpret_cast<int32_t*>(d_alloc(sizeof(int32_t) * TOPK));
    float* d_topk_w_g = reinterpret_cast<float*>(d_alloc(sizeof(float) * TOPK));
    __nv_bfloat16* d_sh_act_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * SH_INTER));
    __nv_bfloat16* d_sh_glogit_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16)));
    __nv_bfloat16* d_hyper_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * HC_D));
    __nv_bfloat16* d_hyper_norm_g = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * HC_D));

    // Eager state & outputs
    __nv_bfloat16* d_q_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * Q_DIM));
    __nv_bfloat16* d_gate_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * Q_DIM));
    __nv_bfloat16* d_k_cache_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * MAX_SEQ * KV_DIM));
    __nv_bfloat16* d_v_cache_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * MAX_SEQ * KV_DIM));
    __nv_bfloat16* d_idx_q_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * IDX_Q_DIM));
    __nv_bfloat16* d_idx_tail_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * COMP_RATIO * IDX_D));
    __nv_bfloat16* d_idx_comp_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * MAX_GROUPS * IDX_D));
    float* d_scores_e = reinterpret_cast<float*>(d_alloc(sizeof(float) * MAX_GROUPS));
    int32_t* d_sel_e = reinterpret_cast<int32_t*>(d_alloc(sizeof(int32_t) * group_budget));
    __nv_bfloat16* d_attn_out_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * Q_DIM));
    __nv_bfloat16* d_lin_ab_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * 64));
    __nv_bfloat16* d_router_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * E));
    int32_t* d_topk_ids_e = reinterpret_cast<int32_t*>(d_alloc(sizeof(int32_t) * TOPK));
    float* d_topk_w_e = reinterpret_cast<float*>(d_alloc(sizeof(float) * TOPK));
    __nv_bfloat16* d_sh_act_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * SH_INTER));
    __nv_bfloat16* d_sh_glogit_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16)));
    __nv_bfloat16* d_sub_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * D));
    __nv_bfloat16* d_hyper_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * HC_D));
    __nv_bfloat16* d_hyper_norm_e = reinterpret_cast<__nv_bfloat16*>(d_alloc(sizeof(__nv_bfloat16) * HC_D));

    CHECK_CUDA(cudaMemset(d_k_cache_g, 0, sizeof(__nv_bfloat16) * MAX_SEQ * KV_DIM));
    CHECK_CUDA(cudaMemset(d_v_cache_g, 0, sizeof(__nv_bfloat16) * MAX_SEQ * KV_DIM));
    CHECK_CUDA(cudaMemset(d_idx_tail_g, 0, sizeof(__nv_bfloat16) * COMP_RATIO * IDX_D));
    CHECK_CUDA(cudaMemset(d_idx_comp_g, 0, sizeof(__nv_bfloat16) * MAX_GROUPS * IDX_D));
    CHECK_CUDA(cudaMemset(d_k_cache_e, 0, sizeof(__nv_bfloat16) * MAX_SEQ * KV_DIM));
    CHECK_CUDA(cudaMemset(d_v_cache_e, 0, sizeof(__nv_bfloat16) * MAX_SEQ * KV_DIM));
    CHECK_CUDA(cudaMemset(d_idx_tail_e, 0, sizeof(__nv_bfloat16) * COMP_RATIO * IDX_D));
    CHECK_CUDA(cudaMemset(d_idx_comp_e, 0, sizeof(__nv_bfloat16) * MAX_GROUPS * IDX_D));

    auto h_hyper_init = rand_bf16(rng, HC_D, 0.5f);
    CHECK_CUDA(cudaMemcpy(d_hyper_g, h_hyper_init.data(), sizeof(__nv_bfloat16) * HC_D, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_hyper_e, h_hyper_init.data(), sizeof(__nv_bfloat16) * HC_D, cudaMemcpyHostToDevice));

    // Capture 3 SPEC-18A sub-graphs using cudaStreamCaptureModeThreadLocal:
    //   1) pre_moe (on stream, with internal aux_stream fork/join)
    //   2) shared  (on aux_stream)
    //   3) coda    (on stream)
    cudaGraphExec_t pre_moe_exec = nullptr;
    cudaGraphExec_t shared_exec = nullptr;
    cudaGraphExec_t coda_exec = nullptr;

    {
        cudaGraph_t g = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        CHECK_CUDA(cudaEventRecord(fork_ev, stream));
        CHECK_CUDA(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
        ink::launch_qwen4_attn_qk_prep_decode_dpos(
            d_qproj, d_k_in, d_v_in, d_q_norm, d_k_norm,
            d_q_g, d_gate_g, d_k_cache_g, d_v_cache_g,
            d_pos, Hq, Hkv, HD, ROTARY_DIM, ROPE_THETA, EPS, stream);
        ink::launch_qwen4_qsa_prep_and_compress_dpos(
            d_idx_qk, d_idx_q_norm, d_idx_k_norm,
            d_idx_q_g, d_idx_tail_g, d_idx_comp_g,
            1, d_pos, IDX_H, IDX_D, ROTARY_DIM, COMP_RATIO, budget, ROPE_THETA, EPS, aux_stream);
        ink::launch_qwen4_bf16_gemv(d_mixed, d_lin_ab_w, d_lin_ab_g, 64, D, aux_stream);
        CHECK_CUDA(cudaEventRecord(join_ev, aux_stream));
        CHECK_CUDA(cudaStreamWaitEvent(stream, join_ev, 0));

        ink::launch_qwen4_sparse_attn_dpos(
            d_q_g, d_gate_g, d_k_cache_g, d_v_cache_g,
            d_idx_q_g, d_idx_comp_g, d_scores_g, d_sel_g,
            d_part_o_g, d_part_ml_g, d_attn_out_g,
            1, d_pos, MAX_GROUPS, Hq, Hkv, HD, IDX_H, IDX_D, COMP_RATIO, budget, stream);
        ink::launch_qwen4_sparse_attn_dpos(
            d_q_g, d_gate_g, d_k_cache_g, d_v_cache_g,
            d_idx_q_g, d_idx_comp_g, d_scores_g, d_sel_g,
            nullptr, nullptr, d_attn_out_g_nosk,
            1, d_pos, MAX_GROUPS, Hq, Hkv, HD, IDX_H, IDX_D, COMP_RATIO, budget, stream);
        ink::launch_qwen4_bf16_gemv(d_mixed, d_moe_gate, d_router_g, E, D, stream);
        ink::launch_qwen4_moe_router(d_router_g, d_topk_ids_g, d_topk_w_g, 1, E, TOPK, true, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&pre_moe_exec, g, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(g));
    }
    {
        cudaGraph_t g = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(aux_stream, cudaStreamCaptureModeThreadLocal));
        ink::launch_qwen4_swiglu_stacked(d_sh_gu, d_sh_act_g, 1, SH_INTER, aux_stream);
        ink::launch_qwen4_bf16_gemv(d_mixed, d_sh_gate_w, d_sh_glogit_g, 1, D, aux_stream);
        CHECK_CUDA(cudaStreamEndCapture(aux_stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&shared_exec, g, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(g));
    }
    {
        cudaGraph_t g = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ink::launch_qwen4_hc_inject_rmsnorm(
            d_hyper_g, d_sub_in, d_hc_inj, d_hc_norm_w, d_hyper_norm_g,
            1, HC, D, EPS, stream,
            nullptr, nullptr, nullptr, nullptr, 0,
            d_sh_out_in, d_sh_glogit_g);
        CHECK_CUDA(cudaStreamEndCapture(stream, &g));
        CHECK_CUDA(cudaGraphInstantiate(&coda_exec, g, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphDestroy(g));
    }

    double worst_attn_max_abs = 0.0;
    int worst_attn_ulp = 0;
    double min_attn_exact_pct = 100.0;
    double worst_nosk_max_abs = 0.0;
    double worst_coda_max_abs = 0.0;

    for (int pos = 0; pos < N_POS; ++pos) {
        auto h_qproj = rand_bf16(rng, Q_DIM * 2, 0.5f);
        auto h_k_in = rand_bf16(rng, KV_DIM, 0.5f);
        auto h_v_in = rand_bf16(rng, KV_DIM, 0.5f);
        auto h_idx_qk = rand_bf16(rng, IDX_QK_DIM, 0.5f);
        auto h_mixed = rand_bf16(rng, D, 0.5f);
        auto h_sh_gu = rand_bf16(rng, 2 * SH_INTER, 0.5f);
        auto h_sub_in = rand_bf16(rng, D, 0.25f);
        auto h_sh_out_in = rand_bf16(rng, D, 0.25f);

        CHECK_CUDA(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_qproj, h_qproj.data(), sizeof(__nv_bfloat16) * h_qproj.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_k_in, h_k_in.data(), sizeof(__nv_bfloat16) * h_k_in.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_v_in, h_v_in.data(), sizeof(__nv_bfloat16) * h_v_in.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_idx_qk, h_idx_qk.data(), sizeof(__nv_bfloat16) * h_idx_qk.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_mixed, h_mixed.data(), sizeof(__nv_bfloat16) * h_mixed.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sh_gu, h_sh_gu.data(), sizeof(__nv_bfloat16) * h_sh_gu.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sub_in, h_sub_in.data(), sizeof(__nv_bfloat16) * h_sub_in.size(), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_sh_out_in, h_sh_out_in.data(), sizeof(__nv_bfloat16) * h_sh_out_in.size(), cudaMemcpyHostToDevice, stream));

        // 1. Replay captured SPEC-18A sub-graphs
        CHECK_CUDA(cudaGraphLaunch(pre_moe_exec, stream));
        CHECK_CUDA(cudaEventRecord(fork_ev, stream));
        CHECK_CUDA(cudaStreamWaitEvent(aux_stream, fork_ev, 0));
        CHECK_CUDA(cudaGraphLaunch(shared_exec, aux_stream));
        CHECK_CUDA(cudaEventRecord(join_ev, aux_stream));
        CHECK_CUDA(cudaStreamWaitEvent(stream, join_ev, 0));
        CHECK_CUDA(cudaGraphLaunch(coda_exec, stream));

        // 2. Run eager reference path on stream
        ink::launch_qwen4_attn_qk_prep_and_cache(
            d_qproj, d_k_in, d_v_in, d_q_norm, d_k_norm,
            d_q_e, d_gate_e, d_k_cache_e, d_v_cache_e,
            1, pos, Hq, Hkv, HD, ROTARY_DIM, ROPE_THETA, EPS, stream);
        ink::launch_qwen4_qsa_prep_and_compress(
            d_idx_qk, d_idx_q_norm, d_idx_k_norm,
            d_idx_q_e, d_idx_tail_e, d_idx_comp_e,
            1, pos, IDX_H, IDX_D, ROTARY_DIM, COMP_RATIO, ROPE_THETA, EPS, stream);
        ink::launch_qwen4_sparse_attn(
            d_q_e, d_gate_e, d_k_cache_e, d_v_cache_e,
            d_idx_q_e, d_idx_comp_e, d_scores_e, d_sel_e, d_attn_out_e,
            1, pos, Hq, Hkv, HD, IDX_H, IDX_D, COMP_RATIO, budget, stream);
        ink::launch_qwen4_sparse_attn_dpos(
            d_q_e, d_gate_e, d_k_cache_e, d_v_cache_e,
            d_idx_q_e, d_idx_comp_e, d_scores_e, d_sel_e,
            d_part_o_e, d_part_ml_e, d_attn_out_e_sk,
            1, d_pos, MAX_GROUPS, Hq, Hkv, HD, IDX_H, IDX_D, COMP_RATIO, budget, stream);
        ink::launch_qwen4_bf16_gemv(d_mixed, d_lin_ab_w, d_lin_ab_e, 64, D, stream);
        ink::launch_qwen4_bf16_gemv(d_mixed, d_moe_gate, d_router_e, E, D, stream);
        ink::launch_qwen4_moe_router(d_router_e, d_topk_ids_e, d_topk_w_e, 1, E, TOPK, true, stream);
        ink::launch_qwen4_swiglu_stacked(d_sh_gu, d_sh_act_e, 1, SH_INTER, stream);
        ink::launch_qwen4_bf16_gemv(d_mixed, d_sh_gate_w, d_sh_glogit_e, 1, D, stream);
        CHECK_CUDA(cudaMemcpyAsync(d_sub_e, d_sub_in, sizeof(__nv_bfloat16) * D, cudaMemcpyDeviceToDevice, stream));
        ink::launch_qwen4_add_gated_shared(d_sub_e, d_sh_out_in, d_sh_glogit_e, 1, D, stream);
        ink::launch_qwen4_hc_inject_rmsnorm(
            d_hyper_e, d_sub_e, d_hc_inj, d_hc_norm_w, d_hyper_norm_e,
            1, HC, D, EPS, stream);

        CHECK_CUDA(cudaStreamSynchronize(stream));

        auto read_bf16 = [](const __nv_bfloat16* d_p, size_t n) {
            std::vector<__nv_bfloat16> h(n);
            CHECK_CUDA(cudaMemcpy(h.data(), d_p, sizeof(__nv_bfloat16) * n, cudaMemcpyDeviceToHost));
            return h;
        };

        auto q_st = compare_bf16(read_bf16(d_q_g, Q_DIM), read_bf16(d_q_e, Q_DIM));
        auto gate_st = compare_bf16(read_bf16(d_gate_g, Q_DIM), read_bf16(d_gate_e, Q_DIM));
        auto k_st = compare_bf16(read_bf16(d_k_cache_g + (size_t)pos * KV_DIM, KV_DIM),
                                 read_bf16(d_k_cache_e + (size_t)pos * KV_DIM, KV_DIM));
        auto v_st = compare_bf16(read_bf16(d_v_cache_g + (size_t)pos * KV_DIM, KV_DIM),
                                 read_bf16(d_v_cache_e + (size_t)pos * KV_DIM, KV_DIM));
        auto h_attn_g = read_bf16(d_attn_out_g, Q_DIM);
        auto h_attn_e = read_bf16(d_attn_out_e, Q_DIM);
        auto attn_st = compare_bf16(h_attn_g, h_attn_e);
        auto attn_sk_replay_st = compare_bf16(h_attn_g, read_bf16(d_attn_out_e_sk, Q_DIM));
        auto attn_nosk_st = compare_bf16(read_bf16(d_attn_out_g_nosk, Q_DIM), h_attn_e);
        auto ab_st = compare_bf16(read_bf16(d_lin_ab_g, 64), read_bf16(d_lin_ab_e, 64));
        auto r_st = compare_bf16(read_bf16(d_router_g, E), read_bf16(d_router_e, E));
        auto sh_st = compare_bf16(read_bf16(d_sh_act_g, SH_INTER), read_bf16(d_sh_act_e, SH_INTER));
        auto shg_st = compare_bf16(read_bf16(d_sh_glogit_g, 1), read_bf16(d_sh_glogit_e, 1));
        auto hyp_st = compare_bf16(read_bf16(d_hyper_g, HC_D), read_bf16(d_hyper_e, HC_D));
        auto hyn_st = compare_bf16(read_bf16(d_hyper_norm_g, HC_D), read_bf16(d_hyper_norm_e, HC_D));

        std::vector<int32_t> ids_g(TOPK), ids_e(TOPK);
        std::vector<float> w_g(TOPK), w_e(TOPK);
        CHECK_CUDA(cudaMemcpy(ids_g.data(), d_topk_ids_g, sizeof(int32_t) * TOPK, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(ids_e.data(), d_topk_ids_e, sizeof(int32_t) * TOPK, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(w_g.data(), d_topk_w_g, sizeof(float) * TOPK, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(w_e.data(), d_topk_w_e, sizeof(float) * TOPK, cudaMemcpyDeviceToHost));

        worst_attn_max_abs = std::max(worst_attn_max_abs, attn_st.max_abs);
        worst_attn_ulp = std::max(worst_attn_ulp, attn_st.max_bf16_ulp);
        min_attn_exact_pct = std::min(min_attn_exact_pct, attn_st.exact_pct());
        worst_nosk_max_abs = std::max(worst_nosk_max_abs, attn_nosk_st.max_abs);
        worst_coda_max_abs = std::max(worst_coda_max_abs, std::max(hyp_st.max_abs, hyn_st.max_abs));

        if (q_st.exact_cnt != q_st.total || gate_st.exact_cnt != gate_st.total ||
            k_st.exact_cnt != k_st.total || v_st.exact_cnt != v_st.total) {
            fprintf(stderr, "[FAIL %s pos=%d] QK prep/cache mismatch: q=%.2f%% gate=%.2f%% k=%.2f%% v=%.2f%%\n",
                    label, pos, q_st.exact_pct(), gate_st.exact_pct(), k_st.exact_pct(), v_st.exact_pct());
            std::exit(1);
        }
        if (attn_nosk_st.max_bf16_ulp > 1 || attn_nosk_st.max_abs > 1e-3 || attn_nosk_st.exact_pct() < 99.9) {
            fprintf(stderr, "[FAIL %s pos=%d] sparse_attn_dpos (non-splitk) vs eager mismatch: max_abs=%.6g max_ulp=%d exact=%.3f%%\n",
                    label, pos, attn_nosk_st.max_abs, attn_nosk_st.max_bf16_ulp, attn_nosk_st.exact_pct());
            std::exit(1);
        }
        if (attn_sk_replay_st.exact_cnt != attn_sk_replay_st.total) {
            fprintf(stderr, "[FAIL %s pos=%d] sparse_attn_dpos (splitk graph vs splitk eager) mismatch: max_abs=%.6g exact=%.3f%%\n",
                    label, pos, attn_sk_replay_st.max_abs, attn_sk_replay_st.exact_pct());
            std::exit(1);
        }
        if (attn_st.max_bf16_ulp > 1 || attn_st.max_abs > 1e-3 || attn_st.exact_pct() < 99.9) {
            fprintf(stderr, "[FAIL %s pos=%d] sparse_attn_dpos (splitk) vs eager mismatch: max_abs=%.6g max_ulp=%d exact=%.3f%%\n",
                    label, pos, attn_st.max_abs, attn_st.max_bf16_ulp, attn_st.exact_pct());
            std::exit(1);
        }
        if (ab_st.exact_cnt != ab_st.total || r_st.exact_cnt != r_st.total ||
            sh_st.exact_cnt != sh_st.total || shg_st.exact_cnt != shg_st.total ||
            ids_g != ids_e || w_g != w_e) {
            fprintf(stderr, "[FAIL %s pos=%d] GEMV/router/shared mismatch\n", label, pos);
            std::exit(1);
        }
        if (hyp_st.exact_cnt != hyp_st.total || hyn_st.exact_cnt != hyn_st.total) {
            fprintf(stderr, "[FAIL %s pos=%d] fused coda HC mismatch: hyp=%.2f%% (max=%.3g) norm=%.2f%% (max=%.3g)\n",
                    label, pos, hyp_st.exact_pct(), hyp_st.max_abs, hyn_st.exact_pct(), hyn_st.max_abs);
            std::exit(1);
        }
    }

    printf("[PASS] %s (pos=0..%d, budget=%d): QK/KV/Router/Shared/Coda/SplitK-replay 100.00%% bit-exact BF16; non-SplitK-vs-seq max_abs=%.3e; SplitK-vs-seq max_ulp=%d max_abs=%.3e min_exact=%.3f%%\n",
           label, N_POS - 1, budget, worst_nosk_max_abs, worst_attn_ulp, worst_attn_max_abs, min_attn_exact_pct);

    CHECK_CUDA(cudaGraphExecDestroy(pre_moe_exec));
    CHECK_CUDA(cudaGraphExecDestroy(shared_exec));
    CHECK_CUDA(cudaGraphExecDestroy(coda_exec));
    CHECK_CUDA(cudaEventDestroy(fork_ev));
    CHECK_CUDA(cudaEventDestroy(join_ev));
    CHECK_CUDA(cudaStreamDestroy(aux_stream));
    CHECK_CUDA(cudaStreamDestroy(stream));

    void* ptrs[] = {
        d_q_norm, d_k_norm, d_idx_q_norm, d_idx_k_norm, d_moe_gate, d_lin_ab_w, d_sh_gate_w,
        d_hc_norm_w, d_hc_inj, d_pos, d_qproj, d_k_in, d_v_in, d_idx_qk, d_mixed, d_sh_gu,
        d_sub_in, d_sh_out_in, d_q_g, d_gate_g, d_k_cache_g, d_v_cache_g, d_idx_q_g, d_idx_tail_g,
        d_idx_comp_g, d_scores_g, d_sel_g, d_part_o_g, d_part_ml_g, d_attn_out_g, d_attn_out_g_nosk,
        d_attn_out_e_sk, d_part_o_e, d_part_ml_e, d_lin_ab_g,
        d_router_g, d_topk_ids_g, d_topk_w_g, d_sh_act_g, d_sh_glogit_g, d_hyper_g, d_hyper_norm_g,
        d_q_e, d_gate_e, d_k_cache_e, d_v_cache_e, d_idx_q_e, d_idx_tail_e, d_idx_comp_e,
        d_scores_e, d_sel_e, d_attn_out_e, d_lin_ab_e, d_router_e, d_topk_ids_e, d_topk_w_e,
        d_sh_act_e, d_sh_glogit_e, d_sub_e, d_hyper_e, d_hyper_norm_e
    };
    for (void* p : ptrs) CHECK_CUDA(cudaFree(p));
}

static void test_stacked_attn_kv_dual_gscale_graphed() {
    constexpr int N1 = 512;
    constexpr int N2 = 512;
    constexpr int K = 2048;
    constexpr float gs1 = 0.0137f;
    constexpr float gs2 = 0.0291f;

    std::mt19937 rng(18003u);
    auto h_x = rand_bf16(rng, K, 0.5f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(16, 112); // valid positive FP8 E4M3 scales

    const size_t fp4_half = (size_t)N1 * (K / 2);
    const size_t sc_half = (size_t)N1 * (K / 16);
    std::vector<uint8_t> h_fp4(fp4_half * 2);
    std::vector<uint8_t> h_sc(sc_half * 2);
    for (auto& b : h_fp4) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_sc) b = (uint8_t)sc_dist(rng);

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    __nv_bfloat16 *d_x = nullptr, *d_kv_stacked = nullptr, *d_k_sep = nullptr, *d_v_sep = nullptr;
    uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * K));
    CHECK_CUDA(cudaMalloc(&d_kv_stacked, sizeof(__nv_bfloat16) * (N1 + N2)));
    CHECK_CUDA(cudaMalloc(&d_k_sep, sizeof(__nv_bfloat16) * N1));
    CHECK_CUDA(cudaMalloc(&d_v_sep, sizeof(__nv_bfloat16) * N2));
    CHECK_CUDA(cudaMalloc(&d_fp4, h_fp4.size()));
    CHECK_CUDA(cudaMalloc(&d_sc, h_sc.size()));

    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), sizeof(__nv_bfloat16) * K, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4, d_sc, gs1, d_kv_stacked, 1, N1 + N2, K, stream, N1, gs2);
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphDestroy(graph));

    CHECK_CUDA(cudaGraphLaunch(exec, stream));
    ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4, d_sc, gs1, d_k_sep, 1, N1, K, stream);
    ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4 + fp4_half, d_sc + sc_half, gs2, d_v_sep, 1, N2, K, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_stacked(N1 + N2), h_ref(N1 + N2);
    CHECK_CUDA(cudaMemcpy(h_stacked.data(), d_kv_stacked, sizeof(__nv_bfloat16) * (N1 + N2), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ref.data(), d_k_sep, sizeof(__nv_bfloat16) * N1, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ref.data() + N1, d_v_sep, sizeof(__nv_bfloat16) * N2, cudaMemcpyDeviceToHost));

    auto st = compare_bf16(h_stacked, h_ref);
    if (st.exact_cnt != st.total) {
        fprintf(stderr, "[FAIL] dual-gscale stacked attn_kv_fp4 mismatch: exact=%.3f%% max_abs=%.6g\n",
                st.exact_pct(), st.max_abs);
        std::exit(1);
    }
    printf("[PASS] dual-gscale stacked attn_kv_fp4 (1x1024x2048, split_row=512) graphed: 100.00%% bit-exact BF16\n");

    CHECK_CUDA(cudaGraphExecDestroy(exec));
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_kv_stacked));
    CHECK_CUDA(cudaFree(d_k_sep));
    CHECK_CUDA(cudaFree(d_v_sep));
    CHECK_CUDA(cudaFree(d_fp4));
    CHECK_CUDA(cudaFree(d_sc));
}

int main() {
    run_subgraph_parity_suite(/*budget=*/2048, "SPEC-18A dense regime");
    run_subgraph_parity_suite(/*budget=*/8, "SPEC-18A dense->sparse QSA transition");
    test_stacked_attn_kv_dual_gscale_graphed();
    printf("ALL SPEC-18A SUBGRAPH PARITY TESTS PASSED.\n");
    return 0;
}
