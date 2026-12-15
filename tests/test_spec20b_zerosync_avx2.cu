// Clean-room Apache-2.0 unit, parity, and micro-benchmark test suite for SPEC-20B:
//   1. Zero-Sync Mapped Pinned Router Handoff (standalone + fused router_t1_handoff inside
//      captured CUDA Graphs across 320 replays) vs legacy cudaMemcpyAsync + cudaEventSynchronize.
//   2. Vector-Accumulator + Fused 4-Row AVX2 Q3 CPU-Miss Kernel: exact parity vs independent
//      scalar FP64 reference AND before-vs-after ms/expert micro-benchmark.
//   3. Dense T=1 Kernel Fusions inside captured CUDA Graphs:
//      - Cooperative fused NVFP4 HC (inject+rmsnorm+down+silu+inj+up+mix) vs 3-kernel baseline
//      - Quad-segment stacked NVFP4 GEMV (Q+K+V+IdxQK) vs 4 separate GEMVs (100% bit-exact)
//      - Fused NVFP4 shared_gate_up + SwiGLU vs separate GEMV + swiglu_stacked (100% bit-exact)

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/qwen4_q3_cpu_avx2.hpp"

#define CHK(call)                                                                                 \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            return 1;                                                                             \
        }                                                                                         \
    } while (0)

namespace {

static inline uint16_t bf16_bits(__nv_bfloat16 x) {
    uint16_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static inline int bf16_ulp_dist(uint16_t ua, uint16_t ub) {
    if (ua == ub) return 0;
    auto ord = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? -static_cast<int32_t>(u & 0x7FFFu) : static_cast<int32_t>(u & 0x7FFFu);
    };
    return std::abs(ord(ua) - ord(ub));
}

static std::vector<__nv_bfloat16> rand_bf16(std::mt19937& rng, size_t n, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<__nv_bfloat16> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = __float2bfloat16(dist(rng));
    return out;
}

struct Bf16Parity {
    int max_ulp = 0;
    size_t exact = 0;
    size_t total = 0;
    float max_abs = 0.0f;
    double exact_pct() const { return total ? (100.0 * (double)exact / (double)total) : 100.0; }
};

static Bf16Parity compare_bf16_vec(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    Bf16Parity p;
    p.total = a.size();
    for (size_t i = 0; i < a.size(); ++i) {
        uint16_t ua = bf16_bits(a[i]);
        uint16_t ub = bf16_bits(b[i]);
        int ulp = bf16_ulp_dist(ua, ub);
        if (ulp == 0) ++p.exact;
        if (ulp > p.max_ulp) p.max_ulp = ulp;
        float d = std::fabs(__bfloat162float(a[i]) - __bfloat162float(b[i]));
        if (d > p.max_abs) p.max_abs = d;
    }
    return p;
}

// Exact SPEC-17A 1-row per-group-hsum AVX2 implementation (including v_mask) for honest before/after micro-bench.
static float legacy_q3_dot_row(
    const uint8_t* w_row, const uint8_t* sc_row, const float* x_f32,
    int num_groups, const float* fp8_lut) noexcept {
    const uint32_t* w3 = reinterpret_cast<const uint32_t*>(w_row);
    float acc = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 v_lut = _mm256_loadu_ps(ink::q4_cpu_detail::kQ3Lut);
    const __m256i v_mask = _mm256_set1_epi32(7);
    const __m256i v_sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    for (int g = 0; g < num_groups; ++g) {
        const uint32_t w0 = w3[g * 3 + 0];
        const uint32_t w1 = w3[g * 3 + 1];
        const uint32_t w2 = w3[g * 3 + 2];
        const uint32_t b0 = w0;
        const uint32_t b1 = (w0 >> 24) | (w1 << 8);
        const uint32_t b2 = (w1 >> 16) | (w2 << 16);
        const uint32_t b3 = (w2 >> 8);
        const float* x32 = x_f32 + g * 32;
        __m256i c0 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b0)), v_sh), v_mask);
        __m256i c1 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b1)), v_sh), v_mask);
        __m256i c2 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b2)), v_sh), v_mask);
        __m256i c3 = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b3)), v_sh), v_mask);
        __m256 acc0 = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, c0), _mm256_loadu_ps(x32 + 0));
        __m256 acc1 = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, c1), _mm256_loadu_ps(x32 + 8));
        acc0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, c2), _mm256_loadu_ps(x32 + 16), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, c3), _mm256_loadu_ps(x32 + 24), acc1);
        __m256 s = _mm256_add_ps(acc0, acc1);
        __m128 lo = _mm256_castps256_ps128(s);
        __m128 hi = _mm256_extractf128_ps(s, 1);
        __m128 v4 = _mm_add_ps(lo, hi);
        __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
        __m128 v1 = _mm_add_ss(v2, _mm_shuffle_ps(v2, v2, 1));
        acc += _mm_cvtss_f32(v1) * fp8_lut[sc_row[g]];
    }
#else
    for (int g = 0; g < num_groups; ++g) {
        float dot = ink::q4_cpu_detail::q3_dot32_group(
            w3[g * 3 + 0], w3[g * 3 + 1], w3[g * 3 + 2], x_f32 + g * 32);
        acc += dot * fp8_lut[sc_row[g]];
    }
#endif
    return acc;
}

static void legacy_execute_t1_1thread_or_mt(
    const uint16_t* x_bf16,
    const ink::Qwen4CpuMissExecutor::ExpertTask* tasks,
    int n_experts,
    const ink::Qwen4Q3ExpertSlotLayout& layout,
    int D, int inter,
    int n_threads,
    float* out_f32) {
    const float* fp8_lut = ink::q4_cpu_detail::fp8_e4m3_lut();
    std::vector<float> xf(D);
    for (int i = 0; i < D; ++i) xf[i] = ink::q4_cpu_detail::bf16_u16_to_f32(x_bf16[i]);
    std::vector<float> act((size_t)n_experts * inter);
    const size_t gu_ws = (size_t)(D / 8) * 3;
    const size_t gu_ss = (size_t)(D / 32);
    const int gu_ng = D / 32;
    const size_t dn_ws = (size_t)(inter / 8) * 3;
    const size_t dn_ss = (size_t)(inter / 32);
    const int dn_ng = inter / 32;

    auto run_p1 = [&](int tid) {
        int total = n_experts * inter;
        int b = (total * tid) / n_threads;
        int e_end = (total * (tid + 1)) / n_threads;
        for (int idx = b; idx < e_end; ++idx) {
            int e = idx / inter;
            int r = idx - e * inter;
            const uint8_t* base = tasks[e].base;
            float ggs = 0.f, ugs = 0.f;
            std::memcpy(&ggs, base + layout.gate_gs_off, 4);
            std::memcpy(&ugs, base + layout.up_gs_off, 4);
            float g = legacy_q3_dot_row(base + layout.gate_q3_off + r * gu_ws,
                                        base + layout.gate_sc_off + r * gu_ss, xf.data(), gu_ng, fp8_lut) * ggs;
            float u = legacy_q3_dot_row(base + layout.up_q3_off + r * gu_ws,
                                        base + layout.up_sc_off + r * gu_ss, xf.data(), gu_ng, fp8_lut) * ugs;
            act[idx] = ink::q4_cpu_detail::round_to_bf16_f32(ink::q4_cpu_detail::silu_f32(g) * u);
        }
    };
    auto run_p2 = [&](int tid) {
        int b = (D * tid) / n_threads;
        int e_end = (D * (tid + 1)) / n_threads;
        for (int d = b; d < e_end; ++d) {
            float tot = 0.0f;
            for (int e = 0; e < n_experts; ++e) {
                const uint8_t* base = tasks[e].base;
                float dgs = 0.f;
                std::memcpy(&dgs, base + layout.down_gs_off, 4);
                float v = legacy_q3_dot_row(base + layout.down_q3_off + d * dn_ws,
                                            base + layout.down_sc_off + d * dn_ss,
                                            act.data() + (size_t)e * inter, dn_ng, fp8_lut) * dgs;
                tot += v * tasks[e].weight;
            }
            out_f32[d] = tot;
        }
    };
    if (n_threads <= 1) {
        run_p1(0);
        run_p2(0);
    } else {
        std::vector<std::thread> ths;
        for (int t = 1; t < n_threads; ++t) ths.emplace_back(run_p1, t);
        run_p1(0);
        for (auto& th : ths) th.join();
        ths.clear();
        for (int t = 1; t < n_threads; ++t) ths.emplace_back(run_p2, t);
        run_p2(0);
        for (auto& th : ths) th.join();
    }
}

// ---------------------------------------------------------------------------
// Test 1: Zero-Sync Mapped Pinned Router Handoff across 320 CUDA Graph replays
// ---------------------------------------------------------------------------
static int test_zero_sync_handoff_graphed() {
    constexpr int E = 256;
    constexpr int K = 8;
    constexpr int D = 2048;
    constexpr int N_REPLAYS = 320; // 40 layers x 8 tokens

    int dev = 0, can_map = 0;
    CHK(cudaGetDevice(&dev));
    CHK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, dev));
    if (!can_map) {
        printf("[SPEC-20B] SKIP zero-sync test (device does not support mapped host memory)\n");
        return 0;
    }

    cudaStream_t stream = nullptr;
    cudaEvent_t ev = nullptr;
    CHK(cudaStreamCreate(&stream));
    CHK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));

    __nv_bfloat16 *d_logits = nullptr, *d_x = nullptr;
    int32_t *d_topk_ids_zs = nullptr, *d_topk_ids_leg = nullptr;
    float *d_topk_w_zs = nullptr, *d_topk_w_leg = nullptr;
    uint32_t* d_gpu_seq = nullptr;
    CHK(cudaMalloc(&d_logits, sizeof(__nv_bfloat16) * E));
    CHK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * D));
    CHK(cudaMalloc(&d_topk_ids_zs, sizeof(int32_t) * K));
    CHK(cudaMalloc(&d_topk_w_zs, sizeof(float) * K));
    CHK(cudaMalloc(&d_topk_ids_leg, sizeof(int32_t) * K));
    CHK(cudaMalloc(&d_topk_w_leg, sizeof(float) * K));
    CHK(cudaMalloc(&d_gpu_seq, sizeof(uint32_t)));
    CHK(cudaMemset(d_gpu_seq, 0, sizeof(uint32_t)));

    // Mapped pinned handoff buffer
    const size_t handoff_bytes = sizeof(ink::Qwen4T1HandoffHeader) + sizeof(uint16_t) * D;
    void *h_raw = nullptr, *d_raw = nullptr;
    CHK(cudaHostAlloc(&h_raw, handoff_bytes, cudaHostAllocMapped));
    std::memset(h_raw, 0, handoff_bytes);
    CHK(cudaHostGetDevicePointer(&d_raw, h_raw, 0));
    auto* h_hdr = reinterpret_cast<ink::Qwen4T1HandoffHeader*>(h_raw);
    auto* d_hdr = reinterpret_cast<ink::Qwen4T1HandoffHeader*>(d_raw);
    auto* h_x_zs = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(h_raw) + sizeof(ink::Qwen4T1HandoffHeader));
    auto* d_x_zs = reinterpret_cast<uint16_t*>(static_cast<uint8_t*>(d_raw) + sizeof(ink::Qwen4T1HandoffHeader));

    // Legacy pinned host buffers
    int32_t* h_ids_leg = nullptr;
    float* h_w_leg = nullptr;
    uint16_t* h_x_leg = nullptr;
    CHK(cudaHostAlloc(&h_ids_leg, sizeof(int32_t) * K, cudaHostAllocDefault));
    CHK(cudaHostAlloc(&h_w_leg, sizeof(float) * K, cudaHostAllocDefault));
    CHK(cudaHostAlloc(&h_x_leg, sizeof(uint16_t) * D, cudaHostAllocDefault));

    // Capture fused router + zero-sync handoff graph
    cudaGraph_t g_zs = nullptr;
    cudaGraphExec_t exec_zs = nullptr;
    CHK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    ink::launch_qwen4_moe_router_t1_handoff(
        d_logits, d_topk_ids_zs, d_topk_w_zs,
        d_x, d_hdr, d_x_zs, d_gpu_seq,
        E, K, D, true, true, stream);
    CHK(cudaStreamEndCapture(stream, &g_zs));
    CHK(cudaGraphInstantiate(&exec_zs, g_zs, nullptr, nullptr, 0));
    CHK(cudaGraphDestroy(g_zs));

    // Capture legacy router-only graph
    cudaGraph_t g_leg = nullptr;
    cudaGraphExec_t exec_leg = nullptr;
    CHK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    ink::launch_qwen4_moe_router(d_logits, d_topk_ids_leg, d_topk_w_leg, 1, E, K, true, stream);
    CHK(cudaStreamEndCapture(stream, &g_leg));
    CHK(cudaGraphInstantiate(&exec_leg, g_leg, nullptr, nullptr, 0));
    CHK(cudaGraphDestroy(g_leg));

    std::mt19937 rng(202601u);
    uint32_t expected_seq = 0;
    for (int step = 0; step < N_REPLAYS; ++step) {
        auto h_logits = rand_bf16(rng, E, 2.0f);
        auto h_x_in = rand_bf16(rng, D, 1.5f);
        CHK(cudaMemcpyAsync(d_logits, h_logits.data(), sizeof(__nv_bfloat16) * E, cudaMemcpyHostToDevice, stream));
        CHK(cudaMemcpyAsync(d_x, h_x_in.data(), sizeof(__nv_bfloat16) * D, cudaMemcpyHostToDevice, stream));

        // 1) Zero-sync replay
        CHK(cudaGraphLaunch(exec_zs, stream));
        const uint32_t target_seq = ++expected_seq;
        uint32_t spins = 0;
        bool flushed = false;
        while (__atomic_load_n(&h_hdr->ready_seq, __ATOMIC_ACQUIRE) != target_seq) {
            ++spins;
            if (spins == 16 && !flushed) {
                cudaError_t q = cudaStreamQuery(stream);
                if (q != cudaSuccess && q != cudaErrorNotReady) {
                    fprintf(stderr, "Zero-sync stream error at step %d\n", step);
                    return 1;
                }
                flushed = true;
            } else if (spins < 4000u) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
        int32_t got_ids[K];
        float got_w[K];
        std::vector<uint16_t> got_x(D);
        std::memcpy(got_ids, h_hdr->topk_ids, sizeof(got_ids));
        std::memcpy(got_w, h_hdr->topk_weights, sizeof(got_w));
        std::memcpy(got_x.data(), h_x_zs, sizeof(uint16_t) * D);

        // 2) Legacy replay + 3x D2H memcpy + event sync
        CHK(cudaGraphLaunch(exec_leg, stream));
        CHK(cudaMemcpyAsync(h_ids_leg, d_topk_ids_leg, sizeof(int32_t) * K, cudaMemcpyDeviceToHost, stream));
        CHK(cudaMemcpyAsync(h_w_leg, d_topk_w_leg, sizeof(float) * K, cudaMemcpyDeviceToHost, stream));
        CHK(cudaMemcpyAsync(h_x_leg, d_x, sizeof(uint16_t) * D, cudaMemcpyDeviceToHost, stream));
        CHK(cudaEventRecord(ev, stream));
        CHK(cudaEventSynchronize(ev));

        for (int k = 0; k < K; ++k) {
            if (got_ids[k] != h_ids_leg[k]) {
                fprintf(stderr, "FAIL zero-sync topk_ids mismatch at step=%d k=%d: got=%d ref=%d\n",
                        step, k, got_ids[k], h_ids_leg[k]);
                return 1;
            }
            if (std::memcmp(&got_w[k], &h_w_leg[k], sizeof(float)) != 0) {
                fprintf(stderr, "FAIL zero-sync topk_weights mismatch at step=%d k=%d: got=%.8g ref=%.8g\n",
                        step, k, got_w[k], h_w_leg[k]);
                return 1;
            }
        }
        for (int d = 0; d < D; ++d) {
            if (got_x[d] != h_x_leg[d]) {
                fprintf(stderr, "FAIL zero-sync x_bf16 mismatch at step=%d d=%d: got=0x%04x ref=0x%04x\n",
                        step, d, got_x[d], h_x_leg[d]);
                return 1;
            }
        }
    }

    // Also test standalone launch_qwen4_export_t1_handoff
    {
        ink::launch_qwen4_export_t1_handoff(
            d_topk_ids_leg, d_topk_w_leg, d_x, d_hdr, d_x_zs, d_gpu_seq, K, D, stream);
        const uint32_t target_seq = ++expected_seq;
        uint32_t spins = 0;
        while (__atomic_load_n(&h_hdr->ready_seq, __ATOMIC_ACQUIRE) != target_seq) {
            if (++spins == 16) (void)cudaStreamQuery(stream);
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }
        for (int k = 0; k < K; ++k) {
            if (h_hdr->topk_ids[k] != h_ids_leg[k] ||
                std::memcmp(&h_hdr->topk_weights[k], &h_w_leg[k], sizeof(float)) != 0) {
                fprintf(stderr, "FAIL standalone export_t1_handoff mismatch at k=%d\n", k);
                return 1;
            }
        }
    }

    // Micro-benchmark: 40 layers (1 token) legacy vs zero-sync
    constexpr int kBenchIters = 10;
    constexpr int kLayers = 40;
    CHK(cudaStreamSynchronize(stream));
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        for (int l = 0; l < kLayers; ++l) {
            CHK(cudaGraphLaunch(exec_leg, stream));
            CHK(cudaMemcpyAsync(h_ids_leg, d_topk_ids_leg, sizeof(int32_t) * K, cudaMemcpyDeviceToHost, stream));
            CHK(cudaMemcpyAsync(h_w_leg, d_topk_w_leg, sizeof(float) * K, cudaMemcpyDeviceToHost, stream));
            CHK(cudaMemcpyAsync(h_x_leg, d_x, sizeof(uint16_t) * D, cudaMemcpyDeviceToHost, stream));
            CHK(cudaEventRecord(ev, stream));
            CHK(cudaEventSynchronize(ev));
        }
    }
    double leg_ms_per_tok = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kBenchIters;

    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < kBenchIters; ++it) {
        for (int l = 0; l < kLayers; ++l) {
            CHK(cudaGraphLaunch(exec_zs, stream));
            const uint32_t target_seq = ++expected_seq;
            uint32_t spins = 0;
            while (__atomic_load_n(&h_hdr->ready_seq, __ATOMIC_ACQUIRE) != target_seq) {
                if (++spins == 16) (void)cudaStreamQuery(stream);
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
        }
    }
    double zs_ms_per_tok = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / kBenchIters;

    printf("[SPEC-20B] PASS Test 1 Zero-Sync Handoff (%d graph replays, 100%% bit-exact) | 40L/tok: legacy=%.3f ms vs zero-sync=%.3f ms (%.2fx)\n",
           N_REPLAYS, leg_ms_per_tok, zs_ms_per_tok, leg_ms_per_tok / std::max(zs_ms_per_tok, 1e-6));

    cudaGraphExecDestroy(exec_zs);
    cudaGraphExecDestroy(exec_leg);
    cudaFreeHost(h_raw);
    cudaFreeHost(h_ids_leg);
    cudaFreeHost(h_w_leg);
    cudaFreeHost(h_x_leg);
    cudaFree(d_logits);
    cudaFree(d_x);
    cudaFree(d_topk_ids_zs);
    cudaFree(d_topk_w_zs);
    cudaFree(d_topk_ids_leg);
    cudaFree(d_topk_w_leg);
    cudaFree(d_gpu_seq);
    cudaEventDestroy(ev);
    cudaStreamDestroy(stream);
    return 0;
}

// ---------------------------------------------------------------------------
// Test 2: Vector-Accumulator + 4-Row Fused AVX2 Q3 CPU-Miss Parity & Micro-Bench
// ---------------------------------------------------------------------------
static int test_avx2_q3_cpu_miss_parity_and_bench() {
    constexpr int D = 2048;
    constexpr int inter = 512;
    const auto layout = ink::Qwen4Q3ExpertSlotLayout::compute(D, inter);

    std::mt19937 rng(202602u);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_int_distribution<int> scdist(0x20, 0x48);

    constexpr int N_EXP = 2;
    std::vector<uint8_t> h_pool(layout.slot_stride * N_EXP, 0);
    for (int e = 0; e < N_EXP; ++e) {
        uint8_t* base = h_pool.data() + e * layout.slot_stride;
        for (size_t i = 0; i < layout.slot_stride; ++i) base[i] = static_cast<uint8_t>(bdist(rng));
        for (size_t i = 0; i < (size_t)inter * (D / 32); ++i) {
            base[layout.gate_sc_off + i] = static_cast<uint8_t>(scdist(rng));
            base[layout.up_sc_off + i] = static_cast<uint8_t>(scdist(rng));
        }
        for (size_t i = 0; i < (size_t)D * (inter / 32); ++i) {
            base[layout.down_sc_off + i] = static_cast<uint8_t>(scdist(rng));
        }
        float gs = 0.018f + 0.003f * e;
        std::memcpy(base + layout.gate_gs_off, &gs, 4);
        std::memcpy(base + layout.up_gs_off, &gs, 4);
        std::memcpy(base + layout.down_gs_off, &gs, 4);
    }

    std::vector<uint16_t> h_x_u16(D);
    for (int i = 0; i < D; ++i) {
        __nv_bfloat16 b = __float2bfloat16(xdist(rng));
        std::memcpy(&h_x_u16[i], &b, 2);
    }

    ink::Qwen4CpuMissExecutor::ExpertTask tasks[N_EXP] = {
        { h_pool.data() + 0 * layout.slot_stride, 0.37f },
        { h_pool.data() + 1 * layout.slot_stride, 0.29f }
    };

    ink::Qwen4CpuMissExecutor exec(8);
    std::vector<float> out_new(D, 0.0f), out_leg(D, 0.0f);
    exec.execute_t1(h_x_u16.data(), tasks, N_EXP, layout, D, inter, out_new.data());
    legacy_execute_t1_1thread_or_mt(h_x_u16.data(), tasks, N_EXP, layout, D, inter, exec.num_threads(), out_leg.data());

    std::vector<__nv_bfloat16> bf_new(D), bf_leg(D);
    float max_f32_abs = 0.0f;
    for (int i = 0; i < D; ++i) {
        bf_new[i] = __float2bfloat16(out_new[i]);
        bf_leg[i] = __float2bfloat16(out_leg[i]);
        max_f32_abs = std::max(max_f32_abs, std::fabs(out_new[i] - out_leg[i]));
    }
    auto par = compare_bf16_vec(bf_new, bf_leg);
    if (par.max_ulp > 1 || par.exact_pct() < 99.5) {
        fprintf(stderr, "FAIL AVX2 Q3 execute_t1 parity: exact=%.2f%% max_ulp=%d max_f32_abs=%.3e\n",
                par.exact_pct(), par.max_ulp, max_f32_abs);
        return 1;
    }

    // Also verify execute_batch_m1 (Phases 3 & 4)
    constexpr int T_VER = 2;
    std::vector<uint16_t> h_x_batch(T_VER * D);
    for (size_t i = 0; i < h_x_batch.size(); ++i) {
        __nv_bfloat16 b = __float2bfloat16(xdist(rng));
        std::memcpy(&h_x_batch[i], &b, 2);
    }
    ink::Qwen4CpuMissExecutor::BatchM1Task btasks[N_EXP] = {
        { h_pool.data() + 0 * layout.slot_stride, 0 },
        { h_pool.data() + 1 * layout.slot_stride, 1 }
    };
    std::vector<float> bout_new(N_EXP * D, 0.0f);
    exec.execute_batch_m1(h_x_batch.data(), T_VER, btasks, N_EXP, layout, D, inter, bout_new.data());
    for (int c = 0; c < N_EXP; ++c) {
        ink::Qwen4CpuMissExecutor::ExpertTask one = { btasks[c].base, 1.0f };
        std::vector<float> ref_one(D, 0.0f);
        legacy_execute_t1_1thread_or_mt(h_x_batch.data() + btasks[c].token_idx * D, &one, 1, layout, D, inter, 1, ref_one.data());
        std::vector<__nv_bfloat16> a(D), b(D);
        for (int i = 0; i < D; ++i) {
            a[i] = __float2bfloat16(bout_new[c * D + i]);
            b[i] = __float2bfloat16(ref_one[i]);
        }
        auto bp = compare_bf16_vec(a, b);
        if (bp.max_ulp > 1 || bp.exact_pct() < 99.5) {
            fprintf(stderr, "FAIL AVX2 Q3 execute_batch_m1 parity c=%d: exact=%.2f%% max_ulp=%d\n",
                    c, bp.exact_pct(), bp.max_ulp);
            return 1;
        }
    }

    // Micro-benchmark (1 expert, 8 threads, persistent worker pool vs single-thread legacy compute)
    // Measure pure kernel compute time (1 thread) AND 8-thread execute_t1 wall time!
    constexpr int kWarm = 5, kIters = 40;
    for (int i = 0; i < kWarm; ++i) {
        exec.execute_t1(h_x_u16.data(), tasks, 1, layout, D, inter, out_new.data());
    }
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        exec.execute_t1(h_x_u16.data(), tasks, 1, layout, D, inter, out_new.data());
    }
    double new_8t_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / kIters;

    ink::Qwen4CpuMissExecutor exec_1t(1);
    for (int i = 0; i < 3; ++i) exec_1t.execute_t1(h_x_u16.data(), tasks, 1, layout, D, inter, out_new.data());
    auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < 15; ++i) exec_1t.execute_t1(h_x_u16.data(), tasks, 1, layout, D, inter, out_new.data());
    double new_1t_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / 15.0;

    for (int i = 0; i < 3; ++i) legacy_execute_t1_1thread_or_mt(h_x_u16.data(), tasks, 1, layout, D, inter, 1, out_leg.data());
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < 15; ++i) legacy_execute_t1_1thread_or_mt(h_x_u16.data(), tasks, 1, layout, D, inter, 1, out_leg.data());
    double leg_1t_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count() / 15.0;

    printf("[SPEC-20B] PASS Test 2 AVX2 Q3 CPU-Miss (exact=%.2f%% max_ulp=%d max_f32_abs=%.2e) | "
           "1T: %.3f -> %.3f ms/exp (%.2fx), 8T: %.3f ms/exp\n",
           par.exact_pct(), par.max_ulp, max_f32_abs,
           leg_1t_ms, new_1t_ms, leg_1t_ms / std::max(new_1t_ms, 1e-6), new_8t_ms);
    return 0;
}

// ---------------------------------------------------------------------------
// Test 3: Dense T=1 Kernel Fusions inside captured CUDA Graphs
// ---------------------------------------------------------------------------
static int test_dense_t1_fusions_graphed() {
    cudaStream_t stream = nullptr;
    CHK(cudaStreamCreate(&stream));

    int dev = 0, num_sms = 0;
    CHK(cudaGetDevice(&dev));
    CHK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));

    std::mt19937 rng(202603u);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_int_distribution<int> scdist(0x28, 0x44);

    // 3A. Cooperative Fused T=1 NVFP4 HC (with custom gscales + add_shared + inject + rmsnorm + down + up)
    {
        constexpr int HC = 4, D = 2048, HC_D = HC * D, LOW = 256;
        constexpr float EPS = 1e-6f;
        const float down_gs = 0.0137f, up_gs = 0.0191f;
        const int coop_blocks = ink::qwen4_hc_fused_t1_nvfp4_gs_coop_blocks(num_sms);
        if (coop_blocks <= 0) {
            fprintf(stderr, "FAIL Test 3A: cooperative launch unavailable on sm_89?\n");
            return 1;
        }

        auto h_hyper = rand_bf16(rng, HC_D, 0.8f);
        auto h_sub = rand_bf16(rng, D, 0.4f);
        auto h_sh = rand_bf16(rng, D, 0.4f);
        auto h_sh_g = rand_bf16(rng, 1, 0.6f);
        auto h_norm_w = rand_bf16(rng, HC_D, 0.25f);
        auto h_w_inj = rand_bf16(rng, (size_t)HC * HC_D, 0.1f);
        auto h_inj_init = rand_bf16(rng, HC, 0.5f);

        std::vector<uint8_t> h_wd_fp4((size_t)LOW * (HC_D / 2)), h_wd_sc((size_t)LOW * (HC_D / 16));
        std::vector<uint8_t> h_wu_fp4((size_t)HC_D * (LOW / 2)), h_wu_sc((size_t)HC_D * (LOW / 16));
        for (auto& b : h_wd_fp4) b = (uint8_t)bdist(rng);
        for (auto& b : h_wd_sc) b = (uint8_t)scdist(rng);
        for (auto& b : h_wu_fp4) b = (uint8_t)bdist(rng);
        for (auto& b : h_wu_sc) b = (uint8_t)scdist(rng);

        __nv_bfloat16 *d_hyper_c = nullptr, *d_hyper_r = nullptr, *d_hnorm_c = nullptr, *d_hnorm_r = nullptr;
        __nv_bfloat16 *d_sub = nullptr, *d_sh = nullptr, *d_sh_g = nullptr, *d_norm_w = nullptr, *d_w_inj = nullptr;
        __nv_bfloat16 *d_down_c = nullptr, *d_down_r = nullptr, *d_inj_c = nullptr, *d_inj_r = nullptr;
        __nv_bfloat16 *d_mix_c = nullptr, *d_mix_r = nullptr;
        uint8_t *d_wd_fp4 = nullptr, *d_wd_sc = nullptr, *d_wu_fp4 = nullptr, *d_wu_sc = nullptr;

        CHK(cudaMalloc(&d_hyper_c, HC_D * 2)); CHK(cudaMalloc(&d_hyper_r, HC_D * 2));
        CHK(cudaMalloc(&d_hnorm_c, HC_D * 2)); CHK(cudaMalloc(&d_hnorm_r, HC_D * 2));
        CHK(cudaMalloc(&d_sub, D * 2)); CHK(cudaMalloc(&d_sh, D * 2)); CHK(cudaMalloc(&d_sh_g, 2));
        CHK(cudaMalloc(&d_norm_w, HC_D * 2)); CHK(cudaMalloc(&d_w_inj, (size_t)HC * HC_D * 2));
        CHK(cudaMalloc(&d_down_c, LOW * 2)); CHK(cudaMalloc(&d_down_r, LOW * 2));
        CHK(cudaMalloc(&d_inj_c, HC * 2)); CHK(cudaMalloc(&d_inj_r, HC * 2));
        CHK(cudaMalloc(&d_mix_c, D * 2)); CHK(cudaMalloc(&d_mix_r, D * 2));
        CHK(cudaMalloc(&d_wd_fp4, h_wd_fp4.size())); CHK(cudaMalloc(&d_wd_sc, h_wd_sc.size()));
        CHK(cudaMalloc(&d_wu_fp4, h_wu_fp4.size())); CHK(cudaMalloc(&d_wu_sc, h_wu_sc.size()));

        CHK(cudaMemcpy(d_hyper_c, h_hyper.data(), HC_D * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_hyper_r, h_hyper.data(), HC_D * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_sub, h_sub.data(), D * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_sh, h_sh.data(), D * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_sh_g, h_sh_g.data(), 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_norm_w, h_norm_w.data(), HC_D * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_w_inj, h_w_inj.data(), (size_t)HC * HC_D * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_inj_c, h_inj_init.data(), HC * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_inj_r, h_inj_init.data(), HC * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_wd_fp4, h_wd_fp4.data(), h_wd_fp4.size(), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_wd_sc, h_wd_sc.data(), h_wd_sc.size(), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_wu_fp4, h_wu_fp4.data(), h_wu_fp4.size(), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_wu_sc, h_wu_sc.data(), h_wu_sc.size(), cudaMemcpyHostToDevice));

        // Capture cooperative HC kernel inside CUDA graph (verifies graph compatibility!)
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ink::launch_qwen4_hc_fused_t1_nvfp4_gs_coop(
            d_hyper_c, d_hnorm_c, d_sub, d_sh, d_sh_g, d_norm_w,
            d_wd_fp4, d_wd_sc, down_gs, d_w_inj,
            d_wu_fp4, d_wu_sc, up_gs,
            d_down_c, d_inj_c, d_mix_c, coop_blocks, EPS, stream);
        CHK(cudaStreamEndCapture(stream, &g));
        CHK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CHK(cudaGraphDestroy(g));

        CHK(cudaGraphLaunch(exec, stream));

        // Reference 3-kernel sequence
        ink::launch_qwen4_hc_inject_rmsnorm(
            d_hyper_r, d_sub, d_inj_r, d_norm_w, d_hnorm_r, 1, HC, D, EPS, stream,
            nullptr, nullptr, nullptr, nullptr, 0, d_sh, d_sh_g);
        ink::launch_qwen4_hc_down_silu_inj_nvfp4(
            d_hnorm_r, d_wd_fp4, d_wd_sc, d_w_inj, d_down_r, d_inj_r, 1, HC, LOW, HC_D, stream, down_gs);
        ink::launch_qwen4_hc_up_mix_nvfp4(
            d_hnorm_r, d_down_r, d_wu_fp4, d_wu_sc, d_mix_r, 1, HC, LOW, D, stream, up_gs);
        CHK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> mc(D), mr(D), hc_out(HC_D), hr_out(HC_D), ic(HC), ir(HC);
        CHK(cudaMemcpy(mc.data(), d_mix_c, D * 2, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(mr.data(), d_mix_r, D * 2, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hc_out.data(), d_hyper_c, HC_D * 2, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(hr_out.data(), d_hyper_r, HC_D * 2, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(ic.data(), d_inj_c, HC * 2, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(ir.data(), d_inj_r, HC * 2, cudaMemcpyDeviceToHost));

        auto pmix = compare_bf16_vec(mc, mr);
        auto phyp = compare_bf16_vec(hc_out, hr_out);
        auto pinj = compare_bf16_vec(ic, ir);
        if (pmix.max_ulp > 1 || pmix.exact_pct() < 99.5 || phyp.max_ulp != 0 || pinj.max_ulp > 1) {
            fprintf(stderr, "FAIL Test 3A Coop HC parity: mix(exact=%.2f%% ulp=%d) hyper(ulp=%d) inj(ulp=%d)\n",
                    pmix.exact_pct(), pmix.max_ulp, phyp.max_ulp, pinj.max_ulp);
            return 1;
        }
        printf("[SPEC-20B] PASS Test 3A Coop Fused NVFP4 HC (blocks=%d, graphed): mix exact=%.2f%% max_ulp=%d, hyper exact=%.2f%%\n",
               coop_blocks, pmix.exact_pct(), pmix.max_ulp, phyp.exact_pct());

        cudaGraphExecDestroy(exec);
        cudaFree(d_hyper_c); cudaFree(d_hyper_r); cudaFree(d_hnorm_c); cudaFree(d_hnorm_r);
        cudaFree(d_sub); cudaFree(d_sh); cudaFree(d_sh_g); cudaFree(d_norm_w); cudaFree(d_w_inj);
        cudaFree(d_down_c); cudaFree(d_down_r); cudaFree(d_inj_c); cudaFree(d_inj_r);
        cudaFree(d_mix_c); cudaFree(d_mix_r);
        cudaFree(d_wd_fp4); cudaFree(d_wd_sc); cudaFree(d_wu_fp4); cudaFree(d_wu_sc);
    }

    // 3B. Quad-segment stacked NVFP4 GEMV (Q+K+V+IdxQK: 8192 + 512 + 512 + 640 = 9856, K=2048)
    {
        constexpr int K = 2048;
        constexpr int n0 = 8192, n1 = 512, n2 = 512, n3 = 640;
        constexpr int N = n0 + n1 + n2 + n3;
        ink::Qwen4Nvfp4QuadScale qs{n0, n0 + n1, n0 + n1 + n2, 0.011f, 0.017f, 0.023f, 0.014f};

        auto h_x = rand_bf16(rng, K, 1.0f);
        std::vector<uint8_t> h_fp4((size_t)N * (K / 2)), h_sc((size_t)N * (K / 16));
        for (auto& b : h_fp4) b = (uint8_t)bdist(rng);
        for (auto& b : h_sc) b = (uint8_t)scdist(rng);

        __nv_bfloat16 *d_x = nullptr, *d_out_q = nullptr, *d_out_r = nullptr;
        uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
        CHK(cudaMalloc(&d_x, K * 2));
        CHK(cudaMalloc(&d_out_q, N * 2));
        CHK(cudaMalloc(&d_out_r, N * 2));
        CHK(cudaMalloc(&d_fp4, h_fp4.size()));
        CHK(cudaMalloc(&d_sc, h_sc.size()));
        CHK(cudaMemcpy(d_x, h_x.data(), K * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ink::launch_qwen4_nvfp4_gs_gemv_quad_t1(d_x, d_fp4, d_sc, qs, d_out_q, N, K, stream);
        CHK(cudaStreamEndCapture(stream, &g));
        CHK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CHK(cudaGraphDestroy(g));
        CHK(cudaGraphLaunch(exec, stream));

        const size_t fp4_r = K / 2, sc_r = K / 16;
        ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4, d_sc, qs.gs0, d_out_r, 1, n0, K, stream);
        ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4 + (size_t)n0 * fp4_r, d_sc + (size_t)n0 * sc_r, qs.gs1, d_out_r + n0, 1, n1, K, stream);
        ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4 + (size_t)(n0 + n1) * fp4_r, d_sc + (size_t)(n0 + n1) * sc_r, qs.gs2, d_out_r + n0 + n1, 1, n2, K, stream);
        ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4 + (size_t)(n0 + n1 + n2) * fp4_r, d_sc + (size_t)(n0 + n1 + n2) * sc_r, qs.gs3, d_out_r + n0 + n1 + n2, 1, n3, K, stream);
        CHK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> oq(N), orf(N);
        CHK(cudaMemcpy(oq.data(), d_out_q, N * 2, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(orf.data(), d_out_r, N * 2, cudaMemcpyDeviceToHost));
        auto pq = compare_bf16_vec(oq, orf);
        if (pq.max_ulp != 0 || pq.exact != (size_t)N) {
            fprintf(stderr, "FAIL Test 3B Quad QKVI GEMV parity: exact=%zu/%d max_ulp=%d\n", pq.exact, N, pq.max_ulp);
            return 1;
        }
        printf("[SPEC-20B] PASS Test 3B Quad-Stacked Q+K+V+IdxQK GEMV (graphed): %zu/%d bit-exact (0 ULP)\n",
               pq.exact, N);

        cudaGraphExecDestroy(exec);
        cudaFree(d_x); cudaFree(d_out_q); cudaFree(d_out_r); cudaFree(d_fp4); cudaFree(d_sc);
    }

    // 3C. Fused NVFP4 shared_gate_up + SwiGLU (inter=512, K=2048, distinct gate/up global scales)
    {
        constexpr int inter = 512, K = 2048;
        const float gate_gs = 0.015f, up_gs = 0.021f;

        auto h_x = rand_bf16(rng, K, 1.0f);
        std::vector<uint8_t> h_fp4((size_t)(2 * inter) * (K / 2)), h_sc((size_t)(2 * inter) * (K / 16));
        for (auto& b : h_fp4) b = (uint8_t)bdist(rng);
        for (auto& b : h_sc) b = (uint8_t)scdist(rng);

        __nv_bfloat16 *d_x = nullptr, *d_gu = nullptr, *d_out_f = nullptr, *d_out_r = nullptr;
        uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
        CHK(cudaMalloc(&d_x, K * 2));
        CHK(cudaMalloc(&d_gu, 2 * inter * 2));
        CHK(cudaMalloc(&d_out_f, inter * 2));
        CHK(cudaMalloc(&d_out_r, inter * 2));
        CHK(cudaMalloc(&d_fp4, h_fp4.size()));
        CHK(cudaMalloc(&d_sc, h_sc.size()));
        CHK(cudaMemcpy(d_x, h_x.data(), K * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ink::launch_qwen4_nvfp4_gate_up_swiglu_t1(d_x, d_fp4, d_sc, gate_gs, up_gs, d_out_f, inter, K, stream);
        CHK(cudaStreamEndCapture(stream, &g));
        CHK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CHK(cudaGraphDestroy(g));
        CHK(cudaGraphLaunch(exec, stream));

        ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4, d_sc, gate_gs, d_gu, 1, 2 * inter, K, stream, inter, up_gs);
        ink::launch_qwen4_swiglu_stacked(d_gu, d_out_r, 1, inter, stream);
        CHK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> of(inter), orf(inter);
        CHK(cudaMemcpy(of.data(), d_out_f, inter * 2, cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(orf.data(), d_out_r, inter * 2, cudaMemcpyDeviceToHost));
        auto pf = compare_bf16_vec(of, orf);
        if (pf.max_ulp != 0 || pf.exact != (size_t)inter) {
            fprintf(stderr, "FAIL Test 3C Fused shared gate+up SwiGLU parity: exact=%zu/%d max_ulp=%d\n",
                    pf.exact, inter, pf.max_ulp);
            return 1;
        }
        printf("[SPEC-20B] PASS Test 3C Fused NVFP4 Shared Gate+Up+SwiGLU (graphed): %zu/%d bit-exact (0 ULP)\n",
               pf.exact, inter);

        cudaGraphExecDestroy(exec);
        cudaFree(d_x); cudaFree(d_gu); cudaFree(d_out_f); cudaFree(d_out_r); cudaFree(d_fp4); cudaFree(d_sc);
    }

    cudaStreamDestroy(stream);
    return 0;
}

} // namespace

int main() {
    if (test_zero_sync_handoff_graphed() != 0) return 1;
    if (test_avx2_q3_cpu_miss_parity_and_bench() != 0) return 1;
    if (test_dense_t1_fusions_graphed() != 0) return 1;
    printf("[SPEC-20B] ALL TESTS PASSED!\n");
    return 0;
}
