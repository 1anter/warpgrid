#pragma once
// SPEC-17A: Hybrid GPU+CPU Parallel RAM-Miss Q3_G32_SYM_FP8 MoE Executor
// Clean-room Apache-2.0.
//
// Computes cold/RAM-resident Q3_G32_SYM_FP8 MoE experts directly in Host Tier-2 RAM
// using AVX2+FMA (with portable scalar fallback) in parallel while the GPU computes
// VRAM-resident experts, avoiding 1.22 MiB/expert PCIe stalls and VRAM cache pollution.
//
// Numeric contract (exact single-rounding BF16 merge; opt-in via --hybrid-cpu-miss):
//   - Same 8-level symmetric Lloyd-Max LUT as CUDA q4_q3_lut_reg()
//   - Exact IEEE/OCP FP8 E4M3FN -> float 256-entry LUT matching __nv_fp8_e4m3
//   - Gate + Up in FP32, SiLU(gate)*up rounded to BF16 (matching CUDA act_buf)
//   - Down projection in FP32, scaled by down_gs and route_weight, accumulated in FP32,
//     merged with GPU FP32 partial sum before a single final BF16 rounding.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "models/qwen4/cuda/kernels.cuh"

namespace ink {

namespace q4_cpu_detail {

// Exact 8-level symmetric Q3 Lloyd-Max LUT matching q4_q3_lut_reg() bit-for-bit.
static constexpr float kQ3Lut[8] = {
    -2.151946f, -1.343909f, -0.756005f, -0.245094f,
     0.245094f,  0.756005f,  1.343909f,  2.151946f
};

// Exact OCP FP8 E4M3FN -> float conversion (matches CUDA __nv_fp8_e4m3).
inline float decode_fp8_e4m3fn(uint8_t b) noexcept {
    const uint32_t sign = (b >> 7) & 1u;
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t man  = b & 0x7u;
    if (exp == 0xFu && man == 0x7u) {
        return 0.0f; // NaN guard (scales are finite non-negative)
    }
    float val = 0.0f;
    if (exp == 0u) {
        // Subnormal: (-1)^s * 2^(-6) * (man / 8) = man * 2^(-9)
        val = static_cast<float>(man) * (1.0f / 512.0f);
    } else {
        // Normal: (-1)^s * 2^(exp - 7) * (1 + man / 8)
        val = std::ldexp(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
    }
    return sign ? -val : val;
}

inline const float* fp8_e4m3_lut() noexcept {
    static const struct Table {
        float t[256];
        Table() noexcept {
            for (int i = 0; i < 256; ++i) t[i] = decode_fp8_e4m3fn(static_cast<uint8_t>(i));
        }
    } tbl;
    return tbl.t;
}

inline float bf16_u16_to_f32(uint16_t h) noexcept {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// Round-to-nearest-even float -> BF16 -> float (matches __float2bfloat16 in CUDA act_buf).
inline float round_to_bf16_f32(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) return x; // Inf/NaN
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    u &= 0xFFFF0000u;
    float y = 0.0f;
    std::memcpy(&y, &u, sizeof(y));
    return y;
}

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

// Dot product of 1 group (32 x 3-bit packed weights in 12 bytes: w0, w1, w2) against 32 floats (scalar helper).
inline float q3_dot32_group(uint32_t w0, uint32_t w1, uint32_t w2, const float* x32) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 v_lut = _mm256_loadu_ps(kQ3Lut);
    const __m256i v_sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);

    const uint32_t b0 = w0;
    const uint32_t b1 = (w0 >> 24) | (w1 << 8);
    const uint32_t b2 = (w1 >> 16) | (w2 << 16);
    const uint32_t b3 = (w2 >> 8);

    // AVX2 VPERMPS uses only bits [2:0] of each index lane (implicit hardware & 7).
    __m256i c0 = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b0)), v_sh);
    __m256i c1 = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b1)), v_sh);
    __m256i c2 = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b2)), v_sh);
    __m256i c3 = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b3)), v_sh);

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
    return _mm_cvtss_f32(v1);
#else
    auto dot8 = [](uint32_t bits24, const float* xp) noexcept -> float {
        float acc = 0.0f;
        for (int i = 0; i < 8; ++i) {
            acc += kQ3Lut[(bits24 >> (i * 3)) & 7u] * xp[i];
        }
        return acc;
    };
    return dot8(w0, x32 + 0)
         + dot8((w0 >> 24) | (w1 << 8), x32 + 8)
         + dot8((w1 >> 16) | (w2 << 16), x32 + 16)
         + dot8(w2 >> 8, x32 + 24);
#endif
}

#if defined(__AVX2__) && defined(__FMA__)
inline float hsum256_ps(__m256 s) noexcept {
    __m128 lo = _mm256_castps256_ps128(s);
    __m128 hi = _mm256_extractf128_ps(s, 1);
    __m128 v4 = _mm_add_ps(lo, hi);
    __m128 v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
    __m128 v1 = _mm_add_ss(v2, _mm_shuffle_ps(v2, v2, 1));
    return _mm_cvtss_f32(v1);
}

// SPEC-20B: Vector-accumulator 32-element Q3 group update (zero per-group horizontal reduction;
// relies on VPERMPS hardware 3-bit lane-index masking to eliminate 4 vector ANDs per group).
inline void q3_accum32_vec(
    __m256& row_acc,
    uint32_t w0, uint32_t w1, uint32_t w2,
    __m256 x0, __m256 x1, __m256 x2, __m256 x3,
    __m256 v_lut, __m256i v_sh, float sc) noexcept {
    const uint32_t b0 = w0;
    const uint32_t b1 = (w0 >> 24) | (w1 << 8);
    const uint32_t b2 = (w1 >> 16) | (w2 << 16);
    const uint32_t b3 = (w2 >> 8);

    __m256i c0 = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b0)), v_sh);
    __m256i c1 = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b1)), v_sh);
    __m256i c2 = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b2)), v_sh);
    __m256i c3 = _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(b3)), v_sh);

    __m256 g0 = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, c0), x0);
    __m256 g1 = _mm256_mul_ps(_mm256_permutevar8x32_ps(v_lut, c1), x1);
    g0 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, c2), x2, g0);
    g1 = _mm256_fmadd_ps(_mm256_permutevar8x32_ps(v_lut, c3), x3, g1);
    row_acc = _mm256_fmadd_ps(_mm256_add_ps(g0, g1), _mm256_set1_ps(sc), row_acc);
}
#endif

// SPEC-20B: Vector-accumulator single-row Q3 dot (1 horizontal reduction per row instead of num_groups).
inline float q3_dot_row(
    const uint8_t* w_row, const uint8_t* sc_row, const float* x_f32,
    int num_groups, const float* fp8_lut) noexcept {
    const uint32_t* w3 = reinterpret_cast<const uint32_t*>(w_row);
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 v_lut = _mm256_loadu_ps(kQ3Lut);
    const __m256i v_sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < num_groups; ++g) {
        const float* xp = x_f32 + g * 32;
        __m256 x0 = _mm256_loadu_ps(xp + 0);
        __m256 x1 = _mm256_loadu_ps(xp + 8);
        __m256 x2 = _mm256_loadu_ps(xp + 16);
        __m256 x3 = _mm256_loadu_ps(xp + 24);
        q3_accum32_vec(acc, w3[g * 3 + 0], w3[g * 3 + 1], w3[g * 3 + 2],
                       x0, x1, x2, x3, v_lut, v_sh, fp8_lut[sc_row[g]]);
    }
    return hsum256_ps(acc);
#else
    float acc = 0.0f;
    for (int g = 0; g < num_groups; ++g) {
        float dot = q3_dot32_group(w3[g * 3 + 0], w3[g * 3 + 1], w3[g * 3 + 2], x_f32 + g * 32);
        acc += dot * fp8_lut[sc_row[g]];
    }
    return acc;
#endif
}

// SPEC-20B: Fused 2-row Q3 dot sharing x_f32 loads in registers (1 hsum per row, software prefetch).
inline void q3_dot_row_pair(
    const uint8_t* w0, const uint8_t* sc0,
    const uint8_t* w1, const uint8_t* sc1,
    const float* x_f32, int num_groups, const float* fp8_lut,
    float& out0, float& out1,
    const uint8_t* pf0 = nullptr, const uint8_t* pf1 = nullptr) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1);
    const __m256 v_lut = _mm256_loadu_ps(kQ3Lut);
    const __m256i v_sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int g = 0; g < num_groups; ++g) {
        if ((g & 7) == 0) {
            if (pf0) _mm_prefetch(reinterpret_cast<const char*>(pf0 + static_cast<size_t>(g) * 12), _MM_HINT_T0);
            if (pf1) _mm_prefetch(reinterpret_cast<const char*>(pf1 + static_cast<size_t>(g) * 12), _MM_HINT_T0);
        }
        const float* xp = x_f32 + g * 32;
        __m256 x0 = _mm256_loadu_ps(xp + 0);
        __m256 x1 = _mm256_loadu_ps(xp + 8);
        __m256 x2 = _mm256_loadu_ps(xp + 16);
        __m256 x3 = _mm256_loadu_ps(xp + 24);
        q3_accum32_vec(acc0, p0[g * 3 + 0], p0[g * 3 + 1], p0[g * 3 + 2],
                       x0, x1, x2, x3, v_lut, v_sh, fp8_lut[sc0[g]]);
        q3_accum32_vec(acc1, p1[g * 3 + 0], p1[g * 3 + 1], p1[g * 3 + 2],
                       x0, x1, x2, x3, v_lut, v_sh, fp8_lut[sc1[g]]);
    }
    out0 = hsum256_ps(acc0);
    out1 = hsum256_ps(acc1);
#else
    (void)pf0; (void)pf1;
    out0 = q3_dot_row(w0, sc0, x_f32, num_groups, fp8_lut);
    out1 = q3_dot_row(w1, sc1, x_f32, num_groups, fp8_lut);
#endif
}

// SPEC-20B: Fused 4-row Q3 dot sharing x_f32 loads across 4 independent weight rows
// (e.g. Gate[r], Up[r], Gate[r+1], Up[r+1] or Down[d..d+3]); stays within 13 YMM registers (0 spills).
inline void q3_dot_row_quad(
    const uint8_t* w0, const uint8_t* sc0,
    const uint8_t* w1, const uint8_t* sc1,
    const uint8_t* w2, const uint8_t* sc2,
    const uint8_t* w3, const uint8_t* sc3,
    const float* x_f32, int num_groups, const float* fp8_lut,
    float& out0, float& out1, float& out2, float& out3,
    const uint8_t* pf0 = nullptr, const uint8_t* pf1 = nullptr,
    const uint8_t* pf2 = nullptr, const uint8_t* pf3 = nullptr) noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0);
    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1);
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(w2);
    const uint32_t* p3 = reinterpret_cast<const uint32_t*>(w3);
    const __m256 v_lut = _mm256_loadu_ps(kQ3Lut);
    const __m256i v_sh = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    for (int g = 0; g < num_groups; ++g) {
        if ((g & 7) == 0) {
            const size_t off = static_cast<size_t>(g) * 12;
            if (pf0) _mm_prefetch(reinterpret_cast<const char*>(pf0 + off), _MM_HINT_T0);
            if (pf1) _mm_prefetch(reinterpret_cast<const char*>(pf1 + off), _MM_HINT_T0);
            if (pf2) _mm_prefetch(reinterpret_cast<const char*>(pf2 + off), _MM_HINT_T0);
            if (pf3) _mm_prefetch(reinterpret_cast<const char*>(pf3 + off), _MM_HINT_T0);
        }
        const float* xp = x_f32 + g * 32;
        __m256 x0 = _mm256_loadu_ps(xp + 0);
        __m256 x1 = _mm256_loadu_ps(xp + 8);
        __m256 x2 = _mm256_loadu_ps(xp + 16);
        __m256 x3 = _mm256_loadu_ps(xp + 24);
        q3_accum32_vec(acc0, p0[g * 3 + 0], p0[g * 3 + 1], p0[g * 3 + 2],
                       x0, x1, x2, x3, v_lut, v_sh, fp8_lut[sc0[g]]);
        q3_accum32_vec(acc1, p1[g * 3 + 0], p1[g * 3 + 1], p1[g * 3 + 2],
                       x0, x1, x2, x3, v_lut, v_sh, fp8_lut[sc1[g]]);
        q3_accum32_vec(acc2, p2[g * 3 + 0], p2[g * 3 + 1], p2[g * 3 + 2],
                       x0, x1, x2, x3, v_lut, v_sh, fp8_lut[sc2[g]]);
        q3_accum32_vec(acc3, p3[g * 3 + 0], p3[g * 3 + 1], p3[g * 3 + 2],
                       x0, x1, x2, x3, v_lut, v_sh, fp8_lut[sc3[g]]);
    }
    out0 = hsum256_ps(acc0);
    out1 = hsum256_ps(acc1);
    out2 = hsum256_ps(acc2);
    out3 = hsum256_ps(acc3);
#else
    (void)pf0; (void)pf1; (void)pf2; (void)pf3;
    out0 = q3_dot_row(w0, sc0, x_f32, num_groups, fp8_lut);
    out1 = q3_dot_row(w1, sc1, x_f32, num_groups, fp8_lut);
    out2 = q3_dot_row(w2, sc2, x_f32, num_groups, fp8_lut);
    out3 = q3_dot_row(w3, sc3, x_f32, num_groups, fp8_lut);
#endif
}

} // namespace q4_cpu_detail

// Persistent low-latency CPU worker pool for parallel RAM-miss Q3 MoE execution.
// Uses spin-then-wait synchronization to achieve < 5 us wakeup across layers.
class Qwen4CpuMissExecutor {
public:
    struct ExpertTask {
        const uint8_t* base = nullptr;
        float weight = 0.0f;
    };

    // SPEC-19B: Single-token (M==1) RAM-miss expert task during speculative verify (2 <= T <= 8)
    struct BatchM1Task {
        const uint8_t* base = nullptr;
        int token_idx = 0;
    };

    explicit Qwen4CpuMissExecutor(int num_threads = 0) {
        int hw = static_cast<int>(std::thread::hardware_concurrency());
        if (hw <= 0) hw = 4;
        if (num_threads <= 0) {
            // Default: up to 8 threads (matches i5-13450HX P-cores + HT without oversubscribing)
            num_threads = std::min(8, std::max(2, hw / 2));
        }
        num_threads_ = std::max(1, std::min(num_threads, 16));
        if (num_threads_ > 1) {
            workers_.reserve(static_cast<size_t>(num_threads_ - 1));
            try {
                for (int tid = 1; tid < num_threads_; ++tid) {
                    workers_.emplace_back([this, tid]() { worker_loop(tid); });
                }
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    stop_ = true;
                    ++gen_;
                }
                cv_.notify_all();
                for (auto& t : workers_) {
                    if (t.joinable()) t.join();
                }
                workers_.clear();
                throw;
            }
        }
    }

    ~Qwen4CpuMissExecutor() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    Qwen4CpuMissExecutor(const Qwen4CpuMissExecutor&) = delete;
    Qwen4CpuMissExecutor& operator=(const Qwen4CpuMissExecutor&) = delete;

    int num_threads() const noexcept { return num_threads_; }

    // Compute `n_experts` RAM-resident Q3_G32_SYM_FP8 experts for a single token (T==1):
    //   out_f32[d] = sum_{e=0..n_experts-1} weight[e] * down_e(bf16(silu(gate_e(x)) * up_e(x)))[d]
    // `x_bf16_u16` has D elements; `out_f32` has D elements (overwritten).
    void execute_t1(
        const uint16_t* x_bf16_u16,
        const ExpertTask* tasks,
        int n_experts,
        const Qwen4Q3ExpertSlotLayout& layout,
        int D,
        int inter,
        float* out_f32) {
        if (n_experts <= 0 || D <= 0 || inter <= 0) {
            if (out_f32 && D > 0) std::memset(out_f32, 0, sizeof(float) * static_cast<size_t>(D));
            return;
        }
        // Convert x BF16 -> FP32 once (AVX2 vectorized, D=2048 -> < 0.2 us)
        if (static_cast<int>(x_f32_.size()) < D) x_f32_.resize(static_cast<size_t>(D));
        int i = 0;
#if defined(__AVX2__)
        for (; i + 8 <= D; i += 8) {
            __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bf16_u16 + i));
            __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
            _mm256_storeu_ps(x_f32_.data() + i, _mm256_castsi256_ps(u32));
        }
#endif
        for (; i < D; ++i) {
            x_f32_[static_cast<size_t>(i)] = q4_cpu_detail::bf16_u16_to_f32(x_bf16_u16[i]);
        }
        const size_t act_need = static_cast<size_t>(n_experts) * static_cast<size_t>(inter);
        if (act_buf_.size() < act_need) act_buf_.resize(act_need);

        // Configure shared job state for Phase 1 (Gate+Up+SiLU) and Phase 2 (Down+Accum)
        cur_tasks_ = tasks;
        cur_n_experts_ = n_experts;
        cur_layout_ = layout;
        cur_D_ = D;
        cur_inter_ = inter;
        cur_out_ = out_f32;

        // Phase 1: Gate + Up + SiLU across (n_experts * inter) rows
        run_parallel(1);
        // Phase 2: Down projection + weighted sum across D rows
        run_parallel(2);
    }

    // SPEC-19B: Compute `n_tasks` RAM-resident M==1 Q3_G32_SYM_FP8 experts for speculative verify (2 <= T <= 8).
    // Each task `c` uses token `tasks[c].token_idx` in [0, T-1] and writes its unweighted FP32 down projection
    // into `out_down_f32[c * D .. (c+1) * D - 1]`. GPU scatters into d_down_tk_f32_ for exact-k single-round BF16 merge.
    void execute_batch_m1(
        const uint16_t* x_bf16_u16,
        int T,
        const BatchM1Task* tasks,
        int n_tasks,
        const Qwen4Q3ExpertSlotLayout& layout,
        int D,
        int inter,
        float* out_down_f32) {
        if (n_tasks <= 0 || T <= 0 || D <= 0 || inter <= 0) return;

        const size_t x_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
        if (x_f32_.size() < x_elems) x_f32_.resize(x_elems);
        size_t i = 0;
#if defined(__AVX2__)
        for (; i + 8 <= x_elems; i += 8) {
            __m128i u16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x_bf16_u16 + i));
            __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(u16), 16);
            _mm256_storeu_ps(x_f32_.data() + i, _mm256_castsi256_ps(u32));
        }
#endif
        for (; i < x_elems; ++i) {
            x_f32_[i] = q4_cpu_detail::bf16_u16_to_f32(x_bf16_u16[i]);
        }

        const size_t act_need = static_cast<size_t>(n_tasks) * static_cast<size_t>(inter);
        if (act_buf_.size() < act_need) act_buf_.resize(act_need);

        cur_batch_tasks_ = tasks;
        cur_n_experts_ = n_tasks;
        cur_layout_ = layout;
        cur_D_ = D;
        cur_inter_ = inter;
        cur_out_ = out_down_f32;

        // Phase 3: Gate + Up + SiLU across (n_tasks * inter) rows
        run_parallel(3);
        // Phase 4: Unweighted Down projection across (n_tasks * D) rows
        run_parallel(4);
    }

private:
    void run_phase(int phase, int tid) noexcept {
        const float* fp8_lut = q4_cpu_detail::fp8_e4m3_lut();
        const int D = cur_D_;
        const int inter = cur_inter_;
        const int n_exp = cur_n_experts_;
        const auto& layout = cur_layout_;

        if (phase == 1) {
            const int total_rows = n_exp * inter;
            const int begin = (total_rows * tid) / num_threads_;
            const int end   = (total_rows * (tid + 1)) / num_threads_;
            const size_t w_stride  = static_cast<size_t>(D / 8) * 3;
            const size_t sc_stride = static_cast<size_t>(D / 32);
            const int num_groups   = D / 32;
            const float* xp = x_f32_.data();

            int last_e = -1;
            const uint8_t* base = nullptr;
            float gate_gs = 0.0f, up_gs = 0.0f;

            for (int idx = begin; idx < end; ) {
                const int e = idx / inter;
                const int row = idx - e * inter;
                if (e != last_e) {
                    last_e = e;
                    base = cur_tasks_[e].base;
                    std::memcpy(&gate_gs, base + layout.gate_gs_off, sizeof(float));
                    std::memcpy(&up_gs,   base + layout.up_gs_off,   sizeof(float));
                }
                const uint8_t* wg0 = base + layout.gate_q3_off + static_cast<size_t>(row) * w_stride;
                const uint8_t* sg0 = base + layout.gate_sc_off + static_cast<size_t>(row) * sc_stride;
                const uint8_t* wu0 = base + layout.up_q3_off   + static_cast<size_t>(row) * w_stride;
                const uint8_t* su0 = base + layout.up_sc_off   + static_cast<size_t>(row) * sc_stride;

                if (idx + 1 < end && row + 1 < inter) {
                    const uint8_t* wg1 = wg0 + w_stride;
                    const uint8_t* sg1 = sg0 + sc_stride;
                    const uint8_t* wu1 = wu0 + w_stride;
                    const uint8_t* su1 = su0 + sc_stride;
                    const bool has_pf = (row + 3 < inter);
                    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
                    q4_cpu_detail::q3_dot_row_quad(
                        wg0, sg0, wu0, su0, wg1, sg1, wu1, su1,
                        xp, num_groups, fp8_lut, g0, u0, g1, u1,
                        has_pf ? (wg0 + 2 * w_stride) : nullptr,
                        has_pf ? (wu0 + 2 * w_stride) : nullptr,
                        has_pf ? (wg1 + 2 * w_stride) : nullptr,
                        has_pf ? (wu1 + 2 * w_stride) : nullptr);
                    act_buf_[static_cast<size_t>(idx)] =
                        q4_cpu_detail::round_to_bf16_f32(q4_cpu_detail::silu_f32(g0 * gate_gs) * (u0 * up_gs));
                    act_buf_[static_cast<size_t>(idx + 1)] =
                        q4_cpu_detail::round_to_bf16_f32(q4_cpu_detail::silu_f32(g1 * gate_gs) * (u1 * up_gs));
                    idx += 2;
                } else {
                    float g = 0.0f, u = 0.0f;
                    q4_cpu_detail::q3_dot_row_pair(wg0, sg0, wu0, su0, xp, num_groups, fp8_lut, g, u);
                    act_buf_[static_cast<size_t>(idx)] =
                        q4_cpu_detail::round_to_bf16_f32(q4_cpu_detail::silu_f32(g * gate_gs) * (u * up_gs));
                    ++idx;
                }
            }
        } else if (phase == 2) {
            const int begin = (D * tid) / num_threads_;
            const int end   = (D * (tid + 1)) / num_threads_;
            const size_t w_stride  = static_cast<size_t>(inter / 8) * 3;
            const size_t sc_stride = static_cast<size_t>(inter / 32);
            const int num_groups   = inter / 32;

            float down_gs_arr[8];
            float down_w_arr[8];
            const uint8_t* down_q3_base[8];
            const uint8_t* down_sc_base[8];
            const int n_cached = std::min(n_exp, 8);
            for (int e = 0; e < n_cached; ++e) {
                const uint8_t* base = cur_tasks_[e].base;
                float dgs = 0.0f;
                std::memcpy(&dgs, base + layout.down_gs_off, sizeof(float));
                down_gs_arr[e] = dgs;
                down_w_arr[e] = cur_tasks_[e].weight;
                down_q3_base[e] = base + layout.down_q3_off;
                down_sc_base[e] = base + layout.down_sc_off;
            }

            int d = begin;
            for (; d + 4 <= end; d += 4) {
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                const bool has_pf = (d + 7 < end);
                for (int e = 0; e < n_exp; ++e) {
                    const uint8_t* q3b = (e < 8) ? down_q3_base[e] : (cur_tasks_[e].base + layout.down_q3_off);
                    const uint8_t* scb = (e < 8) ? down_sc_base[e] : (cur_tasks_[e].base + layout.down_sc_off);
                    float dgs = 0.0f;
                    float ew = 0.0f;
                    if (e < 8) {
                        dgs = down_gs_arr[e];
                        ew = down_w_arr[e];
                    } else {
                        std::memcpy(&dgs, cur_tasks_[e].base + layout.down_gs_off, sizeof(float));
                        ew = cur_tasks_[e].weight;
                    }
                    const uint8_t* wd0 = q3b + static_cast<size_t>(d) * w_stride;
                    const uint8_t* sd0 = scb + static_cast<size_t>(d) * sc_stride;
                    const float* ap = act_buf_.data() + static_cast<size_t>(e) * static_cast<size_t>(inter);
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    q4_cpu_detail::q3_dot_row_quad(
                        wd0, sd0,
                        wd0 + w_stride, sd0 + sc_stride,
                        wd0 + 2 * w_stride, sd0 + 2 * sc_stride,
                        wd0 + 3 * w_stride, sd0 + 3 * sc_stride,
                        ap, num_groups, fp8_lut, v0, v1, v2, v3,
                        has_pf ? (wd0 + 4 * w_stride) : nullptr,
                        has_pf ? (wd0 + 5 * w_stride) : nullptr,
                        has_pf ? (wd0 + 6 * w_stride) : nullptr,
                        has_pf ? (wd0 + 7 * w_stride) : nullptr);
                    t0 += (v0 * dgs) * ew;
                    t1 += (v1 * dgs) * ew;
                    t2 += (v2 * dgs) * ew;
                    t3 += (v3 * dgs) * ew;
                }
                cur_out_[d + 0] = t0;
                cur_out_[d + 1] = t1;
                cur_out_[d + 2] = t2;
                cur_out_[d + 3] = t3;
            }
            for (; d + 2 <= end; d += 2) {
                float t0 = 0.0f, t1 = 0.0f;
                for (int e = 0; e < n_exp; ++e) {
                    const uint8_t* q3b = (e < 8) ? down_q3_base[e] : (cur_tasks_[e].base + layout.down_q3_off);
                    const uint8_t* scb = (e < 8) ? down_sc_base[e] : (cur_tasks_[e].base + layout.down_sc_off);
                    float dgs = 0.0f;
                    float ew = 0.0f;
                    if (e < 8) {
                        dgs = down_gs_arr[e];
                        ew = down_w_arr[e];
                    } else {
                        std::memcpy(&dgs, cur_tasks_[e].base + layout.down_gs_off, sizeof(float));
                        ew = cur_tasks_[e].weight;
                    }
                    const uint8_t* wd0 = q3b + static_cast<size_t>(d) * w_stride;
                    const uint8_t* sd0 = scb + static_cast<size_t>(d) * sc_stride;
                    const float* ap = act_buf_.data() + static_cast<size_t>(e) * static_cast<size_t>(inter);
                    float v0 = 0.0f, v1 = 0.0f;
                    q4_cpu_detail::q3_dot_row_pair(
                        wd0, sd0, wd0 + w_stride, sd0 + sc_stride,
                        ap, num_groups, fp8_lut, v0, v1);
                    t0 += (v0 * dgs) * ew;
                    t1 += (v1 * dgs) * ew;
                }
                cur_out_[d + 0] = t0;
                cur_out_[d + 1] = t1;
            }
            for (; d < end; ++d) {
                float total = 0.0f;
                for (int e = 0; e < n_exp; ++e) {
                    const uint8_t* q3b = (e < 8) ? down_q3_base[e] : (cur_tasks_[e].base + layout.down_q3_off);
                    const uint8_t* scb = (e < 8) ? down_sc_base[e] : (cur_tasks_[e].base + layout.down_sc_off);
                    float dgs = 0.0f;
                    float ew = 0.0f;
                    if (e < 8) {
                        dgs = down_gs_arr[e];
                        ew = down_w_arr[e];
                    } else {
                        std::memcpy(&dgs, cur_tasks_[e].base + layout.down_gs_off, sizeof(float));
                        ew = cur_tasks_[e].weight;
                    }
                    const uint8_t* wd = q3b + static_cast<size_t>(d) * w_stride;
                    const uint8_t* sd = scb + static_cast<size_t>(d) * sc_stride;
                    const float* ap = act_buf_.data() + static_cast<size_t>(e) * static_cast<size_t>(inter);
                    total += (q4_cpu_detail::q3_dot_row(wd, sd, ap, num_groups, fp8_lut) * dgs) * ew;
                }
                cur_out_[d] = total;
            }
        } else if (phase == 3) {
            const int total_rows = n_exp * inter;
            const int begin = (total_rows * tid) / num_threads_;
            const int end   = (total_rows * (tid + 1)) / num_threads_;
            const size_t w_stride  = static_cast<size_t>(D / 8) * 3;
            const size_t sc_stride = static_cast<size_t>(D / 32);
            const int num_groups   = D / 32;

            int last_c = -1;
            const uint8_t* base = nullptr;
            const float* xp = nullptr;
            float gate_gs = 0.0f, up_gs = 0.0f;

            for (int idx = begin; idx < end; ) {
                const int c = idx / inter;
                const int row = idx - c * inter;
                if (c != last_c) {
                    last_c = c;
                    base = cur_batch_tasks_[c].base;
                    xp = x_f32_.data() + static_cast<size_t>(cur_batch_tasks_[c].token_idx) * static_cast<size_t>(D);
                    std::memcpy(&gate_gs, base + layout.gate_gs_off, sizeof(float));
                    std::memcpy(&up_gs,   base + layout.up_gs_off,   sizeof(float));
                }
                const uint8_t* wg0 = base + layout.gate_q3_off + static_cast<size_t>(row) * w_stride;
                const uint8_t* sg0 = base + layout.gate_sc_off + static_cast<size_t>(row) * sc_stride;
                const uint8_t* wu0 = base + layout.up_q3_off   + static_cast<size_t>(row) * w_stride;
                const uint8_t* su0 = base + layout.up_sc_off   + static_cast<size_t>(row) * sc_stride;

                if (idx + 1 < end && row + 1 < inter) {
                    const uint8_t* wg1 = wg0 + w_stride;
                    const uint8_t* sg1 = sg0 + sc_stride;
                    const uint8_t* wu1 = wu0 + w_stride;
                    const uint8_t* su1 = su0 + sc_stride;
                    const bool has_pf = (row + 3 < inter);
                    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
                    q4_cpu_detail::q3_dot_row_quad(
                        wg0, sg0, wu0, su0, wg1, sg1, wu1, su1,
                        xp, num_groups, fp8_lut, g0, u0, g1, u1,
                        has_pf ? (wg0 + 2 * w_stride) : nullptr,
                        has_pf ? (wu0 + 2 * w_stride) : nullptr,
                        has_pf ? (wg1 + 2 * w_stride) : nullptr,
                        has_pf ? (wu1 + 2 * w_stride) : nullptr);
                    act_buf_[static_cast<size_t>(idx)] =
                        q4_cpu_detail::round_to_bf16_f32(q4_cpu_detail::silu_f32(g0 * gate_gs) * (u0 * up_gs));
                    act_buf_[static_cast<size_t>(idx + 1)] =
                        q4_cpu_detail::round_to_bf16_f32(q4_cpu_detail::silu_f32(g1 * gate_gs) * (u1 * up_gs));
                    idx += 2;
                } else {
                    float g = 0.0f, u = 0.0f;
                    q4_cpu_detail::q3_dot_row_pair(wg0, sg0, wu0, su0, xp, num_groups, fp8_lut, g, u);
                    act_buf_[static_cast<size_t>(idx)] =
                        q4_cpu_detail::round_to_bf16_f32(q4_cpu_detail::silu_f32(g * gate_gs) * (u * up_gs));
                    ++idx;
                }
            }
        } else {
            // Phase 4: Unweighted Down projection across (n_exp * D) rows
            const int total_d = n_exp * D;
            const int begin = (total_d * tid) / num_threads_;
            const int end   = (total_d * (tid + 1)) / num_threads_;
            const size_t w_stride  = static_cast<size_t>(inter / 8) * 3;
            const size_t sc_stride = static_cast<size_t>(inter / 32);
            const int num_groups   = inter / 32;

            int last_c = -1;
            const uint8_t* base = nullptr;
            const float* ap = nullptr;
            float down_gs = 0.0f;

            for (int idx = begin; idx < end; ) {
                const int c = idx / D;
                const int d = idx - c * D;
                if (c != last_c) {
                    last_c = c;
                    base = cur_batch_tasks_[c].base;
                    ap = act_buf_.data() + static_cast<size_t>(c) * static_cast<size_t>(inter);
                    std::memcpy(&down_gs, base + layout.down_gs_off, sizeof(float));
                }
                const uint8_t* wd0 = base + layout.down_q3_off + static_cast<size_t>(d) * w_stride;
                const uint8_t* sd0 = base + layout.down_sc_off + static_cast<size_t>(d) * sc_stride;
                if (idx + 4 <= end && d + 4 <= D) {
                    const bool has_pf = (d + 7 < D);
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    q4_cpu_detail::q3_dot_row_quad(
                        wd0, sd0,
                        wd0 + w_stride, sd0 + sc_stride,
                        wd0 + 2 * w_stride, sd0 + 2 * sc_stride,
                        wd0 + 3 * w_stride, sd0 + 3 * sc_stride,
                        ap, num_groups, fp8_lut, v0, v1, v2, v3,
                        has_pf ? (wd0 + 4 * w_stride) : nullptr,
                        has_pf ? (wd0 + 5 * w_stride) : nullptr,
                        has_pf ? (wd0 + 6 * w_stride) : nullptr,
                        has_pf ? (wd0 + 7 * w_stride) : nullptr);
                    cur_out_[static_cast<size_t>(idx + 0)] = v0 * down_gs;
                    cur_out_[static_cast<size_t>(idx + 1)] = v1 * down_gs;
                    cur_out_[static_cast<size_t>(idx + 2)] = v2 * down_gs;
                    cur_out_[static_cast<size_t>(idx + 3)] = v3 * down_gs;
                    idx += 4;
                } else if (idx + 2 <= end && d + 2 <= D) {
                    float v0 = 0.0f, v1 = 0.0f;
                    q4_cpu_detail::q3_dot_row_pair(
                        wd0, sd0, wd0 + w_stride, sd0 + sc_stride,
                        ap, num_groups, fp8_lut, v0, v1);
                    cur_out_[static_cast<size_t>(idx + 0)] = v0 * down_gs;
                    cur_out_[static_cast<size_t>(idx + 1)] = v1 * down_gs;
                    idx += 2;
                } else {
                    cur_out_[static_cast<size_t>(idx)] =
                        q4_cpu_detail::q3_dot_row(wd0, sd0, ap, num_groups, fp8_lut) * down_gs;
                    ++idx;
                }
            }
        }
    }

    void run_parallel(int phase) noexcept {
        if (num_threads_ <= 1) {
            run_phase(phase, 0);
            return;
        }
        cur_phase_.store(phase, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);
        const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
        // Fast-path: publish next_gen immediately for spinning workers (zero mutex/futex overhead);
        // Dekker seq_cst check wakes any sleeping workers via condvar with zero lost-wakeup window.
        gen_.store(next_gen, std::memory_order_seq_cst);
        if (sleeping_workers_.load(std::memory_order_seq_cst) > 0) {
            {
                std::lock_guard<std::mutex> lk(mu_);
            }
            cv_.notify_all();
        }

        run_phase(phase, 0);

        const int workers_n = num_threads_ - 1;
        uint32_t wait_spins = 0;
        while (done_count_.load(std::memory_order_acquire) < workers_n) {
            if (++wait_spins < 4000u) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
    }

    void worker_loop(int tid) noexcept {
        uint64_t my_gen = 0;
        for (;;) {
            // Brief spin (~15 us) for back-to-back MoE layers before sleeping on condvar
            uint64_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                for (int sp = 0; sp < 2000; ++sp) {
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen) break;
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
            }
            if (g == my_gen) {
                std::unique_lock<std::mutex> lk(mu_);
                sleeping_workers_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lk, [&]() { return gen_.load(std::memory_order_seq_cst) != my_gen || stop_; });
                sleeping_workers_.fetch_sub(1, std::memory_order_relaxed);
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_) return;
            my_gen = g;
            run_phase(cur_phase_.load(std::memory_order_relaxed), tid);
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int num_threads_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> gen_{0};
    std::atomic<int> cur_phase_{0};
    std::atomic<int> done_count_{0};
    std::atomic<int> sleeping_workers_{0};
    bool stop_ = false;

    const ExpertTask* cur_tasks_ = nullptr;
    const BatchM1Task* cur_batch_tasks_ = nullptr;
    int cur_n_experts_ = 0;
    Qwen4Q3ExpertSlotLayout cur_layout_{};
    int cur_D_ = 0;
    int cur_inter_ = 0;
    float* cur_out_ = nullptr;
    std::vector<float> x_f32_;
    std::vector<float> act_buf_;
};

} // namespace ink
