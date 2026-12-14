#pragma once
// WarpGrid Qwen4 CUDA 3-Tier Hybrid MoE Manager:
//   Tier 1: VRAM Hot Expert LFU/LRU Pool (Q3_G32_SYM_FP8 or NVFP4, contiguous slot-indexed)
//   Tier 2: Host RAM + P-Core CPU AVX2/FMA Parallel Execution & Pinned PCIe Staging
//   Tier 3: NVMe SSD Backing (zero-copy mmap-direct OR --ram-budget bounded pread LRU)
#include "hw_affinity.hpp"
#include "expert_offload.hpp"
#include "tier_policy.hpp"
#include "models/qwen4/cuda/kernels.cuh"
#include "safetensors.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define WG_Q4_CPU_AVX2 1
#else
#define WG_Q4_CPU_AVX2 0
#endif

namespace ink {

struct Qwen4TierStats {
    uint64_t total_expert_calls = 0;
    uint64_t vram_hits = 0;
    uint64_t cpu_executions = 0;
    uint64_t pcie_streams = 0;
    uint64_t vram_promotions = 0;
    uint64_t ram_lru_misses = 0;
    uint64_t nvme_bytes_read = 0;
    uint64_t lfu_decays = 0;
    double cal_h2d_ms = 0.0;
    double cal_cpu_m1_ms = 0.0;
    double cal_cpu_m4_ms = 0.0;
};

struct Qwen4ExpertLayout {
    bool is_q3 = false;
    int D = 0;
    int inter = 0;
    size_t gate_w_bytes = 0;
    size_t gate_sc_bytes = 0;
    size_t down_w_bytes = 0;
    size_t down_sc_bytes = 0;
    Qwen4TieredOffsets off{};

    static size_t align64(size_t x) { return (x + 63u) & ~size_t(63u); }

    static Qwen4ExpertLayout make(bool is_q3_, int D_, int inter_) {
        Qwen4ExpertLayout l{};
        l.is_q3 = is_q3_;
        l.D = D_;
        l.inter = inter_;
        if (is_q3_) {
            l.gate_w_bytes  = (size_t)inter_ * ((size_t)D_ / 8u * 3u);
            l.gate_sc_bytes = (size_t)inter_ * ((size_t)D_ / 32u);
            l.down_w_bytes  = (size_t)D_ * ((size_t)inter_ / 8u * 3u);
            l.down_sc_bytes = (size_t)D_ * ((size_t)inter_ / 32u);
        } else {
            l.gate_w_bytes  = (size_t)inter_ * ((size_t)D_ / 2u);
            l.gate_sc_bytes = (size_t)inter_ * ((size_t)D_ / 16u);
            l.down_w_bytes  = (size_t)D_ * ((size_t)inter_ / 2u);
            l.down_sc_bytes = (size_t)D_ * ((size_t)inter_ / 16u);
        }
        size_t cur = 0;
        auto add = [&](size_t& field, size_t bytes) {
            field = cur;
            cur = align64(cur + bytes);
        };
        add(l.off.off_gate_w,  l.gate_w_bytes);
        add(l.off.off_gate_sc, l.gate_sc_bytes);
        add(l.off.off_up_w,    l.gate_w_bytes);
        add(l.off.off_up_sc,   l.gate_sc_bytes);
        add(l.off.off_down_w,  l.down_w_bytes);
        add(l.off.off_down_sc, l.down_sc_bytes);
        add(l.off.off_gs,      3 * sizeof(float));
        l.off.slot_stride = cur;
        return l;
    }
};

struct Qwen4ExpertRef {
    std::string t_gw, t_gsc;
    std::string t_uw, t_usc;
    std::string t_dw, t_dsc;
    const uint8_t* p_gw = nullptr;
    const uint8_t* p_gsc = nullptr;
    const uint8_t* p_uw = nullptr;
    const uint8_t* p_usc = nullptr;
    const uint8_t* p_dw = nullptr;
    const uint8_t* p_dsc = nullptr;
    float gs_gate = 1.0f;
    float gs_up = 1.0f;
    float gs_down = 1.0f;
};

namespace q4_cpu {

inline const float* fp8_e4m3_lut() {
    static const auto lut = []() {
        std::array<float, 256> t{};
        for (int b = 0; b < 256; ++b) {
            int sign = (b >> 7) & 1;
            int exp = (b >> 3) & 0xF;
            int mant = b & 0x7;
            float val = 0.0f;
            if (exp == 15 && mant == 7) {
                val = 0.0f; // NaN -> safe 0
            } else if (exp == 0) {
                val = std::ldexp((float)mant, -9);
            } else {
                val = std::ldexp(1.0f + (float)mant * 0.125f, exp - 7);
            }
            t[b] = sign ? -val : val;
        }
        return t;
    }();
    return lut.data();
}

static constexpr float kQ3LmLut[8] = {
    -2.1519460678100586f,
    -1.3439090251922607f,
    -0.7560049891471863f,
    -0.24509400129318237f,
     0.24509400129318237f,
     0.7560049891471863f,
     1.3439090251922607f,
     2.1519460678100586f
};

static constexpr float kNvfp4Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float bf16_to_f32_u16(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_u16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

inline float q3_dot16(uint32_t lo, uint32_t hi, const float* x) {
    uint32_t c10 = ((lo >> 30) & 3u) | ((hi & 1u) << 2);
#if WG_Q4_CPU_AVX2
    alignas(32) float w0[8] = {
        kQ3LmLut[(lo >>  0) & 7u], kQ3LmLut[(lo >>  3) & 7u],
        kQ3LmLut[(lo >>  6) & 7u], kQ3LmLut[(lo >>  9) & 7u],
        kQ3LmLut[(lo >> 12) & 7u], kQ3LmLut[(lo >> 15) & 7u],
        kQ3LmLut[(lo >> 18) & 7u], kQ3LmLut[(lo >> 21) & 7u]
    };
    alignas(32) float w1[8] = {
        kQ3LmLut[(lo >> 24) & 7u], kQ3LmLut[(lo >> 27) & 7u],
        kQ3LmLut[c10],             kQ3LmLut[(hi >>  1) & 7u],
        kQ3LmLut[(hi >>  4) & 7u], kQ3LmLut[(hi >>  7) & 7u],
        kQ3LmLut[(hi >> 10) & 7u], kQ3LmLut[(hi >> 13) & 7u]
    };
    __m256 a0 = _mm256_mul_ps(_mm256_load_ps(w0), _mm256_loadu_ps(x));
    __m256 a1 = _mm256_fmadd_ps(_mm256_load_ps(w1), _mm256_loadu_ps(x + 8), a0);
    __m128 hi128 = _mm256_extractf128_ps(a1, 1);
    __m128 lo128 = _mm256_castps256_ps128(a1);
    __m128 s = _mm_add_ps(lo128, hi128);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
#else
    return kQ3LmLut[(lo >>  0) & 7u] * x[ 0] + kQ3LmLut[(lo >>  3) & 7u] * x[ 1] +
           kQ3LmLut[(lo >>  6) & 7u] * x[ 2] + kQ3LmLut[(lo >>  9) & 7u] * x[ 3] +
           kQ3LmLut[(lo >> 12) & 7u] * x[ 4] + kQ3LmLut[(lo >> 15) & 7u] * x[ 5] +
           kQ3LmLut[(lo >> 18) & 7u] * x[ 6] + kQ3LmLut[(lo >> 21) & 7u] * x[ 7] +
           kQ3LmLut[(lo >> 24) & 7u] * x[ 8] + kQ3LmLut[(lo >> 27) & 7u] * x[ 9] +
           kQ3LmLut[c10]             * x[10] + kQ3LmLut[(hi >>  1) & 7u] * x[11] +
           kQ3LmLut[(hi >>  4) & 7u] * x[12] + kQ3LmLut[(hi >>  7) & 7u] * x[13] +
           kQ3LmLut[(hi >> 10) & 7u] * x[14] + kQ3LmLut[(hi >> 13) & 7u] * x[15];
#endif
}

inline float nvfp4_dot16(const uint8_t* w8, const float* x) {
#if WG_Q4_CPU_AVX2
    alignas(32) float w0[8] = {
        kNvfp4Lut[w8[0] & 0xF], kNvfp4Lut[w8[0] >> 4],
        kNvfp4Lut[w8[1] & 0xF], kNvfp4Lut[w8[1] >> 4],
        kNvfp4Lut[w8[2] & 0xF], kNvfp4Lut[w8[2] >> 4],
        kNvfp4Lut[w8[3] & 0xF], kNvfp4Lut[w8[3] >> 4]
    };
    alignas(32) float w1[8] = {
        kNvfp4Lut[w8[4] & 0xF], kNvfp4Lut[w8[4] >> 4],
        kNvfp4Lut[w8[5] & 0xF], kNvfp4Lut[w8[5] >> 4],
        kNvfp4Lut[w8[6] & 0xF], kNvfp4Lut[w8[6] >> 4],
        kNvfp4Lut[w8[7] & 0xF], kNvfp4Lut[w8[7] >> 4]
    };
    __m256 a0 = _mm256_mul_ps(_mm256_load_ps(w0), _mm256_loadu_ps(x));
    __m256 a1 = _mm256_fmadd_ps(_mm256_load_ps(w1), _mm256_loadu_ps(x + 8), a0);
    __m128 hi128 = _mm256_extractf128_ps(a1, 1);
    __m128 lo128 = _mm256_castps256_ps128(a1);
    __m128 s = _mm_add_ps(lo128, hi128);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
#else
    float acc = 0.0f;
    for (int i = 0; i < 8; ++i) {
        acc += kNvfp4Lut[w8[i] & 0xF] * x[2 * i + 0];
        acc += kNvfp4Lut[w8[i] >> 4]  * x[2 * i + 1];
    }
    return acc;
#endif
}

inline void exec_expert_cpu(
    bool is_q3,
    int D, int inter,
    const uint8_t* gw, const uint8_t* gsc, float gs_gate,
    const uint8_t* uw, const uint8_t* usc, float gs_up,
    const uint8_t* dw, const uint8_t* dsc, float gs_down,
    const float* x, float route_weight,
    float* act_scratch, float* out_accum) {
    const float* fp8 = fp8_e4m3_lut();
    if (is_q3) {
        const size_t gw_stride = (size_t)(D >> 3) * 3u;
        const size_t gsc_stride = (size_t)(D >> 5);
        const int ng = D >> 5;
        for (int r = 0; r < inter; ++r) {
            const uint8_t* r_gw = gw + (size_t)r * gw_stride;
            const uint8_t* r_gs = gsc + (size_t)r * gsc_stride;
            const uint8_t* r_uw = uw + (size_t)r * gw_stride;
            const uint8_t* r_us = usc + (size_t)r * gsc_stride;
            float ag = 0.0f, au = 0.0f;
            for (int g = 0; g < ng; ++g) {
                uint32_t g0, g1, g2, u0, u1, u2;
                std::memcpy(&g0, r_gw + g * 12 + 0, 4);
                std::memcpy(&g1, r_gw + g * 12 + 4, 4);
                std::memcpy(&g2, r_gw + g * 12 + 8, 4);
                std::memcpy(&u0, r_uw + g * 12 + 0, 4);
                std::memcpy(&u1, r_uw + g * 12 + 4, 4);
                std::memcpy(&u2, r_uw + g * 12 + 8, 4);
                const float* xg = x + g * 32;
                float lg = q3_dot16(g0, g1 & 0xFFFFu, xg) + q3_dot16((g1 >> 16) | (g2 << 16), g2 >> 16, xg + 16);
                float lu = q3_dot16(u0, u1 & 0xFFFFu, xg) + q3_dot16((u1 >> 16) | (u2 << 16), u2 >> 16, xg + 16);
                ag += lg * fp8[r_gs[g]];
                au += lu * fp8[r_us[g]];
            }
            ag *= gs_gate;
            au *= gs_up;
            float silu_g = ag / (1.0f + std::exp(-ag));
            act_scratch[r] = silu_g * au;
        }
        const size_t dw_stride = (size_t)(inter >> 3) * 3u;
        const size_t dsc_stride = (size_t)(inter >> 5);
        const int ng_d = inter >> 5;
        const float eff_scale = gs_down * route_weight;
        for (int d = 0; d < D; ++d) {
            const uint8_t* r_dw = dw + (size_t)d * dw_stride;
            const uint8_t* r_ds = dsc + (size_t)d * dsc_stride;
            float ad = 0.0f;
            for (int g = 0; g < ng_d; ++g) {
                uint32_t d0, d1, d2;
                std::memcpy(&d0, r_dw + g * 12 + 0, 4);
                std::memcpy(&d1, r_dw + g * 12 + 4, 4);
                std::memcpy(&d2, r_dw + g * 12 + 8, 4);
                const float* ag_p = act_scratch + g * 32;
                float ld = q3_dot16(d0, d1 & 0xFFFFu, ag_p) + q3_dot16((d1 >> 16) | (d2 << 16), d2 >> 16, ag_p + 16);
                ad += ld * fp8[r_ds[g]];
            }
            out_accum[d] += ad * eff_scale;
        }
    } else {
        const size_t gw_stride = (size_t)(D >> 1);
        const size_t gsc_stride = (size_t)(D >> 4);
        const int ng = D >> 4;
        for (int r = 0; r < inter; ++r) {
            const uint8_t* r_gw = gw + (size_t)r * gw_stride;
            const uint8_t* r_gs = gsc + (size_t)r * gsc_stride;
            const uint8_t* r_uw = uw + (size_t)r * gw_stride;
            const uint8_t* r_us = usc + (size_t)r * gsc_stride;
            float ag = 0.0f, au = 0.0f;
            for (int g = 0; g < ng; ++g) {
                const float* xg = x + g * 16;
                ag += nvfp4_dot16(r_gw + g * 8, xg) * fp8[r_gs[g]];
                au += nvfp4_dot16(r_uw + g * 8, xg) * fp8[r_us[g]];
            }
            ag *= gs_gate;
            au *= gs_up;
            float silu_g = ag / (1.0f + std::exp(-ag));
            act_scratch[r] = silu_g * au;
        }
        const size_t dw_stride = (size_t)(inter >> 1);
        const size_t dsc_stride = (size_t)(inter >> 4);
        const int ng_d = inter >> 4;
        const float eff_scale = gs_down * route_weight;
        for (int d = 0; d < D; ++d) {
            const uint8_t* r_dw = dw + (size_t)d * dw_stride;
            const uint8_t* r_ds = dsc + (size_t)d * dsc_stride;
            float ad = 0.0f;
            for (int g = 0; g < ng_d; ++g) {
                ad += nvfp4_dot16(r_dw + g * 8, act_scratch + g * 16) * fp8[r_ds[g]];
            }
            out_accum[d] += ad * eff_scale;
        }
    }
}

} // namespace q4_cpu

class Qwen4TierManager {
public:
    Qwen4TierManager() = default;
    ~Qwen4TierManager() { shutdown(); }
    Qwen4TierManager(const Qwen4TierManager&) = delete;
    Qwen4TierManager& operator=(const Qwen4TierManager&) = delete;

    bool active() const { return active_; }
    int num_vram_slots() const { return num_vram_slots_; }
    int total_experts() const { return num_layers_ * E_; }
    int cpu_threads() const { return num_cpu_threads_; }
    int cpu_pcie_threshold() const { return cpu_pcie_threshold_; }
    const Qwen4TierStats& stats() const { return stats_; }
    const Qwen4ExpertLayout& layout() const { return layout_; }
    bool bounded_ram_mode() const { return ram_lru_slots_ > 0; }

    void shutdown() {
        stop_pool();
        if (d_vram_pool_) { cudaFree(d_vram_pool_); d_vram_pool_ = nullptr; }
        if (d_job_tokens_) { cudaFree(d_job_tokens_); d_job_tokens_ = nullptr; }
        if (d_job_slots_) { cudaFree(d_job_slots_); d_job_slots_ = nullptr; }
        if (d_job_weights_) { cudaFree(d_job_weights_); d_job_weights_ = nullptr; }
        if (d_tok_offsets_) { cudaFree(d_tok_offsets_); d_tok_offsets_ = nullptr; }
        if (d_out_f32_) { cudaFree(d_out_f32_); d_out_f32_ = nullptr; }
        if (d_cpu_out_f32_) { cudaFree(d_cpu_out_f32_); d_cpu_out_f32_ = nullptr; }
        if (d_act_f32_) { cudaFree(d_act_f32_); d_act_f32_ = nullptr; }
        if (h_stage_pinned_) { cudaFreeHost(h_stage_pinned_); h_stage_pinned_ = nullptr; }
        if (h_topk_ids_) { cudaFreeHost(h_topk_ids_); h_topk_ids_ = nullptr; }
        if (h_topk_weights_) { cudaFreeHost(h_topk_weights_); h_topk_weights_ = nullptr; }
        if (h_x_bf16_) { cudaFreeHost(h_x_bf16_); h_x_bf16_ = nullptr; }
        if (h_cpu_out_f32_pinned_) { cudaFreeHost(h_cpu_out_f32_pinned_); h_cpu_out_f32_pinned_ = nullptr; }
        active_ = false;
    }

    void init(
        const SafetensorsFile* st,
        bool is_q3,
        int num_layers, int E, int D, int inter, int K,
        int max_batch_tokens,
        size_t vram_budget_bytes,
        double ram_budget_gb,
        int requested_cpu_threads,
        cudaStream_t stream) {
        shutdown();
        st_ = st;
        num_layers_ = num_layers;
        E_ = E;
        D_ = D;
        inter_ = inter;
        K_ = K;
        max_T_ = std::max(1, max_batch_tokens);
        layout_ = Qwen4ExpertLayout::make(is_q3, D, inter);

        const int total_exp = num_layers_ * E_;
        experts_.resize(total_exp);
        expert_to_vram_slot_.assign(total_exp, -1);

        // Index all experts across all layers (zero-copy mmap pointers + safetensors fallback names + global scales)
        const std::string w_suf   = is_q3 ? ".weight_q3" : ".weight";
        const std::string sc_suf  = is_q3 ? ".weight_q3_scale" : ".weight_scale";
        const std::string gs_suf  = is_q3 ? ".weight_q3_scale_2" : ".weight_scale_2";
        bool any_mmap_missing = false;
        for (int l = 0; l < num_layers_; ++l) {
            std::string mp = "model.language_model.layers." + std::to_string(l) + ".mlp.experts.";
            for (int e = 0; e < E_; ++e) {
                auto& ref = experts_[l * E_ + e];
                std::string ep = mp + std::to_string(e);
                ref.t_gw  = ep + ".gate_proj" + w_suf;
                ref.t_gsc = ep + ".gate_proj" + sc_suf;
                ref.t_uw  = ep + ".up_proj"   + w_suf;
                ref.t_usc = ep + ".up_proj"   + sc_suf;
                ref.t_dw  = ep + ".down_proj" + w_suf;
                ref.t_dsc = ep + ".down_proj" + sc_suf;

                ref.p_gw  = st_->tensor_ptr(ref.t_gw);
                ref.p_gsc = st_->tensor_ptr(ref.t_gsc);
                ref.p_uw  = st_->tensor_ptr(ref.t_uw);
                ref.p_usc = st_->tensor_ptr(ref.t_usc);
                ref.p_dw  = st_->tensor_ptr(ref.t_dw);
                ref.p_dsc = st_->tensor_ptr(ref.t_dsc);
                if (!ref.p_gw || !ref.p_gsc || !ref.p_uw || !ref.p_usc || !ref.p_dw || !ref.p_dsc) {
                    any_mmap_missing = true;
                }
                st_->read_into(ep + ".gate_proj" + gs_suf, &ref.gs_gate, sizeof(float));
                st_->read_into(ep + ".up_proj"   + gs_suf, &ref.gs_up,   sizeof(float));
                st_->read_into(ep + ".down_proj" + gs_suf, &ref.gs_down, sizeof(float));
            }
        }

        // Size Tier 1 VRAM Hot Pool (+ reserve kStageSlots PCIe staging slots and FP32 aux buffers scaling with max_T_)
        const size_t fp32_aux_bytes =
            sizeof(float) * (size_t)max_T_ * D_ * 2u +
            sizeof(float) * (size_t)max_T_ * K_ * inter_ + (4ULL << 20);
        const size_t pool_budget = (vram_budget_bytes > fp32_aux_bytes) ? (vram_budget_bytes - fp32_aux_bytes) : 0;
        const int min_slots = kStageSlots + std::max(K_ * 2, 16);
        const int max_slots = total_exp + kStageSlots;
        const int slots_fit = expert_slot_count(pool_budget, layout_.off.slot_stride, max_slots);
        total_vram_slots_ = std::min(max_slots, std::max(min_slots, slots_fit));
        num_vram_slots_ = total_vram_slots_ - kStageSlots; // [0..num_vram_slots_) = hot LFU cache, [num_vram_slots_..total_vram_slots_) = PCIe stage

        cudaError_t err = cudaMalloc(&d_vram_pool_, (size_t)total_vram_slots_ * layout_.off.slot_stride);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("Qwen4TierManager: cudaMalloc VRAM pool failed: ") + cudaGetErrorString(err));
        }
        vram_slot_expert_.assign(num_vram_slots_, -1);
        vram_slot_freq_.assign(num_vram_slots_, 0);
        vram_slot_stamp_.assign(num_vram_slots_, 0);

        // Allocate small job-dispatch & pinned host staging buffers (+1 extra slot for CPU promo so PCIe never overwrites it)
        max_jobs_ = max_T_ * K_;
        check_cuda(cudaMalloc(&d_job_tokens_,  sizeof(int32_t) * max_jobs_));
        check_cuda(cudaMalloc(&d_job_slots_,   sizeof(int32_t) * max_jobs_));
        check_cuda(cudaMalloc(&d_job_weights_, sizeof(float)   * max_jobs_));
        check_cuda(cudaMalloc(&d_tok_offsets_, sizeof(int32_t) * (max_T_ + 1)));
        check_cuda(cudaMalloc(&d_out_f32_,     sizeof(float) * (size_t)max_T_ * D_));
        check_cuda(cudaMalloc(&d_cpu_out_f32_, sizeof(float) * (size_t)max_T_ * D_));
        check_cuda(cudaMalloc(&d_act_f32_,     sizeof(float) * (size_t)max_jobs_ * inter_));

        check_cuda(cudaMallocHost(&h_stage_pinned_, (size_t)(kStageSlots + 1) * layout_.off.slot_stride));
        check_cuda(cudaMallocHost(&h_topk_ids_,     sizeof(int32_t) * max_jobs_));
        check_cuda(cudaMallocHost(&h_topk_weights_, sizeof(float)   * max_jobs_));
        check_cuda(cudaMallocHost(&h_x_bf16_,       sizeof(uint16_t) * (size_t)max_T_ * D_));
        check_cuda(cudaMallocHost(&h_cpu_out_f32_pinned_, sizeof(float) * (size_t)max_T_ * D_));

        // Tier 2 / Tier 3 bounded RAM LRU if --ram-budget is specified OR mmap unavailable
        if (ram_budget_gb > 0.0 || any_mmap_missing) {
            size_t ram_bytes = (ram_budget_gb > 0.0)
                ? (size_t)(ram_budget_gb * 1024.0 * 1024.0 * 1024.0)
                : (size_t)(2ULL * 1024ULL * 1024ULL * 1024ULL);
            ram_lru_slots_ = std::max(64, expert_slot_count(ram_bytes, layout_.off.slot_stride, total_exp));
            ram_lru_buf_.resize((size_t)ram_lru_slots_ * layout_.off.slot_stride);
            ram_lru_slot_expert_.assign(ram_lru_slots_, -1);
            ram_lru_slot_stamp_.assign(ram_lru_slots_, 0);
            expert_to_ram_slot_.assign(total_exp, -1);
        } else {
            ram_lru_slots_ = 0;
        }

        // Start P-core CPU worker pool (1 thread per physical P-core by default)
        const auto& topo = ink::hw::host_cpu_topology();
        int auto_threads = !topo.p_primary_cpus.empty()
            ? std::min<int>((int)topo.p_primary_cpus.size(), 8)
            : std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / 2));
        num_cpu_threads_ = (requested_cpu_threads > 0) ? std::min(requested_cpu_threads, 32) : auto_threads;
        start_pool(topo);

        // Pre-warm Tier 1 VRAM with the first experts across all layers (round-robin across layers!)
        int prewarm_count = std::min(num_vram_slots_, total_exp);
        int filled = 0;
        for (int e = 0; e < E_ && filled < prewarm_count; ++e) {
            for (int l = 0; l < num_layers_ && filled < prewarm_count; ++l) {
                int gid = l * E_ + e;
                pack_expert_to_buf(gid, h_stage_pinned_);
                check_cuda(cudaMemcpyAsync(
                    d_vram_pool_ + (size_t)filled * layout_.off.slot_stride,
                    h_stage_pinned_, layout_.off.slot_stride,
                    cudaMemcpyHostToDevice, stream));
                check_cuda(cudaStreamSynchronize(stream));
                vram_slot_expert_[filled] = gid;
                vram_slot_freq_[filled] = 1;
                vram_slot_stamp_[filled] = ++clock_;
                expert_to_vram_slot_[gid] = filled;
                ++filled;
            }
        }

        // Auto-calibrate PCIe H2D vs CPU execution time (M=1 and M=4)
        calibrate(stream);

        active_ = true;
        fprintf(stderr,
                "[warpgrid-qwen4-tier] 3-Tier Hybrid MoE active (%s): VRAM pool=%d/%d experts (%.2f GiB, slot=%.2f MiB), "
                "CPU threads=%d, CPU->PCIe threshold M>=%d (cal: H2D=%.3fms, CPU_M1=%.3fms, CPU_M4=%.3fms), "
                "Tier3=%s\n",
                is_q3 ? "Q3_G32" : "NVFP4",
                num_vram_slots_, total_exp,
                ((double)num_vram_slots_ * (double)layout_.off.slot_stride) / (1024.0 * 1024.0 * 1024.0),
                (double)layout_.off.slot_stride / (1024.0 * 1024.0),
                num_cpu_threads_, cpu_pcie_threshold_,
                stats_.cal_h2d_ms, stats_.cal_cpu_m1_ms, stats_.cal_cpu_m4_ms,
                bounded_ram_mode() ? "NVMe-pread+RAM-LRU" : "NVMe-mmap-direct");
    }

    // Execute one MoE layer across Tier 1 (VRAM), Tier 2 (CPU AVX2 / PCIe DMA), Tier 3 (NVMe)
    void forward_layer(
        int layer_id,
        const __nv_bfloat16* d_x,
        const int32_t* d_topk_ids,
        const float* d_topk_weights,
        __nv_bfloat16* d_act_buf,
        __nv_bfloat16* d_out,
        int T,
        cudaStream_t stream) {
        if (!active_ || T <= 0) return;
        if (layer_id < 0 || layer_id >= num_layers_ || T > max_T_) {
            throw std::invalid_argument("Qwen4TierManager::forward_layer: layer_id or T out of bounds");
        }
        const int n_tk = T * K_;
        check_cuda(cudaMemcpyAsync(h_topk_ids_, d_topk_ids, sizeof(int32_t) * n_tk, cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaMemcpyAsync(h_topk_weights_, d_topk_weights, sizeof(float) * n_tk, cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaMemcpyAsync(h_x_bf16_, d_x, sizeof(uint16_t) * (size_t)T * D_, cudaMemcpyDeviceToHost, stream));
        check_cuda(cudaStreamSynchronize(stream));

        stats_.total_expert_calls += (uint64_t)n_tk;
        ++layer_call_counter_;
        if ((layer_call_counter_ & 1023u) == 0u) {
            TierLfuAgedLruPolicy::decay(vram_slot_freq_);
            ++stats_.lfu_decays;
        }

        const uint64_t layer_start_clock = clock_;
        // Partition (t, k) requests into Tier 1 VRAM hits vs misses
        struct MissReq { int t; int gid; float w; };
        h_gpu_toks_.clear();
        h_gpu_slots_.clear();
        h_gpu_weights_.clear();
        std::vector<std::vector<std::pair<int, float>>> tok_gpu_jobs(T);
        std::vector<MissReq> misses;
        std::unordered_map<int, int> miss_counts;
        misses.reserve(n_tk);

        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K_; ++k) {
                int tk = t * K_ + k;
                int e = h_topk_ids_[tk];
                if (e < 0 || e >= E_) continue;
                int gid = layer_id * E_ + e;
                int slot = expert_to_vram_slot_[gid];
                if (slot >= 0) {
                    ++stats_.vram_hits;
                    ++vram_slot_freq_[slot];
                    vram_slot_stamp_[slot] = ++clock_;
                    tok_gpu_jobs[t].push_back({slot, h_topk_weights_[tk]});
                } else {
                    misses.push_back({t, gid, h_topk_weights_[tk]});
                    ++miss_counts[gid];
                }
            }
        }

        // Split misses into Tier 2 CPU jobs (M_e < threshold) vs Tier 2 PCIe DMA jobs (M_e >= threshold)
        std::vector<MissReq> cpu_jobs;
        std::unordered_map<int, std::vector<std::pair<int, float>>> pcie_groups;
        for (const auto& m : misses) {
            if (num_cpu_threads_ > 0 && miss_counts[m.gid] < cpu_pcie_threshold_) {
                cpu_jobs.push_back(m);
            } else {
                pcie_groups[m.gid].push_back({m.t, m.w});
            }
        }

        // 1. Launch Tier 1 VRAM hits on GPU immediately (so GPU overlaps with Tier 2 CPU workers!)
        bool out_initialized = false;
        h_tok_offsets_.assign(T + 1, 0);
        for (int t = 0; t < T; ++t) {
            h_tok_offsets_[t] = (int32_t)h_gpu_toks_.size();
            for (const auto& p : tok_gpu_jobs[t]) {
                h_gpu_toks_.push_back(t);
                h_gpu_slots_.push_back(p.first);
                h_gpu_weights_.push_back(p.second);
            }
        }
        h_tok_offsets_[T] = (int32_t)h_gpu_toks_.size();

        if (!h_gpu_toks_.empty()) {
            const int nj = (int)h_gpu_toks_.size();
            check_cuda(cudaMemcpyAsync(d_job_tokens_,  h_gpu_toks_.data(),    sizeof(int32_t) * nj,      cudaMemcpyHostToDevice, stream));
            check_cuda(cudaMemcpyAsync(d_job_slots_,   h_gpu_slots_.data(),   sizeof(int32_t) * nj,      cudaMemcpyHostToDevice, stream));
            check_cuda(cudaMemcpyAsync(d_job_weights_, h_gpu_weights_.data(), sizeof(float)   * nj,      cudaMemcpyHostToDevice, stream));
            check_cuda(cudaMemcpyAsync(d_tok_offsets_, h_tok_offsets_.data(), sizeof(int32_t) * (T + 1), cudaMemcpyHostToDevice, stream));
            launch_qwen4_moe_tiered(
                layout_.is_q3, d_x, d_vram_pool_, layout_.off,
                d_job_tokens_, d_job_slots_, d_job_weights_, d_tok_offsets_,
                nj, T, D_, inter_, d_act_f32_, d_out_f32_, false, stream);
            out_initialized = true;
        }

        // 2. Run Tier 2 CPU AVX2 experts IN PARALLEL while GPU executes Tier 1 VRAM hits!
        if (!cpu_jobs.empty()) {
            stats_.cpu_executions += (uint64_t)cpu_jobs.size();
            if ((int)h_x_f32_.size() < T * D_) h_x_f32_.resize((size_t)T * D_);
            for (int i = 0; i < T * D_; ++i) {
                h_x_f32_[i] = q4_cpu::bf16_to_f32_u16(h_x_bf16_[i]);
            }
            if ((int)h_cpu_out_f32_.size() < T * D_) h_cpu_out_f32_.resize((size_t)T * D_);
            std::fill(h_cpu_out_f32_.begin(), h_cpu_out_f32_.begin() + (size_t)T * D_, 0.0f);

            // In bounded RAM LRU mode, process unique expert gids in safe chunks <= ram_lru_slots_ so
            // preloading can never evict a slot still referenced by cpu_blobs during run_parallel().
            auto run_cpu_subset = [&](const std::vector<MissReq>& subset, const std::vector<const uint8_t*>* blobs) {
                const int n_jobs = (int)subset.size();
                if (n_jobs <= 0) return;
                const int n_w = std::min(num_cpu_threads_, n_jobs);
                run_parallel(n_w, [&](int wid) {
                    auto& act = worker_act_[wid];
                    auto& out_loc = worker_out_[wid];
                    if ((int)act.size() < inter_) act.resize(inter_);
                    if ((int)out_loc.size() < T * D_) out_loc.resize((size_t)T * D_);
                    std::fill(out_loc.begin(), out_loc.begin() + (size_t)T * D_, 0.0f);
                    for (int idx = wid; idx < n_jobs; idx += n_w) {
                        const auto& j = subset[idx];
                        if (blobs) {
                            const uint8_t* blob = (*blobs)[idx];
                            const float* gs = reinterpret_cast<const float*>(blob + layout_.off.off_gs);
                            q4_cpu::exec_expert_cpu(
                                layout_.is_q3, D_, inter_,
                                blob + layout_.off.off_gate_w, blob + layout_.off.off_gate_sc, gs[0],
                                blob + layout_.off.off_up_w,   blob + layout_.off.off_up_sc,   gs[1],
                                blob + layout_.off.off_down_w, blob + layout_.off.off_down_sc, gs[2],
                                h_x_f32_.data() + (size_t)j.t * D_, j.w,
                                act.data(), out_loc.data() + (size_t)j.t * D_);
                        } else {
                            const auto& ref = experts_[j.gid];
                            q4_cpu::exec_expert_cpu(
                                layout_.is_q3, D_, inter_,
                                ref.p_gw, ref.p_gsc, ref.gs_gate,
                                ref.p_uw, ref.p_usc, ref.gs_up,
                                ref.p_dw, ref.p_dsc, ref.gs_down,
                                h_x_f32_.data() + (size_t)j.t * D_, j.w,
                                act.data(), out_loc.data() + (size_t)j.t * D_);
                        }
                    }
                });
                for (int wid = 0; wid < n_w; ++wid) {
                    const float* src = worker_out_[wid].data();
                    for (int i = 0; i < T * D_; ++i) h_cpu_out_f32_[i] += src[i];
                }
            };

            if (bounded_ram_mode()) {
                // Group jobs by unique gid and execute in batches of at most ram_lru_slots_ unique experts
                std::unordered_map<int, std::vector<MissReq>> by_gid;
                std::vector<int> unique_gids;
                for (const auto& j : cpu_jobs) {
                    if (by_gid.find(j.gid) == by_gid.end()) unique_gids.push_back(j.gid);
                    by_gid[j.gid].push_back(j);
                }
                const size_t max_u = (size_t)std::max(1, ram_lru_slots_);
                for (size_t u0 = 0; u0 < unique_gids.size(); u0 += max_u) {
                    size_t u1 = std::min(unique_gids.size(), u0 + max_u);
                    const uint64_t pin_after = clock_;
                    std::unordered_map<int, const uint8_t*> gid_blob;
                    gid_blob.reserve(u1 - u0);
                    for (size_t ui = u0; ui < u1; ++ui) {
                        int g = unique_gids[ui];
                        gid_blob[g] = get_or_load_ram_lru(g, pin_after);
                    }
                    std::vector<MissReq> chunk_jobs;
                    std::vector<const uint8_t*> chunk_blobs;
                    for (size_t ui = u0; ui < u1; ++ui) {
                        int g = unique_gids[ui];
                        const uint8_t* b = gid_blob[g];
                        for (const auto& j : by_gid[g]) {
                            chunk_jobs.push_back(j);
                            chunk_blobs.push_back(b);
                        }
                    }
                    run_cpu_subset(chunk_jobs, &chunk_blobs);
                }
            } else {
                run_cpu_subset(cpu_jobs, nullptr);
            }
            std::memcpy(h_cpu_out_f32_pinned_, h_cpu_out_f32_.data(), sizeof(float) * (size_t)T * D_);

            if (!out_initialized) {
                check_cuda(cudaMemcpyAsync(d_out_f32_, h_cpu_out_f32_pinned_, sizeof(float) * (size_t)T * D_, cudaMemcpyHostToDevice, stream));
                out_initialized = true;
            } else {
                check_cuda(cudaMemcpyAsync(d_cpu_out_f32_, h_cpu_out_f32_pinned_, sizeof(float) * (size_t)T * D_, cudaMemcpyHostToDevice, stream));
                launch_qwen4_f32_add_inplace_ext(d_out_f32_, d_cpu_out_f32_, T * D_, stream);
            }

            // Promote up to 1 hot CPU-executed expert per layer into Tier 1 VRAM using dedicated pinned slot kStageSlots
            int promo_gid = cpu_jobs[0].gid;
            if (expert_to_vram_slot_[promo_gid] < 0) {
                int victim = pick_vram_victim(layer_start_clock);
                if (victim >= 0) {
                    uint8_t* h_promo = h_stage_pinned_ + (size_t)kStageSlots * layout_.off.slot_stride;
                    pack_expert_to_buf(promo_gid, h_promo);
                    check_cuda(cudaMemcpyAsync(
                        d_vram_pool_ + (size_t)victim * layout_.off.slot_stride,
                        h_promo, layout_.off.slot_stride,
                        cudaMemcpyHostToDevice, stream));
                    install_vram_slot(victim, promo_gid);
                    ++stats_.vram_promotions;
                }
            }
        }

        // 3. Stream PCIe DMA misses -> VRAM (deterministic sorted gid order + FP32 accumulation)
        if (!pcie_groups.empty()) {
            std::vector<int> gids;
            gids.reserve(pcie_groups.size());
            for (const auto& kv : pcie_groups) gids.push_back(kv.first);
            std::sort(gids.begin(), gids.end());

            for (size_t base = 0; base < gids.size(); base += kStageSlots) {
                size_t cnt = std::min<size_t>(kStageSlots, gids.size() - base);
                std::vector<std::vector<std::pair<int, float>>> batch_tok_jobs(T);
                for (size_t i = 0; i < cnt; ++i) {
                    int gid = gids[base + i];
                    int target_slot = pick_vram_victim(layer_start_clock);
                    bool promoted = (target_slot >= 0);
                    if (!promoted) {
                        target_slot = num_vram_slots_ + (int)i;
                    }
                    uint8_t* h_dst = h_stage_pinned_ + i * layout_.off.slot_stride;
                    pack_expert_to_buf(gid, h_dst);
                    check_cuda(cudaMemcpyAsync(
                        d_vram_pool_ + (size_t)target_slot * layout_.off.slot_stride,
                        h_dst, layout_.off.slot_stride,
                        cudaMemcpyHostToDevice, stream));
                    if (promoted) {
                        install_vram_slot(target_slot, gid);
                        ++stats_.vram_promotions;
                    }
                    stats_.pcie_streams += (uint64_t)pcie_groups[gid].size();
                    for (const auto& tw : pcie_groups[gid]) {
                        batch_tok_jobs[tw.first].push_back({target_slot, tw.second});
                    }
                }
                h_gpu_toks_.clear();
                h_gpu_slots_.clear();
                h_gpu_weights_.clear();
                h_tok_offsets_.assign(T + 1, 0);
                for (int t = 0; t < T; ++t) {
                    h_tok_offsets_[t] = (int32_t)h_gpu_toks_.size();
                    for (const auto& p : batch_tok_jobs[t]) {
                        h_gpu_toks_.push_back(t);
                        h_gpu_slots_.push_back(p.first);
                        h_gpu_weights_.push_back(p.second);
                    }
                }
                h_tok_offsets_[T] = (int32_t)h_gpu_toks_.size();
                int nj = (int)h_gpu_toks_.size();
                if (nj > 0) {
                    check_cuda(cudaMemcpyAsync(d_job_tokens_,  h_gpu_toks_.data(),    sizeof(int32_t) * nj,      cudaMemcpyHostToDevice, stream));
                    check_cuda(cudaMemcpyAsync(d_job_slots_,   h_gpu_slots_.data(),   sizeof(int32_t) * nj,      cudaMemcpyHostToDevice, stream));
                    check_cuda(cudaMemcpyAsync(d_job_weights_, h_gpu_weights_.data(), sizeof(float)   * nj,      cudaMemcpyHostToDevice, stream));
                    check_cuda(cudaMemcpyAsync(d_tok_offsets_, h_tok_offsets_.data(), sizeof(int32_t) * (T + 1), cudaMemcpyHostToDevice, stream));
                    launch_qwen4_moe_tiered(
                        layout_.is_q3, d_x, d_vram_pool_, layout_.off,
                        d_job_tokens_, d_job_slots_, d_job_weights_, d_tok_offsets_,
                        nj, T, D_, inter_, d_act_f32_, d_out_f32_, out_initialized, stream);
                    out_initialized = true;
                }
                // Sync before reusing pinned staging slots for next batch
                if (base + cnt < gids.size()) {
                    check_cuda(cudaStreamSynchronize(stream));
                }
            }
        }

        if (!out_initialized) {
            check_cuda(cudaMemsetAsync(d_out, 0, sizeof(__nv_bfloat16) * (size_t)T * D_, stream));
        } else {
            launch_qwen4_f32_to_bf16_ext(d_out_f32_, d_out, T * D_, stream);
        }
        (void)d_act_buf;
    }

private:
    static constexpr int kStageSlots = 8;

    static void check_cuda(cudaError_t err) {
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("Qwen4TierManager CUDA error: ") + cudaGetErrorString(err));
        }
    }

    void pack_expert_to_buf(int gid, uint8_t* dst) {
        if (bounded_ram_mode()) {
            const uint8_t* blob = get_or_load_ram_lru(gid);
            std::memcpy(dst, blob, layout_.off.slot_stride);
            return;
        }
        pack_expert_direct(gid, dst);
    }

    void pack_expert_direct(int gid, uint8_t* dst) {
        const auto& ref = experts_[gid];
        ExpertReadBatch<6> batch(dst, layout_.off.slot_stride);
        auto copy_t = [&](const uint8_t* ptr, const std::string& name, size_t off, size_t len) {
            if (ptr) batch.mapped(ptr, st_->info(name).nbytes, 0, off, len);
            else batch.tensor(*st_, name, 0, off, len);
        };
        copy_t(ref.p_gw,  ref.t_gw,  layout_.off.off_gate_w,  layout_.gate_w_bytes);
        copy_t(ref.p_gsc, ref.t_gsc, layout_.off.off_gate_sc, layout_.gate_sc_bytes);
        copy_t(ref.p_uw,  ref.t_uw,  layout_.off.off_up_w,    layout_.gate_w_bytes);
        copy_t(ref.p_usc, ref.t_usc, layout_.off.off_up_sc,   layout_.gate_sc_bytes);
        copy_t(ref.p_dw,  ref.t_dw,  layout_.off.off_down_w,  layout_.down_w_bytes);
        copy_t(ref.p_dsc, ref.t_dsc, layout_.off.off_down_sc, layout_.down_sc_bytes);
        stats_.nvme_bytes_read += batch.execute().file_bytes;
        float gs[3] = {ref.gs_gate, ref.gs_up, ref.gs_down};
        std::memcpy(dst + layout_.off.off_gs, gs, sizeof(gs));
    }

    const uint8_t* get_or_load_ram_lru(int gid, uint64_t protected_after_clock = std::numeric_limits<uint64_t>::max()) {
        int slot = expert_to_ram_slot_[gid];
        if (slot >= 0) {
            ram_lru_slot_stamp_[slot] = ++clock_;
            return ram_lru_buf_.data() + (size_t)slot * layout_.off.slot_stride;
        }
        ++stats_.ram_lru_misses;
        const int victim = expert_victim(ram_lru_slots_,
            [&](int i) { return ram_lru_slot_expert_[i] < 0; },
            [&](int i) { return ram_lru_slot_stamp_[i] <= protected_after_clock; },
            [](int) { return 0; }, [&](int i) { return ram_lru_slot_stamp_[i]; });
        if (victim < 0) throw std::runtime_error("All Qwen4 RAM slots are protected");
        int old_gid = ram_lru_slot_expert_[victim];
        if (old_gid >= 0) expert_to_ram_slot_[old_gid] = -1;
        uint8_t* dst = ram_lru_buf_.data() + (size_t)victim * layout_.off.slot_stride;
        replace_expert_slot(ram_lru_slot_expert_[victim], gid, [&] { pack_expert_direct(gid, dst); });
        ram_lru_slot_stamp_[victim] = ++clock_;
        expert_to_ram_slot_[gid] = victim;
        return dst;
    }

    // Pick an LFU/LRU victim slot that was NOT touched during the current layer (stamp <= min_protected_stamp)
    int pick_vram_victim(uint64_t protected_after_clock) {
        return expert_victim(num_vram_slots_,
            [&](int i) { return vram_slot_expert_[i] < 0; },
            [&](int i) { return vram_slot_stamp_[i] <= protected_after_clock; },
            [&](int i) { return vram_slot_freq_[i]; }, [&](int i) { return vram_slot_stamp_[i]; });
    }

    void install_vram_slot(int slot, int gid) {
        int old_gid = vram_slot_expert_[slot];
        if (old_gid >= 0) expert_to_vram_slot_[old_gid] = -1;
        vram_slot_expert_[slot] = gid;
        vram_slot_freq_[slot] = 1;
        vram_slot_stamp_[slot] = ++clock_;
        expert_to_vram_slot_[gid] = slot;
    }

    void calibrate(cudaStream_t stream) {
        // Measure PCIe H2D ms for 1 expert
        pack_expert_to_buf(0, h_stage_pinned_);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        check_cuda(cudaStreamSynchronize(stream));
        cudaEventRecord(e0, stream);
        for (int i = 0; i < 4; ++i) {
            check_cuda(cudaMemcpyAsync(
                d_vram_pool_ + (size_t)num_vram_slots_ * layout_.off.slot_stride,
                h_stage_pinned_, layout_.off.slot_stride, cudaMemcpyHostToDevice, stream));
        }
        cudaEventRecord(e1, stream);
        check_cuda(cudaEventSynchronize(e1));
        float h2d_ms = 0.0f;
        cudaEventElapsedTime(&h2d_ms, e0, e1);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        stats_.cal_h2d_ms = h2d_ms / 4.0;

        // Measure CPU M=1 expert time
        std::vector<float> dummy_x(D_, 0.01f), dummy_act(inter_, 0.0f), dummy_out(D_, 0.0f);
        auto t0 = std::chrono::steady_clock::now();
        const float* gs = reinterpret_cast<const float*>(h_stage_pinned_ + layout_.off.off_gs);
        q4_cpu::exec_expert_cpu(
            layout_.is_q3, D_, inter_,
            h_stage_pinned_ + layout_.off.off_gate_w, h_stage_pinned_ + layout_.off.off_gate_sc, gs[0],
            h_stage_pinned_ + layout_.off.off_up_w,   h_stage_pinned_ + layout_.off.off_up_sc,   gs[1],
            h_stage_pinned_ + layout_.off.off_down_w, h_stage_pinned_ + layout_.off.off_down_sc, gs[2],
            dummy_x.data(), 1.0f, dummy_act.data(), dummy_out.data());
        auto t1 = std::chrono::steady_clock::now();
        stats_.cal_cpu_m1_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        stats_.cal_cpu_m4_ms = stats_.cal_cpu_m1_ms * 4.0;

        // Pick crossover M where PCIe H2D + GPU beats CPU (M=1 allowed when PCIe DMA clearly beats CPU!)
        if (stats_.cal_cpu_m1_ms > 0.001) {
            if (stats_.cal_h2d_ms * 1.5 < stats_.cal_cpu_m1_ms) {
                cpu_pcie_threshold_ = 1;
            } else {
                int cross = (int)std::ceil(stats_.cal_h2d_ms / stats_.cal_cpu_m1_ms) + 1;
                cpu_pcie_threshold_ = std::max(2, std::min(8, cross));
            }
        } else {
            cpu_pcie_threshold_ = 3;
        }
    }

    // Minimal low-latency persistent CPU worker pool (P-core pinned)
    void start_pool(const ink::hw::CpuTopology& topo) {
        stop_pool();
        if (num_cpu_threads_ <= 1) {
            worker_act_.resize(1);
            worker_out_.resize(1);
            return;
        }
        worker_act_.resize(num_cpu_threads_);
        worker_out_.resize(num_cpu_threads_);
        pool_stop_ = false;
        pool_gen_ = 0;
        pool_active_workers_ = 0;
        pool_done_count_ = 0;
        for (int i = 1; i < num_cpu_threads_; ++i) {
            int pin_cpu = (!topo.compute_cpus.empty() && i < (int)topo.compute_cpus.size()) ? topo.compute_cpus[i] : -1;
            pool_threads_.emplace_back([this, i, pin_cpu]() {
                if (pin_cpu >= 0) ink::hw::pin_current_thread(pin_cpu);
                uint64_t my_gen = 0;
                for (;;) {
                    std::unique_lock<std::mutex> lk(pool_mu_);
                    pool_cv_.wait(lk, [&]() { return pool_stop_ || pool_gen_ != my_gen; });
                    if (pool_stop_) return;
                    my_gen = pool_gen_;
                    int active_w = pool_active_workers_;
                    auto fn = pool_fn_;
                    lk.unlock();
                    if (i < active_w && fn) fn(i);
                    {
                        std::lock_guard<std::mutex> dlk(pool_mu_);
                        if (++pool_done_count_ == (int)pool_threads_.size()) {
                            pool_done_cv_.notify_one();
                        }
                    }
                }
            });
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            pool_stop_ = true;
        }
        pool_cv_.notify_all();
        for (auto& t : pool_threads_) {
            if (t.joinable()) t.join();
        }
        pool_threads_.clear();
    }

    void run_parallel(int n_workers, const std::function<void(int)>& fn) {
        if (n_workers <= 1 || pool_threads_.empty()) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(pool_mu_);
            pool_fn_ = fn;
            pool_active_workers_ = n_workers;
            pool_done_count_ = 0;
            ++pool_gen_;
        }
        pool_cv_.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lk(pool_mu_);
        pool_done_cv_.wait(lk, [&]() { return pool_done_count_ == (int)pool_threads_.size(); });
    }

    const SafetensorsFile* st_ = nullptr;
    bool active_ = false;
    int num_layers_ = 0, E_ = 0, D_ = 0, inter_ = 0, K_ = 0, max_T_ = 0, max_jobs_ = 0;
    Qwen4ExpertLayout layout_{};
    std::vector<Qwen4ExpertRef> experts_;

    // Tier 1 VRAM
    uint8_t* d_vram_pool_ = nullptr;
    int total_vram_slots_ = 0;
    int num_vram_slots_ = 0;
    std::vector<int> vram_slot_expert_;
    std::vector<uint32_t> vram_slot_freq_;
    std::vector<uint64_t> vram_slot_stamp_;
    std::vector<int> expert_to_vram_slot_;
    uint64_t clock_ = 0;
    uint64_t layer_call_counter_ = 0;

    // Tier 2/3 RAM LRU (optional bounded mode)
    int ram_lru_slots_ = 0;
    std::vector<uint8_t> ram_lru_buf_;
    std::vector<int> ram_lru_slot_expert_;
    std::vector<uint64_t> ram_lru_slot_stamp_;
    std::vector<int> expert_to_ram_slot_;

    // Dispatch & staging buffers
    int32_t* d_job_tokens_ = nullptr;
    int32_t* d_job_slots_ = nullptr;
    float*   d_job_weights_ = nullptr;
    int32_t* d_tok_offsets_ = nullptr;
    float*   d_out_f32_ = nullptr;
    float*   d_cpu_out_f32_ = nullptr;
    float*   d_act_f32_ = nullptr;

    uint8_t*  h_stage_pinned_ = nullptr;
    int32_t*  h_topk_ids_ = nullptr;
    float*    h_topk_weights_ = nullptr;
    uint16_t* h_x_bf16_ = nullptr;
    float*    h_cpu_out_f32_pinned_ = nullptr;

    std::vector<int32_t> h_gpu_toks_, h_gpu_slots_, h_tok_offsets_;
    std::vector<float>   h_gpu_weights_, h_x_f32_, h_cpu_out_f32_;

    // CPU Pool
    int num_cpu_threads_ = 4;
    int cpu_pcie_threshold_ = 3;
    std::vector<std::thread> pool_threads_;
    std::mutex pool_mu_;
    std::condition_variable pool_cv_, pool_done_cv_;
    bool pool_stop_ = false;
    uint64_t pool_gen_ = 0;
    int pool_active_workers_ = 0;
    int pool_done_count_ = 0;
    std::function<void(int)> pool_fn_;
    std::vector<std::vector<float>> worker_act_;
    std::vector<std::vector<float>> worker_out_;

    Qwen4TierStats stats_{};
};

} // namespace ink
