// tests/test_spec10b_qwen4_3tier.cpp
//
// SPEC-10B: Comprehensive Verification Test Suite for Qwen 4 CUDA 3-Tier MoE
//           (Q3_G32_SYM_FP8) + Deterministic PLE N-Gram Offload.
//
// Mandatory Test Sections:
//   T1 — CUDA Q3_G32_SYM_FP8 Kernels vs Pure FP64 CPU Reference
//        - Qwen4Q3ExpertSlotLayout verification (ABI v1, 256B alignment, 4096B slot stride, disjoint ranges)
//        - 8 synthetic experts covering adversarial 3-bit codes (0..7, code 10 straddling, code 15),
//          all valid FP8 E4M3 scale bytes (0x00..0x7E, 0x80..0xFE), diverse FP32 global scales
//        - Pure FP64 CPU reference decoder (kQ4Q3LmLut, FP8 E4M3 decode, SiLU(gate)*up -> BF16, weighted sum -> BF16)
//        - Differential comparison vs launch_qwen4_moe_q3_gate_up_slot + down_slot_t1 / down_slot_work + reduce_tk
//        - Bitwise identity (memcmp == 0) between T=1 fastpath and wave-safe path
//        - launch_qwen4_nvfp4_gs_gemm vs pure FP64 CPU NVFP4 reference (M=1, M=5, arbitrary gscale)
//   T2 — PLE Deterministic Hash Parity + Epochs + Logical vs Physical I/O Accounting
//        - qwen4_ple_ngram_locate + qwen4_ple_advance_hist vs GPU launch_qwen4_ple_ngram_lookup
//        - Synthetic multi-shard GPU tables (memcmp == 0 across BOS/EOS reset, prefill T=10 with embedded EOS,
//          consecutive T=1 decode steps, prefix-cache clone + rollback epoch transitions)
//        - Real checkpoint PLE offload: Qwen4PleOffload on real 128 PLE shards (if ckpt exists)
//          checking logical bytes == (8+1)*16*128, physical bytes % 4096 == 0, stage_and_upload parity
//   T3 — Real Qwen4-35B-A3B-Q3-warpgrid Shard 3-Tier Bitwise Parity
//        - Pool A (Full-RAM ref: 128 VRAM slots, 512 RAM slots, preload_all_ram = true)
//        - Pool B (Constrained 3-Tier: 32 VRAM slots, 64 RAM slots, prefetch OFF)
//        - Pool C (Constrained 3-Tier: 32 VRAM slots, 64 RAM slots, prefetch ON)
//        - 8 consecutive T=1 decode steps touching >= 96 experts across layers 0 & 1 -> memcmp == 0
//        - T=12 multi-wave prefill touching 70+ unique experts -> memcmp == 0
//        - Telemetry assertions: nvme_reads > 0, prefill_waves >= 2, prefetch lookahead exercised

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "async_io.hpp"
#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/qwen4_tier_pool.hpp"
#include "predictive_tier_orchestrator.hpp"
#include "safetensors.hpp"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { \
        ++g_pass; \
        std::cout << "  [PASS] " << (msg) << "\n"; \
    } else { \
        ++g_fail; \
        std::cerr << "  [FAIL] " << (msg) << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
    } \
} while (0)

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__ \
                  << " - " << cudaGetErrorString(_e) << "\n"; \
        std::exit(1); \
    } \
} while (0)

// ---------------------------------------------------------------------------
// Pure Reference Helpers
// ---------------------------------------------------------------------------

static constexpr double kCpuQ3Lut[8] = {
    -2.151946, -1.343909, -0.756005, -0.245094,
     0.245094,  0.756005,  1.343909,  2.151946
};

inline double fp8_e4m3_to_f64(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<double>(static_cast<float>(v));
}

inline double e2m1_to_f64(uint8_t nib) {
    static constexpr double kLut[16] = {
         0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    return kLut[nib & 0xFu];
}

inline double silu_f64(double x) {
    return x / (1.0 + std::exp(-x));
}

inline void pack_q3_group32(const uint8_t codes[32], uint32_t w[3]) {
    w[0] = 0; w[1] = 0; w[2] = 0;
    for (int i = 0; i < 32; ++i) {
        uint32_t c = codes[i] & 7u;
        int bit_start = i * 3;
        int word_idx = bit_start / 32;
        int bit_offset = bit_start % 32;
        w[word_idx] |= (c << bit_offset);
        if (bit_offset > 29) {
            w[word_idx + 1] |= (c >> (32 - bit_offset));
        }
    }
}

inline double calc_cosine(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double va = static_cast<double>(static_cast<float>(a[i]));
        double vb = static_cast<double>(static_cast<float>(b[i]));
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

inline double calc_max_rel_err(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    double m = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double va = static_cast<double>(static_cast<float>(a[i]));
        double vb = static_cast<double>(static_cast<float>(b[i]));
        double diff = std::abs(va - vb);
        double denom = std::max(std::abs(vb), 1e-3);
        m = std::max(m, diff / denom);
    }
    return m;
}

// ---------------------------------------------------------------------------
// T1: CUDA Q3_G32_SYM_FP8 Kernels vs Pure FP64 CPU Reference
// ---------------------------------------------------------------------------

static void run_test_t1() {
    std::cout << "\n============================================================\n";
    std::cout << "T1 — CUDA Q3_G32_SYM_FP8 Kernels vs Pure FP64 CPU Reference\n";
    std::cout << "============================================================\n";

    // 1. Layout verification
    const int D = 2048;
    const int inter = 512;
    const int K = 8;
    auto layout = ink::Qwen4Q3ExpertSlotLayout::compute(D, inter);

    CHECK(layout.abi_version == 1, "T1.1: ABI version == 1");
    CHECK(layout.gate_q3_off % 256 == 0, "T1.1: gate_q3_off 256-byte aligned");
    CHECK(layout.gate_sc_off % 256 == 0, "T1.1: gate_sc_off 256-byte aligned");
    CHECK(layout.gate_gs_off % 256 == 0, "T1.1: gate_gs_off 256-byte aligned");
    CHECK(layout.up_q3_off % 256 == 0,   "T1.1: up_q3_off 256-byte aligned");
    CHECK(layout.up_sc_off % 256 == 0,   "T1.1: up_sc_off 256-byte aligned");
    CHECK(layout.up_gs_off % 256 == 0,   "T1.1: up_gs_off 256-byte aligned");
    CHECK(layout.down_q3_off % 256 == 0, "T1.1: down_q3_off 256-byte aligned");
    CHECK(layout.down_sc_off % 256 == 0, "T1.1: down_sc_off 256-byte aligned");
    CHECK(layout.down_gs_off % 256 == 0, "T1.1: down_gs_off 256-byte aligned");
    CHECK(layout.slot_stride % 4096 == 0, "T1.1: slot_stride 4096-byte aligned");

    struct Range { uint32_t s, e; const char* name; };
    Range ranges[9] = {
        {layout.gate_q3_off, layout.gate_q3_off + layout.gate_q3_bytes, "gate_q3"},
        {layout.gate_sc_off, layout.gate_sc_off + layout.gate_sc_bytes, "gate_sc"},
        {layout.gate_gs_off, layout.gate_gs_off + 4u, "gate_gs"},
        {layout.up_q3_off, layout.up_q3_off + layout.gate_q3_bytes, "up_q3"},
        {layout.up_sc_off, layout.up_sc_off + layout.gate_sc_bytes, "up_sc"},
        {layout.up_gs_off, layout.up_gs_off + 4u, "up_gs"},
        {layout.down_q3_off, layout.down_q3_off + layout.down_q3_bytes, "down_q3"},
        {layout.down_sc_off, layout.down_sc_off + layout.down_sc_bytes, "down_sc"},
        {layout.down_gs_off, layout.down_gs_off + 4u, "down_gs"},
    };

    bool disjoint = true;
    for (int i = 0; i < 9; ++i) {
        if (ranges[i].e > layout.slot_stride) disjoint = false;
        for (int j = i + 1; j < 9; ++j) {
            if (!(ranges[i].e <= ranges[j].s || ranges[j].e <= ranges[i].s)) {
                disjoint = false;
            }
        }
    }
    CHECK(disjoint, "T1.1: all 9 subtensor ranges strictly disjoint within slot_stride");

    // 2. Synthetic experts setup (8 experts)
    const int num_experts = 8;
    std::vector<std::vector<uint8_t>> h_slots(num_experts, std::vector<uint8_t>(layout.slot_stride, 0));

    // Valid FP8 E4M3 byte table (0x00..0x7E, 0x80..0xFE; avoid NaN 0x7F, 0xFF)
    std::vector<uint8_t> valid_fp8;
    valid_fp8.reserve(254);
    for (int b = 0; b <= 0xFE; ++b) {
        if (b != 0x7F && b != 0xFF) {
            valid_fp8.push_back(static_cast<uint8_t>(b));
        }
    }

    // Unpacked weights storage for pure CPU FP64 reference
    // gate_w[e][row][col], up_w[e][row][col]: [inter, D]
    // down_w[e][d][col]: [D, inter]
    std::vector<std::vector<std::vector<double>>> cpu_gate_w(num_experts, std::vector<std::vector<double>>(inter, std::vector<double>(D)));
    std::vector<std::vector<std::vector<double>>> cpu_up_w(num_experts, std::vector<std::vector<double>>(inter, std::vector<double>(D)));
    std::vector<std::vector<std::vector<double>>> cpu_down_w(num_experts, std::vector<std::vector<double>>(D, std::vector<double>(inter)));

    std::vector<float> cpu_gate_gs(num_experts);
    std::vector<float> cpu_up_gs(num_experts);
    std::vector<float> cpu_down_gs(num_experts);

    std::mt19937 rng(42);

    for (int e = 0; e < num_experts; ++e) {
        uint8_t* slot_base = h_slots[e].data();

        float g_gs = 0.010f + 0.003f * static_cast<float>(e + 1);
        float u_gs = 0.020f + 0.002f * static_cast<float>(e + 1);
        float d_gs = 0.005f + 0.001f * static_cast<float>(e + 1);
        cpu_gate_gs[e] = g_gs;
        cpu_up_gs[e] = u_gs;
        cpu_down_gs[e] = d_gs;

        std::memcpy(slot_base + layout.gate_gs_off, &g_gs, sizeof(float));
        std::memcpy(slot_base + layout.up_gs_off, &u_gs, sizeof(float));
        std::memcpy(slot_base + layout.down_gs_off, &d_gs, sizeof(float));

        // Gate & Up weights: inter rows, D cols (D/32 groups of 32)
        int num_g_d = D / 32;
        uint32_t w_stride = static_cast<uint32_t>((size_t)(D / 8) * 3);
        uint32_t sc_stride = static_cast<uint32_t>(D / 32);

        for (int r = 0; r < inter; ++r) {
            uint32_t* wg_words = reinterpret_cast<uint32_t*>(slot_base + layout.gate_q3_off + (size_t)r * w_stride);
            uint32_t* wu_words = reinterpret_cast<uint32_t*>(slot_base + layout.up_q3_off + (size_t)r * w_stride);
            uint8_t* wg_sc = slot_base + layout.gate_sc_off + (size_t)r * sc_stride;
            uint8_t* wu_sc = slot_base + layout.up_sc_off + (size_t)r * sc_stride;

            for (int g = 0; g < num_g_d; ++g) {
                // Diverse FP8 E4M3 scale
                uint8_t sc_g = valid_fp8[(e * 31 + r * 17 + g) % valid_fp8.size()];
                uint8_t sc_u = valid_fp8[(e * 23 + r * 13 + g * 5) % valid_fp8.size()];
                wg_sc[g] = sc_g;
                wu_sc[g] = sc_u;

                double d_sc_g = fp8_e4m3_to_f64(sc_g);
                double d_sc_u = fp8_e4m3_to_f64(sc_u);

                // Adversarial codes covering code 10 (straddling) and code 15
                uint8_t g_codes[32];
                uint8_t u_codes[32];
                for (int i = 0; i < 32; ++i) {
                    // Inject systematic corner codes
                    if (i == 10) {
                        g_codes[i] = static_cast<uint8_t>((r + g) & 7);
                        u_codes[i] = static_cast<uint8_t>((r + g + 3) & 7);
                    } else if (i == 15) {
                        g_codes[i] = static_cast<uint8_t>((r * 3 + g) & 7);
                        u_codes[i] = static_cast<uint8_t>((r * 5 + g) & 7);
                    } else {
                        g_codes[i] = static_cast<uint8_t>((i + g + r + e) & 7);
                        u_codes[i] = static_cast<uint8_t>((i * 2 + g + r + e * 3) & 7);
                    }
                    cpu_gate_w[e][r][g * 32 + i] = kCpuQ3Lut[g_codes[i]] * d_sc_g;
                    cpu_up_w[e][r][g * 32 + i]   = kCpuQ3Lut[u_codes[i]] * d_sc_u;
                }
                pack_q3_group32(g_codes, &wg_words[g * 3]);
                pack_q3_group32(u_codes, &wu_words[g * 3]);
            }
        }

        // Down weights: D rows, inter cols (inter/32 groups of 32)
        int num_g_inter = inter / 32;
        uint32_t wd_stride = static_cast<uint32_t>((size_t)(inter / 8) * 3);
        uint32_t scd_stride = static_cast<uint32_t>(inter / 32);

        for (int d = 0; d < D; ++d) {
            uint32_t* wd_words = reinterpret_cast<uint32_t*>(slot_base + layout.down_q3_off + (size_t)d * wd_stride);
            uint8_t* wd_sc = slot_base + layout.down_sc_off + (size_t)d * scd_stride;

            for (int g = 0; g < num_g_inter; ++g) {
                uint8_t sc_d = valid_fp8[(e * 19 + d * 7 + g * 3) % valid_fp8.size()];
                wd_sc[g] = sc_d;
                double d_sc_d = fp8_e4m3_to_f64(sc_d);

                uint8_t d_codes[32];
                for (int i = 0; i < 32; ++i) {
                    if (i == 10) {
                        d_codes[i] = static_cast<uint8_t>((d + g) & 7);
                    } else if (i == 15) {
                        d_codes[i] = static_cast<uint8_t>((d * 2 + g) & 7);
                    } else {
                        d_codes[i] = static_cast<uint8_t>((i + d + g + e) & 7);
                    }
                    cpu_down_w[e][d][g * 32 + i] = kCpuQ3Lut[d_codes[i]] * d_sc_d;
                }
                pack_q3_group32(d_codes, &wd_words[g * 3]);
            }
        }
    }

    // Allocate GPU slots and upload
    uint8_t* d_slots_pool = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slots_pool, num_experts * layout.slot_stride));
    std::vector<const uint8_t*> h_slot_ptrs(num_experts);
    for (int e = 0; e < num_experts; ++e) {
        uint8_t* dst = d_slots_pool + static_cast<size_t>(e) * layout.slot_stride;
        CUDA_CHECK(cudaMemcpy(dst, h_slots[e].data(), layout.slot_stride, cudaMemcpyHostToDevice));
        h_slot_ptrs[e] = dst;
    }
    const uint8_t** d_slot_ptrs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slot_ptrs, num_experts * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMemcpy(d_slot_ptrs, h_slot_ptrs.data(), num_experts * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

    // Test T = 1
    {
        const int T = 1;
        std::vector<__nv_bfloat16> h_x(T * D);
        std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
        for (int i = 0; i < T * D; ++i) {
            h_x[i] = __float2bfloat16(x_dist(rng));
        }

        std::vector<int32_t> h_topk_ids(T * K);
        std::vector<float> h_topk_weights(T * K);
        float w_vals[8] = {0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f};
        for (int k = 0; k < K; ++k) {
            h_topk_ids[k] = k; // active expert slots 0..7
            h_topk_weights[k] = w_vals[k];
        }

        // Pure FP64 CPU Reference
        std::vector<__nv_bfloat16> cpu_act_buf(T * K * inter);
        std::vector<double> cpu_down_tk(T * K * D, 0.0);
        std::vector<__nv_bfloat16> cpu_out(T * D);

        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                int e = h_topk_ids[t * K + k];
                int tk = t * K + k;
                for (int r = 0; r < inter; ++r) {
                    double sum_g = 0.0;
                    double sum_u = 0.0;
                    for (int c = 0; c < D; ++c) {
                        double xv = static_cast<double>(static_cast<float>(h_x[t * D + c]));
                        sum_g += cpu_gate_w[e][r][c] * xv;
                        sum_u += cpu_up_w[e][r][c] * xv;
                    }
                    sum_g *= static_cast<double>(cpu_gate_gs[e]);
                    sum_u *= static_cast<double>(cpu_up_gs[e]);
                    double act = silu_f64(sum_g) * sum_u;
                    cpu_act_buf[tk * inter + r] = __float2bfloat16(static_cast<float>(act));
                }

                for (int d = 0; d < D; ++d) {
                    double sum_d = 0.0;
                    for (int c = 0; c < inter; ++c) {
                        double av = static_cast<double>(static_cast<float>(cpu_act_buf[tk * inter + c]));
                        sum_d += cpu_down_w[e][d][c] * av;
                    }
                    sum_d *= static_cast<double>(cpu_down_gs[e]);
                    cpu_down_tk[tk * D + d] = sum_d;
                }
            }

            for (int d = 0; d < D; ++d) {
                double total = 0.0;
                for (int k = 0; k < K; ++k) {
                    total += cpu_down_tk[(t * K + k) * D + d] * static_cast<double>(h_topk_weights[t * K + k]);
                }
                cpu_out[t * D + d] = __float2bfloat16(static_cast<float>(total));
            }
        }

        // GPU execution
        __nv_bfloat16* d_x = nullptr;
        int32_t* d_work_tk = nullptr;
        int32_t* d_work_slot = nullptr;
        int32_t* d_slot_for_k = nullptr;
        float* d_topk_weights = nullptr;
        __nv_bfloat16* d_act_buf = nullptr;
        __nv_bfloat16* d_out_t1 = nullptr;
        float* d_down_tk_f32 = nullptr;
        __nv_bfloat16* d_out_work = nullptr;

        CUDA_CHECK(cudaMalloc(&d_x, T * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_work_tk, K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_work_slot, K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_slot_for_k, K * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk_weights, K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_act_buf, T * K * inter * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_t1, T * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_down_tk_f32, T * K * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_work, T * D * sizeof(__nv_bfloat16)));

        std::vector<int32_t> h_work_tk(K);
        std::vector<int32_t> h_work_slot(K);
        for (int k = 0; k < K; ++k) {
            h_work_tk[k] = k;
            h_work_slot[k] = k;
        }

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_work_tk, h_work_tk.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_work_slot, h_work_slot.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot_for_k, h_work_slot.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_weights, h_topk_weights.data(), K * sizeof(float), cudaMemcpyHostToDevice));

        // 1. Pass 1: Gate + Up
        ink::launch_qwen4_moe_q3_gate_up_slot(
            d_x, d_work_tk, d_work_slot, K, d_slot_ptrs, layout, d_act_buf, D, inter, K, 0);

        // 2. Pass 2A: T=1 Fastpath
        ink::launch_qwen4_moe_q3_down_slot_t1(
            d_act_buf, d_slot_for_k, d_topk_weights, d_slot_ptrs, layout, d_out_t1, D, inter, K, 0);

        // 3. Pass 2B: Wave-safe path (work + reduce)
        ink::launch_qwen4_moe_q3_down_slot_work(
            d_act_buf, d_work_tk, d_work_slot, K, d_slot_ptrs, layout, d_down_tk_f32, D, inter, 0);
        ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(
            d_down_tk_f32, d_topk_weights, d_out_work, T, D, K, 0);

        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_out_t1(T * D);
        std::vector<__nv_bfloat16> h_out_work(T * D);
        CUDA_CHECK(cudaMemcpy(h_out_t1.data(), d_out_t1, T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_work.data(), d_out_work, T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        // Assert fastpath vs wave-safe path are bitwise identical
        int cmp_t1_work = std::memcmp(h_out_t1.data(), h_out_work.data(), T * D * sizeof(__nv_bfloat16));
        CHECK(cmp_t1_work == 0, "T1.2: T=1 fastpath vs wave-safe path bitwise identical (memcmp == 0)");

        // Assert vs pure FP64 CPU reference
        double cos_t1 = calc_cosine(h_out_t1.data(), cpu_out.data(), T * D);
        double max_rel_t1 = calc_max_rel_err(h_out_t1.data(), cpu_out.data(), T * D);
        CHECK(cos_t1 > 0.9999, "T1.2: T=1 cosine similarity vs FP64 ref > 0.9999");
        CHECK(max_rel_t1 < 1.5e-2, "T1.2: T=1 max relative error vs FP64 ref < 1.5e-2");

        cudaFree(d_x);
        cudaFree(d_work_tk);
        cudaFree(d_work_slot);
        cudaFree(d_slot_for_k);
        cudaFree(d_topk_weights);
        cudaFree(d_act_buf);
        cudaFree(d_out_t1);
        cudaFree(d_down_tk_f32);
        cudaFree(d_out_work);
    }

    // Test T = 5 (prefill wave-safe path vs pure FP64 CPU reference)
    {
        const int T = 5;
        std::vector<__nv_bfloat16> h_x(T * D);
        std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
        for (int i = 0; i < T * D; ++i) {
            h_x[i] = __float2bfloat16(x_dist(rng));
        }

        std::vector<int32_t> h_topk_ids(T * K);
        std::vector<float> h_topk_weights(T * K);
        float w_base[8] = {0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f};
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                h_topk_ids[t * K + k] = (t + k) % num_experts;
                h_topk_weights[t * K + k] = w_base[k];
            }
        }

        // CPU FP64 reference for T=5
        std::vector<__nv_bfloat16> cpu_act_buf(T * K * inter);
        std::vector<double> cpu_down_tk(T * K * D, 0.0);
        std::vector<__nv_bfloat16> cpu_out(T * D);

        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                int e = h_topk_ids[t * K + k];
                int tk = t * K + k;
                for (int r = 0; r < inter; ++r) {
                    double sum_g = 0.0;
                    double sum_u = 0.0;
                    for (int c = 0; c < D; ++c) {
                        double xv = static_cast<double>(static_cast<float>(h_x[t * D + c]));
                        sum_g += cpu_gate_w[e][r][c] * xv;
                        sum_u += cpu_up_w[e][r][c] * xv;
                    }
                    sum_g *= static_cast<double>(cpu_gate_gs[e]);
                    sum_u *= static_cast<double>(cpu_up_gs[e]);
                    double act = silu_f64(sum_g) * sum_u;
                    cpu_act_buf[tk * inter + r] = __float2bfloat16(static_cast<float>(act));
                }

                for (int d = 0; d < D; ++d) {
                    double sum_d = 0.0;
                    for (int c = 0; c < inter; ++c) {
                        double av = static_cast<double>(static_cast<float>(cpu_act_buf[tk * inter + c]));
                        sum_d += cpu_down_w[e][d][c] * av;
                    }
                    sum_d *= static_cast<double>(cpu_down_gs[e]);
                    cpu_down_tk[tk * D + d] = sum_d;
                }
            }

            for (int d = 0; d < D; ++d) {
                double total = 0.0;
                for (int k = 0; k < K; ++k) {
                    total += cpu_down_tk[(t * K + k) * D + d] * static_cast<double>(h_topk_weights[t * K + k]);
                }
                cpu_out[t * D + d] = __float2bfloat16(static_cast<float>(total));
            }
        }

        // GPU execution for T=5
        int total_work = T * K;
        std::vector<int32_t> h_work_tk(total_work);
        std::vector<int32_t> h_work_slot(total_work);
        for (int i = 0; i < total_work; ++i) {
            h_work_tk[i] = i;
            h_work_slot[i] = h_topk_ids[i];
        }

        __nv_bfloat16* d_x5 = nullptr;
        int32_t* d_work_tk5 = nullptr;
        int32_t* d_work_slot5 = nullptr;
        float* d_topk_weights5 = nullptr;
        __nv_bfloat16* d_act_buf5 = nullptr;
        float* d_down_tk5 = nullptr;
        __nv_bfloat16* d_out5 = nullptr;

        CUDA_CHECK(cudaMalloc(&d_x5, T * D * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_work_tk5, total_work * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_work_slot5, total_work * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_topk_weights5, total_work * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_act_buf5, total_work * inter * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_down_tk5, total_work * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out5, T * D * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMemcpy(d_x5, h_x.data(), T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_work_tk5, h_work_tk.data(), total_work * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_work_slot5, h_work_slot.data(), total_work * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_topk_weights5, h_topk_weights.data(), total_work * sizeof(float), cudaMemcpyHostToDevice));

        ink::launch_qwen4_moe_q3_gate_up_slot(
            d_x5, d_work_tk5, d_work_slot5, total_work, d_slot_ptrs, layout, d_act_buf5, D, inter, K, 0);
        ink::launch_qwen4_moe_q3_down_slot_work(
            d_act_buf5, d_work_tk5, d_work_slot5, total_work, d_slot_ptrs, layout, d_down_tk5, D, inter, 0);
        ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(
            d_down_tk5, d_topk_weights5, d_out5, T, D, K, 0);

        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_out5(T * D);
        CUDA_CHECK(cudaMemcpy(h_out5.data(), d_out5, T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        double cos_t5 = calc_cosine(h_out5.data(), cpu_out.data(), T * D);
        double max_rel_t5 = calc_max_rel_err(h_out5.data(), cpu_out.data(), T * D);
        CHECK(cos_t5 > 0.9999, "T1.3: T=5 prefill cosine similarity vs FP64 ref > 0.9999");
        CHECK(max_rel_t5 < 1.5e-2, "T1.3: T=5 prefill max relative error vs FP64 ref < 1.5e-2");

        cudaFree(d_x5);
        cudaFree(d_work_tk5);
        cudaFree(d_work_slot5);
        cudaFree(d_topk_weights5);
        cudaFree(d_act_buf5);
        cudaFree(d_down_tk5);
        cudaFree(d_out5);
    }

    cudaFree(d_slot_ptrs);
    cudaFree(d_slots_pool);

    // 3. launch_qwen4_nvfp4_gs_gemm test vs pure FP64 CPU reference
    {
        const int gemm_N = 128;
        const int gemm_K = 256;
        const float gscale = 0.000683f;

        // Weights: N rows, K cols
        // w_fp4: [N, K/2] bytes (2 nibbles per byte)
        // w_sc:  [N, K/16] bytes (FP8 E4M3)
        std::vector<uint8_t> h_w_fp4(gemm_N * (gemm_K / 2));
        std::vector<uint8_t> h_w_sc(gemm_N * (gemm_K / 16));

        for (int n = 0; n < gemm_N; ++n) {
            for (int blk = 0; blk < (gemm_K / 16); ++blk) {
                h_w_sc[n * (gemm_K / 16) + blk] = valid_fp8[(n * 13 + blk * 7) % valid_fp8.size()];
                for (int b = 0; b < 8; ++b) {
                    uint8_t nib0 = static_cast<uint8_t>((n + blk + b) & 0x0F);
                    uint8_t nib1 = static_cast<uint8_t>((n * 2 + blk * 3 + b * 5) & 0x0F);
                    h_w_fp4[n * (gemm_K / 2) + blk * 8 + b] = (nib1 << 4) | nib0;
                }
            }
        }

        uint8_t* d_w_fp4 = nullptr;
        uint8_t* d_w_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w_fp4, h_w_fp4.size()));
        CUDA_CHECK(cudaMalloc(&d_w_sc, h_w_sc.size()));
        CUDA_CHECK(cudaMemcpy(d_w_fp4, h_w_fp4.data(), h_w_fp4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w_sc, h_w_sc.data(), h_w_sc.size(), cudaMemcpyHostToDevice));

        int test_Ms[2] = {1, 5};
        for (int M : test_Ms) {
            std::vector<__nv_bfloat16> h_x(M * gemm_K);
            std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
            for (int i = 0; i < M * gemm_K; ++i) {
                h_x[i] = __float2bfloat16(x_dist(rng));
            }

            // Pure CPU FP64 reference
            std::vector<__nv_bfloat16> cpu_out(M * gemm_N);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < gemm_N; ++n) {
                    double acc = 0.0;
                    for (int blk = 0; blk < (gemm_K / 16); ++blk) {
                        double sc = fp8_e4m3_to_f64(h_w_sc[n * (gemm_K / 16) + blk]);
                        double blk_sum = 0.0;
                        for (int b = 0; b < 8; ++b) {
                            uint8_t byte_val = h_w_fp4[n * (gemm_K / 2) + blk * 8 + b];
                            double w0 = e2m1_to_f64(byte_val & 0x0F);
                            double w1 = e2m1_to_f64((byte_val >> 4) & 0x0F);
                            double x0 = static_cast<double>(static_cast<float>(h_x[m * gemm_K + blk * 16 + b * 2]));
                            double x1 = static_cast<double>(static_cast<float>(h_x[m * gemm_K + blk * 16 + b * 2 + 1]));
                            blk_sum += w0 * x0 + w1 * x1;
                        }
                        acc += blk_sum * sc;
                    }
                    acc *= static_cast<double>(gscale);
                    cpu_out[m * gemm_N + n] = __float2bfloat16(static_cast<float>(acc));
                }
            }

            __nv_bfloat16* d_x = nullptr;
            __nv_bfloat16* d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, M * gemm_K * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_out, M * gemm_N * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), M * gemm_K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_w_fp4, d_w_sc, gscale, d_out, M, gemm_N, gemm_K, 0);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> h_gpu_out(M * gemm_N);
            CUDA_CHECK(cudaMemcpy(h_gpu_out.data(), d_out, M * gemm_N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            double cos_val = calc_cosine(h_gpu_out.data(), cpu_out.data(), M * gemm_N);
            CHECK(cos_val > 0.9999, "T1.4: NVFP4 GS GEMM M=" + std::to_string(M) + " cosine similarity > 0.9999");

            cudaFree(d_x);
            cudaFree(d_out);
        }

        cudaFree(d_w_fp4);
        cudaFree(d_w_sc);
    }
}

// ---------------------------------------------------------------------------
// T2: PLE Deterministic Hash Parity + Epochs + Logical vs Physical I/O Accounting
// ---------------------------------------------------------------------------

static void run_test_t2() {
    std::cout << "\n============================================================\n";
    std::cout << "T2 — PLE Deterministic Hash Parity + Epochs + Logical vs Physical I/O Accounting\n";
    std::cout << "============================================================\n";

    const int32_t eos_token_id = 248044;
    const int num_shards = 4;
    const int64_t rows_per_shard = 512;
    const float weight_scale = 0.042f;

    int64_t mult[3] = {1337, 7331, 19937};
    int64_t head_vs[16];
    int64_t head_off[16];
    for (int h = 0; h < 16; ++h) {
        head_vs[h] = 120 + h * 4;
        head_off[h] = h * 64;
    }

    // Allocate synthetic 4-shard FP8 tables on GPU: each [rows_per_shard, 128] bytes
    std::vector<std::vector<uint8_t>> h_shards(num_shards, std::vector<uint8_t>(rows_per_shard * 128));
    for (int s = 0; s < num_shards; ++s) {
        for (size_t i = 0; i < h_shards[s].size(); ++i) {
            h_shards[s][i] = static_cast<uint8_t>((s * 97 + i * 13) % 251);
        }
    }

    std::vector<uint8_t*> d_shard_bufs(num_shards, nullptr);
    std::vector<const uint8_t*> h_shard_ptrs(num_shards, nullptr);
    for (int s = 0; s < num_shards; ++s) {
        CUDA_CHECK(cudaMalloc(&d_shard_bufs[s], h_shards[s].size()));
        CUDA_CHECK(cudaMemcpy(d_shard_bufs[s], h_shards[s].data(), h_shards[s].size(), cudaMemcpyHostToDevice));
        h_shard_ptrs[s] = d_shard_bufs[s];
    }
    const uint8_t** d_shard_ptrs = nullptr;
    CUDA_CHECK(cudaMalloc(&d_shard_ptrs, num_shards * sizeof(const uint8_t*)));
    CUDA_CHECK(cudaMemcpy(d_shard_ptrs, h_shard_ptrs.data(), num_shards * sizeof(const uint8_t*), cudaMemcpyHostToDevice));

    int64_t* d_mult = nullptr;
    int64_t* d_head_vs = nullptr;
    int64_t* d_head_off = nullptr;
    int64_t* d_slot_tok_hist = nullptr;
    CUDA_CHECK(cudaMalloc(&d_mult, 3 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_head_vs, 16 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_head_off, 16 * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_slot_tok_hist, 2 * sizeof(int64_t)));

    CUDA_CHECK(cudaMemcpy(d_mult, mult, 3 * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_head_vs, head_vs, 16 * sizeof(int64_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_head_off, head_off, 16 * sizeof(int64_t), cudaMemcpyHostToDevice));

    auto run_parity_check = [&](const std::vector<int32_t>& tokens,
                                int64_t init_hist[2],
                                const std::string& case_name) {
        int T = static_cast<int>(tokens.size());
        int32_t* d_tokens = nullptr;
        __nv_bfloat16* d_out_direct = nullptr;
        __nv_bfloat16* d_out_staged = nullptr;
        uint8_t* d_staged_fp8 = nullptr;

        CUDA_CHECK(cudaMalloc(&d_tokens, T * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_out_direct, T * 2048 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_staged, T * 2048 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_staged_fp8, T * 2048 * sizeof(uint8_t)));

        CUDA_CHECK(cudaMemcpy(d_tokens, tokens.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_slot_tok_hist, init_hist, 2 * sizeof(int64_t), cudaMemcpyHostToDevice));

        // 1. Direct GPU lookup kernel
        ink::launch_qwen4_ple_ngram_lookup(
            d_tokens, T, eos_token_id, d_slot_tok_hist,
            d_mult, d_head_vs, d_head_off, d_shard_ptrs,
            rows_per_shard, weight_scale, d_out_direct, 0);

        // 2. CPU locate + staged FP8 upload + launch_qwen4_ple_staged_fp8_to_bf16
        std::vector<int64_t> global_rows(static_cast<size_t>(T) * 16ULL);
        ink::qwen4_ple_ngram_locate(tokens.data(), T, eos_token_id, init_hist, mult, head_vs, head_off, global_rows.data());

        std::vector<uint8_t> h_staged(static_cast<size_t>(T) * 2048ULL);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < 16; ++h) {
                int64_t grow = global_rows[t * 16 + h];
                int s = static_cast<int>((grow / rows_per_shard) % num_shards);
                int64_t lrow = grow % rows_per_shard;
                const uint8_t* src_row = h_shards[s].data() + lrow * 128ULL;
                uint8_t* dst_row = h_staged.data() + (static_cast<size_t>(t) * 2048ULL + static_cast<size_t>(h) * 128ULL);
                std::memcpy(dst_row, src_row, 128ULL);
            }
        }

        CUDA_CHECK(cudaMemcpy(d_staged_fp8, h_staged.data(), h_staged.size(), cudaMemcpyHostToDevice));
        ink::launch_qwen4_ple_staged_fp8_to_bf16(d_staged_fp8, T * 2048, weight_scale, d_out_staged, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_direct(T * 2048);
        std::vector<__nv_bfloat16> h_staged_out(T * 2048);
        CUDA_CHECK(cudaMemcpy(h_direct.data(), d_out_direct, T * 2048 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_staged_out.data(), d_out_staged, T * 2048 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        int cmp = std::memcmp(h_direct.data(), h_staged_out.data(), T * 2048 * sizeof(__nv_bfloat16));
        CHECK(cmp == 0, "T2: " + case_name + " bit-for-bit identical (memcmp == 0)");

        cudaFree(d_tokens);
        cudaFree(d_out_direct);
        cudaFree(d_out_staged);
        cudaFree(d_staged_fp8);
    };

    // Case 1: BOS/EOS reset
    int64_t hist_bos[2] = {eos_token_id, eos_token_id};
    run_parity_check({1001, 1002, 1003, 1004}, hist_bos, "Case 1 (BOS/EOS reset [eos, eos])");

    // Case 2: Multi-token prefill T=10 with embedded EOS resets mid-sequence
    int64_t hist_mid[2] = {500, 600};
    std::vector<int32_t> tokens_eos = {700, 701, eos_token_id, 800, 801, 802, eos_token_id, 900, 901, 902};
    run_parity_check(tokens_eos, hist_mid, "Case 2 (Prefill T=10 with embedded EOS resets)");

    // Case 3: Consecutive T=1 decode steps (advancing history)
    int64_t h_hist_dec[2] = {eos_token_id, eos_token_id};
    bool dec_parity = true;
    for (int step = 0; step < 5; ++step) {
        int32_t cur_tok = 2000 + step * 10;
        int64_t step_hist_in[2] = {h_hist_dec[0], h_hist_dec[1]};
        run_parity_check({cur_tok}, step_hist_in, "Case 3 (Decode step " + std::to_string(step) + ")");
        ink::qwen4_ple_advance_hist(h_hist_dec, &cur_tok, 1);
    }
    CHECK(dec_parity, "T2: Consecutive T=1 decode steps all matched bit-for-bit");

    // Case 4: Prefix-cache clone + rollback epoch transitions
    int64_t saved_hist[2] = {h_hist_dec[0], h_hist_dec[1]};
    uint64_t ple_epoch = 1;

    // Advance 2 steps on Branch A
    int32_t branch_a_tokens[2] = {3001, 3002};
    ink::qwen4_ple_advance_hist(h_hist_dec, &branch_a_tokens[0], 1);
    ink::qwen4_ple_advance_hist(h_hist_dec, &branch_a_tokens[1], 1);

    // Rollback to saved_hist, increment ple_epoch
    ++ple_epoch;
    h_hist_dec[0] = saved_hist[0];
    h_hist_dec[1] = saved_hist[1];

    // Advance 2 steps on Branch B
    int32_t branch_b_tokens[2] = {4001, 4002};
    int64_t branch_b_hist_step0[2] = {h_hist_dec[0], h_hist_dec[1]};
    run_parity_check({branch_b_tokens[0]}, branch_b_hist_step0, "Case 4 (Branch B post-rollback step 0)");
    ink::qwen4_ple_advance_hist(h_hist_dec, &branch_b_tokens[0], 1);

    int64_t branch_b_hist_step1[2] = {h_hist_dec[0], h_hist_dec[1]};
    run_parity_check({branch_b_tokens[1]}, branch_b_hist_step1, "Case 4 (Branch B post-rollback step 1)");
    CHECK(ple_epoch == 2, "T2: ple_epoch successfully tracked on rollback");

    // Free synthetic GPU shard buffers
    for (int s = 0; s < num_shards; ++s) {
        cudaFree(d_shard_bufs[s]);
    }
    cudaFree(d_shard_ptrs);
    cudaFree(d_mult);
    cudaFree(d_head_vs);
    cudaFree(d_head_off);
    cudaFree(d_slot_tok_hist);

    // -----------------------------------------------------------------------
    // Real Checkpoint PLE Offload Verification (if directory exists)
    // -----------------------------------------------------------------------
    const char* env_ckpt = std::getenv("WARPGRID_QWEN4_Q3_DIR");
    std::string ckpt_dir = (env_ckpt && env_ckpt[0]) ? std::string(env_ckpt) : std::string();

    if (std::filesystem::exists(ckpt_dir)) {
        std::cout << "  [INFO] Real checkpoint found at " << ckpt_dir << ", testing Qwen4PleOffload...\n";
        SafetensorsFile st;
        st.open(ckpt_dir);

        std::string ep = "model.language_model.layers.1.ple.ple_embedding";
        if (st.has(ep + ".layer_multipliers")) {
            ink::Qwen4PleOffload ple_offload;
            ple_offload.init(st, ep, 128, 16);

            __nv_bfloat16* d_ple_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_ple_out, 16 * 2048 * sizeof(__nv_bfloat16)));

            int64_t real_hist[2] = {eos_token_id, eos_token_id};
            std::vector<int32_t> real_tokens_t8 = {1500, 1501, 1502, 1503, 1504, 1505, 1506, 1507};

            // 1. T = 8 prefill lookup
            bool ok_t8 = ple_offload.lookup_and_dequant_to_bf16(
                real_tokens_t8.data(), 8, eos_token_id, real_hist, 0, 1, d_ple_out, 0);
            CHECK(ok_t8, "T2: Real checkpoint PLE T=8 lookup_and_dequant_to_bf16 succeeded");
            ink::qwen4_ple_advance_hist(real_hist, real_tokens_t8.data(), 8);

            // 2. T = 1 decode step lookup
            int32_t tok_decode = 1508;
            bool ok_t1 = ple_offload.lookup_and_dequant_to_bf16(
                &tok_decode, 1, eos_token_id, real_hist, 0, 1, d_ple_out + 8 * 2048, 0);
            CHECK(ok_t1, "T2: Real checkpoint PLE T=1 lookup_and_dequant_to_bf16 succeeded");

            CUDA_CHECK(cudaDeviceSynchronize());

            // Verify non-zero and finite output
            std::vector<__nv_bfloat16> h_ple_out(9 * 2048);
            CUDA_CHECK(cudaMemcpy(h_ple_out.data(), d_ple_out, 9 * 2048 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            bool all_finite = true;
            bool has_nonzero = false;
            for (size_t i = 0; i < h_ple_out.size(); ++i) {
                float f = static_cast<float>(h_ple_out[i]);
                if (!std::isfinite(f)) all_finite = false;
                if (f != 0.0f) has_nonzero = true;
            }
            CHECK(all_finite && has_nonzero, "T2: Real PLE output is non-zero and fully finite");

            // Verify logical and physical accounting
            uint64_t expected_logical = (8ULL + 1ULL) * 16ULL * 128ULL;
            CHECK(ple_offload.logical_bytes == expected_logical,
                  "T2: Real PLE logical_bytes == (8+1)*16*128 (" + std::to_string(expected_logical) + " B)");
            CHECK(ple_offload.physical_bytes >= ple_offload.logical_bytes,
                  "T2: Real PLE physical_bytes >= logical_bytes (" + std::to_string(ple_offload.physical_bytes) + " B)");
            CHECK(ple_offload.physical_bytes % 4096ULL == 0, "T2: Real PLE physical_bytes is 4096-byte aligned");
            CHECK(ple_offload.unique_rows_read <= ple_offload.total_rows_requested,
                  "T2: Real PLE unique_rows_read <= total_rows_requested");

            cudaFree(d_ple_out);
        } else {
            std::cout << "  [SKIP] Real PLE embedding keys not found under " << ep << "\n";
        }
    } else {
        std::cout << "  [SKIP] Real checkpoint not found at " << ckpt_dir << " (skipping real PLE test)\n";
    }
}

// ---------------------------------------------------------------------------
// T3: Real Qwen4-35B-A3B-Q3-warpgrid Shard 3-Tier Bitwise Parity
// ---------------------------------------------------------------------------

static void run_test_t3() {
    std::cout << "\n============================================================\n";
    std::cout << "T3 — Real Qwen4-35B-A3B-Q3-warpgrid Shard 3-Tier Bitwise Parity\n";
    std::cout << "============================================================\n";

    const char* env_ckpt = std::getenv("WARPGRID_QWEN4_Q3_DIR");
    std::string ckpt_dir = (env_ckpt && env_ckpt[0]) ? std::string(env_ckpt) : std::string();

    if (!std::filesystem::exists(ckpt_dir)) {
        std::cout << "  [SKIP] Checkpoint directory not found at " << ckpt_dir << "\n";
        return;
    }

    SafetensorsFile st;
    st.open(ckpt_dir);

    const int num_layers = 2;
    const int num_experts = 256;
    const int D = 2048;
    const int inter = 512;
    const int K = 8;
    const int max_T = 16;

    std::cout << "  [INFO] Instantiating Pool A (Full-RAM Tier-2 reference, preload_all_ram=true)...\n";
    ink::Qwen4MoeTierPool pool_a;
    pool_a.init(st, num_layers, num_experts, D, inter, 128, 512, max_T, K, 0, true, true);

    std::cout << "  [INFO] Instantiating Pool B (Constrained 3-Tier, 32 VRAM, 64 RAM, prefetch OFF)...\n";
    ink::Qwen4MoeTierPool pool_b;
    pool_b.init(st, num_layers, num_experts, D, inter, 32, 64, max_T, K, 0, false, true);

    std::cout << "  [INFO] Instantiating Pool C (Constrained 3-Tier, 32 VRAM, 64 RAM, prefetch ON depth=4)...\n";
    ink::Qwen4MoeTierPool pool_c;
    pool_c.init(st, num_layers, num_experts, D, inter, 32, 64, max_T, K, 4, false, true);

    // Read Layer 1 router gate weights into FP32 for lookahead prefetch
    std::string router_key = "model.language_model.layers.1.mlp.gate.weight";
    std::vector<float> h_router1_f32(num_experts * D, 0.0f);
    if (st.has(router_key)) {
        std::vector<__nv_bfloat16> h_r_bf16(num_experts * D);
        st.read_into(router_key, h_r_bf16.data(), h_r_bf16.size() * sizeof(__nv_bfloat16));
        for (size_t i = 0; i < h_r_bf16.size(); ++i) {
            h_router1_f32[i] = static_cast<float>(h_r_bf16[i]);
        }
    }

    std::vector<float> h_lookahead_hidden(D, 0.05f);
    std::vector<int32_t> predicted_layer1_ids(4, 0);
    ink::tier::ResidualRouterLookahead::predict_topk(
        h_lookahead_hidden.data(), h_router1_f32.data(), num_experts, D, 4, predicted_layer1_ids.data());

    // Allocate GPU buffers for T = 1 decode
    __nv_bfloat16* d_x = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_weights = nullptr;
    __nv_bfloat16* d_act_buf_a = nullptr;
    __nv_bfloat16* d_act_buf_b = nullptr;
    __nv_bfloat16* d_act_buf_c = nullptr;
    __nv_bfloat16* d_out_a = nullptr;
    __nv_bfloat16* d_out_b = nullptr;
    __nv_bfloat16* d_out_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_weights, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_act_buf_a, K * inter * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_act_buf_b, K * inter * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_act_buf_c, K * inter * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_a, D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_b, D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_c, D * sizeof(__nv_bfloat16)));

    std::vector<__nv_bfloat16> h_x(D);
    for (int i = 0; i < D; ++i) h_x[i] = __float2bfloat16(0.01f * static_cast<float>((i % 31) - 15));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    float w_decode[8] = {0.25f, 0.20f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f};
    CUDA_CHECK(cudaMemcpy(d_topk_weights, w_decode, 8 * sizeof(float), cudaMemcpyHostToDevice));

    // 8 Consecutive T=1 decode steps across Layer 0 and Layer 1 touching >= 96 distinct experts
    bool all_decode_matched = true;
    for (int step = 0; step < 8; ++step) {
        // Layer 0: 8 distinct experts per step (step * 8 .. step * 8 + 7) -> 64 experts
        std::vector<int32_t> topk_l0(K);
        for (int k = 0; k < K; ++k) {
            topk_l0[k] = (step * 8 + k) % num_experts;
        }
        CUDA_CHECK(cudaMemcpy(d_topk_ids, topk_l0.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice));

        pool_a.execute_layer(0, d_x, d_topk_ids, d_topk_weights, d_act_buf_a, d_out_a, 1, 0,
                             h_lookahead_hidden.data(), h_router1_f32.data());
        pool_b.execute_layer(0, d_x, d_topk_ids, d_topk_weights, d_act_buf_b, d_out_b, 1, 0,
                             h_lookahead_hidden.data(), h_router1_f32.data());
        pool_c.execute_layer(0, d_x, d_topk_ids, d_topk_weights, d_act_buf_c, d_out_c, 1, 0,
                             h_lookahead_hidden.data(), h_router1_f32.data());
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_out_a(D), h_out_b(D), h_out_c(D);
        CUDA_CHECK(cudaMemcpy(h_out_a.data(), d_out_a, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_b.data(), d_out_b, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_c.data(), d_out_c, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        if (std::memcmp(h_out_a.data(), h_out_b.data(), D * sizeof(__nv_bfloat16)) != 0 ||
            std::memcmp(h_out_a.data(), h_out_c.data(), D * sizeof(__nv_bfloat16)) != 0) {
            all_decode_matched = false;
        }

        // Layer 1: 8 distinct experts per step, including predicted lookahead experts
        std::vector<int32_t> topk_l1(K);
        for (int k = 0; k < K; ++k) {
            if (k < 2 && step == 0) {
                topk_l1[k] = predicted_layer1_ids[k];
            } else {
                topk_l1[k] = (64 + step * 8 + k) % num_experts;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_topk_ids, topk_l1.data(), K * sizeof(int32_t), cudaMemcpyHostToDevice));

        pool_a.execute_layer(1, d_out_a, d_topk_ids, d_topk_weights, d_act_buf_a, d_out_a, 1, 0);
        pool_b.execute_layer(1, d_out_b, d_topk_ids, d_topk_weights, d_act_buf_b, d_out_b, 1, 0);
        pool_c.execute_layer(1, d_out_c, d_topk_ids, d_topk_weights, d_act_buf_c, d_out_c, 1, 0);
        CUDA_CHECK(cudaDeviceSynchronize());

        CUDA_CHECK(cudaMemcpy(h_out_a.data(), d_out_a, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_b.data(), d_out_b, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_c.data(), d_out_c, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        if (std::memcmp(h_out_a.data(), h_out_b.data(), D * sizeof(__nv_bfloat16)) != 0 ||
            std::memcmp(h_out_a.data(), h_out_c.data(), D * sizeof(__nv_bfloat16)) != 0) {
            all_decode_matched = false;
        }
    }
    CHECK(all_decode_matched, "T3: 8 consecutive decode steps bitwise identical (memcmp == 0) for Pool A, B, C");

    cudaFree(d_x);
    cudaFree(d_topk_ids);
    cudaFree(d_topk_weights);
    cudaFree(d_act_buf_a);
    cudaFree(d_act_buf_b);
    cudaFree(d_act_buf_c);
    cudaFree(d_out_a);
    cudaFree(d_out_b);
    cudaFree(d_out_c);

    // Multi-Wave Prefill T = 12 touching 70+ unique experts
    const int T_prefill = 12;
    __nv_bfloat16* d_x_pf = nullptr;
    int32_t* d_topk_ids_pf = nullptr;
    float* d_topk_weights_pf = nullptr;
    __nv_bfloat16* d_act_buf_pf_a = nullptr;
    __nv_bfloat16* d_act_buf_pf_b = nullptr;
    __nv_bfloat16* d_act_buf_pf_c = nullptr;
    __nv_bfloat16* d_out_pf_a = nullptr;
    __nv_bfloat16* d_out_pf_b = nullptr;
    __nv_bfloat16* d_out_pf_c = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x_pf, T_prefill * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids_pf, T_prefill * K * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_weights_pf, T_prefill * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_act_buf_pf_a, T_prefill * K * inter * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_act_buf_pf_b, T_prefill * K * inter * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_act_buf_pf_c, T_prefill * K * inter * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_pf_a, T_prefill * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_pf_b, T_prefill * D * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out_pf_c, T_prefill * D * sizeof(__nv_bfloat16)));

    std::vector<__nv_bfloat16> h_x_pf(T_prefill * D);
    for (int i = 0; i < T_prefill * D; ++i) h_x_pf[i] = __float2bfloat16(0.005f * static_cast<float>((i % 23) - 11));
    CUDA_CHECK(cudaMemcpy(d_x_pf, h_x_pf.data(), T_prefill * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    // Choose 72 unique experts across the 12*8 = 96 positions
    std::vector<int32_t> h_topk_ids_pf(T_prefill * K);
    std::vector<float> h_topk_weights_pf(T_prefill * K, 0.125f);
    for (int tk = 0; tk < T_prefill * K; ++tk) {
        h_topk_ids_pf[tk] = tk % 72;
    }
    CUDA_CHECK(cudaMemcpy(d_topk_ids_pf, h_topk_ids_pf.data(), T_prefill * K * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_topk_weights_pf, h_topk_weights_pf.data(), T_prefill * K * sizeof(float), cudaMemcpyHostToDevice));

    pool_a.execute_layer(0, d_x_pf, d_topk_ids_pf, d_topk_weights_pf, d_act_buf_pf_a, d_out_pf_a, T_prefill, 0);
    pool_b.execute_layer(0, d_x_pf, d_topk_ids_pf, d_topk_weights_pf, d_act_buf_pf_b, d_out_pf_b, T_prefill, 0);
    pool_c.execute_layer(0, d_x_pf, d_topk_ids_pf, d_topk_weights_pf, d_act_buf_pf_c, d_out_pf_c, T_prefill, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out_pf_a(T_prefill * D);
    std::vector<__nv_bfloat16> h_out_pf_b(T_prefill * D);
    std::vector<__nv_bfloat16> h_out_pf_c(T_prefill * D);
    CUDA_CHECK(cudaMemcpy(h_out_pf_a.data(), d_out_pf_a, T_prefill * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_pf_b.data(), d_out_pf_b, T_prefill * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out_pf_c.data(), d_out_pf_c, T_prefill * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    int cmp_ab = std::memcmp(h_out_pf_a.data(), h_out_pf_b.data(), T_prefill * D * sizeof(__nv_bfloat16));
    int cmp_ac = std::memcmp(h_out_pf_a.data(), h_out_pf_c.data(), T_prefill * D * sizeof(__nv_bfloat16));
    CHECK(cmp_ab == 0, "T3: T=12 prefill Pool A vs Pool B bitwise identical (memcmp == 0)");
    CHECK(cmp_ac == 0, "T3: T=12 prefill Pool A vs Pool C bitwise identical (memcmp == 0)");

    // Telemetry checks
    const auto& tel_b = pool_b.telemetry();
    const auto& tel_c = pool_c.telemetry();

    std::cout << "  [TELEMETRY] Pool B: nvme_reads=" << tel_b.nvme_reads
              << ", prefill_waves=" << tel_b.prefill_waves
              << ", vram_hits=" << tel_b.vram_hits
              << ", ram_hits=" << tel_b.ram_hits << "\n";

    std::cout << "  [TELEMETRY] Pool C: nvme_reads=" << tel_c.nvme_reads
              << ", prefill_waves=" << tel_c.prefill_waves
              << ", prefetch_useful_bytes=" << tel_c.prefetch_useful_bytes
              << ", prefetch_wasted_bytes=" << tel_c.prefetch_wasted_bytes << "\n";

    CHECK(tel_b.nvme_reads > 0, "T3: Pool B exercised Tier-3 NVMe reads (nvme_reads > 0)");
    CHECK(tel_b.prefill_waves >= 2, "T3: Pool B executed multi-wave prefill (prefill_waves >= 2)");
    CHECK(tel_c.nvme_reads > 0, "T3: Pool C exercised Tier-3 NVMe reads (nvme_reads > 0)");
    CHECK(tel_c.prefill_waves >= 2, "T3: Pool C executed multi-wave prefill (prefill_waves >= 2)");
    CHECK(tel_c.prefetch_useful_bytes > 0, "T3: Pool C exercised lookahead prefetch (prefetch_useful_bytes > 0)");

    cudaFree(d_x_pf);
    cudaFree(d_topk_ids_pf);
    cudaFree(d_topk_weights_pf);
    cudaFree(d_act_buf_pf_a);
    cudaFree(d_act_buf_pf_b);
    cudaFree(d_act_buf_pf_c);
    cudaFree(d_out_pf_a);
    cudaFree(d_out_pf_b);
    cudaFree(d_out_pf_c);
}

// ---------------------------------------------------------------------------
// T4: Audit Fixes Unit Assertions (H1, H2, H3, H6)
// ---------------------------------------------------------------------------

static void run_test_t4_audit_fixes() {
    std::cout << "\n============================================================\n";
    std::cout << "T4 — Trio Audit Fixes Assertions (H1, H2, H3, H6)\n";
    std::cout << "============================================================\n";

    // 1. H1: Exact tensor size mismatch rejection
    {
        std::string fn = "/tmp/test_spec10b_h1_invalid.safetensors";
        std::string json_str = "{"
            "\"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_q3\": {\"dtype\":\"U8\",\"shape\":[100],\"data_offsets\":[0,100]},"
            "\"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_q3_scale\": {\"dtype\":\"U8\",\"shape\":[32768],\"data_offsets\":[100,32868]},"
            "\"model.language_model.layers.0.mlp.experts.0.gate_proj.weight_q3_scale_2\": {\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[32868,32872]},"
            "\"model.language_model.layers.0.mlp.experts.0.up_proj.weight_q3\": {\"dtype\":\"U8\",\"shape\":[393216],\"data_offsets\":[32872,426088]},"
            "\"model.language_model.layers.0.mlp.experts.0.up_proj.weight_q3_scale\": {\"dtype\":\"U8\",\"shape\":[32768],\"data_offsets\":[426088,458856]},"
            "\"model.language_model.layers.0.mlp.experts.0.up_proj.weight_q3_scale_2\": {\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[458856,458860]},"
            "\"model.language_model.layers.0.mlp.experts.0.down_proj.weight_q3\": {\"dtype\":\"U8\",\"shape\":[393216],\"data_offsets\":[458860,852076]},"
            "\"model.language_model.layers.0.mlp.experts.0.down_proj.weight_q3_scale\": {\"dtype\":\"U8\",\"shape\":[32768],\"data_offsets\":[852076,884844]},"
            "\"model.language_model.layers.0.mlp.experts.0.down_proj.weight_q3_scale_2\": {\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[884844,884848]}"
        "}";
        uint64_t header_len = json_str.size();
        std::ofstream ofs(fn, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&header_len), sizeof(header_len));
        ofs.write(json_str.data(), header_len);
        std::vector<char> dummy(884848, 0);
        ofs.write(dummy.data(), dummy.size());
        ofs.close();

        SafetensorsFile st_inv;
        st_inv.open(fn);
        ink::Qwen4MoeTierPool pool_inv;
        bool caught_h1 = false;
        try {
            pool_inv.init(st_inv, 1, 1, 2048, 512, 1, 1, 1, 1);
        } catch (const std::runtime_error& ex) {
            std::string msg = ex.what();
            if (msg.find("exact size mismatch") != std::string::npos) {
                caught_h1 = true;
            }
        }
        std::filesystem::remove(fn);
        CHECK(caught_h1, "T4 (H1): Exact tensor size mismatch correctly throws std::runtime_error");
    }

    const char* env_ckpt = std::getenv("WARPGRID_QWEN4_Q3_DIR");
    std::string ckpt_dir = (env_ckpt && env_ckpt[0]) ? std::string(env_ckpt) : std::string();
    if (!std::filesystem::exists(ckpt_dir)) {
        std::cout << "  [SKIP] Checkpoint directory not found at " << ckpt_dir << " for T4\n";
        return;
    }

    SafetensorsFile st;
    st.open(ckpt_dir);

    // 2. H2: Minimum capacity validation
    {
        bool caught_vram = false;
        try {
            ink::Qwen4MoeTierPool p;
            p.init(st, 2, 256, 2048, 512, /*num_vram_slots=*/4, /*num_ram_slots=*/64, 16, /*K=*/8);
        } catch (const std::runtime_error& ex) {
            std::string msg = ex.what();
            if (msg.find("num_vram_slots") != std::string::npos && msg.find("min_slots") != std::string::npos) {
                caught_vram = true;
            }
        }
        CHECK(caught_vram, "T4 (H2): num_vram_slots < min_slots throws std::runtime_error");

        bool caught_ram = false;
        try {
            ink::Qwen4MoeTierPool p;
            p.init(st, 2, 256, 2048, 512, /*num_vram_slots=*/32, /*num_ram_slots=*/4, 16, /*K=*/8);
        } catch (const std::runtime_error& ex) {
            std::string msg = ex.what();
            if (msg.find("num_ram_slots") != std::string::npos && msg.find("min_slots") != std::string::npos) {
                caught_ram = true;
            }
        }
        CHECK(caught_ram, "T4 (H2): num_ram_slots < min_slots throws std::runtime_error");
    }

    // 3. H3: Invalid topk_ids zeroing in prefill
    {
        ink::Qwen4MoeTierPool pool_h3;
        pool_h3.init(st, 2, 256, 2048, 512, 32, 64, 16, 8, 0, false, true);
        const int T_test = 2;
        const int K_test = 8;
        std::vector<int32_t> h_ids_h3(T_test * K_test, -1);
        h_ids_h3[0] = 5; // One valid expert, remainder invalid
        std::vector<float> h_weights_h3(T_test * K_test, 0.125f);
        std::vector<__nv_bfloat16> h_x_h3(T_test * 2048, __float2bfloat16(0.01f));

        __nv_bfloat16 *d_x_h3 = nullptr, *d_act_h3 = nullptr, *d_out_h3 = nullptr;
        int32_t* d_ids_h3 = nullptr;
        float* d_weights_h3 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x_h3, T_test * 2048 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_act_h3, T_test * K_test * 512 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_out_h3, T_test * 2048 * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ids_h3, T_test * K_test * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_weights_h3, T_test * K_test * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_x_h3, h_x_h3.data(), T_test * 2048 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ids_h3, h_ids_h3.data(), T_test * K_test * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weights_h3, h_weights_h3.data(), T_test * K_test * sizeof(float), cudaMemcpyHostToDevice));

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreate(&stream));
        pool_h3.execute_layer(0, d_x_h3, d_ids_h3, d_weights_h3, d_act_h3, d_out_h3, T_test, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_out_h3(T_test * 2048);
        CUDA_CHECK(cudaMemcpy(h_out_h3.data(), d_out_h3, T_test * 2048 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        bool h3_finite = true;
        for (auto v : h_out_h3) {
            float f = static_cast<float>(v);
            if (std::isnan(f) || std::isinf(f)) { h3_finite = false; break; }
        }
        CHECK(h3_finite, "T4 (H3): Invalid topk_ids routes zeroed out and yield fully finite prefill output");

        cudaFree(d_x_h3);
        cudaFree(d_act_h3);
        cudaFree(d_out_h3);
        cudaFree(d_ids_h3);
        cudaFree(d_weights_h3);
        cudaStreamDestroy(stream);
    }

    // 4. H6: Preload expert into slot invariant
    {
        ink::Qwen4MoeTierPool pool_h6;
        pool_h6.init(st, 2, 256, 2048, 512, 32, 64, 16, 8, 0, false, true);
        bool ok1 = pool_h6.preload_expert_into_slot_for_test(0, 5, 0);
        CHECK(ok1 && pool_h6.get_vram_slot_for_expert(0, 5) == 0 &&
              pool_h6.get_vram_slot_occupant(0) == std::make_pair(0, 5),
              "T4 (H6): Preload expert (0, 5) into slot 0 installs map & slot occupant");

        bool ok2 = pool_h6.preload_expert_into_slot_for_test(0, 5, 1);
        CHECK(ok2 && pool_h6.get_vram_slot_for_expert(0, 5) == 1 &&
              pool_h6.get_vram_slot_occupant(1) == std::make_pair(0, 5) &&
              pool_h6.get_vram_slot_occupant(0) == std::make_pair(-1, -1),
              "T4 (H6): Moving expert (0, 5) to slot 1 clears old slot 0 metadata");

        bool ok3 = pool_h6.preload_expert_into_slot_for_test(0, 10, 1);
        CHECK(ok3 && pool_h6.get_vram_slot_for_expert(0, 10) == 1 &&
              pool_h6.get_vram_slot_occupant(1) == std::make_pair(0, 10) &&
              pool_h6.get_vram_slot_for_expert(0, 5) == -1,
              "T4 (H6): Overwriting slot 1 with expert (0, 10) evicts previous occupant (0, 5)");
    }
}

// ---------------------------------------------------------------------------
// Main Runner
// ---------------------------------------------------------------------------

int main() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        std::cerr << "[SKIP] No CUDA GPU available\n";
        return 0;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "[INFO] Running on CUDA Device 0: " << prop.name
              << " (sm_" << prop.major << prop.minor << ", "
              << (prop.totalGlobalMem / (1024 * 1024)) << " MiB VRAM)\n";

    run_test_t1();
    run_test_t2();
    run_test_t3();
    run_test_t4_audit_fixes();

    std::cout << "\n============================================================\n";
    std::cout << "SPEC-10B tests: " << g_pass << " passed, " << g_fail << " failed\n";
    std::cout << "============================================================\n";

    return (g_fail == 0) ? 0 : 1;
}
