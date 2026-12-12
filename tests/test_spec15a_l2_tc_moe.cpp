// tests/test_spec15a_l2_tc_moe.cpp
//
// SPEC-15A Verification Suite (NVIDIA Ada sm_89 L2-Hot TC MoE + Dual-GScale U8 Stacking):
//   T1 - L2-hot 4 MiB single-address Q3_G32 -> FP16/BF16 dequant + cublasGemmEx CUBLAS_COMPUTE_32F
//        vs exact SIMT grouped reference (straddling codes, skewed cnt 1..33, M_pad multiple of 8,
//        distinct gate_gs/up_gs/down_gs, NaN-safe FP16 activation clamp).
//   T2 - Qwen4MoeTierPool end-to-end mixed TC + SIMT waves on real Qwen4-35B-A3B-Q3 shard:
//        - FP16 & BF16 vs SIMT exact ref (cos > 0.9999) with both tc_exp > 0 and simt_exp > 0
//        - Multi-tile M > 256 (T=300 routed to 1 expert -> exercises kMaxTcTileM=256 tiling)
//        - T=1 decode & MoeTcDtype::OFF remain 100% BIT-IDENTICAL (memcmp == 0)
//   T3 - Phase 15A.3 Dual-GScale U8 NVFP4 stacked launch (split_row > 0, gs1 != gs2):
//        100% BIT-IDENTICAL (memcmp == 0) to two separate single-gscale launches (M=1 and M=5).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/qwen4_tier_pool.hpp"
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

#define CUBLAS_CHECK(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__ \
                  << " - status=" << (int)_s << "\n"; \
        std::exit(1); \
    } \
} while (0)

static void compare_bf16_vecs(const std::vector<__nv_bfloat16>& ref,
                              const std::vector<__nv_bfloat16>& got,
                              double& out_cos, double& out_rms_rel, double& out_max_abs,
                              bool& out_all_finite) {
    double dot = 0.0, nr = 0.0, ng = 0.0, err2 = 0.0;
    out_max_abs = 0.0;
    out_all_finite = true;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = static_cast<double>(__bfloat162float(ref[i]));
        double g = static_cast<double>(__bfloat162float(got[i]));
        if (!std::isfinite(g)) out_all_finite = false;
        dot += r * g;
        nr += r * r;
        ng += g * g;
        double d = std::abs(g - r);
        if (d > out_max_abs) out_max_abs = d;
        err2 += d * d;
    }
    out_cos = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
    out_rms_rel = std::sqrt(err2 / std::max(1e-12, nr));
}

// ---------------------------------------------------------------------------
// T1: L2-Hot 4 MiB Single-Address Q3 TC Kernels vs SIMT Exact Reference
// ---------------------------------------------------------------------------
static void test_t1_l2_hot_q3_tc_kernels(cublasHandle_t cublas, cudaStream_t stream) {
    std::cout << "\n=== T1: SPEC-15A.2 L2-Hot 4 MiB Q3 TC (FP16 & BF16) vs SIMT Exact ===\n";
    const int D = 2048;
    const int inter = 512;
    const int K = 8;
    const int T = 36;
    const int num_slots = 4;
    const int total_tk = T * K;

    auto layout = ink::Qwen4Q3ExpertSlotLayout::compute(D, inter);
    std::mt19937 rng(1501);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<uint8_t> h_pool((size_t)num_slots * layout.slot_stride, 0);
    for (int s = 0; s < num_slots; ++s) {
        uint8_t* base = h_pool.data() + (size_t)s * layout.slot_stride;
        for (size_t i = 0; i < layout.gate_q3_bytes; ++i) base[layout.gate_q3_off + i] = (uint8_t)byte_dist(rng);
        for (size_t i = 0; i < layout.gate_q3_bytes; ++i) base[layout.up_q3_off + i]   = (uint8_t)byte_dist(rng);
        for (size_t i = 0; i < layout.down_q3_bytes; ++i) base[layout.down_q3_off + i] = (uint8_t)byte_dist(rng);
        auto fill_sc = [&](size_t off, size_t len) {
            for (size_t i = 0; i < len; ++i) {
                uint8_t b = (uint8_t)(0x18 + (rng() % 0x34));
                if (rng() & 1) b |= 0x80;
                base[off + i] = b;
            }
        };
        fill_sc(layout.gate_sc_off, layout.gate_sc_bytes);
        fill_sc(layout.up_sc_off, layout.gate_sc_bytes);
        fill_sc(layout.down_sc_off, layout.down_sc_bytes);
        float gs_g = 0.008f + 0.003f * s;
        float gs_u = 0.015f + 0.002f * s;
        float gs_d = 0.012f + 0.004f * s;
        std::memcpy(base + layout.gate_gs_off, &gs_g, sizeof(float));
        std::memcpy(base + layout.up_gs_off, &gs_u, sizeof(float));
        std::memcpy(base + layout.down_gs_off, &gs_d, sizeof(float));
    }

    std::vector<__nv_bfloat16> h_x((size_t)T * D);
    for (auto& v : h_x) v = __float2bfloat16(x_dist(rng));

    // Skewed counts across 4 slots to test non-multiples of 8 (e.g. 5, 13, 33, 237)
    std::vector<std::vector<int32_t>> by_slot(num_slots);
    std::vector<float> h_topk_w(total_tk);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int tk = t * K + k;
            int slot = (tk < 5) ? 0 : (tk < 18 ? 1 : (tk < 51 ? 2 : 3));
            by_slot[slot].push_back(tk);
            h_topk_w[tk] = 0.05f + 0.02f * ((t + k) % 7);
        }
    }
    std::vector<int32_t> h_work_tk;
    std::vector<int4> h_grp_meta;
    std::vector<std::tuple<int, int, int>> spans;
    for (int s = 0; s < num_slots; ++s) {
        int start = (int)h_work_tk.size();
        for (int32_t tk : by_slot[s]) h_work_tk.push_back(tk);
        int cnt = (int)by_slot[s].size();
        spans.push_back({s, start, cnt});
        for (int off = 0; off < cnt; off += 8) {
            h_grp_meta.push_back(make_int4(s, start + off, std::min(8, cnt - off), 0));
        }
    }

    uint8_t* d_pool = nullptr;
    const uint8_t** d_slot_ptrs = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_act_ref = nullptr, *d_out_ref = nullptr, *d_out_tc = nullptr;
    float *d_down_ref = nullptr, *d_down_tc = nullptr, *d_topk_w = nullptr;
    int32_t* d_work_tk = nullptr;
    int4* d_grp_meta = nullptr;

    void *d_tc_w = nullptr, *d_tc_x = nullptr, *d_tc_act = nullptr;
    float *d_tc_gu_f32 = nullptr, *d_tc_down_f32 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_pool, h_pool.size()));
    CUDA_CHECK(cudaMalloc(&d_slot_ptrs, sizeof(uint8_t*) * num_slots));
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * T * D));
    CUDA_CHECK(cudaMalloc(&d_act_ref, sizeof(__nv_bfloat16) * total_tk * inter));
    CUDA_CHECK(cudaMalloc(&d_down_ref, sizeof(float) * total_tk * D));
    CUDA_CHECK(cudaMalloc(&d_down_tc, sizeof(float) * total_tk * D));
    CUDA_CHECK(cudaMalloc(&d_out_ref, sizeof(__nv_bfloat16) * T * D));
    CUDA_CHECK(cudaMalloc(&d_out_tc, sizeof(__nv_bfloat16) * T * D));
    CUDA_CHECK(cudaMalloc(&d_topk_w, sizeof(float) * total_tk));
    CUDA_CHECK(cudaMalloc(&d_work_tk, sizeof(int32_t) * total_tk));
    CUDA_CHECK(cudaMalloc(&d_grp_meta, sizeof(int4) * h_grp_meta.size()));

    constexpr int kTileM = 256;
    CUDA_CHECK(cudaMalloc(&d_tc_w, (size_t)2 * inter * D * 2));
    CUDA_CHECK(cudaMalloc(&d_tc_x, (size_t)kTileM * D * 2));
    CUDA_CHECK(cudaMalloc(&d_tc_gu_f32, (size_t)kTileM * 2 * inter * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tc_act, (size_t)kTileM * inter * 2));
    CUDA_CHECK(cudaMalloc(&d_tc_down_f32, (size_t)kTileM * D * sizeof(float)));

    std::vector<const uint8_t*> h_slot_ptrs(num_slots);
    for (int s = 0; s < num_slots; ++s) h_slot_ptrs[s] = d_pool + (size_t)s * layout.slot_stride;
    CUDA_CHECK(cudaMemcpyAsync(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_slot_ptrs, h_slot_ptrs.data(), sizeof(uint8_t*) * num_slots, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), sizeof(__nv_bfloat16) * T * D, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_topk_w.data(), sizeof(float) * total_tk, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_work_tk, h_work_tk.data(), sizeof(int32_t) * total_tk, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_grp_meta, h_grp_meta.data(), sizeof(int4) * h_grp_meta.size(), cudaMemcpyHostToDevice, stream));

    // Exact SIMT grouped reference
    ink::launch_qwen4_moe_q3_gate_up_grouped(
        d_x, d_work_tk, d_grp_meta, (int)h_grp_meta.size(), d_slot_ptrs, layout, d_act_ref, D, inter, K, stream);
    ink::launch_qwen4_moe_q3_down_grouped(
        d_act_ref, d_work_tk, d_grp_meta, (int)h_grp_meta.size(), d_slot_ptrs, layout, d_down_ref, D, inter, stream);
    ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(d_down_ref, d_topk_w, d_out_ref, T, D, K, stream);

    std::vector<__nv_bfloat16> h_out_ref((size_t)T * D);
    CUDA_CHECK(cudaMemcpyAsync(h_out_ref.data(), d_out_ref, h_out_ref.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto run_tc_mode = [&](bool to_fp16, const char* label, double& rms_out) {
        CUDA_CHECK(cudaMemsetAsync(d_down_tc, 0, sizeof(float) * total_tk * D, stream));
        const cudaDataType_t dt16 = to_fp16 ? CUDA_R_16F : CUDA_R_16BF;
        const float alpha = 1.0f, beta = 0.0f;
        for (auto [slot, start, cnt] : spans) {
            for (int off = 0; off < cnt; off += kTileM) {
                int tile = std::min(kTileM, cnt - off);
                int M_pad = ((tile + 7) / 8) * 8;
                ink::launch_qwen4_dequant_q3_gate_up_slot(d_slot_ptrs, slot, layout, d_tc_w, D, inter, to_fp16, stream);
                ink::launch_qwen4_moe_tc_gather_x(d_x, d_work_tk, start + off, tile, M_pad, d_tc_x, D, K, to_fp16, stream);
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, 2 * inter, M_pad, D, &alpha,
                    d_tc_w, dt16, D, d_tc_x, dt16, D, &beta,
                    d_tc_gu_f32, CUDA_R_32F, 2 * inter, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                ink::launch_qwen4_moe_tc_swiglu_f32(
                    d_tc_gu_f32, d_slot_ptrs, slot, layout, tile, M_pad, inter, to_fp16, d_tc_act, stream);
                ink::launch_qwen4_dequant_q3_down_slot(d_slot_ptrs, slot, layout, d_tc_w, D, inter, to_fp16, stream);
                CUBLAS_CHECK(cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N, D, M_pad, inter, &alpha,
                    d_tc_w, dt16, inter, d_tc_act, dt16, inter, &beta,
                    d_tc_down_f32, CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                ink::launch_qwen4_moe_tc_scatter_down_f32(
                    d_tc_down_f32, d_work_tk, start + off, tile, d_slot_ptrs, slot, layout, d_down_tc, D, stream);
            }
        }
        ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(d_down_tc, d_topk_w, d_out_tc, T, D, K, stream);
        std::vector<__nv_bfloat16> h_out_tc((size_t)T * D);
        CUDA_CHECK(cudaMemcpyAsync(h_out_tc.data(), d_out_tc, h_out_tc.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        double cos_sim = 0.0, rms_rel = 0.0, max_abs = 0.0;
        bool finite = false;
        compare_bf16_vecs(h_out_ref, h_out_tc, cos_sim, rms_rel, max_abs, finite);
        rms_out = rms_rel;
        std::cout << "    " << label << ": cos=" << cos_sim << " rms_rel=" << rms_rel << " max_abs=" << max_abs << "\n";
        CHECK(finite && cos_sim > 0.9999 && rms_rel < 1e-2,
              std::string(label) + ": matches exact SIMT Q3 reference (cos > 0.9999, rms_rel < 1e-2)");
    };

    double rms_fp16 = 0.0, rms_bf16 = 0.0;
    run_tc_mode(true,  "L2-hot Q3 TC FP16_FP32ACC", rms_fp16);
    run_tc_mode(false, "L2-hot Q3 TC BF16_FP32ACC", rms_bf16);
    CHECK(rms_fp16 <= rms_bf16 * 1.10, "T1: FP16 Q3 TC accuracy >= BF16 Q3 TC (11-bit vs 8-bit significand)");

    CUDA_CHECK(cudaFree(d_pool));
    CUDA_CHECK(cudaFree(d_slot_ptrs));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_act_ref));
    CUDA_CHECK(cudaFree(d_down_ref));
    CUDA_CHECK(cudaFree(d_down_tc));
    CUDA_CHECK(cudaFree(d_out_ref));
    CUDA_CHECK(cudaFree(d_out_tc));
    CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_work_tk));
    CUDA_CHECK(cudaFree(d_grp_meta));
    CUDA_CHECK(cudaFree(d_tc_w));
    CUDA_CHECK(cudaFree(d_tc_x));
    CUDA_CHECK(cudaFree(d_tc_gu_f32));
    CUDA_CHECK(cudaFree(d_tc_act));
    CUDA_CHECK(cudaFree(d_tc_down_f32));
}

// ---------------------------------------------------------------------------
// T2: Qwen4MoeTierPool Mixed TC + SIMT + Multi-Tile (T=300) on Real Qwen4 Shard
// ---------------------------------------------------------------------------
static void test_t2_tier_pool_tc_integration(cublasHandle_t cublas, cudaStream_t stream) {
    std::cout << "\n=== T2: SPEC-15A.2 Qwen4MoeTierPool Mixed TC + SIMT + Multi-Tile (Real Shard) ===\n";
    const char* env_dir = std::getenv("WARPGRID_QWEN4_Q3_DIR");
    const std::string model_dir = (env_dir && env_dir[0]) ? std::string(env_dir) : std::string();
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/model.safetensors.index.json")) {
        std::cout << "  [SKIP] Set WARPGRID_QWEN4_Q3_DIR to run real-shard T2/T7 tests\n";
        return;
    }

    SafetensorsFile st;
    st.open(model_dir);

    const int D = 2048;
    const int inter = 512;
    const int K = 8;
    const int max_T = 300;
    const int num_experts = 256;

    ink::Qwen4MoeTierPool pool_off, pool_fp16, pool_bf16;
    pool_off.init(st, 2, num_experts, D, inter, 128, 512, max_T, K, 0, true, true,
                  ink::Qwen4MoeTierPool::MoeTcDtype::OFF, 8);
    pool_fp16.init(st, 2, num_experts, D, inter, 128, 512, max_T, K, 0, true, true,
                   ink::Qwen4MoeTierPool::MoeTcDtype::FP16, 8);
    pool_bf16.init(st, 2, num_experts, D, inter, 128, 512, max_T, K, 0, true, true,
                   ink::Qwen4MoeTierPool::MoeTcDtype::BF16, 8);

    std::mt19937 rng(1502);
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::vector<__nv_bfloat16> h_x((size_t)max_T * D);
    for (auto& v : h_x) v = __float2bfloat16(x_dist(rng));

    __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out_off = nullptr, *d_out_fp16 = nullptr, *d_out_bf16 = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_w = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * max_T * D));
    CUDA_CHECK(cudaMalloc(&d_act, sizeof(__nv_bfloat16) * max_T * K * inter));
    CUDA_CHECK(cudaMalloc(&d_out_off, sizeof(__nv_bfloat16) * max_T * D));
    CUDA_CHECK(cudaMalloc(&d_out_fp16, sizeof(__nv_bfloat16) * max_T * D));
    CUDA_CHECK(cudaMalloc(&d_out_bf16, sizeof(__nv_bfloat16) * max_T * D));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, sizeof(int32_t) * max_T * K));
    CUDA_CHECK(cudaMalloc(&d_topk_w, sizeof(float) * max_T * K));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), sizeof(__nv_bfloat16) * max_T * D, cudaMemcpyHostToDevice, stream));

    // Part A: T=48 mixed wave (some experts >= 8 tokens -> TC, some < 8 tokens -> SIMT)
    {
        const int T = 48;
        std::vector<int32_t> h_ids(T * K);
        std::vector<float> h_w(T * K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                // k < 4 routed to hot experts 0..15 (>= 12 tokens each -> TC);
                // k >= 4 spread across 16..143 (1..3 tokens each -> SIMT fallback)
                h_ids[t * K + k] = (k < 4) ? ((t + k * 4) % 16) : (16 + ((t * 4 + k) % 128));
                h_w[t * K + k] = 0.05f + 0.02f * k;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids.data(), sizeof(int32_t) * T * K, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_w.data(), sizeof(float) * T * K, cudaMemcpyHostToDevice, stream));

        pool_off.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out_off, T, stream, nullptr, nullptr, cublas);
        pool_fp16.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out_fp16, T, stream, nullptr, nullptr, cublas);
        pool_bf16.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out_bf16, T, stream, nullptr, nullptr, cublas);

        std::vector<__nv_bfloat16> o_off(T * D), o_fp16(T * D), o_bf16(T * D);
        CUDA_CHECK(cudaMemcpyAsync(o_off.data(), d_out_off, o_off.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(o_fp16.data(), d_out_fp16, o_fp16.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(o_bf16.data(), d_out_bf16, o_bf16.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        double c1 = 0, r1 = 0, m1 = 0, c2 = 0, r2 = 0, m2 = 0;
        bool f1 = false, f2 = false;
        compare_bf16_vecs(o_off, o_fp16, c1, r1, m1, f1);
        compare_bf16_vecs(o_off, o_bf16, c2, r2, m2, f2);
        std::cout << "    Real shard T=48 FP16: cos=" << c1 << " rms_rel=" << r1 << " tc=" << pool_fp16.telemetry().tc_experts_executed
                  << " simt=" << pool_fp16.telemetry().simt_experts_executed << "\n";
        std::cout << "    Real shard T=48 BF16: cos=" << c2 << " rms_rel=" << r2 << "\n";
        CHECK(f1 && c1 > 0.9999 && r1 < 1e-2, "T2.1: Real shard mixed TC+SIMT FP16 matches exact SIMT (cos > 0.9999)");
        CHECK(f2 && c2 > 0.9999 && r2 < 1.5e-2, "T2.1: Real shard mixed TC+SIMT BF16 matches exact SIMT (cos > 0.9999)");
        CHECK(pool_fp16.telemetry().tc_experts_executed > 0 && pool_fp16.telemetry().simt_experts_executed > 0,
              "T2.1: Both TC and SIMT fallback paths exercised in the same wave");
        CHECK(pool_off.telemetry().tc_experts_executed == 0, "T2.1: MoeTcDtype::OFF runs 100% exact SIMT");
    }

    // Part B: Multi-tile M > 256 (T=300 tokens all hitting expert 0 -> exercises 256 + 44 tiling)
    {
        const int T = 300;
        std::vector<int32_t> h_ids(T * K);
        std::vector<float> h_w(T * K, 0.125f);
        for (int t = 0; t < T; ++t) {
            h_ids[t * K + 0] = 0; // 300 tokens on expert 0 (> kMaxTcTileM=256!)
            for (int k = 1; k < K; ++k) h_ids[t * K + k] = k;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids.data(), sizeof(int32_t) * T * K, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_w.data(), sizeof(float) * T * K, cudaMemcpyHostToDevice, stream));

        pool_off.execute_layer(1, d_x, d_topk_ids, d_topk_w, d_act, d_out_off, T, stream, nullptr, nullptr, cublas);
        pool_fp16.execute_layer(1, d_x, d_topk_ids, d_topk_w, d_act, d_out_fp16, T, stream, nullptr, nullptr, cublas);

        std::vector<__nv_bfloat16> o_off(T * D), o_fp16(T * D);
        CUDA_CHECK(cudaMemcpyAsync(o_off.data(), d_out_off, o_off.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(o_fp16.data(), d_out_fp16, o_fp16.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        double c1 = 0, r1 = 0, m1 = 0;
        bool f1 = false;
        compare_bf16_vecs(o_off, o_fp16, c1, r1, m1, f1);
        std::cout << "    Real shard T=300 (multi-tile >256) FP16: cos=" << c1 << " rms_rel=" << r1 << "\n";
        CHECK(f1 && c1 > 0.9999 && r1 < 1e-2, "T2.2: Multi-tile TC (300 tokens/expert > 256) matches SIMT exact");
    }

    // Part C: T=1 decode must remain 100% BIT-IDENTICAL across OFF / FP16 / BF16
    {
        std::vector<int32_t> h_ids = {0, 3, 7, 11, 25, 42, 88, 129};
        std::vector<float> h_w = {0.22f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.07f, 0.05f};
        CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids.data(), sizeof(int32_t) * K, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_w.data(), sizeof(float) * K, cudaMemcpyHostToDevice, stream));

        pool_off.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out_off, 1, stream, nullptr, nullptr, cublas);
        pool_fp16.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out_fp16, 1, stream, nullptr, nullptr, cublas);
        pool_bf16.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out_bf16, 1, stream, nullptr, nullptr, cublas);

        std::vector<uint16_t> o_off(D), o_fp16(D), o_bf16(D);
        CUDA_CHECK(cudaMemcpyAsync(o_off.data(), d_out_off, D * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(o_fp16.data(), d_out_fp16, D * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(o_bf16.data(), d_out_bf16, D * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CHECK(std::memcmp(o_off.data(), o_fp16.data(), D * 2) == 0 &&
              std::memcmp(o_off.data(), o_bf16.data(), D * 2) == 0,
              "T2.3: T=1 decode remains 100% BIT-IDENTICAL (memcmp == 0) regardless of moe_tc_dtype");
    }

    // Part D (T7 / H1 regression): execute_layer on stream_b must restore cublas handle's prior stream_a
    {
        cudaStream_t stream_b = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking));
        CUBLAS_CHECK(cublasSetStream(cublas, stream));

        std::vector<int32_t> h_tk16(16 * K);
        std::vector<float> h_tw16(16 * K);
        for (int t = 0; t < 16; ++t) {
            for (int k = 0; k < K; ++k) {
                h_tk16[t * K + k] = k; // 16 tokens/expert >= thresh=8 -> exercises TC path
                h_tw16[t * K + k] = 1.0f / K;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_tk16.data(), sizeof(int32_t) * 16 * K, cudaMemcpyHostToDevice, stream_b));
        CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_tw16.data(), sizeof(float) * 16 * K, cudaMemcpyHostToDevice, stream_b));

        pool_fp16.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out_fp16, 16, stream_b, nullptr, nullptr, cublas);
        cudaStream_t after_stream = nullptr;
        CUBLAS_CHECK(cublasGetStream(cublas, &after_stream));
        CHECK(after_stream == stream, "T7 (H1): execute_layer(stream_b) restores cublas handle to prior stream_a");

        CUDA_CHECK(cudaStreamSynchronize(stream_b));
        CUDA_CHECK(cudaStreamDestroy(stream_b));
    }

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_act));
    CUDA_CHECK(cudaFree(d_out_off));
    CUDA_CHECK(cudaFree(d_out_fp16));
    CUDA_CHECK(cudaFree(d_out_bf16));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w));
}

// ---------------------------------------------------------------------------
// T3: Phase 15A.3 Dual-GScale Stacked U8 NVFP4 Bitwise Parity
// ---------------------------------------------------------------------------
static void test_t3_dual_gscale_u8_stacking(cudaStream_t stream) {
    std::cout << "\n=== T3: SPEC-15A.3 Dual-GScale U8 NVFP4 Stacked Projection Parity ===\n";
    const int K = 2048;
    const int N1 = 512;
    const int N2 = 256;
    const int N = N1 + N2;
    const float gs1 = 0.01735f;
    const float gs2 = 0.04192f;

    std::mt19937 rng(1503);
    std::uniform_real_distribution<float> x_dist(-1.2f, 1.2f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<uint8_t> h_fp4((size_t)N * (K / 2));
    std::vector<uint8_t> h_sc((size_t)N * (K / 16));
    for (auto& b : h_fp4) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_sc) {
        uint8_t v = (uint8_t)(0x18 + (rng() % 0x38));
        if (rng() & 1) v |= 0x80;
        b = v;
    }

    uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fp4, h_fp4.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size()));
    CUDA_CHECK(cudaMemcpyAsync(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice, stream));

    for (int M : {1, 5}) {
        std::vector<__nv_bfloat16> h_x((size_t)M * K);
        for (auto& v : h_x) v = __float2bfloat16(x_dist(rng));

        __nv_bfloat16 *d_x = nullptr, *d_out_sep1 = nullptr, *d_out_sep2 = nullptr, *d_out_stack = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * M * K));
        CUDA_CHECK(cudaMalloc(&d_out_sep1, sizeof(__nv_bfloat16) * M * N1));
        CUDA_CHECK(cudaMalloc(&d_out_sep2, sizeof(__nv_bfloat16) * M * N2));
        CUDA_CHECK(cudaMalloc(&d_out_stack, sizeof(__nv_bfloat16) * M * N));
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), sizeof(__nv_bfloat16) * M * K, cudaMemcpyHostToDevice, stream));

        // Reference: 2 separate single-gscale launches
        ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4, d_sc, gs1, d_out_sep1, M, N1, K, stream);
        ink::launch_qwen4_nvfp4_gs_gemm(
            d_x, d_fp4 + (size_t)N1 * (K / 2), d_sc + (size_t)N1 * (K / 16), gs2, d_out_sep2, M, N2, K, stream);

        // SPEC-15A.3: 1 stacked dual-gscale launch
        ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4, d_sc, gs1, d_out_stack, M, N, K, stream, N1, gs2);

        std::vector<uint16_t> h_s1(M * N1), h_s2(M * N2), h_st(M * N);
        CUDA_CHECK(cudaMemcpyAsync(h_s1.data(), d_out_sep1, h_s1.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_s2.data(), d_out_sep2, h_s2.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_st.data(), d_out_stack, h_st.size() * 2, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        bool exact = true;
        for (int m = 0; m < M; ++m) {
            if (std::memcmp(h_st.data() + m * N, h_s1.data() + m * N1, N1 * 2) != 0) exact = false;
            if (std::memcmp(h_st.data() + m * N + N1, h_s2.data() + m * N2, N2 * 2) != 0) exact = false;
        }
        CHECK(exact, "T3 (M=" + std::to_string(M) + "): 1 stacked dual-gscale U8 launch == 2 separate launches BIT-IDENTICAL (memcmp == 0)");

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_out_sep1));
        CUDA_CHECK(cudaFree(d_out_sep2));
        CUDA_CHECK(cudaFree(d_out_stack));
    }

    CUDA_CHECK(cudaFree(d_fp4));
    CUDA_CHECK(cudaFree(d_sc));
}

// ============================================================================
// T4: NaN / +-Inf / Finite Overflow Clamp Preservation in FP16 TC Kernels
// ============================================================================
static void test_t4_fp16_nan_inf_clamp(cudaStream_t stream) {
    std::cout << "\n=== T4: SPEC-15A.2 FP16 Clamp (NaN Preservation + Inf/Overflow Saturation) ===\n";

    constexpr int D = 64;
    constexpr int inter = 64;
    constexpr int K = 1;
    constexpr int cnt = 1;
    constexpr int M_pad = 8;

    // 1) Test launch_qwen4_moe_tc_gather_x(to_fp16=true)
    std::vector<__nv_bfloat16> h_x(D, __float2bfloat16(0.0f));
    h_x[0] = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
    h_x[1] = __float2bfloat16(std::numeric_limits<float>::infinity());
    h_x[2] = __float2bfloat16(-std::numeric_limits<float>::infinity());
    h_x[3] = __float2bfloat16(1.0e5f);   // finite BF16 > 65504
    h_x[4] = __float2bfloat16(-1.0e5f);  // finite BF16 < -65504
    h_x[5] = __float2bfloat16(123.5f);

    __nv_bfloat16* d_x = nullptr;
    int32_t* d_work_tk = nullptr;
    __half* d_out_x16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * D));
    CUDA_CHECK(cudaMalloc(&d_work_tk, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_x16, sizeof(__half) * M_pad * D));
    int32_t tk0 = 0;
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), sizeof(__nv_bfloat16) * D, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_work_tk, &tk0, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    ink::launch_qwen4_moe_tc_gather_x(d_x, d_work_tk, 0, cnt, M_pad, d_out_x16, D, K, /*to_fp16=*/true, stream);
    std::vector<__half> h_x16(M_pad * D);
    CUDA_CHECK(cudaMemcpyAsync(h_x16.data(), d_out_x16, sizeof(__half) * M_pad * D, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    bool gather_ok =
        std::isnan(__half2float(h_x16[0])) &&
        (__half2float(h_x16[1]) == 65504.0f) &&
        (__half2float(h_x16[2]) == -65504.0f) &&
        (__half2float(h_x16[3]) == 65504.0f) &&
        (__half2float(h_x16[4]) == -65504.0f) &&
        (std::fabs(__half2float(h_x16[5]) - 123.5f) < 0.25f) &&
        (__half2float(h_x16[D]) == 0.0f); // padded row zeroed
    CHECK(gather_ok, "T4.1: moe_tc_gather_x(FP16) preserves NaN, clamps +-Inf/+-1e5 to +-65504, zeroes pad rows");

    // 2) Test launch_qwen4_moe_tc_swiglu_f32(to_fp16=true)
    auto layout = ink::Qwen4Q3ExpertSlotLayout::compute(D, inter);
    std::vector<uint8_t> h_slot(layout.slot_stride, 0);
    float gs1 = 1.0f;
    std::memcpy(h_slot.data() + layout.gate_gs_off, &gs1, sizeof(float));
    std::memcpy(h_slot.data() + layout.up_gs_off, &gs1, sizeof(float));
    std::memcpy(h_slot.data() + layout.down_gs_off, &gs1, sizeof(float));

    uint8_t* d_slot = nullptr;
    const uint8_t** d_slot_ptrs = nullptr;
    float* d_gu_f32 = nullptr;
    __half* d_act16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slot, layout.slot_stride));
    CUDA_CHECK(cudaMalloc(&d_slot_ptrs, sizeof(uint8_t*)));
    CUDA_CHECK(cudaMalloc(&d_gu_f32, sizeof(float) * M_pad * 2 * inter));
    CUDA_CHECK(cudaMalloc(&d_act16, sizeof(__half) * M_pad * inter));
    CUDA_CHECK(cudaMemcpyAsync(d_slot, h_slot.data(), layout.slot_stride, cudaMemcpyHostToDevice, stream));
    const uint8_t* h_sp = d_slot;
    CUDA_CHECK(cudaMemcpyAsync(d_slot_ptrs, &h_sp, sizeof(uint8_t*), cudaMemcpyHostToDevice, stream));

    std::vector<float> h_gu(M_pad * 2 * inter, 0.0f);
    // gate in [0..inter-1], up in [inter..2*inter-1]
    h_gu[0] = std::numeric_limits<float>::quiet_NaN(); h_gu[inter + 0] = 1.0f;         // NaN
    h_gu[1] = 1000.0f;                                 h_gu[inter + 1] = 1000.0f;      // +1e6 -> +65504
    h_gu[2] = 1000.0f;                                 h_gu[inter + 2] = -1000.0f;     // -1e6 -> -65504
    h_gu[3] = 2.0f;                                    h_gu[inter + 3] = 3.0f;         // silu(2)*3
    CUDA_CHECK(cudaMemcpyAsync(d_gu_f32, h_gu.data(), sizeof(float) * h_gu.size(), cudaMemcpyHostToDevice, stream));

    ink::launch_qwen4_moe_tc_swiglu_f32(d_gu_f32, d_slot_ptrs, 0, layout, cnt, M_pad, inter, /*to_fp16=*/true, d_act16, stream);
    std::vector<__half> h_act(M_pad * inter);
    CUDA_CHECK(cudaMemcpyAsync(h_act.data(), d_act16, sizeof(__half) * h_act.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float ref_silu3 = (2.0f / (1.0f + std::exp(-2.0f))) * 3.0f;
    bool swiglu_ok =
        std::isnan(__half2float(h_act[0])) &&
        (__half2float(h_act[1]) == 65504.0f) &&
        (__half2float(h_act[2]) == -65504.0f) &&
        (std::fabs(__half2float(h_act[3]) - ref_silu3) < 1e-2f) &&
        (__half2float(h_act[inter]) == 0.0f);
    CHECK(swiglu_ok, "T4.2: moe_tc_swiglu_f32(FP16) preserves NaN, saturates +-1e6 to +-65504, exact normal SwiGLU");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_work_tk));
    CUDA_CHECK(cudaFree(d_out_x16));
    CUDA_CHECK(cudaFree(d_slot));
    CUDA_CHECK(cudaFree(d_slot_ptrs));
    CUDA_CHECK(cudaFree(d_gu_f32));
    CUDA_CHECK(cudaFree(d_act16));
}

// ============================================================================
// T5: M >= 16 Dual-GScale U8 Stacked Projection via cuBLAS (BF16 / FP16 / TF32)
// ============================================================================
static void test_t5_dual_gscale_cublas_m24(cublasHandle_t cublas, cudaStream_t stream) {
    std::cout << "\n=== T5: SPEC-15A.3 Dual-GScale U8 Stacked cuBLAS M=24 (BF16 / FP16 / TF32) ===\n";

    constexpr int M = 24;
    constexpr int N1 = 192;
    constexpr int N2 = 128;
    constexpr int N = N1 + N2;
    constexpr int K = 256;
    const float gs1 = 0.037f;
    const float gs2 = 0.119f;

    std::mt19937 rng(20261212);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<uint8_t> h_fp4((size_t)N * (K / 2));
    std::vector<uint8_t> h_sc((size_t)N * (K / 16));
    for (auto& b : h_fp4) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_sc) {
        uint8_t v = (uint8_t)(0x18 + (rng() % 0x38));
        if (rng() & 1) v |= 0x80;
        b = v;
    }
    std::vector<__nv_bfloat16> h_x((size_t)M * K);
    for (auto& v : h_x) v = __float2bfloat16(x_dist(rng));

    uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_ref = nullptr, *d_out = nullptr;
    void *d_w_scratch = nullptr, *d_a_scratch = nullptr;
    float* d_out_f32 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_fp4, h_fp4.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size()));
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * M * K));
    CUDA_CHECK(cudaMalloc(&d_ref, sizeof(__nv_bfloat16) * M * N));
    CUDA_CHECK(cudaMalloc(&d_out, sizeof(__nv_bfloat16) * M * N));
    CUDA_CHECK(cudaMalloc(&d_w_scratch, sizeof(float) * std::max(N1, N2) * K));
    CUDA_CHECK(cudaMalloc(&d_a_scratch, sizeof(float) * M * K));
    CUDA_CHECK(cudaMalloc(&d_out_f32, sizeof(float) * M * N));

    CUDA_CHECK(cudaMemcpyAsync(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), sizeof(__nv_bfloat16) * M * K, cudaMemcpyHostToDevice, stream));

    // Exact FP32-acc SIMT dual-gscale reference
    ink::launch_qwen4_nvfp4_gs_gemm(d_x, d_fp4, d_sc, gs1, d_ref, M, N, K, stream, N1, gs2);
    std::vector<__nv_bfloat16> h_ref_bf16(M * N);
    CUDA_CHECK(cudaMemcpyAsync(h_ref_bf16.data(), d_ref, sizeof(__nv_bfloat16) * M * N, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const uint8_t* d_fp4_2 = d_fp4 + (size_t)N1 * (K / 2);
    const uint8_t* d_sc_2  = d_sc  + (size_t)N1 * (K / 16);
    float beta = 0.0f;

    auto verify_mode = [&](const std::string& label) {
        std::vector<__nv_bfloat16> h_out_bf16(M * N);
        CUDA_CHECK(cudaMemcpyAsync(h_out_bf16.data(), d_out, sizeof(__nv_bfloat16) * M * N, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double cos_v = 0.0, rms_rel = 0.0, max_abs = 0.0;
        bool all_fin = false;
        compare_bf16_vecs(h_ref_bf16, h_out_bf16, cos_v, rms_rel, max_abs, all_fin);
        std::cout << "    Dual-gscale M=24 " << label << ": cos=" << cos_v << " rms_rel=" << rms_rel << " max_abs=" << max_abs << "\n";
        CHECK(all_fin && cos_v > 0.9999 && rms_rel < 5e-3,
              "T5 (" + label + "): M=24 stacked dual-gscale cuBLAS matches exact SIMT across both halves");
    };

    // 1) BF16_FP32ACC
    {
        auto* W = reinterpret_cast<__nv_bfloat16*>(d_w_scratch);
        ink::launch_qwen4_dequant_nvfp4_to_bf16(d_fp4, d_sc, W, N1, K, stream);
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N1, M, K, &gs1,
                                  W, CUDA_R_16BF, K, d_x, CUDA_R_16BF, K, &beta,
                                  d_out, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        ink::launch_qwen4_dequant_nvfp4_to_bf16(d_fp4_2, d_sc_2, W, N2, K, stream);
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N2, M, K, &gs2,
                                  W, CUDA_R_16BF, K, d_x, CUDA_R_16BF, K, &beta,
                                  d_out + N1, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        verify_mode("BF16_FP32ACC");
    }

    // 2) FP16_FP32ACC
    {
        auto* W = reinterpret_cast<__half*>(d_w_scratch);
        auto* A = reinterpret_cast<__half*>(d_a_scratch);
        ink::launch_qwen4_bf16_to_fp16(d_x, A, M * K, stream);
        ink::launch_qwen4_dequant_nvfp4_to_fp16(d_fp4, d_sc, W, N1, K, stream);
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N1, M, K, &gs1,
                                  W, CUDA_R_16F, K, A, CUDA_R_16F, K, &beta,
                                  d_out_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        ink::launch_qwen4_dequant_nvfp4_to_fp16(d_fp4_2, d_sc_2, W, N2, K, stream);
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N2, M, K, &gs2,
                                  W, CUDA_R_16F, K, A, CUDA_R_16F, K, &beta,
                                  d_out_f32 + N1, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        ink::launch_qwen4_f32_to_bf16(d_out_f32, d_out, M * N, stream);
        verify_mode("FP16_FP32ACC");
    }

    // 3) TF32_FP32ACC
    {
        auto* W = reinterpret_cast<float*>(d_w_scratch);
        auto* A = reinterpret_cast<float*>(d_a_scratch);
        ink::launch_qwen4_bf16_to_f32(d_x, A, M * K, stream);
        ink::launch_qwen4_dequant_nvfp4_to_f32(d_fp4, d_sc, W, N1, K, stream);
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N1, M, K, &gs1,
                                  W, CUDA_R_32F, K, A, CUDA_R_32F, K, &beta,
                                  d_out_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        ink::launch_qwen4_dequant_nvfp4_to_f32(d_fp4_2, d_sc_2, W, N2, K, stream);
        CUBLAS_CHECK(cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N2, M, K, &gs2,
                                  W, CUDA_R_32F, K, A, CUDA_R_32F, K, &beta,
                                  d_out_f32 + N1, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        ink::launch_qwen4_f32_to_bf16(d_out_f32, d_out, M * N, stream);
        verify_mode("TF32_FP32ACC");
    }

    CUDA_CHECK(cudaFree(d_fp4));
    CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_w_scratch));
    CUDA_CHECK(cudaFree(d_a_scratch));
    CUDA_CHECK(cudaFree(d_out_f32));
}

// ============================================================================
// T6 (C1 regression): Default gscale=1/128 on HC NVFP4 kernels matches BF16 ref
// ============================================================================
static void test_t6_hc_default_gscale_parity(cudaStream_t stream) {
    std::cout << "\n=== T6: C1 Regression — HC NVFP4 Default gscale=1/128 vs BF16 Ref ===\n";

    constexpr int T = 1;
    constexpr int hc = 4;
    constexpr int D = 256;
    constexpr int hc_D = hc * D;
    constexpr int lowrank = 256;

    // Synthesize exact-representable NVFP4 weights:
    // - down: E2M1(+1.0)=0x2, E4M3(64.0)=0x68 -> 64/128 = 0.5f
    // - up:   E2M1(+1.0)=0x2, E4M3(4.0)=0x48  -> 4/128  = 0.03125f (keeps sigmoid arg O(1) so 1/64 vs 1/128 is strongly separated!)
    const float expected_w_down = 0.5f;
    const float expected_w_up   = 0.03125f;
    const uint8_t e2m1_pair_1 = 0x22u;  // both nibbles = 0b0010 = +1.0
    const uint8_t e4m3_64 = 0x68u;      // E4M3: exp=13 (2^6=64), mant=0 -> 64.0f
    const uint8_t e4m3_4  = 0x48u;      // E4M3: exp=9  (2^2=4),  mant=0 -> 4.0f

    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<__nv_bfloat16> h_x(T * hc_D);
    for (auto& v : h_x) v = __float2bfloat16(dist(rng));

    std::vector<__nv_bfloat16> h_w_down_bf16(lowrank * hc_D, __float2bfloat16(expected_w_down));
    std::vector<__nv_bfloat16> h_w_up_bf16(hc_D * lowrank, __float2bfloat16(expected_w_up));
    std::vector<uint8_t> h_w_down_fp4(lowrank * (hc_D / 2), e2m1_pair_1);
    std::vector<uint8_t> h_w_down_sc(lowrank * (hc_D / 16), e4m3_64);
    std::vector<uint8_t> h_w_up_fp4(hc_D * (lowrank / 2), e2m1_pair_1);
    std::vector<uint8_t> h_w_up_sc(hc_D * (lowrank / 16), e4m3_4);

    __nv_bfloat16 *d_x = nullptr, *d_wd_bf16 = nullptr, *d_wu_bf16 = nullptr;
    __nv_bfloat16 *d_down_ref = nullptr, *d_mix_ref = nullptr, *d_down_fp4 = nullptr, *d_mix_fp4 = nullptr;
    uint8_t *d_wd_fp4 = nullptr, *d_wd_sc = nullptr, *d_wu_fp4 = nullptr, *d_wu_sc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * h_x.size()));
    CUDA_CHECK(cudaMalloc(&d_wd_bf16, sizeof(__nv_bfloat16) * h_w_down_bf16.size()));
    CUDA_CHECK(cudaMalloc(&d_wu_bf16, sizeof(__nv_bfloat16) * h_w_up_bf16.size()));
    CUDA_CHECK(cudaMalloc(&d_down_ref, sizeof(__nv_bfloat16) * T * lowrank));
    CUDA_CHECK(cudaMalloc(&d_mix_ref, sizeof(__nv_bfloat16) * T * D));
    CUDA_CHECK(cudaMalloc(&d_down_fp4, sizeof(__nv_bfloat16) * T * lowrank));
    CUDA_CHECK(cudaMalloc(&d_mix_fp4, sizeof(__nv_bfloat16) * T * D));
    CUDA_CHECK(cudaMalloc(&d_wd_fp4, h_w_down_fp4.size()));
    CUDA_CHECK(cudaMalloc(&d_wd_sc, h_w_down_sc.size()));
    CUDA_CHECK(cudaMalloc(&d_wu_fp4, h_w_up_fp4.size()));
    CUDA_CHECK(cudaMalloc(&d_wu_sc, h_w_up_sc.size()));

    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), sizeof(__nv_bfloat16) * h_x.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wd_bf16, h_w_down_bf16.data(), sizeof(__nv_bfloat16) * h_w_down_bf16.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wu_bf16, h_w_up_bf16.data(), sizeof(__nv_bfloat16) * h_w_up_bf16.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wd_fp4, h_w_down_fp4.data(), h_w_down_fp4.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wd_sc, h_w_down_sc.data(), h_w_down_sc.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wu_fp4, h_w_up_fp4.data(), h_w_up_fp4.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wu_sc, h_w_up_sc.data(), h_w_up_sc.size(), cudaMemcpyHostToDevice, stream));

    // BF16 reference
    ink::launch_qwen4_hc_down_silu_inj_bf16(d_x, d_wd_bf16, nullptr, d_down_ref, nullptr, T, hc, lowrank, hc_D, stream);
    ink::launch_qwen4_hc_up_mix_bf16(d_x, d_down_ref, d_wu_bf16, d_mix_ref, T, hc, lowrank, D, stream);

    // NVFP4 using DEFAULT gscale (must be 1/128 matching kQ4Nvfp4InvScaleBoost)
    ink::launch_qwen4_hc_down_silu_inj_nvfp4(d_x, d_wd_fp4, d_wd_sc, nullptr, d_down_fp4, nullptr, T, hc, lowrank, hc_D, stream);
    ink::launch_qwen4_hc_up_mix_nvfp4(d_x, d_down_fp4, d_wu_fp4, d_wu_sc, d_mix_fp4, T, hc, lowrank, D, stream);

    std::vector<__nv_bfloat16> h_d_ref(T * lowrank), h_d_fp4(T * lowrank), h_m_ref(T * D), h_m_fp4(T * D);
    CUDA_CHECK(cudaMemcpyAsync(h_d_ref.data(), d_down_ref, sizeof(__nv_bfloat16) * h_d_ref.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_d_fp4.data(), d_down_fp4, sizeof(__nv_bfloat16) * h_d_fp4.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_m_ref.data(), d_mix_ref, sizeof(__nv_bfloat16) * h_m_ref.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_m_fp4.data(), d_mix_fp4, sizeof(__nv_bfloat16) * h_m_fp4.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    double cd = 0, rd = 0, md = 0, cm = 0, rm = 0, mm = 0;
    bool fd = false, fm = false;
    compare_bf16_vecs(h_d_ref, h_d_fp4, cd, rd, md, fd);
    compare_bf16_vecs(h_m_ref, h_m_fp4, cm, rm, mm, fm);
    std::cout << "    HC down default-gscale: cos=" << cd << " rms_rel=" << rd << "\n";
    std::cout << "    HC up   default-gscale: cos=" << cm << " rms_rel=" << rm << "\n";
    CHECK(fd && cd > 0.9999 && rd < 1e-2, "T6.1 (C1): hc_down_silu_inj_nvfp4 default gscale=1/128 matches BF16 exact");
    CHECK(fm && cm > 0.9999 && rm < 1e-2, "T6.2 (C1): hc_up_mix_nvfp4 default gscale=1/128 matches BF16 exact");

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_wd_bf16));
    CUDA_CHECK(cudaFree(d_wu_bf16));
    CUDA_CHECK(cudaFree(d_down_ref));
    CUDA_CHECK(cudaFree(d_mix_ref));
    CUDA_CHECK(cudaFree(d_down_fp4));
    CUDA_CHECK(cudaFree(d_mix_fp4));
    CUDA_CHECK(cudaFree(d_wd_fp4));
    CUDA_CHECK(cudaFree(d_wd_sc));
    CUDA_CHECK(cudaFree(d_wu_fp4));
    CUDA_CHECK(cudaFree(d_wu_sc));
}

int main() {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));

    test_t1_l2_hot_q3_tc_kernels(cublas, stream);
    test_t2_tier_pool_tc_integration(cublas, stream);
    test_t3_dual_gscale_u8_stacking(stream);
    test_t4_fp16_nan_inf_clamp(stream);
    test_t5_dual_gscale_cublas_m24(cublas, stream);
    test_t6_hc_default_gscale_parity(stream);

    CUBLAS_CHECK(cublasDestroy(cublas));
    CUDA_CHECK(cudaStreamDestroy(stream));

    std::cout << "\n=========================================\n";
    std::cout << "SPEC-15A Tests: " << g_pass << " PASS, " << g_fail << " FAIL\n";
    std::cout << "=========================================\n";
    return (g_fail == 0) ? 0 : 1;
}
