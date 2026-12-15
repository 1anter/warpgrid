// tests/test_spec14_unlocked_tc_moe.cpp
//
// SPEC-14 Milestone 1 Verification Suite:
//   T1 - NVFP4 Dequant (BF16 / FP16 / TF32) + cuBLAS FP32-acc vs FP64 CPU reference
//        + FP16 activation clamp safety (no Inf/NaN)
//        + Upgraded FP32-acc nvfp4_gs_gemm & fused shared_down_add_gated_nvfp4
//   T2 - Q3 MoE Exact Grouped Kernels (BM <= 8) + Half-Warp Down (inter=512)
//        + 32-lane fallback (inter=1024) + Register Symmetric LUT:
//        BITWISE IDENTITY (memcmp == 0) vs per-(t,k) scalar path & T=1 fastpath.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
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

static double fp8_e4m3_to_f64(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<double>(static_cast<float>(v));
}

static double e2m1_to_f64(uint8_t nib) {
    static constexpr double kLut[16] = {
         0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
    };
    return kLut[nib & 0xF];
}

// ---------------------------------------------------------------------------
// T1: NVFP4 Dequant + cuBLAS (BF16 / FP16 / TF32) + Shared Down Fused
// ---------------------------------------------------------------------------
static void test_t1_nvfp4_tc_dtypes(cublasHandle_t cublas, cudaStream_t stream) {
    std::cout << "\n=== T1: NVFP4 Dequant + Unlocked TC (BF16 / FP16 / TF32) vs FP64 ===\n";
    const int M = 32;
    const int N = 256;
    const int K = 256;
    const float gscale = 0.01735f;

    std::mt19937 rng(1401);
    std::uniform_real_distribution<float> x_dist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<__nv_bfloat16> h_A((size_t)M * K);
    for (auto& v : h_A) v = __float2bfloat16(x_dist(rng));

    std::vector<uint8_t> h_fp4((size_t)N * (K / 2));
    for (size_t i = 0; i < h_fp4.size(); ++i) h_fp4[i] = static_cast<uint8_t>(byte_dist(rng));

    std::vector<uint8_t> h_sc((size_t)N * (K / 16));
    for (size_t i = 0; i < h_sc.size(); ++i) {
        // Avoid NaN byte 0x7F/0xFF; keep moderate scales
        uint8_t b = static_cast<uint8_t>(0x18 + (rng() % 0x38));
        if (rng() & 1) b |= 0x80;
        h_sc[i] = b;
    }

    // Pure FP64 CPU reference
    std::vector<double> ref((size_t)M * N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int blk = 0; blk < K / 16; ++blk) {
                double sc = fp8_e4m3_to_f64(h_sc[(size_t)n * (K / 16) + blk]);
                double bsum = 0.0;
                for (int j = 0; j < 8; ++j) {
                    uint8_t p = h_fp4[(size_t)n * (K / 2) + blk * 8 + j];
                    double w0 = e2m1_to_f64(p & 0xF);
                    double w1 = e2m1_to_f64((p >> 4) & 0xF);
                    double x0 = static_cast<double>(__bfloat162float(h_A[(size_t)m * K + blk * 16 + j * 2]));
                    double x1 = static_cast<double>(__bfloat162float(h_A[(size_t)m * K + blk * 16 + j * 2 + 1]));
                    bsum += w0 * x0 + w1 * x1;
                }
                acc += bsum * sc;
            }
            ref[(size_t)m * N + n] = acc * static_cast<double>(gscale);
        }
    }

    __nv_bfloat16 *d_A = nullptr, *d_W_bf16 = nullptr, *d_C = nullptr;
    __half *d_A_fp16 = nullptr, *d_W_fp16 = nullptr;
    float *d_A_f32 = nullptr, *d_W_f32 = nullptr, *d_C_f32 = nullptr;
    uint8_t *d_fp4 = nullptr, *d_sc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A, sizeof(__nv_bfloat16) * M * K));
    CUDA_CHECK(cudaMalloc(&d_W_bf16, sizeof(__nv_bfloat16) * N * K));
    CUDA_CHECK(cudaMalloc(&d_C, sizeof(__nv_bfloat16) * M * N));
    CUDA_CHECK(cudaMalloc(&d_A_fp16, sizeof(__half) * M * K));
    CUDA_CHECK(cudaMalloc(&d_W_fp16, sizeof(__half) * N * K));
    CUDA_CHECK(cudaMalloc(&d_A_f32, sizeof(float) * M * K));
    CUDA_CHECK(cudaMalloc(&d_W_f32, sizeof(float) * N * K));
    CUDA_CHECK(cudaMalloc(&d_C_f32, sizeof(float) * M * N));
    CUDA_CHECK(cudaMalloc(&d_fp4, h_fp4.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size()));

    CUDA_CHECK(cudaMemcpyAsync(d_A, h_A.data(), sizeof(__nv_bfloat16) * M * K, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice, stream));

    auto eval_max_rel = [&](const std::vector<__nv_bfloat16>& got, double& max_abs, double& rms_rel) {
        max_abs = 0.0;
        double sum_sq_err = 0.0, sum_sq_ref = 0.0;
        for (size_t i = 0; i < ref.size(); ++i) {
            double g = static_cast<double>(__bfloat162float(got[i]));
            double e = std::abs(g - ref[i]);
            if (e > max_abs) max_abs = e;
            sum_sq_err += e * e;
            sum_sq_ref += ref[i] * ref[i];
        }
        rms_rel = std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
    };

    float alpha = gscale, beta = 0.0f;
    std::vector<__nv_bfloat16> h_C((size_t)M * N);

    // 1. BF16 dequant + cuBLAS CUBLAS_COMPUTE_32F
    ink::launch_qwen4_dequant_nvfp4_to_bf16(d_fp4, d_sc, d_W_bf16, N, K, stream);
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        d_W_bf16, CUDA_R_16BF, K, d_A, CUDA_R_16BF, K, &beta,
        d_C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    CUDA_CHECK(cudaMemcpyAsync(h_C.data(), d_C, sizeof(__nv_bfloat16) * M * N, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double max_abs_bf16 = 0, rms_bf16 = 0;
    eval_max_rel(h_C, max_abs_bf16, rms_bf16);
    std::cout << "    BF16 TC: max_abs=" << max_abs_bf16 << " rms_rel=" << rms_bf16 << "\n";
    CHECK(rms_bf16 < 5e-3, "NVFP4 dequant + cuBLAS BF16_FP32ACC matches FP64 reference (rms_rel < 5e-3)");

    // 2. FP16 dequant + cuBLAS CUBLAS_COMPUTE_32F -> F32 -> BF16
    ink::launch_qwen4_dequant_nvfp4_to_fp16(d_fp4, d_sc, d_W_fp16, N, K, stream);
    ink::launch_qwen4_bf16_to_fp16(d_A, d_A_fp16, M * K, stream);
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        d_W_fp16, CUDA_R_16F, K, d_A_fp16, CUDA_R_16F, K, &beta,
        d_C_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    ink::launch_qwen4_f32_to_bf16(d_C_f32, d_C, M * N, stream);
    CUDA_CHECK(cudaMemcpyAsync(h_C.data(), d_C, sizeof(__nv_bfloat16) * M * N, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double max_abs_fp16 = 0, rms_fp16 = 0;
    eval_max_rel(h_C, max_abs_fp16, rms_fp16);
    std::cout << "    FP16 TC: max_abs=" << max_abs_fp16 << " rms_rel=" << rms_fp16 << "\n";
    CHECK(rms_fp16 < 5e-3, "NVFP4 dequant + cuBLAS FP16_FP32ACC matches FP64 reference (rms_rel < 5e-3)");

    // 3. TF32 dequant + cuBLAS CUBLAS_COMPUTE_32F_FAST_TF32 -> F32 -> BF16
    ink::launch_qwen4_dequant_nvfp4_to_f32(d_fp4, d_sc, d_W_f32, N, K, stream);
    ink::launch_qwen4_bf16_to_f32(d_A, d_A_f32, M * K, stream);
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
        d_W_f32, CUDA_R_32F, K, d_A_f32, CUDA_R_32F, K, &beta,
        d_C_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    ink::launch_qwen4_f32_to_bf16(d_C_f32, d_C, M * N, stream);
    CUDA_CHECK(cudaMemcpyAsync(h_C.data(), d_C, sizeof(__nv_bfloat16) * M * N, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double max_abs_tf32 = 0, rms_tf32 = 0;
    eval_max_rel(h_C, max_abs_tf32, rms_tf32);
    std::cout << "    TF32 TC: max_abs=" << max_abs_tf32 << " rms_rel=" << rms_tf32 << "\n";
    CHECK(rms_tf32 < 5e-3, "NVFP4 dequant + cuBLAS TF32_FP32ACC matches FP64 reference (rms_rel < 5e-3)");

    // 4. Upgraded FP32-accum nvfp4_gs_gemm
    ink::launch_qwen4_nvfp4_gs_gemm(d_A, d_fp4, d_sc, gscale, d_C, M, N, K, stream);
    CUDA_CHECK(cudaMemcpyAsync(h_C.data(), d_C, sizeof(__nv_bfloat16) * M * N, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double max_abs_gs = 0, rms_gs = 0;
    eval_max_rel(h_C, max_abs_gs, rms_gs);
    std::cout << "    nvfp4_gs_gemm (FP32 acc): max_abs=" << max_abs_gs << " rms_rel=" << rms_gs << "\n";
    CHECK(rms_gs < 5e-3, "Upgraded FP32-acc nvfp4_gs_gemm matches FP64 reference (rms_rel < 5e-3)");

    // 5. BF16 -> FP16 clamp safety (finite outliers clamped to [-65504, +65504]; NaN preserved)
    std::vector<__nv_bfloat16> h_ext = {
        __float2bfloat16(1e10f), __float2bfloat16(-1e10f),
        __float2bfloat16(65504.0f), __float2bfloat16(-65504.0f),
        __float2bfloat16(0.25f), __float2bfloat16(std::numeric_limits<float>::quiet_NaN())
    };
    CUDA_CHECK(cudaMemcpyAsync(d_A, h_ext.data(), sizeof(__nv_bfloat16) * h_ext.size(), cudaMemcpyHostToDevice, stream));
    ink::launch_qwen4_bf16_to_fp16(d_A, d_A_fp16, (int)h_ext.size(), stream);
    std::vector<__half> h_ext_out(h_ext.size());
    CUDA_CHECK(cudaMemcpyAsync(h_ext_out.data(), d_A_fp16, sizeof(__half) * h_ext.size(), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    bool clamp_ok = std::isfinite(__half2float(h_ext_out[0])) && __half2float(h_ext_out[0]) == 65504.0f &&
                    std::isfinite(__half2float(h_ext_out[1])) && __half2float(h_ext_out[1]) == -65504.0f &&
                    __half2float(h_ext_out[4]) == 0.25f &&
                    std::isnan(__half2float(h_ext_out[5]));
    CHECK(clamp_ok, "bf16_to_fp16 clamps finite outliers to [-65504, +65504] and preserves NaN");

    // 6. Upgraded FP32-accum fused shared_down_add_gated_nvfp4 (M=4)
    const int M_sh = 4;
    std::vector<__nv_bfloat16> h_moe_in((size_t)M_sh * N);
    std::vector<__nv_bfloat16> h_glogit(M_sh);
    for (auto& v : h_moe_in) v = __float2bfloat16(x_dist(rng));
    for (int m = 0; m < M_sh; ++m) h_glogit[m] = __float2bfloat16(0.5f * (m - 1.5f));
    __nv_bfloat16 *d_moe_out = nullptr, *d_glogit = nullptr;
    CUDA_CHECK(cudaMalloc(&d_moe_out, sizeof(__nv_bfloat16) * M_sh * N));
    CUDA_CHECK(cudaMalloc(&d_glogit, sizeof(__nv_bfloat16) * M_sh));
    CUDA_CHECK(cudaMemcpyAsync(d_A, h_A.data(), sizeof(__nv_bfloat16) * M_sh * K, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_moe_out, h_moe_in.data(), sizeof(__nv_bfloat16) * M_sh * N, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_glogit, h_glogit.data(), sizeof(__nv_bfloat16) * M_sh, cudaMemcpyHostToDevice, stream));
    ink::launch_qwen4_shared_down_add_gated_nvfp4(d_A, d_fp4, d_sc, d_glogit, d_moe_out, M_sh, N, K, stream, gscale);
    std::vector<__nv_bfloat16> h_sh_got((size_t)M_sh * N);
    CUDA_CHECK(cudaMemcpyAsync(h_sh_got.data(), d_moe_out, sizeof(__nv_bfloat16) * M_sh * N, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    double sh_err_sq = 0.0, sh_ref_sq = 0.0;
    for (int m = 0; m < M_sh; ++m) {
        double g = 1.0 / (1.0 + std::exp(-static_cast<double>(__bfloat162float(h_glogit[m]))));
        for (int n = 0; n < N; ++n) {
            double r = static_cast<double>(__bfloat162float(h_moe_in[(size_t)m * N + n])) + g * ref[(size_t)m * N + n];
            double got = static_cast<double>(__bfloat162float(h_sh_got[(size_t)m * N + n]));
            sh_err_sq += (got - r) * (got - r);
            sh_ref_sq += r * r;
        }
    }
    double sh_rms = std::sqrt(sh_err_sq / std::max(1e-12, sh_ref_sq));
    std::cout << "    shared_down_add_gated_nvfp4 (M=4): rms_rel=" << sh_rms << "\n";
    CHECK(sh_rms < 5e-3, "Upgraded FP32-acc fused shared_down_add_gated_nvfp4 matches FP64 reference");

    CUDA_CHECK(cudaFree(d_moe_out));
    CUDA_CHECK(cudaFree(d_glogit));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_W_bf16));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_A_fp16));
    CUDA_CHECK(cudaFree(d_W_fp16));
    CUDA_CHECK(cudaFree(d_A_f32));
    CUDA_CHECK(cudaFree(d_W_f32));
    CUDA_CHECK(cudaFree(d_C_f32));
    CUDA_CHECK(cudaFree(d_fp4));
    CUDA_CHECK(cudaFree(d_sc));
}

// ---------------------------------------------------------------------------
// T2: Q3 MoE Grouped Exact Kernel (BM<=8) + Half-Warp Down Bitwise Parity
// ---------------------------------------------------------------------------
static void run_q3_parity_case(int D, int inter, const char* label, cudaStream_t stream) {
    std::cout << "\n=== T2 (" << label << ", D=" << D << ", inter=" << inter << ") ===\n";
    const int num_slots = 8;
    const int T = 24;
    const int K = 8;
    const int total_tk = T * K;

    auto layout = ink::Qwen4Q3ExpertSlotLayout::compute(D, inter);
    std::mt19937 rng(1402 + inter);
    std::uniform_real_distribution<float> x_dist(-1.2f, 1.2f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<uint8_t> h_pool((size_t)num_slots * layout.slot_stride, 0);
    for (int s = 0; s < num_slots; ++s) {
        uint8_t* base = h_pool.data() + (size_t)s * layout.slot_stride;
        for (size_t i = 0; i < layout.gate_q3_bytes; ++i) base[layout.gate_q3_off + i] = (uint8_t)byte_dist(rng);
        for (size_t i = 0; i < layout.gate_q3_bytes; ++i) base[layout.up_q3_off + i]   = (uint8_t)byte_dist(rng);
        for (size_t i = 0; i < layout.down_q3_bytes; ++i) base[layout.down_q3_off + i] = (uint8_t)byte_dist(rng);
        auto fill_sc = [&](size_t off, size_t len) {
            for (size_t i = 0; i < len; ++i) {
                uint8_t b = (uint8_t)(0x20 + (rng() % 0x30));
                if (rng() & 1) b |= 0x80;
                base[off + i] = b;
            }
        };
        fill_sc(layout.gate_sc_off, layout.gate_sc_bytes);
        fill_sc(layout.up_sc_off, layout.gate_sc_bytes);
        fill_sc(layout.down_sc_off, layout.down_sc_bytes);
        float gs_g = 0.011f + 0.002f * s;
        float gs_u = 0.013f + 0.001f * s;
        float gs_d = 0.019f + 0.0015f * s;
        std::memcpy(base + layout.gate_gs_off, &gs_g, sizeof(float));
        std::memcpy(base + layout.up_gs_off, &gs_u, sizeof(float));
        std::memcpy(base + layout.down_gs_off, &gs_d, sizeof(float));
    }

    std::vector<__nv_bfloat16> h_x((size_t)T * D);
    for (auto& v : h_x) v = __float2bfloat16(x_dist(rng));

    // Build slot assignments with skewed group sizes (1, 2, 3, 5, 8, 11, ...)
    std::vector<int32_t> h_work_tk(total_tk);
    std::vector<int32_t> h_work_slot(total_tk);
    std::vector<float> h_topk_w(total_tk);
    std::vector<std::vector<int32_t>> by_slot(num_slots);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int tk = t * K + k;
            // Skewed slot assignment so groups test 1..11+ tokens per slot
            int slot = (t < 11 && k == 0) ? 0 : ((t + k * 3) % num_slots);
            by_slot[slot].push_back(tk);
            h_topk_w[tk] = 0.05f + 0.02f * ((t + k) % 7);
        }
    }
    int widx = 0;
    std::vector<int4> h_grp_meta;
    for (int s = 0; s < num_slots; ++s) {
        const auto& vec = by_slot[s];
        int start = widx;
        for (int32_t tk : vec) {
            h_work_tk[widx] = tk;
            h_work_slot[widx] = s;
            ++widx;
        }
        int total_n = (int)vec.size();
        for (int off = 0; off < total_n; off += 8) {
            int cnt = std::min(8, total_n - off);
            // int4{slot, start_idx_in_work_tk, count, 0}
            h_grp_meta.push_back(make_int4(s, start + off, cnt, 0));
        }
    }

    uint8_t* d_pool = nullptr;
    const uint8_t** d_slot_ptrs = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_act_ref = nullptr, *d_act_grp = nullptr;
    __nv_bfloat16 *d_out_ref = nullptr, *d_out_grp = nullptr, *d_out_t1 = nullptr;
    float *d_down_ref = nullptr, *d_down_grp = nullptr, *d_topk_w = nullptr;
    int32_t *d_work_tk = nullptr, *d_work_slot = nullptr;
    int4 *d_grp_meta = nullptr;

    CUDA_CHECK(cudaMalloc(&d_pool, h_pool.size()));
    CUDA_CHECK(cudaMalloc(&d_slot_ptrs, sizeof(uint8_t*) * num_slots));
    CUDA_CHECK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * T * D));
    CUDA_CHECK(cudaMalloc(&d_act_ref, sizeof(__nv_bfloat16) * total_tk * inter));
    CUDA_CHECK(cudaMalloc(&d_act_grp, sizeof(__nv_bfloat16) * total_tk * inter));
    CUDA_CHECK(cudaMalloc(&d_down_ref, sizeof(float) * total_tk * D));
    CUDA_CHECK(cudaMalloc(&d_down_grp, sizeof(float) * total_tk * D));
    CUDA_CHECK(cudaMalloc(&d_out_ref, sizeof(__nv_bfloat16) * T * D));
    CUDA_CHECK(cudaMalloc(&d_out_grp, sizeof(__nv_bfloat16) * T * D));
    CUDA_CHECK(cudaMalloc(&d_out_t1, sizeof(__nv_bfloat16) * D));
    CUDA_CHECK(cudaMalloc(&d_topk_w, sizeof(float) * total_tk));
    CUDA_CHECK(cudaMalloc(&d_work_tk, sizeof(int32_t) * total_tk));
    CUDA_CHECK(cudaMalloc(&d_work_slot, sizeof(int32_t) * total_tk));
    CUDA_CHECK(cudaMalloc(&d_grp_meta, sizeof(int4) * h_grp_meta.size()));

    std::vector<const uint8_t*> h_slot_ptrs(num_slots);
    for (int s = 0; s < num_slots; ++s) h_slot_ptrs[s] = d_pool + (size_t)s * layout.slot_stride;

    CUDA_CHECK(cudaMemcpyAsync(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_slot_ptrs, h_slot_ptrs.data(), sizeof(uint8_t*) * num_slots, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), sizeof(__nv_bfloat16) * T * D, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_topk_w.data(), sizeof(float) * total_tk, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_work_tk, h_work_tk.data(), sizeof(int32_t) * total_tk, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_work_slot, h_work_slot.data(), sizeof(int32_t) * total_tk, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_grp_meta, h_grp_meta.data(), sizeof(int4) * h_grp_meta.size(), cudaMemcpyHostToDevice, stream));

    // Reference path: original per-(t,k) scalar slot kernels
    ink::launch_qwen4_moe_q3_gate_up_slot(
        d_x, d_work_tk, d_work_slot, total_tk, d_slot_ptrs, layout, d_act_ref,
        D, inter, K, stream);
    ink::launch_qwen4_moe_q3_down_slot_work(
        d_act_ref, d_work_tk, d_work_slot, total_tk, d_slot_ptrs, layout, d_down_ref,
        D, inter, stream);
    ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(d_down_ref, d_topk_w, d_out_ref, T, D, K, stream);

    // SPEC-14B1 path: exact grouped kernels (BM <= 8) + half-warp down (when inter/32 <= 16)
    ink::launch_qwen4_moe_q3_gate_up_grouped(
        d_x, d_work_tk, d_grp_meta, (int)h_grp_meta.size(), d_slot_ptrs, layout, d_act_grp,
        D, inter, K, stream);
    ink::launch_qwen4_moe_q3_down_grouped(
        d_act_grp, d_work_tk, d_grp_meta, (int)h_grp_meta.size(), d_slot_ptrs, layout, d_down_grp,
        D, inter, stream);
    ink::launch_qwen4_moe_reduce_tk_f32_to_bf16(d_down_grp, d_topk_w, d_out_grp, T, D, K, stream);

    std::vector<uint16_t> h_act_ref((size_t)total_tk * inter), h_act_grp((size_t)total_tk * inter);
    std::vector<uint16_t> h_out_ref((size_t)T * D), h_out_grp((size_t)T * D);
    CUDA_CHECK(cudaMemcpyAsync(h_act_ref.data(), d_act_ref, h_act_ref.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_act_grp.data(), d_act_grp, h_act_grp.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_out_ref.data(), d_out_ref, h_out_ref.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_out_grp.data(), d_out_grp, h_out_grp.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CHECK(std::memcmp(h_act_ref.data(), h_act_grp.data(), h_act_ref.size() * 2) == 0,
          std::string(label) + ": gate_up grouped == scalar BIT-IDENTICAL (memcmp == 0)");
    CHECK(std::memcmp(h_out_ref.data(), h_out_grp.data(), h_out_ref.size() * 2) == 0,
          std::string(label) + ": down grouped + reduce == scalar BIT-IDENTICAL (memcmp == 0)");

    // Also test T=1 fastpath (half-warp when inter=512, 32-lane when inter=1024) vs scalar ref on token 0
    std::vector<int32_t> h_t1_tk(K), h_t1_slots(K);
    for (int k = 0; k < K; ++k) {
        h_t1_tk[k] = k;
        for (int i = 0; i < total_tk; ++i) {
            if (h_work_tk[i] == k) { h_t1_slots[k] = h_work_slot[i]; break; }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_work_tk, h_t1_tk.data(), sizeof(int32_t) * K, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_work_slot, h_t1_slots.data(), sizeof(int32_t) * K, cudaMemcpyHostToDevice, stream));
    ink::launch_qwen4_moe_q3_gate_up_slot(
        d_x, d_work_tk, d_work_slot, K, d_slot_ptrs, layout, d_act_grp,
        D, inter, K, stream);
    ink::launch_qwen4_moe_q3_down_slot_t1(
        d_act_grp, d_work_slot, d_topk_w, d_slot_ptrs, layout, d_out_t1,
        D, inter, K, stream);
    std::vector<uint16_t> h_out_t1((size_t)D);
    CUDA_CHECK(cudaMemcpyAsync(h_out_t1.data(), d_out_t1, h_out_t1.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CHECK(std::memcmp(h_out_ref.data(), h_out_t1.data(), h_out_t1.size() * 2) == 0,
          std::string(label) + ": T=1 down_slot_t1 (hw16/w32) == wave scalar BIT-IDENTICAL (memcmp == 0)");

    // SPEC-14C: T=1 by-value K=8 slot IDs kernels must be BIT-IDENTICAL to wave scalar reference
    ink::Qwen4SlotIdsK8 val_slots{};
    for (int k = 0; k < 8; ++k) val_slots.s[k] = h_t1_slots[k];
    CUDA_CHECK(cudaMemsetAsync(d_act_grp, 0, sizeof(__nv_bfloat16) * K * inter, stream));
    CUDA_CHECK(cudaMemsetAsync(d_out_t1, 0, sizeof(__nv_bfloat16) * D, stream));
    ink::launch_qwen4_moe_q3_gate_up_slot_t1_val(
        d_x, val_slots, d_slot_ptrs, layout, d_act_grp, D, inter, stream);
    ink::launch_qwen4_moe_q3_down_slot_t1_val(
        d_act_grp, val_slots, d_topk_w, d_slot_ptrs, layout, d_out_t1, D, inter, stream);
    CUDA_CHECK(cudaMemcpyAsync(h_out_t1.data(), d_out_t1, h_out_t1.size() * 2, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(std::memcmp(h_out_ref.data(), h_out_t1.data(), h_out_t1.size() * 2) == 0,
          std::string(label) + ": T=1 by-value K=8 kernels == wave scalar BIT-IDENTICAL (memcmp == 0)");

    CUDA_CHECK(cudaFree(d_pool));
    CUDA_CHECK(cudaFree(d_slot_ptrs));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_act_ref));
    CUDA_CHECK(cudaFree(d_act_grp));
    CUDA_CHECK(cudaFree(d_down_ref));
    CUDA_CHECK(cudaFree(d_down_grp));
    CUDA_CHECK(cudaFree(d_out_ref));
    CUDA_CHECK(cudaFree(d_out_grp));
    CUDA_CHECK(cudaFree(d_out_t1));
    CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_work_tk));
    CUDA_CHECK(cudaFree(d_work_slot));
    CUDA_CHECK(cudaFree(d_grp_meta));
}

// GPU compute-stream delay kernel to amplify H2D/compute overlap race window in T3.1
__global__ void q4_test_stream_delay_kernel(uint64_t cycles, volatile uint64_t* sink) {
    uint64_t t0 = clock64();
    while (clock64() - t0 < cycles) {}
    if (sink && threadIdx.x == 0 && blockIdx.x == 0) *sink = clock64();
}

// ---------------------------------------------------------------------------
// T3: SPEC-14C Async h2d_stream_ + 2-Wave Bank Race Stress, Soft-Pin & TinyLFU/Bypass
// ---------------------------------------------------------------------------
static void test_t3_phase14c_async_tier_and_policy(cudaStream_t stream) {
    std::cout << "\n=== T3: SPEC-14C Async 2-Wave Bank Stress + Soft-Pin + TinyLFU/Bypass ===\n";
    const char* env_dir = std::getenv("WARPGRID_QWEN4_Q3_DIR");
    const std::string model_dir = (env_dir && env_dir[0]) ? std::string(env_dir) : std::string();
    if (model_dir.empty() || !std::filesystem::exists(model_dir + "/model.safetensors.index.json")) {
        std::cout << "  [SKIP] Set WARPGRID_QWEN4_Q3_DIR to run real-shard T3 test\n";
        return;
    }

    SafetensorsFile st;
    st.open(model_dir);

    const int D = 2048;
    const int inter = 512;
    const int K = 8;
    const int T = 24;
    const int num_experts = 256;

    // Part A: Async 2-Wave Bank Stress — Reference Pool (256 VRAM) vs Tight Pool (32 VRAM, wave_cap=16)
    {
        ink::Qwen4MoeTierPool pool_ref;
        ink::Qwen4MoeTierPool pool_async;
        pool_ref.init(st, 2, num_experts, D, inter, 256, 512, T, K, 0, true, true);
        pool_async.init(st, 2, num_experts, D, inter, 32, 128, T, K, 0, false, true);

        std::mt19937 rng(1403);
        std::uniform_real_distribution<float> x_dist(-0.6f, 0.6f);
        std::vector<__nv_bfloat16> h_x((size_t)T * D);
        for (auto& v : h_x) v = __float2bfloat16(x_dist(rng));

        __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out_ref = nullptr, *d_out_async = nullptr;
        int32_t* d_topk_ids = nullptr;
        float* d_topk_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * T * D));
        CUDA_CHECK(cudaMalloc(&d_act, sizeof(__nv_bfloat16) * T * K * inter));
        CUDA_CHECK(cudaMalloc(&d_out_ref, sizeof(__nv_bfloat16) * T * D));
        CUDA_CHECK(cudaMalloc(&d_out_async, sizeof(__nv_bfloat16) * T * D));
        CUDA_CHECK(cudaMalloc(&d_topk_ids, sizeof(int32_t) * T * K));
        CUDA_CHECK(cudaMalloc(&d_topk_w, sizeof(float) * T * K));
        CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), sizeof(__nv_bfloat16) * T * D, cudaMemcpyHostToDevice, stream));

        bool all_prefill_exact = true;
        for (int iter = 0; iter < 6; ++iter) {
            int layer = iter % 2;
            std::vector<int32_t> h_ids(T * K);
            std::vector<float> h_w(T * K);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    // Touch ~110 unique experts per call -> 7 waves on pool_async (heavy 2-bank H2D/compute overlap!)
                    h_ids[t * K + k] = (iter * 37 + t * 5 + k * 13) % num_experts;
                    h_w[t * K + k] = 0.05f + 0.02f * k;
                }
            }
            CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids.data(), sizeof(int32_t) * T * K, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_w.data(), sizeof(float) * T * K, cudaMemcpyHostToDevice, stream));

            pool_ref.execute_layer(layer, d_x, d_topk_ids, d_topk_w, d_act, d_out_ref, T, stream);
            // Delay compute stream before pool_async to widen H2D vs compute race window
            q4_test_stream_delay_kernel<<<1, 1, 0, stream>>>(400000ULL, nullptr);
            pool_async.execute_layer(layer, d_x, d_topk_ids, d_topk_w, d_act, d_out_async, T, stream);

            std::vector<uint16_t> out_a(T * D), out_b(T * D);
            CUDA_CHECK(cudaMemcpyAsync(out_a.data(), d_out_ref, out_a.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(out_b.data(), d_out_async, out_b.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (std::memcmp(out_a.data(), out_b.data(), out_a.size() * 2) != 0) {
                all_prefill_exact = false;
                break;
            }
        }
        CHECK(all_prefill_exact, "T3.1: 6-iter multi-wave async h2d_stream_ + 2-bank stress BIT-IDENTICAL (memcmp == 0)");
        CHECK(pool_async.telemetry().prefill_waves >= 30, "T3.1: async stress exercised >= 30 overlapping waves");

        bool all_decode_exact = true;
        for (int step = 0; step < 12; ++step) {
            int layer = step % 2;
            std::vector<int32_t> h_ids(K);
            std::vector<float> h_w(K);
            for (int k = 0; k < K; ++k) {
                h_ids[k] = (step * 19 + k * 11) % num_experts;
                h_w[k] = 0.125f;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids.data(), sizeof(int32_t) * K, cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_w.data(), sizeof(float) * K, cudaMemcpyHostToDevice, stream));

            pool_ref.execute_layer(layer, d_x, d_topk_ids, d_topk_w, d_act, d_out_ref, 1, stream);
            pool_async.execute_layer(layer, d_x, d_topk_ids, d_topk_w, d_act, d_out_async, 1, stream);

            std::vector<uint16_t> out_a(D), out_b(D);
            CUDA_CHECK(cudaMemcpyAsync(out_a.data(), d_out_ref, out_a.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(out_b.data(), d_out_async, out_b.size() * 2, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            if (std::memcmp(out_a.data(), out_b.data(), out_a.size() * 2) != 0) {
                all_decode_exact = false;
                break;
            }
        }
        CHECK(all_decode_exact, "T3.2: 12 consecutive async T=1 decode steps BIT-IDENTICAL (memcmp == 0)");

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_act));
        CUDA_CHECK(cudaFree(d_out_ref));
        CUDA_CHECK(cudaFree(d_out_async));
        CUDA_CHECK(cudaFree(d_topk_ids));
        CUDA_CHECK(cudaFree(d_topk_w));
    }

    // Part B: Dynamic Soft-Pin (layer 0 pinned) + Flush-Free TinyLFU + Bypass Ring (>= 2K)
    {
        // 400 VRAM slots: working_reserve=128 -> avail=272 -> max_soft_pin_layers = 1 (layer 0), decode_bypass = 32
        ink::Qwen4MoeTierPool pool_pol;
        pool_pol.init(st, 3, num_experts, D, inter, 400, 768, T, K, 0, true, true);
        CHECK(pool_pol.max_soft_pin_layers() == 1, "T3.3: dynamic soft-pin computed 1 layer for 400 VRAM slots");
        CHECK(pool_pol.decode_bypass_count() == 32, "T3.3: decode bypass ring sized to 32 slots (>= 2K)");

        __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out = nullptr;
        int32_t* d_topk_ids = nullptr;
        float* d_topk_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, sizeof(__nv_bfloat16) * T * D));
        CUDA_CHECK(cudaMalloc(&d_act, sizeof(__nv_bfloat16) * T * K * inter));
        CUDA_CHECK(cudaMalloc(&d_out, sizeof(__nv_bfloat16) * T * D));
        CUDA_CHECK(cudaMalloc(&d_topk_ids, sizeof(int32_t) * T * K));
        CUDA_CHECK(cudaMalloc(&d_topk_w, sizeof(float) * T * K));
        CUDA_CHECK(cudaMemsetAsync(d_x, 0, sizeof(__nv_bfloat16) * T * D, stream));

        // Chunk 1: Layer 0 touches 64 hot experts (0..63, each hit 3x -> freq >= 3);
        // Layers 1 & 2 flood 256 experts each (> 400 slots!) to prove layer 0 stays soft-pinned!
        std::vector<int32_t> h_ids_l0(T * K);
        std::vector<float> h_w(T * K, 0.125f);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                h_ids_l0[t * K + k] = (t * K + k) % 64; // 64 experts, each 3x
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(d_topk_w, h_w.data(), sizeof(float) * T * K, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids_l0.data(), sizeof(int32_t) * T * K, cudaMemcpyHostToDevice, stream));
        pool_pol.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out, T, stream);

        // Flood layers 1 and 2 with 240+ experts each (total 480 > 400 slots!)
        for (int l = 1; l <= 2; ++l) {
            for (int blk = 0; blk < 2; ++blk) {
                std::vector<int32_t> h_flood(T * K);
                for (int i = 0; i < T * K; ++i) {
                    h_flood[i] = (blk * 128 + (i % 128)) % num_experts;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_flood.data(), sizeof(int32_t) * T * K, cudaMemcpyHostToDevice, stream));
                pool_pol.execute_layer(l, d_x, d_topk_ids, d_topk_w, d_act, d_out, T, stream);
            }
        }

        // Chunk 2 on Layer 0: ALL 64 soft-pinned experts must be 100% VRAM HITS!
        uint64_t hits_before = pool_pol.telemetry().vram_hits;
        CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids_l0.data(), sizeof(int32_t) * T * K, cudaMemcpyHostToDevice, stream));
        pool_pol.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out, T, stream);
        uint64_t hits_delta = pool_pol.telemetry().vram_hits - hits_before;
        CHECK(hits_delta == 64, "T3.4: Soft-pinned Layer 0 preserved 64/64 (100%) VRAM hits across multi-layer flood");
        CHECK(pool_pol.expert_frequency(0, 0) >= 6, "T3.4: Prefill expert_to_tk seeded global frequency histogram");

        // Warm up layers 1 & 2 while Layer 0 is still soft-pinned so all main-cache residents have freq >= 3
        for (int rep = 0; rep < 3; ++rep) {
            for (int blk = 0; blk < 2; ++blk) {
                std::vector<int32_t> h_warm(T * K);
                for (int i = 0; i < T * K; ++i) h_warm[i] = (blk * 128 + (i % 128)) % num_experts;
                CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_warm.data(), sizeof(int32_t) * T * K, cudaMemcpyHostToDevice, stream));
                pool_pol.execute_layer(1, d_x, d_topk_ids, d_topk_w, d_act, d_out, T, stream);
                pool_pol.execute_layer(2, d_x, d_topk_ids, d_topk_w, d_act, d_out, T, stream);
            }
        }

        // Flush-free transition to Decode (T=1): verify immediate VRAM hits on Layer 0 without flush
        // (this also releases soft_pinned flags once per Codex M2 while keeping vram_map_ & TinyLFU intact)
        std::vector<int32_t> h_dec_hot = {0, 1, 2, 3, 4, 5, 6, 7};
        uint64_t dec_hits_before = pool_pol.telemetry().vram_hits;
        CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_dec_hot.data(), sizeof(int32_t) * K, cudaMemcpyHostToDevice, stream));
        pool_pol.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out, 1, stream);
        CHECK(pool_pol.telemetry().vram_hits - dec_hits_before == 8,
              "T3.5: Flush-free prefill->decode transition yielded 8/8 immediate VRAM hits");

        // Now send 32 cold decode experts (layer 0, experts 192..223, never seen -> freq=2 < resident freq>=6)
        uint64_t bypass_before = pool_pol.telemetry().bypass_inserts;
        for (int step = 0; step < 4; ++step) {
            std::vector<int32_t> h_cold(K);
            for (int k = 0; k < K; ++k) h_cold[k] = 192 + step * 8 + k; // unseen experts in layer 0
            CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_cold.data(), sizeof(int32_t) * K, cudaMemcpyHostToDevice, stream));
            pool_pol.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out, 1, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(pool_pol.telemetry().bypass_inserts > bypass_before,
              "T3.6: TinyLFU admission routed cold decode misses through bypass ring (bypass_inserts > 0)");
        // Verify hot expert (0, 0) was NOT evicted by the 32 cold misses!
        CHECK(pool_pol.get_vram_slot_for_expert(0, 0) >= 0,
              "T3.6: Hot expert (0,0) protected from eviction by TinyLFU + bypass ring");

        // Trio M2 check: boost (0, 0) frequency via decode (> 6), then run a new prefill and verify frequency is NOT demoted!
        for (int step = 0; step < 5; ++step) {
            CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_dec_hot.data(), sizeof(int32_t) * K, cudaMemcpyHostToDevice, stream));
            pool_pol.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out, 1, stream);
        }
        uint32_t freq_before_prefill2 = pool_pol.expert_frequency(0, 0);
        CUDA_CHECK(cudaMemcpyAsync(d_topk_ids, h_ids_l0.data(), sizeof(int32_t) * T * K, cudaMemcpyHostToDevice, stream));
        pool_pol.execute_layer(0, d_x, d_topk_ids, d_topk_w, d_act, d_out, T, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(freq_before_prefill2 > 6u && pool_pol.expert_frequency(0, 0) == freq_before_prefill2,
              "T3.7: Subsequent prefill never demotes hot decode expert frequency (Trio M2)");

        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_act));
        CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_topk_ids));
        CUDA_CHECK(cudaFree(d_topk_w));
    }
}

int main() {
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    CUBLAS_CHECK(cublasCreate(&cublas));
    CUBLAS_CHECK(cublasSetStream(cublas, stream));

    test_t1_nvfp4_tc_dtypes(cublas, stream);
    run_q3_parity_case(2048, 512, "Qwen4-35B-A3B hw16", stream);
    run_q3_parity_case(1024, 1024, "Generic w32 fallback", stream);
    test_t3_phase14c_async_tier_and_policy(stream);

    CUBLAS_CHECK(cublasDestroy(cublas));
    CUDA_CHECK(cudaStreamDestroy(stream));

    std::cout << "\n=========================================\n";
    std::cout << "SPEC-14 Milestone 1+2 Tests: " << g_pass << " PASS, " << g_fail << " FAIL\n";
    std::cout << "=========================================\n";
    return (g_fail == 0) ? 0 : 1;
}
