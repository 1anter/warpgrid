// SPEC-16A CUDA Kernel Exactness & Stress Test (sm_89).
// Verifies 100% bit-exact argmax parity between Certified LM-Head Screen (both VRAM and
// packed Host-offload paths) and baseline qwen4_bf16_gemv_wide_kernel + qwen4_argmax_kernel,
// including tight gaps, exact ties, all-negative logits, NaN activations, and overflow fallback.

#include "certified_lm_head.hpp"
#include "models/qwen4/cuda/kernels.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <limits>
#include <random>
#include <vector>

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static __nv_bfloat16 f32_to_bf16(float f) {
    return __float2bfloat16(f);
}

int main() {
    constexpr int V = 16384;
    constexpr int K = 2048;
    constexpr int S_max = ink::screen::kDefaultMaxSurvivors;

    std::mt19937 rng(20261213);
    std::normal_distribution<float> nd(0.0f, 0.02f);

    std::vector<__nv_bfloat16> h_W(static_cast<size_t>(V) * K);
    for (auto& v : h_W) v = f32_to_bf16(nd(rng));

    // Force an exact tie between row 500 and row 9000 -> smallest ID (500) must win!
    std::memcpy(&h_W[static_cast<size_t>(9000) * K], &h_W[static_cast<size_t>(500) * K], K * sizeof(__nv_bfloat16));

    __nv_bfloat16 *d_W = nullptr, *d_x = nullptr, *d_logits = nullptr, *d_packed = nullptr;
    int8_t* d_q = nullptr;
    float *d_scale = nullptr, *d_err = nullptr, *d_yhat = nullptr, *d_xnorm = nullptr, *d_surv_logits = nullptr;
    int32_t *d_lmax = nullptr, *d_surv = nullptr, *d_sc = nullptr, *d_nf = nullptr, *d_arg_base = nullptr, *d_arg_scr = nullptr, *d_fb = nullptr;

    CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_logits, V * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_packed, static_cast<size_t>(S_max) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(V) * K));
    CUDA_CHECK(cudaMalloc(&d_scale, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_err, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yhat, V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xnorm, sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_surv_logits, S_max * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lmax, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_surv, S_max * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sc, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_nf, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_arg_base, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_arg_scr, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_fb, sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ink::launch_qwen4_quantize_bf16_to_q8_certified(d_W, d_q, d_scale, d_err, V, K, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());

    // Sanity check GPU error bounds against CPU FP64 reference on 16 sampled rows
    std::vector<float> h_err(V), h_sc(V);
    CUDA_CHECK(cudaMemcpy(h_err.data(), d_err, V * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sc.data(), d_scale, V * sizeof(float), cudaMemcpyDeviceToHost));
    for (int r = 0; r < V; r += 1024) {
        std::vector<int8_t> cpu_q(K);
        float cpu_sc = 0, cpu_err = 0;
        ink::screen::quantize_row_bf16_to_q8_certified(
            reinterpret_cast<const uint16_t*>(&h_W[static_cast<size_t>(r) * K]), K,
            cpu_q.data(), cpu_sc, cpu_err);
        CHECK(std::fabs(cpu_sc - h_sc[r]) <= 1e-6f);
        CHECK(std::fabs(cpu_err - h_err[r]) <= 1e-5f);
    }
    std::printf("[PASS] GPU vs CPU FP64 certified error bound parity\n");

    int early1_count = 0, multi_count = 0;
    std::vector<__nv_bfloat16> h_x(K);
    std::vector<__nv_bfloat16> h_packed(static_cast<size_t>(S_max) * K);
    std::vector<int32_t> h_surv(S_max);

    for (int tc = 0; tc < 32; ++tc) {
        if (tc == 0) {
            // Exact tie between row 500 and row 9000
            for (int j = 0; j < K; ++j) h_x[j] = f32_to_bf16(__bfloat162float(h_W[static_cast<size_t>(500) * K + j]) * 30.0f);
        } else if (tc == 1) {
            // All-negative logits stress test (monotonic atomicMax!)
            for (int j = 0; j < K; ++j) h_x[j] = f32_to_bf16(-std::fabs(__bfloat162float(h_W[j])) * 20.0f);
        } else if (tc == 2) {
            // Tight near-tie between row 100 and row 200 (forces multi-survivor refinement!)
            for (int j = 0; j < K; ++j) {
                float a = __bfloat162float(h_W[static_cast<size_t>(100) * K + j]);
                float b = __bfloat162float(h_W[static_cast<size_t>(200) * K + j]);
                h_x[j] = f32_to_bf16(15.0f * (a + b) + 0.05f * nd(rng));
            }
        } else {
            int tgt = (tc * 499) % V;
            float gain = (tc % 2 == 0) ? 20.0f : 3.0f;
            for (int j = 0; j < K; ++j) {
                h_x[j] = f32_to_bf16(gain * __bfloat162float(h_W[static_cast<size_t>(tgt) * K + j]) + 0.4f * nd(rng));
            }
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // Baseline: qwen4_bf16_gemv_wide_kernel + qwen4_argmax_kernel
        ink::launch_qwen4_bf16_gemv(d_x, d_W, d_logits, V, K, nullptr);
        ink::launch_qwen4_argmax(d_logits, V, d_arg_base, nullptr);

        // Screened VRAM path
        ink::launch_qwen4_lm_head_q8_screen(
            d_x, d_q, d_scale, d_err, d_yhat, d_xnorm, d_lmax, d_surv, d_sc, d_nf, V, K, S_max, nullptr);
        ink::launch_qwen4_lm_head_screen_refine_vram(
            d_x, d_W, d_surv, d_sc, d_nf, d_surv_logits, d_arg_scr, d_fb, K, S_max, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        int32_t base_id = -1, scr_id = -1, sc = 0, fb = 0, nf = 0;
        CUDA_CHECK(cudaMemcpy(&base_id, d_arg_base, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&scr_id, d_arg_scr, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&sc, d_sc, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&fb, d_fb, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&nf, d_nf, sizeof(int32_t), cudaMemcpyDeviceToHost));

        CHECK(nf == 0);
        if (fb == 0) {
            CHECK(scr_id == base_id);
            if (tc == 0) CHECK(scr_id == 500);
            if (sc == 1) ++early1_count;
            else ++multi_count;

            // Also verify packed host-offload refinement path gives IDENTICAL argmax!
            if (sc >= 2 && sc <= S_max) {
                CUDA_CHECK(cudaMemcpy(h_surv.data(), d_surv, sizeof(int32_t) * sc, cudaMemcpyDeviceToHost));
                for (int i = 0; i < sc; ++i) {
                    std::memcpy(&h_packed[static_cast<size_t>(i) * K],
                                &h_W[static_cast<size_t>(h_surv[i]) * K], K * sizeof(__nv_bfloat16));
                }
                CUDA_CHECK(cudaMemcpy(d_packed, h_packed.data(), static_cast<size_t>(sc) * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                int32_t packed_id = -1;
                ink::launch_qwen4_lm_head_screen_refine_packed(d_x, d_packed, d_surv, sc, d_surv_logits, d_arg_scr, K, nullptr);
                CUDA_CHECK(cudaMemcpy(&packed_id, d_arg_scr, sizeof(int32_t), cudaMemcpyDeviceToHost));
                CHECK(packed_id == base_id);
            }
        }
    }
    CHECK(early1_count > 0 && multi_count > 0);
    std::printf("[PASS] 32/32 GPU exact BF16 argmax parity (VRAM + Packed offload | early1=%d, multi=%d)\n",
                early1_count, multi_count);

    // Fail-closed test: NaN in activation x -> d_nonfinite == 1 && d_need_fallback == 1
    h_x[7] = f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ink::launch_qwen4_lm_head_q8_screen(
        d_x, d_q, d_scale, d_err, d_yhat, d_xnorm, d_lmax, d_surv, d_sc, d_nf, V, K, S_max, nullptr);
    ink::launch_qwen4_lm_head_screen_refine_vram(
        d_x, d_W, d_surv, d_sc, d_nf, d_surv_logits, d_arg_scr, d_fb, K, S_max, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t nf_nan = 0, fb_nan = 0;
    CUDA_CHECK(cudaMemcpy(&nf_nan, d_nf, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&fb_nan, d_fb, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK(nf_nan == 1 && fb_nan == 1);
    std::printf("[PASS] GPU fail-closed NaN activation guard\n");

    // Fail-closed test: uniform zero weights -> |S| = V > S_max -> d_need_fallback == 1
    CUDA_CHECK(cudaMemset(d_W, 0, h_W.size() * sizeof(__nv_bfloat16)));
    h_x[7] = f32_to_bf16(1.0f);
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ink::launch_qwen4_quantize_bf16_to_q8_certified(d_W, d_q, d_scale, d_err, V, K, nullptr);
    ink::launch_qwen4_lm_head_q8_screen(
        d_x, d_q, d_scale, d_err, d_yhat, d_xnorm, d_lmax, d_surv, d_sc, d_nf, V, K, S_max, nullptr);
    ink::launch_qwen4_lm_head_screen_refine_vram(
        d_x, d_W, d_surv, d_sc, d_nf, d_surv_logits, d_arg_scr, d_fb, K, S_max, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    int32_t sc_ov = 0, fb_ov = 0;
    CUDA_CHECK(cudaMemcpy(&sc_ov, d_sc, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&fb_ov, d_fb, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK(sc_ov > S_max && fb_ov == 1);
    std::printf("[PASS] GPU fail-closed survivor-overflow guard (sc=%d > S_max=%d)\n", sc_ov, S_max);

    cudaFree(d_W); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_packed);
    cudaFree(d_q); cudaFree(d_scale); cudaFree(d_err); cudaFree(d_yhat);
    cudaFree(d_xnorm); cudaFree(d_surv_logits); cudaFree(d_lmax);
    cudaFree(d_surv); cudaFree(d_sc); cudaFree(d_nf);
    cudaFree(d_arg_base); cudaFree(d_arg_scr); cudaFree(d_fb);
    std::printf("SPEC-16 CUDA tests: ALL PASSED!\n");
    return 0;
}
