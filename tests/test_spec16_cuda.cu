// SPEC-16A CUDA Kernel Exactness & Stress Test (sm_89).
// Verifies 100% bit-exact argmax parity between Certified LM-Head Screen (both VRAM and
// packed Host-offload paths) and baseline qwen4_bf16_gemv_wide_kernel + qwen4_argmax_kernel,
// including tight gaps, exact ties, all-negative logits, NaN activations, and overflow fallback.

#include "certified_lm_head.hpp"
#include "sampling.hpp"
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

    // =========================================================================
    // SPEC-20A: Certified Q6_G64 LM-Head Screen CUDA Tests (exact parity,
    // GPU-vs-CPU bit-exact quantization, multi-tile K > 2048, fail-closed guards)
    // =========================================================================
    {
        constexpr int G = K / ink::screen::kQ6GroupSize;
        const size_t q6_row_bytes = ink::screen::q6_g64_row_bytes(K);
        uint8_t* d_q6 = nullptr;
        uint16_t* d_sc_f16 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q6, static_cast<size_t>(V) * q6_row_bytes));
        CUDA_CHECK(cudaMalloc(&d_sc_f16, static_cast<size_t>(V) * G * sizeof(uint16_t)));

        // Restore non-zero h_W to d_W
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        ink::launch_qwen4_quantize_bf16_to_q6_g64_certified(d_W, d_q6, d_sc_f16, d_err, V, K, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        // 1. Verify bit-exact GPU vs CPU Q6_G64 packed payload, FP16 scales, and FP64 error bounds
        std::vector<uint8_t> h_q6_row(q6_row_bytes);
        std::vector<uint16_t> h_sc_row(G);
        CUDA_CHECK(cudaMemcpy(h_err.data(), d_err, V * sizeof(float), cudaMemcpyDeviceToHost));
        for (int r = 0; r < V; r += 1024) {
            CUDA_CHECK(cudaMemcpy(h_q6_row.data(), d_q6 + static_cast<size_t>(r) * q6_row_bytes,
                                  q6_row_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_sc_row.data(), d_sc_f16 + static_cast<size_t>(r) * G,
                                  G * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            std::vector<uint8_t> cpu_q6(q6_row_bytes);
            std::vector<uint16_t> cpu_sc(G);
            float cpu_err = 0.0f;
            ink::screen::quantize_row_bf16_to_q6_g64_certified(
                reinterpret_cast<const uint16_t*>(&h_W[static_cast<size_t>(r) * K]), K,
                cpu_q6.data(), cpu_sc.data(), cpu_err);
            CHECK(std::memcmp(cpu_sc.data(), h_sc_row.data(), G * sizeof(uint16_t)) == 0);
            CHECK(std::memcmp(cpu_q6.data(), h_q6_row.data(), q6_row_bytes) == 0);
            CHECK(std::fabs(cpu_err - h_err[r]) <= 1e-5f);
        }
        std::printf("[PASS] SPEC-20A GPU vs CPU Q6_G64 bit-exact pack, FP16 scales & FP64 error bound parity\n");

        // 2. 32/32 exact BF16 argmax parity across peaked, diffuse, all-negative, exact-tie & near-tie vectors
        int q6_early1 = 0, q6_multi = 0;
        uint64_t q6_surv_sum = 0;
        for (int tc = 0; tc < 32; ++tc) {
            if (tc == 0) {
                for (int j = 0; j < K; ++j) h_x[j] = f32_to_bf16(__bfloat162float(h_W[static_cast<size_t>(500) * K + j]) * 30.0f);
            } else if (tc == 1) {
                for (int j = 0; j < K; ++j) h_x[j] = f32_to_bf16(-std::fabs(__bfloat162float(h_W[j])) * 20.0f);
            } else if (tc == 2) {
                for (int j = 0; j < K; ++j) {
                    float a = __bfloat162float(h_W[static_cast<size_t>(100) * K + j]);
                    float b = __bfloat162float(h_W[static_cast<size_t>(200) * K + j]);
                    h_x[j] = f32_to_bf16(15.0f * (a + b) + 0.05f * nd(rng));
                }
            } else {
                int tgt = (tc * 499) % V;
                float gain = (tc % 2 == 0) ? 20.0f : 3.5f;
                for (int j = 0; j < K; ++j) {
                    h_x[j] = f32_to_bf16(gain * __bfloat162float(h_W[static_cast<size_t>(tgt) * K + j]) + 0.4f * nd(rng));
                }
            }
            CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            ink::launch_qwen4_bf16_gemv(d_x, d_W, d_logits, V, K, nullptr);
            ink::launch_qwen4_argmax(d_logits, V, d_arg_base, nullptr);

            ink::launch_qwen4_head_screen_q6_g64(
                d_x, d_q6, d_sc_f16, d_err, d_yhat, d_xnorm, d_lmax, d_surv, d_sc, d_nf, V, K, S_max, nullptr);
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
                q6_surv_sum += static_cast<uint64_t>(sc);
                if (sc == 1) ++q6_early1;
                else ++q6_multi;

                if (sc >= 2 && sc <= S_max) {
                    CUDA_CHECK(cudaMemcpy(h_surv.data(), d_surv, sizeof(int32_t) * sc, cudaMemcpyDeviceToHost));
                    for (int i = 0; i < sc; ++i) {
                        std::memcpy(&h_packed[static_cast<size_t>(i) * K],
                                    &h_W[static_cast<size_t>(h_surv[i]) * K], K * sizeof(__nv_bfloat16));
                    }
                    CUDA_CHECK(cudaMemcpy(d_packed, h_packed.data(),
                                          static_cast<size_t>(sc) * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                    int32_t packed_id = -1;
                    ink::launch_qwen4_lm_head_screen_refine_packed(d_x, d_packed, d_surv, sc, d_surv_logits, d_arg_scr, K, nullptr);
                    CUDA_CHECK(cudaMemcpy(&packed_id, d_arg_scr, sizeof(int32_t), cudaMemcpyDeviceToHost));
                    CHECK(packed_id == base_id);
                }
            } else {
                q6_surv_sum += static_cast<uint64_t>(V);
            }
        }
        const double avg_surv = static_cast<double>(q6_surv_sum) / 32.0;
        const double prune_pct = (1.0 - avg_surv / static_cast<double>(V)) * 100.0;
        CHECK(q6_early1 > 0 && q6_multi > 0);
        CHECK(prune_pct > 95.0);
        std::printf("[PASS] SPEC-20A Q6_G64 32/32 GPU exact BF16 argmax parity (VRAM + Packed | early1=%d, multi=%d, avg_surv=%.2f, prune=%.3f%%)\n",
                    q6_early1, q6_multi, avg_surv, prune_pct);

        // 3. Fail-closed NaN activation guard under Q6_G64
        h_x[11] = f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        ink::launch_qwen4_head_screen_q6_g64(
            d_x, d_q6, d_sc_f16, d_err, d_yhat, d_xnorm, d_lmax, d_surv, d_sc, d_nf, V, K, S_max, nullptr);
        ink::launch_qwen4_lm_head_screen_refine_vram(
            d_x, d_W, d_surv, d_sc, d_nf, d_surv_logits, d_arg_scr, d_fb, K, S_max, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t q6_nf = 0, q6_fb = 0;
        CUDA_CHECK(cudaMemcpy(&q6_nf, d_nf, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&q6_fb, d_fb, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(q6_nf == 1 && q6_fb == 1);

        // 4. Fail-closed NaN weight row guard under Q6_G64
        h_x[11] = f32_to_bf16(1.0f);
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        __nv_bfloat16 bf_nan = f32_to_bf16(std::numeric_limits<float>::quiet_NaN());
        CUDA_CHECK(cudaMemcpy(d_W + static_cast<size_t>(123) * K + 77, &bf_nan, sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        ink::launch_qwen4_quantize_bf16_to_q6_g64_certified(d_W, d_q6, d_sc_f16, d_err, V, K, nullptr);
        float err123 = 0.0f;
        CUDA_CHECK(cudaMemcpy(&err123, d_err + 123, sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(!std::isfinite(err123));
        ink::launch_qwen4_head_screen_q6_g64(
            d_x, d_q6, d_sc_f16, d_err, d_yhat, d_xnorm, d_lmax, d_surv, d_sc, d_nf, V, K, S_max, nullptr);
        ink::launch_qwen4_lm_head_screen_refine_vram(
            d_x, d_W, d_surv, d_sc, d_nf, d_surv_logits, d_arg_scr, d_fb, K, S_max, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(&q6_nf, d_nf, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&q6_fb, d_fb, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(q6_nf == 1 && q6_fb == 1);

        // 5. Fail-closed uniform zero weights under Q6_G64 -> survivor overflow fallback
        CUDA_CHECK(cudaMemset(d_W, 0, h_W.size() * sizeof(__nv_bfloat16)));
        ink::launch_qwen4_quantize_bf16_to_q6_g64_certified(d_W, d_q6, d_sc_f16, d_err, V, K, nullptr);
        ink::launch_qwen4_head_screen_q6_g64(
            d_x, d_q6, d_sc_f16, d_err, d_yhat, d_xnorm, d_lmax, d_surv, d_sc, d_nf, V, K, S_max, nullptr);
        ink::launch_qwen4_lm_head_screen_refine_vram(
            d_x, d_W, d_surv, d_sc, d_nf, d_surv_logits, d_arg_scr, d_fb, K, S_max, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        int32_t q6_sc_ov = 0, q6_fb_ov = 0;
        CUDA_CHECK(cudaMemcpy(&q6_sc_ov, d_sc, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&q6_fb_ov, d_fb, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK(q6_sc_ov > S_max && q6_fb_ov == 1);
        std::printf("[PASS] SPEC-20A Q6_G64 GPU fail-closed guards (NaN act, NaN weight, overflow sc=%d)\n", q6_sc_ov);

        // 6. Multi-tile K > 2048 (K = 3072, G = 48 groups -> 2 shared-memory tiles!)
        {
            constexpr int V2 = 1024;
            constexpr int K2 = 3072;
            constexpr int G2 = K2 / ink::screen::kQ6GroupSize;
            std::vector<__nv_bfloat16> h_W2(static_cast<size_t>(V2) * K2);
            for (auto& v : h_W2) v = f32_to_bf16(nd(rng));
            std::vector<__nv_bfloat16> h_x2(K2);
            for (int j = 0; j < K2; ++j) h_x2[j] = f32_to_bf16(18.0f * __bfloat162float(h_W2[static_cast<size_t>(333) * K2 + j]) + 0.3f * nd(rng));

            __nv_bfloat16 *d_W2 = nullptr, *d_x2 = nullptr, *d_log2 = nullptr;
            uint8_t* d_q6_2 = nullptr;
            uint16_t* d_sc2 = nullptr;
            float* d_err2 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_W2, h_W2.size() * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_x2, K2 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_log2, V2 * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_q6_2, static_cast<size_t>(V2) * ink::screen::q6_g64_row_bytes(K2)));
            CUDA_CHECK(cudaMalloc(&d_sc2, static_cast<size_t>(V2) * G2 * sizeof(uint16_t)));
            CUDA_CHECK(cudaMalloc(&d_err2, V2 * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_W2, h_W2.data(), h_W2.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_x2, h_x2.data(), K2 * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            ink::launch_qwen4_quantize_bf16_to_q6_g64_certified(d_W2, d_q6_2, d_sc2, d_err2, V2, K2, nullptr);
            ink::launch_qwen4_bf16_gemv(d_x2, d_W2, d_log2, V2, K2, nullptr);
            ink::launch_qwen4_argmax(d_log2, V2, d_arg_base, nullptr);
            ink::launch_qwen4_head_screen_q6_g64(
                d_x2, d_q6_2, d_sc2, d_err2, d_yhat, d_xnorm, d_lmax, d_surv, d_sc, d_nf, V2, K2, S_max, nullptr);
            ink::launch_qwen4_lm_head_screen_refine_vram(
                d_x2, d_W2, d_surv, d_sc, d_nf, d_surv_logits, d_arg_scr, d_fb, K2, S_max, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            int32_t b2 = -1, s2 = -1, fb2 = -1;
            CUDA_CHECK(cudaMemcpy(&b2, d_arg_base, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&s2, d_arg_scr, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(&fb2, d_fb, sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK(fb2 == 0 && s2 == b2 && s2 == 333);
            std::printf("[PASS] SPEC-20A Q6_G64 multi-tile K=3072 (G=48) exact BF16 argmax parity (id=%d)\n", s2);

            cudaFree(d_W2); cudaFree(d_x2); cudaFree(d_log2);
            cudaFree(d_q6_2); cudaFree(d_sc2); cudaFree(d_err2);
        }

        // 7. SPEC-20C: Certified Sampling LM-Head Screen (temp > 0: top_k, min_p, tail-mass, bias+DRY)
        {
            // Plant 28 correlated candidate rows around a realistic unit-scale subspace (like real LLM lm_head)
            std::vector<__nv_bfloat16> h_W_samp = h_W;
            std::vector<float> base_dir(K);
            for (int j = 0; j < K; ++j) base_dir[j] = nd(rng);
            for (int rk = 0; rk < 28; ++rk) {
                const int r_id = (1000 + rk * 137) % V;
                const float alpha = 1.0f - 0.015f * static_cast<float>(rk);
                for (int j = 0; j < K; ++j) {
                    h_W_samp[static_cast<size_t>(r_id) * K + j] =
                        f32_to_bf16(alpha * base_dir[j] + 0.15f * nd(rng));
                }
            }
            CUDA_CHECK(cudaMemcpy(d_W, h_W_samp.data(), h_W_samp.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            ink::launch_qwen4_quantize_bf16_to_q6_g64_certified(d_W, d_q6, d_sc_f16, d_err, V, K, nullptr);

            uint32_t* d_hist = nullptr;
            int32_t* d_tt = nullptr;
            float *d_thresh = nullptr, *d_lmax_safe = nullptr, *d_pmass = nullptr;
            CUDA_CHECK(cudaMalloc(&d_hist, 256 * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&d_tt, sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&d_thresh, sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_lmax_safe, sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pmass, sizeof(float)));

            std::vector<float> h_base_logits(V);
            std::vector<__nv_bfloat16> h_base_bf16(V);
            std::vector<float> h_surv_logits(S_max);
            std::vector<int32_t> h_surv_s(S_max);

            struct SampleCfg {
                const char* name;
                float temp;
                float top_p;
                int top_k;
                float min_p;
                int32_t bias_tok;
                float bias_val;
                bool use_dry;
            };
            const SampleCfg cfgs[] = {
                {"Coding_t0.2_k20_p0.95", 0.20f, 0.95f, 20, 0.0f, -1, 0.0f, false},
                {"Qwen_t0.7_k20_p0.80", 0.70f, 0.80f, 20, 0.0f, -1, 0.0f, false},
                {"MinP_t0.5_mp0.05",    0.50f, 0.95f,  0, 0.05f, -1, 0.0f, false},
                {"Tail_t0.2_p0.95",     0.20f, 0.95f,  0, 0.0f, -1, 0.0f, false},
                {"BiasDRY_t0.4_k20",    0.40f, 0.90f, 20, 0.0f, 555, 6.0f, true},
            };

            uint64_t total_surv_s = 0;
            int total_cases = 0;
            int certified_hits = 0;
            for (int cidx = 0; cidx < 5; ++cidx) {
                const auto& scfg = cfgs[cidx];
                for (int trial = 0; trial < 4; ++trial) {
                    const int target = (1000 + trial * 137) % V;
                    const int target2 = (1000 + (trial + 1) * 137) % V;
                    for (int j = 0; j < K; ++j) {
                        float v = 22.0f * base_dir[j] +
                                  3.0f * __bfloat162float(h_W_samp[static_cast<size_t>(target) * K + j]) +
                                  2.0f * __bfloat162float(h_W_samp[static_cast<size_t>(target2) * K + j]) +
                                  0.25f * nd(rng);
                        h_x[j] = f32_to_bf16(v);
                    }
                    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

                    // Baseline exact full-vocab BF16 logits
                    ink::launch_qwen4_bf16_gemv(d_x, d_W, d_logits, V, K, nullptr);
                    CUDA_CHECK(cudaMemcpy(h_base_bf16.data(), d_logits, V * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                    for (int r = 0; r < V; ++r) h_base_logits[r] = __bfloat162float(h_base_bf16[r]);

                    std::vector<std::pair<int32_t, float>> dry;
                    if (scfg.use_dry) {
                        dry.push_back({target, 2.5f});
                        dry.push_back({target2, 1.0f});
                        std::sort(dry.begin(), dry.end());
                    }
                    const auto* dp = dry.empty() ? nullptr : &dry;
                    auto ref_dist = ink::build_filtered_distribution(
                        h_base_logits.data(), V, scfg.temp, scfg.top_p, 0.0f,
                        scfg.bias_tok, scfg.bias_val, scfg.top_k, scfg.min_p, dp);

                    // SPEC-20C Q6_G64 sampled screen + packed BF16 refine
                    const int top_k_eff = (scfg.top_k > 0) ? (scfg.top_k + static_cast<int>(dry.size())) : 0;
                    const float dry_shift = scfg.use_dry ? 2.5f : 0.0f;
                    ink::launch_qwen4_head_screen_q6_g64_sampled(
                        d_x, d_q6, d_sc_f16, d_err, d_yhat, d_xnorm, d_lmax,
                        d_hist, d_thresh, d_lmax_safe, d_pmass, d_tt,
                        d_surv, d_sc, d_nf, V, K, S_max,
                        scfg.temp, scfg.top_p, top_k_eff, scfg.min_p, dry_shift, scfg.bias_tok, nullptr);
                    CUDA_CHECK(cudaDeviceSynchronize());

                    int32_t nf = 0, sc = 0, tt = 0;
                    float pmass = 0.0f, tau_val = -1e30f;
                    CUDA_CHECK(cudaMemcpy(&nf, d_nf, sizeof(int32_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&sc, d_sc, sizeof(int32_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&tt, d_tt, sizeof(int32_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&pmass, d_pmass, sizeof(float), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(&tau_val, d_thresh, sizeof(float), cudaMemcpyDeviceToHost));
                    if (!(nf == 0 && sc >= 1 && sc <= S_max)) {
                        std::fprintf(stderr, "SPEC-20C fail cfg=%s trial=%d nf=%d sc=%d pmass=%g\n",
                                     scfg.name, trial, nf, sc, pmass);
                    }
                    CHECK(nf == 0 && sc >= 1 && sc <= S_max);
                    CUDA_CHECK(cudaMemcpy(h_surv_s.data(), d_surv, sizeof(int32_t) * sc, cudaMemcpyDeviceToHost));

                    // Packed Host-offload refinement path
                    for (int i = 0; i < sc; ++i) {
                        std::memcpy(&h_packed[static_cast<size_t>(i) * K],
                                    &h_W_samp[static_cast<size_t>(h_surv_s[i]) * K], K * sizeof(__nv_bfloat16));
                    }
                    CUDA_CHECK(cudaMemcpy(d_packed, h_packed.data(),
                                          static_cast<size_t>(sc) * K * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                    ink::launch_qwen4_lm_head_screen_refine_packed_logits(d_x, d_packed, sc, d_surv_logits, K, nullptr);
                    CUDA_CHECK(cudaMemcpy(h_surv_logits.data(), d_surv_logits, sizeof(float) * sc, cudaMemcpyDeviceToHost));

                    bool cert_ok = false;
                    auto got_dist = ink::screen::build_filtered_distribution_from_survivors(
                        h_surv_s.data(), h_surv_logits.data(), sc, V,
                        scfg.temp, scfg.top_p, scfg.top_k, scfg.min_p,
                        scfg.bias_tok, scfg.bias_val, dp, static_cast<double>(pmass), cert_ok,
                        tt != 0, tau_val);
                    CHECK(cert_ok);
                    CHECK(got_dist.size() == ref_dist.size());
                    for (size_t i = 0; i < ref_dist.size(); ++i) {
                        CHECK(got_dist[i].second == ref_dist[i].second);
                        CHECK(std::fabs(got_dist[i].first - ref_dist[i].first) < 1e-13);
                    }
                    std::mt19937 r1(777 + total_cases), r2(777 + total_cases);
                    CHECK(ink::sample_from_distribution(got_dist, r1) == ink::sample_from_distribution(ref_dist, r2));

                    // Also verify VRAM refine logits path matches identically on first trial
                    if (trial == 0) {
                        std::vector<float> h_vram_logits(sc);
                        ink::launch_qwen4_lm_head_screen_refine_vram_logits(d_x, d_W, d_surv, sc, d_surv_logits, K, nullptr);
                        CUDA_CHECK(cudaMemcpy(h_vram_logits.data(), d_surv_logits, sizeof(float) * sc, cudaMemcpyDeviceToHost));
                        for (int i = 0; i < sc; ++i) CHECK(h_vram_logits[i] == h_surv_logits[i]);
                    }
                    total_surv_s += static_cast<uint64_t>(sc);
                    ++certified_hits;
                    ++total_cases;
                }
            }
            const double avg_s = static_cast<double>(total_surv_s) / static_cast<double>(total_cases);
            const double prune_s = (1.0 - avg_s / static_cast<double>(V)) * 100.0;
            CHECK(certified_hits == total_cases && prune_s > 90.0);
            std::printf("[PASS] SPEC-20C Q6_G64 Certified Sampling Screen %d/%d bit-exact parity (avg_surv=%.1f, prune=%.2f%%)\n",
                        certified_hits, total_cases, avg_s, prune_s);

            cudaFree(d_hist); cudaFree(d_tt); cudaFree(d_thresh); cudaFree(d_lmax_safe); cudaFree(d_pmass);
        }

        cudaFree(d_q6);
        cudaFree(d_sc_f16);
    }

    cudaFree(d_W); cudaFree(d_x); cudaFree(d_logits); cudaFree(d_packed);
    cudaFree(d_q); cudaFree(d_scale); cudaFree(d_err); cudaFree(d_yhat);
    cudaFree(d_xnorm); cudaFree(d_surv_logits); cudaFree(d_lmax);
    cudaFree(d_surv); cudaFree(d_sc); cudaFree(d_nf);
    cudaFree(d_arg_base); cudaFree(d_arg_scr); cudaFree(d_fb);
    std::printf("SPEC-16 + SPEC-20A + SPEC-20C CUDA tests: ALL PASSED!\n");
    return 0;
}
