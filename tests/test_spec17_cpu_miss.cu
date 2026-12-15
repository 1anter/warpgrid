// SPEC-17 Unit & Parity Tests:
//   1. SPEC-17A: Q3_G32_SYM_FP8 MoE CUDA vs independent scalar FP32 CPU ref, and
//      Hybrid 6-GPU + 2-CPU-AVX2 single-rounding FP32 merge parity.
//   2. SPEC-17C: qwen4_nvfp4_gs_gemv_t1_2row_kernel (even N, odd N tail, split_row dual gscale)
//      vs independent scalar FP32 CPU ref.
//   3. SPEC-17C: qwen4_hc_down_silu_inj_nvfp4_t1_kernel & qwen4_hc_up_mix_nvfp4_t1_kernel
//      vs independent scalar FP32 CPU ref.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "models/qwen4/cuda/kernels.cuh"
#include "models/qwen4/qwen4_q3_cpu_avx2.hpp"
#include "models/qwen4/qwen4_tier_pool.hpp"
#include "safetensors.hpp"

#define CHK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); return 1; } } while (0)

namespace {

static inline float e2m1_ref(uint8_t nib) {
    static constexpr float kTab[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return kTab[nib & 0xFu];
}

static inline float fp8_e4m3_ref(uint8_t b) {
    return ink::q4_cpu_detail::fp8_e4m3_lut()[b];
}

static inline float bf16_to_f32_ref(uint16_t u) {
    return ink::q4_cpu_detail::bf16_u16_to_f32(u);
}

static inline uint16_t f32_to_bf16_ref(float v) {
    __nv_bfloat16 b = __float2bfloat16(v);
    uint16_t u = 0;
    std::memcpy(&u, &b, 2);
    return u;
}

static inline float silu_ref(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float sigmoid_ref(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Independent scalar FP32 reference for Q3_G32_SYM_FP8 8-expert MoE
static void ref_moe_q3_scalar(
    const uint16_t* x_u16,
    const uint8_t* pool,
    const float* weights,
    int K_exp,
    const ink::Qwen4Q3ExpertSlotLayout& layout,
    int D, int inter,
    std::vector<uint16_t>& out_u16) {
    static constexpr float kQ3Lut[8] = {
        -2.151946f, -1.343909f, -0.756005f, -0.245094f,
         0.245094f,  0.756005f,  1.343909f,  2.151946f
    };
    std::vector<float> xf(D);
    for (int i = 0; i < D; ++i) xf[i] = bf16_to_f32_ref(x_u16[i]);

    std::vector<float> acc_out(D, 0.0f);
    std::vector<float> act_f(inter);
    const size_t gu_w_stride = (size_t)(D / 8) * 3;
    const size_t gu_sc_stride = (size_t)(D / 32);
    const size_t dn_w_stride = (size_t)(inter / 8) * 3;
    const size_t dn_sc_stride = (size_t)(inter / 32);

    auto q3_dot_row = [&](const uint8_t* wrow, const uint8_t* scrow, const float* vec, int len) -> float {
        double sum = 0.0;
        int ng = len / 32;
        for (int g = 0; g < ng; ++g) {
            const uint8_t* wb = wrow + (size_t)g * 12;
            uint32_t w0 = (uint32_t)wb[0] | ((uint32_t)wb[1] << 8) | ((uint32_t)wb[2] << 16) | ((uint32_t)wb[3] << 24);
            uint32_t w1 = (uint32_t)wb[4] | ((uint32_t)wb[5] << 8) | ((uint32_t)wb[6] << 16) | ((uint32_t)wb[7] << 24);
            uint32_t w2 = (uint32_t)wb[8] | ((uint32_t)wb[9] << 8) | ((uint32_t)wb[10] << 16) | ((uint32_t)wb[11] << 24);
            double gsum = 0.0;
            for (int j = 0; j < 32; ++j) {
                int bit = j * 3;
                uint32_t code = 0;
                if (bit < 32) {
                    code = (w0 >> bit) & 7u;
                    if (bit > 29) code |= (w1 << (32 - bit)) & 7u;
                } else if (bit < 64) {
                    int b1 = bit - 32;
                    code = (w1 >> b1) & 7u;
                    if (b1 > 29) code |= (w2 << (32 - b1)) & 7u;
                } else {
                    code = (w2 >> (bit - 64)) & 7u;
                }
                gsum += (double)kQ3Lut[code] * (double)vec[g * 32 + j];
            }
            sum += gsum * (double)fp8_e4m3_ref(scrow[g]);
        }
        return (float)sum;
    };

    for (int k = 0; k < K_exp; ++k) {
        const uint8_t* base = pool + (size_t)k * layout.slot_stride;
        float gate_gs = 0.f, up_gs = 0.f, down_gs = 0.f;
        std::memcpy(&gate_gs, base + layout.gate_gs_off, 4);
        std::memcpy(&up_gs,   base + layout.up_gs_off, 4);
        std::memcpy(&down_gs, base + layout.down_gs_off, 4);
        for (int r = 0; r < inter; ++r) {
            float gv = q3_dot_row(base + layout.gate_q3_off + r * gu_w_stride,
                                  base + layout.gate_sc_off + r * gu_sc_stride, xf.data(), D) * gate_gs;
            float uv = q3_dot_row(base + layout.up_q3_off + r * gu_w_stride,
                                  base + layout.up_sc_off + r * gu_sc_stride, xf.data(), D) * up_gs;
            act_f[r] = bf16_to_f32_ref(f32_to_bf16_ref(silu_ref(gv) * uv));
        }
        for (int d = 0; d < D; ++d) {
            float dv = q3_dot_row(base + layout.down_q3_off + d * dn_w_stride,
                                  base + layout.down_sc_off + d * dn_sc_stride, act_f.data(), inter) * down_gs;
            acc_out[d] += dv * weights[k];
        }
    }
    out_u16.resize(D);
    for (int d = 0; d < D; ++d) out_u16[d] = f32_to_bf16_ref(acc_out[d]);
}

// Independent scalar FP32 reference for NVFP4 GEMV (with optional split_row + gscale2)
static void ref_nvfp4_gemv_scalar(
    const uint16_t* x_u16, const uint8_t* w_fp4, const uint8_t* w_sc,
    float gs1, int split_row, float gs2, int N, int K,
    std::vector<uint16_t>& out_u16) {
    out_u16.resize(N);
    std::vector<float> xf(K);
    for (int i = 0; i < K; ++i) xf[i] = bf16_to_f32_ref(x_u16[i]);
    const int ng = K / 16;
    for (int n = 0; n < N; ++n) {
        double sum = 0.0;
        const uint8_t* wr = w_fp4 + (size_t)n * (K / 2);
        const uint8_t* sr = w_sc + (size_t)n * ng;
        for (int g = 0; g < ng; ++g) {
            double gsum = 0.0;
            for (int j = 0; j < 8; ++j) {
                uint8_t b = wr[g * 8 + j];
                gsum += (double)e2m1_ref(b & 0xFu) * (double)xf[g * 16 + j * 2 + 0];
                gsum += (double)e2m1_ref(b >> 4)   * (double)xf[g * 16 + j * 2 + 1];
            }
            sum += gsum * (double)fp8_e4m3_ref(sr[g]);
        }
        float gs = (split_row > 0 && n >= split_row) ? gs2 : gs1;
        out_u16[n] = f32_to_bf16_ref((float)(sum * (double)gs));
    }
}

struct DiffStats {
    float max_abs = 0.0f;
    double l2_rel = 0.0;
    int exact_bf16 = 0;
};

static DiffStats compare_bf16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
    DiffStats s;
    double err_sq = 0.0, ref_sq = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        float fa = bf16_to_f32_ref(a[i]);
        float fb = bf16_to_f32_ref(b[i]);
        float d = std::fabs(fa - fb);
        if (d > s.max_abs) s.max_abs = d;
        err_sq += (double)d * (double)d;
        ref_sq += (double)fa * (double)fa;
        if (a[i] == b[i]) ++s.exact_bf16;
    }
    s.l2_rel = std::sqrt(err_sq / (ref_sq + 1e-12));
    return s;
}

static int test_spec17a_moe_and_cpu_miss() {
    const int D = 2048;
    const int inter = 512;
    const int K = 8;
    const auto layout = ink::Qwen4Q3ExpertSlotLayout::compute(D, inter);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_int_distribution<int> scdist(0x20, 0x48);

    std::vector<uint8_t> h_pool(layout.slot_stride * K, 0);
    for (int k = 0; k < K; ++k) {
        uint8_t* base = h_pool.data() + k * layout.slot_stride;
        for (size_t i = 0; i < layout.slot_stride; ++i) base[i] = static_cast<uint8_t>(bdist(rng));
        const size_t gu_sc_bytes = (size_t)inter * (D / 32);
        const size_t dn_sc_bytes = (size_t)D * (inter / 32);
        for (size_t i = 0; i < gu_sc_bytes; ++i) {
            base[layout.gate_sc_off + i] = static_cast<uint8_t>(scdist(rng));
            base[layout.up_sc_off + i]   = static_cast<uint8_t>(scdist(rng));
        }
        for (size_t i = 0; i < dn_sc_bytes; ++i) {
            base[layout.down_sc_off + i] = static_cast<uint8_t>(scdist(rng));
        }
        float gs = 0.015f + 0.002f * k;
        std::memcpy(base + layout.gate_gs_off, &gs, sizeof(float));
        std::memcpy(base + layout.up_gs_off,   &gs, sizeof(float));
        std::memcpy(base + layout.down_gs_off, &gs, sizeof(float));
    }

    std::vector<uint16_t> h_x_u16(D);
    for (int i = 0; i < D; ++i) h_x_u16[i] = f32_to_bf16_ref(xdist(rng));
    float h_weights[K] = {0.22f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.07f, 0.05f};

    std::vector<uint16_t> ref_scalar_u16;
    ref_moe_q3_scalar(h_x_u16.data(), h_pool.data(), h_weights, K, layout, D, inter, ref_scalar_u16);

    uint8_t* d_pool = nullptr;
    const uint8_t** d_ptrs = nullptr;
    __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out_gpu = nullptr, *d_out_hyb = nullptr;
    float *d_w = nullptr, *d_cpu_f32 = nullptr, *d_gpu_f32 = nullptr;
    CHK(cudaMalloc(&d_pool, h_pool.size()));
    CHK(cudaMemcpy(d_pool, h_pool.data(), h_pool.size(), cudaMemcpyHostToDevice));
    std::vector<const uint8_t*> h_ptrs(K);
    for (int k = 0; k < K; ++k) h_ptrs[k] = d_pool + k * layout.slot_stride;
    CHK(cudaMalloc(&d_ptrs, K * sizeof(uint8_t*)));
    CHK(cudaMemcpy(d_ptrs, h_ptrs.data(), K * sizeof(uint8_t*), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_x, D * sizeof(__nv_bfloat16)));
    CHK(cudaMemcpy(d_x, h_x_u16.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_act, K * inter * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_gpu, D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_hyb, D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_w, K * sizeof(float)));
    CHK(cudaMemcpy(d_w, h_weights, K * sizeof(float), cudaMemcpyHostToDevice));
    CHK(cudaMalloc(&d_cpu_f32, D * sizeof(float)));
    CHK(cudaMalloc(&d_gpu_f32, D * sizeof(float)));

    ink::Qwen4SlotIdsK8 all_gpu{};
    for (int k = 0; k < K; ++k) all_gpu.s[k] = k;
    ink::launch_qwen4_moe_q3_gate_up_slot_t1_val(d_x, all_gpu, d_ptrs, layout, d_act, D, inter, 0);
    ink::launch_qwen4_moe_q3_down_slot_t1_val(d_act, all_gpu, d_w, d_ptrs, layout, d_out_gpu, D, inter, 0);
    CHK(cudaDeviceSynchronize());

    // Hybrid split: 6 experts on GPU (FP32 partial) + 2 RAM-miss experts on CPU AVX2 (FP32 partial), single BF16 round
    ink::Qwen4SlotIdsK8 gpu6{};
    for (int k = 0; k < 6; ++k) gpu6.s[k] = k;
    gpu6.s[6] = -1;
    gpu6.s[7] = -1;
    ink::Qwen4CpuMissExecutor exec(8);
    ink::Qwen4CpuMissExecutor::ExpertTask tasks[2] = {
        {h_pool.data() + 6 * layout.slot_stride, h_weights[6]},
        {h_pool.data() + 7 * layout.slot_stride, h_weights[7]},
    };
    std::vector<float> h_cpu_out(D, 0.0f);
    exec.execute_t1(h_x_u16.data(), tasks, 2, layout, D, inter, h_cpu_out.data());
    auto t0 = std::chrono::steady_clock::now();
    const int iters = 20;
    for (int it = 0; it < iters; ++it) {
        exec.execute_t1(h_x_u16.data(), tasks, 2, layout, D, inter, h_cpu_out.data());
    }
    double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;

    ink::launch_qwen4_moe_q3_gate_up_slot_t1_val(d_x, gpu6, d_ptrs, layout, d_act, D, inter, 0);
    ink::launch_qwen4_moe_q3_down_slot_t1_val(d_act, gpu6, d_w, d_ptrs, layout, d_out_hyb, D, inter, 0, d_gpu_f32);
    CHK(cudaMemcpy(d_cpu_f32, h_cpu_out.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    ink::launch_qwen4_add_f32_to_bf16(d_out_hyb, d_cpu_f32, D, 0, d_gpu_f32);
    CHK(cudaDeviceSynchronize());

    std::vector<uint16_t> gpu_u16(D), hyb_u16(D);
    CHK(cudaMemcpy(gpu_u16.data(), d_out_gpu, D * 2, cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(hyb_u16.data(), d_out_hyb, D * 2, cudaMemcpyDeviceToHost));

    DiffStats s_gpu = compare_bf16(ref_scalar_u16, gpu_u16);
    DiffStats s_hyb = compare_bf16(gpu_u16, hyb_u16);
    printf("[test_spec17a] GPU vs ScalarRef: exact_bf16=%d/%d (%.2f%%) max_abs=%.6f l2_rel=%.6f\n",
           s_gpu.exact_bf16, D, 100.0 * s_gpu.exact_bf16 / D, s_gpu.max_abs, s_gpu.l2_rel);
    printf("[test_spec17a] Hybrid(6GPU+2CPU-AVX2, %dT, %.3f ms) vs GPU: exact_bf16=%d/%d (%.2f%%) max_abs=%.6f l2_rel=%.6f\n",
           exec.num_threads(), cpu_ms, s_hyb.exact_bf16, D, 100.0 * s_hyb.exact_bf16 / D, s_hyb.max_abs, s_hyb.l2_rel);

    cudaFree(d_pool); cudaFree(d_ptrs); cudaFree(d_x); cudaFree(d_act);
    cudaFree(d_out_gpu); cudaFree(d_out_hyb); cudaFree(d_w); cudaFree(d_cpu_f32); cudaFree(d_gpu_f32);

    if (s_gpu.exact_bf16 < (int)(D * 0.99) || s_gpu.l2_rel > 0.001) {
        fprintf(stderr, "FAIL: GPU MoE vs ScalarRef drift\n");
        return 1;
    }
    if (s_hyb.exact_bf16 < (int)(D * 0.99) || s_hyb.l2_rel > 0.001) {
        fprintf(stderr, "FAIL: Hybrid single-round merge vs GPU drift\n");
        return 1;
    }
    return 0;
}

static int test_spec17c_nvfp4_gemv_2row() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_int_distribution<int> scdist(0x20, 0x48);

    struct Case { int N; int K; int split_row; float gs1; float gs2; const char* tag; };
    Case cases[] = {
        {256, 2048, 0,   0.025f, 0.0f,   "even_N256"},
        {257, 2048, 0,   0.025f, 0.0f,   "odd_N257_tail"},
        {321, 2048, 128, 0.025f, 0.065f, "odd_N321_split128"},
    };
    for (const auto& c : cases) {
        std::vector<uint16_t> hx(c.K);
        for (int i = 0; i < c.K; ++i) hx[i] = f32_to_bf16_ref(xdist(rng));
        std::vector<uint8_t> hw((size_t)c.N * (c.K / 2));
        std::vector<uint8_t> hsc((size_t)c.N * (c.K / 16));
        for (auto& v : hw) v = static_cast<uint8_t>(bdist(rng));
        for (auto& v : hsc) v = static_cast<uint8_t>(scdist(rng));

        std::vector<uint16_t> ref_u16;
        ref_nvfp4_gemv_scalar(hx.data(), hw.data(), hsc.data(), c.gs1, c.split_row, c.gs2, c.N, c.K, ref_u16);

        __nv_bfloat16 *dx = nullptr, *dout = nullptr;
        uint8_t *dw = nullptr, *dsc = nullptr;
        CHK(cudaMalloc(&dx, c.K * 2));
        CHK(cudaMalloc(&dout, c.N * 2));
        CHK(cudaMalloc(&dw, hw.size()));
        CHK(cudaMalloc(&dsc, hsc.size()));
        CHK(cudaMemcpy(dx, hx.data(), c.K * 2, cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(dsc, hsc.data(), hsc.size(), cudaMemcpyHostToDevice));

        ink::launch_qwen4_nvfp4_gs_gemm(dx, dw, dsc, c.gs1, dout, 1, c.N, c.K, 0, c.split_row, c.gs2);
        CHK(cudaDeviceSynchronize());

        std::vector<uint16_t> got_u16(c.N);
        CHK(cudaMemcpy(got_u16.data(), dout, c.N * 2, cudaMemcpyDeviceToHost));
        cudaFree(dx); cudaFree(dout); cudaFree(dw); cudaFree(dsc);

        DiffStats s = compare_bf16(ref_u16, got_u16);
        printf("[test_spec17c_gemv:%s] exact_bf16=%d/%d (%.2f%%) max_abs=%.6f l2_rel=%.6f\n",
               c.tag, s.exact_bf16, c.N, 100.0 * s.exact_bf16 / c.N, s.max_abs, s.l2_rel);
        if (s.exact_bf16 < (int)(c.N * 0.99) || s.l2_rel > 0.001) {
            fprintf(stderr, "FAIL: gemv %s drift\n", c.tag);
            return 1;
        }
    }
    return 0;
}

static int test_spec17c_hc_t1() {
    const int hc_count = 4;
    const int hc_lowrank = 256;
    const int D = 2048;
    const int hc_D = hc_count * D; // 8192
    const float gscale = 1.0f / 128.0f;

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> bdist(0, 255);
    std::uniform_int_distribution<int> scdist(0x20, 0x44);

    std::vector<uint16_t> hx_norm(hc_D), hw_inj((size_t)hc_count * hc_D);
    for (auto& v : hx_norm) v = f32_to_bf16_ref(xdist(rng));
    for (auto& v : hw_inj)  v = f32_to_bf16_ref(xdist(rng) * 0.05f);

    std::vector<uint8_t> hw_down((size_t)hc_lowrank * (hc_D / 2)), hsc_down((size_t)hc_lowrank * (hc_D / 16));
    std::vector<uint8_t> hw_up((size_t)hc_D * (hc_lowrank / 2)),   hsc_up((size_t)hc_D * (hc_lowrank / 16));
    for (auto& v : hw_down)  v = static_cast<uint8_t>(bdist(rng));
    for (auto& v : hsc_down) v = static_cast<uint8_t>(scdist(rng));
    for (auto& v : hw_up)    v = static_cast<uint8_t>(bdist(rng));
    for (auto& v : hsc_up)   v = static_cast<uint8_t>(scdist(rng));

    // Scalar FP32 CPU reference for HC down + inj
    std::vector<uint16_t> ref_down_raw;
    ref_nvfp4_gemv_scalar(hx_norm.data(), hw_down.data(), hsc_down.data(),
                          gscale / (float)hc_count, 0, 0.0f, hc_lowrank, hc_D, ref_down_raw);
    std::vector<uint16_t> ref_down(hc_lowrank);
    for (int r = 0; r < hc_lowrank; ++r) {
        // Recompute unrounded dot for accurate SiLU
        double sum = 0.0;
        const uint8_t* wr = hw_down.data() + (size_t)r * (hc_D / 2);
        const uint8_t* sr = hsc_down.data() + (size_t)r * (hc_D / 16);
        for (int g = 0; g < hc_D / 16; ++g) {
            double gsum = 0.0;
            for (int j = 0; j < 8; ++j) {
                uint8_t b = wr[g * 8 + j];
                gsum += (double)e2m1_ref(b & 0xFu) * (double)bf16_to_f32_ref(hx_norm[g * 16 + j * 2 + 0]);
                gsum += (double)e2m1_ref(b >> 4)   * (double)bf16_to_f32_ref(hx_norm[g * 16 + j * 2 + 1]);
            }
            sum += gsum * (double)fp8_e4m3_ref(sr[g]);
        }
        ref_down[r] = f32_to_bf16_ref(silu_ref((float)(sum * (double)(gscale / (float)hc_count))));
    }
    std::vector<uint16_t> ref_inj(hc_count);
    for (int s = 0; s < hc_count; ++s) {
        double sum = 0.0;
        for (int i = 0; i < hc_D; ++i) {
            sum += (double)bf16_to_f32_ref(hw_inj[(size_t)s * hc_D + i]) * (double)bf16_to_f32_ref(hx_norm[i]);
        }
        ref_inj[s] = f32_to_bf16_ref((float)sum);
    }

    // Scalar FP32 CPU reference for HC up + sigmoid mix
    std::vector<uint16_t> ref_mix(D);
    for (int d = 0; d < D; ++d) {
        double mix = 0.0;
        for (int s = 0; s < hc_count; ++s) {
            size_t n = (size_t)s * D + d;
            const uint8_t* wr = hw_up.data() + n * (hc_lowrank / 2);
            const uint8_t* sr = hsc_up.data() + n * (hc_lowrank / 16);
            double sum = 0.0;
            for (int g = 0; g < hc_lowrank / 16; ++g) {
                double gsum = 0.0;
                for (int j = 0; j < 8; ++j) {
                    uint8_t b = wr[g * 8 + j];
                    gsum += (double)e2m1_ref(b & 0xFu) * (double)bf16_to_f32_ref(ref_down[g * 16 + j * 2 + 0]);
                    gsum += (double)e2m1_ref(b >> 4)   * (double)bf16_to_f32_ref(ref_down[g * 16 + j * 2 + 1]);
                }
                sum += gsum * (double)fp8_e4m3_ref(sr[g]);
            }
            mix += (double)sigmoid_ref((float)(sum * gscale)) * (double)bf16_to_f32_ref(hx_norm[n]);
        }
        ref_mix[d] = f32_to_bf16_ref((float)(mix / (double)hc_count));
    }

    __nv_bfloat16 *dx = nullptr, *dwinj = nullptr, *ddown = nullptr, *dinj = nullptr, *dmix = nullptr;
    uint8_t *dw_d = nullptr, *dsc_d = nullptr, *dw_u = nullptr, *dsc_u = nullptr;
    CHK(cudaMalloc(&dx, hx_norm.size() * 2));
    CHK(cudaMalloc(&dwinj, hw_inj.size() * 2));
    CHK(cudaMalloc(&ddown, hc_lowrank * 2));
    CHK(cudaMalloc(&dinj, hc_count * 2));
    CHK(cudaMalloc(&dmix, D * 2));
    CHK(cudaMalloc(&dw_d, hw_down.size()));
    CHK(cudaMalloc(&dsc_d, hsc_down.size()));
    CHK(cudaMalloc(&dw_u, hw_up.size()));
    CHK(cudaMalloc(&dsc_u, hsc_up.size()));
    CHK(cudaMemcpy(dx, hx_norm.data(), hx_norm.size() * 2, cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(dwinj, hw_inj.data(), hw_inj.size() * 2, cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(dw_d, hw_down.data(), hw_down.size(), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(dsc_d, hsc_down.data(), hsc_down.size(), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(dw_u, hw_up.data(), hw_up.size(), cudaMemcpyHostToDevice));
    CHK(cudaMemcpy(dsc_u, hsc_up.data(), hsc_up.size(), cudaMemcpyHostToDevice));

    ink::launch_qwen4_hc_down_silu_inj_nvfp4(dx, dw_d, dsc_d, dwinj, ddown, dinj, 1, hc_count, hc_lowrank, hc_D, 0, gscale);
    ink::launch_qwen4_hc_up_mix_nvfp4(dx, ddown, dw_u, dsc_u, dmix, 1, hc_count, hc_lowrank, D, 0, gscale);
    CHK(cudaDeviceSynchronize());

    std::vector<uint16_t> got_down(hc_lowrank), got_inj(hc_count), got_mix(D);
    CHK(cudaMemcpy(got_down.data(), ddown, hc_lowrank * 2, cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(got_inj.data(), dinj, hc_count * 2, cudaMemcpyDeviceToHost));
    CHK(cudaMemcpy(got_mix.data(), dmix, D * 2, cudaMemcpyDeviceToHost));

    cudaFree(dx); cudaFree(dwinj); cudaFree(ddown); cudaFree(dinj); cudaFree(dmix);
    cudaFree(dw_d); cudaFree(dsc_d); cudaFree(dw_u); cudaFree(dsc_u);

    DiffStats sd = compare_bf16(ref_down, got_down);
    DiffStats si = compare_bf16(ref_inj, got_inj);
    DiffStats sm = compare_bf16(ref_mix, got_mix);
    printf("[test_spec17c_hc_down] exact_bf16=%d/%d (%.2f%%) max_abs=%.6f l2_rel=%.6f\n",
           sd.exact_bf16, hc_lowrank, 100.0 * sd.exact_bf16 / hc_lowrank, sd.max_abs, sd.l2_rel);
    printf("[test_spec17c_hc_inj ] exact_bf16=%d/%d (%.2f%%) max_abs=%.6f l2_rel=%.6f\n",
           si.exact_bf16, hc_count, 100.0 * si.exact_bf16 / hc_count, si.max_abs, si.l2_rel);
    printf("[test_spec17c_hc_mix ] exact_bf16=%d/%d (%.2f%%) max_abs=%.6f l2_rel=%.6f\n",
           sm.exact_bf16, D, 100.0 * sm.exact_bf16 / D, sm.max_abs, sm.l2_rel);

    if (sd.l2_rel > 0.002 || si.l2_rel > 0.002 || sm.l2_rel > 0.002) {
        fprintf(stderr, "FAIL: HC T=1 drift vs ScalarRef\n");
        return 1;
    }
    return 0;
}

// SPEC-17A Integration Test (Trio M1/M2 regression guard):
// Instantiates two small Qwen4MoeTierPool instances (hybrid_cpu_miss = true vs false)
// over a synthetic Q3 Safetensors checkpoint, alternates hybrid background promotions
// and normal evictions, checks strict vram_map_[owner] == slot bijection invariants
// after every step, and verifies bit-exact BF16 output parity.
static int test_spec17a_tier_pool_hybrid_invariants_and_parity() {
    namespace fs = std::filesystem;
    constexpr int num_layers = 2;
    constexpr int num_experts = 16;
    constexpr int D = 512;
    constexpr int inter = 128;
    constexpr int K = 8;
    constexpr int num_vram_slots = 10;
    constexpr int num_ram_slots = num_layers * num_experts; // 32

    const fs::path st_path = fs::temp_directory_path() /
        ("wg_spec17_tier_pool_" + std::to_string(
#ifndef _WIN32
            static_cast<long long>(::getpid())
#else
            0LL
#endif
        ) + ".safetensors");
    struct FileCleanup {
        fs::path path;
        ~FileCleanup() { std::error_code ec; fs::remove(path, ec); }
    } cleanup{st_path};

    const size_t gu_q3_bytes = static_cast<size_t>(inter) * (static_cast<size_t>(D / 8) * 3ULL);
    const size_t gu_sc_bytes = static_cast<size_t>(inter) * static_cast<size_t>(D / 32);
    const size_t dn_q3_bytes = static_cast<size_t>(D) * (static_cast<size_t>(inter / 8) * 3ULL);
    const size_t dn_sc_bytes = static_cast<size_t>(D) * static_cast<size_t>(inter / 32);

    // Build deterministic synthetic safetensors file with all 9 Q3 subtensors per expert
    {
        struct TensorDesc {
            std::string name;
            std::string dtype;
            std::string shape_json;
            size_t offset;
            size_t nbytes;
        };
        std::vector<TensorDesc> descs;
        std::vector<uint8_t> payload;

        std::mt19937 rng(20261214);
        std::uniform_int_distribution<int> bdist(0, 255);
        std::uniform_int_distribution<int> scdist(0x28, 0x3C); // clean finite positive FP8 E4M3

        auto append_tensor = [&](const std::string& name, const char* dtype, const std::string& shape,
                                 const uint8_t* data, size_t nbytes) {
            // Align each tensor to 16 bytes
            while ((payload.size() & 15u) != 0u) payload.push_back(0);
            size_t off = payload.size();
            payload.insert(payload.end(), data, data + nbytes);
            descs.push_back(TensorDesc{name, dtype, shape, off, nbytes});
        };

        std::vector<uint8_t> gu_q3(gu_q3_bytes), gu_sc(gu_sc_bytes);
        std::vector<uint8_t> dn_q3(dn_q3_bytes), dn_sc(dn_sc_bytes);
        const std::string gu_q3_shape = "[" + std::to_string(inter) + "," + std::to_string((D / 8) * 3) + "]";
        const std::string gu_sc_shape = "[" + std::to_string(inter) + "," + std::to_string(D / 32) + "]";
        const std::string dn_q3_shape = "[" + std::to_string(D) + "," + std::to_string((inter / 8) * 3) + "]";
        const std::string dn_sc_shape = "[" + std::to_string(D) + "," + std::to_string(inter / 32) + "]";

        for (int l = 0; l < num_layers; ++l) {
            for (int e = 0; e < num_experts; ++e) {
                const std::string base = "model.layers." + std::to_string(l) +
                                         ".mlp.experts." + std::to_string(e) + ".";
                auto fill_gu = [&]() {
                    for (auto& v : gu_q3) v = static_cast<uint8_t>(bdist(rng));
                    for (auto& v : gu_sc) v = static_cast<uint8_t>(scdist(rng));
                };
                auto fill_dn = [&]() {
                    for (auto& v : dn_q3) v = static_cast<uint8_t>(bdist(rng));
                    for (auto& v : dn_sc) v = static_cast<uint8_t>(scdist(rng));
                };
                float g_gs = 0.015f + 0.001f * static_cast<float>((l * 16 + e) % 7);
                float u_gs = 0.018f + 0.001f * static_cast<float>((l * 16 + e) % 5);
                float d_gs = 0.012f + 0.001f * static_cast<float>((l * 16 + e) % 9);

                fill_gu();
                append_tensor(base + "gate_proj.weight_q3", "U8", gu_q3_shape, gu_q3.data(), gu_q3.size());
                append_tensor(base + "gate_proj.weight_q3_scale", "U8", gu_sc_shape, gu_sc.data(), gu_sc.size());
                append_tensor(base + "gate_proj.weight_q3_scale_2", "F32", "[1]",
                              reinterpret_cast<const uint8_t*>(&g_gs), sizeof(float));

                fill_gu();
                append_tensor(base + "up_proj.weight_q3", "U8", gu_q3_shape, gu_q3.data(), gu_q3.size());
                append_tensor(base + "up_proj.weight_q3_scale", "U8", gu_sc_shape, gu_sc.data(), gu_sc.size());
                append_tensor(base + "up_proj.weight_q3_scale_2", "F32", "[1]",
                              reinterpret_cast<const uint8_t*>(&u_gs), sizeof(float));

                fill_dn();
                append_tensor(base + "down_proj.weight_q3", "U8", dn_q3_shape, dn_q3.data(), dn_q3.size());
                append_tensor(base + "down_proj.weight_q3_scale", "U8", dn_sc_shape, dn_sc.data(), dn_sc.size());
                append_tensor(base + "down_proj.weight_q3_scale_2", "F32", "[1]",
                              reinterpret_cast<const uint8_t*>(&d_gs), sizeof(float));
            }
        }

        std::string hdr = "{";
        for (size_t i = 0; i < descs.size(); ++i) {
            if (i > 0) hdr += ",";
            const auto& d = descs[i];
            hdr += "\"" + d.name + "\":{\"dtype\":\"" + d.dtype + "\",\"shape\":" + d.shape_json +
                   ",\"data_offsets\":[" + std::to_string(d.offset) + "," + std::to_string(d.offset + d.nbytes) + "]}";
        }
        hdr += "}";
        uint64_t hdr_len = static_cast<uint64_t>(hdr.size());
        std::ofstream ofs(st_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hdr_len), sizeof(hdr_len));
        ofs.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
        if (!ofs) {
            fprintf(stderr, "FAIL: could not write synthetic safetensors file\n");
            return 1;
        }
    }

    SafetensorsFile st;
    st.open(st_path.string());

    ink::Qwen4MoeTierPool pool_ref, pool_hyb;
    pool_ref.init(st, num_layers, num_experts, D, inter,
                  num_vram_slots, num_ram_slots, /*max_T=*/2, K,
                  /*prefetch_depth=*/0, /*preload_all_ram=*/true, /*allow_io_uring=*/true,
                  ink::Qwen4MoeTierPool::MoeTcDtype::OFF, 8, /*hybrid_cpu_miss=*/false, 4);
    pool_hyb.init(st, num_layers, num_experts, D, inter,
                  num_vram_slots, num_ram_slots, /*max_T=*/2, K,
                  /*prefetch_depth=*/0, /*preload_all_ram=*/true, /*allow_io_uring=*/true,
                  ink::Qwen4MoeTierPool::MoeTcDtype::OFF, 8, /*hybrid_cpu_miss=*/true, 4);

    auto check_invariants = [&](const ink::Qwen4MoeTierPool& pool, const char* tag, int step) -> bool {
        const int nslots = pool.num_vram_slots();
        std::vector<int> seen(num_layers * num_experts, 0);
        for (int s = 0; s < nslots; ++s) {
            auto occ = pool.get_vram_slot_occupant(s);
            if (occ.first >= 0 || occ.second >= 0) {
                if (occ.first < 0 || occ.first >= num_layers || occ.second < 0 || occ.second >= num_experts) {
                    fprintf(stderr, "FAIL [%s] step %d: slot %d invalid occupant (%d,%d)\n",
                            tag, step, s, occ.first, occ.second);
                    return false;
                }
                int mapped = pool.get_vram_slot_for_expert(occ.first, occ.second);
                if (mapped != s) {
                    fprintf(stderr, "FAIL [%s] step %d: vram_map_[%d,%d]=%d != slot %d\n",
                            tag, step, occ.first, occ.second, mapped, s);
                    return false;
                }
                int eid = occ.first * num_experts + occ.second;
                if (++seen[eid] > 1) {
                    fprintf(stderr, "FAIL [%s] step %d: duplicate owner (%d,%d) across VRAM slots\n",
                            tag, step, occ.first, occ.second);
                    return false;
                }
            }
        }
        for (int l = 0; l < num_layers; ++l) {
            for (int e = 0; e < num_experts; ++e) {
                int s = pool.get_vram_slot_for_expert(l, e);
                if (s >= 0) {
                    if (s >= nslots) {
                        fprintf(stderr, "FAIL [%s] step %d: vram_map_[%d,%d]=%d out of range\n",
                                tag, step, l, e, s);
                        return false;
                    }
                    auto occ = pool.get_vram_slot_occupant(s);
                    if (occ.first != l || occ.second != e) {
                        fprintf(stderr, "FAIL [%s] step %d: vram_map_[%d,%d]=%d points to (%d,%d)\n",
                                tag, step, l, e, s, occ.first, occ.second);
                        return false;
                    }
                }
            }
        }
        return true;
    };

    __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out_ref = nullptr, *d_out_hyb = nullptr;
    int32_t* d_topk_ids = nullptr;
    float* d_topk_w = nullptr;
    CHK(cudaMalloc(&d_x, D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_act, K * inter * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_ref, D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_out_hyb, D * sizeof(__nv_bfloat16)));
    CHK(cudaMalloc(&d_topk_ids, K * sizeof(int32_t)));
    CHK(cudaMalloc(&d_topk_w, K * sizeof(float)));

    // Routing schedule designed to alternate:
    //  - Normal 8-miss fill & eviction (dispatch_cpu_miss == false)
    //  - 1-miss hybrid CPU-miss + background promotion into free slots
    //  - 1-miss hybrid CPU-miss + background promotion EVICTING occupied VRAM slots (M1 guard!)
    //  - 2-miss hybrid CPU-miss with cold miss (layer_ram_misses == 2 && layer_cold_misses >= 1)
    //  - Normal 4-miss & 8-miss eviction immediately after pending_promo_h2d_
    struct StepSpec {
        int layer;
        int ids[K];
    };
    const StepSpec schedule[] = {
        {0, {0, 1, 2, 3, 4, 5, 6, 7}},     // 0: fill 8/10 slots (normal)
        {0, {0, 1, 2, 3, 4, 5, 6, 8}},     // 1: 1 miss -> hybrid CPU-miss + bg promo into free slot 8
        {0, {0, 1, 2, 3, 4, 5, 6, 9}},     // 2: 1 miss -> hybrid CPU-miss + bg promo into free slot 9 (VRAM full!)
        {0, {0, 1, 2, 3, 4, 5, 6, 10}},    // 3: 1 miss -> hybrid bg promo EVICTS occupied slot!
        {0, {0, 1, 2, 3, 4, 5, 6, 11}},    // 4: 1 miss -> hybrid bg promo EVICTS occupied slot!
        {0, {0, 1, 2, 3, 4, 5, 12, 13}},   // 5: 2 misses (cold) -> hybrid 2-CPU-miss + conditional promo
        {1, {0, 1, 2, 3, 4, 5, 6, 7}},     // 6: 8 misses on layer 1 -> normal eviction right after bg promo!
        {1, {0, 1, 2, 3, 4, 5, 6, 8}},     // 7: 1 miss -> hybrid bg promo EVICTS layer-0 victim!
        {1, {0, 1, 2, 3, 4, 5, 6, 9}},     // 8: 1 miss -> hybrid bg promo EVICTS occupied slot!
        {0, {0, 1, 2, 3, 12, 13, 14, 15}}, // 9: >=4 misses -> normal eviction right after bg promo!
        {0, {0, 1, 2, 3, 12, 13, 14, 4}},  // 10: 1 miss -> hybrid bg promo EVICTS occupied slot!
        {0, {0, 1, 2, 3, 12, 13, 5, 6}},   // 11: 2 misses -> hybrid CPU-miss + bg promo!
        {1, {0, 1, 2, 3, 10, 11, 12, 13}}, // 12: normal multi-miss eviction
        {1, {0, 1, 2, 3, 10, 11, 12, 14}}, // 13: 1 miss -> hybrid bg promo EVICTS occupied slot!
        {1, {0, 1, 2, 3, 10, 11, 12, 15}}, // 14: 1 miss -> hybrid bg promo EVICTS occupied slot!
        {0, {0, 1, 2, 3, 4, 5, 6, 7}},     // 15: normal eviction back to layer 0
    };

    std::mt19937 xrng(9001);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    const float h_w[K] = {0.23f, 0.19f, 0.15f, 0.13f, 0.10f, 0.08f, 0.07f, 0.05f};
    CHK(cudaMemcpy(d_topk_w, h_w, sizeof(h_w), cudaMemcpyHostToDevice));

    std::vector<uint16_t> h_x(D), out_ref(D), out_hyb(D);
    int total_elems = 0;
    int total_exact = 0;
    double worst_l2 = 0.0;
    float worst_abs = 0.0f;
    const int num_steps = static_cast<int>(sizeof(schedule) / sizeof(schedule[0]));

    for (int step = 0; step < num_steps; ++step) {
        for (int i = 0; i < D; ++i) h_x[i] = f32_to_bf16_ref(xdist(xrng));
        CHK(cudaMemcpy(d_x, h_x.data(), D * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CHK(cudaMemcpy(d_topk_ids, schedule[step].ids, K * sizeof(int32_t), cudaMemcpyHostToDevice));

        pool_ref.execute_layer(schedule[step].layer, d_x, d_topk_ids, d_topk_w, d_act, d_out_ref, 1, 0);
        pool_hyb.execute_layer(schedule[step].layer, d_x, d_topk_ids, d_topk_w, d_act, d_out_hyb, 1, 0);
        CHK(cudaDeviceSynchronize());

        if (!check_invariants(pool_ref, "ref", step) || !check_invariants(pool_hyb, "hyb", step)) {
            cudaFree(d_x); cudaFree(d_act); cudaFree(d_out_ref); cudaFree(d_out_hyb);
            cudaFree(d_topk_ids); cudaFree(d_topk_w);
            return 1;
        }

        CHK(cudaMemcpy(out_ref.data(), d_out_ref, D * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CHK(cudaMemcpy(out_hyb.data(), d_out_hyb, D * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        DiffStats ds = compare_bf16(out_ref, out_hyb);
        total_elems += D;
        total_exact += ds.exact_bf16;
        if (ds.l2_rel > worst_l2) worst_l2 = ds.l2_rel;
        if (ds.max_abs > worst_abs) worst_abs = ds.max_abs;
        if (ds.exact_bf16 != D) {
            fprintf(stderr, "FAIL [tier_pool] step %d: exact_bf16=%d/%d max_abs=%.6f l2_rel=%.6f\n",
                    step, ds.exact_bf16, D, ds.max_abs, ds.l2_rel);
            cudaFree(d_x); cudaFree(d_act); cudaFree(d_out_ref); cudaFree(d_out_hyb);
            cudaFree(d_topk_ids); cudaFree(d_topk_w);
            return 1;
        }
    }

    const uint64_t hyb_cpu_misses = pool_hyb.telemetry().cpu_miss_experts;
    const uint64_t ref_cpu_misses = pool_ref.telemetry().cpu_miss_experts;
    printf("[test_spec17a_tier_pool] %d steps, vram_map_ invariants OK, cpu_miss_experts=%llu (ref=%llu), exact_bf16=%d/%d (100.00%%) max_abs=%.6f l2_rel=%.6f\n",
           num_steps,
           static_cast<unsigned long long>(hyb_cpu_misses),
           static_cast<unsigned long long>(ref_cpu_misses),
           total_exact, total_elems, worst_abs, worst_l2);

    cudaFree(d_x); cudaFree(d_act); cudaFree(d_out_ref); cudaFree(d_out_hyb);
    cudaFree(d_topk_ids); cudaFree(d_topk_w);

    if (hyb_cpu_misses == 0 || ref_cpu_misses != 0) {
        fprintf(stderr, "FAIL [tier_pool]: expected hybrid cpu_miss_experts > 0 (got %llu) and ref == 0 (got %llu)\n",
                static_cast<unsigned long long>(hyb_cpu_misses),
                static_cast<unsigned long long>(ref_cpu_misses));
        return 1;
    }
    return 0;
}

} // namespace

int main() {
    if (test_spec17a_moe_and_cpu_miss() != 0) return 1;
    if (test_spec17a_tier_pool_hybrid_invariants_and_parity() != 0) return 1;
    if (test_spec17c_nvfp4_gemv_2row() != 0) return 1;
    if (test_spec17c_hc_t1() != 0) return 1;
    printf("ALL SPEC-17 CUDA TESTS PASSED\n");
    return 0;
}
