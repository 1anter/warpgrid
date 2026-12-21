#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/cuda/kernels.cuh"
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace ink;

static int g_pass = 0;
static int g_fail = 0;

static void check_tol(const char* name, float max_diff, float limit) {
    if (max_diff <= limit) {
        printf("PASS %-40s max_diff=%g (limit=%g)\n", name, max_diff, limit);
        ++g_pass;
    } else {
        printf("FAIL %-40s max_diff=%g (limit=%g)\n", name, max_diff, limit);
        ++g_fail;
    }
}

static uint8_t f32_to_e4m3_host(float v) {
    static constexpr float kVals[128] = {
        0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
        0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
        0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
        0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
        0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
        0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
        0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
        1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
        2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
        4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
        8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
        16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
        32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
        64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
        128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
        256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f
    };
    uint8_t sign = (v < 0.0f) ? 0x80u : 0u;
    float av = std::fabs(v);
    uint8_t best = 0;
    float bd = 1e30f;
    for (int i = 0; i < 127; ++i) {
        float d = std::fabs(av - kVals[i]);
        if (d < bd) { bd = d; best = (uint8_t)i; }
    }
    return sign | best;
}

static float e4m3_to_f32_host(uint8_t c) {
    uint32_t mag = c & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    float s = (c & 0x80u) ? -1.0f : 1.0f;
    if (mag < 8u) return s * (float)mag * 0x1p-9f;
    uint32_t bits = ((uint32_t)(c & 0x80u) << 24) | ((mag << 20) + (120u << 23));
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static float e2m1_host(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

__global__ void stream_read_bw_kernel(const uint4* __restrict__ src, float* __restrict__ sink, size_t n_u4) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint32_t acc = 0;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = __ldcs(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) sink[0] = (float)acc;
}

static void measure_bw_ceiling(cudaStream_t stream) {
    const size_t bytes = 1024ull * 1024ull * 1024ull;
    const size_t n_u4 = bytes / sizeof(uint4);
    uint4* d_buf = nullptr;
    float* d_sink = nullptr;
    cudaMalloc(&d_buf, bytes);
    cudaMalloc(&d_sink, sizeof(float));
    cudaMemset(d_buf, 1, bytes);
    stream_read_bw_kernel<<<512, 256, 0, stream>>>(d_buf, d_sink, n_u4);
    cudaStreamSynchronize(stream);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, stream);
    const int iters = 10;
    for (int i = 0; i < iters; ++i) {
        stream_read_bw_kernel<<<512, 256, 0, stream>>>(d_buf, d_sink, n_u4);
    }
    cudaEventRecord(e1, stream);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    double gb_s = ((double)bytes * iters / 1e9) / (ms / 1e3);
    printf("[BW] 1 GiB __ldcs streaming read ceiling: %.2f GB/s (%.2f ms/GiB, 14.85 GB/tok -> %.2f tok/s ceiling)\n",
           gb_s, ms / iters, gb_s / 14.85);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_buf);
    cudaFree(d_sink);
}

static void test_norms(cudaStream_t stream) {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int rows = 4, D = 6656;
    std::vector<float> h_sub(rows * D), h_res(rows * D), h_pw(D), h_nw(D);
    for (auto& v : h_sub) v = dist(rng);
    for (auto& v : h_res) v = dist(rng);
    for (auto& v : h_pw) v = dist(rng) * 0.1f;
    for (auto& v : h_nw) v = dist(rng) * 0.1f;

    std::vector<__nv_bfloat16> b_sub(rows * D), b_res(rows * D), b_pw(D), b_nw(D);
    for (int i = 0; i < rows * D; ++i) {
        b_sub[i] = __float2bfloat16(h_sub[i]);
        b_res[i] = __float2bfloat16(h_res[i]);
        h_sub[i] = __bfloat162float(b_sub[i]);
        h_res[i] = __bfloat162float(b_res[i]);
    }
    for (int i = 0; i < D; ++i) {
        b_pw[i] = __float2bfloat16(h_pw[i]);
        b_nw[i] = __float2bfloat16(h_nw[i]);
        h_pw[i] = __bfloat162float(b_pw[i]);
        h_nw[i] = __bfloat162float(b_nw[i]);
    }

    __nv_bfloat16 *d_sub, *d_res, *d_pw, *d_nw, *d_out;
    cudaMalloc(&d_sub, rows * D * 2);
    cudaMalloc(&d_res, rows * D * 2);
    cudaMalloc(&d_pw, D * 2);
    cudaMalloc(&d_nw, D * 2);
    cudaMalloc(&d_out, rows * D * 2);
    cudaMemcpy(d_sub, b_sub.data(), rows * D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_res, b_res.data(), rows * D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_pw, b_pw.data(), D * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, b_nw.data(), D * 2, cudaMemcpyHostToDevice);

    launch_mg_post_norm_res_pre_norm(d_sub, d_pw, d_res, d_nw, d_out, rows, D, 1e-8f, 1e-5f, true, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got_res(rows * D), got_out(rows * D);
    cudaMemcpy(got_res.data(), d_res, rows * D * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_out.data(), d_out, rows * D * 2, cudaMemcpyDeviceToHost);

    auto host_centered_rmsnorm = [](const float* x, const float* w, float* out, int n, float eps) {
        double ss = 0.0;
        for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
        float inv = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * (1.0f + w[i]);
    };
    float max_diff_res = 0.0f, max_diff_out = 0.0f;
    for (int r = 0; r < rows; ++r) {
        std::vector<float> tmp(D);
        host_centered_rmsnorm(&h_sub[r * D], h_pw.data(), tmp.data(), D, 1e-8f);
        std::vector<float> ref_res(D), ref_out(D);
        for (int i = 0; i < D; ++i) {
            ref_res[i] = __bfloat162float(__float2bfloat16(h_res[r * D + i] + tmp[i]));
            max_diff_res = std::max(max_diff_res, std::fabs(__bfloat162float(got_res[r * D + i]) - ref_res[i]));
        }
        host_centered_rmsnorm(ref_res.data(), h_nw.data(), ref_out.data(), D, 1e-5f);
        for (int i = 0; i < D; ++i) {
            max_diff_out = std::max(max_diff_out, std::fabs(__bfloat162float(got_out[r * D + i]) - ref_out[i]));
        }
    }
    check_tol("mg_post_norm_res_pre_norm_res", max_diff_res, 0.02f);
    check_tol("mg_post_norm_res_pre_norm_out", max_diff_out, 0.02f);

    cudaFree(d_sub); cudaFree(d_res); cudaFree(d_pw); cudaFree(d_nw); cudaFree(d_out);
}

static void test_nvfp4_gemv_and_bench(cudaStream_t stream) {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> bdist(0, 255);
    const int K = 6656, N = 256, M_max = 4;
    std::vector<__nv_bfloat16> h_x(M_max * K);
    std::vector<float> hf_x(M_max * K);
    for (int i = 0; i < M_max * K; ++i) {
        h_x[i] = __float2bfloat16(xdist(rng));
        hf_x[i] = __bfloat162float(h_x[i]);
    }
    std::vector<uint8_t> h_fp4((size_t)N * (K / 2)), h_sc((size_t)N * (K / 16));
    for (auto& b : h_fp4) b = (uint8_t)bdist(rng);
    for (auto& s : h_sc) s = f32_to_e4m3_host(0.05f + 0.2f * ((float)bdist(rng) / 255.0f));
    const float gscale = 0.02f;

    __nv_bfloat16 *d_x, *d_y, *d_deq;
    uint8_t *d_fp4, *d_sc;
    float* d_logits;
    cudaMalloc(&d_x, M_max * K * 2);
    cudaMalloc(&d_y, M_max * N * 2);
    cudaMalloc(&d_deq, (size_t)N * K * 2);
    cudaMalloc(&d_fp4, h_fp4.size());
    cudaMalloc(&d_sc, h_sc.size());
    cudaMalloc(&d_logits, M_max * N * 4);
    cudaMemcpy(d_x, h_x.data(), M_max * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice);

    std::vector<float> ref(M_max * N, 0.0f);
    for (int m = 0; m < M_max; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int b = 0; b < K / 16; ++b) {
                float sc = e4m3_to_f32_host(h_sc[n * (K / 16) + b]);
                float bsum = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    uint8_t byte = h_fp4[n * (K / 2) + b * 8 + i];
                    bsum += hf_x[m * K + b * 16 + 2 * i] * e2m1_host(byte & 0xFu);
                    bsum += hf_x[m * K + b * 16 + 2 * i + 1] * e2m1_host((byte >> 4) & 0xFu);
                }
                acc += bsum * sc;
            }
            ref[m * N + n] = acc * gscale;
        }
    }

    for (int M : {1, 2, 4}) {
        launch_mg_nvfp4_gemv(d_x, d_fp4, d_sc, gscale, d_y, M, N, K, stream);
        cudaStreamSynchronize(stream);
        std::vector<__nv_bfloat16> got(M * N);
        cudaMemcpy(got.data(), d_y, M * N * 2, cudaMemcpyDeviceToHost);
        float md = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            md = std::max(md, std::fabs(__bfloat162float(got[i]) - ref[i]));
        }
        char label[64];
        snprintf(label, sizeof(label), "mg_nvfp4_gemv_M%d_K6656", M);
        check_tol(label, md, 0.05f);
    }

    launch_mg_nvfp4_bf16_tc_gemm(d_x, d_fp4, d_sc, gscale, d_y, 4, N, K, stream);
    cudaStreamSynchronize(stream);
    {
        std::vector<__nv_bfloat16> got(4 * N);
        cudaMemcpy(got.data(), d_y, 4 * N * 2, cudaMemcpyDeviceToHost);
        float md = 0.0f;
        for (int i = 0; i < 4 * N; ++i) {
            md = std::max(md, std::fabs(__bfloat162float(got[i]) - ref[i]));
        }
        check_tol("mg_nvfp4_bf16_tc_gemm_M4_K6656", md, 0.05f);
    }

    launch_mg_nvfp4_lm_head_softcap(d_x, d_fp4, d_sc, gscale, 0.196116f, 20.0f, d_logits, 1, N, K, stream);
    cudaStreamSynchronize(stream);
    std::vector<float> got_l(N);
    cudaMemcpy(got_l.data(), d_logits, N * 4, cudaMemcpyDeviceToHost);
    float mdl = 0.0f;
    for (int i = 0; i < N; ++i) {
        float r = 20.0f * std::tanh(ref[i] * (0.196116f / 20.0f));
        mdl = std::max(mdl, std::fabs(got_l[i] - r));
    }
    check_tol("mg_nvfp4_lm_head_softcap_M1", mdl, 0.01f);

    launch_mg_dequant_nvfp4_to_bf16(d_fp4, d_sc, gscale, d_deq, N, K, stream);
    cudaStreamSynchronize(stream);
    std::vector<__nv_bfloat16> got_deq((size_t)N * K);
    cudaMemcpy(got_deq.data(), d_deq, got_deq.size() * 2, cudaMemcpyDeviceToHost);
    float mdd = 0.0f;
    for (int n = 0; n < N; ++n) {
        for (int b = 0; b < K / 16; ++b) {
            float sc = e4m3_to_f32_host(h_sc[n * (K / 16) + b]) * gscale;
            for (int i = 0; i < 8; ++i) {
                uint8_t byte = h_fp4[n * (K / 2) + b * 8 + i];
                mdd = std::max(mdd, std::fabs(__bfloat162float(got_deq[n * K + b * 16 + 2 * i]) - e2m1_host(byte & 0xFu) * sc));
                mdd = std::max(mdd, std::fabs(__bfloat162float(got_deq[n * K + b * 16 + 2 * i + 1]) - e2m1_host((byte >> 4) & 0xFu) * sc));
            }
        }
    }
    check_tol("mg_dequant_nvfp4_to_bf16", mdd, 0.02f);

    cudaFree(d_x); cudaFree(d_y); cudaFree(d_deq); cudaFree(d_fp4); cudaFree(d_sc); cudaFree(d_logits);

    const int BN = 19968, BK = 6656;
    const size_t w_bytes = (size_t)BN * (BK / 2);
    const size_t s_bytes = (size_t)BN * (BK / 16);
    __nv_bfloat16 *bx, *by;
    uint8_t *bfp4, *bsc;
    cudaMalloc(&bx, 1024 * BK * 2);
    cudaMalloc(&by, 1024 * BN * 2);
    cudaMalloc(&bfp4, w_bytes);
    cudaMalloc(&bsc, s_bytes);
    cudaMemset(bx, 0, 1024 * BK * 2);
    cudaMemset(bfp4, 0x21, w_bytes);
    cudaMemset(bsc, 0x38, s_bytes);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (int M : {1, 2, 4, 8}) {
        launch_mg_nvfp4_gemv(bx, bfp4, bsc, 1.0f, by, M, BN, BK, stream);
        cudaStreamSynchronize(stream);
        cudaEventRecord(e0, stream);
        const int iters = 20;
        for (int i = 0; i < iters; ++i) {
            launch_mg_nvfp4_gemv(bx, bfp4, bsc, 1.0f, by, M, BN, BK, stream);
        }
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        double gb_s = ((double)(w_bytes + s_bytes) * iters / 1e9) / (ms / 1e3);
        printf("[BENCH] mg_nvfp4_gemv    (N=%d, K=%d, M=%4d): %.3f ms, %.2f GB/s\n", BN, BK, M, ms / iters, gb_s);
    }
    for (int M : {8, 16, 1024}) {
        launch_mg_nvfp4_bf16_tc_gemm(bx, bfp4, bsc, 1.0f, by, M, BN, BK, stream);
        cudaStreamSynchronize(stream);
        cudaEventRecord(e0, stream);
        const int iters = (M >= 1024) ? 5 : 20;
        for (int i = 0; i < iters; ++i) {
            launch_mg_nvfp4_bf16_tc_gemm(bx, bfp4, bsc, 1.0f, by, M, BN, BK, stream);
        }
        cudaEventRecord(e1, stream);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        double gb_s = ((double)(w_bytes + s_bytes) * iters / 1e9) / (ms / 1e3);
        double tflops = (2.0 * (double)M * BN * BK * iters / 1e12) / (ms / 1e3);
        printf("[BENCH] mg_nvfp4_tc_gemm (N=%d, K=%d, M=%4d): %.3f ms, %.2f GB/s, %.2f TFLOPS\n", BN, BK, M, ms / iters, gb_s, tflops);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(bx); cudaFree(by); cudaFree(bfp4); cudaFree(bsc);
}

static void test_nvfp4_cublaslt_prefill(cudaStream_t stream) {
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    if (prop.major < 10) {
        printf("SKIP mg_nvfp4_cublaslt_prefill (sm_%d%d < sm_100)\n", prop.major, prop.minor);
        return;
    }

    std::mt19937 rng(777);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> bdist(0, 255);
    const int M = 37;
    const int M_pad = ((M + 15) / 16) * 16;
    const int M_s_pad = ((M_pad + 127) / 128) * 128;
    const int N = 256;
    const int K = 6656;
    const int K_s = K / 16;
    const float gscale = 0.02f;

    std::vector<__nv_bfloat16> h_x(M * K);
    std::vector<float> hf_x(M * K);
    for (int i = 0; i < M * K; ++i) {
        h_x[i] = __float2bfloat16(xdist(rng));
        hf_x[i] = __bfloat162float(h_x[i]);
    }
    std::vector<uint8_t> h_fp4((size_t)N * (K / 2)), h_sc((size_t)N * K_s);
    for (auto& b : h_fp4) b = (uint8_t)bdist(rng);
    for (auto& s : h_sc) s = f32_to_e4m3_host(0.05f + 0.2f * ((float)bdist(rng) / 255.0f));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int b = 0; b < K_s; ++b) {
                float sc = e4m3_to_f32_host(h_sc[n * K_s + b]);
                float bsum = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    uint8_t byte = h_fp4[n * (K / 2) + b * 8 + i];
                    bsum += hf_x[m * K + b * 16 + 2 * i] * e2m1_host(byte & 0xFu);
                    bsum += hf_x[m * K + b * 16 + 2 * i + 1] * e2m1_host((byte >> 4) & 0xFu);
                }
                acc += bsum * sc;
            }
            ref[m * N + n] = acc * gscale;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_y = nullptr, *d_g = nullptr, *d_u = nullptr;
    uint8_t *d_w_fp4 = nullptr, *d_w_sc = nullptr, *d_w_sc_swiz = nullptr;
    uint8_t *d_x_fp4 = nullptr, *d_x_sc_swiz = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = 32ull * 1024ull * 1024ull;
    cudaMalloc(&d_x, (size_t)M * K * 2);
    cudaMalloc(&d_y, (size_t)M_pad * N * 2);
    cudaMalloc(&d_g, (size_t)M * K * 2);
    cudaMalloc(&d_u, (size_t)M * K * 2);
    cudaMalloc(&d_w_fp4, h_fp4.size());
    cudaMalloc(&d_w_sc, h_sc.size());
    cudaMalloc(&d_w_sc_swiz, h_sc.size());
    cudaMalloc(&d_x_fp4, (size_t)M_pad * (K / 2));
    cudaMalloc(&d_x_sc_swiz, (size_t)M_s_pad * K_s);
    cudaMalloc(&d_ws, ws_bytes);

    cudaMemcpy(d_x, h_x.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice);

    launch_mg_swizzle_nvfp4_scales(d_w_sc, d_w_sc_swiz, N, K_s, stream);
    launch_mg_quant_bf16_to_nvfp4_swiz(d_x, d_x_fp4, d_x_sc_swiz, M, M_pad, M_s_pad, K, stream);

    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtCreate(&lt);
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_w_sc_swiz, sizeof(d_w_sc_swiz));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_x_sc_swiz, sizeof(d_x_sc_swiz));
    cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, K, N, K);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, K, M_pad, K);
    cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, N, M_pad, N);
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layD, layD, pref, 1, &heur, &returned);
    float alpha = gscale, beta = 0.0f;
    cublasLtMatmul(lt, desc, &alpha, d_w_fp4, layA, d_x_fp4, layB, &beta, d_y, layD, d_y, layD,
                   &heur.algo, d_ws, ws_bytes, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got(M * N);
    cudaMemcpy(got.data(), d_y, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    double sum_sq_err = 0.0, sum_sq_ref = 0.0;
    for (int i = 0; i < M * N; ++i) {
        double d = (double)__bfloat162float(got[i]) - (double)ref[i];
        sum_sq_err += d * d;
        sum_sq_ref += (double)ref[i] * (double)ref[i];
    }
    float rel_rmse = (float)std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
    check_tol("mg_nvfp4_cublaslt_M37_rel_rmse", rel_rmse, 0.12f);

    std::vector<__nv_bfloat16> h_g(M * K), h_u(M * K);
    std::vector<float> hf_act(M * K);
    for (int i = 0; i < M * K; ++i) {
        h_g[i] = __float2bfloat16(xdist(rng));
        h_u[i] = __float2bfloat16(xdist(rng));
        float g = __bfloat162float(h_g[i]);
        float u = __bfloat162float(h_u[i]);
        hf_act[i] = (g / (1.0f + std::exp(-g))) * u;
    }
    cudaMemcpy(d_g, h_g.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, h_u.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);
    launch_mg_swiglu_quant_nvfp4_swiz(d_g, d_u, d_x_fp4, d_x_sc_swiz, M, M_pad, M_s_pad, K, stream);
    cublasLtMatmul(lt, desc, &alpha, d_w_fp4, layA, d_x_fp4, layB, &beta, d_y, layD, d_y, layD,
                   &heur.algo, d_ws, ws_bytes, stream);
    cudaStreamSynchronize(stream);
    cudaMemcpy(got.data(), d_y, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
    sum_sq_err = 0.0;
    sum_sq_ref = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int b = 0; b < K_s; ++b) {
                float sc = e4m3_to_f32_host(h_sc[n * K_s + b]);
                float bsum = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    uint8_t byte = h_fp4[n * (K / 2) + b * 8 + i];
                    bsum += hf_act[m * K + b * 16 + 2 * i] * e2m1_host(byte & 0xFu);
                    bsum += hf_act[m * K + b * 16 + 2 * i + 1] * e2m1_host((byte >> 4) & 0xFu);
                }
                acc += bsum * sc;
            }
            float r = acc * gscale;
            double d = (double)__bfloat162float(got[m * N + n]) - (double)r;
            sum_sq_err += d * d;
            sum_sq_ref += (double)r * (double)r;
        }
    }
    float swiglu_rel_rmse = (float)std::sqrt(sum_sq_err / std::max(1e-12, sum_sq_ref));
    check_tol("mg_swiglu_quant_nvfp4_lt_M37_rel_rmse", swiglu_rel_rmse, 0.12f);

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layD);
    cublasLtMatmulDescDestroy(desc);
    cublasLtDestroy(lt);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_g); cudaFree(d_u);
    cudaFree(d_w_fp4); cudaFree(d_w_sc); cudaFree(d_w_sc_swiz);
    cudaFree(d_x_fp4); cudaFree(d_x_sc_swiz); cudaFree(d_ws);
}

static void test_embed_raw_vs_norm(cudaStream_t stream) {
    std::mt19937 rng(99);
    std::uniform_int_distribution<int> bdist(0, 255);
    const int V = 16, D = 256, T = 2;
    std::vector<uint8_t> h_fp4((size_t)V * (D / 2)), h_sc((size_t)V * (D / 16));
    for (auto& b : h_fp4) b = (uint8_t)bdist(rng);
    for (auto& s : h_sc) s = f32_to_e4m3_host(0.1f + 0.3f * ((float)bdist(rng) / 255.0f));
    const float gscale = 0.05f;
    const int32_t h_toks[2] = {3, 11};

    int32_t* d_toks = nullptr;
    uint8_t *d_fp4 = nullptr, *d_sc = nullptr;
    __nv_bfloat16 *d_raw = nullptr, *d_norm = nullptr;
    cudaMalloc(&d_toks, T * sizeof(int32_t));
    cudaMalloc(&d_fp4, h_fp4.size());
    cudaMalloc(&d_sc, h_sc.size());
    cudaMalloc(&d_raw, T * D * sizeof(__nv_bfloat16));
    cudaMalloc(&d_norm, T * D * sizeof(__nv_bfloat16));
    cudaMemcpy(d_toks, h_toks, T * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fp4, h_fp4.data(), h_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sc, h_sc.data(), h_sc.size(), cudaMemcpyHostToDevice);

    launch_mg_embed_norm_nvfp4(d_toks, d_fp4, d_sc, gscale, d_raw, T, D, V, -1.0f, stream);
    launch_mg_embed_norm_nvfp4(d_toks, d_fp4, d_sc, gscale, d_norm, T, D, V, 1e-5f, stream);
    cudaStreamSynchronize(stream);

    std::vector<__nv_bfloat16> got_raw(T * D), got_norm(T * D);
    cudaMemcpy(got_raw.data(), d_raw, T * D * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(got_norm.data(), d_norm, T * D * 2, cudaMemcpyDeviceToHost);

    float max_raw = 0.0f, max_norm = 0.0f;
    for (int t = 0; t < T; ++t) {
        int tok = h_toks[t];
        std::vector<float> ref(D);
        double ss = 0.0;
        for (int b = 0; b < D / 16; ++b) {
            float sc = e4m3_to_f32_host(h_sc[tok * (D / 16) + b]) * gscale;
            for (int i = 0; i < 8; ++i) {
                uint8_t byte = h_fp4[tok * (D / 2) + b * 8 + i];
                ref[b * 16 + 2 * i] = e2m1_host(byte & 0xFu) * sc;
                ref[b * 16 + 2 * i + 1] = e2m1_host((byte >> 4) & 0xFu) * sc;
            }
        }
        for (int i = 0; i < D; ++i) {
            max_raw = std::max(max_raw, std::fabs(__bfloat162float(got_raw[t * D + i]) - ref[i]));
            ss += (double)ref[i] * (double)ref[i];
        }
        float inv_rms = 1.0f / std::sqrt((float)(ss / (double)D) + 1e-5f);
        for (int i = 0; i < D; ++i) {
            max_norm = std::max(max_norm, std::fabs(__bfloat162float(got_norm[t * D + i]) - ref[i] * inv_rms));
        }
    }
    check_tol("mg_embed_raw_eps_neg", max_raw, 0.01f);
    check_tol("mg_embed_norm_eps_1e5", max_norm, 0.02f);
    cudaFree(d_toks); cudaFree(d_fp4); cudaFree(d_sc); cudaFree(d_raw); cudaFree(d_norm);
}

static void test_nvfp4_fused_and_tc(cudaStream_t stream) {
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> bdist(0, 255);
    const int K = 6656, N = 256, M_max = 16;
    std::vector<__nv_bfloat16> h_x(M_max * K);
    std::vector<float> hf_x(M_max * K);
    for (int i = 0; i < M_max * K; ++i) {
        h_x[i] = __float2bfloat16(xdist(rng));
        hf_x[i] = __bfloat162float(h_x[i]);
    }
    auto make_w = [&](std::vector<uint8_t>& fp4, std::vector<uint8_t>& sc) {
        fp4.resize((size_t)N * (K / 2));
        sc.resize((size_t)N * (K / 16));
        for (auto& b : fp4) b = (uint8_t)bdist(rng);
        for (auto& s : sc) s = f32_to_e4m3_host(0.05f + 0.2f * ((float)bdist(rng) / 255.0f));
    };
    std::vector<uint8_t> wg_fp4, wg_sc, wu_fp4, wu_sc;
    make_w(wg_fp4, wg_sc);
    make_w(wu_fp4, wu_sc);
    const float gsg = 0.02f, gsu = 0.015f;

    auto ref_mat = [&](const std::vector<uint8_t>& fp4, const std::vector<uint8_t>& sc, float gs) {
        std::vector<float> out(M_max * N, 0.0f);
        for (int m = 0; m < M_max; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int b = 0; b < K / 16; ++b) {
                    float s = e4m3_to_f32_host(sc[n * (K / 16) + b]);
                    float bsum = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        uint8_t byte = fp4[n * (K / 2) + b * 8 + i];
                        bsum += hf_x[m * K + b * 16 + 2 * i] * e2m1_host(byte & 0xFu);
                        bsum += hf_x[m * K + b * 16 + 2 * i + 1] * e2m1_host((byte >> 4) & 0xFu);
                    }
                    acc += bsum * s;
                }
                out[m * N + n] = acc * gs;
            }
        }
        return out;
    };
    auto ref_g = ref_mat(wg_fp4, wg_sc, gsg);
    auto ref_u = ref_mat(wu_fp4, wu_sc, gsu);

    __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
    uint8_t *dg_fp4 = nullptr, *dg_sc = nullptr, *du_fp4 = nullptr, *du_sc = nullptr;
    float* d_logits = nullptr;
    cudaMalloc(&d_x, M_max * K * 2);
    cudaMalloc(&d_out, M_max * N * 2);
    cudaMalloc(&dg_fp4, wg_fp4.size());
    cudaMalloc(&dg_sc, wg_sc.size());
    cudaMalloc(&du_fp4, wu_fp4.size());
    cudaMalloc(&du_sc, wu_sc.size());
    cudaMalloc(&d_logits, M_max * N * 4);
    cudaMemcpy(d_x, h_x.data(), M_max * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dg_fp4, wg_fp4.data(), wg_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dg_sc, wg_sc.data(), wg_sc.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(du_fp4, wu_fp4.data(), wu_fp4.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(du_sc, wu_sc.data(), wu_sc.size(), cudaMemcpyHostToDevice);

    for (int M : {1, 4, 8, 16}) {
        launch_mg_nvfp4_gate_up_swiglu(d_x, dg_fp4, dg_sc, gsg, du_fp4, du_sc, gsu, d_out, M, N, K, stream);
        cudaStreamSynchronize(stream);
        std::vector<__nv_bfloat16> got(M * N);
        cudaMemcpy(got.data(), d_out, M * N * 2, cudaMemcpyDeviceToHost);
        float md = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            float g = ref_g[i];
            float r = (g / (1.0f + std::exp(-g))) * ref_u[i];
            md = std::max(md, std::fabs(__bfloat162float(got[i]) - r));
        }
        char label[64];
        snprintf(label, sizeof(label), "mg_nvfp4_gate_up_swiglu_M%d", M);
        check_tol(label, md, 0.08f);
    }

    for (int M : {2, 8, 16}) {
        launch_mg_nvfp4_bf16_tc_gemm(d_x, dg_fp4, dg_sc, gsg, d_out, M, N, K, stream);
        cudaStreamSynchronize(stream);
        std::vector<__nv_bfloat16> got(M * N);
        cudaMemcpy(got.data(), d_out, M * N * 2, cudaMemcpyDeviceToHost);
        float md = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            md = std::max(md, std::fabs(__bfloat162float(got[i]) - ref_g[i]));
        }
        char label[64];
        snprintf(label, sizeof(label), "mg_nvfp4_tc_gemm_M%d", M);
        check_tol(label, md, 0.08f);

        launch_mg_nvfp4_lm_head_softcap(d_x, dg_fp4, dg_sc, gsg, 0.196116f, 20.0f, d_logits, M, N, K, stream);
        cudaStreamSynchronize(stream);
        std::vector<float> got_l(M * N);
        cudaMemcpy(got_l.data(), d_logits, M * N * 4, cudaMemcpyDeviceToHost);
        float mdl = 0.0f;
        for (int i = 0; i < M * N; ++i) {
            float r = 20.0f * std::tanh(ref_g[i] * (0.196116f / 20.0f));
            mdl = std::max(mdl, std::fabs(got_l[i] - r));
        }
        snprintf(label, sizeof(label), "mg_nvfp4_lm_head_softcap_M%d", M);
        check_tol(label, mdl, 0.02f);
    }

    cudaFree(d_x); cudaFree(d_out); cudaFree(dg_fp4); cudaFree(dg_sc);
    cudaFree(du_fp4); cudaFree(du_sc); cudaFree(d_logits);
}

int main() {
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    measure_bw_ceiling(stream);
    test_embed_raw_vs_norm(stream);
    test_norms(stream);
    test_nvfp4_gemv_and_bench(stream);
    test_nvfp4_fused_and_tc(stream);
    test_nvfp4_cublaslt_prefill(stream);
    cudaStreamDestroy(stream);
    printf("=== Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
