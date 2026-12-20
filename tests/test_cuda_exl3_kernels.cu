#include "../src/cuda/kernels_exl3.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

float f16_bits_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(bits));
    return __half2float(h);
}

float decode_mul1_cpu(uint16_t idx) {
    uint32_t x = (uint32_t)idx * 0x83DCD12Du;
    uint32_t b0 = x & 0xffu;
    uint32_t b1 = (x >> 8) & 0xffu;
    uint32_t b2 = (x >> 16) & 0xffu;
    uint32_t b3 = (x >> 24) & 0xffu;
    uint16_t sum = (uint16_t)(b0 + b1 + b2 + b3 + 0x6400u);
    float fsum = f16_bits_to_f32(sum);
    float k_inv = f16_bits_to_f32(0x1eee);
    float k_bias = f16_bits_to_f32(0xc931);
    return f16_bits_to_f32(f32_to_f16_bits(fsum * k_inv + k_bias));
}

void fwht128_cpu(std::vector<float>& v) {
    const float inv_sqrt128 = 1.0f / std::sqrt(128.0f);
    for (size_t base = 0; base < v.size(); base += 128) {
        for (size_t len = 1; len < 128; len <<= 1) {
            for (size_t i = 0; i < 128; i += (len << 1)) {
                for (size_t j = 0; j < len; ++j) {
                    float a = v[base + i + j];
                    float b = v[base + i + j + len];
                    v[base + i + j] = a + b;
                    v[base + i + j + len] = a - b;
                }
            }
        }
        for (size_t i = 0; i < 128; ++i) v[base + i] *= inv_sqrt128;
    }
}

void decode_tile_cpu(const uint32_t* tile_words, int bits, float out_16x16[16][16]) {
    int nwords = bits * 4;
    for (int lane = 0; lane < 32; ++lane) {
        int r0 = (lane % 4) * 2;
        int c0 = lane / 4;
        int rows[8] = {r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9};
        int cols[8] = {c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8};
        for (int j = 0; j < 8; ++j) {
            int t_off = lane * 8 + j;
            int b0 = (((t_off + 257) * bits) >> 1) - 16;
            int b1 = b0 + 16;
            int i0 = b0 / 32;
            int i1 = (b1 - 1) / 32;
            int s0 = (i1 + 1) * 32 - b1;
            uint32_t a = tile_words[i0 % nwords];
            uint32_t b = tile_words[i1 % nwords];
            uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
            uint16_t state = (uint16_t)((merged >> s0) & 0xffffu);
            out_16x16[rows[j]][cols[j]] = decode_mul1_cpu(state);
        }
    }
}

void exl3_gemv_cpu(const float* x, const uint32_t* trellis,
                   const uint16_t* suh, const uint16_t* svh,
                   float* y, uint32_t M, uint32_t N, uint32_t K, int bits) {
    uint32_t tiles_k = K / 16;
    uint32_t tiles_n = N / 16;
    size_t tile_words = (size_t)bits * 4;
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> xh(K);
        for (uint32_t k = 0; k < K; ++k) xh[k] = x[(size_t)m * K + k] * f16_bits_to_f32(suh[k]);
        fwht128_cpu(xh);

        std::vector<float> yh(N, 0.0f);
        float tile[16][16];
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            for (uint32_t tn = 0; tn < tiles_n; ++tn) {
                decode_tile_cpu(trellis + ((size_t)tk * tiles_n + tn) * tile_words, bits, tile);
                for (int r = 0; r < 16; ++r) {
                    float xv = xh[tk * 16 + r];
                    for (int c = 0; c < 16; ++c) {
                        yh[tn * 16 + c] += xv * tile[r][c];
                    }
                }
            }
        }
        fwht128_cpu(yh);
        for (uint32_t n = 0; n < N; ++n) {
            y[(size_t)m * N + n] = yh[n] * f16_bits_to_f32(svh[n]);
        }
    }
}

int test_gemv_bits(int bits, uint32_t M, uint32_t N, uint32_t K) {
    std::mt19937 rng(1337u + bits * 17u + M);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);

    size_t trellis_words = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(bits * 4);
    std::vector<uint32_t> h_trellis(trellis_words);
    for (auto& w : h_trellis) w = u32dist(rng);

    std::vector<float> h_x((size_t)M * K);
    for (auto& v : h_x) v = dist(rng);

    std::vector<uint16_t> h_suh(K), h_svh(N);
    for (auto& s : h_suh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : h_svh) s = f32_to_f16_bits(dist(rng) + 1.0f);

    std::vector<float> h_ref((size_t)M * N, 0.0f);
    exl3_gemv_cpu(h_x.data(), h_trellis.data(), h_suh.data(), h_svh.data(), h_ref.data(), M, N, K, bits);

    float *d_x = nullptr, *d_xh = nullptr, *d_y = nullptr;
    uint32_t* d_trellis = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xh, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, h_ref.size() * sizeof(float));
    cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t));
    cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t));
    cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t));

    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_exl3_gemv(d_x, reinterpret_cast<const uint8_t*>(d_trellis),
                                     d_suh, d_svh, d_xh, d_y, M, N, K, (uint32_t)bits, 0);
    cudaDeviceSynchronize();

    std::vector<float> h_got(h_ref.size());
    cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(h_ref[i] - h_got[i]));
    }

    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_y);
    cudaFree(d_trellis); cudaFree(d_suh); cudaFree(d_svh);

    float tol = (M > 1u) ? 1.5e-2f : 1e-3f;
    printf("[EXL3 GEMV bits=%d M=%u N=%u K=%u] max_err=%.6g %s\n",
           bits, M, N, K, max_err, max_err < tol ? "PASS" : "FAIL");
    return max_err < tol ? 0 : 1;
}

struct ScopedExl3MoeFp8Mode {
    int prev;
    explicit ScopedExl3MoeFp8Mode(int mode)
        : prev(ink::cuda_exl3::set_exl3_moe_fp8_override(mode)) {}
    ~ScopedExl3MoeFp8Mode() {
        ink::cuda_exl3::set_exl3_moe_fp8_override(prev);
    }
};

int test_moe_ep(int bits, uint32_t T = 2u) {
    ScopedExl3MoeFp8Mode fp8_off(0);
    const uint32_t top_k = 2, N = 256, K = 256, e_start = 2, e_count = 2;
    const float clamp = 10.0f;
    std::mt19937 rng(4242u + bits);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);

    size_t stride_words = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(bits * 4);
    uint32_t stride_bytes = (uint32_t)(stride_words * sizeof(uint32_t));
    std::vector<uint32_t> g_t(e_count * stride_words), u_t(e_count * stride_words), d_t(e_count * stride_words);
    for (auto& w : g_t) w = u32dist(rng);
    for (auto& w : u_t) w = u32dist(rng);
    for (auto& w : d_t) w = u32dist(rng);

    std::vector<uint16_t> g_suh(e_count * K), g_svh(e_count * N);
    std::vector<uint16_t> u_suh(e_count * K), u_svh(e_count * N);
    std::vector<uint16_t> d_suh(e_count * N), d_svh(e_count * K);
    for (auto& s : g_suh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : g_svh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : u_suh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : u_svh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : d_suh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : d_svh) s = f32_to_f16_bits(dist(rng) + 1.0f);

    std::vector<float> h_x(T * K);
    for (auto& v : h_x) v = dist(rng);
    std::vector<int32_t> h_ids(T * top_k);
    std::vector<float> h_w(T * top_k);
    for (uint32_t i = 0; i < T * top_k; ++i) {
        h_ids[i] = (int32_t)((i * 3u) % 4u);
        h_w[i] = 0.3f + 0.1f * (float)(i % 5u);
    }

    std::vector<float> h_ref(T * K, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t e = h_ids[t * top_k + k];
            if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) continue;
            uint32_t le = (uint32_t)e - e_start;
            std::vector<float> g_out(N), u_out(N), act(N), d_out(K);
            exl3_gemv_cpu(h_x.data() + t * K, g_t.data() + le * stride_words,
                          g_suh.data() + le * K, g_svh.data() + le * N, g_out.data(), 1, N, K, bits);
            exl3_gemv_cpu(h_x.data() + t * K, u_t.data() + le * stride_words,
                          u_suh.data() + le * K, u_svh.data() + le * N, u_out.data(), 1, N, K, bits);
            for (uint32_t i = 0; i < N; ++i) {
                float gv = std::min(g_out[i], clamp);
                float uv = std::max(std::min(u_out[i], clamp), -clamp);
                act[i] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
            exl3_gemv_cpu(act.data(), d_t.data() + le * stride_words,
                          d_suh.data() + le * N, d_svh.data() + le * K, d_out.data(), 1, K, N, bits);
            for (uint32_t i = 0; i < K; ++i) h_ref[t * K + i] += h_w[t * top_k + k] * d_out[i];
        }
    }

    float *d_x = nullptr, *d_xh = nullptr, *d_act = nullptr, *d_out = nullptr, *d_w = nullptr;
    float *d_gtmp = nullptr, *d_utmp = nullptr;
    int32_t* d_ids = nullptr;
    uint32_t *dg = nullptr, *du = nullptr, *dd = nullptr;
    uint16_t *dg_su = nullptr, *dg_sv = nullptr, *du_su = nullptr, *du_sv = nullptr, *dd_su = nullptr, *dd_sv = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xh, 2 * T * top_k * std::max(K, N) * sizeof(float));
    cudaMalloc(&d_act, T * top_k * N * sizeof(float));
    cudaMalloc(&d_gtmp, T * top_k * N * sizeof(float));
    cudaMalloc(&d_utmp, T * top_k * N * sizeof(float));
    cudaMalloc(&d_out, T * K * sizeof(float));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_w, h_w.size() * sizeof(float));
    cudaMalloc(&dg, g_t.size() * sizeof(uint32_t));
    cudaMalloc(&du, u_t.size() * sizeof(uint32_t));
    cudaMalloc(&dd, d_t.size() * sizeof(uint32_t));
    cudaMalloc(&dg_su, g_suh.size() * sizeof(uint16_t));
    cudaMalloc(&dg_sv, g_svh.size() * sizeof(uint16_t));
    cudaMalloc(&du_su, u_suh.size() * sizeof(uint16_t));
    cudaMalloc(&du_sv, u_svh.size() * sizeof(uint16_t));
    cudaMalloc(&dd_su, d_suh.size() * sizeof(uint16_t));
    cudaMalloc(&dd_sv, d_svh.size() * sizeof(uint16_t));

    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, T * K * sizeof(float));
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dg, g_t.data(), g_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(du, u_t.data(), u_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dd, d_t.data(), d_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dg_su, g_suh.data(), g_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dg_sv, g_svh.data(), g_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(du_su, u_suh.data(), u_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(du_sv, u_svh.data(), u_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dd_su, d_suh.data(), d_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dd_sv, d_svh.data(), d_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_exl3_moe_gate_up_swiglu(
        d_x,
        reinterpret_cast<const uint8_t*>(dg), dg_su, dg_sv, (uint32_t)bits, stride_bytes,
        reinterpret_cast<const uint8_t*>(du), du_su, du_sv, (uint32_t)bits, stride_bytes,
        d_ids, d_xh, d_act, T, top_k, N, K, e_start, e_count, clamp, 0, d_gtmp, d_utmp);
    ink::cuda_exl3::launch_exl3_moe_down_accum(
        d_act, reinterpret_cast<const uint8_t*>(dd), dd_su, dd_sv, (uint32_t)bits, stride_bytes,
        d_ids, d_w, d_xh, d_out, T, top_k, K, N, e_start, e_count, 0);
    cudaDeviceSynchronize();

    std::vector<float> h_got(T * K);
    cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(h_ref[i] - h_got[i]));
    }

    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_act); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_w);
    cudaFree(d_gtmp); cudaFree(d_utmp);
    cudaFree(dg); cudaFree(du); cudaFree(dd);
    cudaFree(dg_su); cudaFree(dg_sv); cudaFree(du_su); cudaFree(du_sv); cudaFree(dd_su); cudaFree(dd_sv);

    printf("[EXL3 MoE EP bits=%d T=%u] max_err=%.6g %s\n", bits, T, max_err, max_err < 0.1f ? "PASS" : "FAIL");
    return max_err < 0.1f ? 0 : 1;
}

int test_moe_fat64_partial_tiles(int bits, uint32_t N, uint32_t K) {
    ScopedExl3MoeFp8Mode fp8_off(0);
    const uint32_t top_k = 2;
    const uint32_t e_start = 1;
    const uint32_t e_count = 8;
    const uint32_t counts[7] = {1u, 17u, 37u, 55u, 64u, 65u, 130u};
    const uint32_t total_assigned = 1u + 17u + 37u + 55u + 64u + 65u + 130u;
    const uint32_t T = (total_assigned + 3u) / top_k;
    const uint32_t slots = T * top_k;
    const float clamp = 10.0f;

    std::mt19937 rng(9001u + (uint32_t)bits * 31u + N + K);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);

    size_t gu_stride_words = (size_t)(K / 16u) * (size_t)(N / 16u) * (size_t)(bits * 4);
    uint32_t gu_stride_bytes = (uint32_t)(gu_stride_words * sizeof(uint32_t));
    size_t dn_stride_words = (size_t)(N / 16u) * (size_t)(K / 16u) * (size_t)(bits * 4);
    uint32_t dn_stride_bytes = (uint32_t)(dn_stride_words * sizeof(uint32_t));

    std::vector<uint32_t> g_t(e_count * gu_stride_words), u_t(e_count * gu_stride_words), d_t(e_count * dn_stride_words);
    for (auto& w : g_t) w = u32dist(rng);
    for (auto& w : u_t) w = u32dist(rng);
    for (auto& w : d_t) w = u32dist(rng);

    std::vector<uint16_t> g_suh(e_count * K), g_svh(e_count * N);
    std::vector<uint16_t> u_suh(e_count * K), u_svh(e_count * N);
    std::vector<uint16_t> d_suh(e_count * N), d_svh(e_count * K);
    for (auto& s : g_suh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : g_svh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : u_suh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : u_svh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : d_suh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : d_svh) s = f32_to_f16_bits(dist(rng) + 1.0f);

    std::vector<float> h_x((size_t)T * K);
    for (auto& v : h_x) v = dist(rng);

    std::vector<int32_t> h_ids(slots, 0);
    std::vector<float> h_w(slots);
    uint32_t pos = 0;
    for (uint32_t le = 0; le < 7u; ++le) {
        for (uint32_t c = 0; c < counts[le]; ++c) {
            h_ids[pos++] = (int32_t)(e_start + le);
        }
    }
    while (pos < slots) h_ids[pos++] = 99;
    for (uint32_t i = slots; i > 1u; --i) {
        uint32_t j = u32dist(rng) % i;
        std::swap(h_ids[i - 1u], h_ids[j]);
    }
    for (uint32_t i = 0; i < slots; ++i) {
        h_w[i] = 0.25f + 0.1f * (float)(i % 5u);
    }

    std::vector<float> h_ref((size_t)T * K, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t e = h_ids[t * top_k + k];
            if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) continue;
            uint32_t le = (uint32_t)e - e_start;
            std::vector<float> g_out(N), u_out(N), act(N), d_out(K);
            exl3_gemv_cpu(h_x.data() + (size_t)t * K, g_t.data() + (size_t)le * gu_stride_words,
                          g_suh.data() + (size_t)le * K, g_svh.data() + (size_t)le * N, g_out.data(), 1, N, K, bits);
            exl3_gemv_cpu(h_x.data() + (size_t)t * K, u_t.data() + (size_t)le * gu_stride_words,
                          u_suh.data() + (size_t)le * K, u_svh.data() + (size_t)le * N, u_out.data(), 1, N, K, bits);
            for (uint32_t i = 0; i < N; ++i) {
                float gv = std::min(g_out[i], clamp);
                float uv = std::max(std::min(u_out[i], clamp), -clamp);
                act[i] = (gv / (1.0f + std::exp(-gv))) * uv;
            }
            exl3_gemv_cpu(act.data(), d_t.data() + (size_t)le * dn_stride_words,
                          d_suh.data() + (size_t)le * N, d_svh.data() + (size_t)le * K, d_out.data(), 1, K, N, bits);
            for (uint32_t i = 0; i < K; ++i) h_ref[(size_t)t * K + i] += h_w[t * top_k + k] * d_out[i];
        }
    }

    float *d_x = nullptr, *d_xh = nullptr, *d_act = nullptr, *d_out = nullptr, *d_w = nullptr;
    int32_t* d_ids = nullptr;
    uint32_t *dg = nullptr, *du = nullptr, *dd = nullptr;
    uint16_t *dg_su = nullptr, *dg_sv = nullptr, *du_su = nullptr, *du_sv = nullptr, *dd_su = nullptr, *dd_sv = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xh, 2u * (size_t)slots * std::max(K, N) * sizeof(float));
    cudaMalloc(&d_act, (size_t)slots * N * sizeof(float));
    cudaMalloc(&d_out, (size_t)T * K * sizeof(float));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_w, h_w.size() * sizeof(float));
    cudaMalloc(&dg, g_t.size() * sizeof(uint32_t));
    cudaMalloc(&du, u_t.size() * sizeof(uint32_t));
    cudaMalloc(&dd, d_t.size() * sizeof(uint32_t));
    cudaMalloc(&dg_su, g_suh.size() * sizeof(uint16_t));
    cudaMalloc(&dg_sv, g_svh.size() * sizeof(uint16_t));
    cudaMalloc(&du_su, u_suh.size() * sizeof(uint16_t));
    cudaMalloc(&du_sv, u_svh.size() * sizeof(uint16_t));
    cudaMalloc(&dd_su, d_suh.size() * sizeof(uint16_t));
    cudaMalloc(&dd_sv, d_svh.size() * sizeof(uint16_t));

    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dg, g_t.data(), g_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(du, u_t.data(), u_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dd, d_t.data(), d_t.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dg_su, g_suh.data(), g_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dg_sv, g_svh.data(), g_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(du_su, u_suh.data(), u_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(du_sv, u_svh.data(), u_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dd_su, d_suh.data(), d_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dd_sv, d_svh.data(), d_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    cudaMemset(d_out, 0, (size_t)T * K * sizeof(float));
    ink::cuda_exl3::launch_exl3_moe_gate_up_swiglu(
        d_x,
        reinterpret_cast<const uint8_t*>(dg), dg_su, dg_sv, (uint32_t)bits, gu_stride_bytes,
        reinterpret_cast<const uint8_t*>(du), du_su, du_sv, (uint32_t)bits, gu_stride_bytes,
        d_ids, d_xh, d_act, T, top_k, N, K, e_start, e_count, clamp, 0);
    ink::cuda_exl3::launch_exl3_moe_down_accum(
        d_act, reinterpret_cast<const uint8_t*>(dd), dd_su, dd_sv, (uint32_t)bits, dn_stride_bytes,
        d_ids, d_w, d_xh, d_out, T, top_k, K, N, e_start, e_count, 0, true, false);
    cudaDeviceSynchronize();

    std::vector<float> h_unfused((size_t)T * K);
    cudaMemcpy(h_unfused.data(), d_out, h_unfused.size() * sizeof(float), cudaMemcpyDeviceToHost);

    cudaMemset(d_out, 0, (size_t)T * K * sizeof(float));
    bool act_is_f16_xh = false;
    ink::cuda_exl3::launch_exl3_moe_gate_up_swiglu(
        d_x,
        reinterpret_cast<const uint8_t*>(dg), dg_su, dg_sv, (uint32_t)bits, gu_stride_bytes,
        reinterpret_cast<const uint8_t*>(du), du_su, du_sv, (uint32_t)bits, gu_stride_bytes,
        d_ids, d_xh, d_act, T, top_k, N, K, e_start, e_count, clamp, 0,
        nullptr, nullptr, dd_su, &act_is_f16_xh);
    ink::cuda_exl3::launch_exl3_moe_down_accum(
        d_act, reinterpret_cast<const uint8_t*>(dd), dd_su, dd_sv, (uint32_t)bits, dn_stride_bytes,
        d_ids, d_w, d_xh, d_out, T, top_k, K, N, e_start, e_count, 0, true, act_is_f16_xh);
    cudaDeviceSynchronize();

    std::vector<float> h_fused((size_t)T * K);
    cudaMemcpy(h_fused.data(), d_out, h_fused.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err_unfused = 0.0f;
    float max_err_fused = 0.0f;
    float max_diff_fused_unfused = 0.0f;
    float max_ref = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        max_err_unfused = std::max(max_err_unfused, std::fabs(h_ref[i] - h_unfused[i]));
        max_err_fused = std::max(max_err_fused, std::fabs(h_ref[i] - h_fused[i]));
        max_diff_fused_unfused = std::max(max_diff_fused_unfused, std::fabs(h_fused[i] - h_unfused[i]));
        max_ref = std::max(max_ref, std::fabs(h_ref[i]));
    }
    float rel_err_unfused = max_ref > 1e-6f ? (max_err_unfused / max_ref) : max_err_unfused;
    float rel_err_fused = max_ref > 1e-6f ? (max_err_fused / max_ref) : max_err_fused;
    float rel_diff = max_ref > 1e-6f ? (max_diff_fused_unfused / max_ref) : max_diff_fused_unfused;

    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_act); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_w);
    cudaFree(dg); cudaFree(du); cudaFree(dd);
    cudaFree(dg_su); cudaFree(dg_sv); cudaFree(du_su); cudaFree(du_sv); cudaFree(dd_su); cudaFree(dd_sv);

    bool ok = act_is_f16_xh &&
              (max_err_unfused < 0.25f) && (rel_err_unfused < 2e-3f) &&
              (max_err_fused < 0.25f) && (rel_err_fused < 2e-3f) &&
              (rel_diff < 1e-4f);
    printf("[EXL3 MoE fat64 partial M_e={1,17,37,55,64,65,130} bits=%d N=%u K=%u] unfused_rel=%.4g fused_rel=%.4g diff_rel=%.4g %s\n",
           bits, N, K, rel_err_unfused, rel_err_fused, rel_diff, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_hadamard128_pre_parity(uint32_t M, uint32_t K) {
    std::mt19937 rng(4242u + M * 31u + K);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> h_x((size_t)M * K);
    std::vector<uint16_t> h_suh(K);
    for (auto& v : h_x) v = dist(rng);
    for (auto& h : h_suh) h = f32_to_f16_bits(dist(rng) >= 0.0f ? 1.0f : -1.0f);

    std::vector<float> h_ref((size_t)M * K);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> row(K);
        for (uint32_t k = 0; k < K; ++k) {
            row[k] = h_x[(size_t)m * K + k] * f16_bits_to_f32(h_suh[k]);
        }
        fwht128_cpu(row);
        std::memcpy(h_ref.data() + (size_t)m * K, row.data(), (size_t)K * sizeof(float));
    }

    float *d_x = nullptr, *d_xh = nullptr;
    uint16_t* d_suh = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xh, h_x.size() * sizeof(float));
    cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_hadamard128_pre(d_x, d_suh, d_xh, M, K, 0);
    cudaDeviceSynchronize();

    std::vector<float> h_got(h_x.size());
    cudaMemcpy(h_got.data(), d_xh, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(h_ref[i] - h_got[i]));
    }
    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_suh);
    bool ok = (max_err < 1e-4f);
    printf("[EXL3 hadamard128_pre M=%u K=%u] max_err=%.6g %s\n", M, K, max_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_grouped_gemv_parity(int bits, uint32_t M, uint32_t groups, uint32_t N, uint32_t K) {
    std::mt19937 rng(7331u + bits * 19u + M * 7u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);

    size_t group_words = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(bits * 4);
    uint32_t group_stride_bytes = (uint32_t)(group_words * sizeof(uint32_t));
    std::vector<uint32_t> h_trellis(groups * group_words);
    for (auto& w : h_trellis) w = u32dist(rng);

    std::vector<float> h_x((size_t)M * groups * K);
    std::vector<uint16_t> h_suh((size_t)groups * K);
    std::vector<uint16_t> h_svh((size_t)groups * N);
    for (auto& v : h_x) v = dist(rng);
    for (auto& h : h_suh) h = f32_to_f16_bits(dist(rng) >= 0.0f ? 1.0f : -1.0f);
    for (auto& h : h_svh) h = f32_to_f16_bits(dist(rng) >= 0.0f ? 1.0f : -1.0f);

    std::vector<float> h_ref((size_t)M * groups * N, 0.0f);
    for (uint32_t g = 0; g < groups; ++g) {
        std::vector<float> xg((size_t)M * K);
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(xg.data() + (size_t)m * K, h_x.data() + ((size_t)m * groups + g) * K, K * sizeof(float));
        }
        std::vector<float> yg((size_t)M * N, 0.0f);
        exl3_gemv_cpu(xg.data(), h_trellis.data() + g * group_words,
                      h_suh.data() + (size_t)g * K, h_svh.data() + (size_t)g * N,
                      yg.data(), M, N, K, bits);
        for (uint32_t m = 0; m < M; ++m) {
            std::memcpy(h_ref.data() + ((size_t)m * groups + g) * N, yg.data() + (size_t)m * N, N * sizeof(float));
        }
    }

    float *d_x = nullptr, *d_xh = nullptr, *d_y = nullptr;
    uint32_t* d_t = nullptr;
    uint16_t *d_su = nullptr, *d_sv = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xh, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, h_ref.size() * sizeof(float));
    cudaMalloc(&d_t, h_trellis.size() * sizeof(uint32_t));
    cudaMalloc(&d_su, h_suh.size() * sizeof(uint16_t));
    cudaMalloc(&d_sv, h_svh.size() * sizeof(uint16_t));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_t, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_su, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sv, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_exl3_grouped_gemv(d_x, reinterpret_cast<const uint8_t*>(d_t),
                                             d_su, d_sv, d_xh, d_y, M, groups, N, K,
                                             (uint32_t)bits, group_stride_bytes, 0);
    cudaDeviceSynchronize();

    std::vector<float> h_got(h_ref.size());
    cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(h_ref[i] - h_got[i]));
        max_ref = std::max(max_ref, std::fabs(h_ref[i]));
    }
    float rel_err = max_ref > 1e-6f ? (max_err / max_ref) : max_err;
    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_y); cudaFree(d_t); cudaFree(d_su); cudaFree(d_sv);
    bool ok = (rel_err < 1e-3f);
    printf("[EXL3 grouped_gemv bits=%d M=%u G=%u N=%u K=%u] max_err=%.6g rel=%.4g %s\n",
           bits, M, groups, N, K, max_err, rel_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_dual_dense_parity(int bits, uint32_t M, uint32_t N_a, uint32_t N_b, uint32_t K) {
    std::mt19937 rng(9191u + bits * 13u + M);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);

    size_t wa = (size_t)(K / 16) * (size_t)(N_a / 16) * (size_t)(bits * 4);
    size_t wb = (size_t)(K / 16) * (size_t)(N_b / 16) * (size_t)(bits * 4);
    std::vector<uint32_t> h_ta(wa), h_tb(wb);
    for (auto& w : h_ta) w = u32dist(rng);
    for (auto& w : h_tb) w = u32dist(rng);

    std::vector<float> h_x((size_t)M * K);
    std::vector<uint16_t> h_sua(K), h_sub(K), h_sva(N_a), h_svb(N_b);
    for (auto& v : h_x) v = dist(rng);
    for (auto& h : h_sua) h = f32_to_f16_bits(dist(rng) >= 0.0f ? 1.0f : -1.0f);
    for (auto& h : h_sub) h = f32_to_f16_bits(dist(rng) >= 0.0f ? 1.0f : -1.0f);
    for (auto& h : h_sva) h = f32_to_f16_bits(dist(rng) >= 0.0f ? 1.0f : -1.0f);
    for (auto& h : h_svb) h = f32_to_f16_bits(dist(rng) >= 0.0f ? 1.0f : -1.0f);

    std::vector<float> ref_a((size_t)M * N_a, 0.0f), ref_b((size_t)M * N_b, 0.0f);
    exl3_gemv_cpu(h_x.data(), h_ta.data(), h_sua.data(), h_sva.data(), ref_a.data(), M, N_a, K, bits);
    exl3_gemv_cpu(h_x.data(), h_tb.data(), h_sub.data(), h_svb.data(), ref_b.data(), M, N_b, K, bits);

    float *d_x = nullptr, *d_xh = nullptr, *d_oa = nullptr, *d_ob = nullptr;
    uint32_t *d_ta = nullptr, *d_tb = nullptr;
    uint16_t *d_sua = nullptr, *d_sub = nullptr, *d_sva = nullptr, *d_svb = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xh, 2u * h_x.size() * sizeof(float));
    cudaMalloc(&d_oa, ref_a.size() * sizeof(float));
    cudaMalloc(&d_ob, ref_b.size() * sizeof(float));
    cudaMalloc(&d_ta, h_ta.size() * sizeof(uint32_t));
    cudaMalloc(&d_tb, h_tb.size() * sizeof(uint32_t));
    cudaMalloc(&d_sua, h_sua.size() * sizeof(uint16_t));
    cudaMalloc(&d_sub, h_sub.size() * sizeof(uint16_t));
    cudaMalloc(&d_sva, h_sva.size() * sizeof(uint16_t));
    cudaMalloc(&d_svb, h_svb.size() * sizeof(uint16_t));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ta, h_ta.data(), h_ta.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tb, h_tb.data(), h_tb.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sua, h_sua.data(), h_sua.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sva, h_sva.data(), h_sva.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_svb, h_svb.data(), h_svb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_exl3_dual_dense(
        d_x,
        reinterpret_cast<const uint8_t*>(d_ta), d_sua, d_sva, (uint32_t)bits, N_a,
        reinterpret_cast<const uint8_t*>(d_tb), d_sub, d_svb, (uint32_t)bits, N_b,
        d_xh, d_oa, d_ob, M, K, 0);
    cudaDeviceSynchronize();

    std::vector<float> got_a(ref_a.size()), got_b(ref_b.size());
    cudaMemcpy(got_a.data(), d_oa, got_a.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_b.data(), d_ob, got_b.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < ref_a.size(); ++i) {
        max_err = std::max(max_err, std::fabs(ref_a[i] - got_a[i]));
        max_ref = std::max(max_ref, std::fabs(ref_a[i]));
    }
    for (size_t i = 0; i < ref_b.size(); ++i) {
        max_err = std::max(max_err, std::fabs(ref_b[i] - got_b[i]));
        max_ref = std::max(max_ref, std::fabs(ref_b[i]));
    }
    float rel_err = max_ref > 1e-6f ? (max_err / max_ref) : max_err;
    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_oa); cudaFree(d_ob);
    cudaFree(d_ta); cudaFree(d_tb); cudaFree(d_sua); cudaFree(d_sub); cudaFree(d_sva); cudaFree(d_svb);
    bool ok = (rel_err < 1e-3f);
    printf("[EXL3 dual_dense bits=%d M=%u Na=%u Nb=%u K=%u] max_err=%.6g rel=%.4g %s\n",
           bits, M, N_a, N_b, K, max_err, rel_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_rmsnorm_hadamard128_pre_f16_parity(uint32_t M, uint32_t K, bool write_norm, bool dual) {
    std::mt19937 rng(4100 + M * 37 + K + (write_norm ? 7 : 0) + (dual ? 13 : 0));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> wdist(0.5f, 1.5f);
    constexpr float eps = 1e-6f;

    std::vector<float> h_x((size_t)M * K), h_w(K);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_w) v = wdist(rng);
    std::vector<uint16_t> h_sua(K), h_sub(K);
    for (uint32_t k = 0; k < K; ++k) {
        h_sua[k] = f32_to_f16_bits((rng() & 1u) ? 1.0f : -1.0f);
        h_sub[k] = f32_to_f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    }

    std::vector<float> ref_norm((size_t)M * K);
    std::vector<float> ref_xha((size_t)M * K);
    std::vector<float> ref_xhb(dual ? (size_t)M * K : 0u);
    std::vector<float> row_a(K), row_b(K);
    for (uint32_t m = 0; m < M; ++m) {
        double ss = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            double v = (double)h_x[(size_t)m * K + k];
            ss += v * v;
        }
        float inv = 1.0f / std::sqrt((float)(ss / (double)K) + eps);
        for (uint32_t k = 0; k < K; ++k) {
            float y = h_x[(size_t)m * K + k] * inv * h_w[k];
            ref_norm[(size_t)m * K + k] = y;
            row_a[k] = y * f16_bits_to_f32(h_sua[k]);
            if (dual) row_b[k] = y * f16_bits_to_f32(h_sub[k]);
        }
        fwht128_cpu(row_a);
        for (uint32_t k = 0; k < K; ++k) {
            ref_xha[(size_t)m * K + k] = f16_bits_to_f32(f32_to_f16_bits(row_a[k]));
        }
        if (dual) {
            fwht128_cpu(row_b);
            for (uint32_t k = 0; k < K; ++k) {
                ref_xhb[(size_t)m * K + k] = f16_bits_to_f32(f32_to_f16_bits(row_b[k]));
            }
        }
    }

    float *d_x = nullptr, *d_w = nullptr, *d_norm = nullptr;
    uint16_t *d_sua = nullptr, *d_sub = nullptr, *d_xha = nullptr, *d_xhb = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_w, h_w.size() * sizeof(float));
    if (write_norm) cudaMalloc(&d_norm, h_x.size() * sizeof(float));
    cudaMalloc(&d_sua, h_sua.size() * sizeof(uint16_t));
    cudaMalloc(&d_xha, h_x.size() * sizeof(uint16_t));
    if (dual) {
        cudaMalloc(&d_sub, h_sub.size() * sizeof(uint16_t));
        cudaMalloc(&d_xhb, h_x.size() * sizeof(uint16_t));
    }
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sua, h_sua.data(), h_sua.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    if (dual) cudaMemcpy(d_sub, h_sub.data(), h_sub.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    if (dual) {
        ink::cuda_exl3::launch_rmsnorm_hadamard128_pre_dual_f16(
            d_x, d_w, d_sua, d_sub, d_xha, d_xhb, d_norm, M, K, eps, 0);
    } else {
        ink::cuda_exl3::launch_rmsnorm_hadamard128_pre_f16(
            d_x, d_w, d_sua, d_xha, d_norm, M, K, eps, 0);
    }
    cudaDeviceSynchronize();

    std::vector<uint16_t> got_xha_u(h_x.size()), got_xhb_u(dual ? h_x.size() : 0u);
    std::vector<float> got_norm(write_norm ? h_x.size() : 0u);
    cudaMemcpy(got_xha_u.data(), d_xha, got_xha_u.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    if (dual) cudaMemcpy(got_xhb_u.data(), d_xhb, got_xhb_u.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    if (write_norm) cudaMemcpy(got_norm.data(), d_norm, got_norm.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (size_t i = 0; i < ref_xha.size(); ++i) {
        max_err = std::max(max_err, std::fabs(ref_xha[i] - f16_bits_to_f32(got_xha_u[i])));
    }
    if (dual) {
        for (size_t i = 0; i < ref_xhb.size(); ++i) {
            max_err = std::max(max_err, std::fabs(ref_xhb[i] - f16_bits_to_f32(got_xhb_u[i])));
        }
    }
    if (write_norm) {
        for (size_t i = 0; i < ref_norm.size(); ++i) {
            max_err = std::max(max_err, std::fabs(ref_norm[i] - got_norm[i]));
        }
    }

    cudaFree(d_x); cudaFree(d_w); if (d_norm) cudaFree(d_norm);
    cudaFree(d_sua); cudaFree(d_xha);
    if (d_sub) cudaFree(d_sub);
    if (d_xhb) cudaFree(d_xhb);
    bool ok = (max_err <= 2.5e-3f);
    printf("[EXL3 rmsnorm_hadamard128_pre_f16 M=%u K=%u norm=%d dual=%d] max_err=%.6g %s\n",
           M, K, (int)write_norm, (int)dual, max_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_rmsnorm_hadamard_gemv_from_xh_parity(int bits, uint32_t M, uint32_t N, uint32_t K) {
    std::mt19937 rng(5200 + bits * 19 + M);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> wdist(0.5f, 1.5f);
    constexpr float eps = 1e-6f;

    std::vector<float> h_x((size_t)M * K), h_w(K), h_norm((size_t)M * K);
    for (auto& v : h_x) v = dist(rng);
    for (auto& v : h_w) v = wdist(rng);
    for (uint32_t m = 0; m < M; ++m) {
        double ss = 0.0;
        for (uint32_t k = 0; k < K; ++k) {
            double v = (double)h_x[(size_t)m * K + k];
            ss += v * v;
        }
        float inv = 1.0f / std::sqrt((float)(ss / (double)K) + eps);
        for (uint32_t k = 0; k < K; ++k) h_norm[(size_t)m * K + k] = h_x[(size_t)m * K + k] * inv * h_w[k];
    }

    size_t n_tiles = (size_t)(K / 16) * (size_t)(N / 16);
    std::vector<uint32_t> h_trellis(n_tiles * (size_t)bits * 4u);
    for (auto& w : h_trellis) w = rng();
    std::vector<uint16_t> h_suh(K), h_svh(N);
    for (auto& v : h_suh) v = f32_to_f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (auto& v : h_svh) v = f32_to_f16_bits((rng() & 1u) ? 1.0f : -1.0f);

    std::vector<float> ref_y((size_t)M * N);
    exl3_gemv_cpu(h_norm.data(), h_trellis.data(), h_suh.data(), h_svh.data(), ref_y.data(), M, N, K, bits);

    float *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    uint32_t* d_t = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_xh = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_w, h_w.size() * sizeof(float));
    cudaMalloc(&d_y, ref_y.size() * sizeof(float));
    cudaMalloc(&d_t, h_trellis.size() * sizeof(uint32_t));
    cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t));
    cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t));
    cudaMalloc(&d_xh, h_x.size() * sizeof(uint16_t));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_t, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_rmsnorm_hadamard128_pre_f16(d_x, d_w, d_suh, d_xh, nullptr, M, K, eps, 0);
    ink::cuda_exl3::launch_exl3_gemv_from_xh_f16(d_xh, reinterpret_cast<const uint8_t*>(d_t), d_svh, d_y, M, N, K, (uint32_t)bits, 0);
    cudaDeviceSynchronize();

    std::vector<float> got_y(ref_y.size());
    cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_err = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < ref_y.size(); ++i) {
        max_err = std::max(max_err, std::fabs(ref_y[i] - got_y[i]));
        max_ref = std::max(max_ref, std::fabs(ref_y[i]));
    }
    float rel_err = max_ref > 1e-6f ? (max_err / max_ref) : max_err;
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_y); cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_xh);
    bool ok = (rel_err < 1e-3f);
    printf("[EXL3 rmsnorm_hadamard_gemv_from_xh bits=%d M=%u N=%u K=%u] max_err=%.6g rel=%.4g %s\n",
           bits, M, N, K, max_err, rel_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_exl3_swiglu_asymmetric_clamp_parity() {
    const uint32_t n = 1024u;
    const float clamp = 5.0f;
    std::vector<float> h_g(n), h_u(n), ref(n);
    for (uint32_t i = 0; i < n; ++i) {
        h_g[i] = -12.0f + 24.0f * ((float)i / (float)(n - 1u));
        h_u[i] = -9.0f + 18.0f * ((float)((i * 37u) % n) / (float)(n - 1u));
        float g = std::min(h_g[i], clamp);
        float u = std::max(std::min(h_u[i], clamp), -clamp);
        ref[i] = (g / (1.0f + std::exp(-g))) * u;
    }
    float *d_g = nullptr, *d_u = nullptr, *d_o = nullptr;
    cudaMalloc(&d_g, n * sizeof(float));
    cudaMalloc(&d_u, n * sizeof(float));
    cudaMalloc(&d_o, n * sizeof(float));
    cudaMemcpy(d_g, h_g.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_u, h_u.data(), n * sizeof(float), cudaMemcpyHostToDevice);
    ink::cuda_exl3::launch_exl3_swiglu(d_g, d_u, d_o, n, clamp, 0);
    cudaDeviceSynchronize();
    std::vector<float> got(n);
    cudaMemcpy(got.data(), d_o, n * sizeof(float), cudaMemcpyDeviceToHost);
    float max_err = 0.0f;
    for (uint32_t i = 0; i < n; ++i) max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
    cudaFree(d_g); cudaFree(d_u); cudaFree(d_o);
    bool ok = (max_err < 1e-5f);
    printf("[EXL3 swiglu_asymmetric_clamp n=%u clamp=%.1f] max_err=%.6g %s\n", n, clamp, max_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

int test_hadamard128_pre_bf16_to_f16_parity(uint32_t M, uint32_t K) {
    std::mt19937 rng(7070u + M * 31u + K);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)M * K);
    std::vector<uint16_t> h_suh(K);
    for (auto& v : h_x_bf16) v = f32_to_bf16_bits(dist(rng));
    for (auto& s : h_suh) s = f32_to_f16_bits(dist(rng) + 1.0f);

    std::vector<float> ref((size_t)M * K);
    for (uint32_t m = 0; m < M; ++m) {
        std::vector<float> row(K);
        for (uint32_t k = 0; k < K; ++k) {
            row[k] = bf16_bits_to_f32(h_x_bf16[(size_t)m * K + k]) * f16_bits_to_f32(h_suh[k]);
        }
        fwht128_cpu(row);
        std::memcpy(ref.data() + (size_t)m * K, row.data(), K * sizeof(float));
    }

    uint16_t *d_x = nullptr, *d_suh = nullptr, *d_xh = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * sizeof(uint16_t));
    cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t));
    cudaMalloc(&d_xh, h_x_bf16.size() * sizeof(uint16_t));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_hadamard128_pre_bf16_to_f16(d_x, d_suh, d_xh, M, K, 0);
    cudaDeviceSynchronize();

    std::vector<uint16_t> got_h(ref.size());
    cudaMemcpy(got_h.data(), d_xh, got_h.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(ref[i] - f16_bits_to_f32(got_h[i])));
    }
    cudaFree(d_x); cudaFree(d_suh); cudaFree(d_xh);
    bool ok = (max_err < 1e-2f);
    printf("[EXL3 hadamard128_pre_bf16_to_f16 M=%u K=%u] max_err=%.6g %s\n", M, K, max_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_exl3_gemv_to_bf16_parity(int bits, uint32_t M, uint32_t N, uint32_t K) {
    std::mt19937 rng(9090u + bits * 19u + M);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);

    size_t trellis_words = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(bits * 4);
    std::vector<uint32_t> h_trellis(trellis_words);
    for (auto& w : h_trellis) w = u32dist(rng);

    std::vector<float> h_x((size_t)M * K);
    for (auto& v : h_x) v = dist(rng);

    std::vector<uint16_t> h_suh(K), h_svh(N);
    for (auto& s : h_suh) s = f32_to_f16_bits(dist(rng) + 1.0f);
    for (auto& s : h_svh) s = f32_to_f16_bits(dist(rng) + 1.0f);

    std::vector<float> h_ref((size_t)M * N, 0.0f);
    exl3_gemv_cpu(h_x.data(), h_trellis.data(), h_suh.data(), h_svh.data(), h_ref.data(), M, N, K, bits);

    float *d_x = nullptr, *d_xh = nullptr, *d_y_f32 = nullptr;
    uint32_t* d_trellis = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_y_bf16 = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xh, h_x.size() * sizeof(float));
    cudaMalloc(&d_y_f32, h_ref.size() * sizeof(float));
    cudaMalloc(&d_y_bf16, h_ref.size() * sizeof(uint16_t));
    cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t));
    cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t));
    cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t));

    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_exl3_gemv_to_bf16(
        d_x, reinterpret_cast<const uint8_t*>(d_trellis),
        d_suh, d_svh, d_xh, d_y_f32, d_y_bf16, M, N, K, (uint32_t)bits, 0);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_got_bf16(h_ref.size());
    cudaMemcpy(h_got_bf16.data(), d_y_bf16, h_got_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    float max_err = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        float ref_bf16 = bf16_bits_to_f32(f32_to_bf16_bits(h_ref[i]));
        float got_f32 = bf16_bits_to_f32(h_got_bf16[i]);
        max_err = std::max(max_err, std::fabs(ref_bf16 - got_f32));
        max_ref = std::max(max_ref, std::fabs(ref_bf16));
    }
    float rel_err = max_ref > 1e-6f ? (max_err / max_ref) : max_err;

    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_y_f32); cudaFree(d_y_bf16);
    cudaFree(d_trellis); cudaFree(d_suh); cudaFree(d_svh);

    bool ok = (rel_err < 1.5e-2f);
    printf("[EXL3 GEMV_to_BF16 bits=%d M=%u N=%u K=%u] max_err=%.6g rel=%.4g %s\n",
           bits, M, N, K, max_err, rel_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_exl3_prefill_f16_headroom() {
    const int bits = 4;
    const uint32_t M = 32u, N = 128u, K = 8192u;
    size_t trellis_words = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(bits * 4);
    std::vector<uint32_t> h_trellis(trellis_words, 0u);
    std::vector<float> h_x((size_t)M * K, 2000.0f);
    std::vector<uint16_t> h_suh(K, f32_to_f16_bits(1.0f));
    std::vector<uint16_t> h_svh(N, f32_to_f16_bits(0.001f));

    std::vector<float> h_ref((size_t)M * N, 0.0f);
    exl3_gemv_cpu(h_x.data(), h_trellis.data(), h_suh.data(), h_svh.data(), h_ref.data(), M, N, K, bits);

    float *d_x = nullptr, *d_xh = nullptr, *d_y = nullptr, *d_y_tmp = nullptr;
    uint32_t* d_trellis = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_y_bf16 = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xh, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, h_ref.size() * sizeof(float));
    cudaMalloc(&d_y_tmp, h_ref.size() * sizeof(float));
    cudaMalloc(&d_y_bf16, h_ref.size() * sizeof(uint16_t));
    cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t));
    cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t));
    cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t));

    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_exl3_gemv(
        d_x, reinterpret_cast<const uint8_t*>(d_trellis),
        d_suh, d_svh, d_xh, d_y, M, N, K, (uint32_t)bits, 0);
    ink::cuda_exl3::launch_exl3_gemv_to_bf16(
        d_x, reinterpret_cast<const uint8_t*>(d_trellis),
        d_suh, d_svh, d_xh, d_y_tmp, d_y_bf16, M, N, K, (uint32_t)bits, 0);
    cudaDeviceSynchronize();

    std::vector<float> h_got(h_ref.size());
    std::vector<uint16_t> h_got_bf16(h_ref.size());
    cudaMemcpy(h_got.data(), d_y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_got_bf16.data(), d_y_bf16, h_got_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    bool ok = true;
    float max_rel = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        float got_b = bf16_bits_to_f32(h_got_bf16[i]);
        if (!std::isfinite(h_got[i]) || !std::isfinite(got_b)) {
            ok = false;
            break;
        }
        float denom = std::max(1.0f, std::fabs(h_ref[i]));
        max_rel = std::max(max_rel, std::fabs(h_got[i] - h_ref[i]) / denom);
        max_rel = std::max(max_rel, std::fabs(got_b - h_ref[i]) / denom);
    }
    ok = ok && (max_rel < 2e-2f);
    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_y); cudaFree(d_y_tmp); cudaFree(d_y_bf16);
    cudaFree(d_trellis); cudaFree(d_suh); cudaFree(d_svh);
    printf("[EXL3 prefill_f16_headroom M=%u N=%u K=%u] max_rel=%.4g %s\n", M, N, K, max_rel, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_exl3_n_major_parity(int bits, uint32_t M, uint32_t N, uint32_t K) {
    std::mt19937 rng(7300 + bits * 131 + M * 17);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<float> h_x((size_t)M * K);
    for (auto& v : h_x) v = dist(rng);
    std::vector<uint16_t> h_suh(K), h_svh(N);
    for (uint32_t k = 0; k < K; ++k) h_suh[k] = f32_to_f16_bits((rng() & 1u) ? 1.0f : -1.0f);
    for (uint32_t n = 0; n < N; ++n) h_svh[n] = f32_to_f16_bits((rng() & 1u) ? 1.0f : -1.0f);

    uint32_t tiles_k = K / 16u, tiles_n = N / 16u;
    size_t tile_words = (size_t)bits * 4u;
    std::vector<uint32_t> h_t((size_t)tiles_k * tiles_n * tile_words);
    for (auto& w : h_t) w = rng();

    std::vector<uint32_t> h_nm(h_t.size());
    uint32_t n_blocks = tiles_n >> 3;
    for (uint32_t nb = 0; nb < n_blocks; ++nb) {
        for (uint32_t tk = 0; tk < tiles_k; ++tk) {
            const uint32_t* s = h_t.data() + ((size_t)tk * tiles_n + (size_t)nb * 8u) * tile_words;
            uint32_t* d = h_nm.data() + ((size_t)nb * tiles_k + tk) * 8u * tile_words;
            std::memcpy(d, s, 8u * tile_words * sizeof(uint32_t));
        }
    }

    std::vector<float> ref((size_t)M * N, 0.0f);
    exl3_gemv_cpu(h_x.data(), h_t.data(), h_suh.data(), h_svh.data(), ref.data(), M, N, K, bits);

    float *d_x = nullptr, *d_xh = nullptr, *d_y = nullptr;
    uint32_t* d_t = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr;
    cudaMalloc(&d_x, h_x.size() * sizeof(float));
    cudaMalloc(&d_xh, h_x.size() * sizeof(float));
    cudaMalloc(&d_y, ref.size() * sizeof(float));
    cudaMalloc(&d_t, h_nm.size() * sizeof(uint32_t));
    cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t));
    cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t));
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_t, h_nm.data(), h_nm.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_exl3_gemv(
        d_x, reinterpret_cast<const uint8_t*>(d_t),
        d_suh, d_svh, d_xh, d_y, M, N, K, (uint32_t)bits, 0, true);
    cudaDeviceSynchronize();

    std::vector<float> got(ref.size());
    cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_err = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(ref[i] - got[i]));
        max_ref = std::max(max_ref, std::fabs(ref[i]));
    }
    float rel = max_ref > 1e-6f ? (max_err / max_ref) : max_err;
    bool ok = (M == 1u) ? (max_err < 1e-3f) : (rel < 2e-3f);
    cudaFree(d_x); cudaFree(d_xh); cudaFree(d_y); cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh);
    printf("[EXL3 n_major bits=%d M=%u N=%u K=%u] max_err=%.6g rel=%.4g %s\n", bits, M, N, K, max_err, rel, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

void exl3_prefill_dense_from_xh_cpu(const uint16_t* xh_f16, const uint32_t* trellis,
                                    const uint16_t* svh, float* y,
                                    uint32_t M, uint32_t N, uint32_t K, int bits) {
    uint32_t tiles_k = K / 16u;
    uint32_t tiles_n = N / 16u;
    size_t tile_words = (size_t)bits * 4u;
    std::vector<float> W((size_t)K * N, 0.0f);
    float tile[16][16];
    for (uint32_t tk = 0u; tk < tiles_k; ++tk) {
        for (uint32_t tn = 0u; tn < tiles_n; ++tn) {
            decode_tile_cpu(trellis + ((size_t)tk * tiles_n + tn) * tile_words, bits, tile);
            for (uint32_t r = 0u; r < 16u; ++r) {
                for (uint32_t c = 0u; c < 16u; ++c) {
                    W[(size_t)(tk * 16u + r) * N + tn * 16u + c] = tile[r][c];
                }
            }
        }
    }
    std::vector<float> sv_f32(N);
    for (uint32_t n = 0u; n < N; ++n) sv_f32[n] = f16_bits_to_f32(svh[n]);

    std::vector<float> xh_row(K);
    std::vector<float> yh(N);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            xh_row[k] = f16_bits_to_f32(xh_f16[(size_t)m * K + k]);
        }
        std::fill(yh.begin(), yh.end(), 0.0f);
        for (uint32_t k = 0u; k < K; ++k) {
            float xv = xh_row[k];
            const float* wk = W.data() + (size_t)k * N;
            for (uint32_t n = 0u; n < N; ++n) {
                yh[n] += xv * wk[n];
            }
        }
        fwht128_cpu(yh);
        for (uint32_t n = 0u; n < N; ++n) {
            y[(size_t)m * N + n] = yh[n] * sv_f32[n];
        }
    }
}

int test_exl3_prefill_dense_parity(int bits, uint32_t M, uint32_t N, uint32_t K,
                                   bool out_bf16, bool beta_add) {
    std::mt19937 rng(7711u + (uint32_t)bits * 37u + M * 13u + N * 5u + K + (out_bf16 ? 101u : 0u) + (beta_add ? 211u : 0u));
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);

    size_t trellis_words = (size_t)(K / 16u) * (size_t)(N / 16u) * (size_t)(bits * 4);
    std::vector<uint32_t> h_trellis(trellis_words);
    for (auto& w : h_trellis) w = u32dist(rng);

    std::vector<uint16_t> h_xh((size_t)M * K);
    for (auto& v : h_xh) v = f32_to_f16_bits(dist(rng));

    std::vector<uint16_t> h_svh(N);
    for (auto& s : h_svh) s = f32_to_f16_bits(dist(rng) + 1.0f);

    std::vector<float> h_ref((size_t)M * N, 0.0f);
    exl3_prefill_dense_from_xh_cpu(h_xh.data(), h_trellis.data(), h_svh.data(), h_ref.data(), M, N, K, bits);

    std::vector<float> h_init_f32((size_t)M * N, 0.0f);
    std::vector<uint16_t> h_init_bf16((size_t)M * N, 0u);
    if (beta_add) {
        for (size_t i = 0; i < h_ref.size(); ++i) {
            float v = dist(rng);
            h_init_f32[i] = v;
            h_init_bf16[i] = f32_to_bf16_bits(v);
            h_ref[i] += out_bf16 ? bf16_bits_to_f32(h_init_bf16[i]) : v;
        }
    }

    uint16_t *d_xh = nullptr, *d_svh = nullptr, *d_y_bf16 = nullptr;
    uint32_t* d_trellis = nullptr;
    float* d_y_f32 = nullptr;
    cudaMalloc(&d_xh, h_xh.size() * sizeof(uint16_t));
    cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t));
    cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t));
    cudaMemcpy(d_xh, h_xh.data(), h_xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

    float max_err = 0.0f, max_ref = 0.0f;
    cudaError_t err = cudaSuccess;
    if (out_bf16) {
        cudaMalloc(&d_y_bf16, h_ref.size() * sizeof(uint16_t));
        if (beta_add) {
            cudaMemcpy(d_y_bf16, h_init_bf16.data(), h_init_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        }
        ink::cuda_exl3::launch_exl3_prefill_dense_f16_to_bf16(
            d_xh, reinterpret_cast<const uint8_t*>(d_trellis), d_svh, d_y_bf16, M, N, K, (uint32_t)bits, 0, beta_add);
        err = cudaDeviceSynchronize();
        std::vector<uint16_t> h_got(h_ref.size());
        cudaMemcpy(h_got.data(), d_y_bf16, h_got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < h_ref.size(); ++i) {
            float ref_b = bf16_bits_to_f32(f32_to_bf16_bits(h_ref[i]));
            float got_b = bf16_bits_to_f32(h_got[i]);
            max_err = std::max(max_err, std::fabs(ref_b - got_b));
            max_ref = std::max(max_ref, std::fabs(ref_b));
        }
        cudaFree(d_y_bf16);
    } else {
        cudaMalloc(&d_y_f32, h_ref.size() * sizeof(float));
        if (beta_add) {
            cudaMemcpy(d_y_f32, h_init_f32.data(), h_init_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
        }
        ink::cuda_exl3::launch_exl3_prefill_dense_f16_to_f32(
            d_xh, reinterpret_cast<const uint8_t*>(d_trellis), d_svh, d_y_f32, M, N, K, (uint32_t)bits, 0, beta_add);
        err = cudaDeviceSynchronize();
        std::vector<float> h_got(h_ref.size());
        cudaMemcpy(h_got.data(), d_y_f32, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < h_ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(h_ref[i] - h_got[i]));
            max_ref = std::max(max_ref, std::fabs(h_ref[i]));
        }
        cudaFree(d_y_f32);
    }

    cudaFree(d_xh); cudaFree(d_svh); cudaFree(d_trellis);
    float rel_err = max_ref > 1e-6f ? (max_err / max_ref) : max_err;
    float tol = out_bf16 ? 1e-2f : 2e-3f;
    bool ok = (err == cudaSuccess) && (rel_err < tol);
    printf("[EXL3 prefill_dense bits=%d M=%u N=%u K=%u %s beta=%d] max_err=%.6g rel=%.4g %s\n",
           bits, M, N, K, out_bf16 ? "BF16" : "F32", beta_add ? 1 : 0, max_err, rel_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_moe_down_accum_bf16_parity(int bits, uint32_t T, uint32_t N, uint32_t K) {
    const uint32_t E = 8u;
    const uint32_t top_k = 3u;
    const uint32_t slots = T * top_k;
    std::mt19937 rng(4242u + bits * 17u + T);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);

    size_t tile_words = (size_t)bits * 4u;
    size_t exp_words = (size_t)(K / 16u) * (size_t)(N / 16u) * tile_words;
    size_t stride_bytes = exp_words * sizeof(uint32_t);
    std::vector<uint32_t> h_trellis((size_t)E * exp_words);
    for (auto& w : h_trellis) w = u32dist(rng);

    std::vector<uint16_t> h_suh((size_t)E * K), h_svh((size_t)E * N);
    for (auto& s : h_suh) s = f32_to_f16_bits((rng() & 1u) ? 0.5f : -0.5f);
    for (auto& s : h_svh) s = f32_to_f16_bits((rng() & 1u) ? 0.5f : -0.5f);

    std::vector<float> h_act((size_t)slots * K);
    for (auto& v : h_act) v = dist(rng);

    std::vector<int32_t> h_ids(slots);
    std::vector<float> h_w(slots);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            h_ids[t * top_k + k] = (int32_t)((t * 3u + k * 2u) % E);
            h_w[t * top_k + k] = 0.25f + 0.1f * (float)k;
        }
    }

    std::vector<float> h_init_f32((size_t)T * N);
    std::vector<uint16_t> h_init_bf16((size_t)T * N);
    for (size_t i = 0; i < h_init_f32.size(); ++i) {
        float v = dist(rng);
        h_init_bf16[i] = f32_to_bf16_bits(v);
        h_init_f32[i] = bf16_bits_to_f32(h_init_bf16[i]);
    }

    float *d_act = nullptr, *d_w = nullptr, *d_xh = nullptr, *d_out_f32 = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_out_bf16 = nullptr;
    int32_t* d_ids = nullptr;
    uint32_t* d_trellis = nullptr;
    cudaMalloc(&d_act, h_act.size() * sizeof(float));
    cudaMalloc(&d_w, h_w.size() * sizeof(float));
    cudaMalloc(&d_xh, (size_t)slots * K * sizeof(float));
    cudaMalloc(&d_out_f32, h_init_f32.size() * sizeof(float));
    cudaMalloc(&d_out_bf16, h_init_bf16.size() * sizeof(uint16_t));
    cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t));
    cudaMalloc(&d_svh, h_svh.size() * sizeof(uint16_t));
    cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
    cudaMalloc(&d_trellis, h_trellis.size() * sizeof(uint32_t));

    cudaMemcpy(d_act, h_act.data(), h_act.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_f32, h_init_f32.data(), h_init_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_out_bf16, h_init_bf16.data(), h_init_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_trellis, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), cudaMemcpyHostToDevice);

    ink::cuda_exl3::launch_exl3_moe_down_accum(
        d_act, reinterpret_cast<const uint8_t*>(d_trellis), d_suh, d_svh, (uint32_t)bits, (uint32_t)stride_bytes,
        d_ids, d_w, d_xh, d_out_f32, T, top_k, N, K, 0u, E, 0, false, false);
    ink::cuda_exl3::launch_exl3_moe_down_accum_bf16(
        d_act, reinterpret_cast<const uint8_t*>(d_trellis), d_suh, d_svh, (uint32_t)bits, (uint32_t)stride_bytes,
        d_ids, d_w, d_xh, d_out_bf16, T, top_k, N, K, 0u, E, 0, false, false);
    cudaError_t err = cudaDeviceSynchronize();

    std::vector<float> ref_f32(h_init_f32.size());
    std::vector<uint16_t> got_bf16(h_init_bf16.size());
    cudaMemcpy(ref_f32.data(), d_out_f32, ref_f32.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_bf16.data(), d_out_bf16, got_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    float max_err = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < ref_f32.size(); ++i) {
        float g = bf16_bits_to_f32(got_bf16[i]);
        max_err = std::max(max_err, std::fabs(ref_f32[i] - g));
        max_ref = std::max(max_ref, std::fabs(ref_f32[i]));
    }
    float rel_err = max_ref > 1e-6f ? (max_err / max_ref) : max_err;
    cudaFree(d_act); cudaFree(d_w); cudaFree(d_xh); cudaFree(d_out_f32); cudaFree(d_out_bf16);
    cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_ids); cudaFree(d_trellis);
    bool ok = (err == cudaSuccess) && (rel_err < 2e-2f);
    printf("[EXL3 moe_down_accum_bf16 bits=%d T=%u N=%u K=%u] max_err=%.6g rel=%.4g %s\n",
           bits, T, N, K, max_err, rel_err, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int test_grouped_to_xh_f16_and_router_group_parity() {
    // 1. Grouped prefill to_xh_f16 parity (M=65, G=2, N=256, K=256, bits=5)
    {
        const uint32_t M = 65u, G = 2u, N = 256u, K = 256u, bits = 5u;
        std::mt19937 rng(5151u);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);
        size_t g_words = (size_t)(K / 16u) * (size_t)(N / 16u) * (size_t)(bits * 4u);
        uint32_t g_stride = (uint32_t)(g_words * sizeof(uint32_t));
        std::vector<uint32_t> h_t((size_t)G * g_words);
        for (auto& w : h_t) w = u32dist(rng);
        std::vector<uint16_t> h_suh((size_t)G * K), h_svh((size_t)G * N), h_nsuh((size_t)G * N);
        for (auto& s : h_suh) s = f32_to_f16_bits((rng() & 1u) ? 0.5f : -0.5f);
        for (auto& s : h_svh) s = f32_to_f16_bits((rng() & 1u) ? 0.5f : -0.5f);
        for (auto& s : h_nsuh) s = f32_to_f16_bits((rng() & 1u) ? 0.5f : -0.5f);
        std::vector<float> h_x((size_t)M * G * K);
        for (auto& v : h_x) v = dist(rng);

        float *d_x = nullptr, *d_xh = nullptr, *d_y_ref = nullptr;
        uint16_t *d_suh = nullptr, *d_svh = nullptr, *d_nsuh = nullptr, *d_xh_in = nullptr, *d_xh_ref = nullptr, *d_xh_fus = nullptr;
        uint32_t* d_t = nullptr;
        cudaMalloc(&d_x, h_x.size() * 4);
        cudaMalloc(&d_xh, h_x.size() * 4);
        cudaMalloc(&d_y_ref, (size_t)M * G * N * 4);
        cudaMalloc(&d_suh, h_suh.size() * 2);
        cudaMalloc(&d_svh, h_svh.size() * 2);
        cudaMalloc(&d_nsuh, h_nsuh.size() * 2);
        cudaMalloc(&d_xh_in, h_x.size() * 2);
        cudaMalloc(&d_xh_ref, (size_t)M * G * N * 2);
        cudaMalloc(&d_xh_fus, (size_t)M * G * N * 2);
        cudaMalloc(&d_t, h_t.size() * 4);
        cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_svh, h_svh.data(), h_svh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_nsuh, h_nsuh.data(), h_nsuh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_t, h_t.data(), h_t.size() * 4, cudaMemcpyHostToDevice);

        // Unfused reference: grouped_gemv -> hadamard128_pre_f16 (via host FWHT on y_ref)
        ink::cuda_exl3::launch_exl3_grouped_gemv(
            d_x, reinterpret_cast<const uint8_t*>(d_t), d_suh, d_svh, d_xh, d_y_ref, M, G, N, K, bits, g_stride, 0);
        // Reuse d_xh (which now holds FP16 grouped pre-hadamard input) for fused grouped_gemv_from_xh_f16_to_xh_f16
        ink::cuda_exl3::launch_exl3_grouped_gemv_from_xh_f16_to_xh_f16(
            reinterpret_cast<const uint16_t*>(d_xh), reinterpret_cast<const uint8_t*>(d_t), d_svh, d_nsuh, d_xh_fus,
            M, G, N, K, bits, g_stride, 0);
        cudaError_t err = cudaDeviceSynchronize();
        std::vector<float> y_ref((size_t)M * G * N);
        std::vector<uint16_t> xh_fus((size_t)M * G * N);
        cudaMemcpy(y_ref.data(), d_y_ref, y_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(xh_fus.data(), d_xh_fus, xh_fus.size() * 2, cudaMemcpyDeviceToHost);
        float max_err = 0.0f, max_ref = 0.0f;
        for (uint32_t m = 0; m < M; ++m) {
            std::vector<float> row((size_t)G * N);
            for (size_t c = 0; c < (size_t)G * N; ++c) row[c] = y_ref[(size_t)m * G * N + c] * f16_bits_to_f32(h_nsuh[c]);
            fwht128_cpu(row);
            for (size_t c = 0; c < (size_t)G * N; ++c) {
                float got = f16_bits_to_f32(xh_fus[(size_t)m * G * N + c]);
                max_err = std::max(max_err, std::fabs(row[c] - got));
                max_ref = std::max(max_ref, std::fabs(row[c]));
            }
        }
        cudaFree(d_x); cudaFree(d_xh); cudaFree(d_y_ref); cudaFree(d_suh); cudaFree(d_svh);
        cudaFree(d_nsuh); cudaFree(d_xh_in); cudaFree(d_xh_ref); cudaFree(d_xh_fus); cudaFree(d_t);
        float rel = max_ref > 1e-6f ? (max_err / max_ref) : max_err;
        bool ok = (err == cudaSuccess) && (rel < 5e-3f);
        printf("[EXL3 grouped_to_xh_f16 bits=%u M=%u G=%u N=%u K=%u] max_err=%.6g rel=%.4g %s\n",
               bits, M, G, N, K, max_err, rel, ok ? "PASS" : "FAIL");
        if (!ok) return 1;
    }

    // 2. Fused router_topk_group_slots + MoE gate_up reuse_group_meta parity (T=6, E=384, top_k=6)
    {
        const uint32_t T = 6u, E = 384u, top_k = 6u;
        std::mt19937 rng(6262u);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> h_logits((size_t)T * E), h_bias(E);
        for (auto& v : h_logits) v = dist(rng);
        for (auto& v : h_bias) v = dist(rng) * 0.2f;
        float *d_logits = nullptr, *d_bias = nullptr, *d_w = nullptr;
        int32_t* d_ids = nullptr;
        cudaMalloc(&d_logits, h_logits.size() * 4);
        cudaMalloc(&d_bias, h_bias.size() * 4);
        cudaMalloc(&d_ids, (size_t)T * top_k * 4);
        cudaMalloc(&d_w, (size_t)T * top_k * 4);
        cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice);
        ink::cuda_exl3::launch_exl3_router_topk_group_slots(
            d_logits, d_bias, d_ids, d_w, T, E, top_k, 1u, 1.0f, 0u, E, 0, 0.85f, 3u);
        cudaError_t err = cudaDeviceSynchronize();
        std::vector<int32_t> ids((size_t)T * top_k);
        std::vector<float> ws((size_t)T * top_k);
        cudaMemcpy(ids.data(), d_ids, ids.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ws.data(), d_w, ws.size() * 4, cudaMemcpyDeviceToHost);
        bool ok = (err == cudaSuccess);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t kept = 0u;
            float sum = 0.0f;
            for (uint32_t k = 0; k < top_k; ++k) {
                if (ids[t * top_k + k] >= 0) { ++kept; sum += ws[t * top_k + k]; }
            }
            if (kept < 3u || kept > top_k || std::fabs(sum - 1.0f) > 1e-4f) ok = false;
        }
        cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_w);
        printf("[EXL3 router_topk_group_slots T=%u E=%u top_k=%u] %s\n", T, E, top_k, ok ? "PASS" : "FAIL");
        if (!ok) return 1;
    }
    return 0;
}

}

int test_moe_folded_shexp_parity(uint32_t T) {
    const uint32_t E = 8u, top_k = 3u, N = 256u, K = 1024u;
    const uint32_t r_bits = 6u, s_bits = 10u;
    const float clamp_exp = 7.0f, clamp_shexp = 6.0f;
    std::mt19937 rng(9901u + T * 31u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);

    auto make_trellis = [&](uint32_t rows, uint32_t cols, uint32_t bits, uint32_t count) {
        size_t words = (size_t)count * (cols / 16u) * (rows / 16u) * (bits * 4u);
        std::vector<uint32_t> v(words);
        for (auto& w : v) w = u32dist(rng);
        return v;
    };
    auto make_h16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& x : v) x = f32_to_f16_bits(dist(rng) + 0.5f);
        return v;
    };

    auto h_g = make_trellis(N, K, r_bits, E), h_u = make_trellis(N, K, r_bits, E), h_d = make_trellis(K, N, r_bits, E);
    auto h_sg = make_trellis(N, K, s_bits, 1u), h_su = make_trellis(N, K, s_bits, 1u), h_sd = make_trellis(K, N, s_bits, 1u);
    auto h_g_suh = make_h16((size_t)E * K), h_g_svh = make_h16((size_t)E * N);
    auto h_u_suh = make_h16((size_t)E * K), h_u_svh = make_h16((size_t)E * N);
    auto h_d_suh = make_h16((size_t)E * N), h_d_svh = make_h16((size_t)E * K);
    auto h_sg_suh = make_h16(K), h_sg_svh = make_h16(N);
    auto h_su_suh = make_h16(K), h_su_svh = make_h16(N);
    auto h_sd_suh = make_h16(N), h_sd_svh = make_h16(K);

    std::vector<float> h_x((size_t)T * K);
    for (auto& v : h_x) v = dist(rng);
    std::vector<int32_t> h_ids((size_t)T * top_k);
    std::vector<float> h_w((size_t)T * top_k);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            h_ids[t * top_k + k] = (int32_t)((t * 2u + k) % E);
            h_w[t * top_k + k] = 0.2f + 0.1f * (float)k;
        }
    }

    auto alloc_copy = [](const auto& vec) {
        using Elem = typename std::decay_t<decltype(vec)>::value_type;
        Elem* p = nullptr;
        cudaMalloc(&p, vec.size() * sizeof(Elem));
        cudaMemcpy(p, vec.data(), vec.size() * sizeof(Elem), cudaMemcpyHostToDevice);
        return p;
    };
    auto *d_g = alloc_copy(h_g), *d_u = alloc_copy(h_u), *d_d = alloc_copy(h_d);
    auto *d_sg = alloc_copy(h_sg), *d_su = alloc_copy(h_su), *d_sd = alloc_copy(h_sd);
    auto *d_g_suh = alloc_copy(h_g_suh), *d_g_svh = alloc_copy(h_g_svh);
    auto *d_u_suh = alloc_copy(h_u_suh), *d_u_svh = alloc_copy(h_u_svh);
    auto *d_d_suh = alloc_copy(h_d_suh), *d_d_svh = alloc_copy(h_d_svh);
    auto *d_sg_suh = alloc_copy(h_sg_suh), *d_sg_svh = alloc_copy(h_sg_svh);
    auto *d_su_suh = alloc_copy(h_su_suh), *d_su_svh = alloc_copy(h_su_svh);
    auto *d_sd_suh = alloc_copy(h_sd_suh), *d_sd_svh = alloc_copy(h_sd_svh);
    auto *d_x = alloc_copy(h_x), *d_w = alloc_copy(h_w);
    auto *d_ids = alloc_copy(h_ids);

    float *d_xh = nullptr, *d_act = nullptr, *d_out_ref = nullptr, *d_out_fold = nullptr, *d_gt = nullptr, *d_ut = nullptr;
    cudaMalloc(&d_xh, (size_t)T * (top_k + 1u) * 2u * K * sizeof(float));
    cudaMalloc(&d_act, (size_t)T * (top_k + 1u) * N * sizeof(float));
    cudaMalloc(&d_out_ref, (size_t)T * K * sizeof(float));
    cudaMalloc(&d_out_fold, (size_t)T * K * sizeof(float));
    cudaMalloc(&d_gt, (size_t)T * N * sizeof(float));
    cudaMalloc(&d_ut, (size_t)T * N * sizeof(float));
    cudaMemset(d_out_ref, 0, (size_t)T * K * sizeof(float));
    cudaMemset(d_out_fold, 0, (size_t)T * K * sizeof(float));

    uint32_t g_stride = (uint32_t)((K / 16u) * (N / 16u) * (r_bits * 4u) * 4u);
    uint32_t d_stride = (uint32_t)((N / 16u) * (K / 16u) * (r_bits * 4u) * 4u);

    // Reference: dense shexp + separate routed MoE
    ink::cuda_exl3::launch_exl3_dense_gate_up_swiglu(
        d_x, reinterpret_cast<const uint8_t*>(d_sg), d_sg_suh, d_sg_svh, s_bits,
        reinterpret_cast<const uint8_t*>(d_su), d_su_suh, d_su_svh, s_bits,
        d_xh, d_gt, d_ut, d_act, T, N, K, clamp_shexp, 0);
    ink::cuda_exl3::launch_exl3_gemv(
        d_act, reinterpret_cast<const uint8_t*>(d_sd), d_sd_suh, d_sd_svh, d_xh, d_out_ref, T, K, N, s_bits, 0);
    bool ref_f16 = false;
    ink::cuda_exl3::launch_exl3_moe_gate_up_swiglu(
        d_x, reinterpret_cast<const uint8_t*>(d_g), d_g_suh, d_g_svh, r_bits, g_stride,
        reinterpret_cast<const uint8_t*>(d_u), d_u_suh, d_u_svh, r_bits, g_stride,
        d_ids, d_xh, d_act, T, top_k, N, K, 0u, E, clamp_exp, 0, nullptr, nullptr, d_d_suh, &ref_f16);
    ink::cuda_exl3::launch_exl3_moe_down_accum(
        d_act, reinterpret_cast<const uint8_t*>(d_d), d_d_suh, d_d_svh, r_bits, d_stride,
        d_ids, d_w, d_xh, d_out_ref, T, top_k, K, N, 0u, E, 0, true, ref_f16);

    // Folded MoE + shexp
    ink::cuda_exl3::Exl3FoldedShexp fs{};
    fs.gate_trellis = reinterpret_cast<const uint8_t*>(d_sg); fs.gate_suh = d_sg_suh; fs.gate_svh = d_sg_svh;
    fs.up_trellis = reinterpret_cast<const uint8_t*>(d_su); fs.up_suh = d_su_suh; fs.up_svh = d_su_svh;
    fs.down_trellis = reinterpret_cast<const uint8_t*>(d_sd); fs.down_suh = d_sd_suh; fs.down_svh = d_sd_svh;
    fs.gate_bits = s_bits; fs.up_bits = s_bits; fs.down_bits = s_bits; fs.swiglu_clamp = clamp_shexp;
    bool fold_f16 = false;
    ink::cuda_exl3::launch_exl3_moe_gate_up_swiglu(
        d_x, reinterpret_cast<const uint8_t*>(d_g), d_g_suh, d_g_svh, r_bits, g_stride,
        reinterpret_cast<const uint8_t*>(d_u), d_u_suh, d_u_svh, r_bits, g_stride,
        d_ids, d_xh, d_act, T, top_k, N, K, 0u, E, clamp_exp, 0, nullptr, nullptr, d_d_suh, &fold_f16, false, false, &fs);
    ink::cuda_exl3::launch_exl3_moe_down_accum(
        d_act, reinterpret_cast<const uint8_t*>(d_d), d_d_suh, d_d_svh, r_bits, d_stride,
        d_ids, d_w, d_xh, d_out_fold, T, top_k, K, N, 0u, E, 0, true, fold_f16, &fs);
    cudaError_t err = cudaDeviceSynchronize();

    std::vector<float> h_ref((size_t)T * K), h_fold((size_t)T * K);
    cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_fold.data(), d_out_fold, h_fold.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_err = 0.0f, max_ref = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        max_err = std::max(max_err, std::fabs(h_ref[i] - h_fold[i]));
        max_ref = std::max(max_ref, std::fabs(h_ref[i]));
    }
    float rel = max_ref > 1e-6f ? (max_err / max_ref) : max_err;
    bool ok = (err == cudaSuccess) && fold_f16 && (rel < 5e-3f);
    printf("[EXL3 folded_shexp T=%u rb=%u sb=%u] max_err=%.6g rel=%.4g %s\n", T, r_bits, s_bits, max_err, rel, ok ? "PASS" : "FAIL");

    cudaFree(d_g); cudaFree(d_u); cudaFree(d_d); cudaFree(d_sg); cudaFree(d_su); cudaFree(d_sd);
    cudaFree(d_g_suh); cudaFree(d_g_svh); cudaFree(d_u_suh); cudaFree(d_u_svh); cudaFree(d_d_suh); cudaFree(d_d_svh);
    cudaFree(d_sg_suh); cudaFree(d_sg_svh); cudaFree(d_su_suh); cudaFree(d_su_svh); cudaFree(d_sd_suh); cudaFree(d_sd_svh);
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_ids); cudaFree(d_xh); cudaFree(d_act);
    cudaFree(d_out_ref); cudaFree(d_out_fold); cudaFree(d_gt); cudaFree(d_ut);
    return ok ? 0 : 1;
}

int main() {
    int fails = 0;
    for (uint32_t M : {1u, 7u, 8u, 65u, 257u}) {
        fails += test_hadamard128_pre_parity(M, 512u);
    }
    for (uint32_t M : {32u, 65u}) {
        fails += test_hadamard128_pre_bf16_to_f16_parity(M, 512u);
    }
    for (uint32_t K : {5120u, 7168u}) {
        for (uint32_t M : {1u, 7u, 64u, 257u}) {
            fails += test_rmsnorm_hadamard128_pre_f16_parity(M, K, false, false);
            fails += test_rmsnorm_hadamard128_pre_f16_parity(M, K, true, true);
        }
    }
    fails += test_rmsnorm_hadamard_gemv_from_xh_parity(8, 64, 256, 512);
    fails += test_exl3_swiglu_asymmetric_clamp_parity();
    for (int bits : {3, 4, 5, 6, 7, 8, 12}) {
        fails += test_exl3_n_major_parity(bits, 1, 256, 512);
        fails += test_exl3_n_major_parity(bits, 5, 256, 512);
        fails += test_exl3_n_major_parity(bits, 65, 256, 512);
    }
    for (int bits : {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}) {
        fails += test_gemv_bits(bits, 1, 256, 512);
        fails += test_gemv_bits(bits, 5, 256, 512);
        fails += test_gemv_bits(bits, 65, 256, 512);
    }
    for (int bits : {3, 5, 6, 7, 9, 10, 11, 13, 15, 16}) {
        fails += test_exl3_gemv_to_bf16_parity(bits, 32, 256, 512);
        fails += test_exl3_gemv_to_bf16_parity(bits, 65, 256, 512);
    }
    for (int bits : {3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16}) {
        for (uint32_t M : {32u, 65u, 130u}) {
            fails += test_exl3_prefill_dense_parity(bits, M, 128u, 256u, false, false);
            fails += test_exl3_prefill_dense_parity(bits, M, 384u, 512u, false, false);
        }
        fails += test_exl3_prefill_dense_parity(bits, 65u, 512u, 512u, false, true);
    }
    fails += test_exl3_prefill_f16_headroom();
    fails += test_grouped_gemv_parity(5, 1, 3, 128, 256);
    fails += test_grouped_gemv_parity(5, 33, 3, 128, 256);
    fails += test_grouped_gemv_parity(6, 1, 3, 128, 256);
    fails += test_dual_dense_parity(5, 9, 256, 128, 256);
    fails += test_dual_dense_parity(8, 9, 256, 128, 256);
    fails += test_moe_ep(5, 2);
    fails += test_moe_ep(5, 64);
    fails += test_moe_ep(4, 2);
    fails += test_moe_ep(6, 2);
    fails += test_moe_ep(6, 64);
    fails += test_moe_ep(7, 2);
    fails += test_moe_fat64_partial_tiles(4, 256, 256);
    fails += test_moe_fat64_partial_tiles(5, 256, 256);
    fails += test_moe_fat64_partial_tiles(6, 256, 256);
    fails += test_moe_fat64_partial_tiles(5, 256, 384);
    fails += test_moe_fat64_partial_tiles(7, 256, 384);
    fails += test_moe_fat64_partial_tiles(10, 256, 384);
    fails += test_moe_down_accum_bf16_parity(5, 96, 384, 256);
    fails += test_moe_down_accum_bf16_parity(6, 96, 384, 256);
    fails += test_grouped_to_xh_f16_and_router_group_parity();
    fails += test_moe_folded_shexp_parity(1);
    fails += test_moe_folded_shexp_parity(4);
    fails += test_moe_folded_shexp_parity(12);
    if (fails > 0) {
        fprintf(stderr, "EXL3 kernel tests FAILED (%d)\n", fails);
        return 1;
    }
    printf("ALL EXL3 CUDA KERNEL TESTS PASSED!\n");
    return 0;
}
