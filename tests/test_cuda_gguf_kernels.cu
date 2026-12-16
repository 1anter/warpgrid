#include "../src/cuda/ds_slot_state_io.cuh"
#include "../src/cuda/kernels_gguf.cuh"
#include "../src/gguf_iq_tables.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
        return; \
    } \
} while (0)

static void run_test(const char* name, void (*fn)()) {
    int before = g_failed;
    fn();
    if (g_failed == before) {
        ++g_passed;
        printf("[PASS] %s\n", name);
    } else {
        printf("[FAIL] %s\n", name);
    }
}

static uint16_t f32_to_f16_bits(float v) {
    uint32_t u = 0;
    memcpy(&u, &v, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x3FFu;
            u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float out = 0.0f;
    memcpy(&out, &u, 4);
    return out;
}

static void dequant_iq1_s_block_ref(const uint8_t* blk, float* out) {
    uint16_t d16 = 0;
    memcpy(&d16, blk, 2);
    float d = f16_bits_to_f32(d16);
    const uint8_t* qs = blk + 2;
    const uint16_t* qh = reinterpret_cast<const uint16_t*>(blk + 34);
    for (int ib = 0; ib < 8; ++ib) {
        float dl = d * (float)(2 * ((qh[ib] >> 12) & 7) + 1);
        float ml = dl * ((qh[ib] & 0x8000u) ? (-1.0f - ink::kIq1sDelta) : (-1.0f + ink::kIq1sDelta));
        for (int l = 0; l < 4; ++l) {
            uint32_t idx = (uint32_t)qs[ib * 4 + l] | (((uint32_t)((qh[ib] >> (3 * l)) & 7u)) << 8);
            uint32_t packed = ink::kIq1sGridGpu[idx];
            const uint8_t* gp = reinterpret_cast<const uint8_t*>(&packed);
            for (int j = 0; j < 4; ++j) {
                out[ib * 32 + l * 8 + j] = dl * (float)(gp[j] & 0x0Fu) + ml;
                out[ib * 32 + l * 8 + 4 + j] = dl * (float)(gp[j] >> 4) + ml;
            }
        }
    }
}

static void dequant_iq2_xxs_block_ref(const uint8_t* blk, float* out) {
    uint16_t d16 = 0;
    memcpy(&d16, blk, 2);
    float d = f16_bits_to_f32(d16);
    const uint16_t* qs = reinterpret_cast<const uint16_t*>(blk + 2);
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32[2];
        memcpy(aux32, qs + 4 * ib32, 8);
        const uint8_t* aux8 = reinterpret_cast<const uint8_t*>(aux32);
        float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t* grid = reinterpret_cast<const uint8_t*>(&ink::kIq2xxsGrid[aux8[l]]);
            uint8_t signs = ink::kSignsIq2xs[(aux32[1] >> (7 * l)) & 127u];
            for (int j = 0; j < 8; ++j) {
                out[ib32 * 32 + l * 8 + j] = db * (float)grid[j] * ((signs & ink::kMaskIq2xs[j]) ? -1.0f : 1.0f);
            }
        }
    }
}

static void test_cuda_gguf_gemv_q8_0() {
    const uint32_t M = 2, N = 8, K = 64;
    const size_t row_bytes = (K / 32) * 34;
    std::vector<float> X((size_t)M * K);
    std::vector<uint8_t> W((size_t)N * row_bytes);
    for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin((float)(i + 1) * 0.13f);
    for (uint32_t n = 0; n < N; ++n) {
        for (uint32_t b = 0; b < K / 32; ++b) {
            uint8_t* blk = W.data() + n * row_bytes + b * 34;
            uint16_t d16 = f32_to_f16_bits(0.05f * (float)(n + 1));
            memcpy(blk, &d16, 2);
            for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t)(int8_t)(((n * 7 + b * 13 + i * 5) % 21) - 10);
        }
    }
    float* dx = nullptr;
    uint8_t* dw = nullptr;
    float* dy = nullptr;
    EXPECT_TRUE(cudaMalloc(&dx, X.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&dw, W.size()) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&dy, (size_t)M * N * sizeof(float)) == cudaSuccess);
    cudaMemcpy(dx, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, W.data(), W.size(), cudaMemcpyHostToDevice);

    ink::cuda_gguf::launch_gemv(ink::GgmlType::Q8_0, dx, dw, dy, M, N, K, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> Y((size_t)M * N);
    cudaMemcpy(Y.data(), dy, Y.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dx);
    cudaFree(dw);
    cudaFree(dy);

    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (uint32_t b = 0; b < K / 32; ++b) {
                const uint8_t* blk = W.data() + n * row_bytes + b * 34;
                uint16_t d16 = 0;
                memcpy(&d16, blk, 2);
                float d = f16_bits_to_f32(d16);
                for (int i = 0; i < 32; ++i) {
                    ref += X[m * K + b * 32 + i] * d * (float)(int8_t)blk[2 + i];
                }
            }
            EXPECT_TRUE(std::abs(Y[m * N + n] - ref) < 1e-3f);
        }
    }
}

static void test_cuda_gguf_gemv_iq1_s_and_iq2_xxs() {
    const uint32_t M = 2, N = 6, K = 256;
    std::vector<float> X((size_t)M * K);
    for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin((float)(i + 3) * 0.07f);

    std::vector<uint8_t> W1((size_t)N * 50);
    std::vector<uint8_t> W2((size_t)N * 66);
    for (uint32_t n = 0; n < N; ++n) {
        uint16_t d16 = f32_to_f16_bits(0.1f * (float)(n + 1));
        memcpy(W1.data() + n * 50, &d16, 2);
        memcpy(W2.data() + n * 66, &d16, 2);
        for (size_t i = 2; i < 50; ++i) W1[n * 50 + i] = (uint8_t)((n * 53 + i * 29 + 11) & 0xFF);
        for (size_t i = 2; i < 66; ++i) W2[n * 66 + i] = (uint8_t)((n * 41 + i * 19 + 7) & 0xFF);
    }

    float* dx = nullptr;
    uint8_t* dw1 = nullptr;
    uint8_t* dw2 = nullptr;
    float* dy1 = nullptr;
    float* dy2 = nullptr;
    cudaMalloc(&dx, X.size() * sizeof(float));
    cudaMalloc(&dw1, W1.size());
    cudaMalloc(&dw2, W2.size());
    cudaMalloc(&dy1, (size_t)M * N * sizeof(float));
    cudaMalloc(&dy2, (size_t)M * N * sizeof(float));
    cudaMemcpy(dx, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1, W1.data(), W1.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2, W2.data(), W2.size(), cudaMemcpyHostToDevice);

    ink::cuda_gguf::launch_gemv(ink::GgmlType::IQ1_S, dx, dw1, dy1, M, N, K, 0);
    ink::cuda_gguf::launch_gemv(ink::GgmlType::IQ2_XXS, dx, dw2, dy2, M, N, K, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> Y1((size_t)M * N), Y2((size_t)M * N);
    cudaMemcpy(Y1.data(), dy1, Y1.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(Y2.data(), dy2, Y2.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dx);
    cudaFree(dw1);
    cudaFree(dw2);
    cudaFree(dy1);
    cudaFree(dy2);

    std::vector<float> r1(K), r2(K);
    for (uint32_t n = 0; n < N; ++n) {
        dequant_iq1_s_block_ref(W1.data() + n * 50, r1.data());
        dequant_iq2_xxs_block_ref(W2.data() + n * 66, r2.data());
        for (uint32_t m = 0; m < M; ++m) {
            float ref1 = 0.0f, ref2 = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                ref1 += X[m * K + k] * r1[k];
                ref2 += X[m * K + k] * r2[k];
            }
            EXPECT_TRUE(std::abs(Y1[m * N + n] - ref1) < 1e-3f);
            EXPECT_TRUE(std::abs(Y2[m * N + n] - ref2) < 1e-3f);
        }
    }
}

static void test_cuda_moe_indexed_and_down_accum_iq1_s() {
    const uint32_t T = 2, E = 4, N = 6, K = 256, TOPK = 2;
    const uint32_t stride = N * 50;
    std::vector<float> X((size_t)T * K);
    std::vector<uint8_t> W((size_t)E * stride);
    std::vector<int32_t> topk_ids = {2, 0, 3, 1};
    std::vector<float> topk_w = {0.7f, 0.3f, 0.4f, 0.6f};
    std::vector<float> base_y((size_t)T * N, 1.25f);
    for (size_t i = 0; i < X.size(); ++i) X[i] = std::sin((float)(i + 1) * 0.05f);
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t n = 0; n < N; ++n) {
            uint8_t* b = W.data() + (size_t)e * stride + (size_t)n * 50;
            uint16_t d16 = f32_to_f16_bits(0.08f * (float)(e + 1));
            memcpy(b, &d16, 2);
            for (size_t i = 2; i < 50; ++i) b[i] = (uint8_t)((e * 67 + n * 19 + i * 13 + 5) & 0xFF);
        }
    }
    std::vector<float> X_per((size_t)T * TOPK * K);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t r = 0; r < TOPK; ++r) {
            memcpy(&X_per[(t * TOPK + r) * K], &X[t * K], K * sizeof(float));
        }
    }

    float *dx = nullptr, *dxp = nullptr, *dtw = nullptr, *dy_idx = nullptr, *dy_acc = nullptr;
    uint8_t* dw = nullptr;
    int32_t* dids = nullptr;
    cudaMalloc(&dx, X.size() * sizeof(float));
    cudaMalloc(&dxp, X_per.size() * sizeof(float));
    cudaMalloc(&dw, W.size());
    cudaMalloc(&dids, topk_ids.size() * sizeof(int32_t));
    cudaMalloc(&dtw, topk_w.size() * sizeof(float));
    cudaMalloc(&dy_idx, (size_t)T * TOPK * N * sizeof(float));
    cudaMalloc(&dy_acc, base_y.size() * sizeof(float));
    cudaMemcpy(dx, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dxp, X_per.data(), X_per.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dw, W.data(), W.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dids, topk_ids.data(), topk_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dtw, topk_w.data(), topk_w.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dy_acc, base_y.data(), base_y.size() * sizeof(float), cudaMemcpyHostToDevice);

    ink::cuda_gguf::launch_moe_indexed(ink::GgmlType::IQ1_S, dx, dw, dids, dy_idx, T, N, K, TOPK, stride, 0);
    ink::cuda_gguf::launch_moe_down_accum(ink::GgmlType::IQ1_S, dxp, dw, dids, dtw, dy_acc, T, N, K, TOPK, stride, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> Y_idx((size_t)T * TOPK * N), Y_acc((size_t)T * N);
    cudaMemcpy(Y_idx.data(), dy_idx, Y_idx.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(Y_acc.data(), dy_acc, Y_acc.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dx);
    cudaFree(dxp);
    cudaFree(dw);
    cudaFree(dids);
    cudaFree(dtw);
    cudaFree(dy_idx);
    cudaFree(dy_acc);

    std::vector<float> row(K);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t n = 0; n < N; ++n) {
            float ref_acc = 1.25f;
            for (uint32_t r = 0; r < TOPK; ++r) {
                int e = topk_ids[t * TOPK + r];
                dequant_iq1_s_block_ref(W.data() + (size_t)e * stride + (size_t)n * 50, row.data());
                float dot = 0.0f;
                for (uint32_t k = 0; k < K; ++k) dot += X[t * K + k] * row[k];
                EXPECT_TRUE(std::abs(Y_idx[(t * TOPK + r) * N + n] - dot) < 1e-3f);
                ref_acc += topk_w[t * TOPK + r] * dot;
            }
            EXPECT_TRUE(std::abs(Y_acc[t * N + n] - ref_acc) < 1e-3f);
        }
    }
}

static void test_cuda_mqa_sink_prefill_tc() {
    const uint32_t T = 96, start_pos = 32, H = 16, D = 512, swa = 64;
    const uint32_t kv_len = start_pos + T;
    const float scale = 1.0f / std::sqrt((float)D);
    std::vector<float> Q((size_t)T * H * D);
    std::vector<float> KV_f32((size_t)kv_len * D);
    std::vector<uint16_t> KV_f16((size_t)kv_len * D);
    std::vector<float> sinks(H);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = 0.05f * std::sin((float)i * 0.013f);
    for (size_t i = 0; i < KV_f32.size(); ++i) {
        float v = 0.05f * std::cos((float)i * 0.017f);
        __half hv = __float2half(v);
        KV_f16[i] = *reinterpret_cast<const uint16_t*>(&hv);
        KV_f32[i] = __half2float(hv);
    }
    for (uint32_t h = 0; h < H; ++h) sinks[h] = -0.3f + 0.05f * (float)h;

    float *dq = nullptr, *dsinks = nullptr, *dout = nullptr;
    uint16_t* dkv = nullptr;
    cudaMalloc(&dq, Q.size() * sizeof(float));
    cudaMalloc(&dkv, KV_f16.size() * sizeof(uint16_t));
    cudaMalloc(&dsinks, sinks.size() * sizeof(float));
    cudaMalloc(&dout, Q.size() * sizeof(float));
    cudaMemcpy(dq, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dkv, KV_f16.data(), KV_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dsinks, sinks.data(), sinks.size() * sizeof(float), cudaMemcpyHostToDevice);

    ink::cuda_gguf::launch_mqa_sink_attn(dq, dkv, dsinks, dout, T, start_pos, H, D, swa, scale, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> out(Q.size());
    cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dq);
    cudaFree(dkv);
    cudaFree(dsinks);
    cudaFree(dout);

    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; t += 17u) {
        uint32_t q_pos = start_pos + t;
        uint32_t win_start = (q_pos + 1u > swa) ? (q_pos + 1u - swa) : 0u;
        for (uint32_t h = 0; h < H; h += 5u) {
            const float* qp = Q.data() + ((size_t)t * H + h) * D;
            float m = sinks[h];
            float l = 1.0f;
            std::vector<float> acc(D, 0.0f);
            for (uint32_t kp = win_start; kp <= q_pos; ++kp) {
                const float* kvp = KV_f32.data() + (size_t)kp * D;
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) dot += qp[d] * kvp[d];
                float sc = dot * scale;
                float m_new = std::max(m, sc);
                float alpha = std::exp(m - m_new);
                float beta = std::exp(sc - m_new);
                l = l * alpha + beta;
                for (uint32_t d = 0; d < D; ++d) acc[d] = acc[d] * alpha + beta * kvp[d];
                m = m_new;
            }
            const float* gp = out.data() + ((size_t)t * H + h) * D;
            for (uint32_t d = 0; d < D; ++d) {
                EXPECT_TRUE(std::isfinite(gp[d]));
                float err = std::abs(gp[d] - acc[d] / l);
                if (err > max_err) max_err = err;
            }
        }
    }
    EXPECT_TRUE(max_err < 1e-3f);
}

static void verify_mqa_flash_prefill_case(uint32_t T, uint32_t start_pos, uint32_t H,
                                          uint32_t swa, uint32_t n_comp, uint32_t n_comp_sel) {
    const uint32_t D = 512u;
    const uint32_t kv_len = start_pos + T;
    const float scale = 1.0f / std::sqrt((float)D);

    std::vector<float> Q((size_t)T * H * D);
    std::vector<float> KV_f32((size_t)kv_len * D);
    std::vector<uint16_t> KV_f16((size_t)kv_len * D);
    std::vector<float> sinks(H);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = 0.05f * std::sin((float)(i + 1) * 0.011f);
    for (size_t i = 0; i < KV_f32.size(); ++i) {
        float v = 0.05f * std::cos((float)(i + 3) * 0.017f);
        __half hv = __float2half(v);
        KV_f16[i] = *reinterpret_cast<const uint16_t*>(&hv);
        KV_f32[i] = __half2float(hv);
    }
    for (uint32_t h = 0; h < H; ++h) sinks[h] = -0.4f + 0.04f * (float)h;

    std::vector<float> comp_kv;
    std::vector<uint16_t> comp_kv_f16;
    std::vector<int32_t> topk_sel;
    if (n_comp > 0u && n_comp_sel > 0u) {
        comp_kv.resize((size_t)n_comp * D);
        comp_kv_f16.resize((size_t)n_comp * D);
        for (size_t i = 0; i < comp_kv.size(); ++i) {
            float v = 0.05f * std::sin((float)(i + 5) * 0.019f);
            comp_kv_f16[i] = f32_to_f16_bits(v);
            comp_kv[i] = f16_bits_to_f32(comp_kv_f16[i]);
        }
        topk_sel.resize((size_t)T * n_comp_sel);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t j = 0; j < n_comp_sel; ++j) {
                if ((t + j) % 5u == 0u) {
                    topk_sel[(size_t)t * n_comp_sel + j] = -1;
                } else {
                    topk_sel[(size_t)t * n_comp_sel + j] = (int32_t)((t * 7u + j * 3u) % n_comp);
                }
            }
        }
    }

    float *dq = nullptr, *dsinks = nullptr, *dout = nullptr;
    uint16_t *dkv = nullptr, *dcomp = nullptr;
    int32_t* dtopk = nullptr;
    EXPECT_TRUE(cudaMalloc(&dq, Q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&dkv, KV_f16.size() * sizeof(uint16_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&dsinks, sinks.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&dout, Q.size() * sizeof(float)) == cudaSuccess);
    cudaMemcpy(dq, Q.data(), Q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dkv, KV_f16.data(), KV_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(dsinks, sinks.data(), sinks.size() * sizeof(float), cudaMemcpyHostToDevice);
    if (n_comp > 0u && n_comp_sel > 0u) {
        EXPECT_TRUE(cudaMalloc(&dcomp, comp_kv_f16.size() * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&dtopk, topk_sel.size() * sizeof(int32_t)) == cudaSuccess);
        cudaMemcpy(dcomp, comp_kv_f16.data(), comp_kv_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dtopk, topk_sel.data(), topk_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    }

    ink::cuda_gguf::launch_mqa_flash_mma_prefill(
        dq, dkv, dcomp, dtopk, dsinks, dout, T, start_pos, H, swa, n_comp_sel, scale, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> out(Q.size());
    cudaMemcpy(out.data(), dout, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(dq);
    cudaFree(dkv);
    cudaFree(dsinks);
    cudaFree(dout);
    if (dcomp) cudaFree(dcomp);
    if (dtopk) cudaFree(dtopk);

    std::vector<uint32_t> check_ts;
    if (T <= 16u) {
        for (uint32_t t = 0; t < T; ++t) check_ts.push_back(t);
    } else {
        for (uint32_t t = 0; t < 4u; ++t) check_ts.push_back(t);
        for (uint32_t t = 15u; t + 4u < T; t += 37u) check_ts.push_back(t);
        for (uint32_t t = T - 4u; t < T; ++t) check_ts.push_back(t);
    }

    float max_err = 0.0f;
    for (uint32_t t : check_ts) {
        uint32_t q_pos = start_pos + t;
        uint32_t win_start = (swa > 0u && q_pos + 1u > swa) ? (q_pos + 1u - swa) : 0u;
        for (uint32_t h = 0; h < H; ++h) {
            if (H > 8u && h > 0u && h != 7u && h != 8u && h != 15u && h != H - 1u) continue;
            const float* qp = Q.data() + ((size_t)t * H + h) * D;
            float m = sinks[h];
            float l = 1.0f;
            std::vector<float> acc(D, 0.0f);
            if (n_comp > 0u && n_comp_sel > 0u) {
                for (uint32_t j = 0; j < n_comp_sel; ++j) {
                    int32_t ci = topk_sel[(size_t)t * n_comp_sel + j];
                    if (ci < 0) continue;
                    const float* kvp = comp_kv.data() + (size_t)(uint32_t)ci * D;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < D; ++d) dot += qp[d] * kvp[d];
                    float sc = dot * scale;
                    float m_new = std::max(m, sc);
                    float alpha = std::exp(m - m_new);
                    float beta = std::exp(sc - m_new);
                    l = l * alpha + beta;
                    for (uint32_t d = 0; d < D; ++d) acc[d] = acc[d] * alpha + beta * kvp[d];
                    m = m_new;
                }
            }
            for (uint32_t kp = win_start; kp <= q_pos; ++kp) {
                const float* kvp = KV_f32.data() + (size_t)kp * D;
                float dot = 0.0f;
                for (uint32_t d = 0; d < D; ++d) dot += qp[d] * kvp[d];
                float sc = dot * scale;
                float m_new = std::max(m, sc);
                float alpha = std::exp(m - m_new);
                float beta = std::exp(sc - m_new);
                l = l * alpha + beta;
                for (uint32_t d = 0; d < D; ++d) acc[d] = acc[d] * alpha + beta * kvp[d];
                m = m_new;
            }
            const float* gp = out.data() + ((size_t)t * H + h) * D;
            for (uint32_t d = 0; d < D; ++d) {
                EXPECT_TRUE(std::isfinite(gp[d]));
                float err = std::abs(gp[d] - acc[d] / l);
                if (err > max_err) max_err = err;
            }
        }
    }
    EXPECT_TRUE(max_err < 1e-3f);
}

static void test_cuda_mqa_flash_prefill_multitoken_parity() {
    const uint32_t ts[] = {1u, 7u, 16u, 64u, 257u};
    const uint32_t pos0s[] = {0u, 512u};
    for (uint32_t pos0 : pos0s) {
        for (uint32_t T : ts) {
            verify_mqa_flash_prefill_case(T, pos0, 20u, 0u, 0u, 0u);
            verify_mqa_flash_prefill_case(T, pos0, 16u, 64u, 0u, 0u);
        }
    }
    verify_mqa_flash_prefill_case(7u, 512u, 20u, 64u, 40u, 20u);
    verify_mqa_flash_prefill_case(64u, 512u, 32u, 128u, 64u, 32u);
}

static uint16_t host_f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static void test_cuda_bf16_conversions() {
    const size_t sizes[] = {1u, 7u, 8u, 15u, 257u, 4096u, 14339u};
    for (size_t n : sizes) {
        std::vector<float> h_src(n);
        std::vector<uint16_t> h_ref_bf16(n);
        std::vector<float> h_ref_f32(n);
        for (size_t i = 0; i < n; ++i) {
            float v = std::sin((float)i * 0.137f) * 3.7f + ((i & 7u) == 0u ? -0.5f : 0.25f);
            h_src[i] = v;
            h_ref_bf16[i] = host_f32_to_bf16_rn(v);
            h_ref_f32[i] = host_bf16_to_f32(h_ref_bf16[i]);
        }
        float *d_src = nullptr, *d_dst_f32 = nullptr;
        uint16_t* d_bf16 = nullptr;
        EXPECT_TRUE(cudaMalloc(&d_src, (n + 4u) * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_bf16, (n + 4u) * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_dst_f32, (n + 4u) * sizeof(float)) == cudaSuccess);

        for (size_t off : {size_t(0), size_t(1)}) {
            EXPECT_TRUE(cudaMemcpy(d_src + off, h_src.data(), n * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            ink::cuda_gguf::launch_f32_to_bf16(d_src + off, d_bf16 + off, n, 0);
            ink::cuda_gguf::launch_bf16_to_f32(d_bf16 + off, d_dst_f32 + off, n, 0);
            EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<uint16_t> h_got_bf16(n);
            std::vector<float> h_got_f32(n);
            EXPECT_TRUE(cudaMemcpy(h_got_bf16.data(), d_bf16 + off, n * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(h_got_f32.data(), d_dst_f32 + off, n * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (size_t i = 0; i < n; ++i) {
                EXPECT_TRUE(h_got_bf16[i] == h_ref_bf16[i]);
                EXPECT_TRUE(std::fabs(h_got_f32[i] - h_ref_f32[i]) == 0.0f);
            }
        }
        cudaFree(d_src);
        cudaFree(d_bf16);
        cudaFree(d_dst_f32);
    }
}

static void test_cuda_rmsnorm_inv_parity() {
    const float eps = 1e-6f;
    const uint32_t Ts[] = {1u, 9u, 33u};
    const uint32_t Ds[] = {64u, 1024u, 1027u, 4096u, 7168u, 28672u};
    for (uint32_t T : Ts) {
        for (uint32_t D : Ds) {
            std::vector<float> h_x((size_t)T * D);
            std::vector<uint16_t> h_xb((size_t)T * D);
            std::vector<float> ref_f32(T), ref_bf16(T);
            for (uint32_t t = 0; t < T; ++t) {
                double ss_f = 0.0, ss_b = 0.0;
                for (uint32_t d = 0; d < D; ++d) {
                    float v = std::cos((float)(t * 31u + d) * 0.019f) * 1.25f;
                    uint16_t b = host_f32_to_bf16_rn(v);
                    float vb = host_bf16_to_f32(b);
                    h_x[(size_t)t * D + d] = v;
                    h_xb[(size_t)t * D + d] = b;
                    ss_f += (double)v * (double)v;
                    ss_b += (double)vb * (double)vb;
                }
                ref_f32[t] = (float)(1.0 / std::sqrt(ss_f / (double)D + (double)eps));
                ref_bf16[t] = (float)(1.0 / std::sqrt(ss_b / (double)D + (double)eps));
            }
            float *d_x = nullptr, *d_inv = nullptr;
            uint16_t* d_xb = nullptr;
            EXPECT_TRUE(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_xb, h_xb.size() * sizeof(uint16_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_inv, T * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_xb, h_xb.data(), h_xb.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

            ink::cuda_gguf::launch_rmsnorm_inv(d_x, d_inv, T, D, eps, 0);
            EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
            std::vector<float> got(T);
            EXPECT_TRUE(cudaMemcpy(got.data(), d_inv, T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (uint32_t t = 0; t < T; ++t) {
                EXPECT_TRUE(std::fabs(got[t] - ref_f32[t]) < 1e-4f);
            }

            ink::cuda_gguf::launch_rmsnorm_inv(d_xb, d_inv, T, D, eps, 0);
            EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(got.data(), d_inv, T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (uint32_t t = 0; t < T; ++t) {
                EXPECT_TRUE(std::fabs(got[t] - ref_bf16[t]) < 1e-4f);
            }

            cudaFree(d_x);
            cudaFree(d_xb);
            cudaFree(d_inv);
        }
    }
}

static void test_cuda_hc_pre_post_parity() {
    struct Case { uint32_t T; uint32_t D; uint32_t hc; };
    const Case cases[] = {
        {1u, 64u, 4u},
        {7u, 512u, 4u},
        {17u, 7168u, 4u},
        {5u, 130u, 4u},
        {5u, 128u, 2u},
    };
    for (const auto& c : cases) {
        size_t s_elems = (size_t)c.T * c.hc * c.D;
        size_t h_elems = (size_t)c.T * c.D;
        std::vector<float> h_streams(s_elems), h_sub(h_elems);
        std::vector<uint16_t> h_streams_b(s_elems);
        std::vector<float> h_pre((size_t)c.T * c.hc), h_post((size_t)c.T * c.hc), h_comb((size_t)c.T * c.hc * c.hc);
        for (size_t i = 0; i < s_elems; ++i) {
            float v = std::sin((float)i * 0.031f) * 0.9f;
            h_streams[i] = v;
            h_streams_b[i] = host_f32_to_bf16_rn(v);
        }
        for (size_t i = 0; i < h_elems; ++i) h_sub[i] = std::cos((float)i * 0.023f) * 0.7f;
        for (size_t i = 0; i < h_pre.size(); ++i) h_pre[i] = 0.25f + 0.1f * std::sin((float)i);
        for (size_t i = 0; i < h_post.size(); ++i) h_post[i] = 0.3f + 0.1f * std::cos((float)i);
        for (size_t i = 0; i < h_comb.size(); ++i) h_comb[i] = 0.2f + 0.05f * std::sin((float)i * 0.7f);

        std::vector<float> ref_pre_f(h_elems, 0.0f), ref_pre_b(h_elems, 0.0f);
        std::vector<float> ref_post_f(s_elems, 0.0f);
        std::vector<uint16_t> ref_post_b(s_elems, 0u);
        for (uint32_t t = 0; t < c.T; ++t) {
            for (uint32_t d = 0; d < c.D; ++d) {
                float af = 0.0f, ab = 0.0f;
                for (uint32_t s = 0; s < c.hc; ++s) {
                    float w = h_pre[(size_t)t * c.hc + s];
                    size_t idx = ((size_t)t * c.hc + s) * c.D + d;
                    af += w * h_streams[idx];
                    ab += w * host_bf16_to_f32(h_streams_b[idx]);
                }
                ref_pre_f[(size_t)t * c.D + d] = af;
                ref_pre_b[(size_t)t * c.D + d] = ab;

                float sv = h_sub[(size_t)t * c.D + d];
                for (uint32_t s = 0; s < c.hc; ++s) {
                    float pf = h_post[(size_t)t * c.hc + s] * sv;
                    float pb = pf;
                    for (uint32_t r = 0; r < c.hc; ++r) {
                        float cw = h_comb[((size_t)t * c.hc + r) * c.hc + s];
                        size_t ridx = ((size_t)t * c.hc + r) * c.D + d;
                        pf += cw * h_streams[ridx];
                        pb += cw * host_bf16_to_f32(h_streams_b[ridx]);
                    }
                    size_t oidx = ((size_t)t * c.hc + s) * c.D + d;
                    ref_post_f[oidx] = pf;
                    ref_post_b[oidx] = host_f32_to_bf16_rn(pb);
                }
            }
        }

        float *d_streams = nullptr, *d_sub = nullptr, *d_pre = nullptr, *d_post = nullptr, *d_comb = nullptr;
        float *d_out_h = nullptr, *d_out_s = nullptr;
        uint16_t *d_streams_b = nullptr, *d_out_sb = nullptr;
        EXPECT_TRUE(cudaMalloc(&d_streams, s_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_streams_b, s_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_sub, h_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_pre, h_pre.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_post, h_post.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_comb, h_comb.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out_h, h_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out_s, s_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out_sb, s_elems * sizeof(uint16_t)) == cudaSuccess);

        EXPECT_TRUE(cudaMemcpy(d_streams, h_streams.data(), s_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_streams_b, h_streams_b.data(), s_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_sub, h_sub.data(), h_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_pre, h_pre.data(), h_pre.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_post, h_post.data(), h_post.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_comb, h_comb.data(), h_comb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        ink::cuda_gguf::launch_hc_pre(d_streams, d_pre, d_out_h, c.T, c.D, c.hc, 0);
        ink::cuda_gguf::launch_hc_post(d_sub, d_streams, d_post, d_comb, d_out_s, c.T, c.D, c.hc, 0);
        EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<float> got_pre(h_elems), got_post(s_elems);
        EXPECT_TRUE(cudaMemcpy(got_pre.data(), d_out_h, h_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(got_post.data(), d_out_s, s_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (size_t i = 0; i < h_elems; ++i) EXPECT_TRUE(std::fabs(got_pre[i] - ref_pre_f[i]) < 1e-5f);
        for (size_t i = 0; i < s_elems; ++i) EXPECT_TRUE(std::fabs(got_post[i] - ref_post_f[i]) < 1e-5f);

        ink::cuda_gguf::launch_hc_pre(d_streams_b, d_pre, d_out_h, c.T, c.D, c.hc, 0);
        ink::cuda_gguf::launch_hc_post(d_sub, d_streams_b, d_post, d_comb, d_out_sb, c.T, c.D, c.hc, 0);
        EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<uint16_t> got_post_b(s_elems);
        EXPECT_TRUE(cudaMemcpy(got_pre.data(), d_out_h, h_elems * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(got_post_b.data(), d_out_sb, s_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        for (size_t i = 0; i < h_elems; ++i) EXPECT_TRUE(std::fabs(got_pre[i] - ref_pre_b[i]) < 1e-5f);
        for (size_t i = 0; i < s_elems; ++i) {
            float g = host_bf16_to_f32(got_post_b[i]);
            float r = host_bf16_to_f32(ref_post_b[i]);
            EXPECT_TRUE(std::fabs(g - r) < 1e-3f);
        }

        cudaFree(d_streams); cudaFree(d_streams_b); cudaFree(d_sub);
        cudaFree(d_pre); cudaFree(d_post); cudaFree(d_comb);
        cudaFree(d_out_h); cudaFree(d_out_s); cudaFree(d_out_sb);
    }
}

static void test_cuda_hc_post_rmsnorm_inv_bf16_parity() {
    struct Case { uint32_t T, D, hc; };
    const Case cases[] = {
        {1u, 7168u, 4u},
        {7u, 7168u, 4u},
        {64u, 7168u, 4u},
        {257u, 7168u, 4u},
        {5u, 515u, 4u},
        {3u, 128u, 2u},
    };
    const float eps = 1e-6f;
    for (const auto& c : cases) {
        size_t s_elems = (size_t)c.T * c.hc * c.D;
        size_t h_elems = (size_t)c.T * c.D;
        std::vector<uint16_t> h_streams_b(s_elems);
        std::vector<float> h_sub(h_elems);
        std::vector<float> h_post((size_t)c.T * c.hc);
        std::vector<float> h_comb((size_t)c.T * c.hc * c.hc);
        for (size_t i = 0; i < s_elems; ++i) {
            float v = 0.08f * (float)((int)(i % 31u) - 15);
            h_streams_b[i] = host_f32_to_bf16_rn(v);
        }
        for (size_t i = 0; i < h_elems; ++i) h_sub[i] = 0.05f * (float)((int)(i % 23u) - 11);
        for (size_t i = 0; i < h_post.size(); ++i) h_post[i] = 0.1f * (float)((int)(i % 9u) - 4);
        for (size_t i = 0; i < h_comb.size(); ++i) h_comb[i] = 0.07f * (float)((int)(i % 13u) - 6);

        float *d_sub = nullptr, *d_post = nullptr, *d_comb = nullptr;
        float *d_inv_ref = nullptr, *d_inv_fused = nullptr;
        uint16_t *d_streams_b = nullptr, *d_out_ref = nullptr, *d_out_fused = nullptr;
        EXPECT_TRUE(cudaMalloc(&d_streams_b, s_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_sub, h_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_post, h_post.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_comb, h_comb.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out_ref, s_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out_fused, s_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_inv_ref, c.T * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_inv_fused, c.T * sizeof(float)) == cudaSuccess);

        EXPECT_TRUE(cudaMemcpy(d_streams_b, h_streams_b.data(), s_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_sub, h_sub.data(), h_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_post, h_post.data(), h_post.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_comb, h_comb.data(), h_comb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        ink::cuda_gguf::launch_hc_post(d_sub, d_streams_b, d_post, d_comb, d_out_ref, c.T, c.D, c.hc, 0);
        ink::cuda_gguf::launch_rmsnorm_inv(d_out_ref, d_inv_ref, c.T, c.hc * c.D, eps, 0);

        ink::cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
            d_sub, d_streams_b, d_post, d_comb, d_out_fused, d_inv_fused, c.T, c.D, c.hc, eps, 0);
        EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<uint16_t> out_ref(s_elems), out_fused(s_elems);
        std::vector<float> inv_ref(c.T), inv_fused(c.T);
        EXPECT_TRUE(cudaMemcpy(out_ref.data(), d_out_ref, s_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(out_fused.data(), d_out_fused, s_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(inv_ref.data(), d_inv_ref, c.T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(inv_fused.data(), d_inv_fused, c.T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

        for (size_t i = 0; i < s_elems; ++i) {
            EXPECT_TRUE(out_fused[i] == out_ref[i]);
        }
        float max_inv_err = 0.0f;
        for (uint32_t t = 0; t < c.T; ++t) {
            max_inv_err = std::max(max_inv_err, std::fabs(inv_fused[t] - inv_ref[t]));
        }
        EXPECT_TRUE(max_inv_err < 1e-3f);

        cudaFree(d_streams_b); cudaFree(d_sub); cudaFree(d_post); cudaFree(d_comb);
        cudaFree(d_out_ref); cudaFree(d_out_fused); cudaFree(d_inv_ref); cudaFree(d_inv_fused);
    }
}

static void test_cuda_hc_post_bf16_sub_parity() {
    struct Case { uint32_t T; uint32_t D; uint32_t hc; };
    const Case cases[] = {
        {1u, 256u, 4u},
        {32u, 256u, 4u},
        {65u, 5120u, 4u},
        {3u, 128u, 2u},
    };
    const float eps = 1e-6f;
    for (const auto& c : cases) {
        size_t s_elems = (size_t)c.T * c.hc * c.D;
        size_t h_elems = (size_t)c.T * c.D;
        std::vector<uint16_t> h_streams_b(s_elems);
        std::vector<uint16_t> h_sub_bf16(h_elems);
        std::vector<float> h_sub_f32(h_elems);
        std::vector<float> h_post((size_t)c.T * c.hc);
        std::vector<float> h_comb((size_t)c.T * c.hc * c.hc);
        for (size_t i = 0; i < s_elems; ++i) {
            float v = 0.08f * (float)((int)(i % 31u) - 15);
            h_streams_b[i] = host_f32_to_bf16_rn(v);
        }
        for (size_t i = 0; i < h_elems; ++i) {
            float v = 0.05f * (float)((int)(i % 23u) - 11);
            h_sub_bf16[i] = host_f32_to_bf16_rn(v);
            uint32_t bits = (uint32_t)h_sub_bf16[i] << 16;
            memcpy(&h_sub_f32[i], &bits, sizeof(float));
        }
        for (size_t i = 0; i < h_post.size(); ++i) h_post[i] = 0.1f * (float)((int)(i % 9u) - 4);
        for (size_t i = 0; i < h_comb.size(); ++i) h_comb[i] = 0.07f * (float)((int)(i % 13u) - 6);

        float *d_sub_f32 = nullptr, *d_post = nullptr, *d_comb = nullptr;
        float *d_inv_ref = nullptr, *d_inv_bf16 = nullptr;
        uint16_t *d_sub_bf16 = nullptr, *d_streams_b = nullptr;
        uint16_t *d_out_ref = nullptr, *d_out_bf16 = nullptr;
        uint16_t *d_post_ref = nullptr, *d_post_bf16 = nullptr;
        EXPECT_TRUE(cudaMalloc(&d_streams_b, s_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_sub_f32, h_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_sub_bf16, h_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_post, h_post.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_comb, h_comb.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out_ref, s_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out_bf16, s_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_post_ref, s_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_post_bf16, s_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_inv_ref, c.T * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_inv_bf16, c.T * sizeof(float)) == cudaSuccess);

        EXPECT_TRUE(cudaMemcpy(d_streams_b, h_streams_b.data(), s_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_sub_f32, h_sub_f32.data(), h_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_sub_bf16, h_sub_bf16.data(), h_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_post, h_post.data(), h_post.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_comb, h_comb.data(), h_comb.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        ink::cuda_gguf::launch_hc_post(d_sub_f32, d_streams_b, d_post, d_comb, d_post_ref, c.T, c.D, c.hc, 0);
        ink::cuda_gguf::launch_hc_post(d_sub_bf16, d_streams_b, d_post, d_comb, d_post_bf16, c.T, c.D, c.hc, 0);
        ink::cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
            d_sub_f32, d_streams_b, d_post, d_comb, d_out_ref, d_inv_ref, c.T, c.D, c.hc, eps, 0);
        ink::cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(
            d_sub_bf16, d_streams_b, d_post, d_comb, d_out_bf16, d_inv_bf16, c.T, c.D, c.hc, eps, 0);
        EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<uint16_t> out_ref(s_elems), out_bf16(s_elems), post_ref(s_elems), post_bf16(s_elems);
        std::vector<float> inv_ref(c.T), inv_bf16(c.T);
        EXPECT_TRUE(cudaMemcpy(out_ref.data(), d_out_ref, s_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(out_bf16.data(), d_out_bf16, s_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(post_ref.data(), d_post_ref, s_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(post_bf16.data(), d_post_bf16, s_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(inv_ref.data(), d_inv_ref, c.T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(inv_bf16.data(), d_inv_bf16, c.T * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

        for (size_t i = 0; i < s_elems; ++i) {
            EXPECT_TRUE(post_bf16[i] == post_ref[i]);
            EXPECT_TRUE(out_bf16[i] == out_ref[i]);
        }
        for (uint32_t t = 0; t < c.T; ++t) {
            EXPECT_TRUE(std::fabs(inv_bf16[t] - inv_ref[t]) < 1e-6f);
        }

        cudaFree(d_streams_b); cudaFree(d_sub_f32); cudaFree(d_sub_bf16); cudaFree(d_post); cudaFree(d_comb);
        cudaFree(d_out_ref); cudaFree(d_out_bf16); cudaFree(d_post_ref); cudaFree(d_post_bf16);
        cudaFree(d_inv_ref); cudaFree(d_inv_bf16);
    }
}

static void test_cuda_indexer_score_topk_prefill_mma() {
    struct Case {
        uint32_t T;
        uint32_t start_pos;
        uint32_t n_idx_head;
        uint32_t ratio;
        uint32_t sliding_window;
        uint32_t top_k;
    };
    const Case cases[] = {
        {32u,  0u,   64u, 1u, 16u, 8u},
        {32u,  256u, 64u, 1u, 64u, 16u},
        {64u,  0u,   48u, 1u, 16u, 12u},
        {64u,  256u, 64u, 4u, 64u, 16u},
        {130u, 0u,   64u, 1u, 32u, 16u},
        {130u, 256u, 48u, 1u, 64u, 24u},
        {512u, 0u,   64u, 1u, 64u, 32u},
        {512u, 256u, 64u, 1u, 64u, 32u},
    };
    const uint32_t idx_dim = 128u;
    for (const auto& c : cases) {
        uint32_t n_comp = (c.start_pos + c.T) / c.ratio;
        uint32_t max_comp = n_comp + 16u;
        float iw_scale = 1.0f / std::sqrt((float)(idx_dim * c.n_idx_head));

        std::vector<float> h_q((size_t)c.T * c.n_idx_head * idx_dim);
        std::vector<float> h_k((size_t)n_comp * idx_dim);
        std::vector<uint16_t> h_k_f16((size_t)n_comp * idx_dim);
        std::vector<float> h_w((size_t)c.T * c.n_idx_head);
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = std::sin((float)(i + 1u) * 0.0173f) * 0.45f;
        }
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = std::cos((float)(i + 3u) * 0.0211f) * 0.45f;
            h_k_f16[i] = ink::ds_fp32_to_fp16_rn(h_k[i]);
        }
        for (size_t i = 0; i < h_w.size(); ++i) {
            h_w[i] = 0.25f + 0.75f * std::sin((float)(i + 5u) * 0.137f);
        }

        float *d_q = nullptr, *d_w = nullptr, *d_sc = nullptr;
        uint16_t* d_k = nullptr;
        int32_t* d_topk = nullptr;
        EXPECT_TRUE(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_k, h_k_f16.size() * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_w, h_w.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_sc, (size_t)c.T * max_comp * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_topk, (size_t)c.T * c.top_k * sizeof(int32_t)) == cudaSuccess);

        EXPECT_TRUE(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_k, h_k_f16.data(), h_k_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        ink::cuda_gguf::launch_indexer_score_topk(
            d_q, d_k, d_w, d_sc, d_topk,
            c.T, c.start_pos, n_comp, max_comp,
            c.n_idx_head, idx_dim, c.ratio, c.sliding_window, c.top_k, iw_scale, 0);
        EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<int32_t> got_topk((size_t)c.T * c.top_k);
        EXPECT_TRUE(cudaMemcpy(got_topk.data(), d_topk, got_topk.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

        std::vector<uint32_t> check_ts = {0u, 1u, c.T / 3u, c.T / 2u, c.T - 1u};
        for (uint32_t t : check_ts) {
            if (t >= c.T) continue;
            uint32_t q_pos = c.start_pos + t;
            uint32_t n_elig = std::min((q_pos + 1u) / c.ratio, n_comp);
            const int32_t* got = got_topk.data() + (size_t)t * c.top_k;

            if (n_elig <= c.top_k) {
                for (uint32_t k = 0; k < c.top_k; ++k) {
                    int32_t exp_i = (k < n_elig) ? (int32_t)k : -1;
                    EXPECT_TRUE(got[k] == exp_i);
                }
                continue;
            }

            std::vector<float> ref_sc(n_elig, 0.0f);
            const float* qp = h_q.data() + (size_t)t * c.n_idx_head * idx_dim;
            const float* wp = h_w.data() + (size_t)t * c.n_idx_head;
            for (uint32_t ci = 0; ci < n_elig; ++ci) {
                const float* kp = h_k.data() + (size_t)ci * idx_dim;
                float tot = 0.0f;
                for (uint32_t h = 0; h < c.n_idx_head; ++h) {
                    const float* qh = qp + (size_t)h * idx_dim;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < idx_dim; ++d) dot += qh[d] * kp[d];
                    if (dot > 0.0f) tot += (wp[h] * iw_scale) * dot;
                }
                ref_sc[ci] = tot;
            }
            std::vector<int32_t> order(n_elig);
            for (uint32_t ci = 0; ci < n_elig; ++ci) order[ci] = (int32_t)ci;
            std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                return ref_sc[a] > ref_sc[b];
            });

            std::vector<uint8_t> seen(n_elig, 0u);
            for (uint32_t k = 0; k < c.top_k; ++k) {
                int32_t gi = got[k];
                EXPECT_TRUE(gi >= 0 && (uint32_t)gi < n_elig);
                EXPECT_TRUE(!seen[(size_t)gi]);
                seen[(size_t)gi] = 1u;
                float err = std::fabs(ref_sc[(size_t)gi] - ref_sc[(size_t)order[k]]);
                EXPECT_TRUE(err < 1e-2f);
            }
        }

        cudaFree(d_q); cudaFree(d_k); cudaFree(d_w); cudaFree(d_sc); cudaFree(d_topk);
    }
}

static void test_cuda_router_top_p_pruning() {
    const uint32_t T = 4u;
    const uint32_t E = 384u;
    const uint32_t top_k = 6u;
    const float route_scale = 2.5f;

    std::vector<float> h_logits(T * E, -10.0f);
    std::vector<float> h_bias(E, 0.0f);
    // Token 0: 3 dominant experts -> should keep exactly 3 under top_p=0.85, min_k=3
    h_logits[0 * E + 10] = 8.0f;
    h_logits[0 * E + 20] = 7.0f;
    h_logits[0 * E + 30] = 6.0f;
    h_logits[0 * E + 40] = -1.0f;
    h_logits[0 * E + 50] = -2.0f;
    h_logits[0 * E + 60] = -3.0f;
    // Token 1: 6 nearly equal high-logit experts (all > bias[5]=5) -> must keep all 6 (5/6 = 0.833 < 0.85)
    for (uint32_t j = 0; j < 6u; ++j) h_logits[1 * E + 100 + j] = 36.0f - 0.05f * (float)j;
    // Token 2: bias promotes a lower-p expert ahead of higher-p expert -> sort must keep highest-p first
    h_logits[2 * E + 5] = 0.5f; h_bias[5] = 5.0f;
    h_logits[2 * E + 6] = 9.0f;
    h_logits[2 * E + 7] = 8.0f;
    h_logits[2 * E + 8] = 7.0f;
    h_logits[2 * E + 9] = -2.0f;
    h_logits[2 * E + 11] = -3.0f;
    // Token 3: single super-dominant expert -> min_k=3 enforces keeping at least 3 (top3 > 95% mass)
    h_logits[3 * E + 200] = 50.0f;
    h_logits[3 * E + 201] = 1.0f;
    h_logits[3 * E + 202] = 0.5f;
    h_logits[3 * E + 203] = -2.0f;
    h_logits[3 * E + 204] = -3.0f;
    h_logits[3 * E + 205] = -4.0f;

    float *d_logits = nullptr, *d_bias = nullptr, *d_w = nullptr;
    int32_t *d_ids = nullptr;
    EXPECT_TRUE(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_bias, h_bias.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_ids, T * top_k * sizeof(int32_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_w, T * top_k * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    // 1. Default OFF (top_p = 1.0): all 6 kept, sum == route_scale
    ink::cuda_gguf::launch_router_sqrtsoftplus_topk(d_logits, d_bias, d_ids, d_w, T, E, top_k, 1u, route_scale, 0, 1.0f, 0u);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<int32_t> ids_exact(T * top_k);
    std::vector<float> w_exact(T * top_k);
    EXPECT_TRUE(cudaMemcpy(ids_exact.data(), d_ids, ids_exact.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(w_exact.data(), d_w, w_exact.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (uint32_t t = 0; t < T; ++t) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            EXPECT_TRUE(ids_exact[t * top_k + k] >= 0);
            sum += w_exact[t * top_k + k];
        }
        EXPECT_TRUE(std::fabs(sum - route_scale) < 1e-4f);
    }

    // 2. Pruned (top_p = 0.85, min_k = 3)
    ink::cuda_gguf::launch_router_sqrtsoftplus_topk(d_logits, d_bias, d_ids, d_w, T, E, top_k, 1u, route_scale, 0, 0.85f, 3u);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<int32_t> ids_pruned(T * top_k);
    std::vector<float> w_pruned(T * top_k);
    EXPECT_TRUE(cudaMemcpy(ids_pruned.data(), d_ids, ids_pruned.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(w_pruned.data(), d_w, w_pruned.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (uint32_t t = 0; t < T; ++t) {
        uint32_t kept = 0u;
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t id = ids_pruned[t * top_k + k];
            float w = w_pruned[t * top_k + k];
            if (id >= 0) {
                ++kept;
                sum += w;
            } else {
                EXPECT_TRUE(id == -1 && w == 0.0f);
            }
        }
        EXPECT_TRUE(kept >= 3u && kept <= top_k);
        EXPECT_TRUE(std::fabs(sum - route_scale) < 1e-4f);
    }
    // Token 0 & Token 3 must prune down to exactly 3 experts
    EXPECT_TRUE(ids_pruned[0 * top_k + 3] == -1);
    EXPECT_TRUE(ids_pruned[3 * top_k + 3] == -1);
    // Token 1 (6 nearly equal) must keep 6 (5/6 = 0.833 < 0.85)
    EXPECT_TRUE(ids_pruned[1 * top_k + 5] >= 0);
    // Token 2 must keep {6, 7, 8} (highest p) ahead of bias-boosted expert 5
    EXPECT_TRUE(ids_pruned[2 * top_k + 0] == 6);
    EXPECT_TRUE(ids_pruned[2 * top_k + 1] == 7);
    EXPECT_TRUE(ids_pruned[2 * top_k + 2] == 8);

    cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_w);
}

static void test_cuda_kv_norm_rope_write_and_splitkv_mqa_parity() {
    const uint32_t T = 4u, H = 32u, D = 512u, max_seq = 640u, max_comp = 64u, ratio = 4u;
    const uint32_t start_pos = 520u, swa = 512u, n_comp_sel = 24u;
    const uint32_t n_nope = 448u, n_rot = 64u;
    const float freq_base = 10000.0f, eps = 1e-6f, scale = 1.0f / std::sqrt((float)D);

    std::vector<float> h_kv_in(T * D), h_norm_w(D), h_q(T * H * D), h_sinks(H);
    for (size_t i = 0; i < h_kv_in.size(); ++i) h_kv_in[i] = 0.2f * std::sin((float)i * 0.031f);
    for (size_t i = 0; i < D; ++i) h_norm_w[i] = 0.8f + 0.3f * std::cos((float)i * 0.017f);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = 0.1f * std::sin((float)i * 0.013f);
    for (uint32_t h = 0; h < H; ++h) h_sinks[h] = -0.3f + 0.02f * (float)h;

    std::vector<uint16_t> h_kv_cache(max_seq * D), h_comp_kv(max_comp * D);
    for (size_t i = 0; i < h_kv_cache.size(); ++i) h_kv_cache[i] = f32_to_f16_bits(0.06f * std::cos((float)i * 0.011f));
    for (size_t i = 0; i < h_comp_kv.size(); ++i) h_comp_kv[i] = f32_to_f16_bits(0.05f * std::sin((float)i * 0.019f));
    std::vector<int32_t> h_topk(T * n_comp_sel);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t j = 0; j < n_comp_sel; ++j) {
            h_topk[t * n_comp_sel + j] = ((t + j) % 5u == 0u) ? -1 : (int32_t)((t * 5u + j * 3u) % max_comp);
        }
    }
    int32_t h_pos_slot[2] = {(int32_t)start_pos, 0};

    float *d_kv_in = nullptr, *d_norm_w = nullptr, *d_kv_norm = nullptr;
    float *d_q_ref = nullptr, *d_q_fused = nullptr, *d_sinks = nullptr, *d_out_ref = nullptr, *d_out_fused = nullptr;
    uint16_t *d_kv_ref = nullptr, *d_kv_fused = nullptr, *d_comp = nullptr;
    int32_t *d_pos_slot = nullptr, *d_topk = nullptr;
    EXPECT_TRUE(cudaMalloc(&d_kv_in, h_kv_in.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_norm_w, D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv_norm, T * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv_ref, h_kv_cache.size() * sizeof(uint16_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv_fused, h_kv_cache.size() * sizeof(uint16_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_comp, h_comp_kv.size() * sizeof(uint16_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_q_ref, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_q_fused, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_sinks, H * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_out_ref, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_out_fused, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_pos_slot, 2 * sizeof(int32_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_topk, h_topk.size() * sizeof(int32_t)) == cudaSuccess);

    cudaMemcpy(d_kv_in, h_kv_in.data(), h_kv_in.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_norm_w, h_norm_w.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv_ref, h_kv_cache.data(), h_kv_cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv_fused, h_kv_cache.data(), h_kv_cache.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_comp, h_comp_kv.data(), h_comp_kv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q_ref, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q_fused, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sinks, h_sinks.data(), H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos_slot, h_pos_slot, 2 * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // 1) KV norm + rope + write_f16 parity
    ink::cuda_gguf::launch_rmsnorm(d_kv_in, d_norm_w, d_kv_norm, T, D, eps, 0);
    ink::cuda_gguf::launch_rope_partial_dpos(d_kv_norm, d_pos_slot, T, 1u, 1u, D, n_nope, n_rot, 0u, freq_base, 0);
    ink::cuda_gguf::launch_kv_write_f16_dpos(d_kv_norm, d_kv_ref, d_pos_slot, T, max_seq, D, 0);

    ink::cuda_gguf::launch_kv_norm_rope_write_f16_dpos(
        d_kv_in, d_norm_w, d_kv_fused, d_pos_slot, T, max_seq, D, n_nope, n_rot, freq_base, eps, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<uint16_t> out_kv_ref(h_kv_cache.size()), out_kv_fused(h_kv_cache.size());
    cudaMemcpy(out_kv_ref.data(), d_kv_ref, out_kv_ref.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_kv_fused.data(), d_kv_fused, out_kv_fused.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
    float max_kv_err = 0.0f;
    for (size_t i = 0; i < out_kv_ref.size(); ++i) {
        max_kv_err = std::max(max_kv_err, std::fabs(f16_bits_to_f32(out_kv_ref[i]) - f16_bits_to_f32(out_kv_fused[i])));
    }
    EXPECT_TRUE(max_kv_err < 2e-3f);

    // 2) Split-KV MQA with fused Q/O RoPE parity vs unfused RoPE + non-split MQA
    ink::cuda_gguf::launch_rope_partial_dpos(d_q_ref, d_pos_slot, T, 1u, H, D, n_nope, n_rot, 0u, freq_base, 0);
    ink::cuda_gguf::launch_mqa_sink_comp_attn(d_q_ref, d_kv_ref, d_comp, d_topk, d_sinks, d_out_ref,
                                              T, start_pos, H, D, swa, n_comp_sel, scale, 0);
    ink::cuda_gguf::launch_rope_partial_dpos(d_out_ref, d_pos_slot, T, 1u, H, D, n_nope, n_rot, 1u, freq_base, 0);

    float *d_split_out = nullptr, *d_split_ml = nullptr;
    EXPECT_TRUE(cudaMalloc(&d_split_out, 8u * T * H * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_split_ml, 8u * T * H * 2u * sizeof(float)) == cudaSuccess);
    ink::cuda_gguf::launch_mqa_sink_attn_dpos(
        d_q_fused, d_kv_fused, d_comp, d_topk, d_sinks, d_out_fused, d_pos_slot,
        T, max_seq, max_comp, ratio, H, D, swa, n_comp_sel, scale, 0, n_rot, freq_base,
        d_split_out, d_split_ml);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    cudaFree(d_split_out); cudaFree(d_split_ml);

    std::vector<float> o_ref(h_q.size()), o_fused(h_q.size());
    cudaMemcpy(o_ref.data(), d_out_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(o_fused.data(), d_out_fused, o_fused.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_o_err = 0.0f;
    for (size_t i = 0; i < o_ref.size(); ++i) {
        max_o_err = std::max(max_o_err, std::fabs(o_ref[i] - o_fused[i]));
    }
    EXPECT_TRUE(max_o_err < 5e-4f);

    cudaFree(d_kv_in); cudaFree(d_norm_w); cudaFree(d_kv_norm);
    cudaFree(d_kv_ref); cudaFree(d_kv_fused); cudaFree(d_comp);
    cudaFree(d_q_ref); cudaFree(d_q_fused); cudaFree(d_sinks);
    cudaFree(d_out_ref); cudaFree(d_out_fused); cudaFree(d_pos_slot); cudaFree(d_topk);
}

static void test_cuda_hc_post_rmsnorm_inv_hc_fn_bf16_parity() {
    const uint32_t T = 37u, D = 256u, hc = 4u, fn_rows = 24u;
    const float eps = 1e-6f;
    std::vector<float> h_sub_f32((size_t)T * D);
    std::vector<uint16_t> h_sub_bf16((size_t)T * D);
    std::vector<uint16_t> h_res((size_t)T * hc * D);
    std::vector<float> h_post((size_t)T * hc);
    std::vector<float> h_comb((size_t)T * hc * hc);
    std::vector<uint16_t> h_fn((size_t)fn_rows * hc * D);

    auto f2b = [](float f) -> uint16_t {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return (uint16_t)(u >> 16);
    };
    for (size_t i = 0; i < h_sub_f32.size(); ++i) {
        h_sub_f32[i] = std::sin((float)(i + 1u) * 0.031f) * 0.5f;
        h_sub_bf16[i] = f2b(h_sub_f32[i]);
    }
    for (size_t i = 0; i < h_res.size(); ++i) h_res[i] = f2b(std::cos((float)(i + 3u) * 0.019f) * 0.4f);
    for (size_t i = 0; i < h_post.size(); ++i) h_post[i] = 0.2f + 0.1f * std::sin((float)(i + 1u));
    for (size_t i = 0; i < h_comb.size(); ++i) h_comb[i] = 0.25f + 0.05f * std::cos((float)(i + 2u));
    for (size_t i = 0; i < h_fn.size(); ++i) h_fn[i] = f2b(std::sin((float)(i + 7u) * 0.013f) * 0.15f);

    float *d_sub_f32, *d_post, *d_comb, *d_inv_ref, *d_inv_fus, *d_raw_ref, *d_raw_fus;
    uint16_t *d_sub_bf16, *d_res, *d_fn, *d_sb_ref, *d_sb_fus;
    cudaMalloc(&d_sub_f32, h_sub_f32.size() * sizeof(float));
    cudaMalloc(&d_sub_bf16, h_sub_bf16.size() * sizeof(uint16_t));
    cudaMalloc(&d_res, h_res.size() * sizeof(uint16_t));
    cudaMalloc(&d_post, h_post.size() * sizeof(float));
    cudaMalloc(&d_comb, h_comb.size() * sizeof(float));
    cudaMalloc(&d_fn, h_fn.size() * sizeof(uint16_t));
    cudaMalloc(&d_sb_ref, h_res.size() * sizeof(uint16_t));
    cudaMalloc(&d_sb_fus, h_res.size() * sizeof(uint16_t));
    cudaMalloc(&d_inv_ref, T * sizeof(float));
    cudaMalloc(&d_inv_fus, T * sizeof(float));
    cudaMalloc(&d_raw_ref, (size_t)T * fn_rows * sizeof(float));
    cudaMalloc(&d_raw_fus, (size_t)T * fn_rows * sizeof(float));

    cudaMemcpy(d_sub_f32, h_sub_f32.data(), h_sub_f32.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sub_bf16, h_sub_bf16.data(), h_sub_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_res, h_res.data(), h_res.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_post, h_post.data(), h_post.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_comb, h_comb.data(), h_comb.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

    // Test both BF16 and F32 sub overloads
    for (int mode = 0; mode < 2; ++mode) {
        if (mode == 0) {
            ink::cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(d_sub_bf16, d_res, d_post, d_comb, d_sb_ref, d_inv_ref, T, D, hc, eps, nullptr);
            ink::cuda_gguf::launch_gemv_xbf16(ink::GgmlType::BF16, d_sb_ref, reinterpret_cast<const uint8_t*>(d_fn), d_raw_ref, T, fn_rows, hc * D, nullptr);
            ink::cuda_gguf::launch_hc_post_rmsnorm_inv_hc_fn_bf16(d_sub_bf16, d_res, d_post, d_comb, d_fn, d_sb_fus, d_inv_fus, d_raw_fus, T, D, eps, nullptr);
        } else {
            ink::cuda_gguf::launch_hc_post_rmsnorm_inv_bf16(d_sub_f32, d_res, d_post, d_comb, d_sb_ref, d_inv_ref, T, D, hc, eps, nullptr);
            ink::cuda_gguf::launch_gemv_xbf16(ink::GgmlType::BF16, d_sb_ref, reinterpret_cast<const uint8_t*>(d_fn), d_raw_ref, T, fn_rows, hc * D, nullptr);
            ink::cuda_gguf::launch_hc_post_rmsnorm_inv_hc_fn_bf16(d_sub_f32, d_res, d_post, d_comb, d_fn, d_sb_fus, d_inv_fus, d_raw_fus, T, D, eps, nullptr);
        }
        cudaDeviceSynchronize();
        std::vector<uint16_t> sb_r(h_res.size()), sb_f(h_res.size());
        std::vector<float> inv_r(T), inv_f(T), raw_r((size_t)T * fn_rows), raw_f((size_t)T * fn_rows);
        cudaMemcpy(sb_r.data(), d_sb_ref, sb_r.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(sb_f.data(), d_sb_fus, sb_f.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(inv_r.data(), d_inv_ref, T * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(inv_f.data(), d_inv_fus, T * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(raw_r.data(), d_raw_ref, raw_r.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(raw_f.data(), d_raw_fus, raw_f.size() * sizeof(float), cudaMemcpyDeviceToHost);

        for (size_t i = 0; i < sb_r.size(); ++i) EXPECT_TRUE(sb_r[i] == sb_f[i]);
        for (uint32_t t = 0; t < T; ++t) EXPECT_TRUE(std::fabs(inv_r[t] - inv_f[t]) < 1e-5f);
        float max_raw_err = 0.0f;
        for (size_t i = 0; i < raw_r.size(); ++i) max_raw_err = std::max(max_raw_err, std::fabs(raw_r[i] - raw_f[i]));
        EXPECT_TRUE(max_raw_err < 1e-3f);
    }

    cudaFree(d_sub_f32); cudaFree(d_sub_bf16); cudaFree(d_res); cudaFree(d_post); cudaFree(d_comb);
    cudaFree(d_fn); cudaFree(d_sb_ref); cudaFree(d_sb_fus); cudaFree(d_inv_ref); cudaFree(d_inv_fus);
    cudaFree(d_raw_ref); cudaFree(d_raw_fus);
}

static void test_cuda_mqa_flash_prefill_wo_a_hadamard_parity() {
    const uint32_t T = 35u;
    const uint32_t n_heads = 32u;
    const uint32_t head_dim = 512u;
    const uint32_t swa = 64u;
    const uint32_t n_rot = 64u;
    const float freq_base = 10000.0f;
    const float scale = 1.0f / std::sqrt((float)head_dim);

    std::mt19937 rng(20261210u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<float> h_q((size_t)T * n_heads * head_dim);
    std::vector<uint16_t> h_kv((size_t)T * head_dim);
    std::vector<float> h_sinks(n_heads);
    std::vector<uint16_t> h_suh((size_t)n_heads * head_dim);
    for (auto& v : h_q) v = dist(rng);
    for (auto& v : h_kv) v = __half_as_ushort(__float2half(dist(rng)));
    for (auto& v : h_sinks) v = dist(rng);
    for (auto& v : h_suh) v = __half_as_ushort(__float2half((rng() & 1u) ? 1.0f : -1.0f));

    float *d_q = nullptr, *d_sinks = nullptr, *d_out_ref = nullptr;
    uint16_t *d_kv = nullptr, *d_suh = nullptr, *d_xh_fus = nullptr;
    EXPECT_TRUE(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv, h_kv.size() * sizeof(uint16_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_suh, h_suh.size() * sizeof(uint16_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_out_ref, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_xh_fus, h_q.size() * sizeof(uint16_t)) == cudaSuccess);

    EXPECT_TRUE(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(d_kv, h_kv.data(), h_kv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(d_suh, h_suh.data(), h_suh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    ink::cuda_gguf::launch_mqa_sink_attn(d_q, d_kv, d_sinks, d_out_ref, T, 0u, n_heads, head_dim, swa, scale, 0, n_rot, freq_base);
    ink::cuda_gguf::launch_mqa_sink_attn(d_q, d_kv, d_sinks, d_out_ref, T, 0u, n_heads, head_dim, swa, scale, 0, n_rot, freq_base, d_suh, d_xh_fus);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> h_ref(h_q.size());
    std::vector<uint16_t> h_fus(h_q.size());
    EXPECT_TRUE(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(h_fus.data(), d_xh_fus, h_fus.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    const float inv_s128 = 1.0f / std::sqrt(128.0f);
    float max_err = 0.0f;
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < n_heads; ++h) {
            size_t base = ((size_t)t * n_heads + h) * head_dim;
            for (uint32_t blk = 0; blk < 4u; ++blk) {
                float buf[128];
                for (uint32_t i = 0; i < 128u; ++i) {
                    float s = __half2float(__ushort_as_half(h_suh[(size_t)h * head_dim + blk * 128u + i]));
                    buf[i] = h_ref[base + blk * 128u + i] * s;
                }
                for (uint32_t len = 1u; len < 128u; len <<= 1) {
                    for (uint32_t i = 0; i < 128u; i += (len << 1)) {
                        for (uint32_t j = 0; j < len; ++j) {
                            float a = buf[i + j], b = buf[i + j + len];
                            buf[i + j] = a + b;
                            buf[i + j + len] = a - b;
                        }
                    }
                }
                for (uint32_t i = 0; i < 128u; ++i) {
                    float expected = buf[i] * inv_s128;
                    float got = __half2float(__ushort_as_half(h_fus[base + blk * 128u + i]));
                    max_err = std::max(max_err, std::fabs(expected - got));
                }
            }
        }
    }
    EXPECT_TRUE(max_err < 2e-3f);
    cudaFree(d_q); cudaFree(d_kv); cudaFree(d_sinks); cudaFree(d_suh); cudaFree(d_out_ref); cudaFree(d_xh_fus);
}

static void test_cuda_fp8_kv_and_verify_chain_parity() {
    const uint32_t T = 4u, H = 16u, D = 512u, max_seq = 96u, swa = 64u, n_rot = 64u, n_nope = 448u;
    const uint32_t start_pos = 72u;
    const float freq_base = 10000.0f, eps = 1e-6f, scale = 1.0f / std::sqrt((float)D);
    std::vector<float> h_kv_in((size_t)T * D), h_norm_w(D), h_q((size_t)T * H * D), h_sinks(H);
    std::vector<float> h_kv_hist((size_t)max_seq * D);
    for (size_t i = 0; i < h_kv_in.size(); ++i) h_kv_in[i] = std::sin((float)(i + 1u) * 0.037f) * 0.8f;
    for (size_t i = 0; i < h_norm_w.size(); ++i) h_norm_w[i] = 0.8f + 0.3f * std::cos((float)i * 0.07f);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = std::cos((float)(i + 3u) * 0.023f) * 0.5f;
    for (size_t i = 0; i < h_sinks.size(); ++i) h_sinks[i] = -1.5f + 0.1f * (float)i;
    for (size_t i = 0; i < h_kv_hist.size(); ++i) h_kv_hist[i] = std::sin((float)(i + 5u) * 0.019f) * 0.7f;

    float *d_kv_in = nullptr, *d_norm_w = nullptr, *d_kv_hist = nullptr, *d_q = nullptr, *d_sinks = nullptr;
    float *d_out_f16 = nullptr, *d_out_fp8 = nullptr, *d_kv_scales = nullptr, *d_split_out = nullptr, *d_split_ml = nullptr;
    uint16_t* d_kv_f16 = nullptr;
    uint8_t* d_kv_fp8 = nullptr;
    int32_t* d_pos_slot = nullptr;
    EXPECT_TRUE(cudaMalloc(&d_kv_in, h_kv_in.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_norm_w, D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv_hist, h_kv_hist.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_sinks, H * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_out_f16, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_out_fp8, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv_f16, (size_t)max_seq * D * sizeof(uint16_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv_fp8, (size_t)max_seq * D * sizeof(uint8_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv_scales, (size_t)max_seq * 8u * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_split_out, 8u * T * H * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_split_ml, 8u * T * H * 2u * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_pos_slot, 2u * sizeof(int32_t)) == cudaSuccess);

    int32_t h_ps[2] = {(int32_t)start_pos, 0};
    cudaMemcpy(d_kv_in, h_kv_in.data(), h_kv_in.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_norm_w, h_norm_w.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv_hist, h_kv_hist.data(), h_kv_hist.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sinks, h_sinks.data(), H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos_slot, h_ps, 2u * sizeof(int32_t), cudaMemcpyHostToDevice);

    ink::cuda_gguf::launch_kv_write_f16(d_kv_hist, d_kv_f16, start_pos, 0u, D, 0);
    ink::cuda_gguf::launch_kv_write_fp8(d_kv_hist, d_kv_fp8, d_kv_scales, start_pos, 0u, D, 0);
    ink::cuda_gguf::launch_kv_norm_rope_write_f16_dpos(d_kv_in, d_norm_w, d_kv_f16, d_pos_slot, T, max_seq, D, n_nope, n_rot, freq_base, eps, 0);
    ink::cuda_gguf::launch_kv_norm_rope_write_fp8_dpos(d_kv_in, d_norm_w, d_kv_fp8, d_kv_scales, d_pos_slot, T, max_seq, D, n_nope, n_rot, freq_base, eps, 0);

    ink::cuda_gguf::launch_mqa_sink_attn_dpos(d_q, d_kv_f16, nullptr, nullptr, d_sinks, d_out_f16, d_pos_slot,
                                              T, max_seq, 0u, 0u, H, D, swa, 0u, scale, 0, n_rot, freq_base, d_split_out, d_split_ml);
    ink::cuda_gguf::launch_mqa_sink_attn_dpos_fp8(d_q, d_kv_fp8, d_kv_scales, nullptr, nullptr, nullptr, d_sinks, d_out_fp8, d_pos_slot,
                                                  T, max_seq, 0u, 0u, H, D, swa, 0u, scale, 0, n_rot, freq_base, d_split_out, d_split_ml);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> o_f16(h_q.size()), o_fp8(h_q.size());
    cudaMemcpy(o_f16.data(), d_out_f16, o_f16.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(o_fp8.data(), d_out_fp8, o_fp8.size() * sizeof(float), cudaMemcpyDeviceToHost);
    float max_err = 0.0f;
    for (size_t i = 0; i < o_f16.size(); ++i) max_err = std::max(max_err, std::fabs(o_f16[i] - o_fp8[i]));
    EXPECT_TRUE(max_err < 3.5e-2f);

    // Verify accept + prepare draft + embed_bf16_to_f32
    int32_t h_vin[5] = {10, 20, 30, 40, 50};
    int32_t h_vout[5] = {20, 30, 99, 40, 50}; // acc = 2, emitted = 3, next_anchor = 99
    int32_t *d_vin = nullptr, *d_vout = nullptr, *d_emit = nullptr, *d_mk = nullptr, *d_et = nullptr;
    cudaMalloc(&d_vin, 5 * sizeof(int32_t));
    cudaMalloc(&d_vout, 5 * sizeof(int32_t));
    cudaMalloc(&d_emit, 4 * sizeof(int32_t));
    cudaMalloc(&d_mk, 8 * sizeof(int32_t));
    cudaMalloc(&d_et, 8 * sizeof(int32_t));
    cudaMemcpy(d_vin, h_vin, 5 * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vout, h_vout, 5 * sizeof(int32_t), cudaMemcpyHostToDevice);
    ink::cuda_gguf::launch_verify_accept_prepare_draft(d_vin, d_vout, d_emit, d_pos_slot, d_mk, d_et, 4u, 100, 2, 4u, 777, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    int32_t got_emit = 0, got_ps[2] = {}, got_mk0 = 0, got_et[4] = {};
    cudaMemcpy(&got_emit, d_emit, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_ps, d_pos_slot, 2 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&got_mk0, d_mk, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_et, d_et, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    EXPECT_TRUE(got_emit == 3);
    EXPECT_TRUE(got_ps[0] == 103 && got_ps[1] == 2);
    EXPECT_TRUE(got_mk0 == 99);
    EXPECT_TRUE(got_et[0] == 99 && got_et[1] == 777 && got_et[2] == 777 && got_et[3] == 777);

    cudaFree(d_vin); cudaFree(d_vout); cudaFree(d_emit); cudaFree(d_mk); cudaFree(d_et);
    cudaFree(d_kv_in); cudaFree(d_norm_w); cudaFree(d_kv_hist); cudaFree(d_q); cudaFree(d_sinks);
    cudaFree(d_out_f16); cudaFree(d_out_fp8); cudaFree(d_kv_f16); cudaFree(d_kv_fp8); cudaFree(d_kv_scales);
    cudaFree(d_split_out); cudaFree(d_split_ml); cudaFree(d_pos_slot);
}

static void test_cuda_gemv_xbf16_hc_mixes_parity() {
    const uint32_t K = 1024u; // 4 * 256 (multiple of 8)
    const uint32_t N = 24u;
    const uint32_t hc = 4u;
    const uint32_t sinkhorn_iters = 20u;
    const float hc_eps = 1e-6f;
    const uint32_t Ts[] = {1u, 4u, 8u};

    std::vector<uint16_t> h_W((size_t)N * K);
    for (size_t i = 0; i < h_W.size(); ++i) {
        float v = 0.05f * std::sin((float)(i + 1u) * 0.0137f);
        h_W[i] = host_f32_to_bf16_rn(v);
    }
    std::vector<float> h_scale = {0.12f, 0.15f, 0.09f};
    std::vector<float> h_base(N);
    for (uint32_t i = 0; i < N; ++i) h_base[i] = 0.04f * (float)((int)i - 12);

    uint16_t* d_W = nullptr;
    float *d_scale = nullptr, *d_base = nullptr;
    EXPECT_TRUE(cudaMalloc(&d_W, h_W.size() * sizeof(uint16_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_scale, 3u * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_base, N * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(d_scale, h_scale.data(), 3u * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    EXPECT_TRUE(cudaMemcpy(d_base, h_base.data(), N * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

    for (uint32_t T : Ts) {
        std::vector<uint16_t> h_X((size_t)T * K);
        std::vector<float> h_inv(T);
        for (size_t i = 0; i < h_X.size(); ++i) {
            float v = 0.25f * std::cos((float)(i + 7u) * 0.0193f);
            h_X[i] = host_f32_to_bf16_rn(v);
        }
        for (uint32_t t = 0; t < T; ++t) h_inv[t] = 0.8f + 0.1f * (float)t;

        uint16_t* d_X = nullptr;
        float *d_inv = nullptr, *d_raw = nullptr;
        float *d_pre_ref = nullptr, *d_post_ref = nullptr, *d_comb_ref = nullptr;
        float *d_pre_fus = nullptr, *d_post_fus = nullptr, *d_comb_fus = nullptr;
        EXPECT_TRUE(cudaMalloc(&d_X, h_X.size() * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_inv, T * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_raw, (size_t)T * N * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_pre_ref, (size_t)T * hc * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_post_ref, (size_t)T * hc * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_comb_ref, (size_t)T * hc * hc * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_pre_fus, (size_t)T * hc * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_post_fus, (size_t)T * hc * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_comb_fus, (size_t)T * hc * hc * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_inv, h_inv.data(), T * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        // Reference: separate gemv_xbf16 + hc_mixes
        ink::cuda_gguf::launch_gemv_xbf16(ink::GgmlType::BF16, d_X, reinterpret_cast<const uint8_t*>(d_W), d_raw, T, N, K, 0);
        ink::cuda_gguf::launch_hc_mixes(d_raw, d_scale, d_base, d_pre_ref, d_post_ref, d_comb_ref,
                                        T, hc, sinkhorn_iters, hc_eps, 0, d_inv);
        // Fused 1-kernel hc_fn + hc_mixes (run twice to verify ticket self-reset!)
        for (int rep = 0; rep < 2; ++rep) {
            ink::cuda_gguf::launch_gemv_xbf16_hc_mixes(d_X, reinterpret_cast<const uint8_t*>(d_W), d_scale, d_base, d_inv,
                                                       d_pre_fus, d_post_fus, d_comb_fus,
                                                       T, K, sinkhorn_iters, hc_eps, 0);
        }
        EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<float> pre_ref(T * hc), pre_fus(T * hc);
        std::vector<float> post_ref(T * hc), post_fus(T * hc);
        std::vector<float> comb_ref(T * hc * hc), comb_fus(T * hc * hc);
        cudaMemcpy(pre_ref.data(), d_pre_ref, pre_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(pre_fus.data(), d_pre_fus, pre_fus.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(post_ref.data(), d_post_ref, post_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(post_fus.data(), d_post_fus, post_fus.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(comb_ref.data(), d_comb_ref, comb_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(comb_fus.data(), d_comb_fus, comb_fus.size() * sizeof(float), cudaMemcpyDeviceToHost);

        for (size_t i = 0; i < pre_ref.size(); ++i) {
            EXPECT_TRUE(std::fabs(pre_fus[i] - pre_ref[i]) < 1e-4f);
            EXPECT_TRUE(std::fabs(post_fus[i] - post_ref[i]) < 1e-4f);
        }
        for (size_t i = 0; i < comb_ref.size(); ++i) {
            EXPECT_TRUE(std::fabs(comb_fus[i] - comb_ref[i]) < 1e-4f);
        }

        cudaFree(d_X); cudaFree(d_inv); cudaFree(d_raw);
        cudaFree(d_pre_ref); cudaFree(d_post_ref); cudaFree(d_comb_ref);
        cudaFree(d_pre_fus); cudaFree(d_post_fus); cudaFree(d_comb_fus);
    }
    cudaFree(d_W); cudaFree(d_scale); cudaFree(d_base);
}

static void test_cuda_tree_mask_mqa_parity() {
    const uint32_t max_seq = 256u;
    const uint32_t anchor_pos = 64u;
    const uint32_t T = 5u; // [anchor, main1, main2, sib1, sib2]
    const uint32_t H = 32u;
    const uint32_t D = 512u;
    const uint32_t n_rot = 64u;
    const uint32_t n_nope = D - n_rot;
    const uint32_t swa = 128u;
    const float freq_base = 10000.0f;
    const float eps = 1e-6f;
    const float scale = 1.0f / std::sqrt((float)D);

    std::vector<float> h_hist((size_t)anchor_pos * D);
    std::vector<float> h_kv_tree((size_t)T * D);
    std::vector<float> h_q_tree((size_t)T * H * D);
    std::vector<float> h_norm_w(D);
    std::vector<float> h_sinks(H);
    for (size_t i = 0; i < h_hist.size(); ++i) h_hist[i] = 0.25f * std::sin((float)(i + 1u) * 0.013f);
    for (size_t i = 0; i < h_kv_tree.size(); ++i) h_kv_tree[i] = 0.35f * std::cos((float)(i + 5u) * 0.017f);
    for (size_t i = 0; i < h_q_tree.size(); ++i) h_q_tree[i] = 0.2f * std::sin((float)(i + 9u) * 0.011f);
    for (uint32_t d = 0; d < D; ++d) h_norm_w[d] = 0.8f + 0.001f * (float)d;
    for (uint32_t h = 0; h < H; ++h) h_sinks[h] = -0.3f + 0.02f * (float)h;

    // Independent sibling branch: [anchor, sib1, sib2]
    std::vector<float> h_kv_sib(3u * D);
    std::vector<float> h_q_sib(3u * H * D);
    std::memcpy(h_kv_sib.data(), h_kv_tree.data(), D * sizeof(float));
    std::memcpy(h_kv_sib.data() + D, h_kv_tree.data() + 3u * D, 2u * D * sizeof(float));
    std::memcpy(h_q_sib.data(), h_q_tree.data(), H * D * sizeof(float));
    std::memcpy(h_q_sib.data() + H * D, h_q_tree.data() + 3u * H * D, 2u * H * D * sizeof(float));

    int32_t h_ps[2] = {(int32_t)anchor_pos, 0};
    int32_t h_tpos[5] = {(int32_t)anchor_pos, (int32_t)anchor_pos + 1, (int32_t)anchor_pos + 2,
                         (int32_t)anchor_pos + 1, (int32_t)anchor_pos + 2};
    uint8_t h_tmask[5] = {0x01u, 0x03u, 0x07u, 0x09u, 0x19u};

    float *d_hist = nullptr, *d_kv_tree = nullptr, *d_kv_sib = nullptr, *d_norm_w = nullptr, *d_sinks = nullptr;
    float *d_q_tree = nullptr, *d_q_sib = nullptr, *d_out_tree = nullptr, *d_out_main = nullptr, *d_out_sib = nullptr;
    float *d_sc_tree = nullptr, *d_sc_ref = nullptr, *d_split_o = nullptr, *d_split_ml = nullptr;
    uint8_t *d_kv_fp8_tree = nullptr, *d_kv_fp8_ref = nullptr, *d_tmask = nullptr;
    int32_t *d_ps = nullptr, *d_tpos = nullptr;

    cudaMalloc(&d_hist, h_hist.size() * sizeof(float));
    cudaMalloc(&d_kv_tree, h_kv_tree.size() * sizeof(float));
    cudaMalloc(&d_kv_sib, h_kv_sib.size() * sizeof(float));
    cudaMalloc(&d_norm_w, D * sizeof(float));
    cudaMalloc(&d_sinks, H * sizeof(float));
    cudaMalloc(&d_q_tree, h_q_tree.size() * sizeof(float));
    cudaMalloc(&d_q_sib, h_q_sib.size() * sizeof(float));
    cudaMalloc(&d_out_tree, h_q_tree.size() * sizeof(float));
    cudaMalloc(&d_out_main, 3u * H * D * sizeof(float));
    cudaMalloc(&d_out_sib, 3u * H * D * sizeof(float));
    cudaMalloc(&d_kv_fp8_tree, (size_t)max_seq * D);
    cudaMalloc(&d_kv_fp8_ref, (size_t)max_seq * D);
    cudaMalloc(&d_sc_tree, (size_t)max_seq * 8u * sizeof(float));
    cudaMalloc(&d_sc_ref, (size_t)max_seq * 8u * sizeof(float));
    cudaMalloc(&d_split_o, 8u * T * H * D * sizeof(float));
    cudaMalloc(&d_split_ml, 8u * T * H * 2u * sizeof(float));
    cudaMalloc(&d_ps, 2u * sizeof(int32_t));
    cudaMalloc(&d_tpos, T * sizeof(int32_t));
    cudaMalloc(&d_tmask, T * sizeof(uint8_t));

    cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv_tree, h_kv_tree.data(), h_kv_tree.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_kv_sib, h_kv_sib.data(), h_kv_sib.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_norm_w, h_norm_w.data(), D * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sinks, h_sinks.data(), H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q_tree, h_q_tree.data(), h_q_tree.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q_sib, h_q_sib.data(), h_q_sib.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps, h_ps, 2u * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tpos, h_tpos, T * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tmask, h_tmask, T * sizeof(uint8_t), cudaMemcpyHostToDevice);

    // 1. Run tree-masked 5-row verify
    ink::cuda_gguf::launch_kv_write_fp8(d_hist, d_kv_fp8_tree, d_sc_tree, anchor_pos, 0u, D, 0);
    ink::cuda_gguf::launch_kv_norm_rope_write_fp8_dpos(d_kv_tree, d_norm_w, d_kv_fp8_tree, d_sc_tree, d_ps,
                                                       T, max_seq, D, n_nope, n_rot, freq_base, eps, 0, d_tpos);
    ink::cuda_gguf::launch_mqa_sink_attn_dpos_fp8(d_q_tree, d_kv_fp8_tree, d_sc_tree, nullptr, nullptr, nullptr,
                                                  d_sinks, d_out_tree, d_ps, T, max_seq, 0u, 0u, H, D, swa, 0u, scale, 0,
                                                  n_rot, freq_base, d_split_o, d_split_ml, d_tpos, d_tmask);

    // 2. Reference main branch [anchor, main1, main2]
    ink::cuda_gguf::launch_kv_write_fp8(d_hist, d_kv_fp8_ref, d_sc_ref, anchor_pos, 0u, D, 0);
    ink::cuda_gguf::launch_kv_norm_rope_write_fp8_dpos(d_kv_tree, d_norm_w, d_kv_fp8_ref, d_sc_ref, d_ps,
                                                       3u, max_seq, D, n_nope, n_rot, freq_base, eps, 0);
    ink::cuda_gguf::launch_mqa_sink_attn_dpos_fp8(d_q_tree, d_kv_fp8_ref, d_sc_ref, nullptr, nullptr, nullptr,
                                                  d_sinks, d_out_main, d_ps, 3u, max_seq, 0u, 0u, H, D, swa, 0u, scale, 0,
                                                  n_rot, freq_base, d_split_o, d_split_ml);

    // 3. Reference sibling branch [anchor, sib1, sib2]
    ink::cuda_gguf::launch_kv_write_fp8(d_hist, d_kv_fp8_ref, d_sc_ref, anchor_pos, 0u, D, 0);
    ink::cuda_gguf::launch_kv_norm_rope_write_fp8_dpos(d_kv_sib, d_norm_w, d_kv_fp8_ref, d_sc_ref, d_ps,
                                                       3u, max_seq, D, n_nope, n_rot, freq_base, eps, 0);
    ink::cuda_gguf::launch_mqa_sink_attn_dpos_fp8(d_q_sib, d_kv_fp8_ref, d_sc_ref, nullptr, nullptr, nullptr,
                                                  d_sinks, d_out_sib, d_ps, 3u, max_seq, 0u, 0u, H, D, swa, 0u, scale, 0,
                                                  n_rot, freq_base, d_split_o, d_split_ml);

    // 4. Compact winning sibling rows [anchor+3, anchor+4] -> [anchor+1, anchor+2] and verify exact KV parity
    ink::cuda_gguf::launch_compact_kv_fp8(d_kv_fp8_tree, d_sc_tree, nullptr, nullptr, 0u, max_seq, anchor_pos, 3u, 2u, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> o_tree(T * H * D), o_main(3u * H * D), o_sib(3u * H * D);
    cudaMemcpy(o_tree.data(), d_out_tree, o_tree.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(o_main.data(), d_out_main, o_main.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(o_sib.data(), d_out_sib, o_sib.size() * sizeof(float), cudaMemcpyDeviceToHost);

    float max_main = 0.0f, max_sib = 0.0f;
    for (size_t i = 0; i < 3u * H * D; ++i) max_main = std::max(max_main, std::fabs(o_tree[i] - o_main[i]));
    for (size_t i = 0; i < 2u * H * D; ++i) max_sib = std::max(max_sib, std::fabs(o_tree[3u * H * D + i] - o_sib[H * D + i]));
    EXPECT_TRUE(max_main < 1e-3f);
    EXPECT_TRUE(max_sib < 1e-3f);

    std::vector<uint8_t> kv_c(3u * D), kv_r(3u * D);
    std::vector<float> sc_c(3u * 8u), sc_r(3u * 8u);
    cudaMemcpy(kv_c.data(), d_kv_fp8_tree + (size_t)anchor_pos * D, 3u * D, cudaMemcpyDeviceToHost);
    cudaMemcpy(kv_r.data(), d_kv_fp8_ref + (size_t)anchor_pos * D, 3u * D, cudaMemcpyDeviceToHost);
    cudaMemcpy(sc_c.data(), d_sc_tree + (size_t)anchor_pos * 8u, 3u * 8u * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(sc_r.data(), d_sc_ref + (size_t)anchor_pos * 8u, 3u * 8u * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < kv_c.size(); ++i) EXPECT_TRUE(kv_c[i] == kv_r[i]);
    for (size_t i = 0; i < sc_c.size(); ++i) EXPECT_TRUE(sc_c[i] == sc_r[i]);

    cudaFree(d_hist); cudaFree(d_kv_tree); cudaFree(d_kv_sib); cudaFree(d_norm_w); cudaFree(d_sinks);
    cudaFree(d_q_tree); cudaFree(d_q_sib); cudaFree(d_out_tree); cudaFree(d_out_main); cudaFree(d_out_sib);
    cudaFree(d_kv_fp8_tree); cudaFree(d_kv_fp8_ref); cudaFree(d_sc_tree); cudaFree(d_sc_ref);
    cudaFree(d_split_o); cudaFree(d_split_ml); cudaFree(d_ps); cudaFree(d_tpos); cudaFree(d_tmask);
}

static void test_cuda_tree_comp_kv_and_indexer() {
    const uint32_t D = 512u, H = 32u, n_rot = 64u, n_nope = 448u;
    const uint32_t idx_dim = 128u, n_idx_head = 8u;
    const uint32_t max_seq = 128u;
    const float freq_base = 10000.0f, eps = 1e-6f, scale = 1.0f / std::sqrt((float)D);
    const float iw_scale = 1.0f / std::sqrt((float)(idx_dim * n_idx_head));
    const uint32_t T = 6u;
    // Tree: row 0=anchor, rows 1..2=main (k_main=2), rows 3..4=sib0 (depth 0), row 5=sib1 (depth 1)
    const int32_t rel_pos[6] = {0, 1, 2, 1, 2, 2};
    const uint8_t tree_mask[6] = {0x01u, 0x03u, 0x07u, 0x09u, 0x19u, 0x23u};
    const int32_t tree_parent[6] = {-1, 0, 1, 0, 3, 1};
    const int32_t k_main = 2;

    for (uint32_t ratio : {1u, 2u}) {
        for (uint32_t anchor_pos : {20u, 21u}) {
            for (uint32_t top_k : {64u, 8u}) {
                const uint32_t max_comp = max_seq / ratio + 16u;
                std::vector<float> h_raw_kv(max_seq * D, 0.0f), h_raw_sc(max_seq * D, 0.0f);
                std::vector<float> h_norm_w(D), h_sinks(H), h_q(T * H * D);
                std::vector<float> h_idx_q(T * n_idx_head * idx_dim), h_idx_w(T * n_idx_head);
                std::vector<float> h_kv_in(T * D);

                for (size_t i = 0; i < D; ++i) h_norm_w[i] = 0.85f + 0.25f * std::cos((float)i * 0.023f);
                for (uint32_t h = 0; h < H; ++h) h_sinks[h] = -0.2f + 0.015f * (float)h;
                // Prefix [0..anchor_pos-1]
                for (uint32_t p = 0; p < anchor_pos; ++p) {
                    for (uint32_t d = 0; d < D; ++d) {
                        h_raw_kv[(size_t)p * D + d] = 0.25f * std::sin((float)(p * 17u + d) * 0.019f);
                        h_raw_sc[(size_t)p * D + d] = 0.3f * std::cos((float)(p * 11u + d) * 0.029f);
                    }
                }
                // Tree rows 0..5 with deliberately distinct values per branch to expose any cross-branch leak
                for (uint32_t r = 0; r < T; ++r) {
                    float sign = (r == 0u) ? 1.0f : ((r <= 2u) ? 1.5f : ((r <= 4u) ? -2.0f : 2.5f));
                    for (uint32_t d = 0; d < D; ++d) {
                        h_raw_kv[(size_t)(anchor_pos + r) * D + d] = sign * (0.2f + 0.15f * std::sin((float)(r * 53u + d) * 0.031f));
                        h_raw_sc[(size_t)(anchor_pos + r) * D + d] = sign * 0.4f * std::cos((float)(r * 29u + d) * 0.017f);
                        h_kv_in[(size_t)r * D + d] = sign * 0.18f * std::cos((float)(r * 41u + d) * 0.021f);
                    }
                    for (uint32_t h = 0; h < H; ++h) {
                        for (uint32_t d = 0; d < D; ++d) {
                            h_q[((size_t)r * H + h) * D + d] = 0.12f * std::sin((float)(r * 31u + h * 7u + d) * 0.013f);
                        }
                    }
                    for (uint32_t h = 0; h < n_idx_head; ++h) {
                        h_idx_w[(size_t)r * n_idx_head + h] = 0.5f + 0.1f * (float)h;
                        for (uint32_t d = 0; d < idx_dim; ++d) {
                            h_idx_q[((size_t)r * n_idx_head + h) * idx_dim + d] = 0.2f * std::cos((float)(r * 23u + h * 13u + d) * 0.037f);
                        }
                    }
                }

                // Allocate device buffers
                float *d_raw_kv, *d_raw_sc, *d_norm_w, *d_sinks, *d_q, *d_kv_in;
                float *d_comp_new_kv, *d_comp_new_ik, *d_idx_q, *d_idx_w, *d_idx_sc;
                uint16_t *d_comp_ik;
                float *d_kv_sc, *d_comp_sc, *d_out_tree, *d_out_ref, *d_split_o, *d_split_ml;
                uint8_t *d_kv_fp8, *d_comp_fp8, *d_tmask;
                int32_t *d_ps, *d_tpos, *d_tpar, *d_topk;
                EXPECT_TRUE(cudaMalloc(&d_raw_kv, h_raw_kv.size() * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_raw_sc, h_raw_sc.size() * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_norm_w, D * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_sinks, H * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_kv_in, h_kv_in.size() * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_comp_new_kv, max_seq * D * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_comp_new_ik, max_seq * idx_dim * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_comp_ik, max_comp * idx_dim * sizeof(uint16_t)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_idx_q, h_idx_q.size() * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_idx_w, h_idx_w.size() * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_idx_sc, T * max_comp * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_kv_fp8, max_seq * D) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_kv_sc, max_seq * 8u * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_comp_fp8, max_comp * D) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_comp_sc, max_comp * 8u * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_out_tree, h_q.size() * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_out_ref, h_q.size() * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_split_o, 8u * T * H * D * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_split_ml, 8u * T * H * 2u * sizeof(float)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_ps, 3 * sizeof(int32_t)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_tpos, 8 * sizeof(int32_t)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_tmask, 8 * sizeof(uint8_t)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_tpar, 8 * sizeof(int32_t)) == cudaSuccess);
                EXPECT_TRUE(cudaMalloc(&d_topk, T * top_k * sizeof(int32_t)) == cudaSuccess);

                cudaMemcpy(d_norm_w, h_norm_w.data(), D * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_sinks, h_sinks.data(), H * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemset(d_kv_fp8, 0, max_seq * D);
                cudaMemset(d_kv_sc, 0, max_seq * 8u * sizeof(float));
                cudaMemset(d_comp_fp8, 0, max_comp * D);
                cudaMemset(d_comp_sc, 0, max_comp * 8u * sizeof(float));
                cudaMemset(d_comp_ik, 0, max_comp * idx_dim * sizeof(uint16_t));

                // Pre-populate prefix [0..anchor_pos-1] compressed blocks
                cudaMemcpy(d_raw_kv, h_raw_kv.data(), h_raw_kv.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_raw_sc, h_raw_sc.data(), h_raw_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
                uint32_t pre_blks = anchor_pos / ratio;
                int32_t ps_pre[3] = {0, 0, (int32_t)anchor_pos - 1};
                cudaMemcpy(d_ps, ps_pre, 3 * sizeof(int32_t), cudaMemcpyHostToDevice);
                ink::cuda_gguf::launch_comp_group_reduce_dpos(
                    d_raw_kv, d_raw_sc, d_norm_w, d_comp_new_kv, d_ps, anchor_pos, pre_blks, max_seq, ratio, D, eps, 0);
                // Deterministic ik = first 128 dims of comp_new_kv
                for (uint32_t b = 0; b < pre_blks; ++b) {
                    cudaMemcpy(d_comp_new_ik + (size_t)b * idx_dim, d_comp_new_kv + (size_t)b * D, idx_dim * sizeof(float), cudaMemcpyDeviceToDevice);
                }
                ink::cuda_gguf::launch_comp_scatter_rope_fp8_dpos(
                    d_comp_new_kv, d_comp_new_ik, d_comp_fp8, d_comp_sc, d_comp_ik,
                    d_ps, anchor_pos, pre_blks, max_comp, ratio, D, idx_dim, n_rot, freq_base, 0);
                EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

                // --- Run 6-row speculative tree ---
                int32_t ps_tree[3] = {(int32_t)anchor_pos, 0, k_main};
                int32_t tpos[6];
                for (int i = 0; i < 6; ++i) tpos[i] = (int32_t)anchor_pos + rel_pos[i];
                cudaMemcpy(d_ps, ps_tree, 3 * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tpos, tpos, 6 * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tmask, tree_mask, 6 * sizeof(uint8_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_tpar, tree_parent, 6 * sizeof(int32_t), cudaMemcpyHostToDevice);
                cudaMemcpy(d_kv_in, h_kv_in.data(), h_kv_in.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_idx_q, h_idx_q.data(), h_idx_q.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_idx_w, h_idx_w.data(), h_idx_w.size() * sizeof(float), cudaMemcpyHostToDevice);

                ink::cuda_gguf::launch_kv_norm_rope_write_fp8_dpos(
                    d_kv_in, d_norm_w, d_kv_fp8, d_kv_sc, d_ps, T, max_seq, D, n_nope, n_rot, freq_base, eps, 0, d_tpos);
                ink::cuda_gguf::launch_comp_group_reduce_dpos(
                    d_raw_kv, d_raw_sc, d_norm_w, d_comp_new_kv, d_ps, T, T, max_seq, ratio, D, eps, 0, d_tpos, d_tpar);
                for (uint32_t b = 0; b < T; ++b) {
                    cudaMemcpy(d_comp_new_ik + (size_t)b * idx_dim, d_comp_new_kv + (size_t)b * D, idx_dim * sizeof(float), cudaMemcpyDeviceToDevice);
                }
                ink::cuda_gguf::launch_comp_scatter_rope_fp8_dpos(
                    d_comp_new_kv, d_comp_new_ik, d_comp_fp8, d_comp_sc, d_comp_ik,
                    d_ps, T, T, max_comp, ratio, D, idx_dim, n_rot, freq_base, 0, d_tpos);
                ink::cuda_gguf::launch_indexer_score_topk_dpos(
                    d_idx_q, d_comp_ik, d_idx_w, d_idx_sc, d_topk, d_ps, T, max_comp, n_idx_head, idx_dim,
                    ratio, 128u, top_k, iw_scale, 0, d_tpos, d_tmask);
                ink::cuda_gguf::launch_mqa_sink_attn_dpos_fp8(
                    d_q, d_kv_fp8, d_kv_sc, d_comp_fp8, d_comp_sc, d_topk, d_sinks, d_out_tree,
                    d_ps, T, max_seq, max_comp, ratio, H, D, 128u, top_k, scale, 0,
                    n_rot, freq_base, d_split_o, d_split_ml, d_tpos, d_tmask);
                EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

                std::vector<float> out_tree(h_q.size());
                cudaMemcpy(out_tree.data(), d_out_tree, out_tree.size() * sizeof(float), cudaMemcpyDeviceToHost);

                // --- Compare each branch against standalone linear chain ---
                const int branches[3][3] = {{0, 1, 2}, {0, 3, 4}, {0, 1, 5}};
                for (int bi = 0; bi < 3; ++bi) {
                    std::vector<float> raw_kv_b = h_raw_kv, raw_sc_b = h_raw_sc;
                    std::vector<float> kv_in_b(3u * D), q_b(3u * H * D), iq_b(3u * n_idx_head * idx_dim), iw_b(3u * n_idx_head);
                    for (int k = 0; k < 3; ++k) {
                        int r = branches[bi][k];
                        std::memcpy(raw_kv_b.data() + (size_t)(anchor_pos + k) * D, h_raw_kv.data() + (size_t)(anchor_pos + r) * D, D * sizeof(float));
                        std::memcpy(raw_sc_b.data() + (size_t)(anchor_pos + k) * D, h_raw_sc.data() + (size_t)(anchor_pos + r) * D, D * sizeof(float));
                        std::memcpy(kv_in_b.data() + (size_t)k * D, h_kv_in.data() + (size_t)r * D, D * sizeof(float));
                        std::memcpy(q_b.data() + (size_t)k * H * D, h_q.data() + (size_t)r * H * D, H * D * sizeof(float));
                        std::memcpy(iq_b.data() + (size_t)k * n_idx_head * idx_dim, h_idx_q.data() + (size_t)r * n_idx_head * idx_dim, n_idx_head * idx_dim * sizeof(float));
                        std::memcpy(iw_b.data() + (size_t)k * n_idx_head, h_idx_w.data() + (size_t)r * n_idx_head, n_idx_head * sizeof(float));
                    }
                    cudaMemcpy(d_raw_kv, raw_kv_b.data(), raw_kv_b.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_raw_sc, raw_sc_b.data(), raw_sc_b.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_kv_in, kv_in_b.data(), kv_in_b.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_q, q_b.data(), q_b.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_idx_q, iq_b.data(), iq_b.size() * sizeof(float), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_idx_w, iw_b.data(), iw_b.size() * sizeof(float), cudaMemcpyHostToDevice);

                    int32_t ps_lin[3] = {(int32_t)anchor_pos, 0, 2};
                    cudaMemcpy(d_ps, ps_lin, 3 * sizeof(int32_t), cudaMemcpyHostToDevice);
                    ink::cuda_gguf::launch_kv_norm_rope_write_fp8_dpos(
                        d_kv_in, d_norm_w, d_kv_fp8, d_kv_sc, d_ps, 3u, max_seq, D, n_nope, n_rot, freq_base, eps, 0);
                    uint32_t max_new = (3u + ratio - 1u) / ratio + 1u;
                    ink::cuda_gguf::launch_comp_group_reduce_dpos(
                        d_raw_kv, d_raw_sc, d_norm_w, d_comp_new_kv, d_ps, 3u, max_new, max_seq, ratio, D, eps, 0);
                    for (uint32_t b = 0; b < max_new; ++b) {
                        cudaMemcpy(d_comp_new_ik + (size_t)b * idx_dim, d_comp_new_kv + (size_t)b * D, idx_dim * sizeof(float), cudaMemcpyDeviceToDevice);
                    }
                    ink::cuda_gguf::launch_comp_scatter_rope_fp8_dpos(
                        d_comp_new_kv, d_comp_new_ik, d_comp_fp8, d_comp_sc, d_comp_ik,
                        d_ps, 3u, max_new, max_comp, ratio, D, idx_dim, n_rot, freq_base, 0);
                    ink::cuda_gguf::launch_indexer_score_topk_dpos(
                        d_idx_q, d_comp_ik, d_idx_w, d_idx_sc, d_topk, d_ps, 3u, max_comp, n_idx_head, idx_dim,
                        ratio, 128u, top_k, iw_scale, 0);
                    ink::cuda_gguf::launch_mqa_sink_attn_dpos_fp8(
                        d_q, d_kv_fp8, d_kv_sc, d_comp_fp8, d_comp_sc, d_topk, d_sinks, d_out_ref,
                        d_ps, 3u, max_seq, max_comp, ratio, H, D, 128u, top_k, scale, 0,
                        n_rot, freq_base, d_split_o, d_split_ml);
                    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

                    std::vector<float> out_ref(3u * H * D);
                    cudaMemcpy(out_ref.data(), d_out_ref, out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost);

                    for (int k = 0; k < 3; ++k) {
                        int r = branches[bi][k];
                        float max_err = 0.0f;
                        for (size_t i = 0; i < (size_t)H * D; ++i) {
                            max_err = std::max(max_err, std::fabs(out_tree[(size_t)r * H * D + i] - out_ref[(size_t)k * H * D + i]));
                        }
                        if (max_err >= 1e-3f) {
                            fprintf(stderr, "tree comp_kv mismatch: ratio=%u anchor=%u top_k=%u branch=%d k=%d row=%d max_err=%.6f\n",
                                    ratio, anchor_pos, top_k, bi, k, r, max_err);
                        }
                        EXPECT_TRUE(max_err < 1e-3f);
                    }
                }

                cudaFree(d_raw_kv); cudaFree(d_raw_sc); cudaFree(d_norm_w); cudaFree(d_sinks);
                cudaFree(d_q); cudaFree(d_kv_in); cudaFree(d_comp_new_kv); cudaFree(d_comp_new_ik);
                cudaFree(d_comp_ik); cudaFree(d_idx_q); cudaFree(d_idx_w); cudaFree(d_idx_sc);
                cudaFree(d_kv_fp8); cudaFree(d_kv_sc); cudaFree(d_comp_fp8); cudaFree(d_comp_sc);
                cudaFree(d_out_tree); cudaFree(d_out_ref); cudaFree(d_split_o); cudaFree(d_split_ml);
                cudaFree(d_ps); cudaFree(d_tpos); cudaFree(d_tmask); cudaFree(d_tpar); cudaFree(d_topk);
            }
        }
    }
}

static void test_cuda_kv_and_comp_raw_ring_wraparound() {
    constexpr uint32_t H = 32u;
    constexpr uint32_t D = 512u;
    constexpr uint32_t swa = 128u;
    constexpr uint32_t lin_cap = 512u;
    constexpr uint32_t kv_ring_cap = 256u;
    constexpr uint32_t cr_ring_cap = 128u;
    constexpr uint32_t n_slots = 2u;
    constexpr uint32_t slot = 1u;
    constexpr uint32_t total_toks = 400u;
    constexpr uint32_t n_rot = 64u;
    constexpr uint32_t n_nope = D - n_rot;
    constexpr float freq_base = 10000.0f;
    constexpr float eps = 1e-6f;
    const float scale = 1.0f / std::sqrt((float)D);

    std::vector<float> h_kv_all((size_t)total_toks * D);
    std::vector<float> h_raw_kv((size_t)total_toks * D);
    std::vector<float> h_raw_sc((size_t)total_toks * D);
    std::vector<float> h_norm_w(D);
    std::vector<float> h_sinks(H);
    std::vector<float> h_q(64u * H * D);
    for (size_t i = 0; i < h_kv_all.size(); ++i) {
        h_kv_all[i] = 0.25f * std::sin((float)i * 0.013f + 0.3f);
        h_raw_kv[i] = 0.30f * std::cos((float)i * 0.017f - 0.1f);
        h_raw_sc[i] = 0.20f * std::sin((float)i * 0.023f + 0.7f);
    }
    for (uint32_t d = 0; d < D; ++d) h_norm_w[d] = 0.85f + 0.15f * std::cos((float)d * 0.07f);
    for (uint32_t h = 0; h < H; ++h) h_sinks[h] = -0.3f + 0.02f * (float)h;
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = 0.12f * std::sin((float)i * 0.019f + 0.5f);

    uint8_t *d_kv_lin = nullptr, *d_kv_ring = nullptr;
    float *d_sc_lin = nullptr, *d_sc_ring = nullptr;
    float *d_kv_src = nullptr, *d_q = nullptr, *d_sinks = nullptr, *d_norm_w = nullptr;
    float *d_out_lin = nullptr, *d_out_ring = nullptr;
    float *d_split_o = nullptr, *d_split_ml = nullptr;
    float *d_cr_kv_lin = nullptr, *d_cr_sc_lin = nullptr;
    float *d_cr_kv_ring = nullptr, *d_cr_sc_ring = nullptr;
    float *d_comp_lin = nullptr, *d_comp_ring = nullptr;
    int32_t *d_ps = nullptr, *d_slots = nullptr, *d_pos = nullptr;

    EXPECT_TRUE(cudaMalloc(&d_kv_lin, (size_t)n_slots * lin_cap * D) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_sc_lin, (size_t)n_slots * lin_cap * 8u * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv_ring, (size_t)n_slots * kv_ring_cap * D) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_sc_ring, (size_t)n_slots * kv_ring_cap * 8u * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_kv_src, h_kv_all.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_sinks, H * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_norm_w, D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_out_lin, 64u * H * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_out_ring, 64u * H * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_split_o, 8u * 32u * H * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_split_ml, 8u * 32u * H * 2u * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_cr_kv_lin, (size_t)n_slots * lin_cap * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_cr_sc_lin, (size_t)n_slots * lin_cap * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_cr_kv_ring, (size_t)n_slots * cr_ring_cap * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_cr_sc_ring, (size_t)n_slots * cr_ring_cap * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_comp_lin, 64u * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_comp_ring, 64u * D * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_ps, 3u * sizeof(int32_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_slots, 4u * sizeof(int32_t)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_pos, 4u * sizeof(int32_t)) == cudaSuccess);

    cudaMemset(d_kv_lin, 0, (size_t)n_slots * lin_cap * D);
    cudaMemset(d_sc_lin, 0, (size_t)n_slots * lin_cap * 8u * sizeof(float));
    cudaMemset(d_kv_ring, 0, (size_t)n_slots * kv_ring_cap * D);
    cudaMemset(d_sc_ring, 0, (size_t)n_slots * kv_ring_cap * 8u * sizeof(float));
    cudaMemcpy(d_kv_src, h_kv_all.data(), h_kv_all.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sinks, h_sinks.data(), H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_norm_w, h_norm_w.data(), D * sizeof(float), cudaMemcpyHostToDevice);

    // 1. Prefill KV write straddling wrap boundary (256) in 3 chunks: [0..199], [200..319], [320..383]
    uint32_t chunk_starts[3] = {0u, 200u, 320u};
    uint32_t chunk_lens[3] = {200u, 120u, 64u};
    uint8_t* kv_lin_slot = d_kv_lin + (size_t)slot * lin_cap * D;
    float* sc_lin_slot = d_sc_lin + (size_t)slot * lin_cap * 8u;
    uint8_t* kv_ring_slot = d_kv_ring + (size_t)slot * kv_ring_cap * D;
    float* sc_ring_slot = d_sc_ring + (size_t)slot * kv_ring_cap * 8u;
    for (int c = 0; c < 3; ++c) {
        ink::cuda_gguf::launch_kv_write_fp8(
            d_kv_src + (size_t)chunk_starts[c] * D, kv_lin_slot, sc_lin_slot,
            chunk_lens[c], chunk_starts[c], D, 0, 0u);
        ink::cuda_gguf::launch_kv_write_fp8(
            d_kv_src + (size_t)chunk_starts[c] * D, kv_ring_slot, sc_ring_slot,
            chunk_lens[c], chunk_starts[c], D, 0, kv_ring_cap);
    }

    // 1a. Prefill Flash-MMA path (T=64 >= 32, start_pos=320 > kv_ring_cap=256)
    ink::cuda_gguf::launch_mqa_sink_attn_fp8(
        d_q, kv_lin_slot, sc_lin_slot, d_sinks, d_out_lin, 64u, 320u, H, D, swa, scale, 0, n_rot, freq_base, nullptr, nullptr, 0u);
    ink::cuda_gguf::launch_mqa_sink_attn_fp8(
        d_q, kv_ring_slot, sc_ring_slot, d_sinks, d_out_ring, 64u, 320u, H, D, swa, scale, 0, n_rot, freq_base, nullptr, nullptr, kv_ring_cap);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> out_lin(64u * H * D), out_ring(64u * H * D);
    cudaMemcpy(out_lin.data(), d_out_lin, out_lin.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_ring.data(), d_out_ring, out_ring.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < out_lin.size(); ++i) EXPECT_TRUE(out_lin[i] == out_ring[i]);

    // 1b. Prefill 8-warp path (T=16 < 32, start_pos=368)
    ink::cuda_gguf::launch_mqa_sink_attn_fp8(
        d_q, kv_lin_slot, sc_lin_slot, d_sinks, d_out_lin, 16u, 368u, H, D, swa, scale, 0, 0u, 0.0f, nullptr, nullptr, 0u);
    ink::cuda_gguf::launch_mqa_sink_attn_fp8(
        d_q, kv_ring_slot, sc_ring_slot, d_sinks, d_out_ring, 16u, 368u, H, D, swa, scale, 0, 0u, 0.0f, nullptr, nullptr, kv_ring_cap);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(out_lin.data(), d_out_lin, 16u * H * D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_ring.data(), d_out_ring, 16u * H * D * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < 16u * H * D; ++i) EXPECT_TRUE(out_lin[i] == out_ring[i]);

    // 2. dpos fused norm+rope+fp8 write & splitkv MMA MQA at pos=384..387 (> kv_ring_cap)
    int32_t h_ps[3] = {384, (int32_t)slot, 3};
    cudaMemcpy(d_ps, h_ps, sizeof(h_ps), cudaMemcpyHostToDevice);
    ink::cuda_gguf::launch_kv_norm_rope_write_fp8_dpos(
        d_kv_src + 384u * D, d_norm_w, d_kv_lin, d_sc_lin, d_ps, 4u, lin_cap, D, n_nope, n_rot, freq_base, eps, 0);
    ink::cuda_gguf::launch_kv_norm_rope_write_fp8_dpos(
        d_kv_src + 384u * D, d_norm_w, d_kv_ring, d_sc_ring, d_ps, 4u, kv_ring_cap, D, n_nope, n_rot, freq_base, eps, 0);
    ink::cuda_gguf::launch_mqa_sink_attn_dpos_fp8(
        d_q, d_kv_lin, d_sc_lin, nullptr, nullptr, nullptr, d_sinks, d_out_lin, d_ps,
        4u, lin_cap, 0u, 0u, H, D, swa, 0u, scale, 0, n_rot, freq_base, d_split_o, d_split_ml);
    ink::cuda_gguf::launch_mqa_sink_attn_dpos_fp8(
        d_q, d_kv_ring, d_sc_ring, nullptr, nullptr, nullptr, d_sinks, d_out_ring, d_ps,
        4u, kv_ring_cap, 0u, 0u, H, D, swa, 0u, scale, 0, n_rot, freq_base, d_split_o, d_split_ml);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(out_lin.data(), d_out_lin, 4u * H * D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_ring.data(), d_out_ring, 4u * H * D * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < 4u * H * D; ++i) EXPECT_TRUE(out_lin[i] == out_ring[i]);

    // 2b. Batched decode MQA at pos=387
    int32_t h_bslots[2] = {(int32_t)slot, (int32_t)slot};
    int32_t h_bpos[2] = {386, 387};
    cudaMemcpy(d_slots, h_bslots, 2u * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, h_bpos, 2u * sizeof(int32_t), cudaMemcpyHostToDevice);
    ink::cuda_gguf::launch_mqa_sink_comp_attn_batched_fp8(
        d_q, d_kv_lin, d_sc_lin, nullptr, nullptr, nullptr, d_sinks, d_out_lin,
        d_slots, d_pos, 2u, lin_cap, 0u, 0u, H, D, swa, 0u, scale, 0, n_rot, freq_base, d_split_o, d_split_ml);
    ink::cuda_gguf::launch_mqa_sink_comp_attn_batched_fp8(
        d_q, d_kv_ring, d_sc_ring, nullptr, nullptr, nullptr, d_sinks, d_out_ring,
        d_slots, d_pos, 2u, kv_ring_cap, 0u, 0u, H, D, swa, 0u, scale, 0, n_rot, freq_base, d_split_o, d_split_ml);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(out_lin.data(), d_out_lin, 2u * H * D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_ring.data(), d_out_ring, 2u * H * D * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < 2u * H * D; ++i) EXPECT_TRUE(out_lin[i] == out_ring[i]);

    // 3. CSA2 comp_raw_kv & comp_raw_score ring wraparound (cr_ring_cap = 128, pos straddling 128 & 256)
    float* d_raw_src_kv = nullptr;
    float* d_raw_src_sc = nullptr;
    EXPECT_TRUE(cudaMalloc(&d_raw_src_kv, h_raw_kv.size() * sizeof(float)) == cudaSuccess);
    EXPECT_TRUE(cudaMalloc(&d_raw_src_sc, h_raw_sc.size() * sizeof(float)) == cudaSuccess);
    cudaMemcpy(d_raw_src_kv, h_raw_kv.data(), h_raw_kv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_raw_src_sc, h_raw_sc.data(), h_raw_sc.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Populate linear & ring comp_raw buffers for positions [100..267] via dpos write
    int32_t h_ps_cr[3] = {100, (int32_t)slot, 0};
    cudaMemcpy(d_ps, h_ps_cr, sizeof(h_ps_cr), cudaMemcpyHostToDevice);
    ink::cuda_gguf::launch_kv_write_dpos(d_raw_src_kv + 100u * D, d_cr_kv_lin, d_ps, 64u, lin_cap, D, 0);
    ink::cuda_gguf::launch_kv_write_dpos(d_raw_src_sc + 100u * D, d_cr_sc_lin, d_ps, 64u, lin_cap, D, 0);
    ink::cuda_gguf::launch_kv_write_dpos(d_raw_src_kv + 100u * D, d_cr_kv_ring, d_ps, 64u, cr_ring_cap, D, 0);
    ink::cuda_gguf::launch_kv_write_dpos(d_raw_src_sc + 100u * D, d_cr_sc_ring, d_ps, 64u, cr_ring_cap, D, 0);

    // 3a. Prefill launch_comp_group_reduce straddling 128 (start_raw_pos=120, n_blocks=22, ratio=2 -> pos 120..163)
    const float* cr_kv_lin_s = d_cr_kv_lin + (size_t)slot * lin_cap * D;
    const float* cr_sc_lin_s = d_cr_sc_lin + (size_t)slot * lin_cap * D;
    const float* cr_kv_ring_s = d_cr_kv_ring + (size_t)slot * cr_ring_cap * D;
    const float* cr_sc_ring_s = d_cr_sc_ring + (size_t)slot * cr_ring_cap * D;
    ink::cuda_gguf::launch_comp_group_reduce(cr_kv_lin_s + 120u * D, cr_sc_lin_s + 120u * D, d_norm_w, d_comp_lin, 22u, 2u, D, eps, 0);
    ink::cuda_gguf::launch_comp_group_reduce(cr_kv_ring_s, cr_sc_ring_s, d_norm_w, d_comp_ring, 22u, 2u, D, eps, 0, 120u, cr_ring_cap);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    std::vector<float> comp_lin(22u * D), comp_ring(22u * D);
    cudaMemcpy(comp_lin.data(), d_comp_lin, comp_lin.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(comp_ring.data(), d_comp_ring, comp_ring.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < comp_lin.size(); ++i) EXPECT_TRUE(comp_lin[i] == comp_ring[i]);

    // 3b. ratio == 1 with raw_score == nullptr (prefill + dpos + batched)
    ink::cuda_gguf::launch_comp_group_reduce(cr_kv_lin_s + 124u * D, nullptr, d_norm_w, d_comp_lin, 12u, 1u, D, eps, 0);
    ink::cuda_gguf::launch_comp_group_reduce(cr_kv_ring_s, nullptr, d_norm_w, d_comp_ring, 12u, 1u, D, eps, 0, 124u, cr_ring_cap);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(comp_lin.data(), d_comp_lin, 12u * D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(comp_ring.data(), d_comp_ring, 12u * D * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < 12u * D; ++i) EXPECT_TRUE(comp_lin[i] == comp_ring[i]);

    // 3c. dpos & batched group reduce straddling 128 for ratio=2
    int32_t h_ps_r2[3] = {126, (int32_t)slot, 0};
    cudaMemcpy(d_ps, h_ps_r2, sizeof(h_ps_r2), cudaMemcpyHostToDevice);
    ink::cuda_gguf::launch_comp_group_reduce_dpos(d_cr_kv_lin, d_cr_sc_lin, d_norm_w, d_comp_lin, d_ps, 6u, 4u, lin_cap, 2u, D, eps, 0);
    ink::cuda_gguf::launch_comp_group_reduce_dpos(d_cr_kv_ring, d_cr_sc_ring, d_norm_w, d_comp_ring, d_ps, 6u, 4u, cr_ring_cap, 2u, D, eps, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(comp_lin.data(), d_comp_lin, 4u * D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(comp_ring.data(), d_comp_ring, 4u * D * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < 4u * D; ++i) EXPECT_TRUE(comp_lin[i] == comp_ring[i]);

    int32_t h_cr_bpos[2] = {127, 129};
    cudaMemcpy(d_pos, h_cr_bpos, 2u * sizeof(int32_t), cudaMemcpyHostToDevice);
    ink::cuda_gguf::launch_comp_group_reduce_batched(d_cr_kv_lin, d_cr_sc_lin, d_norm_w, d_comp_lin, d_slots, d_pos, 2u, lin_cap, 2u, D, eps, 0);
    ink::cuda_gguf::launch_comp_group_reduce_batched(d_cr_kv_ring, d_cr_sc_ring, d_norm_w, d_comp_ring, d_slots, d_pos, 2u, cr_ring_cap, 2u, D, eps, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(comp_lin.data(), d_comp_lin, 2u * D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(comp_ring.data(), d_comp_ring, 2u * D * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < 2u * D; ++i) EXPECT_TRUE(comp_lin[i] == comp_ring[i]);

    // 4. launch_compact_kv_fp8 across wrap boundary (kv_ring_cap=256, cr_ring_cap=128, anchor_pos=254, src_off=3, count=2)
    int32_t h_ps_cmp[3] = {254, (int32_t)slot, 0};
    cudaMemcpy(d_ps, h_ps_cmp, sizeof(h_ps_cmp), cudaMemcpyHostToDevice);
    ink::cuda_gguf::launch_kv_write_dpos(d_raw_src_kv + 254u * D, d_cr_kv_lin, d_ps, 6u, lin_cap, D, 0);
    ink::cuda_gguf::launch_kv_write_dpos(d_raw_src_sc + 254u * D, d_cr_sc_lin, d_ps, 6u, lin_cap, D, 0);
    ink::cuda_gguf::launch_kv_write_dpos(d_raw_src_kv + 254u * D, d_cr_kv_ring, d_ps, 6u, cr_ring_cap, D, 0);
    ink::cuda_gguf::launch_kv_write_dpos(d_raw_src_sc + 254u * D, d_cr_sc_ring, d_ps, 6u, cr_ring_cap, D, 0);
    ink::cuda_gguf::launch_compact_kv_fp8(d_kv_lin, d_sc_lin, d_cr_kv_lin, d_cr_sc_lin, slot, lin_cap, 254u, 3u, 2u, 0, lin_cap);
    ink::cuda_gguf::launch_compact_kv_fp8(d_kv_ring, d_sc_ring, d_cr_kv_ring, d_cr_sc_ring, slot, kv_ring_cap, 254u, 3u, 2u, 0, cr_ring_cap);
    int32_t h_ps_chk[3] = {255, (int32_t)slot, 0};
    cudaMemcpy(d_ps, h_ps_chk, sizeof(h_ps_chk), cudaMemcpyHostToDevice);
    ink::cuda_gguf::launch_comp_group_reduce_dpos(d_cr_kv_lin, d_cr_sc_lin, d_norm_w, d_comp_lin, d_ps, 2u, 2u, lin_cap, 2u, D, eps, 0);
    ink::cuda_gguf::launch_comp_group_reduce_dpos(d_cr_kv_ring, d_cr_sc_ring, d_norm_w, d_comp_ring, d_ps, 2u, 2u, cr_ring_cap, 2u, D, eps, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
    cudaMemcpy(comp_lin.data(), d_comp_lin, 2u * D * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(comp_ring.data(), d_comp_ring, 2u * D * sizeof(float), cudaMemcpyDeviceToHost);
    for (size_t i = 0; i < 2u * D; ++i) EXPECT_TRUE(comp_lin[i] == comp_ring[i]);

    cudaFree(d_kv_lin); cudaFree(d_sc_lin); cudaFree(d_kv_ring); cudaFree(d_sc_ring);
    cudaFree(d_kv_src); cudaFree(d_q); cudaFree(d_sinks); cudaFree(d_norm_w);
    cudaFree(d_out_lin); cudaFree(d_out_ring); cudaFree(d_split_o); cudaFree(d_split_ml);
    cudaFree(d_cr_kv_lin); cudaFree(d_cr_sc_lin); cudaFree(d_cr_kv_ring); cudaFree(d_cr_sc_ring);
    cudaFree(d_comp_lin); cudaFree(d_comp_ring); cudaFree(d_ps); cudaFree(d_slots); cudaFree(d_pos);
    cudaFree(d_raw_src_kv); cudaFree(d_raw_src_sc);
}

static void test_cuda_ds_slot_state_export_import_roundtrip() {
    // Test both FP8 (head_dim=512) and F16 (head_dim=128) with wrapped ring positions
    // (valid_len > kv_ring_cap and valid_len > comp_raw_cap, and valid_len % ratio != 0).
    for (int mode = 0; mode < 2; ++mode) {
        const bool is_fp8 = (mode == 0);
        ink::DsSlotStateLayout layout{};
        layout.max_slots = 4;
        layout.max_seq_len = 2048;
        layout.num_layers = 3;
        layout.head_dim = is_fp8 ? 512 : 128;
        layout.index_head_dim = 64;
        layout.sliding_window = 100;
        layout.kv_ring_cap = 128;
        layout.comp_raw_cap = 64;

        // Choose valid_len so:
        // - swa_start = 420 - 100 = 320 -> 320 % 128 = 64, wraps across 128 -> [64..128) + [0..36)
        // - layer 1 (ratio=16): tail_start = (420/16)*16 = 416 -> 416 % 64 = 32, tail_rows = 4
        // - layer 2 (ratio=24): tail_start = (420/24)*24 = 408 -> 408 % 64 = 24, tail_rows = 12
        const int valid_len = 420;
        const int src_slot = 1;
        const int dst_slot = 2;
        const int ratios[3] = {0, 16, 24};

        std::vector<ink::DsSlotLayerView> views((size_t)layout.num_layers);
        std::vector<void*> allocs;
        auto alloc_d = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
            if (cudaMemset(p, 0, bytes) != cudaSuccess) { cudaFree(p); return nullptr; }
            allocs.push_back(p);
            return p;
        };

        size_t kv_slot_elems = layout.kv_ring_cap * (size_t)layout.head_dim;
        size_t kv_sc_slot_elems = layout.kv_ring_cap * 8u;
        size_t cr_slot_elems = layout.comp_raw_cap * (size_t)layout.head_dim;

        for (int l = 0; l < layout.num_layers; ++l) {
            auto& v = views[(size_t)l];
            v.compress_ratio = ratios[l];
            if (is_fp8) {
                v.kv_cache = static_cast<uint8_t*>(alloc_d((size_t)layout.max_slots * kv_slot_elems * sizeof(uint8_t)));
                v.kv_scales = static_cast<float*>(alloc_d((size_t)layout.max_slots * kv_sc_slot_elems * sizeof(float)));
            } else {
                v.kv_cache_f16 = static_cast<uint16_t*>(alloc_d((size_t)layout.max_slots * kv_slot_elems * sizeof(uint16_t)));
            }
            if (ratios[l] > 0) {
                size_t max_comp = (size_t)(layout.max_seq_len / ratios[l]) + 16u;
                v.comp_raw_kv = static_cast<float*>(alloc_d((size_t)layout.max_slots * cr_slot_elems * sizeof(float)));
                v.comp_raw_score = static_cast<float*>(alloc_d((size_t)layout.max_slots * cr_slot_elems * sizeof(float)));
                if (is_fp8) {
                    v.comp_kv = static_cast<uint8_t*>(alloc_d((size_t)layout.max_slots * max_comp * (size_t)layout.head_dim * sizeof(uint8_t)));
                    v.comp_kv_scales = static_cast<float*>(alloc_d((size_t)layout.max_slots * max_comp * 8u * sizeof(float)));
                } else {
                    v.comp_kv_f16 = static_cast<uint16_t*>(alloc_d((size_t)layout.max_slots * max_comp * (size_t)layout.head_dim * sizeof(uint16_t)));
                }
                v.comp_ik = static_cast<uint16_t*>(alloc_d((size_t)layout.max_slots * max_comp * (size_t)layout.index_head_dim * sizeof(uint16_t)));
            }
        }

        // Fill src_slot with deterministic non-zero patterns
        for (int l = 0; l < layout.num_layers; ++l) {
            const auto& v = views[(size_t)l];
            if (is_fp8) {
                std::vector<uint8_t> h_kv(kv_slot_elems);
                std::vector<float> h_sc(kv_sc_slot_elems);
                for (size_t i = 0; i < kv_slot_elems; ++i) h_kv[i] = (uint8_t)((l * 53 + i * 17 + 7) & 0xFFu);
                for (size_t i = 0; i < kv_sc_slot_elems; ++i) h_sc[i] = 0.01f * (float)((l * 13 + i) % 97 + 1);
                EXPECT_TRUE(cudaMemcpy(v.kv_cache + (size_t)src_slot * kv_slot_elems, h_kv.data(),
                                       kv_slot_elems * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess);
                EXPECT_TRUE(cudaMemcpy(v.kv_scales + (size_t)src_slot * kv_sc_slot_elems, h_sc.data(),
                                       kv_sc_slot_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            } else {
                std::vector<uint16_t> h_kv(kv_slot_elems);
                for (size_t i = 0; i < kv_slot_elems; ++i) h_kv[i] = (uint16_t)((l * 97 + i * 31 + 3) & 0xFFFFu);
                EXPECT_TRUE(cudaMemcpy(v.kv_cache_f16 + (size_t)src_slot * kv_slot_elems, h_kv.data(),
                                       kv_slot_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
            }
            if (ratios[l] > 0) {
                size_t max_comp = (size_t)(layout.max_seq_len / ratios[l]) + 16u;
                std::vector<float> h_cr(cr_slot_elems), h_crs(cr_slot_elems);
                for (size_t i = 0; i < cr_slot_elems; ++i) {
                    h_cr[i] = (float)((l * 7 + (int)(i % 131)) * 0.125f);
                    h_crs[i] = (float)((l * 11 + (int)(i % 89)) * 0.25f);
                }
                EXPECT_TRUE(cudaMemcpy(v.comp_raw_kv + (size_t)src_slot * cr_slot_elems, h_cr.data(),
                                       cr_slot_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                EXPECT_TRUE(cudaMemcpy(v.comp_raw_score + (size_t)src_slot * cr_slot_elems, h_crs.data(),
                                       cr_slot_elems * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                if (is_fp8) {
                    std::vector<uint8_t> h_ckv(max_comp * (size_t)layout.head_dim);
                    std::vector<float> h_csc(max_comp * 8u);
                    for (size_t i = 0; i < h_ckv.size(); ++i) h_ckv[i] = (uint8_t)((l * 41 + i * 13 + 5) & 0xFFu);
                    for (size_t i = 0; i < h_csc.size(); ++i) h_csc[i] = 0.02f * (float)((l * 19 + i) % 101 + 1);
                    EXPECT_TRUE(cudaMemcpy(v.comp_kv + (size_t)src_slot * max_comp * (size_t)layout.head_dim, h_ckv.data(),
                                           h_ckv.size() * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess);
                    EXPECT_TRUE(cudaMemcpy(v.comp_kv_scales + (size_t)src_slot * max_comp * 8u, h_csc.data(),
                                           h_csc.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                } else {
                    std::vector<uint16_t> h_ckv(max_comp * (size_t)layout.head_dim);
                    for (size_t i = 0; i < h_ckv.size(); ++i) h_ckv[i] = (uint16_t)((l * 67 + i * 23 + 9) & 0xFFFFu);
                    EXPECT_TRUE(cudaMemcpy(v.comp_kv_f16 + (size_t)src_slot * max_comp * (size_t)layout.head_dim, h_ckv.data(),
                                           h_ckv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
                }
                std::vector<uint16_t> h_ik(max_comp * (size_t)layout.index_head_dim);
                for (size_t i = 0; i < h_ik.size(); ++i) h_ik[i] = ink::ds_fp32_to_fp16_rn((float)((l * 29 + (int)(i % 73)) * 0.0625f));
                EXPECT_TRUE(cudaMemcpy(v.comp_ik + (size_t)src_slot * max_comp * (size_t)layout.index_head_dim, h_ik.data(),
                                       h_ik.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
            }
        }

        std::vector<int32_t> src_hist((size_t)valid_len);
        for (int i = 0; i < valid_len; ++i) src_hist[(size_t)i] = 7000 + i;

        std::vector<uint8_t> blob;
        EXPECT_TRUE(ink::ds_export_slot_state_cuda(layout, views, src_hist, src_slot, valid_len, blob, 0));
        EXPECT_TRUE(ink::ds_validate_slot_state(layout, views, valid_len, blob));

        // Tampered header / truncated blob must be rejected
        std::vector<uint8_t> bad_blob = blob;
        bad_blob.pop_back();
        EXPECT_TRUE(!ink::ds_validate_slot_state(layout, views, valid_len, bad_blob));
        bad_blob = blob;
        bad_blob[0] = 'X';
        EXPECT_TRUE(!ink::ds_validate_slot_state(layout, views, valid_len, bad_blob));

        std::vector<int32_t> dst_hist;
        EXPECT_TRUE(ink::ds_import_slot_state_cuda(layout, views, dst_hist, dst_slot, valid_len, blob, 0));
        EXPECT_TRUE(dst_hist == src_hist);

        // Verify bit-exact parity of every active SWA ring position [320..420), CSA2 blocks [0..valid_len/ratio),
        // and CSA2 raw tail [(valid_len/ratio)*ratio .. valid_len).
        const int swa_start = valid_len - layout.sliding_window;
        for (int l = 0; l < layout.num_layers; ++l) {
            const auto& v = views[(size_t)l];
            if (is_fp8) {
                std::vector<uint8_t> s_kv(kv_slot_elems), d_kv(kv_slot_elems);
                std::vector<float> s_sc(kv_sc_slot_elems), d_sc(kv_sc_slot_elems);
                cudaMemcpy(s_kv.data(), v.kv_cache + (size_t)src_slot * kv_slot_elems, kv_slot_elems, cudaMemcpyDeviceToHost);
                cudaMemcpy(d_kv.data(), v.kv_cache + (size_t)dst_slot * kv_slot_elems, kv_slot_elems, cudaMemcpyDeviceToHost);
                cudaMemcpy(s_sc.data(), v.kv_scales + (size_t)src_slot * kv_sc_slot_elems, kv_sc_slot_elems * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(d_sc.data(), v.kv_scales + (size_t)dst_slot * kv_sc_slot_elems, kv_sc_slot_elems * sizeof(float), cudaMemcpyDeviceToHost);
                for (int p = swa_start; p < valid_len; ++p) {
                    size_t rp = (size_t)p % layout.kv_ring_cap;
                    EXPECT_TRUE(std::memcmp(s_kv.data() + rp * (size_t)layout.head_dim,
                                            d_kv.data() + rp * (size_t)layout.head_dim,
                                            (size_t)layout.head_dim) == 0);
                    EXPECT_TRUE(std::memcmp(s_sc.data() + rp * 8u,
                                            d_sc.data() + rp * 8u,
                                            8u * sizeof(float)) == 0);
                }
            } else {
                std::vector<uint16_t> s_kv(kv_slot_elems), d_kv(kv_slot_elems);
                cudaMemcpy(s_kv.data(), v.kv_cache_f16 + (size_t)src_slot * kv_slot_elems, kv_slot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(d_kv.data(), v.kv_cache_f16 + (size_t)dst_slot * kv_slot_elems, kv_slot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                for (int p = swa_start; p < valid_len; ++p) {
                    size_t rp = (size_t)p % layout.kv_ring_cap;
                    EXPECT_TRUE(std::memcmp(s_kv.data() + rp * (size_t)layout.head_dim,
                                            d_kv.data() + rp * (size_t)layout.head_dim,
                                            (size_t)layout.head_dim * sizeof(uint16_t)) == 0);
                }
            }
            if (ratios[l] > 0) {
                size_t max_comp = (size_t)(layout.max_seq_len / ratios[l]) + 16u;
                size_t n_comp = (size_t)(valid_len / ratios[l]);
                if (is_fp8) {
                    std::vector<uint8_t> s_ckv(n_comp * (size_t)layout.head_dim), d_ckv(n_comp * (size_t)layout.head_dim);
                    std::vector<float> s_csc(n_comp * 8u), d_csc(n_comp * 8u);
                    cudaMemcpy(s_ckv.data(), v.comp_kv + (size_t)src_slot * max_comp * (size_t)layout.head_dim, s_ckv.size(), cudaMemcpyDeviceToHost);
                    cudaMemcpy(d_ckv.data(), v.comp_kv + (size_t)dst_slot * max_comp * (size_t)layout.head_dim, d_ckv.size(), cudaMemcpyDeviceToHost);
                    cudaMemcpy(s_csc.data(), v.comp_kv_scales + (size_t)src_slot * max_comp * 8u, s_csc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    cudaMemcpy(d_csc.data(), v.comp_kv_scales + (size_t)dst_slot * max_comp * 8u, d_csc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                    EXPECT_TRUE(s_ckv == d_ckv);
                    EXPECT_TRUE(s_csc == d_csc);
                } else {
                    std::vector<uint16_t> s_ckv(n_comp * (size_t)layout.head_dim), d_ckv(n_comp * (size_t)layout.head_dim);
                    cudaMemcpy(s_ckv.data(), v.comp_kv_f16 + (size_t)src_slot * max_comp * (size_t)layout.head_dim, s_ckv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    cudaMemcpy(d_ckv.data(), v.comp_kv_f16 + (size_t)dst_slot * max_comp * (size_t)layout.head_dim, d_ckv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    EXPECT_TRUE(s_ckv == d_ckv);
                }
                std::vector<uint16_t> s_ik(n_comp * (size_t)layout.index_head_dim), d_ik(n_comp * (size_t)layout.index_head_dim);
                cudaMemcpy(s_ik.data(), v.comp_ik + (size_t)src_slot * max_comp * (size_t)layout.index_head_dim, s_ik.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                cudaMemcpy(d_ik.data(), v.comp_ik + (size_t)dst_slot * max_comp * (size_t)layout.index_head_dim, d_ik.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                EXPECT_TRUE(s_ik == d_ik);

                std::vector<float> s_cr(cr_slot_elems), d_cr(cr_slot_elems);
                std::vector<float> s_crs(cr_slot_elems), d_crs(cr_slot_elems);
                cudaMemcpy(s_cr.data(), v.comp_raw_kv + (size_t)src_slot * cr_slot_elems, cr_slot_elems * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(d_cr.data(), v.comp_raw_kv + (size_t)dst_slot * cr_slot_elems, cr_slot_elems * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(s_crs.data(), v.comp_raw_score + (size_t)src_slot * cr_slot_elems, cr_slot_elems * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(d_crs.data(), v.comp_raw_score + (size_t)dst_slot * cr_slot_elems, cr_slot_elems * sizeof(float), cudaMemcpyDeviceToHost);
                int tail_start = (valid_len / ratios[l]) * ratios[l];
                for (int p = tail_start; p < valid_len; ++p) {
                    size_t rp = (size_t)p % layout.comp_raw_cap;
                    EXPECT_TRUE(std::memcmp(s_cr.data() + rp * (size_t)layout.head_dim,
                                            d_cr.data() + rp * (size_t)layout.head_dim,
                                            (size_t)layout.head_dim * sizeof(float)) == 0);
                    EXPECT_TRUE(std::memcmp(s_crs.data() + rp * (size_t)layout.head_dim,
                                            d_crs.data() + rp * (size_t)layout.head_dim,
                                            (size_t)layout.head_dim * sizeof(float)) == 0);
                }
            }
        }

        for (void* p : allocs) cudaFree(p);
    }
}

static void test_cuda_indexer_score_topk_multicta_parity() {
    const uint32_t idx_dim = 128u;
    const uint32_t n_idx_head = 64u;
    const float iw_scale = 1.0f / std::sqrt((float)(idx_dim * n_idx_head));

    auto fill_inputs = [&](std::vector<float>& h_q, std::vector<float>& h_k, std::vector<float>& h_w,
                           uint32_t n_comp_keys) {
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = std::sin((float)(i + 1u) * 0.0137f) * 0.45f;
        }
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = std::cos((float)(i + 7u) * 0.0193f) * 0.45f;
        }
        for (size_t i = 0; i < h_w.size(); ++i) {
            h_w[i] = 0.25f + 0.75f * std::sin((float)(i + 5u) * 0.113f);
        }
        if (n_comp_keys > 256u) {
            const uint32_t tie_targets[] = {17u, 63u, 64u, 255u, 4096u, n_comp_keys - 3u, n_comp_keys - 1u};
            for (uint32_t idx : tie_targets) {
                if (idx < n_comp_keys) {
                    std::memcpy(h_k.data() + (size_t)idx * idx_dim, h_k.data() + (size_t)17u * idx_dim, idx_dim * sizeof(float));
                }
            }
        }
    };

    const uint32_t comp_sizes[] = {8192u, 32768u};
    for (uint32_t n_comp : comp_sizes) {
        uint32_t max_comp = n_comp + 32u;

        {
            const uint32_t Ts[] = {1u, 6u};
            const uint32_t topks[] = {128u, 1024u};
            for (uint32_t T : Ts) {
                for (uint32_t top_k : topks) {
                    uint32_t ratio = (n_comp == 8192u) ? 4u : 1u;
                    uint32_t start_pos = n_comp * ratio - T;
                    std::vector<float> h_q((size_t)T * n_idx_head * idx_dim);
                    std::vector<float> h_k((size_t)max_comp * idx_dim);
                    std::vector<float> h_w((size_t)T * n_idx_head);
                    fill_inputs(h_q, h_k, h_w, n_comp);
                    std::vector<uint16_t> h_k_f16(h_k.size());
                    for (size_t i = 0; i < h_k.size(); ++i) h_k_f16[i] = ink::ds_fp32_to_fp16_rn(h_k[i]);

                    float *d_q = nullptr, *d_w = nullptr, *d_sc_a = nullptr, *d_sc_b = nullptr;
                    uint16_t* d_k = nullptr;
                    int32_t *d_tk_a = nullptr, *d_tk_b = nullptr;
                    EXPECT_TRUE(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
                    EXPECT_TRUE(cudaMalloc(&d_k, h_k_f16.size() * sizeof(uint16_t)) == cudaSuccess);
                    EXPECT_TRUE(cudaMalloc(&d_w, h_w.size() * sizeof(float)) == cudaSuccess);
                    EXPECT_TRUE(cudaMalloc(&d_sc_a, (size_t)T * max_comp * sizeof(float)) == cudaSuccess);
                    EXPECT_TRUE(cudaMalloc(&d_sc_b, (size_t)T * max_comp * sizeof(float)) == cudaSuccess);
                    EXPECT_TRUE(cudaMalloc(&d_tk_a, (size_t)T * top_k * sizeof(int32_t)) == cudaSuccess);
                    EXPECT_TRUE(cudaMalloc(&d_tk_b, (size_t)T * top_k * sizeof(int32_t)) == cudaSuccess);
                    EXPECT_TRUE(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                    EXPECT_TRUE(cudaMemcpy(d_k, h_k_f16.data(), h_k_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
                    EXPECT_TRUE(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
                    EXPECT_TRUE(cudaMemset(d_sc_a, 0, (size_t)T * max_comp * sizeof(float)) == cudaSuccess);
                    EXPECT_TRUE(cudaMemset(d_sc_b, 0, (size_t)T * max_comp * sizeof(float)) == cudaSuccess);

                    ink::cuda_gguf::launch_indexer_score_topk(
                        d_q, d_k, d_w, d_sc_a, d_tk_a,
                        T, start_pos, n_comp, max_comp, n_idx_head, idx_dim, ratio, 128u, top_k, iw_scale, 0, false);
                    ink::cuda_gguf::launch_indexer_score_topk(
                        d_q, d_k, d_w, d_sc_b, d_tk_b,
                        T, start_pos, n_comp, max_comp, n_idx_head, idx_dim, ratio, 128u, top_k, iw_scale, 0, true);
                    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

                    std::vector<int32_t> tk_a((size_t)T * top_k), tk_b((size_t)T * top_k);
                    EXPECT_TRUE(cudaMemcpy(tk_a.data(), d_tk_a, tk_a.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
                    EXPECT_TRUE(cudaMemcpy(tk_b.data(), d_tk_b, tk_b.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
                    EXPECT_TRUE(tk_a == tk_b);

                    cudaFree(d_q); cudaFree(d_k); cudaFree(d_w);
                    cudaFree(d_sc_a); cudaFree(d_sc_b); cudaFree(d_tk_a); cudaFree(d_tk_b);
                }
            }
        }

        {
            const uint32_t T = 6u;
            const uint32_t top_k = 128u;
            const uint32_t ratio = (n_comp == 8192u) ? 4u : 1u;
            const uint32_t anchor_pos = (n_comp - 12u) * ratio + (ratio > 1u ? (ratio - 1u) : 0u);
            const int32_t rel_pos[6] = {0, 1, 2, 1, 2, 2};
            const uint8_t tree_mask[6] = {0x01u, 0x03u, 0x07u, 0x09u, 0x19u, 0x23u};
            const int32_t k_main = 2;

            std::vector<float> h_q((size_t)T * n_idx_head * idx_dim);
            std::vector<float> h_k((size_t)max_comp * idx_dim);
            std::vector<float> h_w((size_t)T * n_idx_head);
            fill_inputs(h_q, h_k, h_w, max_comp);
            std::vector<uint16_t> h_k_f16(h_k.size());
            for (size_t i = 0; i < h_k.size(); ++i) h_k_f16[i] = ink::ds_fp32_to_fp16_rn(h_k[i]);

            float *d_q = nullptr, *d_w = nullptr, *d_sc_a = nullptr, *d_sc_b = nullptr;
            uint16_t* d_k = nullptr;
            int32_t *d_tk_a = nullptr, *d_tk_b = nullptr, *d_ps = nullptr, *d_tpos = nullptr;
            uint8_t* d_tmask = nullptr;
            EXPECT_TRUE(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_k, h_k_f16.size() * sizeof(uint16_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_w, h_w.size() * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_sc_a, (size_t)T * max_comp * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_sc_b, (size_t)T * max_comp * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_tk_a, (size_t)T * top_k * sizeof(int32_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_tk_b, (size_t)T * top_k * sizeof(int32_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_ps, 3u * sizeof(int32_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_tpos, T * sizeof(int32_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_tmask, T * sizeof(uint8_t)) == cudaSuccess);

            EXPECT_TRUE(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_k, h_k_f16.data(), h_k_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

            int32_t ps_tree[3] = {(int32_t)anchor_pos, 0, k_main};
            int32_t tpos[6];
            for (int i = 0; i < 6; ++i) tpos[i] = (int32_t)anchor_pos + rel_pos[i];
            EXPECT_TRUE(cudaMemcpy(d_ps, ps_tree, 3u * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_tpos, tpos, T * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_tmask, tree_mask, T * sizeof(uint8_t), cudaMemcpyHostToDevice) == cudaSuccess);

            cudaStream_t cap_stream = nullptr;
            EXPECT_TRUE(cudaStreamCreate(&cap_stream) == cudaSuccess);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t graph_exec = nullptr;
            EXPECT_TRUE(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal) == cudaSuccess);
            ink::cuda_gguf::launch_indexer_score_topk_dpos(
                d_q, d_k, d_w, d_sc_a, d_tk_a, d_ps, T, max_comp, n_idx_head, idx_dim,
                ratio, 128u, top_k, iw_scale, cap_stream, d_tpos, d_tmask, false);
            EXPECT_TRUE(cudaStreamEndCapture(cap_stream, &graph) == cudaSuccess);
            EXPECT_TRUE(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0) == cudaSuccess);
            EXPECT_TRUE(cudaGraphLaunch(graph_exec, cap_stream) == cudaSuccess);
            EXPECT_TRUE(cudaStreamSynchronize(cap_stream) == cudaSuccess);

            ink::cuda_gguf::launch_indexer_score_topk_dpos(
                d_q, d_k, d_w, d_sc_b, d_tk_b, d_ps, T, max_comp, n_idx_head, idx_dim,
                ratio, 128u, top_k, iw_scale, 0, d_tpos, d_tmask, true);
            EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<int32_t> tk_a((size_t)T * top_k), tk_b((size_t)T * top_k);
            EXPECT_TRUE(cudaMemcpy(tk_a.data(), d_tk_a, tk_a.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(tk_b.data(), d_tk_b, tk_b.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXPECT_TRUE(tk_a == tk_b);

            int32_t ps_short[3] = {(int32_t)(32u * ratio), 0, k_main};
            for (int i = 0; i < 6; ++i) tpos[i] = ps_short[0] + rel_pos[i];
            EXPECT_TRUE(cudaMemcpy(d_ps, ps_short, 3u * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_tpos, tpos, T * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaGraphLaunch(graph_exec, cap_stream) == cudaSuccess);
            EXPECT_TRUE(cudaStreamSynchronize(cap_stream) == cudaSuccess);
            ink::cuda_gguf::launch_indexer_score_topk_dpos(
                d_q, d_k, d_w, d_sc_b, d_tk_b, d_ps, T, max_comp, n_idx_head, idx_dim,
                ratio, 128u, top_k, iw_scale, 0, d_tpos, d_tmask, true);
            EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(tk_a.data(), d_tk_a, tk_a.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(tk_b.data(), d_tk_b, tk_b.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXPECT_TRUE(tk_a == tk_b);

            cudaGraphExecDestroy(graph_exec);
            cudaGraphDestroy(graph);
            cudaStreamDestroy(cap_stream);
            cudaFree(d_q); cudaFree(d_k); cudaFree(d_w);
            cudaFree(d_sc_a); cudaFree(d_sc_b); cudaFree(d_tk_a); cudaFree(d_tk_b);
            cudaFree(d_ps); cudaFree(d_tpos); cudaFree(d_tmask);
        }

        {
            const uint32_t B = 8u;
            const uint32_t n_slots = 2u;
            const uint32_t top_k = 128u;
            const uint32_t ratio = (n_comp == 8192u) ? 4u : 1u;
            std::vector<int32_t> h_slots = {0, 1, 0, 1, 0, 1, 0, 1};
            std::vector<int32_t> h_pos = {
                (int32_t)(16u * ratio),
                (int32_t)(128u * ratio - 1u),
                (int32_t)(1024u * ratio + 3u),
                (int32_t)(4096u * ratio + 1u),
                (int32_t)(n_comp * ratio - 1u),
                (int32_t)((n_comp - 513u) * ratio),
                (int32_t)(n_comp * ratio - 1u),
                (int32_t)(64u * ratio),
            };
            std::vector<float> h_q((size_t)B * n_idx_head * idx_dim);
            std::vector<float> h_k((size_t)n_slots * max_comp * idx_dim);
            std::vector<float> h_w((size_t)B * n_idx_head);
            fill_inputs(h_q, h_k, h_w, n_comp);
            for (uint32_t idx : {17u, 64u, 4096u, n_comp - 1u}) {
                std::memcpy(h_k.data() + ((size_t)max_comp + idx) * idx_dim,
                            h_k.data() + ((size_t)max_comp + 17u) * idx_dim, idx_dim * sizeof(float));
            }
            std::vector<uint16_t> h_k_f16(h_k.size());
            for (size_t i = 0; i < h_k.size(); ++i) h_k_f16[i] = ink::ds_fp32_to_fp16_rn(h_k[i]);

            float *d_q = nullptr, *d_w = nullptr, *d_sc_a = nullptr, *d_sc_b = nullptr;
            uint16_t* d_k = nullptr;
            int32_t *d_tk_a = nullptr, *d_tk_b = nullptr, *d_slots = nullptr, *d_pos = nullptr;
            EXPECT_TRUE(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_k, h_k_f16.size() * sizeof(uint16_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_w, h_w.size() * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_sc_a, (size_t)B * max_comp * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_sc_b, (size_t)B * max_comp * sizeof(float)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_tk_a, (size_t)B * top_k * sizeof(int32_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_tk_b, (size_t)B * top_k * sizeof(int32_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_slots, B * sizeof(int32_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMalloc(&d_pos, B * sizeof(int32_t)) == cudaSuccess);

            EXPECT_TRUE(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_k, h_k_f16.data(), h_k_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_slots, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_pos, h_pos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

            ink::cuda_gguf::launch_indexer_score_topk_batched(
                d_q, d_k, d_w, d_sc_a, d_tk_a, d_slots, d_pos, B, max_comp,
                n_idx_head, idx_dim, ratio, 128u, top_k, iw_scale, 0, false);
            ink::cuda_gguf::launch_indexer_score_topk_batched(
                d_q, d_k, d_w, d_sc_b, d_tk_b, d_slots, d_pos, B, max_comp,
                n_idx_head, idx_dim, ratio, 128u, top_k, iw_scale, 0, true);
            EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

            std::vector<int32_t> tk_a((size_t)B * top_k), tk_b((size_t)B * top_k);
            EXPECT_TRUE(cudaMemcpy(tk_a.data(), d_tk_a, tk_a.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(tk_b.data(), d_tk_b, tk_b.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
            EXPECT_TRUE(tk_a == tk_b);

            cudaFree(d_q); cudaFree(d_k); cudaFree(d_w);
            cudaFree(d_sc_a); cudaFree(d_sc_b); cudaFree(d_tk_a); cudaFree(d_tk_b);
            cudaFree(d_slots); cudaFree(d_pos);
        }
    }
}

static void test_cuda_batch_prefill_comp_long_context_parity() {
    // Verify batched incremental prefill for 2 concurrent slots at pos > sliding_window
    // (and > kv_ring_cap wraparound) matches single-request prefill bit-for-bit across
    // KV FP8 ring write, comp_raw ring + comp_group_reduce, comp_kv FP8 write,
    // indexer_score_topk, and mqa_sink_comp_attn_fp8.
    constexpr uint32_t H = 32u;
    constexpr uint32_t D = 512u;
    constexpr uint32_t swa = 64u;
    constexpr uint32_t kv_ring_cap = 128u;
    constexpr uint32_t cr_ring_cap = 128u;
    constexpr uint32_t ratio = 4u;
    constexpr uint32_t topk_cap = 16u;
    constexpr uint32_t idx_heads = 4u;
    constexpr uint32_t idx_dim = 64u;
    constexpr uint32_t max_seq = 512u;
    constexpr uint32_t max_comp = max_seq / ratio + 16u;
    constexpr uint32_t n_rot = 64u;
    constexpr uint32_t n_nope = D - n_rot;
    constexpr float freq_base = 10000.0f;
    constexpr float eps = 1e-6f;
    const float attn_scale = 1.0f / std::sqrt((float)D);
    const float idx_scale = 1.0f / std::sqrt((float)(idx_dim * idx_heads));

    const uint32_t pos_r[2] = {180u, 214u};
    const uint32_t len_r[2] = {36u, 28u};
    const uint32_t off_r[2] = {0u, 36u};
    const uint32_t total_T = len_r[0] + len_r[1];

    std::vector<float> h_kv_pref[2], h_cr_pref[2], h_sc_pref[2], h_ik_pref[2];
    std::vector<float> h_kv_suf(total_T * D), h_cr_suf(total_T * D), h_sc_suf(total_T * D);
    std::vector<float> h_q_suf(total_T * H * D);
    std::vector<float> h_iq_suf(total_T * idx_heads * idx_dim), h_iw_suf(total_T * idx_heads);
    std::vector<float> h_norm_w(D), h_sinks(H);

    for (uint32_t d = 0; d < D; ++d) h_norm_w[d] = 0.9f + 0.1f * std::sin((float)d * 0.05f);
    for (uint32_t h = 0; h < H; ++h) h_sinks[h] = -0.25f + 0.015f * (float)h;
    for (int r = 0; r < 2; ++r) {
        h_kv_pref[r].resize((size_t)pos_r[r] * D);
        h_cr_pref[r].resize((size_t)pos_r[r] * D);
        h_sc_pref[r].resize((size_t)pos_r[r] * D);
        uint32_t n_blk = (pos_r[r] + len_r[r]) / ratio;
        h_ik_pref[r].resize((size_t)n_blk * idx_dim);
        for (size_t i = 0; i < h_kv_pref[r].size(); ++i) {
            h_kv_pref[r][i] = 0.22f * std::sin((float)(i + (size_t)r * 777u) * 0.011f);
            h_cr_pref[r][i] = 0.26f * std::cos((float)(i + (size_t)r * 555u) * 0.013f);
            h_sc_pref[r][i] = 0.18f * std::sin((float)(i + (size_t)r * 333u) * 0.017f);
        }
        for (size_t i = 0; i < h_ik_pref[r].size(); ++i) {
            h_ik_pref[r][i] = 0.2f * std::sin((float)(i + (size_t)r * 999u) * 0.019f);
        }
    }
    for (size_t i = 0; i < h_kv_suf.size(); ++i) {
        h_kv_suf[i] = 0.23f * std::cos((float)i * 0.015f + 0.2f);
        h_cr_suf[i] = 0.27f * std::sin((float)i * 0.019f - 0.1f);
        h_sc_suf[i] = 0.19f * std::cos((float)i * 0.021f + 0.4f);
    }
    for (size_t i = 0; i < h_q_suf.size(); ++i) h_q_suf[i] = 0.14f * std::sin((float)i * 0.007f + 0.3f);
    for (size_t i = 0; i < h_iq_suf.size(); ++i) h_iq_suf[i] = 0.17f * std::cos((float)i * 0.023f);
    for (size_t i = 0; i < h_iw_suf.size(); ++i) h_iw_suf[i] = 0.3f + 0.1f * std::sin((float)i * 0.11f);

    auto run_pipeline = [&](bool batched, std::vector<float>& out_all, std::vector<int32_t>& topk_all) {
        uint8_t *d_kv = nullptr, *d_comp_kv = nullptr;
        float *d_kv_sc = nullptr, *d_comp_sc = nullptr;
        float *d_cr_kv = nullptr, *d_cr_sc = nullptr;
        uint16_t *d_comp_ik = nullptr;
        float *d_q = nullptr, *d_kv_in = nullptr, *d_cr_in = nullptr, *d_sc_in = nullptr;
        float *d_comp_tmp = nullptr, *d_iq = nullptr, *d_iw = nullptr, *d_idx_scores = nullptr;
        float *d_norm_w = nullptr, *d_sinks = nullptr, *d_out = nullptr;
        int32_t *d_topk = nullptr;

        size_t slot_kv_elems = (size_t)kv_ring_cap * D;
        size_t slot_kv_sc_elems = (size_t)kv_ring_cap * 8u;
        size_t slot_cr_elems = (size_t)cr_ring_cap * D;
        size_t slot_comp_elems = (size_t)max_comp * D;
        size_t slot_comp_sc_elems = (size_t)max_comp * 8u;
        size_t slot_ik_elems = (size_t)max_comp * idx_dim;

        EXPECT_TRUE(cudaMalloc(&d_kv, 2u * slot_kv_elems) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_kv_sc, 2u * slot_kv_sc_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_comp_kv, 2u * slot_comp_elems) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_comp_sc, 2u * slot_comp_sc_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_cr_kv, 2u * slot_cr_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_cr_sc, 2u * slot_cr_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_comp_ik, 2u * slot_ik_elems * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_q, total_T * H * D * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_kv_in, std::max<size_t>(total_T, 256u) * D * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_cr_in, std::max<size_t>(total_T, 256u) * D * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_sc_in, std::max<size_t>(total_T, 256u) * D * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_comp_tmp, max_comp * D * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_iq, total_T * idx_heads * idx_dim * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_iw, total_T * idx_heads * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_idx_scores, total_T * (max_seq + 16u) * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_norm_w, D * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_sinks, H * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out, total_T * H * D * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_topk, total_T * topk_cap * sizeof(int32_t)) == cudaSuccess);

        EXPECT_TRUE(cudaMemset(d_kv, 0, 2u * slot_kv_elems) == cudaSuccess);
        EXPECT_TRUE(cudaMemset(d_kv_sc, 0, 2u * slot_kv_sc_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMemset(d_comp_kv, 0, 2u * slot_comp_elems) == cudaSuccess);
        EXPECT_TRUE(cudaMemset(d_comp_sc, 0, 2u * slot_comp_sc_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMemset(d_cr_kv, 0, 2u * slot_cr_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMemset(d_cr_sc, 0, 2u * slot_cr_elems * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMemset(d_out, 0, total_T * H * D * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_norm_w, h_norm_w.data(), D * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_sinks, h_sinks.data(), H * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        auto copy_ring = [&](float* dst, const float* src, uint32_t pos, uint32_t count) {
            uint32_t rem = count, p = pos, s_off = 0u;
            while (rem > 0u) {
                uint32_t dst_idx = p & (cr_ring_cap - 1u);
                uint32_t chunk = std::min(rem, cr_ring_cap - dst_idx);
                EXPECT_TRUE(cudaMemcpy(dst + (size_t)dst_idx * D, src + (size_t)s_off * D,
                                       (size_t)chunk * D * sizeof(float), cudaMemcpyDeviceToDevice) == cudaSuccess);
                p += chunk; s_off += chunk; rem -= chunk;
            }
        };

        // Populate prefix state for both slots identically in chunks <= kv_ring_cap / 2
        // (matching real prefill where T <= max_batch_tokens < kv_ring_cap, so ring slots never race).
        for (int r = 0; r < 2; ++r) {
            EXPECT_TRUE(cudaMemcpy(d_kv_in, h_kv_pref[r].data(), h_kv_pref[r].size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            ink::cuda_gguf::launch_rope_partial(d_kv_in, pos_r[r], 0u, 1u, 1u, D, n_nope, n_rot, 0u, freq_base, 0);
            for (uint32_t p = 0u; p < pos_r[r]; p += 64u) {
                uint32_t ch = std::min(64u, pos_r[r] - p);
                ink::cuda_gguf::launch_kv_write_fp8(d_kv_in + (size_t)p * D, d_kv + (size_t)r * slot_kv_elems,
                                                    d_kv_sc + (size_t)r * slot_kv_sc_elems,
                                                    ch, p, D, 0, kv_ring_cap);
            }
            EXPECT_TRUE(cudaMemcpy(d_cr_in, h_cr_pref[r].data(), h_cr_pref[r].size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_sc_in, h_sc_pref[r].data(), h_sc_pref[r].size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
            for (uint32_t p = 0u; p < pos_r[r]; p += 64u) {
                uint32_t ch = std::min(64u, pos_r[r] - p);
                copy_ring(d_cr_kv + (size_t)r * slot_cr_elems, d_cr_in + (size_t)p * D, p, ch);
                copy_ring(d_cr_sc + (size_t)r * slot_cr_elems, d_sc_in + (size_t)p * D, p, ch);
                uint32_t fb = p / ratio;
                uint32_t tb = (p + ch) / ratio;
                if (tb > fb) {
                    uint32_t nb = tb - fb;
                    ink::cuda_gguf::launch_comp_group_reduce(
                        d_cr_kv + (size_t)r * slot_cr_elems, d_cr_sc + (size_t)r * slot_cr_elems,
                        d_norm_w, d_comp_tmp, nb, ratio, D, eps, 0, fb * ratio, cr_ring_cap);
                    ink::cuda_gguf::launch_rope_partial(d_comp_tmp, nb, fb * ratio, ratio, 1u, D, n_nope, n_rot, 0u, freq_base, 0);
                    ink::cuda_gguf::launch_kv_write_fp8(d_comp_tmp, d_comp_kv + (size_t)r * slot_comp_elems,
                                                        d_comp_sc + (size_t)r * slot_comp_sc_elems, nb, fb, D, 0);
                }
            }
            std::vector<uint16_t> h_ik_f16(h_ik_pref[r].size());
            for (size_t i = 0; i < h_ik_pref[r].size(); ++i) h_ik_f16[i] = ink::ds_fp32_to_fp16_rn(h_ik_pref[r][i]);
            EXPECT_TRUE(cudaMemcpy(d_comp_ik + (size_t)r * slot_ik_elems, h_ik_f16.data(),
                                   h_ik_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);
        }

        // Load suffix inputs
        EXPECT_TRUE(cudaMemcpy(d_q, h_q_suf.data(), h_q_suf.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_kv_in, h_kv_suf.data(), h_kv_suf.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_cr_in, h_cr_suf.data(), h_cr_suf.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_sc_in, h_sc_suf.data(), h_sc_suf.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_iq, h_iq_suf.data(), h_iq_suf.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_iw, h_iw_suf.data(), h_iw_suf.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

        if (batched) {
            // Mirror bp.active order: all slots KV write -> all slots comp_raw copy -> all slots comp_group_reduce
            // -> all slots indexer_score_topk -> all slots mqa_sink_comp_attn_fp8
            for (int r = 0; r < 2; ++r) {
                float* q_r = d_q + (size_t)off_r[r] * H * D;
                float* kv_r = d_kv_in + (size_t)off_r[r] * D;
                ink::cuda_gguf::launch_rope_partial(q_r, len_r[r], pos_r[r], 1u, H, D, n_nope, n_rot, 0u, freq_base, 0);
                ink::cuda_gguf::launch_rope_partial(kv_r, len_r[r], pos_r[r], 1u, 1u, D, n_nope, n_rot, 0u, freq_base, 0);
                ink::cuda_gguf::launch_kv_write_fp8(kv_r, d_kv + (size_t)r * slot_kv_elems,
                                                    d_kv_sc + (size_t)r * slot_kv_sc_elems,
                                                    len_r[r], pos_r[r], D, 0, kv_ring_cap);
            }
            for (int r = 0; r < 2; ++r) {
                copy_ring(d_cr_kv + (size_t)r * slot_cr_elems, d_cr_in + (size_t)off_r[r] * D, pos_r[r], len_r[r]);
                copy_ring(d_cr_sc + (size_t)r * slot_cr_elems, d_sc_in + (size_t)off_r[r] * D, pos_r[r], len_r[r]);
            }
            for (int r = 0; r < 2; ++r) {
                uint32_t total_comp = (pos_r[r] + len_r[r]) / ratio;
                uint32_t first_blk = pos_r[r] / ratio;
                uint32_t n_new = total_comp - first_blk;
                ink::cuda_gguf::launch_comp_group_reduce(
                    d_cr_kv + (size_t)r * slot_cr_elems, d_cr_sc + (size_t)r * slot_cr_elems,
                    d_norm_w, d_comp_tmp, n_new, ratio, D, eps, 0, first_blk * ratio, cr_ring_cap);
                ink::cuda_gguf::launch_rope_partial(d_comp_tmp, n_new, first_blk * ratio, ratio, 1u, D, n_nope, n_rot, 0u, freq_base, 0);
                ink::cuda_gguf::launch_kv_write_fp8(d_comp_tmp, d_comp_kv + (size_t)r * slot_comp_elems,
                                                    d_comp_sc + (size_t)r * slot_comp_sc_elems, n_new, first_blk, D, 0);
            }
            for (int r = 0; r < 2; ++r) {
                uint32_t total_comp = (pos_r[r] + len_r[r]) / ratio;
                ink::cuda_gguf::launch_indexer_score_topk(
                    d_iq + (size_t)off_r[r] * idx_heads * idx_dim,
                    d_comp_ik + (size_t)r * slot_ik_elems,
                    d_iw + (size_t)off_r[r] * idx_heads,
                    d_idx_scores, d_topk + (size_t)off_r[r] * topk_cap,
                    len_r[r], pos_r[r], total_comp, max_seq + 1u,
                    idx_heads, idx_dim, ratio, swa, topk_cap, idx_scale, 0);
            }
            for (int r = 0; r < 2; ++r) {
                float* q_r = d_q + (size_t)off_r[r] * H * D;
                float* o_r = d_out + (size_t)off_r[r] * H * D;
                ink::cuda_gguf::launch_mqa_sink_comp_attn_fp8(
                    q_r, d_kv + (size_t)r * slot_kv_elems, d_kv_sc + (size_t)r * slot_kv_sc_elems,
                    d_comp_kv + (size_t)r * slot_comp_elems, d_comp_sc + (size_t)r * slot_comp_sc_elems,
                    d_topk + (size_t)off_r[r] * topk_cap, d_sinks, o_r,
                    len_r[r], pos_r[r], H, D, swa, topk_cap, attn_scale, 0,
                    0u, freq_base, nullptr, nullptr, kv_ring_cap);
                ink::cuda_gguf::launch_rope_partial(o_r, len_r[r], pos_r[r], 1u, H, D, n_nope, n_rot, 1u, freq_base, 0);
            }
        } else {
            // Single-request prefill independently for each slot
            for (int r = 0; r < 2; ++r) {
                float* q_r = d_q + (size_t)off_r[r] * H * D;
                float* kv_r = d_kv_in + (size_t)off_r[r] * D;
                float* o_r = d_out + (size_t)off_r[r] * H * D;
                ink::cuda_gguf::launch_rope_partial(q_r, len_r[r], pos_r[r], 1u, H, D, n_nope, n_rot, 0u, freq_base, 0);
                ink::cuda_gguf::launch_rope_partial(kv_r, len_r[r], pos_r[r], 1u, 1u, D, n_nope, n_rot, 0u, freq_base, 0);
                ink::cuda_gguf::launch_kv_write_fp8(kv_r, d_kv + (size_t)r * slot_kv_elems,
                                                    d_kv_sc + (size_t)r * slot_kv_sc_elems,
                                                    len_r[r], pos_r[r], D, 0, kv_ring_cap);
                copy_ring(d_cr_kv + (size_t)r * slot_cr_elems, d_cr_in + (size_t)off_r[r] * D, pos_r[r], len_r[r]);
                copy_ring(d_cr_sc + (size_t)r * slot_cr_elems, d_sc_in + (size_t)off_r[r] * D, pos_r[r], len_r[r]);
                uint32_t total_comp = (pos_r[r] + len_r[r]) / ratio;
                uint32_t first_blk = pos_r[r] / ratio;
                uint32_t n_new = total_comp - first_blk;
                ink::cuda_gguf::launch_comp_group_reduce(
                    d_cr_kv + (size_t)r * slot_cr_elems, d_cr_sc + (size_t)r * slot_cr_elems,
                    d_norm_w, d_comp_tmp, n_new, ratio, D, eps, 0, first_blk * ratio, cr_ring_cap);
                ink::cuda_gguf::launch_rope_partial(d_comp_tmp, n_new, first_blk * ratio, ratio, 1u, D, n_nope, n_rot, 0u, freq_base, 0);
                ink::cuda_gguf::launch_kv_write_fp8(d_comp_tmp, d_comp_kv + (size_t)r * slot_comp_elems,
                                                    d_comp_sc + (size_t)r * slot_comp_sc_elems, n_new, first_blk, D, 0);
                ink::cuda_gguf::launch_indexer_score_topk(
                    d_iq + (size_t)off_r[r] * idx_heads * idx_dim,
                    d_comp_ik + (size_t)r * slot_ik_elems,
                    d_iw + (size_t)off_r[r] * idx_heads,
                    d_idx_scores, d_topk + (size_t)off_r[r] * topk_cap,
                    len_r[r], pos_r[r], total_comp, max_seq + 1u,
                    idx_heads, idx_dim, ratio, swa, topk_cap, idx_scale, 0);
                ink::cuda_gguf::launch_mqa_sink_comp_attn_fp8(
                    q_r, d_kv + (size_t)r * slot_kv_elems, d_kv_sc + (size_t)r * slot_kv_sc_elems,
                    d_comp_kv + (size_t)r * slot_comp_elems, d_comp_sc + (size_t)r * slot_comp_sc_elems,
                    d_topk + (size_t)off_r[r] * topk_cap, d_sinks, o_r,
                    len_r[r], pos_r[r], H, D, swa, topk_cap, attn_scale, 0,
                    0u, freq_base, nullptr, nullptr, kv_ring_cap);
                ink::cuda_gguf::launch_rope_partial(o_r, len_r[r], pos_r[r], 1u, H, D, n_nope, n_rot, 1u, freq_base, 0);
            }
        }

        EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);
        out_all.resize(total_T * H * D);
        topk_all.resize(total_T * topk_cap);
        EXPECT_TRUE(cudaMemcpy(out_all.data(), d_out, out_all.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(topk_all.data(), d_topk, topk_all.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);

        cudaFree(d_kv); cudaFree(d_kv_sc); cudaFree(d_comp_kv); cudaFree(d_comp_sc);
        cudaFree(d_cr_kv); cudaFree(d_cr_sc); cudaFree(d_comp_ik);
        cudaFree(d_q); cudaFree(d_kv_in); cudaFree(d_cr_in); cudaFree(d_sc_in);
        cudaFree(d_comp_tmp); cudaFree(d_iq); cudaFree(d_iw); cudaFree(d_idx_scores);
        cudaFree(d_norm_w); cudaFree(d_sinks); cudaFree(d_out); cudaFree(d_topk);
    };

    std::vector<float> out_single, out_batched;
    std::vector<int32_t> topk_single, topk_batched;
    run_pipeline(false, out_single, topk_single);
    run_pipeline(true, out_batched, topk_batched);

    EXPECT_TRUE(topk_single == topk_batched);
    float max_diff = 0.0f;
    bool any_nan = false;
    for (size_t i = 0; i < out_single.size(); ++i) {
        if (!std::isfinite(out_single[i]) || !std::isfinite(out_batched[i])) any_nan = true;
        max_diff = std::max(max_diff, std::fabs(out_single[i] - out_batched[i]));
    }
    if (any_nan || max_diff != 0.0f) {
        size_t bad_i = 0;
        for (size_t i = 0; i < out_single.size(); ++i) {
            if (std::fabs(out_single[i] - out_batched[i]) == max_diff) { bad_i = i; break; }
        }
        size_t bad_t = bad_i / (H * D);
        size_t bad_h = (bad_i / D) % H;
        size_t bad_d = bad_i % D;
        fprintf(stderr, "  [batch_prefill_comp] any_nan=%d max_diff=%.6g at t=%zu h=%zu d=%zu single=%.6g batched=%.6g\n",
                (int)any_nan, max_diff, bad_t, bad_h, bad_d, out_single[bad_i], out_batched[bad_i]);
    }
    EXPECT_TRUE(!any_nan);
    EXPECT_TRUE(max_diff == 0.0f);
}

static void test_cuda_batch_verify_accept_and_ragged_dspark_kv_commit_parity() {
    constexpr uint32_t S = 4u;
    constexpr uint32_t next_L = 5u;
    constexpr uint32_t n_swa = 8u;
    constexpr uint32_t head_dim = 64u;
    constexpr uint32_t max_slots = 4u;
    constexpr int32_t mask_tok = 99999;

    // 4 mixed-length sequences: L = {2, 5, 3, 6}, total = 16
    const int32_t h_offs[4] = {0, 2, 7, 10};
    const int32_t h_lens[4] = {2, 5, 3, 6};
    const int32_t h_slots[4] = {2, 0, 3, 1};
    const int32_t h_start_pos[4] = {3, 6, 1, 5}; // slots 0 and 1 wrap around n_swa=8!
    constexpr uint32_t total = 16u;
    constexpr uint32_t max_L = 6u;

    int32_t h_verify_in[total] = {
        // s=0 (L=2, k=1): 0 accepted
        10, 11,
        // s=1 (L=5, k=4): 2 accepted
        20, 21, 22, 23, 24,
        // s=2 (L=3, k=2): full 2 accepted
        30, 31, 32,
        // s=3 (L=6, k=5): 4 accepted
        40, 41, 42, 43, 44, 45
    };
    int32_t h_verify_out[total] = {
        // s=0: mismatch at j=0 -> acc=0, emitted=1, next_anchor=100
        100, 101,
        // s=1: match j=0,1 (21,22), mismatch j=2 -> acc=2, emitted=3, next_anchor=200
        21, 22, 200, 201, 202,
        // s=2: match j=0,1 (31,32) -> acc=2, emitted=3, next_anchor=300
        31, 32, 300,
        // s=3: match j=0..3 (41..44), mismatch j=4 -> acc=4, emitted=5, next_anchor=400
        41, 42, 43, 44, 400, 401
    };

    int32_t h_seq_meta[32] = {};
    for (uint32_t s = 0; s < S; ++s) {
        h_seq_meta[s] = h_offs[s];
        h_seq_meta[8 + s] = h_lens[s];
        h_seq_meta[16 + s] = h_slots[s];
        h_seq_meta[24 + s] = h_start_pos[s];
    }

    std::vector<float> h_src_kv((size_t)total * head_dim);
    for (uint32_t r = 0; r < total; ++r) {
        for (uint32_t d = 0; d < head_dim; ++d) {
            h_src_kv[(size_t)r * head_dim + d] = (float)(r * 100u + d) + 0.25f;
        }
    }
    const float kSentinel = -999.0f;
    std::vector<float> h_kv_ring_ref((size_t)max_slots * n_swa * head_dim, kSentinel);

    int32_t ref_emitted[S] = {};
    int32_t ref_batch_slots[24] = {};
    int32_t ref_batch_pos[S * next_L] = {};
    int32_t ref_markov[S * (next_L + 1)] = {};
    int32_t ref_embed[S * next_L] = {};
    for (uint32_t s = 0; s < S; ++s) {
        int off = h_offs[s];
        int k = h_lens[s] - 1;
        int acc = 0;
        for (int j = 0; j < k; ++j) {
            if (h_verify_out[off + j] == h_verify_in[off + j + 1]) ++acc;
            else break;
        }
        int emitted = acc + 1;
        int next_anchor = h_verify_out[off + acc];
        int next_pos = h_start_pos[s] + emitted;
        ref_emitted[s] = emitted;
        ref_batch_slots[s] = h_slots[s];
        ref_batch_slots[16 + s] = next_pos;
        ref_markov[s * (next_L + 1)] = next_anchor;
        for (uint32_t i = 0; i < next_L; ++i) {
            ref_batch_pos[s * next_L + i] = next_pos + (int32_t)i;
            ref_embed[s * next_L + i] = (i == 0u) ? next_anchor : mask_tok;
            ref_markov[s * (next_L + 1) + i + 1u] = 0;
        }
        for (int t = 0; t < emitted; ++t) {
            uint32_t r = (uint32_t)(h_start_pos[s] + t) % n_swa;
            for (uint32_t d = 0; d < head_dim; ++d) {
                h_kv_ring_ref[((size_t)h_slots[s] * n_swa + r) * head_dim + d] =
                    h_src_kv[(size_t)(off + t) * head_dim + d];
            }
        }
    }

    int32_t *d_vin = nullptr, *d_vout = nullptr, *d_meta = nullptr, *d_emit = nullptr;
    int32_t *d_bslots = nullptr, *d_bpos = nullptr, *d_mt = nullptr, *d_emb = nullptr;
    float *d_src_kv = nullptr, *d_ring = nullptr;
    cudaMalloc(&d_vin, total * sizeof(int32_t));
    cudaMalloc(&d_vout, total * sizeof(int32_t));
    cudaMalloc(&d_meta, 32 * sizeof(int32_t));
    cudaMalloc(&d_emit, 16 * sizeof(int32_t));
    cudaMalloc(&d_bslots, 24 * sizeof(int32_t));
    cudaMalloc(&d_bpos, S * next_L * sizeof(int32_t));
    cudaMalloc(&d_mt, S * (next_L + 1) * sizeof(int32_t));
    cudaMalloc(&d_emb, S * next_L * sizeof(int32_t));
    cudaMalloc(&d_src_kv, h_src_kv.size() * sizeof(float));
    cudaMalloc(&d_ring, h_kv_ring_ref.size() * sizeof(float));

    std::vector<float> h_ring_init(h_kv_ring_ref.size(), kSentinel);
    cudaMemcpy(d_vin, h_verify_in, total * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vout, h_verify_out, total * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_meta, h_seq_meta, 32 * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemset(d_bslots, 0, 24 * sizeof(int32_t));
    cudaMemset(d_mt, 0x7f, S * (next_L + 1) * sizeof(int32_t));
    cudaMemcpy(d_src_kv, h_src_kv.data(), h_src_kv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ring, h_ring_init.data(), h_ring_init.size() * sizeof(float), cudaMemcpyHostToDevice);

    ink::cuda_gguf::launch_batch_verify_accept_prepare_draft(
        d_vin, d_vout, d_meta, d_emit, d_bslots, d_bpos, d_mt, d_emb, S, next_L, mask_tok, 0);
    ink::cuda_gguf::launch_dspark_kv_ring_write_ragged_dcount(
        d_src_kv, d_ring, d_meta, d_emit, S, max_L, n_swa, head_dim, 0);
    EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

    int32_t got_emit[S] = {}, got_bslots[24] = {}, got_bpos[S * next_L] = {};
    int32_t got_mt[S * (next_L + 1)] = {}, got_emb[S * next_L] = {};
    std::vector<float> got_ring(h_kv_ring_ref.size());
    cudaMemcpy(got_emit, d_emit, S * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_bslots, d_bslots, 24 * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_bpos, d_bpos, S * next_L * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_mt, d_mt, S * (next_L + 1) * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_emb, d_emb, S * next_L * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_ring.data(), d_ring, got_ring.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (uint32_t s = 0; s < S; ++s) {
        EXPECT_TRUE(got_emit[s] == ref_emitted[s]);
        EXPECT_TRUE(got_bslots[s] == ref_batch_slots[s]);
        EXPECT_TRUE(got_bslots[16 + s] == ref_batch_slots[16 + s]);
    }
    for (uint32_t i = 0; i < S * next_L; ++i) {
        EXPECT_TRUE(got_bpos[i] == ref_batch_pos[i]);
        EXPECT_TRUE(got_emb[i] == ref_embed[i]);
    }
    for (uint32_t i = 0; i < S * (next_L + 1); ++i) {
        EXPECT_TRUE(got_mt[i] == ref_markov[i]);
    }
    for (size_t i = 0; i < h_kv_ring_ref.size(); ++i) {
        EXPECT_TRUE(got_ring[i] == h_kv_ring_ref[i]);
    }

    cudaFree(d_vin); cudaFree(d_vout); cudaFree(d_meta); cudaFree(d_emit);
    cudaFree(d_bslots); cudaFree(d_bpos); cudaFree(d_mt); cudaFree(d_emb);
    cudaFree(d_src_kv); cudaFree(d_ring);
}

static void test_cuda_cold_moe_remap_ids_3tier() {
    constexpr uint32_t E = 32u;
    constexpr uint32_t n_hot = 24u;
    constexpr uint32_t dyn_slots = 4u;
    constexpr uint32_t n_slots = 8u;

    // Static hot: [0..23] -> [0..23]
    // Dynamically cached cold: expert 24 -> dyn 0 (slot 24), expert 25 -> dyn 3 (slot 27)
    // Uncached cold: [26..31] -> -1
    std::vector<int32_t> h_dir(E, -1);
    for (uint32_t e = 0u; e < n_hot; ++e) h_dir[e] = static_cast<int32_t>(e);
    h_dir[24] = static_cast<int32_t>(n_hot + 0u);
    h_dir[25] = static_cast<int32_t>(n_hot + 3u);

    int32_t* d_dir = nullptr;
    int32_t* d_topk = nullptr;
    int32_t* d_hot_out = nullptr;
    int32_t* d_dyn_out = nullptr;
    uint32_t* d_miss_flag = nullptr;
    uint32_t* d_dyn_hits = nullptr;
    uint32_t* d_slot_hits = nullptr;
    uint64_t* d_layer_hits = nullptr;
    cudaMalloc(&d_dir, E * sizeof(int32_t));
    cudaMalloc(&d_topk, n_slots * sizeof(int32_t));
    cudaMalloc(&d_hot_out, n_slots * sizeof(int32_t));
    cudaMalloc(&d_dyn_out, n_slots * sizeof(int32_t));
    cudaMalloc(&d_miss_flag, sizeof(uint32_t));
    cudaMalloc(&d_dyn_hits, sizeof(uint32_t));
    cudaMalloc(&d_slot_hits, dyn_slots * sizeof(uint32_t));
    cudaMalloc(&d_layer_hits, E * sizeof(uint64_t));
    cudaMemcpy(d_dir, h_dir.data(), E * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Case 1: Mix of static hot + dynamically cached cold experts -> ZERO miss flag!
    const int32_t h_topk_hit[n_slots] = {0, 5, 24, 12, 25, 24, 23, -1};
    cudaMemcpy(d_topk, h_topk_hit, sizeof(h_topk_hit), cudaMemcpyHostToDevice);
    cudaMemset(d_miss_flag, 0, sizeof(uint32_t));
    cudaMemset(d_dyn_hits, 0, sizeof(uint32_t));
    cudaMemset(d_slot_hits, 0, dyn_slots * sizeof(uint32_t));
    cudaMemset(d_layer_hits, 0, E * sizeof(uint64_t));

    ink::cuda_gguf::launch_cold_moe_remap_ids(
        d_topk, d_dir, d_hot_out, d_miss_flag, d_layer_hits,
        n_slots, E, nullptr, d_dyn_out, n_hot, d_dyn_hits, d_slot_hits);
    cudaDeviceSynchronize();

    int32_t got_hot[n_slots]{};
    int32_t got_dyn[n_slots]{};
    uint32_t got_miss = 99u;
    uint32_t got_dhits = 0u;
    uint32_t got_shits[dyn_slots]{};
    uint64_t got_lhits[E]{};
    cudaMemcpy(got_hot, d_hot_out, sizeof(got_hot), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_dyn, d_dyn_out, sizeof(got_dyn), cudaMemcpyDeviceToHost);
    cudaMemcpy(&got_miss, d_miss_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&got_dhits, d_dyn_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_shits, d_slot_hits, sizeof(got_shits), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_lhits, d_layer_hits, sizeof(got_lhits), cudaMemcpyDeviceToHost);

    const int32_t exp_hot1[n_slots] = {0, 5, -1, 12, -1, -1, 23, -1};
    const int32_t exp_dyn1[n_slots] = {-1, -1, 0, -1, 3, 0, -1, -1};
    for (uint32_t i = 0u; i < n_slots; ++i) {
        EXPECT_TRUE(got_hot[i] == exp_hot1[i]);
        EXPECT_TRUE(got_dyn[i] == exp_dyn1[i]);
    }
    EXPECT_TRUE(got_miss == 0u);
    EXPECT_TRUE(got_dhits == 3u);
    EXPECT_TRUE(got_shits[0] == 2u);
    EXPECT_TRUE(got_shits[1] == 0u);
    EXPECT_TRUE(got_shits[2] == 0u);
    EXPECT_TRUE(got_shits[3] == 1u);
    EXPECT_TRUE(got_lhits[24] == 2ull);
    EXPECT_TRUE(got_lhits[25] == 1ull);
    EXPECT_TRUE(got_lhits[0] == 1ull);

    // Case 2: Uncached cold expert (28 -> -1) sets miss flag while preserving hot/dyn mappings.
    const int32_t h_topk_miss[n_slots] = {1, 24, 28, 25, 3, 31, 24, 7};
    cudaMemcpy(d_topk, h_topk_miss, sizeof(h_topk_miss), cudaMemcpyHostToDevice);
    cudaMemset(d_miss_flag, 0, sizeof(uint32_t));
    cudaMemset(d_dyn_hits, 0, sizeof(uint32_t));
    cudaMemset(d_slot_hits, 0, dyn_slots * sizeof(uint32_t));

    ink::cuda_gguf::launch_cold_moe_remap_ids(
        d_topk, d_dir, d_hot_out, d_miss_flag, nullptr,
        n_slots, E, nullptr, d_dyn_out, n_hot, d_dyn_hits, d_slot_hits);
    cudaDeviceSynchronize();

    cudaMemcpy(got_hot, d_hot_out, sizeof(got_hot), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_dyn, d_dyn_out, sizeof(got_dyn), cudaMemcpyDeviceToHost);
    cudaMemcpy(&got_miss, d_miss_flag, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(&got_dhits, d_dyn_hits, sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(got_shits, d_slot_hits, sizeof(got_shits), cudaMemcpyDeviceToHost);

    const int32_t exp_hot2[n_slots] = {1, -1, -1, -1, 3, -1, -1, 7};
    const int32_t exp_dyn2[n_slots] = {-1, 0, -1, 3, -1, -1, 0, -1};
    for (uint32_t i = 0u; i < n_slots; ++i) {
        EXPECT_TRUE(got_hot[i] == exp_hot2[i]);
        EXPECT_TRUE(got_dyn[i] == exp_dyn2[i]);
    }
    EXPECT_TRUE(got_miss == 1u);
    EXPECT_TRUE(got_dhits == 3u);
    EXPECT_TRUE(got_shits[0] == 2u);
    EXPECT_TRUE(got_shits[3] == 1u);

    cudaFree(d_dir); cudaFree(d_topk); cudaFree(d_hot_out); cudaFree(d_dyn_out);
    cudaFree(d_miss_flag); cudaFree(d_dyn_hits); cudaFree(d_slot_hits); cudaFree(d_layer_hits);
}

static void test_cuda_indexer_tiled2d_longctx_paged_parity() {
    auto run_case = [](uint32_t T, uint32_t start_pos, uint32_t ratio, uint32_t n_idx_head, bool paged) {
        const uint32_t idx_dim = 128u;
        const uint32_t top_k = 512u;
        const uint32_t swa = 128u;
        const uint32_t n_comp = (start_pos + T) / ratio;
        const uint32_t max_comp = n_comp + 16u;
        const uint32_t epb = paged ? (64u / ratio) : 0u;
        const uint32_t n_blocks = paged ? ((n_comp + epb - 1u) / epb) : 0u;
        const uint32_t phys_rows = paged ? (n_blocks * epb) : n_comp;
        const float iw_scale = 1.0f / std::sqrt((float)(idx_dim * n_idx_head));

        std::vector<float> h_q((size_t)T * n_idx_head * idx_dim);
        std::vector<float> h_w((size_t)T * n_idx_head);
        std::vector<uint16_t> h_k((size_t)phys_rows * idx_dim);
        std::vector<int32_t> h_bt(n_blocks);

        uint32_t rng = 0x12345678u ^ (ratio << 8) ^ (paged ? 0x55u : 0u) ^ T;
        auto next_f = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            return ((float)((rng >> 8) & 0xFFFFu) / 32768.0f) - 1.0f;
        };
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = next_f() * 0.5f;
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = next_f() * 0.25f + 0.1f;
        for (size_t i = 0; i < h_k.size(); ++i) {
            __half hv = __float2half(next_f() * 0.5f);
            std::memcpy(&h_k[i], &hv, sizeof(uint16_t));
        }
        for (uint32_t b = 0u; b < n_blocks; ++b) {
            h_bt[b] = (int32_t)((b * 37u + 13u) % n_blocks);
        }
        if (paged && n_blocks > 1u) {
            std::vector<int32_t> perm(n_blocks);
            for (uint32_t b = 0u; b < n_blocks; ++b) perm[b] = (int32_t)b;
            for (uint32_t b = n_blocks - 1u; b > 0u; --b) {
                rng = rng * 1664525u + 1013904223u;
                std::swap(perm[b], perm[rng % (b + 1u)]);
            }
            h_bt = perm;
        }

        float *d_q = nullptr, *d_w = nullptr, *d_scores = nullptr;
        uint16_t* d_k = nullptr;
        int32_t *d_out_ref = nullptr, *d_out_opt = nullptr, *d_bt = nullptr;
        EXPECT_TRUE(cudaMalloc(&d_q, h_q.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_w, h_w.size() * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_k, h_k.size() * sizeof(uint16_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_scores, (size_t)T * max_comp * sizeof(float)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out_ref, (size_t)T * top_k * sizeof(int32_t)) == cudaSuccess);
        EXPECT_TRUE(cudaMalloc(&d_out_opt, (size_t)T * top_k * sizeof(int32_t)) == cudaSuccess);
        if (paged) {
            EXPECT_TRUE(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)) == cudaSuccess);
            EXPECT_TRUE(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);
        }
        EXPECT_TRUE(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

        ink::cuda_gguf::launch_indexer_score_topk(
            d_q, d_k, d_w, d_scores, d_out_ref,
            T, start_pos, n_comp, max_comp, n_idx_head, idx_dim, ratio, swa, top_k, iw_scale, 0,
            true, d_bt, epb);
        ink::cuda_gguf::launch_indexer_score_topk(
            d_q, d_k, d_w, d_scores, d_out_opt,
            T, start_pos, n_comp, max_comp, n_idx_head, idx_dim, ratio, swa, top_k, iw_scale, 0,
            false, d_bt, epb);
        EXPECT_TRUE(cudaDeviceSynchronize() == cudaSuccess);

        std::vector<int32_t> h_ref((size_t)T * top_k);
        std::vector<int32_t> h_opt((size_t)T * top_k);
        EXPECT_TRUE(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(cudaMemcpy(h_opt.data(), d_out_opt, h_opt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        EXPECT_TRUE(h_ref == h_opt);

        cudaFree(d_q); cudaFree(d_w); cudaFree(d_k); cudaFree(d_scores);
        cudaFree(d_out_ref); cudaFree(d_out_opt);
        if (d_bt) cudaFree(d_bt);
    };

    run_case(32u, 8192u, 1u, 32u, false);
    run_case(32u, 8192u, 1u, 32u, true);
    run_case(32u, 16384u, 2u, 32u, true);
    run_case(48u, 4096u, 1u, 64u, true);
    run_case(16u, 500u, 1u, 32u, true);
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        fprintf(stderr, "No CUDA device available\n");
        return 1;
    }
    printf("GGUF CUDA kernel tests on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);
    run_test("test_cuda_gguf_gemv_q8_0", test_cuda_gguf_gemv_q8_0);
    run_test("test_cuda_gguf_gemv_iq1_s_and_iq2_xxs", test_cuda_gguf_gemv_iq1_s_and_iq2_xxs);
    run_test("test_cuda_moe_indexed_and_down_accum_iq1_s", test_cuda_moe_indexed_and_down_accum_iq1_s);
    run_test("test_cuda_mqa_sink_prefill_tc", test_cuda_mqa_sink_prefill_tc);
    run_test("test_cuda_mqa_flash_prefill_multitoken_parity", test_cuda_mqa_flash_prefill_multitoken_parity);
    run_test("test_cuda_bf16_conversions", test_cuda_bf16_conversions);
    run_test("test_cuda_rmsnorm_inv_parity", test_cuda_rmsnorm_inv_parity);
    run_test("test_cuda_hc_pre_post_parity", test_cuda_hc_pre_post_parity);
    run_test("test_cuda_hc_post_rmsnorm_inv_bf16_parity", test_cuda_hc_post_rmsnorm_inv_bf16_parity);
    run_test("test_cuda_hc_post_bf16_sub_parity", test_cuda_hc_post_bf16_sub_parity);
    run_test("test_cuda_indexer_score_topk_prefill_mma", test_cuda_indexer_score_topk_prefill_mma);
    run_test("test_cuda_indexer_score_topk_multicta_parity", test_cuda_indexer_score_topk_multicta_parity);
    run_test("test_cuda_router_top_p_pruning", test_cuda_router_top_p_pruning);
    run_test("test_cuda_kv_norm_rope_write_and_splitkv_mqa_parity", test_cuda_kv_norm_rope_write_and_splitkv_mqa_parity);
    run_test("test_cuda_hc_post_rmsnorm_inv_hc_fn_bf16_parity", test_cuda_hc_post_rmsnorm_inv_hc_fn_bf16_parity);
    run_test("test_cuda_mqa_flash_prefill_wo_a_hadamard_parity", test_cuda_mqa_flash_prefill_wo_a_hadamard_parity);
    run_test("test_cuda_fp8_kv_and_verify_chain_parity", test_cuda_fp8_kv_and_verify_chain_parity);
    run_test("test_cuda_gemv_xbf16_hc_mixes_parity", test_cuda_gemv_xbf16_hc_mixes_parity);
    run_test("test_cuda_tree_mask_mqa_parity", test_cuda_tree_mask_mqa_parity);
    run_test("test_cuda_tree_comp_kv_and_indexer", test_cuda_tree_comp_kv_and_indexer);
    run_test("test_cuda_kv_and_comp_raw_ring_wraparound", test_cuda_kv_and_comp_raw_ring_wraparound);
    run_test("test_cuda_ds_slot_state_export_import_roundtrip", test_cuda_ds_slot_state_export_import_roundtrip);
    run_test("test_cuda_batch_prefill_comp_long_context_parity", test_cuda_batch_prefill_comp_long_context_parity);
    run_test("test_cuda_batch_verify_accept_and_ragged_dspark_kv_commit_parity", test_cuda_batch_verify_accept_and_ragged_dspark_kv_commit_parity);
    run_test("test_cuda_cold_moe_remap_ids_3tier", test_cuda_cold_moe_remap_ids_3tier);
    run_test("test_cuda_indexer_tiled2d_longctx_paged_parity", test_cuda_indexer_tiled2d_longctx_paged_parity);
    printf("GGUF CUDA kernel tests: %d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
