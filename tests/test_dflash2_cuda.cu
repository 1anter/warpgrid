#include "../src/bf16x.hpp"
#include "../src/cpu_moe.hpp"
#include "models/inkling/cuda/dspark.hpp"
#include "models/inkling/cuda/kernels.cuh"
#include "models/inkling/cuda/quant_q3_q2.cuh"
#include "sealkv.cuh"
#include "../src/tier_manager.hpp"
#include "../src/tp_comm.hpp"
#include "models/inkling/cuda/vision.hpp"
#include "models/qwen4/cuda/kernels.cuh"
#include "metal/metal_smallbox.hpp"
#include "../src/qwen4_expert_stream.hpp"
#include "dflash2/config.hpp"
#include "dflash2/cuda/kernels.cuh"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unistd.h>
#if defined(__linux__) && defined(__aarch64__)
#include <sys/auxv.h>
#endif
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cublasLt.h>
#include <initializer_list>
#include <numeric>
#include <thread>
#include <vector>

static int g_passed = 0;
static int g_failed = 0;
static int g_skipped = 0;

static bool test_device_is_blackwell() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            cached = (maj >= 10) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached != 0;
}

static bool test_device_has_fp8_tc() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, maj = 0, min = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
            cached = (maj > 8 || (maj == 8 && min >= 9)) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached != 0;
}

static void run_blackwell_test(const char* name, void (*fn)()) {
    if (!test_device_is_blackwell()) {
        ++g_skipped;
        printf("[SKIP] %s (requires sm_100+ Blackwell)\n", name);
        return;
    }
    int before = g_failed;
    fn();
    if (g_failed == before) {
        ++g_passed;
        printf("[PASS] %s\n", name);
    } else {
        printf("[FAIL] %s\n", name);
    }
}

#define EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
        return; \
    } \
} while (0)

#define CHECK_CUDA_TEST(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA FAIL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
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

static void test_dflash2_concat_taps() {
    const int T = 4;
    const int D = 64;
    const int stride = 8 * D;
    std::vector<__nv_bfloat16> h_aux(4 * stride);
    for (size_t i = 0; i < h_aux.size(); ++i) {
        h_aux[i] = __float2bfloat16(sinf((float)i * 0.013f));
    }

    __nv_bfloat16 *d_aux = nullptr, *d_out = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_aux, h_aux.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, (size_t)T * 4 * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMemcpy(d_aux, h_aux.data(), h_aux.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    ink::launch_dflash2_concat_taps(d_aux, stride, d_out, T, D, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out((size_t)T * 4 * D);
    CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    cudaFree(d_aux);
    cudaFree(d_out);

    for (int t = 0; t < T; ++t) {
        for (int tap = 0; tap < 4; ++tap) {
            for (int d = 0; d < D; ++d) {
                float got = __bfloat162float(h_out[(size_t)t * 4 * D + tap * D + d]);
                float ref = __bfloat162float(h_aux[(size_t)tap * stride + t * D + d]);
                EXPECT_TRUE(fabsf(got - ref) < 1e-6f);
            }
        }
    }
}

static void test_dflash2_grouped_dyn_conv() {
    const int T = 5;
    const int D = 64;
    const int G = 16;
    const int nG = D / G;
    std::vector<__nv_bfloat16> h_x(T * D), h_base(4 * D), h_dyn(T * 4 * nG);
    for (int i = 0; i < T * D; ++i) h_x[i] = __float2bfloat16(cosf(i * 0.11f));
    for (int i = 0; i < 4 * D; ++i) h_base[i] = __float2bfloat16(0.25f * sinf(i * 0.07f));
    for (int i = 0; i < T * 4 * nG; ++i) h_dyn[i] = __float2bfloat16(0.15f * cosf(i * 0.19f));

    __nv_bfloat16 *d_x = nullptr, *d_base = nullptr, *d_dyn = nullptr, *d_out = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_base, h_base.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_dyn, h_dyn.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_base, h_base.data(), h_base.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_dyn, h_dyn.data(), h_dyn.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        ink::launch_dflash2_grouped_dyn_conv(d_x, d_base + half_idx * 2 * D, d_dyn, d_out, T, D, G, half_idx, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_out(T * D);
        CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                int g = d / G;
                int db = t * 4 * nG + half_idx * 2 * nG + g;
                float w0 = __bfloat162float(h_base[half_idx * 2 * D + d]) + __bfloat162float(h_dyn[db]);
                float w1 = __bfloat162float(h_base[half_idx * 2 * D + D + d]) + __bfloat162float(h_dyn[db + nG]);
                float x0 = __bfloat162float(h_x[t * D + d]);
                float x1 = (t > 0) ? __bfloat162float(h_x[(t - 1) * D + d]) : 0.0f;
                float ref = __bfloat162float(__float2bfloat16(w0 * x0 + w1 * x1));
                float got = __bfloat162float(h_out[t * D + d]);
                EXPECT_TRUE(fabsf(got - ref) <= 2e-2f);
            }
        }
    }
    cudaFree(d_x);
    cudaFree(d_base);
    cudaFree(d_dyn);
    cudaFree(d_out);
}

static void test_dflash2_block_attn() {
    const int B = 4;
    const int n_heads = 8;
    const int n_kv = 2;
    const int hd = 128;
    const int cap = 32;
    const int win = 16;
    const int ap = 25;
    const int kv_dim = n_kv * hd;

    std::vector<__nv_bfloat16> h_q(B * n_heads * hd);
    std::vector<__nv_bfloat16> h_kb(B * kv_dim), h_vb(B * kv_dim);
    std::vector<__nv_bfloat16> h_kc(cap * kv_dim), h_vc(cap * kv_dim);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2bfloat16(0.3f * sinf(i * 0.03f));
    for (size_t i = 0; i < h_kb.size(); ++i) {
        h_kb[i] = __float2bfloat16(0.3f * cosf(i * 0.05f));
        h_vb[i] = __float2bfloat16(0.5f * sinf(i * 0.07f));
    }
    for (size_t i = 0; i < h_kc.size(); ++i) {
        h_kc[i] = __float2bfloat16(0.3f * sinf(i * 0.02f + 1.0f));
        h_vc[i] = __float2bfloat16(0.5f * cosf(i * 0.04f + 0.5f));
    }

    __nv_bfloat16 *d_q = nullptr, *d_kb = nullptr, *d_vb = nullptr, *d_kc = nullptr, *d_vc = nullptr, *d_out = nullptr;
    int32_t* d_ap = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_kb, h_kb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_vb, h_vb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_kc, h_kc.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_vc, h_vc.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ap, sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ap, &ap, sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::launch_dflash2_block_attn(d_q, d_kb, d_vb, d_kc, d_vc, d_out, 0, d_ap, B, cap, win, n_heads, n_kv, hd, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_out(h_q.size());
    CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    cudaFree(d_q); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_out); cudaFree(d_ap);

    float scale = 1.0f / sqrtf((float)hd);
    float max_err = 0.0f;
    for (int t = 0; t < B; ++t) {
        int q_pos = ap + t;
        int c_start = std::max(0, q_pos + 1 - win);
        int c_end = ap;
        for (int h = 0; h < n_heads; ++h) {
            int kvh = h / (n_heads / n_kv);
            std::vector<float> scores;
            std::vector<const __nv_bfloat16*> vptrs;
            const __nv_bfloat16* qp = &h_q[(t * n_heads + h) * hd];
            for (int kp = c_start; kp < c_end; ++kp) {
                int sl = kp % cap;
                const __nv_bfloat16* kptr = &h_kc[sl * kv_dim + kvh * hd];
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += __bfloat162float(qp[d]) * __bfloat162float(kptr[d]);
                scores.push_back(dot * scale);
                vptrs.push_back(&h_vc[sl * kv_dim + kvh * hd]);
            }
            for (int j = 0; j < B; ++j) {
                const __nv_bfloat16* kptr = &h_kb[j * kv_dim + kvh * hd];
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) dot += __bfloat162float(qp[d]) * __bfloat162float(kptr[d]);
                scores.push_back(dot * scale);
                vptrs.push_back(&h_vb[j * kv_dim + kvh * hd]);
            }
            float m = *std::max_element(scores.begin(), scores.end());
            float denom = 0.0f;
            for (float& s : scores) { s = expf(s - m); denom += s; }
            for (int d = 0; d < hd; ++d) {
                float acc = 0.0f;
                for (size_t idx = 0; idx < scores.size(); ++idx) {
                    acc += (scores[idx] / denom) * __bfloat162float(vptrs[idx][d]);
                }
                float got = __bfloat162float(h_out[(t * n_heads + h) * hd + d]);
                max_err = std::max(max_err, fabsf(got - acc));
            }
        }
    }
    EXPECT_TRUE(max_err < 1.5e-2f);
}

static void test_dflash2_topk16_and_select_path() {
    const int M = 3;
    const int V = 2048;
    const int rank = 256;
    const int vocab_cb = 4096;
    std::vector<float> h_logits(M * V);
    std::vector<int32_t> h_map(V);
    for (int i = 0; i < V; ++i) h_map[i] = i * 2 + 1;
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < V; ++i) {
            h_logits[m * V + i] = -5.0f + 0.001f * (float)((i * 37 + m * 101) % V);
        }
        h_logits[m * V + 17 + m] = 10.0f;
        h_logits[m * V + 500 + m] = 9.5f;
    }

    float *d_logits = nullptr, *d_topv = nullptr;
    int32_t *d_topi = nullptr, *d_map = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_topv, M * 16 * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_topi, M * 16 * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_map, V * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_map, h_map.data(), V * sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::launch_dflash2_topk16(d_logits, d_topv, d_topi, d_map, M, V, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<float> h_topv(M * 16);
    std::vector<int32_t> h_topi(M * 16);
    CHECK_CUDA_TEST(cudaMemcpy(h_topv.data(), d_topv, h_topv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_topi.data(), d_topi, h_topi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int m = 0; m < M; ++m) {
        EXPECT_TRUE(h_topi[m * 16 + 0] == h_map[17 + m]);
        EXPECT_TRUE(h_topi[m * 16 + 1] == h_map[500 + m]);
        for (int k = 1; k < 16; ++k) {
            EXPECT_TRUE(h_topv[m * 16 + k - 1] >= h_topv[m * 16 + k]);
        }
    }

    std::vector<__nv_bfloat16> h_sel(M * rank);
    std::vector<__nv_bfloat16> h_pred_cb(vocab_cb * rank), h_succ_cb(vocab_cb * rank);
    for (size_t i = 0; i < h_sel.size(); ++i) h_sel[i] = __float2bfloat16(0.2f * sinf(i * 0.05f));
    for (size_t i = 0; i < h_pred_cb.size(); ++i) {
        h_pred_cb[i] = __float2bfloat16(0.2f * cosf(i * 0.01f));
        h_succ_cb[i] = __float2bfloat16(0.2f * sinf(i * 0.02f));
    }
    int32_t anchor_tok = 7;

    __nv_bfloat16 *d_hsel = nullptr, *d_pcb = nullptr, *d_scb = nullptr;
    int32_t *d_anchor = nullptr, *d_out_tok = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_hsel, h_sel.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_pcb, h_pred_cb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_scb, h_succ_cb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_tok, M * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMemcpy(d_hsel, h_sel.data(), h_sel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_pcb, h_pred_cb.data(), h_pred_cb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_scb, h_succ_cb.data(), h_succ_cb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_anchor, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::launch_dflash2_select_path(d_anchor, d_topv, d_topi, d_hsel, d_pcb, d_scb, d_out_tok, M, rank, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<int32_t> h_out_tok(M);
    CHECK_CUDA_TEST(cudaMemcpy(h_out_tok.data(), d_out_tok, M * sizeof(int32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_logits); cudaFree(d_topv); cudaFree(d_topi); cudaFree(d_map);
    cudaFree(d_hsel); cudaFree(d_pcb); cudaFree(d_scb); cudaFree(d_anchor); cudaFree(d_out_tok);

    int32_t pred = anchor_tok;
    for (int pos = 0; pos < M; ++pos) {
        float best_s = -1e30f;
        int32_t best_tok = h_topi[pos * 16];
        for (int k = 0; k < 16; ++k) {
            int32_t cid = h_topi[pos * 16 + k];
            float corr = 0.0f;
            for (int r = 0; r < rank; ++r) {
                corr += __bfloat162float(h_pred_cb[pred * rank + r])
                      * __bfloat162float(h_sel[pos * rank + r])
                      * __bfloat162float(h_succ_cb[cid * rank + r]);
            }
            float sc = h_topv[pos * 16 + k] + corr;
            if (sc > best_s) {
                best_s = sc;
                best_tok = cid;
            }
        }
        EXPECT_TRUE(h_out_tok[pos] == best_tok);
        pred = best_tok;
    }
}

static void test_sconv_prefill_parity() {
    const int T = 73;
    const int n_kv = 4;
    const int hd = 64;
    const int C = n_kv * hd;
    const float inv_sqrt5 = 0.44721359549995793f;
    const float inv_3 = 1.0f / 3.0f;

    std::vector<__nv_bfloat16> h_x(T * C), h_sw(C * 4), h_st0(3 * C), h_out(T * C), h_st1(3 * C);
    for (int i = 0; i < T * C; ++i) h_x[i] = __float2bfloat16(0.25f * sinf(0.07f * (float)i));
    for (int i = 0; i < C * 4; ++i) h_sw[i] = __float2bfloat16(0.2f * cosf(0.11f * (float)i));
    for (int i = 0; i < 3 * C; ++i) h_st0[i] = __float2bfloat16(0.15f * sinf(0.13f * (float)i));

    __nv_bfloat16 *d_x, *d_sw, *d_st, *d_out;
    CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_sw, h_sw.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_st, h_st0.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, h_out.size() * 2));
    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_sw, h_sw.data(), h_sw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_st, h_st0.data(), h_st0.size() * 2, cudaMemcpyHostToDevice));

    ink::launch_sconv_static(d_x, d_sw, d_st, d_out, T, C, nullptr, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_st1.data(), d_st, h_st1.size() * 2, cudaMemcpyDeviceToHost));

    for (int c = 0; c < C; ++c) {
        float w0 = __bfloat162float(h_sw[c * 4 + 0]);
        float w1 = __bfloat162float(h_sw[c * 4 + 1]);
        float w2 = __bfloat162float(h_sw[c * 4 + 2]);
        float w3 = __bfloat162float(h_sw[c * 4 + 3]);
        float s0 = __bfloat162float(h_st0[0 * C + c]);
        float s1 = __bfloat162float(h_st0[1 * C + c]);
        float s2 = __bfloat162float(h_st0[2 * C + c]);
        for (int t = 0; t < T; ++t) {
            float xt = __bfloat162float(h_x[t * C + c]);
            float ref = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
            float got = __bfloat162float(h_out[t * C + c]);
            EXPECT_TRUE(fabsf(got - ref) < 1e-2f);
            s0 = s1; s1 = s2; s2 = xt;
        }
        EXPECT_TRUE(fabsf(__bfloat162float(h_st1[0 * C + c]) - s0) < 1e-3f);
        EXPECT_TRUE(fabsf(__bfloat162float(h_st1[1 * C + c]) - s1) < 1e-3f);
        EXPECT_TRUE(fabsf(__bfloat162float(h_st1[2 * C + c]) - s2) < 1e-3f);
    }

    std::vector<__nv_bfloat16> h_dsw(4 * C), h_dyn(T * n_kv * 4);
    for (int i = 0; i < 4 * C; ++i) h_dsw[i] = __float2bfloat16(0.18f * cosf(0.09f * (float)i));
    for (int i = 0; i < T * n_kv * 4; ++i) h_dyn[i] = __float2bfloat16(0.12f * sinf(0.17f * (float)i));
    __nv_bfloat16 *d_dsw, *d_dyn;
    CHECK_CUDA_TEST(cudaMalloc(&d_dsw, h_dsw.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_dyn, h_dyn.size() * 2));
    CHECK_CUDA_TEST(cudaMemcpy(d_dsw, h_dsw.data(), h_dsw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_dyn, h_dyn.data(), h_dyn.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_st, h_st0.data(), h_st0.size() * 2, cudaMemcpyHostToDevice));

    ink::launch_sconv_dynamic(d_x, d_dsw, d_dyn, d_st, d_out, T, n_kv, hd, nullptr, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_st1.data(), d_st, h_st1.size() * 2, cudaMemcpyDeviceToHost));

    for (int c = 0; c < C; ++c) {
        int h = c / hd;
        float sw0 = __bfloat162float(h_dsw[0 * C + c]);
        float sw1 = __bfloat162float(h_dsw[1 * C + c]);
        float sw2 = __bfloat162float(h_dsw[2 * C + c]);
        float sw3 = __bfloat162float(h_dsw[3 * C + c]);
        float s0 = __bfloat162float(h_st0[0 * C + c]);
        float s1 = __bfloat162float(h_st0[1 * C + c]);
        float s2 = __bfloat162float(h_st0[2 * C + c]);
        for (int t = 0; t < T; ++t) {
            float xt = __bfloat162float(h_x[t * C + c]);
            const __nv_bfloat16* dw = h_dyn.data() + t * (n_kv * 4) + h * 4;
            float tap0 = sw0 + __bfloat162float(dw[0]);
            float tap1 = sw1 + __bfloat162float(dw[1]);
            float tap2 = sw2 + __bfloat162float(dw[2]);
            float tap3 = sw3 + __bfloat162float(dw[3]);
            float ref = (tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3;
            float got = __bfloat162float(h_out[t * C + c]);
            EXPECT_TRUE(fabsf(got - ref) < 1e-2f);
            s0 = s1; s1 = s2; s2 = xt;
        }
        EXPECT_TRUE(fabsf(__bfloat162float(h_st1[0 * C + c]) - s0) < 1e-3f);
        EXPECT_TRUE(fabsf(__bfloat162float(h_st1[1 * C + c]) - s1) < 1e-3f);
        EXPECT_TRUE(fabsf(__bfloat162float(h_st1[2 * C + c]) - s2) < 1e-3f);
    }

    cudaFree(d_x); cudaFree(d_sw); cudaFree(d_st); cudaFree(d_out); cudaFree(d_dsw); cudaFree(d_dyn);
}

static void test_moe_worklist_wmma_parity() {
    const int T = 70;
    const int D = 128;
    const int inter = 96;
    const int E = 8;
    const int K = 4;
    const float gate_cap = 30.0f;
    const float up_cap = 30.0f;

    std::vector<__nv_bfloat16> h_x(T * D);
    for (int i = 0; i < T * D; ++i) h_x[i] = __float2bfloat16(0.3f * sinf(0.07f * (float)i));

    std::vector<int32_t> h_ids(T * K);
    std::vector<float> h_wts(T * K);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            h_ids[t * K + k] = (t * 3 + k * 2) % E;
            h_wts[t * K + k] = 0.25f + 0.05f * (float)k;
        }
    }

    std::vector<uint8_t> h_w13_fp4(E * (2 * inter) * (D / 2));
    std::vector<uint8_t> h_s13_fp4(E * (2 * inter) * (D / 16));
    std::vector<uint8_t> h_w2_fp4(E * D * (inter / 2));
    std::vector<uint8_t> h_s2_fp4(E * D * (inter / 16));
    std::vector<float> h_amax(E, 1.0f), h_denom(E, 448.0f * 6.0f);
    for (size_t i = 0; i < h_w13_fp4.size(); ++i) h_w13_fp4[i] = (uint8_t)(((i * 7) & 0x0F) | (((i * 11) & 0x0F) << 4));
    for (size_t i = 0; i < h_s13_fp4.size(); ++i) h_s13_fp4[i] = (uint8_t)(0x38 + (i % 4));
    for (size_t i = 0; i < h_w2_fp4.size(); ++i) h_w2_fp4[i] = (uint8_t)(((i * 5) & 0x0F) | (((i * 13) & 0x0F) << 4));
    for (size_t i = 0; i < h_s2_fp4.size(); ++i) h_s2_fp4[i] = (uint8_t)(0x38 + (i % 4));

    __nv_bfloat16 *d_x, *d_out_ref, *d_out_wl, *d_act_bf16;
    int32_t *d_ids, *d_offsets, *d_sorted_tok, *d_tiles, *d_tile_cnt;
    float *d_wts, *d_sorted_wt, *d_act_f32, *d_out_f32, *d_amax, *d_denom;
    uint8_t *d_w13, *d_s13, *d_w2, *d_s2;

    int max_tiles = (T * K + 31) / 32 + E;
    CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_wl, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_act_bf16, (size_t)T * K * inter * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_act_f32, (size_t)T * K * inter * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_f32, h_x.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_ids, h_ids.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_wts, h_wts.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_offsets, (E + 1) * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_sorted_tok, h_ids.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_sorted_wt, h_wts.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_tiles, max_tiles * 2 * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_tile_cnt, 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_amax, E * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_denom, E * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13, h_w13_fp4.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_s13, h_s13_fp4.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2, h_w2_fp4.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_s2, h_s2_fp4.size()));

    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_amax, h_amax.data(), E * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_denom, h_denom.data(), E * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13, h_w13_fp4.data(), h_w13_fp4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s13, h_s13_fp4.data(), h_s13_fp4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2, h_w2_fp4.data(), h_w2_fp4.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s2, h_s2_fp4.data(), h_s2_fp4.size(), cudaMemcpyHostToDevice));

    ink::launch_moe_nvfp4(d_x, d_ids, d_wts, d_w13, d_s13, d_amax, d_denom,
                          d_w2, d_s2, d_amax, d_denom, d_act_f32, d_out_ref,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    ink::launch_moe_worklist_nvfp4(d_x, d_ids, d_wts, d_w13, d_s13, d_amax, d_denom,
                                   d_w2, d_s2, d_amax, d_denom,
                                   d_offsets, d_sorted_tok, d_sorted_wt, d_tiles, d_tile_cnt,
                                   d_act_bf16, d_out_f32, d_out_wl,
                                   T, D, inter, E, K, gate_cap, up_cap, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_ref(T * D), h_wl(T * D);
    CHECK_CUDA_TEST(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_wl.data(), d_out_wl, h_wl.size() * 2, cudaMemcpyDeviceToHost));
    float max_diff_fp4 = 0.0f;
    for (int i = 0; i < T * D; ++i) {
        max_diff_fp4 = fmaxf(max_diff_fp4, fabsf(__bfloat162float(h_ref[i]) - __bfloat162float(h_wl[i])));
    }
    EXPECT_TRUE(max_diff_fp4 < 0.05f);

    std::vector<uint8_t> h_w13_fp8(E * (2 * inter) * D);
    std::vector<uint8_t> h_s13_fp8(E * (2 * inter) * (D / 32));
    std::vector<uint8_t> h_w2_fp8(E * D * inter);
    std::vector<uint8_t> h_s2_fp8(E * D * (inter / 32));
    for (size_t i = 0; i < h_w13_fp8.size(); ++i) h_w13_fp8[i] = (uint8_t)(0x30 + (i % 16));
    for (size_t i = 0; i < h_s13_fp8.size(); ++i) h_s13_fp8[i] = (uint8_t)(123 + (i % 3));
    for (size_t i = 0; i < h_w2_fp8.size(); ++i) h_w2_fp8[i] = (uint8_t)(0x30 + (i % 16));
    for (size_t i = 0; i < h_s2_fp8.size(); ++i) h_s2_fp8[i] = (uint8_t)(123 + (i % 3));

    uint8_t *d_w13_8, *d_s13_8, *d_w2_8, *d_s2_8;
    CHECK_CUDA_TEST(cudaMalloc(&d_w13_8, h_w13_fp8.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_s13_8, h_s13_fp8.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2_8, h_w2_fp8.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_s2_8, h_s2_fp8.size()));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13_8, h_w13_fp8.data(), h_w13_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s13_8, h_s13_fp8.data(), h_s13_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2_8, h_w2_fp8.data(), h_w2_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s2_8, h_s2_fp8.data(), h_s2_fp8.size(), cudaMemcpyHostToDevice));

    ink::launch_moe_mxfp8(d_x, d_ids, d_wts, d_w13_8, d_s13_8, d_w2_8, d_s2_8,
                          d_act_f32, d_out_ref, T, D, inter, K, gate_cap, up_cap, nullptr);
    ink::launch_moe_worklist_mxfp8(d_x, d_ids, d_wts, d_w13_8, d_s13_8, d_w2_8, d_s2_8,
                                   d_offsets, d_sorted_tok, d_sorted_wt, d_tiles, d_tile_cnt,
                                   d_act_bf16, d_out_f32, d_out_wl,
                                   T, D, inter, E, K, gate_cap, up_cap, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    CHECK_CUDA_TEST(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_wl.data(), d_out_wl, h_wl.size() * 2, cudaMemcpyDeviceToHost));
    float max_diff_fp8 = 0.0f;
    for (int i = 0; i < T * D; ++i) {
        max_diff_fp8 = fmaxf(max_diff_fp8, fabsf(__bfloat162float(h_ref[i]) - __bfloat162float(h_wl[i])));
    }
    EXPECT_TRUE(max_diff_fp8 < 0.05f);

    cudaFree(d_x); cudaFree(d_out_ref); cudaFree(d_out_wl); cudaFree(d_act_bf16);
    cudaFree(d_act_f32); cudaFree(d_out_f32); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_offsets); cudaFree(d_sorted_tok); cudaFree(d_sorted_wt);
    cudaFree(d_tiles); cudaFree(d_tile_cnt); cudaFree(d_amax); cudaFree(d_denom);
    cudaFree(d_w13); cudaFree(d_s13); cudaFree(d_w2); cudaFree(d_s2);
    cudaFree(d_w13_8); cudaFree(d_s13_8); cudaFree(d_w2_8); cudaFree(d_s2_8);
}

static void test_attn_prefill_gqa3_parity() {
    const int T = 96;
    const int n_kv = 2;
    const int n_h = 6;
    const int hd = 128;
    const int rel_ext = 64;
    const int cap = 128;
    const int win = 64;
    const float inv_sqrt_d = 1.0f / sqrtf((float)hd);

    std::vector<__nv_bfloat16> h_q(T * n_h * hd), h_k(cap * n_kv * hd), h_v(cap * n_kv * hd);
    std::vector<__nv_bfloat16> h_rel(T * n_h * rel_ext), h_gate(T * n_h * hd), h_sinks(T * n_h), h_out(T * n_h * hd);
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2bfloat16(0.25f * sinf(0.03f * (float)i));
    for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = __float2bfloat16(0.25f * cosf(0.05f * (float)i));
    for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = __float2bfloat16(0.25f * sinf(0.07f * (float)i));
    for (size_t i = 0; i < h_rel.size(); ++i) h_rel[i] = __float2bfloat16(0.15f * cosf(0.09f * (float)i));
    for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = __float2bfloat16(0.3f * sinf(0.11f * (float)i));
    for (size_t i = 0; i < h_sinks.size(); ++i) h_sinks[i] = __float2bfloat16(-0.5f + 0.1f * (float)(i % 5));

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_rel, *d_gate, *d_sinks, *d_out;
    CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_k, h_k.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_v, h_v.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_rel, h_rel.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_gate, h_gate.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_sinks, h_sinks.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, h_out.size() * 2));
    CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 2, cudaMemcpyHostToDevice));

    ink::launch_attention(d_q, d_k, d_v, d_rel, d_gate, d_sinks, d_out, nullptr,
                          0, nullptr, T, cap, true, win, n_h, n_kv, hd, rel_ext, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));

    float max_diff = 0.0f;
    for (int t = 0; t < T; ++t) {
        int ks = (t - win + 1 > 0) ? (t - win + 1) : 0;
        for (int h = 0; h < n_h; ++h) {
            int kvh = h / 3;
            float m_val = __bfloat162float(h_sinks[t * n_h + h]);
            std::vector<float> sc(t - ks + 1);
            for (int kp = ks; kp <= t; ++kp) {
                float dot = 0.0f;
                for (int d = 0; d < hd; ++d) {
                    dot += __bfloat162float(h_q[(t * n_h + h) * hd + d])
                         * __bfloat162float(h_k[(kp * n_kv + kvh) * hd + d]);
                }
                dot *= inv_sqrt_d;
                int dist = t - kp;
                if (dist >= 0 && dist < rel_ext) dot += __bfloat162float(h_rel[(t * n_h + h) * rel_ext + dist]);
                sc[kp - ks] = dot;
                if (dot > m_val) m_val = dot;
            }
            float l_val = expf(__bfloat162float(h_sinks[t * n_h + h]) - m_val);
            std::vector<float> acc(hd, 0.0f);
            for (int kp = ks; kp <= t; ++kp) {
                float p = expf(sc[kp - ks] - m_val);
                l_val += p;
                for (int d = 0; d < hd; ++d) {
                    acc[d] += p * __bfloat162float(h_v[(kp * n_kv + kvh) * hd + d]);
                }
            }
            for (int d = 0; d < hd; ++d) {
                float g = __bfloat162float(h_gate[(t * n_h + h) * hd + d]);
                float ref = (acc[d] / l_val) * (1.0f / (1.0f + expf(-g)));
                float got = __bfloat162float(h_out[(t * n_h + h) * hd + d]);
                max_diff = fmaxf(max_diff, fabsf(got - ref));
            }
        }
    }
    EXPECT_TRUE(max_diff < 0.02f);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_rel);
    cudaFree(d_gate); cudaFree(d_sinks); cudaFree(d_out);
}

static void test_vision_cuda_kernels() {
    const int gh = 2, gw = 2;
    const int hp = gh * 2, wp = gw * 2;
    const int np = hp * wp;
    const int S = np + 1;
    const int D = 64;
    const int H = 1;
    const int HD = 64;

    std::vector<__nv_bfloat16> h_x(S * D), h_w(D), h_b(D), h_out(S * D);
    for (int i = 0; i < S * D; ++i) h_x[i] = __float2bfloat16(0.3f * sinf(0.11f * (float)i));
    for (int i = 0; i < D; ++i) {
        h_w[i] = __float2bfloat16(1.0f + 0.1f * cosf(0.07f * (float)i));
        h_b[i] = __float2bfloat16(0.05f * sinf(0.09f * (float)i));
    }

    __nv_bfloat16 *d_x, *d_w, *d_b, *d_out;
    CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_w, h_w.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_b, h_b.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, h_out.size() * 2));
    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_b, h_b.data(), h_b.size() * 2, cudaMemcpyHostToDevice));

    ink::launch_vision_layernorm(d_x, d_w, d_b, d_out, S, D, 1e-5f, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));

    for (int s = 0; s < S; ++s) {
        float mean = 0.0f;
        for (int d = 0; d < D; ++d) mean += __bfloat162float(h_x[s * D + d]);
        mean /= (float)D;
        float var = 0.0f;
        for (int d = 0; d < D; ++d) {
            float df = __bfloat162float(h_x[s * D + d]) - mean;
            var += df * df;
        }
        float rstd = 1.0f / sqrtf(var / (float)D + 1e-5f);
        for (int d = 0; d < D; ++d) {
            float ref = (__bfloat162float(h_x[s * D + d]) - mean) * rstd * __bfloat162float(h_w[d]) + __bfloat162float(h_b[d]);
            EXPECT_TRUE(fabsf(__bfloat162float(h_out[s * D + d]) - ref) < 0.02f);
        }
    }

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_aout;
    CHECK_CUDA_TEST(cudaMalloc(&d_q, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_k, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_v, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_aout, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMemcpy(d_q, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_k, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_v, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    ink::launch_vision_bidir_attn(d_q, d_k, d_v, d_aout, S, H, HD, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_aout, h_out.size() * 2, cudaMemcpyDeviceToHost));

    float scale = 1.0f / sqrtf((float)HD);
    for (int qi = 0; qi < S; ++qi) {
        std::vector<float> sc(S);
        float mx = -1e30f;
        for (int ki = 0; ki < S; ++ki) {
            float dot = 0.0f;
            for (int d = 0; d < HD; ++d) dot += __bfloat162float(h_x[qi * D + d]) * __bfloat162float(h_x[ki * D + d]);
            sc[ki] = dot * scale;
            if (sc[ki] > mx) mx = sc[ki];
        }
        float lsum = 0.0f;
        for (int ki = 0; ki < S; ++ki) { sc[ki] = expf(sc[ki] - mx); lsum += sc[ki]; }
        for (int d = 0; d < HD; ++d) {
            float acc = 0.0f;
            for (int ki = 0; ki < S; ++ki) acc += (sc[ki] / lsum) * __bfloat162float(h_x[ki * D + d]);
            EXPECT_TRUE(fabsf(__bfloat162float(h_out[qi * D + d]) - acc) < 0.02f);
        }
    }

    __nv_bfloat16 *d_merged;
    CHECK_CUDA_TEST(cudaMalloc(&d_merged, (size_t)(gh * gw) * (4 * D) * 2));
    ink::launch_vision_spatial_merge(d_x, d_merged, gh, gw, D, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_merged((size_t)(gh * gw) * (4 * D));
    CHECK_CUDA_TEST(cudaMemcpy(h_merged.data(), d_merged, h_merged.size() * 2, cudaMemcpyDeviceToHost));
    for (int mh = 0; mh < gh; ++mh) {
        for (int mw = 0; mw < gw; ++mw) {
            int mt = mh * gw + mw;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    int src_row = 1 + (mh * 2 + dy) * wp + (mw * 2 + dx);
                    int sub = dy * 2 + dx;
                    for (int d = 0; d < D; ++d) {
                        float got = __bfloat162float(h_merged[mt * (4 * D) + sub * D + d]);
                        float ref = __bfloat162float(h_x[src_row * D + d]);
                        EXPECT_TRUE(fabsf(got - ref) < 1e-4f);
                    }
                }
            }
        }
    }

    cudaFree(d_x); cudaFree(d_w); cudaFree(d_b); cudaFree(d_out);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_aout); cudaFree(d_merged);
}

static void test_sm120_wide_gemv_router_and_worklist() {
    {
        const int N = 64, K = 4608;
        std::vector<__nv_bfloat16> hx(K), hw((size_t)N * K);
        for (int k = 0; k < K; ++k) hx[k] = __float2bfloat16(0.05f * sinf(0.13f * (float)k));
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(0.05f * cosf(0.07f * (float)(i % 997)));
        __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dy = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&dx, K * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dw, hw.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dy, N * 2));
        CHECK_CUDA_TEST(cudaMemcpy(dx, hx.data(), K * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        ink::launch_bf16_gemv(dx, dw, dy, nullptr, N, K, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hy(N);
        CHECK_CUDA_TEST(cudaMemcpy(hy.data(), dy, N * 2, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int r = 0; r < N; ++r) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) ref += __bfloat162float(hx[k]) * __bfloat162float(hw[(size_t)r * K + k]);
            max_err = std::max(max_err, fabsf(__bfloat162float(hy[r]) - ref));
        }
        EXPECT_TRUE(max_err < 5e-2f);
        cudaFree(dx); cudaFree(dw); cudaFree(dy);
    }

    {
        const int D = 2304, E = 64, K = 8;
        std::vector<__nv_bfloat16> hx(D), hw((size_t)E * D);
        std::vector<float> hbias(E, 0.0f);
        for (int i = 0; i < D; ++i) hx[i] = __float2bfloat16(0.04f * sinf(0.17f * (float)i));
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(0.04f * cosf(0.09f * (float)(i % 733)));
        for (int e = 0; e < E; ++e) hbias[e] = 0.01f * (float)(e - 32);
        __nv_bfloat16 *dx = nullptr, *dw = nullptr;
        float *dbias = nullptr, *dlogits = nullptr, *dwts = nullptr;
        int32_t *dids = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&dx, D * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dw, hw.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dbias, E * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dlogits, E * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dids, K * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dwts, K * 4));
        CHECK_CUDA_TEST(cudaMemcpy(dx, hx.data(), D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dbias, hbias.data(), E * 4, cudaMemcpyHostToDevice));
        ink::launch_moe_router(dx, dw, dbias, dlogits, dids, dwts, 1, D, E, K, 1.0f, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<float> hlogits(E);
        CHECK_CUDA_TEST(cudaMemcpy(hlogits.data(), dlogits, E * 4, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (int e = 0; e < E; ++e) {
            float ref = 0.0f;
            for (int d = 0; d < D; ++d) ref += __bfloat162float(hx[d]) * __bfloat162float(hw[(size_t)e * D + d]);
            max_err = std::max(max_err, fabsf(hlogits[e] - ref));
        }
        EXPECT_TRUE(max_err < 1e-2f);
        cudaFree(dx); cudaFree(dw); cudaFree(dbias); cudaFree(dlogits); cudaFree(dids); cudaFree(dwts);
    }

    {
        const int T = 40, D = 256, inter = 128, E = 4, K = 2;
        std::vector<__nv_bfloat16> hx((size_t)T * D);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(0.2f * sinf(0.11f * (float)i));
        std::vector<int32_t> hids((size_t)T * K);
        std::vector<float> hwts((size_t)T * K);
        for (int t = 0; t < T; ++t) {
            hids[t * K + 0] = (t < 24) ? 0 : 1;
            hids[t * K + 1] = 2 + (t & 1);
            hwts[t * K + 0] = 0.6f;
            hwts[t * K + 1] = 0.4f;
        }
        std::vector<uint8_t> hw13((size_t)E * 2 * inter * (D / 2));
        std::vector<uint8_t> hs13((size_t)E * 2 * inter * (D / 16), 0x38);
        std::vector<uint8_t> hw2((size_t)E * D * (inter / 2));
        std::vector<uint8_t> hs2((size_t)E * D * (inter / 16), 0x38);
        for (size_t i = 0; i < hw13.size(); ++i) hw13[i] = static_cast<uint8_t>((i * 37 + 11) & 0x77);
        for (size_t i = 0; i < hw2.size(); ++i) hw2[i] = static_cast<uint8_t>((i * 29 + 7) & 0x77);
        std::vector<float> hamax(E, 1.0f);
        float hdenom = 1.0f;

        __nv_bfloat16 *dx, *dout_ref, *dout_wl, *dact_bf;
        int32_t *dids, *doffs, *dstok, *dtiles, *dtcnt;
        float *dwts, *damax, *ddenom, *dact_f32, *dswt, *dout_f32;
        uint8_t *dw13, *ds13, *dw2, *ds2;

        CHECK_CUDA_TEST(cudaMalloc(&dx, hx.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dout_ref, hx.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dout_wl, hx.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dact_bf, (size_t)T * K * inter * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dids, hids.size() * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dwts, hwts.size() * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dw13, hw13.size()));
        CHECK_CUDA_TEST(cudaMalloc(&ds13, hs13.size()));
        CHECK_CUDA_TEST(cudaMalloc(&dw2, hw2.size()));
        CHECK_CUDA_TEST(cudaMalloc(&ds2, hs2.size()));
        CHECK_CUDA_TEST(cudaMalloc(&damax, E * 4));
        CHECK_CUDA_TEST(cudaMalloc(&ddenom, 4));
        CHECK_CUDA_TEST(cudaMalloc(&dact_f32, (size_t)T * K * inter * 4));
        CHECK_CUDA_TEST(cudaMalloc(&doffs, (E + 1) * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dstok, T * K * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dswt, T * K * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dtiles, (T * K + E) * 8));
        CHECK_CUDA_TEST(cudaMalloc(&dtcnt, 4));
        CHECK_CUDA_TEST(cudaMalloc(&dout_f32, hx.size() * 4));

        CHECK_CUDA_TEST(cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dids, hids.data(), hids.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dwts, hwts.data(), hwts.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dw13, hw13.data(), hw13.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(ds13, hs13.data(), hs13.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dw2, hw2.data(), hw2.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(ds2, hs2.data(), hs2.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(damax, hamax.data(), E * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(ddenom, &hdenom, 4, cudaMemcpyHostToDevice));

        ink::launch_moe_nvfp4(dx, dids, dwts, dw13, ds13, damax, ddenom,
            dw2, ds2, damax, ddenom, dact_f32, dout_ref, T, D, inter, K, 4.0f, 25.0f, nullptr);
        ink::launch_moe_worklist_nvfp4(dx, dids, dwts, dw13, ds13, damax, ddenom,
            dw2, ds2, damax, ddenom, doffs, dstok, dswt, dtiles, dtcnt,
            dact_bf, dout_f32, dout_wl, T, D, inter, E, K, 4.0f, 25.0f, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> href(hx.size()), hwl(hx.size());
        CHECK_CUDA_TEST(cudaMemcpy(href.data(), dout_ref, hx.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(hwl.data(), dout_wl, hx.size() * 2, cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < hx.size(); ++i) {
            max_err = std::max(max_err, fabsf(__bfloat162float(href[i]) - __bfloat162float(hwl[i])));
        }
        EXPECT_TRUE(max_err < 5e-2f);

        cudaFree(dx); cudaFree(dout_ref); cudaFree(dout_wl); cudaFree(dact_bf);
        cudaFree(dids); cudaFree(dwts); cudaFree(dw13); cudaFree(ds13);
        cudaFree(dw2); cudaFree(ds2); cudaFree(damax); cudaFree(ddenom);
        cudaFree(dact_f32); cudaFree(doffs); cudaFree(dstok); cudaFree(dswt);
        cudaFree(dtiles); cudaFree(dtcnt); cudaFree(dout_f32);
    }
}

static void test_sm120_fused_pair_ctrl_down() {
    const int T = 4, D = 2304, rank = 64;
    const float eps = 1e-6f;
    std::vector<float> hdest((size_t)T * D), hmsg((size_t)T * D);
    std::vector<__nv_bfloat16> hw((size_t)rank * 2 * D);
    for (size_t i = 0; i < hdest.size(); ++i) {
        hdest[i] = 0.5f * sinf(0.07f * (float)i);
        hmsg[i] = 0.5f * cosf(0.11f * (float)i);
    }
    for (size_t i = 0; i < hw.size(); ++i) {
        hw[i] = __float2bfloat16(0.04f * sinf(0.05f * (float)(i % 1021)));
    }
    float *ddest = nullptr, *dmsg = nullptr;
    __nv_bfloat16 *dw = nullptr, *dpair = nullptr, *dref = nullptr, *dfused = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&ddest, hdest.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&dmsg, hmsg.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&dw, hw.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&dpair, (size_t)T * 2 * D * 2));
    CHECK_CUDA_TEST(cudaMalloc(&dref, (size_t)T * rank * 2));
    CHECK_CUDA_TEST(cudaMalloc(&dfused, (size_t)T * rank * 2));
    CHECK_CUDA_TEST(cudaMemcpy(ddest, hdest.data(), hdest.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(dmsg, hmsg.data(), hmsg.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));

    ink::launch_pair_rms_norm(ddest, dmsg, dpair, T, D, eps, nullptr);
    ink::launch_bf16_small_gemm(dpair, dw, dref, nullptr, T, rank, 2 * D, nullptr);
    ink::launch_pair_rms_ctrl_down(ddest, dmsg, dw, dfused, T, D, rank, eps, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> href((size_t)T * rank), hfused((size_t)T * rank);
    CHECK_CUDA_TEST(cudaMemcpy(href.data(), dref, href.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(hfused.data(), dfused, hfused.size() * 2, cudaMemcpyDeviceToHost));
    float max_err = 0.0f;
    for (size_t i = 0; i < href.size(); ++i) {
        max_err = std::max(max_err, fabsf(__bfloat162float(href[i]) - __bfloat162float(hfused[i])));
    }
    EXPECT_TRUE(max_err < 5e-2f);

    cudaFree(ddest); cudaFree(dmsg); cudaFree(dw);
    cudaFree(dpair); cudaFree(dref); cudaFree(dfused);

    {
        const int rows = 24, d_rel = 16, rel_ext = 1024;
        std::vector<__nv_bfloat16> hR((size_t)rows * d_rel), hP((size_t)d_rel * rel_ext);
        for (size_t i = 0; i < hR.size(); ++i) hR[i] = __float2bfloat16(0.2f * sinf(0.13f * (float)i));
        for (size_t i = 0; i < hP.size(); ++i) hP[i] = __float2bfloat16(0.2f * cosf(0.07f * (float)(i % 509)));
        __nv_bfloat16 *dR = nullptr, *dP = nullptr, *dO = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&dR, hR.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dP, hP.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dO, (size_t)rows * rel_ext * 2));
        CHECK_CUDA_TEST(cudaMemcpy(dR, hR.data(), hR.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dP, hP.data(), hP.size() * 2, cudaMemcpyHostToDevice));
        ink::launch_rel_proj_small_t(dR, dP, dO, rows, d_rel, rel_ext, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hO((size_t)rows * rel_ext);
        CHECK_CUDA_TEST(cudaMemcpy(hO.data(), dO, hO.size() * 2, cudaMemcpyDeviceToHost));
        float max_e = 0.0f;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < rel_ext; ++c) {
                float ref = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    ref += __bfloat162float(hR[r * d_rel + k]) * __bfloat162float(hP[k * rel_ext + c]);
                }
                max_e = std::max(max_e, fabsf(__bfloat162float(hO[r * rel_ext + c]) - ref));
            }
        }
        EXPECT_TRUE(max_e < 2e-2f);
        cudaFree(dR); cudaFree(dP); cudaFree(dO);
    }

    {
        const int N = 256, K = 256;
        std::vector<__nv_bfloat16> hx(K), hw((size_t)N * K);
        for (int i = 0; i < K; ++i) hx[i] = __float2bfloat16(0.25f * sinf(0.11f * (float)i));
        for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(0.25f * cosf(0.05f * (float)(i % 613)));
        __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dy = nullptr;
        uint8_t *dw8 = nullptr;
        float *dsc = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&dx, K * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dw, hw.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dw8, hw.size()));
        CHECK_CUDA_TEST(cudaMalloc(&dsc, N * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dy, N * 2));
        CHECK_CUDA_TEST(cudaMemcpy(dx, hx.data(), K * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
        ink::launch_quantize_bf16_to_fp8_rowwise(dw, dw8, dsc, N, K, nullptr);
        ink::launch_fp8_small_gemm(dx, dw8, dsc, dy, nullptr, 1, N, K, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hy(N);
        CHECK_CUDA_TEST(cudaMemcpy(hy.data(), dy, N * 2, cudaMemcpyDeviceToHost));
        float max_e = 0.0f;
        for (int r = 0; r < N; ++r) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) ref += __bfloat162float(hx[k]) * __bfloat162float(hw[(size_t)r * K + k]);
            max_e = std::max(max_e, fabsf(__bfloat162float(hy[r]) - ref));
        }
        EXPECT_TRUE(max_e < 0.25f);
        cudaFree(dx); cudaFree(dw); cudaFree(dw8); cudaFree(dsc); cudaFree(dy);
    }

    {
        const int T = 1, D = 256, inter = 128, E = 16, K = 8;
        std::vector<__nv_bfloat16> hx(D);
        for (int i = 0; i < D; ++i) hx[i] = __float2bfloat16(0.2f * sinf(0.13f * (float)i));
        std::vector<int32_t> hids(K);
        std::vector<float> hwts(K, 0.125f);
        for (int k = 0; k < K; ++k) hids[k] = (k * 3) % E;
        std::vector<uint8_t> hw13((size_t)E * 2 * inter * (D / 2));
        std::vector<uint8_t> hs13((size_t)E * 2 * inter * (D / 16), 0x38);
        std::vector<uint8_t> hw2((size_t)E * D * (inter / 2));
        std::vector<uint8_t> hs2((size_t)E * D * (inter / 16), 0x38);
        for (size_t i = 0; i < hw13.size(); ++i) hw13[i] = static_cast<uint8_t>((i * 31 + 5) & 0x77);
        for (size_t i = 0; i < hw2.size(); ++i) hw2[i] = static_cast<uint8_t>((i * 23 + 3) & 0x77);
        std::vector<float> hamax(E, 1.0f);
        float hdenom = 1.0f;
        __nv_bfloat16 *dx, *dout_t1, *dout_wl, *dact_bf;
        int32_t *dids, *doffs, *dstok, *dtiles, *dtcnt;
        float *dwts, *damax, *ddenom, *dact_f32, *dswt, *dout_f32;
        uint8_t *dw13, *ds13, *dw2, *ds2;
        CHECK_CUDA_TEST(cudaMalloc(&dx, D * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dout_t1, D * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dout_wl, D * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dact_bf, (size_t)K * inter * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dids, K * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dwts, K * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dw13, hw13.size()));
        CHECK_CUDA_TEST(cudaMalloc(&ds13, hs13.size()));
        CHECK_CUDA_TEST(cudaMalloc(&dw2, hw2.size()));
        CHECK_CUDA_TEST(cudaMalloc(&ds2, hs2.size()));
        CHECK_CUDA_TEST(cudaMalloc(&damax, E * 4));
        CHECK_CUDA_TEST(cudaMalloc(&ddenom, 4));
        CHECK_CUDA_TEST(cudaMalloc(&dact_f32, (size_t)K * inter * 4));
        CHECK_CUDA_TEST(cudaMalloc(&doffs, (E + 1) * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dstok, K * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dswt, K * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dtiles, (K + E) * 8));
        CHECK_CUDA_TEST(cudaMalloc(&dtcnt, 4));
        CHECK_CUDA_TEST(cudaMalloc(&dout_f32, D * 4));
        CHECK_CUDA_TEST(cudaMemcpy(dx, hx.data(), D * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dids, hids.data(), K * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dwts, hwts.data(), K * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dw13, hw13.data(), hw13.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(ds13, hs13.data(), hs13.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dw2, hw2.data(), hw2.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(ds2, hs2.data(), hs2.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(damax, hamax.data(), E * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(ddenom, &hdenom, 4, cudaMemcpyHostToDevice));
        ink::launch_moe_nvfp4(dx, dids, dwts, dw13, ds13, damax, ddenom,
            dw2, ds2, damax, ddenom, dact_f32, dout_t1, T, D, inter, K, 4.0f, 25.0f, nullptr);
        ink::launch_moe_worklist_nvfp4(dx, dids, dwts, dw13, ds13, damax, ddenom,
            dw2, ds2, damax, ddenom, doffs, dstok, dswt, dtiles, dtcnt,
            dact_bf, dout_f32, dout_wl, T, D, inter, E, K, 4.0f, 25.0f, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> ht1(D), hwl(D);
        CHECK_CUDA_TEST(cudaMemcpy(ht1.data(), dout_t1, D * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(hwl.data(), dout_wl, D * 2, cudaMemcpyDeviceToHost));
        float max_e = 0.0f;
        for (int i = 0; i < D; ++i) max_e = std::max(max_e, fabsf(__bfloat162float(ht1[i]) - __bfloat162float(hwl[i])));
        EXPECT_TRUE(max_e < 5e-2f);
        cudaFree(dx); cudaFree(dout_t1); cudaFree(dout_wl); cudaFree(dact_bf);
        cudaFree(dids); cudaFree(dwts); cudaFree(dw13); cudaFree(ds13);
        cudaFree(dw2); cudaFree(ds2); cudaFree(damax); cudaFree(ddenom);
        cudaFree(dact_f32); cudaFree(doffs); cudaFree(dstok); cudaFree(dswt);
        cudaFree(dtiles); cudaFree(dtcnt); cudaFree(dout_f32);
    }
}

static void test_sm120_fused_sconv_and_ragged_prefill() {
    {
        const int T = 4, C = 512;
        std::vector<__nv_bfloat16> hk(T * C), hv(T * C), hwk(C * 4), hwv(C * 4), hsk(3 * C), hsv(3 * C);
        for (int i = 0; i < T * C; ++i) {
            hk[i] = __float2bfloat16(0.2f * sinf(0.03f * (float)i));
            hv[i] = __float2bfloat16(0.2f * cosf(0.05f * (float)i));
        }
        for (int i = 0; i < C * 4; ++i) {
            hwk[i] = __float2bfloat16(0.15f * sinf(0.11f * (float)i));
            hwv[i] = __float2bfloat16(0.15f * cosf(0.13f * (float)i));
        }
        for (int i = 0; i < 3 * C; ++i) {
            hsk[i] = __float2bfloat16(0.1f * sinf(0.07f * (float)i));
            hsv[i] = __float2bfloat16(0.1f * cosf(0.09f * (float)i));
        }
        __nv_bfloat16 *dk, *dv, *dwk, *dwv, *dsk1, *dsv1, *dsk2, *dsv2, *dok1, *dov1, *dok2, *dov2;
        CHECK_CUDA_TEST(cudaMalloc(&dk, T * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dv, T * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dwk, C * 4 * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dwv, C * 4 * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dsk1, 3 * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dsv1, 3 * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dsk2, 3 * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dsv2, 3 * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dok1, T * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dov1, T * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dok2, T * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dov2, T * C * 2));
        CHECK_CUDA_TEST(cudaMemcpy(dk, hk.data(), T * C * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dv, hv.data(), T * C * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dwk, hwk.data(), C * 4 * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dwv, hwv.data(), C * 4 * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dsk1, hsk.data(), 3 * C * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dsv1, hsv.data(), 3 * C * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dsk2, hsk.data(), 3 * C * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dsv2, hsv.data(), 3 * C * 2, cudaMemcpyHostToDevice));

        ink::launch_sconv_static(dk, dwk, dsk1, dok1, T, C, nullptr, nullptr);
        ink::launch_sconv_static(dv, dwv, dsv1, dov1, T, C, nullptr, nullptr);
        ink::launch_sconv_static_kv(dk, dwk, dsk2, dok2, dv, dwv, dsv2, dov2, T, C, nullptr, nullptr, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> o1(T * C), o2(T * C), s1(3 * C), s2(3 * C);
        CHECK_CUDA_TEST(cudaMemcpy(o1.data(), dok1, T * C * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(o2.data(), dok2, T * C * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < T * C; ++i) EXPECT_TRUE(fabsf(__bfloat162float(o1[i]) - __bfloat162float(o2[i])) < 1e-4f);
        CHECK_CUDA_TEST(cudaMemcpy(o1.data(), dov1, T * C * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(o2.data(), dov2, T * C * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < T * C; ++i) EXPECT_TRUE(fabsf(__bfloat162float(o1[i]) - __bfloat162float(o2[i])) < 1e-4f);
        CHECK_CUDA_TEST(cudaMemcpy(s1.data(), dsk1, 3 * C * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(s2.data(), dsk2, 3 * C * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 3 * C; ++i) EXPECT_TRUE(fabsf(__bfloat162float(s1[i]) - __bfloat162float(s2[i])) < 1e-4f);

        cudaFree(dk); cudaFree(dv); cudaFree(dwk); cudaFree(dwv);
        cudaFree(dsk1); cudaFree(dsv1); cudaFree(dsk2); cudaFree(dsv2);
        cudaFree(dok1); cudaFree(dov1); cudaFree(dok2); cudaFree(dov2);
    }

    {
        const int B = 3, max_slots = 5, n_kv_heads = 4, head_dim = 64, C = n_kv_heads * head_dim;
        std::vector<int32_t> hslots = {4, 1, 2};
        std::vector<int32_t> hoffsets = {0, 5, 6, 15};
        const int total_T = hoffsets.back();
        std::vector<__nv_bfloat16> hx(total_T * C), hw(C * 4), hdw(total_T * n_kv_heads * 4), hst(max_slots * 3 * C);
        for (int i = 0; i < total_T * C; ++i) hx[i] = __float2bfloat16(0.25f * sinf(0.07f * (float)i));
        for (int i = 0; i < C * 4; ++i) hw[i] = __float2bfloat16(0.15f * cosf(0.09f * (float)i));
        for (size_t i = 0; i < hdw.size(); ++i) hdw[i] = __float2bfloat16(0.1f * sinf(0.13f * (float)i));
        for (size_t i = 0; i < hst.size(); ++i) hst[i] = __float2bfloat16(0.1f * cosf(0.05f * (float)i));

        __nv_bfloat16 *dx, *dw, *ddw, *dst_ref, *dst_rag, *do_ref, *do_rag, *dgath;
        int32_t *dslots, *doffs, *dlast;
        CHECK_CUDA_TEST(cudaMalloc(&dx, total_T * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dw, C * 4 * 2));
        CHECK_CUDA_TEST(cudaMalloc(&ddw, hdw.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dst_ref, hst.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dst_rag, hst.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&do_ref, total_T * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&do_rag, total_T * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dgath, B * C * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dslots, B * 4));
        CHECK_CUDA_TEST(cudaMalloc(&doffs, (B + 1) * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dlast, B * 4));
        std::vector<int32_t> hlast = {4, 5, 14};
        CHECK_CUDA_TEST(cudaMemcpy(dx, hx.data(), total_T * C * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dw, hw.data(), C * 4 * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(ddw, hdw.data(), hdw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dst_ref, hst.data(), hst.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dst_rag, hst.data(), hst.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dslots, hslots.data(), B * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(doffs, hoffsets.data(), (B + 1) * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dlast, hlast.data(), B * 4, cudaMemcpyHostToDevice));

        for (int b = 0; b < B; ++b) {
            int off = hoffsets[b], len = hoffsets[b + 1] - off, sl = hslots[b];
            ink::launch_sconv_static(dx + off * C, dw, dst_ref + sl * 3 * C, do_ref + off * C, len, C, nullptr, nullptr);
        }
        ink::launch_sconv_static_ragged(dx, dw, dst_rag, dslots, doffs, do_rag, B, C, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> oref(total_T * C), orag(total_T * C), sref(hst.size()), srag(hst.size());
        CHECK_CUDA_TEST(cudaMemcpy(oref.data(), do_ref, total_T * C * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(orag.data(), do_rag, total_T * C * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(sref.data(), dst_ref, hst.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(srag.data(), dst_rag, hst.size() * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < total_T * C; ++i) EXPECT_TRUE(fabsf(__bfloat162float(oref[i]) - __bfloat162float(orag[i])) < 1e-4f);
        for (size_t i = 0; i < hst.size(); ++i) EXPECT_TRUE(fabsf(__bfloat162float(sref[i]) - __bfloat162float(srag[i])) < 1e-4f);

        CHECK_CUDA_TEST(cudaMemcpy(dst_ref, hst.data(), hst.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dst_rag, hst.data(), hst.size() * 2, cudaMemcpyHostToDevice));
        for (int b = 0; b < B; ++b) {
            int off = hoffsets[b], len = hoffsets[b + 1] - off, sl = hslots[b];
            ink::launch_sconv_dynamic(dx + off * C, dw, ddw + off * n_kv_heads * 4, dst_ref + sl * 3 * C,
                                      do_ref + off * C, len, n_kv_heads, head_dim, nullptr, nullptr);
        }
        ink::launch_sconv_dynamic_ragged(dx, dw, ddw, dst_rag, dslots, doffs, do_rag, B, n_kv_heads, head_dim, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        CHECK_CUDA_TEST(cudaMemcpy(oref.data(), do_ref, total_T * C * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(orag.data(), do_rag, total_T * C * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < total_T * C; ++i) EXPECT_TRUE(fabsf(__bfloat162float(oref[i]) - __bfloat162float(orag[i])) < 1e-4f);

        ink::launch_gather_rows_bf16(dx, dlast, dgath, B, C, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hgath(B * C);
        CHECK_CUDA_TEST(cudaMemcpy(hgath.data(), dgath, B * C * 2, cudaMemcpyDeviceToHost));
        for (int b = 0; b < B; ++b) {
            for (int c = 0; c < C; ++c) {
                EXPECT_TRUE(fabsf(__bfloat162float(hgath[b * C + c]) - __bfloat162float(hx[hlast[b] * C + c])) < 1e-6f);
            }
        }

        cudaFree(dx); cudaFree(dw); cudaFree(ddw); cudaFree(dst_ref); cudaFree(dst_rag);
        cudaFree(do_ref); cudaFree(do_rag); cudaFree(dgath);
        cudaFree(dslots); cudaFree(doffs); cudaFree(dlast);
    }
}

static void test_spark_hot_vocab_and_gather64k() {
    auto h_map = ink::build_hot_draft_vocab_map(200058, 65536, "", 199998);
    EXPECT_TRUE((int)h_map.size() == 65536);
    EXPECT_TRUE(h_map.front() == 0);
    EXPECT_TRUE(h_map.back() == 200057);
    EXPECT_TRUE(h_map[65475] == 65475);
    EXPECT_TRUE(h_map[65476] == 199998);

    const int M = 65536;
    const int D = 16;
    std::vector<__nv_bfloat16> h_src((size_t)M * D);
    std::vector<int32_t> h_idx(M);
    for (int m = 0; m < M; ++m) {
        h_idx[m] = M - 1 - m;
        for (int d = 0; d < D; ++d) {
            h_src[(size_t)m * D + d] = __float2bfloat16((float)((m + d) % 97) * 0.125f);
        }
    }
    __nv_bfloat16 *d_src = nullptr, *d_dst = nullptr;
    int32_t* d_idx = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_src, h_src.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_dst, h_src.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_idx, (size_t)M * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_idx, h_idx.data(), (size_t)M * sizeof(int32_t), cudaMemcpyHostToDevice));
    ink::launch_gather_bf16(d_src, d_idx, d_dst, M, D, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_dst(h_src.size());
    CHECK_CUDA_TEST(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    cudaFree(d_src); cudaFree(d_dst); cudaFree(d_idx);
    for (int m : {0, 1, 32768, 65534, 65535}) {
        for (int d = 0; d < D; ++d) {
            float got = __bfloat162float(h_dst[(size_t)m * D + d]);
            float ref = __bfloat162float(h_src[(size_t)h_idx[m] * D + d]);
            EXPECT_TRUE(fabsf(got - ref) < 1e-6f);
        }
    }
}

static void test_spark_vocab_parallel_argmax_val() {
    const int M = 4;
    const int V = 2048;
    const int V0 = 1024;
    const int V1 = V - V0;
    std::vector<float> h_full((size_t)M * V);
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < V; ++i) {
            h_full[(size_t)m * V + i] = -3.0f + 0.001f * (float)((i * 29 + m * 53) % V);
        }
    }
    h_full[0 * V + 123] = 18.0f;
    h_full[1 * V + 1500] = 22.0f;
    h_full[2 * V + 1023] = 15.0f;
    h_full[2 * V + 1024] = 15.0f;
    h_full[3 * V + 2047] = 40.0f;

    std::vector<float> h_r0((size_t)M * V0), h_r1((size_t)M * V1);
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < V0; ++i) h_r0[(size_t)m * V0 + i] = h_full[(size_t)m * V + i];
        for (int i = 0; i < V1; ++i) h_r1[(size_t)m * V1 + i] = h_full[(size_t)m * V + V0 + i];
    }

    float *d_r0 = nullptr, *d_r1 = nullptr, *d_v0 = nullptr, *d_v1 = nullptr;
    int32_t *d_i0 = nullptr, *d_i1 = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_r0, h_r0.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_r1, h_r1.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_v0, (size_t)M * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_v1, (size_t)M * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_i0, (size_t)M * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_i1, (size_t)M * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMemcpy(d_r0, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_r1, h_r1.data(), h_r1.size() * sizeof(float), cudaMemcpyHostToDevice));

    ink::launch_batched_argmax_val(d_r0, d_i0, d_v0, M, V0, 0, 30.0f, 0);
    ink::launch_batched_argmax_val(d_r1, d_i1, d_v1, M, V1, V0, 30.0f, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<float> v0(M), v1(M);
    std::vector<int32_t> i0(M), i1(M);
    CHECK_CUDA_TEST(cudaMemcpy(v0.data(), d_v0, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(v1.data(), d_v1, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(i0.data(), d_i0, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(i1.data(), d_i1, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost));
    cudaFree(d_r0); cudaFree(d_r1); cudaFree(d_v0); cudaFree(d_v1); cudaFree(d_i0); cudaFree(d_i1);

    int32_t expected[4] = {123, 1500, 1023, 2047};
    for (int m = 0; m < M; ++m) {
        int32_t best_id = i0[m];
        if (v1[m] > v0[m] || (v1[m] == v0[m] && i1[m] < i0[m])) best_id = i1[m];
        EXPECT_TRUE(best_id == expected[m]);
    }
}

static void test_spark_attn_res_singlepass_parity() {
    const int T = 40;
    const int D = 256;
    const int num_stack = 4;
    const int num_q = 3;
    const int stack_stride = T * D;
    std::vector<__nv_bfloat16> h_stack((size_t)num_stack * stack_stride);
    std::vector<__nv_bfloat16> h_last((size_t)T * D), h_add((size_t)T * D), h_nw((size_t)num_q * D);
    std::vector<float> h_q((size_t)num_q * D);
    for (size_t i = 0; i < h_stack.size(); ++i) h_stack[i] = __float2bfloat16(0.4f * sinf((float)i * 0.017f));
    for (size_t i = 0; i < h_last.size(); ++i) {
        h_last[i] = __float2bfloat16(0.3f * cosf((float)i * 0.023f));
        h_add[i] = __float2bfloat16(0.2f * sinf((float)i * 0.031f));
    }
    for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = 0.1f * cosf((float)i * 0.019f);
    for (size_t i = 0; i < h_nw.size(); ++i) h_nw[i] = __float2bfloat16(0.8f + 0.1f * sinf((float)i * 0.011f));

    __nv_bfloat16 *d_stack = nullptr, *d_last = nullptr, *d_add = nullptr, *d_nw = nullptr, *d_out = nullptr;
    float* d_q = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_stack, h_stack.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_last, h_last.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_add, h_add.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_nw, h_nw.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, (size_t)num_q * T * D * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * 4));
    CHECK_CUDA_TEST(cudaMemcpy(d_stack, h_stack.data(), h_stack.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_last, h_last.data(), h_last.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_add, h_add.data(), h_add.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * 4, cudaMemcpyHostToDevice));

    ink::launch_attn_res(d_stack, num_stack, stack_stride, d_last, d_add, d_q, num_q, d_nw, d_out, nullptr, T, D, 1e-6f, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out((size_t)num_q * T * D);
    CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * 2, cudaMemcpyDeviceToHost));
    cudaFree(d_stack); cudaFree(d_last); cudaFree(d_add); cudaFree(d_nw); cudaFree(d_out); cudaFree(d_q);

    float max_err = 0.0f;
    for (int t = 0; t < T; ++t) {
        int N = num_stack + 1;
        std::vector<std::vector<float>> vecs(N, std::vector<float>(D));
        std::vector<float> inv_rms(N);
        for (int n = 0; n < N; ++n) {
            float ss = 0.0f;
            for (int d = 0; d < D; ++d) {
                float v = (n < num_stack)
                    ? __bfloat162float(h_stack[(size_t)n * stack_stride + t * D + d])
                    : (__bfloat162float(h_last[t * D + d]) + __bfloat162float(h_add[t * D + d]));
                vecs[n][d] = v;
                ss += v * v;
            }
            inv_rms[n] = 1.0f / sqrtf(ss / (float)D + 1e-6f);
        }
        for (int q = 0; q < num_q; ++q) {
            std::vector<float> logits(N);
            float ml = -1e30f;
            for (int n = 0; n < N; ++n) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += h_q[q * D + d] * vecs[n][d];
                logits[n] = dot * inv_rms[n];
                ml = std::max(ml, logits[n]);
            }
            float se = 0.0f;
            std::vector<float> w(N);
            for (int n = 0; n < N; ++n) { w[n] = expf(logits[n] - ml); se += w[n]; }
            for (int n = 0; n < N; ++n) w[n] = (w[n] / se) * inv_rms[n];
            std::vector<float> acc(D, 0.0f);
            float oss = 0.0f;
            for (int d = 0; d < D; ++d) {
                for (int n = 0; n < N; ++n) acc[d] += w[n] * vecs[n][d];
                oss += acc[d] * acc[d];
            }
            float rstd = 1.0f / sqrtf(oss / (float)D + 1e-6f);
            for (int d = 0; d < D; ++d) {
                float ref = acc[d] * rstd * __bfloat162float(h_nw[q * D + d]);
                float got = __bfloat162float(h_out[((size_t)q * T + t) * D + d]);
                max_err = std::max(max_err, fabsf(got - ref));
            }
        }
    }
    EXPECT_TRUE(max_err < 2e-2f);
}

static void test_spark_attn_prefill_inline_rel_parity() {
    const int T = 64;
    const int n_heads = 6;
    const int n_kv_heads = 2;
    const int head_dim = 128;
    const int d_rel = 16;
    const int rel_extent = 64;
    const int cap = 128;
    const int kv_dim = n_kv_heads * head_dim;

    std::vector<__nv_bfloat16> h_q((size_t)T * n_heads * head_dim);
    std::vector<__nv_bfloat16> h_k((size_t)cap * kv_dim), h_v((size_t)cap * kv_dim);
    std::vector<__nv_bfloat16> h_r((size_t)T * n_heads * d_rel);
    std::vector<__nv_bfloat16> h_rp((size_t)d_rel * rel_extent);
    std::vector<__nv_bfloat16> h_rel((size_t)T * n_heads * rel_extent);
    std::vector<__nv_bfloat16> h_gate((size_t)T * n_heads * head_dim);
    std::vector<__nv_bfloat16> h_sinks((size_t)T * n_heads);

    for (size_t i = 0; i < h_q.size(); ++i) {
        h_q[i] = __float2bfloat16(0.25f * sinf((float)i * 0.013f));
        h_gate[i] = __float2bfloat16(0.5f * cosf((float)i * 0.019f));
    }
    for (size_t i = 0; i < h_k.size(); ++i) {
        h_k[i] = __float2bfloat16(0.25f * cosf((float)i * 0.017f));
        h_v[i] = __float2bfloat16(0.35f * sinf((float)i * 0.021f));
    }
    for (size_t i = 0; i < h_r.size(); ++i) h_r[i] = __float2bfloat16(0.2f * sinf((float)i * 0.029f));
    for (size_t i = 0; i < h_rp.size(); ++i) h_rp[i] = __float2bfloat16(0.2f * cosf((float)i * 0.037f));
    for (size_t i = 0; i < h_sinks.size(); ++i) h_sinks[i] = __float2bfloat16(-1.0f);

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            for (int d = 0; d < rel_extent; ++d) {
                float s = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    s += __bfloat162float(h_r[((size_t)t * n_heads + h) * d_rel + k]) *
                         __bfloat162float(h_rp[(size_t)k * rel_extent + d]);
                }
                h_rel[((size_t)t * n_heads + h) * rel_extent + d] = __float2bfloat16(s);
            }
        }
    }

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_r = nullptr, *d_rp = nullptr;
    __nv_bfloat16 *d_rel_mat = nullptr, *d_gate = nullptr, *d_sinks = nullptr, *d_o1 = nullptr, *d_o2 = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_k, h_k.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_v, h_v.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_r, h_r.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_rp, h_rp.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_rel_mat, h_rel.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_gate, h_gate.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_sinks, h_sinks.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_o1, h_q.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_o2, h_q.size() * 2));
    CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_r, h_r.data(), h_r.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_rp, h_rp.data(), h_rp.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_rel_mat, h_rel.data(), h_rel.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 2, cudaMemcpyHostToDevice));

    ink::launch_attention(d_q, d_k, d_v, d_rel_mat, d_gate, d_sinks, d_o1, nullptr,
                          0, nullptr, T, cap, true, rel_extent, n_heads, n_kv_heads, head_dim, rel_extent, 0);
    ink::launch_attention(d_q, d_k, d_v, nullptr, d_gate, d_sinks, d_o2, nullptr,
                          0, nullptr, T, cap, true, rel_extent, n_heads, n_kv_heads, head_dim, rel_extent, 0,
                          nullptr, nullptr, nullptr, nullptr, nullptr, d_r, d_rp);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> o1(h_q.size()), o2(h_q.size());
    CHECK_CUDA_TEST(cudaMemcpy(o1.data(), d_o1, o1.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(o2.data(), d_o2, o2.size() * 2, cudaMemcpyDeviceToHost));
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_r); cudaFree(d_rp);
    cudaFree(d_rel_mat); cudaFree(d_gate); cudaFree(d_sinks); cudaFree(d_o1); cudaFree(d_o2);

    float max_err = 0.0f;
    for (size_t i = 0; i < o1.size(); ++i) {
        max_err = std::max(max_err, fabsf(__bfloat162float(o1[i]) - __bfloat162float(o2[i])));
    }
    EXPECT_TRUE(max_err < 1e-2f);
}

static void test_sampled_verify_extract_and_tp2_parity() {
    const int T = 8;
    const int num_draft = T - 1;
    const int V = 200058;
    const int V0 = (V + 1) / 2;
    const int V1 = V - V0;
    const float softcap = 30.0f;
    const float temp = 0.6f;
    const float top_p = 0.95f;

    std::vector<float> h_logits((size_t)T * (size_t)V, -6.0f);
    std::mt19937 gen(54321);
    std::uniform_real_distribution<float> noise(-2.5f, 0.5f);
    int32_t drafts[7] = {10, 200, 100050, 101, 50000, 150000, 77};
    for (int m = 0; m < T; ++m) {
        float* row = h_logits.data() + (size_t)m * (size_t)V;
        for (int i = 0; i < V; ++i) {
            row[i] = -8.0f + 0.5f * std::sin(0.013f * (float)(i + m * 17));
        }
        int base_tok = (m < num_draft) ? drafts[m] : 42;
        for (int k = 0; k < 24; ++k) {
            int idx = (base_tok + k * 7919) % V;
            row[idx] = 10.0f - 0.35f * (float)k + noise(gen) * 0.2f;
        }
        row[101] = 8.2f;
    }

    ink::ThinkingBudgetTracker tracker;
    tracker.budget = 10;
    tracker.thinking_id = 100;
    tracker.end_message_id = 101;
    tracker.in_thinking = true;
    tracker.thinking_tokens = 12;

    ink::SampledVerifyExtractArgs args{};
    ink::fill_verify_row_args(args, 0, num_draft, drafts, temp, top_p, &tracker);

    float* d_logits = nullptr;
    ink::SampledRowSummary* d_sums = nullptr;
    ink::SampledCand* d_cands = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_sums, 16 * sizeof(ink::SampledRowSummary)));
    CHECK_CUDA_TEST(cudaMalloc(&d_cands, 16 * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand)));
    CHECK_CUDA_TEST(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    ink::launch_sampled_verify_extract(
        d_logits, d_sums, d_cands, T, 0, V, 0, V, softcap, args, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<ink::SampledRowSummary> h_sums(T);
    std::vector<ink::SampledCand> h_cands((size_t)T * ink::kSampledVerifyMaxCand);
    CHECK_CUDA_TEST(cudaMemcpy(h_sums.data(), d_sums, T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_cands.data(), d_cands, h_cands.size() * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));

    for (int m = 0; m < T; ++m) {
        const ink::SampledCand* rc[1] = {h_cands.data() + (size_t)m * ink::kSampledVerifyMaxCand};
        std::vector<std::pair<double, int32_t>> gpu_dist;
        EXPECT_TRUE(ink::build_filtered_distribution_from_shards(&h_sums[m], rc, 1, V, temp, top_p, gpu_dist));
        auto cpu_dist = ink::build_filtered_distribution(
            h_logits.data() + (size_t)m * (size_t)V, V, temp, top_p, softcap,
            args.bias_toks[m], args.bias_vals[m]);
        EXPECT_TRUE(gpu_dist.size() == cpu_dist.size());
        for (size_t k = 0; k < cpu_dist.size(); ++k) {
            EXPECT_TRUE(gpu_dist[k].second == cpu_dist[k].second);
            EXPECT_TRUE(std::fabs(gpu_dist[k].first - cpu_dist[k].first) < 1e-4);
        }
    }

    for (uint32_t seed = 1; seed <= 20; ++seed) {
        std::mt19937 rng_cpu(seed);
        std::mt19937 rng_gpu(seed);
        auto cpu_res = ink::speculative_verify_sequence(
            h_logits.data(), num_draft, V, drafts, temp, top_p, rng_cpu, softcap, nullptr, &tracker);
        ink::SpecVerifyResult gpu_res{};
        EXPECT_TRUE(ink::speculative_verify_from_shards(
            h_sums.data(), h_cands.data(), 1, T, 0, num_draft, V, drafts, temp, top_p, rng_gpu, gpu_res));
        EXPECT_TRUE(gpu_res.accepted == cpu_res.accepted);
        EXPECT_TRUE(gpu_res.next_token == cpu_res.next_token);
    }

    std::vector<float> s0((size_t)T * (size_t)V0), s1((size_t)T * (size_t)V1);
    for (int m = 0; m < T; ++m) {
        std::memcpy(s0.data() + (size_t)m * (size_t)V0, h_logits.data() + (size_t)m * (size_t)V, (size_t)V0 * sizeof(float));
        std::memcpy(s1.data() + (size_t)m * (size_t)V1, h_logits.data() + (size_t)m * (size_t)V + V0, (size_t)V1 * sizeof(float));
    }
    for (int i = 0; i < V1; ++i) s1[i] = -5.0f;
    for (int i = 0; i < V1; ++i) h_logits[V0 + i] = -5.0f;

    float *d_s0 = nullptr, *d_s1 = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_s0, s0.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_s1, s1.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMemcpy(d_s0, s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s1, s1.data(), s1.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<ink::SampledRowSummary> tp_sums((size_t)2 * (size_t)T);
    std::vector<ink::SampledCand> tp_cands((size_t)2 * (size_t)T * ink::kSampledVerifyMaxCand);

    ink::launch_sampled_verify_extract(d_s0, d_sums, d_cands, T, 0, V0, 0, V, softcap, args, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(tp_sums.data(), d_sums, T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(tp_cands.data(), d_cands, (size_t)T * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));

    ink::launch_sampled_verify_extract(d_s1, d_sums, d_cands, T, 0, V1, V0, V, softcap, args, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(tp_sums.data() + T, d_sums, T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(tp_cands.data() + (size_t)T * ink::kSampledVerifyMaxCand, d_cands,
                               (size_t)T * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));

    for (uint32_t seed = 1; seed <= 10; ++seed) {
        std::mt19937 rng_cpu(seed);
        std::mt19937 rng_tp(seed);
        auto cpu_res = ink::speculative_verify_sequence(
            h_logits.data(), num_draft, V, drafts, temp, top_p, rng_cpu, softcap, nullptr, &tracker);
        ink::SpecVerifyResult tp_res{};
        EXPECT_TRUE(ink::speculative_verify_from_shards(
            tp_sums.data(), tp_cands.data(), 2, T, 0, num_draft, V, drafts, temp, top_p, rng_tp, tp_res));
        EXPECT_TRUE(tp_res.accepted == cpu_res.accepted);
        EXPECT_TRUE(tp_res.next_token == cpu_res.next_token);
    }

    std::vector<float> flat((size_t)T * (size_t)V, 0.0f);
    CHECK_CUDA_TEST(cudaMemcpy(d_logits, flat.data(), flat.size() * sizeof(float), cudaMemcpyHostToDevice));
    ink::SampledVerifyExtractArgs fargs{};
    ink::fill_verify_row_args(fargs, 0, num_draft, drafts, 5.0f, 0.95f, nullptr);
    ink::launch_sampled_verify_extract(d_logits, d_sums, d_cands, T, 0, V, 0, V, softcap, fargs, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(h_sums.data(), d_sums, T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_cands.data(), d_cands, h_cands.size() * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));
    std::mt19937 rng_fb(999);
    std::mt19937 rng_before = rng_fb;
    ink::SpecVerifyResult fb_res{};
    EXPECT_TRUE(!ink::speculative_verify_from_shards(
        h_sums.data(), h_cands.data(), 1, T, 0, num_draft, V, drafts, 5.0f, 0.95f, rng_fb, fb_res));
    EXPECT_TRUE(rng_fb == rng_before);

    cudaFree(d_s0);
    cudaFree(d_s1);
    cudaFree(d_logits);
    cudaFree(d_sums);
    cudaFree(d_cands);
}

static void test_blackwell_fa2_prefill_parity() {
    const int T = 96;
    const int n_heads = 24;
    const int n_kv = 8;
    const int D = 128;
    const int d_rel = 16;
    const int rel_extent = 1024;
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);

    auto run_case = [&](bool is_local, int start_pos, int window_size, bool use_fp8) {
        const int total_pos = start_pos + T;
        const int num_blocks = (total_pos + 63) / 64;
        const int cap = is_local ? (window_size + T + 32) : (num_blocks * 64);

        std::vector<__nv_bfloat16> h_Q((size_t)T * n_heads * D);
        std::vector<__nv_bfloat16> h_R((size_t)T * n_heads * d_rel);
        std::vector<__nv_bfloat16> h_rel_proj((size_t)d_rel * rel_extent);
        std::vector<__nv_bfloat16> h_gate((size_t)T * n_heads * D);
        std::vector<__nv_bfloat16> h_sinks((size_t)T * n_heads);
        for (size_t i = 0; i < h_Q.size(); ++i) h_Q[i] = __float2bfloat16(0.35f * sinf((float)i * 0.017f));
        for (size_t i = 0; i < h_R.size(); ++i) h_R[i] = __float2bfloat16(0.25f * cosf((float)i * 0.031f));
        for (size_t i = 0; i < h_rel_proj.size(); ++i) h_rel_proj[i] = __float2bfloat16(0.15f * sinf((float)i * 0.023f));
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = __float2bfloat16(0.4f * cosf((float)i * 0.011f));
        for (size_t i = 0; i < h_sinks.size(); ++i) h_sinks[i] = __float2bfloat16(-0.5f + 0.2f * sinf((float)i * 0.13f));

        std::vector<int32_t> h_bt(num_blocks);
        for (int b = 0; b < num_blocks; ++b) h_bt[b] = num_blocks - 1 - b;

        std::vector<__nv_bfloat16> h_K_bf16((size_t)cap * n_kv * D, __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> h_V_bf16((size_t)cap * n_kv * D, __float2bfloat16(0.0f));
        std::vector<uint8_t> h_K_fp8((size_t)cap * n_kv * D, 0);
        std::vector<uint8_t> h_V_fp8((size_t)cap * n_kv * D, 0);
        std::vector<float> h_K_sc((size_t)cap * n_kv, 1.0f);
        std::vector<float> h_V_sc((size_t)cap * n_kv, 1.0f);
        std::vector<float> ref_K((size_t)total_pos * n_kv * D, 0.0f);
        std::vector<float> ref_V((size_t)total_pos * n_kv * D, 0.0f);

        for (int p = 0; p < total_pos; ++p) {
            int64_t slot = is_local ? (int64_t)(p % cap) : ((int64_t)h_bt[p >> 6] * 64 + (p & 63));
            for (int kv = 0; kv < n_kv; ++kv) {
                float k_vals[128], v_vals[128];
                float km = 0.0f, vm = 0.0f;
                for (int d = 0; d < D; ++d) {
                    int idx = (p * n_kv + kv) * D + d;
                    k_vals[d] = 0.5f * sinf((float)idx * 0.019f + 0.1f);
                    v_vals[d] = 0.6f * cosf((float)idx * 0.013f - 0.2f);
                    km = fmaxf(km, fabsf(k_vals[d]));
                    vm = fmaxf(vm, fabsf(v_vals[d]));
                }
                if (use_fp8) {
                    float ks = fmaxf(km / 448.0f, 1e-6f);
                    float vs = fmaxf(vm / 448.0f, 1e-6f);
                    h_K_sc[slot * n_kv + kv] = ks;
                    h_V_sc[slot * n_kv + kv] = vs;
                    for (int d = 0; d < D; ++d) {
                        uint8_t kq = (uint8_t)__nv_cvt_float_to_fp8(k_vals[d] / ks, __NV_SATFINITE, __NV_E4M3);
                        uint8_t vq = (uint8_t)__nv_cvt_float_to_fp8(v_vals[d] / vs, __NV_SATFINITE, __NV_E4M3);
                        h_K_fp8[(slot * n_kv + kv) * D + d] = kq;
                        h_V_fp8[(slot * n_kv + kv) * D + d] = vq;
                        __half_raw kh = __nv_cvt_fp8_to_halfraw(kq, __NV_E4M3);
                        __half_raw vh = __nv_cvt_fp8_to_halfraw(vq, __NV_E4M3);
                        ref_K[(size_t)(p * n_kv + kv) * D + d] = __half2float(__half(kh)) * ks;
                        ref_V[(size_t)(p * n_kv + kv) * D + d] = __half2float(__half(vh)) * vs;
                    }
                } else {
                    for (int d = 0; d < D; ++d) {
                        __nv_bfloat16 kb = __float2bfloat16(k_vals[d]);
                        __nv_bfloat16 vb = __float2bfloat16(v_vals[d]);
                        h_K_bf16[(slot * n_kv + kv) * D + d] = kb;
                        h_V_bf16[(slot * n_kv + kv) * D + d] = vb;
                        ref_K[(size_t)(p * n_kv + kv) * D + d] = __bfloat162float(kb);
                        ref_V[(size_t)(p * n_kv + kv) * D + d] = __bfloat162float(vb);
                    }
                }
            }
        }

        __nv_bfloat16 *d_Q = nullptr, *d_R = nullptr, *d_rp = nullptr, *d_gate = nullptr, *d_sinks = nullptr, *d_out = nullptr;
        __nv_bfloat16 *d_Kb = nullptr, *d_Vb = nullptr;
        uint8_t *d_Kf = nullptr, *d_Vf = nullptr;
        float *d_Ks = nullptr, *d_Vs = nullptr;
        int32_t *d_bt = nullptr;

        CHECK_CUDA_TEST(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_R, h_R.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_rp, h_rel_proj.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_gate, h_gate.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_out, h_Q.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_rp, h_rel_proj.data(), h_rel_proj.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        if (use_fp8) {
            CHECK_CUDA_TEST(cudaMalloc(&d_Kf, h_K_fp8.size()));
            CHECK_CUDA_TEST(cudaMalloc(&d_Vf, h_V_fp8.size()));
            CHECK_CUDA_TEST(cudaMalloc(&d_Ks, h_K_sc.size() * sizeof(float)));
            CHECK_CUDA_TEST(cudaMalloc(&d_Vs, h_V_sc.size() * sizeof(float)));
            CHECK_CUDA_TEST(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
            CHECK_CUDA_TEST(cudaMemcpy(d_Kf, h_K_fp8.data(), h_K_fp8.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_Vf, h_V_fp8.data(), h_V_fp8.size(), cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_Ks, h_K_sc.data(), h_K_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_Vs, h_V_sc.data(), h_V_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        } else {
            CHECK_CUDA_TEST(cudaMalloc(&d_Kb, h_K_bf16.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA_TEST(cudaMalloc(&d_Vb, h_V_bf16.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA_TEST(cudaMemcpy(d_Kb, h_K_bf16.data(), h_K_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_Vb, h_V_bf16.data(), h_V_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }

        ink::launch_attention(
            d_Q, d_Kb, d_Vb, nullptr, d_gate, d_sinks, d_out, nullptr,
            start_pos, nullptr, T, cap, is_local, window_size,
            n_heads, n_kv, D, rel_extent, 0,
            d_Kf, d_Vf, d_Ks, d_Vs, d_bt, d_R, d_rp);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_out(h_Q.size());
        CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        const int check_ts[] = {0, 15, 31, 63, 64, 95};
        for (int t : check_ts) {
            int q_pos = start_pos + t;
            int k_start = is_local ? std::max(0, q_pos - window_size + 1) : 0;
            for (int h = 0; h < n_heads; h += 5) {
                int kv = h / 3;
                float m_val = __bfloat162float(h_sinks[t * n_heads + h]);
                std::vector<float> scores(q_pos - k_start + 1);
                for (int kp = k_start; kp <= q_pos; ++kp) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) {
                        dot += __bfloat162float(h_Q[(t * n_heads + h) * D + d]) * ref_K[(size_t)(kp * n_kv + kv) * D + d];
                    }
                    dot *= inv_sqrt_d;
                    int dist = q_pos - kp;
                    if (dist >= 0 && dist < rel_extent) {
                        float rb = 0.0f;
                        for (int rk = 0; rk < d_rel; ++rk) {
                            rb += __bfloat162float(h_R[(t * n_heads + h) * d_rel + rk]) * __bfloat162float(h_rel_proj[rk * rel_extent + dist]);
                        }
                        dot += rb;
                    }
                    scores[kp - k_start] = dot;
                    m_val = fmaxf(m_val, dot);
                }
                float l_val = expf(__bfloat162float(h_sinks[t * n_heads + h]) - m_val);
                std::vector<float> acc(D, 0.0f);
                for (int kp = k_start; kp <= q_pos; ++kp) {
                    float p = expf(scores[kp - k_start] - m_val);
                    l_val += p;
                    for (int d = 0; d < D; ++d) {
                        acc[d] += p * ref_V[(size_t)(kp * n_kv + kv) * D + d];
                    }
                }
                for (int d = 0; d < D; ++d) {
                    float g = __bfloat162float(h_gate[(t * n_heads + h) * D + d]);
                    float ref = (acc[d] / l_val) * (1.0f / (1.0f + expf(-g)));
                    float got = __bfloat162float(h_out[(t * n_heads + h) * D + d]);
                    max_err = fmaxf(max_err, fabsf(got - ref));
                }
            }
        }
        EXPECT_TRUE(max_err < 2.5e-2f);

        cudaFree(d_Q); cudaFree(d_R); cudaFree(d_rp); cudaFree(d_gate); cudaFree(d_sinks); cudaFree(d_out);
        if (d_Kb) cudaFree(d_Kb);
        if (d_Vb) cudaFree(d_Vb);
        if (d_Kf) cudaFree(d_Kf);
        if (d_Vf) cudaFree(d_Vf);
        if (d_Ks) cudaFree(d_Ks);
        if (d_Vs) cudaFree(d_Vs);
        if (d_bt) cudaFree(d_bt);
    };

    run_case(true, 40, 64, false);
    run_case(false, 1088, 1024, true);
}

static void test_blackwell_mxfp8_quant_and_matmul_parity() {
    const int M = 96;
    const int M_pad = ((M + 15) / 16) * 16;
    const int M_sc_rows = ((M_pad + 127) / 128) * 128;
    const int N = 256;
    const int N_sc_rows = ((N + 127) / 128) * 128;
    const int K = 256;
    const int K_s = K / 32;

    std::vector<__nv_bfloat16> h_X((size_t)M * K);
    std::vector<__nv_bfloat16> h_W((size_t)N * K);
    for (size_t i = 0; i < h_X.size(); ++i) h_X[i] = __float2bfloat16(0.5f * sinf((float)i * 0.013f));
    for (size_t i = 0; i < h_W.size(); ++i) h_W[i] = __float2bfloat16(0.4f * cosf((float)i * 0.017f));

    __nv_bfloat16 *d_X = nullptr, *d_W = nullptr, *d_Y = nullptr;
    uint8_t *d_Xf = nullptr, *d_Xs = nullptr, *d_Wf = nullptr, *d_Ws = nullptr;
    void* d_ws = nullptr;
    const size_t ws_bytes = 4 * 1024 * 1024;
    CHECK_CUDA_TEST(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_Y, (size_t)M_pad * N * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_Xf, (size_t)M_pad * K));
    CHECK_CUDA_TEST(cudaMalloc(&d_Xs, (size_t)M_sc_rows * K_s));
    CHECK_CUDA_TEST(cudaMalloc(&d_Wf, (size_t)N * K));
    CHECK_CUDA_TEST(cudaMalloc(&d_Ws, (size_t)N_sc_rows * K_s));
    CHECK_CUDA_TEST(cudaMalloc(&d_ws, ws_bytes));
    CHECK_CUDA_TEST(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    ink::launch_quantize_bf16_to_mxfp8(d_X, d_Xf, d_Xs, M, M_pad, K, 0);
    ink::launch_quantize_bf16_to_mxfp8(d_W, d_Wf, d_Ws, N, N, K, 0);

    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, ld = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    EXPECT_TRUE(cublasLtCreate(&lt) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
    cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
    cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    EXPECT_TRUE(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_Ws, sizeof(d_Ws)) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_Xs, sizeof(d_Xs)) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatrixLayoutCreate(&la, CUDA_R_8F_E4M3, K, N, K) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatrixLayoutCreate(&lb, CUDA_R_8F_E4M3, K, M_pad, K) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatrixLayoutCreate(&ld, CUDA_R_16BF, N, M_pad, N) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)) == CUBLAS_STATUS_SUCCESS);
    cublasLtMatmulHeuristicResult_t heur{};
    int ret = 0;
    EXPECT_TRUE(cublasLtMatmulAlgoGetHeuristic(lt, desc, la, lb, ld, ld, pref, 1, &heur, &ret) == CUBLAS_STATUS_SUCCESS);
    EXPECT_TRUE(ret > 0);
    float alpha = 1.0f, beta = 0.0f;
    EXPECT_TRUE(cublasLtMatmul(lt, desc, &alpha, d_Wf, la, d_Xf, lb, &beta, d_Y, ld, d_Y, ld, &heur.algo, d_ws, ws_bytes, 0) == CUBLAS_STATUS_SUCCESS);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_Y((size_t)M_pad * N);
    CHECK_CUDA_TEST(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    double err_sq = 0.0, ref_sq = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) {
                ref += __bfloat162float(h_X[m * K + k]) * __bfloat162float(h_W[n * K + k]);
            }
            float got = __bfloat162float(h_Y[m * N + n]);
            double diff = (double)got - (double)ref;
            err_sq += diff * diff;
            ref_sq += (double)ref * (double)ref;
        }
    }
    double rel_rmse = sqrt(err_sq / fmax(ref_sq, 1e-12));
    EXPECT_TRUE(rel_rmse < 3e-2);

    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(la);
    cublasLtMatrixLayoutDestroy(lb);
    cublasLtMatrixLayoutDestroy(ld);
    cublasLtMatmulDescDestroy(desc);
    cublasLtDestroy(lt);
    cudaFree(d_X); cudaFree(d_W); cudaFree(d_Y);
    cudaFree(d_Xf); cudaFree(d_Xs); cudaFree(d_Wf); cudaFree(d_Ws); cudaFree(d_ws);

    {
        const int Ts = 8;
        const int qd = 1536, rd = 192, nh = 12;
        const int unpadded = 2 * qd + rd + nh;
        const int padded = ((unpadded + 127) / 128) * 128;
        for (int rs : {unpadded, padded}) {
            std::vector<__nv_bfloat16> h_in((size_t)Ts * rs, __float2bfloat16(0.0f));
            for (int t = 0; t < Ts; ++t) {
                for (int c = 0; c < unpadded; ++c) {
                    h_in[(size_t)t * rs + c] = __float2bfloat16(0.1f * sinf((float)(t * unpadded + c) * 0.01f));
                }
            }
            __nv_bfloat16 *di = nullptr, *dq = nullptr, *dr = nullptr, *dg = nullptr, *ds = nullptr;
            CHECK_CUDA_TEST(cudaMalloc(&di, h_in.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dq, (size_t)Ts * qd * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dr, (size_t)Ts * rd * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dg, (size_t)Ts * qd * 2));
            CHECK_CUDA_TEST(cudaMalloc(&ds, (size_t)Ts * nh * 2));
            CHECK_CUDA_TEST(cudaMemcpy(di, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
            ink::launch_split_qrgs(di, dq, dr, dg, ds, Ts, qd, rd, nh, 0, rs);
            CHECK_CUDA_TEST(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hq((size_t)Ts * qd), hs((size_t)Ts * nh);
            CHECK_CUDA_TEST(cudaMemcpy(hq.data(), dq, hq.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA_TEST(cudaMemcpy(hs.data(), ds, hs.size() * 2, cudaMemcpyDeviceToHost));
            for (int t = 0; t < Ts; ++t) {
                EXPECT_TRUE(__bfloat162float(hq[(size_t)t * qd + 13]) == __bfloat162float(h_in[(size_t)t * rs + 13]));
                EXPECT_TRUE(__bfloat162float(hs[(size_t)t * nh + 7]) == __bfloat162float(h_in[(size_t)t * rs + 2 * qd + rd + 7]));
            }
            cudaFree(di); cudaFree(dq); cudaFree(dr); cudaFree(dg); cudaFree(ds);
        }
    }
}

static void test_blackwell_fused_loop_ctrl_and_multiq_attn_res_parity() {
    const int T = 72;
    const int D = 2304;
    const int rank = 64;
    const float eps = 1e-6f;

    {
        const int num_stack = 3;
        const int num_q = 4;
        const int stride = T * D;
        std::vector<__nv_bfloat16> h_stack((size_t)num_stack * stride);
        std::vector<__nv_bfloat16> h_last((size_t)T * D);
        std::vector<__nv_bfloat16> h_add((size_t)T * D);
        std::vector<float> h_q((size_t)num_q * D);
        std::vector<__nv_bfloat16> h_nw((size_t)num_q * D);
        for (size_t i = 0; i < h_stack.size(); ++i) h_stack[i] = __float2bfloat16(0.4f * sinf((float)i * 0.007f));
        for (size_t i = 0; i < h_last.size(); ++i) h_last[i] = __float2bfloat16(0.3f * cosf((float)i * 0.011f));
        for (size_t i = 0; i < h_add.size(); ++i) h_add[i] = __float2bfloat16(0.2f * sinf((float)i * 0.019f));
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = 0.02f * cosf((float)i * 0.029f);
        for (size_t i = 0; i < h_nw.size(); ++i) h_nw[i] = __float2bfloat16(0.8f + 0.2f * sinf((float)i * 0.017f));

        __nv_bfloat16 *d_stack = nullptr, *d_last = nullptr, *d_add = nullptr, *d_nw = nullptr, *d_ob = nullptr;
        float *d_q = nullptr, *d_of = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_stack, h_stack.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_last, h_last.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_add, h_add.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_nw, h_nw.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_ob, (size_t)num_q * T * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_of, (size_t)num_q * T * D * sizeof(float)));
        CHECK_CUDA_TEST(cudaMemcpy(d_stack, h_stack.data(), h_stack.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_last, h_last.data(), h_last.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_add, h_add.data(), h_add.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));

        ink::launch_attn_res(d_stack, num_stack, stride, d_last, d_add, d_q, num_q, nullptr, nullptr, d_of, T, D, eps, 0);
        ink::launch_attn_res(d_stack, num_stack, stride, d_last, nullptr, d_q, 3, d_nw, d_ob, nullptr, T, D, eps, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<float> h_of((size_t)num_q * T * D);
        std::vector<__nv_bfloat16> h_ob((size_t)3 * T * D);
        CHECK_CUDA_TEST(cudaMemcpy(h_of.data(), d_of, h_of.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(h_ob.data(), d_ob, h_ob.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        float max_err_f = 0.0f, max_err_b = 0.0f;
        const int check_ts[] = {0, 17, 71};
        for (int t : check_ts) {
            int N = num_stack + 1;
            std::vector<std::vector<float>> vecs(N, std::vector<float>(D));
            std::vector<float> inv_rms(N);
            for (int n = 0; n < N; ++n) {
                float ss = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float v = (n < num_stack)
                        ? __bfloat162float(h_stack[(size_t)n * stride + (size_t)t * D + d])
                        : (__bfloat162float(h_last[(size_t)t * D + d]) + __bfloat162float(h_add[(size_t)t * D + d]));
                    vecs[n][d] = v;
                    ss += v * v;
                }
                inv_rms[n] = 1.0f / sqrtf(ss / (float)D + 1e-6f);
            }
            for (int q = 0; q < num_q; ++q) {
                std::vector<float> lg(N);
                float ml = -1e30f;
                for (int n = 0; n < N; ++n) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += h_q[q * D + d] * vecs[n][d];
                    lg[n] = dot * inv_rms[n];
                    ml = fmaxf(ml, lg[n]);
                }
                float se = 0.0f;
                for (int n = 0; n < N; ++n) { lg[n] = expf(lg[n] - ml); se += lg[n]; }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int n = 0; n < N; ++n) acc += (lg[n] / se) * inv_rms[n] * vecs[n][d];
                    max_err_f = fmaxf(max_err_f, fabsf(h_of[((size_t)q * T + t) * D + d] - acc));
                }
            }
            for (int n = 0; n < N; ++n) {
                float ss = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float v = (n < num_stack)
                        ? __bfloat162float(h_stack[(size_t)n * stride + (size_t)t * D + d])
                        : __bfloat162float(h_last[(size_t)t * D + d]);
                    vecs[n][d] = v;
                    ss += v * v;
                }
                inv_rms[n] = 1.0f / sqrtf(ss / (float)D + 1e-6f);
            }
            for (int q = 0; q < 3; ++q) {
                std::vector<float> lg(N);
                float ml = -1e30f;
                for (int n = 0; n < N; ++n) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += h_q[q * D + d] * vecs[n][d];
                    lg[n] = dot * inv_rms[n];
                    ml = fmaxf(ml, lg[n]);
                }
                float se = 0.0f;
                for (int n = 0; n < N; ++n) { lg[n] = expf(lg[n] - ml); se += lg[n]; }
                std::vector<float> acc(D, 0.0f);
                float oss = 0.0f;
                for (int d = 0; d < D; ++d) {
                    for (int n = 0; n < N; ++n) acc[d] += (lg[n] / se) * inv_rms[n] * vecs[n][d];
                    oss += acc[d] * acc[d];
                }
                float rstd = 1.0f / sqrtf(oss / (float)D + eps);
                for (int d = 0; d < D; ++d) {
                    float ref = acc[d] * rstd * __bfloat162float(h_nw[q * D + d]);
                    float got = __bfloat162float(h_ob[((size_t)q * T + t) * D + d]);
                    max_err_b = fmaxf(max_err_b, fabsf(got - ref));
                }
            }
        }
        EXPECT_TRUE(max_err_f < 2e-3f);
        EXPECT_TRUE(max_err_b < 2e-2f);
        cudaFree(d_stack); cudaFree(d_last); cudaFree(d_add); cudaFree(d_nw); cudaFree(d_q); cudaFree(d_ob); cudaFree(d_of);
    }

    {
        std::vector<float> h_dest((size_t)T * D);
        std::vector<float> h_msg((size_t)T * D);
        std::vector<__nv_bfloat16> h_wd((size_t)rank * 2 * D);
        std::vector<__nv_bfloat16> h_wg((size_t)D * rank);
        std::vector<__nv_bfloat16> h_wf((size_t)D * rank);
        std::vector<__nv_bfloat16> h_nw(D);
        for (size_t i = 0; i < h_dest.size(); ++i) h_dest[i] = 0.5f * sinf((float)i * 0.013f);
        for (size_t i = 0; i < h_msg.size(); ++i) h_msg[i] = 0.4f * cosf((float)i * 0.017f);
        for (size_t i = 0; i < h_wd.size(); ++i) h_wd[i] = __float2bfloat16(0.05f * sinf((float)i * 0.019f));
        for (size_t i = 0; i < h_wg.size(); ++i) h_wg[i] = __float2bfloat16(0.08f * cosf((float)i * 0.023f));
        for (size_t i = 0; i < h_wf.size(); ++i) h_wf[i] = __float2bfloat16(0.07f * sinf((float)i * 0.029f));
        for (size_t i = 0; i < h_nw.size(); ++i) h_nw[i] = __float2bfloat16(0.9f + 0.1f * cosf((float)i * 0.031f));

        float *d_dest = nullptr, *d_msg = nullptr;
        __nv_bfloat16 *d_wd = nullptr, *d_wg = nullptr, *d_wf = nullptr, *d_nw = nullptr, *d_h = nullptr, *d_out = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_dest, h_dest.size() * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_msg, h_msg.size() * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_wd, h_wd.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_wg, h_wg.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_wf, h_wf.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_nw, h_nw.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_h, (size_t)T * rank * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_out, (size_t)T * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMemcpy(d_dest, h_dest.data(), h_dest.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_msg, h_msg.data(), h_msg.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wd, h_wd.data(), h_wd.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wg, h_wg.data(), h_wg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wf, h_wf.data(), h_wf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        ink::launch_ctrl_pair_rms_down_tc(d_dest, d_msg, d_wd, d_h, T, D, rank, 1e-6f, 0);
        ink::launch_ctrl_up_blend_rmsnorm_tc(d_h, d_wg, d_wf, d_dest, d_msg, d_nw, d_out, T, D, rank, eps, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_out((size_t)T * D);
        CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        const int check_ts[] = {0, 15, 31, 63, 71};
        for (int t : check_ts) {
            float sd = 0.0f, sm = 0.0f;
            for (int d = 0; d < D; ++d) {
                sd += h_dest[(size_t)t * D + d] * h_dest[(size_t)t * D + d];
                sm += h_msg[(size_t)t * D + d] * h_msg[(size_t)t * D + d];
            }
            float rd = 1.0f / sqrtf(sd / (float)D + 1e-6f);
            float rm = 1.0f / sqrtf(sm / (float)D + 1e-6f);
            std::vector<float> h_vec(rank, 0.0f);
            for (int r = 0; r < rank; ++r) {
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) {
                    acc += h_dest[(size_t)t * D + d] * rd * __bfloat162float(h_wd[(size_t)r * 2 * D + d]);
                    acc += h_msg[(size_t)t * D + d] * rm * __bfloat162float(h_wd[(size_t)r * 2 * D + D + d]);
                }
                h_vec[r] = __bfloat162float(__float2bfloat16(acc));
            }
            std::vector<float> blended(D);
            float oss = 0.0f;
            for (int d = 0; d < D; ++d) {
                float g = 0.0f, f = 0.0f;
                for (int r = 0; r < rank; ++r) {
                    g += h_vec[r] * __bfloat162float(h_wg[(size_t)d * rank + r]);
                    f += h_vec[r] * __bfloat162float(h_wf[(size_t)d * rank + r]);
                }
                float b = (1.0f - tanhf(f)) * h_dest[(size_t)t * D + d] + tanhf(g) * h_msg[(size_t)t * D + d];
                blended[d] = b;
                oss += b * b;
            }
            float rstd = 1.0f / sqrtf(oss / (float)D + eps);
            for (int d = 0; d < D; ++d) {
                float ref = blended[d] * rstd * __bfloat162float(h_nw[d]);
                float got = __bfloat162float(h_out[(size_t)t * D + d]);
                max_err = fmaxf(max_err, fabsf(got - ref));
            }
        }
        EXPECT_TRUE(max_err < 2.5e-2f);

        std::vector<__nv_bfloat16> h_dest_b(h_dest.size()), h_msg_b(h_msg.size());
        for (size_t i = 0; i < h_dest.size(); ++i) {
            h_dest_b[i] = __float2bfloat16(h_dest[i]);
            h_msg_b[i] = __float2bfloat16(h_msg[i]);
        }
        __nv_bfloat16 *d_dest_b = nullptr, *d_msg_b = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_dest_b, h_dest_b.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_msg_b, h_msg_b.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMemcpy(d_dest_b, h_dest_b.data(), h_dest_b.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_msg_b, h_msg_b.data(), h_msg_b.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        ink::launch_ctrl_pair_rms_down_tc_bf16(d_dest_b, d_msg_b, d_wd, d_h, T, D, rank, 1e-6f, 0);
        ink::launch_ctrl_up_blend_rmsnorm_tc_bf16(d_h, d_wg, d_wf, d_dest_b, d_msg_b, d_nw, d_out, T, D, rank, eps, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_out_b((size_t)T * D);
        CHECK_CUDA_TEST(cudaMemcpy(h_out_b.data(), d_out, h_out_b.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float max_err_b16 = 0.0f;
        for (size_t i = 0; i < h_out.size(); ++i) {
            max_err_b16 = fmaxf(max_err_b16, fabsf(__bfloat162float(h_out_b[i]) - __bfloat162float(h_out[i])));
        }
        EXPECT_TRUE(max_err_b16 < 3e-2f);
        cudaFree(d_dest_b); cudaFree(d_msg_b);

        cudaFree(d_dest); cudaFree(d_msg); cudaFree(d_wd); cudaFree(d_wg); cudaFree(d_wf); cudaFree(d_nw); cudaFree(d_h); cudaFree(d_out);
    }
}

static void run_blackwell_moe_nvfp4_tc_case(int T, int D, int inter, int E, int K, bool skewed) {
    const float gate_cap = 4.0f;
    const float up_cap = 25.0f;

    std::vector<__nv_bfloat16> h_x((size_t)T * D);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = __float2bfloat16(0.45f * sinf(0.037f * (float)i) + 0.15f * cosf(0.013f * (float)i));
    }

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = skewed ? ((k == 0) ? 0 : ((t * 5 + k * 3) % (E - 2) + 1)) : ((t * 3 + k * 2) % E);
            h_ids[(size_t)t * K + k] = e;
            h_wts[(size_t)t * K + k] = 0.2f + 0.07f * (float)k;
        }
    }

    std::vector<uint8_t> h_w13((size_t)E * (2 * inter) * (D / 2));
    std::vector<uint8_t> h_s13((size_t)E * (2 * inter) * (D / 16));
    std::vector<uint8_t> h_w2((size_t)E * D * (inter / 2));
    std::vector<uint8_t> h_s2((size_t)E * D * (inter / 16));
    std::vector<float> h_amax(E), h_denom(1, 448.0f * 6.0f);
    for (int e = 0; e < E; ++e) h_amax[e] = 80.0f + 15.0f * (float)(e % 5);
    for (size_t i = 0; i < h_w13.size(); ++i) h_w13[i] = (uint8_t)(((i * 7 + 3) & 0x0F) | (((i * 11 + 5) & 0x0F) << 4));
    for (size_t i = 0; i < h_s13.size(); ++i) h_s13[i] = (uint8_t)(0x34 + (i % 8));
    for (size_t i = 0; i < h_w2.size(); ++i) h_w2[i] = (uint8_t)(((i * 5 + 1) & 0x0F) | (((i * 13 + 7) & 0x0F) << 4));
    for (size_t i = 0; i < h_s2.size(); ++i) h_s2[i] = (uint8_t)(0x34 + (i % 8));

    __nv_bfloat16 *d_x, *d_out_ref, *d_out_tc;
    int32_t *d_ids, *d_offsets, *d_sorted_tok, *d_tiles, *d_tile_cnt;
    float *d_wts, *d_sorted_wt, *d_act_f32, *d_out_f32, *d_amax, *d_denom;
    uint8_t *d_w13, *d_s13, *d_w2, *d_s2, *d_xfp4, *d_xsc, *d_afp4, *d_asc;

    int max_tiles = (T * K + 15) / 16 + E;
    CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_tc, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_act_f32, (size_t)T * K * inter * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_f32, h_x.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_ids, h_ids.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_wts, h_wts.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_offsets, (size_t)(E + 1) * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_sorted_tok, h_ids.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_sorted_wt, h_wts.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_tiles, (size_t)max_tiles * 2 * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_tile_cnt, 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_amax, (size_t)E * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_denom, 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13, h_w13.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_s13, h_s13.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2, h_w2.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_s2, h_s2.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_xfp4, (size_t)T * (D / 2)));
    CHECK_CUDA_TEST(cudaMalloc(&d_xsc, (size_t)T * (D / 16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_afp4, (size_t)T * K * (inter / 2)));
    CHECK_CUDA_TEST(cudaMalloc(&d_asc, (size_t)T * K * (inter / 16)));

    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_amax, h_amax.data(), (size_t)E * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_denom, h_denom.data(), 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13, h_w13.data(), h_w13.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s13, h_s13.data(), h_s13.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s2, h_s2.data(), h_s2.size(), cudaMemcpyHostToDevice));

    ink::launch_moe_nvfp4(d_x, d_ids, d_wts, d_w13, d_s13, d_amax, d_denom,
                          d_w2, d_s2, d_amax, d_denom, d_act_f32, d_out_ref,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    ink::launch_moe_fused_tc_nvfp4(
        d_x, d_ids, d_wts, d_w13, d_s13, d_amax, d_denom,
        d_w2, d_s2, d_amax, d_denom,
        d_offsets, d_sorted_tok, d_sorted_wt, d_tiles, d_tile_cnt,
        d_xfp4, d_xsc, d_afp4, d_asc, d_out_f32, d_out_tc,
        T, D, inter, E, K, gate_cap, up_cap, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_ref((size_t)T * D), h_tc((size_t)T * D);
    CHECK_CUDA_TEST(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_tc.data(), d_out_tc, h_tc.size() * 2, cudaMemcpyDeviceToHost));

    double dot = 0.0, n_ref = 0.0, n_tc = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        double r = __bfloat162float(h_ref[i]);
        double g = __bfloat162float(h_tc[i]);
        dot += r * g;
        n_ref += r * r;
        n_tc += g * g;
    }
    EXPECT_TRUE(n_ref > 0.0 && n_tc > 0.0);
    double cos_sim = dot / (sqrt(n_ref * n_tc) + 1e-12);
    EXPECT_TRUE(cos_sim > 0.88);

    cudaFree(d_x); cudaFree(d_out_ref); cudaFree(d_out_tc); cudaFree(d_act_f32); cudaFree(d_out_f32);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_offsets); cudaFree(d_sorted_tok); cudaFree(d_sorted_wt);
    cudaFree(d_tiles); cudaFree(d_tile_cnt); cudaFree(d_amax); cudaFree(d_denom);
    cudaFree(d_w13); cudaFree(d_s13); cudaFree(d_w2); cudaFree(d_s2);
    cudaFree(d_xfp4); cudaFree(d_xsc); cudaFree(d_afp4); cudaFree(d_asc);
}

static void run_blackwell_moe_mxfp8_tc_case(int T, int D, int inter, int E, int K, bool skewed) {
    const float gate_cap = 4.0f;
    const float up_cap = 25.0f;

    std::vector<__nv_bfloat16> h_x((size_t)T * D);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = __float2bfloat16(0.45f * sinf(0.041f * (float)i) + 0.15f * cosf(0.019f * (float)i));
    }

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = skewed ? ((k == 0) ? 0 : ((t * 5 + k * 3) % (E - 2) + 1)) : ((t * 3 + k * 2) % E);
            h_ids[(size_t)t * K + k] = e;
            h_wts[(size_t)t * K + k] = 0.2f + 0.07f * (float)k;
        }
    }

    std::vector<uint8_t> h_w13((size_t)E * (2 * inter) * D);
    std::vector<uint8_t> h_s13((size_t)E * (2 * inter) * (D / 32));
    std::vector<uint8_t> h_w2((size_t)E * D * inter);
    std::vector<uint8_t> h_s2((size_t)E * D * (inter / 32));
    for (size_t i = 0; i < h_w13.size(); ++i) h_w13[i] = (uint8_t)(0x28 + (i % 24));
    for (size_t i = 0; i < h_s13.size(); ++i) h_s13[i] = (uint8_t)(122 + (i % 4));
    for (size_t i = 0; i < h_w2.size(); ++i) h_w2[i] = (uint8_t)(0x28 + (i % 24));
    for (size_t i = 0; i < h_s2.size(); ++i) h_s2[i] = (uint8_t)(122 + (i % 4));

    __nv_bfloat16 *d_x, *d_out_ref, *d_out_tc;
    int32_t *d_ids, *d_offsets, *d_sorted_tok, *d_tiles, *d_tile_cnt;
    float *d_wts, *d_sorted_wt, *d_act_f32, *d_out_f32;
    uint8_t *d_w13, *d_s13, *d_w2, *d_s2, *d_xfp8, *d_xsc, *d_afp8, *d_asc;

    int max_tiles = (T * K + 15) / 16 + E;
    CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_tc, h_x.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_act_f32, (size_t)T * K * inter * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_f32, h_x.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_ids, h_ids.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_wts, h_wts.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_offsets, (size_t)(E + 1) * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_sorted_tok, h_ids.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_sorted_wt, h_wts.size() * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_tiles, (size_t)max_tiles * 2 * 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_tile_cnt, 4));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13, h_w13.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_s13, h_s13.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2, h_w2.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_s2, h_s2.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_xfp8, (size_t)T * D));
    CHECK_CUDA_TEST(cudaMalloc(&d_xsc, (size_t)T * (D / 32)));
    CHECK_CUDA_TEST(cudaMalloc(&d_afp8, (size_t)T * K * inter));
    CHECK_CUDA_TEST(cudaMalloc(&d_asc, (size_t)T * K * (inter / 32)));

    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13, h_w13.data(), h_w13.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s13, h_s13.data(), h_s13.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s2, h_s2.data(), h_s2.size(), cudaMemcpyHostToDevice));

    ink::launch_moe_mxfp8(d_x, d_ids, d_wts, d_w13, d_s13, d_w2, d_s2,
                          d_act_f32, d_out_ref, T, D, inter, K, gate_cap, up_cap, nullptr);
    ink::launch_moe_fused_tc_mxfp8(
        d_x, d_ids, d_wts, d_w13, d_s13, d_w2, d_s2,
        d_offsets, d_sorted_tok, d_sorted_wt, d_tiles, d_tile_cnt,
        d_xfp8, d_xsc, d_afp8, d_asc, d_out_f32, d_out_tc,
        T, D, inter, E, K, gate_cap, up_cap, nullptr);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_ref((size_t)T * D), h_tc((size_t)T * D);
    CHECK_CUDA_TEST(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_tc.data(), d_out_tc, h_tc.size() * 2, cudaMemcpyDeviceToHost));

    double dot = 0.0, n_ref = 0.0, n_tc = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        double r = __bfloat162float(h_ref[i]);
        double g = __bfloat162float(h_tc[i]);
        dot += r * g;
        n_ref += r * r;
        n_tc += g * g;
    }
    EXPECT_TRUE(n_ref > 0.0 && n_tc > 0.0);
    double cos_sim = dot / (sqrt(n_ref * n_tc) + 1e-12);
    EXPECT_TRUE(cos_sim > 0.995);

    cudaFree(d_x); cudaFree(d_out_ref); cudaFree(d_out_tc); cudaFree(d_act_f32); cudaFree(d_out_f32);
    cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_offsets); cudaFree(d_sorted_tok); cudaFree(d_sorted_wt);
    cudaFree(d_tiles); cudaFree(d_tile_cnt);
    cudaFree(d_w13); cudaFree(d_s13); cudaFree(d_w2); cudaFree(d_s2);
    cudaFree(d_xfp8); cudaFree(d_xsc); cudaFree(d_afp8); cudaFree(d_asc);
}

static void test_blackwell_moe_nvfp4_tc_prefill_parity() {
    run_blackwell_moe_nvfp4_tc_case(160, 256, 128, 16, 4, true);
    run_blackwell_moe_nvfp4_tc_case(160, 256, 128, 4, 4, true);
    run_blackwell_moe_nvfp4_tc_case(260, 256, 128, 4, 4, true);
    run_blackwell_moe_nvfp4_tc_case(135, 256, 576, 8, 4, true);
}

static void test_blackwell_moe_mxfp8_tc_prefill_parity() {
    run_blackwell_moe_mxfp8_tc_case(160, 256, 128, 16, 4, true);
    run_blackwell_moe_mxfp8_tc_case(135, 256, 576, 8, 4, true);
}

static void test_blackwell_fused_mxfp8_epilogue_parity() {
    const int T = 37;
    const int M_pad = ((T + 15) / 16) * 16;
    const int M_sc_pad = ((M_pad + 127) / 128) * 128;
    const int D = 256;
    const int rank = 64;
    const int K_s = D / 32;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_ctrl_h((size_t)T * rank), h_gw((size_t)D * rank), h_fw((size_t)D * rank);
    std::vector<__nv_bfloat16> h_dest((size_t)T * D), h_msg((size_t)T * D), h_nw(D);
    for (auto& v : h_ctrl_h) v = __float2bfloat16(dist(rng));
    for (auto& v : h_gw) v = __float2bfloat16(dist(rng));
    for (auto& v : h_fw) v = __float2bfloat16(dist(rng));
    for (auto& v : h_dest) v = __float2bfloat16(dist(rng));
    for (auto& v : h_msg) v = __float2bfloat16(dist(rng));
    for (auto& v : h_nw) v = __float2bfloat16(1.0f + 0.1f * dist(rng));

    __nv_bfloat16 *d_ch, *d_gw, *d_fw, *d_dest, *d_msg, *d_nw, *d_out;
    uint8_t *d_fp8_ref, *d_sc_ref, *d_fp8_fus, *d_sc_fus;
    CHECK_CUDA_TEST(cudaMalloc(&d_ch, h_ctrl_h.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_gw, h_gw.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_fw, h_fw.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_dest, h_dest.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_msg, h_msg.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_nw, h_nw.size() * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, (size_t)T * D * 2));
    CHECK_CUDA_TEST(cudaMalloc(&d_fp8_ref, (size_t)M_pad * D));
    CHECK_CUDA_TEST(cudaMalloc(&d_sc_ref, (size_t)M_sc_pad * K_s));
    CHECK_CUDA_TEST(cudaMalloc(&d_fp8_fus, (size_t)M_pad * D));
    CHECK_CUDA_TEST(cudaMalloc(&d_sc_fus, (size_t)M_sc_pad * K_s));
    CHECK_CUDA_TEST(cudaMemset(d_sc_ref, 0, (size_t)M_sc_pad * K_s));
    CHECK_CUDA_TEST(cudaMemset(d_sc_fus, 0, (size_t)M_sc_pad * K_s));

    CHECK_CUDA_TEST(cudaMemcpy(d_ch, h_ctrl_h.data(), h_ctrl_h.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_gw, h_gw.data(), h_gw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_fw, h_fw.data(), h_fw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_dest, h_dest.data(), h_dest.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_msg, h_msg.data(), h_msg.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, cudaMemcpyHostToDevice));

    ink::launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ch, d_gw, d_fw, d_dest, d_msg, d_nw, d_out, T, D, rank, 1e-6f, 0);
    ink::launch_quantize_bf16_to_mxfp8(d_out, d_fp8_ref, d_sc_ref, T, M_pad, D, 0);
    ink::launch_ctrl_up_blend_rmsnorm_tc_bf16(d_ch, d_gw, d_fw, d_dest, d_msg, d_nw, nullptr, T, D, rank, 1e-6f, 0, d_fp8_fus, d_sc_fus);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<uint8_t> h_fp8_ref((size_t)M_pad * D), h_fp8_fus((size_t)M_pad * D);
    std::vector<uint8_t> h_sc_ref((size_t)M_sc_pad * K_s), h_sc_fus((size_t)M_sc_pad * K_s);
    CHECK_CUDA_TEST(cudaMemcpy(h_fp8_ref.data(), d_fp8_ref, h_fp8_ref.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_fp8_fus.data(), d_fp8_fus, h_fp8_fus.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_sc_ref.data(), d_sc_ref, h_sc_ref.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_sc_fus.data(), d_sc_fus, h_sc_fus.size(), cudaMemcpyDeviceToHost));

    int pad_nz = 0;
    for (int r = T; r < M_pad; ++r) {
        for (int c = 0; c < D; ++c) {
            if (h_fp8_fus[(size_t)r * D + c] != 0) ++pad_nz;
        }
    }
    EXPECT_TRUE(pad_nz == 0);
    auto swiz_idx = [&](int row, int col) -> size_t {
        int tm = row >> 7;
        int tk = col >> 2;
        int m_in = row & 127;
        int k_in = col & 3;
        return ((size_t)tm * (K_s >> 2) + tk) * 512 + (m_in & 31) * 16 + (m_in >> 5) * 4 + k_in;
    };
    auto dequant_e4m3 = [](uint8_t u) -> float {
        int s = (u >> 7) & 1;
        int e = (u >> 3) & 0xf;
        int m = u & 0x7;
        float val = (e == 0) ? ldexpf((float)m, -9) : ldexpf(1.0f + (float)m / 8.0f, e - 7);
        return s ? -val : val;
    };
    double dot = 0.0, n_ref = 0.0, n_fus = 0.0;
    for (int r = 0; r < T; ++r) {
        for (int c = 0; c < D; ++c) {
            int grp = c >> 5;
            size_t si = swiz_idx(r, grp);
            float sr = ldexpf(1.0f, (int)h_sc_ref[si] - 127);
            float sf = ldexpf(1.0f, (int)h_sc_fus[si] - 127);
            double vr = dequant_e4m3(h_fp8_ref[(size_t)r * D + c]) * sr;
            double vf = dequant_e4m3(h_fp8_fus[(size_t)r * D + c]) * sf;
            dot += vr * vf;
            n_ref += vr * vr;
            n_fus += vf * vf;
        }
    }
    double cos_sim = dot / (sqrt(n_ref * n_fus) + 1e-12);
    EXPECT_TRUE(cos_sim > 0.999);

    cudaFree(d_ch); cudaFree(d_gw); cudaFree(d_fw); cudaFree(d_dest); cudaFree(d_msg); cudaFree(d_nw); cudaFree(d_out);
    cudaFree(d_fp8_ref); cudaFree(d_sc_ref); cudaFree(d_fp8_fus); cudaFree(d_sc_fus);
}

static void test_sampled_verify_topk_and_block_verify_cuda() {
    const int T = 24;
    const int V = 200058;
    const int V0 = (V + 1) / 2;
    const int V1 = V - V0;
    const float softcap = 30.0f;
    const float temp = 0.7f;
    const float top_p = 0.95f;
    const int top_k = 20;

    std::vector<float> h_logits((size_t)T * (size_t)V, -8.0f);
    std::mt19937 gen(98765);
    std::uniform_real_distribution<float> noise(-1.0f, 1.0f);
    int32_t drafts[23];
    for (int i = 0; i < 23; ++i) drafts[i] = (17 + i * 3137) % V;
    for (int m = 0; m < T; ++m) {
        float* row = h_logits.data() + (size_t)m * (size_t)V;
        for (int k = 0; k < 40; ++k) {
            int idx = (m * 1009 + k * 7919) % V;
            row[idx] = 12.0f - 0.25f * (float)k + 0.05f * noise(gen);
        }
    }

    ink::SampledVerifyExtractArgs args{};
    ink::fill_verify_row_args(args, 0, T - 1, drafts, temp, top_p, nullptr, top_k);

    float* d_logits = nullptr;
    ink::SampledRowSummary* d_sums = nullptr;
    ink::SampledCand* d_cands = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_sums, (size_t)ink::kSampledVerifyMaxRows * sizeof(ink::SampledRowSummary)));
    CHECK_CUDA_TEST(cudaMalloc(&d_cands, (size_t)ink::kSampledVerifyMaxRows * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand)));
    CHECK_CUDA_TEST(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    ink::launch_sampled_verify_extract(d_logits, d_sums, d_cands, T, 0, V, 0, V, softcap, args, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<ink::SampledRowSummary> h_sums(T);
    std::vector<ink::SampledCand> h_cands((size_t)T * ink::kSampledVerifyMaxCand);
    CHECK_CUDA_TEST(cudaMemcpy(h_sums.data(), d_sums, (size_t)T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_cands.data(), d_cands, h_cands.size() * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));

    for (int m = 0; m < T; ++m) {
        const ink::SampledCand* rc[1] = {h_cands.data() + (size_t)m * ink::kSampledVerifyMaxCand};
        std::vector<std::pair<double, int32_t>> gpu_dist;
        EXPECT_TRUE(ink::build_filtered_distribution_from_shards(&h_sums[m], rc, 1, V, temp, top_p, gpu_dist, top_k));
        auto cpu_dist = ink::build_filtered_distribution(
            h_logits.data() + (size_t)m * (size_t)V, V, temp, top_p, softcap, -1, 0.0f, top_k);
        EXPECT_TRUE(gpu_dist.size() == cpu_dist.size());
        EXPECT_TRUE((int)gpu_dist.size() <= top_k);
        for (size_t k = 0; k < cpu_dist.size(); ++k) {
            EXPECT_TRUE(gpu_dist[k].second == cpu_dist[k].second);
            EXPECT_TRUE(std::fabs(gpu_dist[k].first - cpu_dist[k].first) < 1e-4);
        }
    }

    std::vector<float> s0((size_t)T * (size_t)V0), s1((size_t)T * (size_t)V1);
    for (int m = 0; m < T; ++m) {
        std::memcpy(s0.data() + (size_t)m * (size_t)V0, h_logits.data() + (size_t)m * (size_t)V, (size_t)V0 * sizeof(float));
        std::memcpy(s1.data() + (size_t)m * (size_t)V1, h_logits.data() + (size_t)m * (size_t)V + V0, (size_t)V1 * sizeof(float));
    }
    float *d_s0 = nullptr, *d_s1 = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_s0, s0.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_s1, s1.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMemcpy(d_s0, s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s1, s1.data(), s1.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<ink::SampledRowSummary> tp_sums((size_t)2 * (size_t)T);
    std::vector<ink::SampledCand> tp_cands((size_t)2 * (size_t)T * ink::kSampledVerifyMaxCand);
    ink::launch_sampled_verify_extract(d_s0, d_sums, d_cands, T, 0, V0, 0, V, softcap, args, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(tp_sums.data(), d_sums, (size_t)T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(tp_cands.data(), d_cands, (size_t)T * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));

    ink::launch_sampled_verify_extract(d_s1, d_sums, d_cands, T, 0, V1, V0, V, softcap, args, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    CHECK_CUDA_TEST(cudaMemcpy(tp_sums.data() + T, d_sums, (size_t)T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(tp_cands.data() + (size_t)T * ink::kSampledVerifyMaxCand, d_cands,
                               (size_t)T * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));

    for (int m = 0; m < T; ++m) {
        ink::SampledRowSummary rs[2] = {tp_sums[m], tp_sums[T + m]};
        const ink::SampledCand* rc[2] = {
            tp_cands.data() + (size_t)m * ink::kSampledVerifyMaxCand,
            tp_cands.data() + (size_t)(T + m) * ink::kSampledVerifyMaxCand
        };
        std::vector<std::pair<double, int32_t>> tp_dist;
        EXPECT_TRUE(ink::build_filtered_distribution_from_shards(rs, rc, 2, V, temp, top_p, tp_dist, top_k));
        auto cpu_dist = ink::build_filtered_distribution(
            h_logits.data() + (size_t)m * (size_t)V, V, temp, top_p, softcap, -1, 0.0f, top_k);
        EXPECT_TRUE(tp_dist.size() == cpu_dist.size());
        for (size_t k = 0; k < cpu_dist.size(); ++k) {
            EXPECT_TRUE(tp_dist[k].second == cpu_dist[k].second);
            EXPECT_TRUE(std::fabs(tp_dist[k].first - cpu_dist[k].first) < 1e-4);
        }
    }

    cudaFree(d_s0);
    cudaFree(d_s1);
    cudaFree(d_logits);
    cudaFree(d_sums);
    cudaFree(d_cands);

    const int nd = 4;
    const int rank = 16;
    const int vocab_cb = 64;
    int32_t h_anchor = 3;
    std::vector<float> h_top_v(nd * 16);
    std::vector<int32_t> h_top_i(nd * 16);
    std::vector<__nv_bfloat16> h_hsel(nd * rank), h_pred(vocab_cb * rank), h_succ(vocab_cb * rank);
    for (int p = 0; p < nd; ++p) {
        for (int k = 0; k < 16; ++k) {
            h_top_v[p * 16 + k] = 6.0f - 0.35f * (float)k + 0.1f * (float)p;
            h_top_i[p * 16 + k] = (p * 7 + k * 3) % vocab_cb;
        }
    }
    for (size_t i = 0; i < h_hsel.size(); ++i) h_hsel[i] = __float2bfloat16(0.15f * sinf((float)i * 0.3f));
    for (size_t i = 0; i < h_pred.size(); ++i) h_pred[i] = __float2bfloat16(0.2f * cosf((float)i * 0.2f));
    for (size_t i = 0; i < h_succ.size(); ++i) h_succ[i] = __float2bfloat16(0.2f * sinf((float)i * 0.17f));

    ink::DFlash2SelectParams h_sp{};
    h_sp.inv_temp = 1.0f / 0.7f;
    h_sp.top_p = 0.95f;
    h_sp.top_k = 12;
    h_sp.softcap = 30.0f;
    h_sp.u[0] = 0.12f;
    h_sp.u[1] = 0.65f;
    h_sp.u[2] = 0.33f;
    h_sp.u[3] = 0.88f;

    int32_t *d_anc = nullptr, *d_ti = nullptr, *d_otok = nullptr;
    float* d_tv = nullptr;
    __nv_bfloat16 *d_hs = nullptr, *d_pcb = nullptr, *d_scb = nullptr;
    ink::DFlash2SelectParams* d_sp = nullptr;
    ink::DraftTokenDist* d_oq = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_anc, sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_tv, h_top_v.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ti, h_top_i.size() * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_hs, h_hsel.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_pcb, h_pred.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_scb, h_succ.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_otok, nd * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_sp, sizeof(ink::DFlash2SelectParams)));
    CHECK_CUDA_TEST(cudaMalloc(&d_oq, nd * sizeof(ink::DraftTokenDist)));
    CHECK_CUDA_TEST(cudaMemcpy(d_anc, &h_anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_tv, h_top_v.data(), h_top_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ti, h_top_i.data(), h_top_i.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_hs, h_hsel.data(), h_hsel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_pcb, h_pred.data(), h_pred.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_scb, h_succ.data(), h_succ.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_sp, &h_sp, sizeof(ink::DFlash2SelectParams), cudaMemcpyHostToDevice));

    ink::launch_dflash2_select_path(d_anc, d_tv, d_ti, d_hs, d_pcb, d_scb, d_otok, nd, rank, 0, d_sp, d_oq);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<int32_t> h_otok(nd);
    std::vector<ink::DraftTokenDist> h_oq(nd);
    CHECK_CUDA_TEST(cudaMemcpy(h_otok.data(), d_otok, nd * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_oq.data(), d_oq, nd * sizeof(ink::DraftTokenDist), cudaMemcpyDeviceToHost));

    for (int p = 0; p < nd; ++p) {
        EXPECT_TRUE(h_oq[p].count >= 1 && h_oq[p].count <= h_sp.top_k);
        float psum = 0.0f;
        bool found_chosen = false;
        for (int k = 0; k < h_oq[p].count; ++k) {
            EXPECT_TRUE(h_oq[p].probs[k] >= 0.0f && h_oq[p].probs[k] <= 1.0f);
            psum += h_oq[p].probs[k];
            if (h_oq[p].ids[k] == h_otok[p]) found_chosen = true;
        }
        EXPECT_TRUE(std::fabs(psum - 1.0f) < 1e-4f);
        EXPECT_TRUE(found_chosen);
    }
    auto q_vec = ink::draft_token_dists_to_vec(h_oq.data(), nd);
    EXPECT_TRUE((int)q_vec.size() == nd);

    cudaFree(d_anc);
    cudaFree(d_tv);
    cudaFree(d_ti);
    cudaFree(d_hs);
    cudaFree(d_pcb);
    cudaFree(d_scb);
    cudaFree(d_otok);
    cudaFree(d_sp);
    cudaFree(d_oq);
}

static void test_dflash2_topk16_full_vocab_200k() {
    const int M = 4;
    const int V = 200058;
    std::vector<float> h_logits((size_t)M * V);
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < V; ++i) {
            h_logits[(size_t)m * V + i] = -10.0f + 0.0001f * (float)((i * 131 + m * 997) % 50000);
        }
        h_logits[(size_t)m * V + (12345 + m * 17)] = 9.5f;
        h_logits[(size_t)m * V + (199990 - m * 11)] = 9.5f;
        h_logits[(size_t)m * V + (7 + m * 3)] = 12.25f;
        h_logits[(size_t)m * V + (150000 + m * 5)] = 11.75f;
    }

    float* d_logits = nullptr;
    float* d_tv = nullptr;
    int32_t* d_ti = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_tv, (size_t)M * 16 * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ti, (size_t)M * 16 * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    ink::launch_dflash2_topk16(d_logits, d_tv, d_ti, nullptr, M, V, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<float> h_tv((size_t)M * 16);
    std::vector<int32_t> h_ti((size_t)M * 16);
    CHECK_CUDA_TEST(cudaMemcpy(h_tv.data(), d_tv, h_tv.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_ti.data(), d_ti, h_ti.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int m = 0; m < M; ++m) {
        std::vector<std::pair<float, int32_t>> ref((size_t)V);
        for (int i = 0; i < V; ++i) ref[(size_t)i] = {h_logits[(size_t)m * V + i], i};
        std::partial_sort(ref.begin(), ref.begin() + 16, ref.end(),
            [](const auto& a, const auto& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            });
        for (int k = 0; k < 16; ++k) {
            EXPECT_TRUE(h_ti[(size_t)m * 16 + k] == ref[(size_t)k].second);
            EXPECT_TRUE(std::fabs(h_tv[(size_t)m * 16 + k] - ref[(size_t)k].first) < 1e-6f);
        }
    }
    cudaFree(d_logits);
    cudaFree(d_tv);
    cudaFree(d_ti);
}

static void test_batched_conv_state_rollback_kernel() {
    const int n_visits = 4;
    const int n_slots = 4;
    const int kv_dim = 1024;
    const int D = 2304;
    const size_t kv_elems = (size_t)n_slots * 3 * kv_dim;
    const size_t d_elems = (size_t)n_slots * 3 * D;
    const size_t kv_snap_elems = (size_t)n_slots * 8 * 3 * kv_dim;
    const size_t d_snap_elems = (size_t)n_slots * 8 * 3 * D;

    std::vector<__nv_bfloat16*> d_dst(n_visits * 4, nullptr);
    std::vector<__nv_bfloat16*> d_src(n_visits * 4, nullptr);
    std::vector<int32_t> h_dims(n_visits * 4);
    for (int v = 0; v < n_visits; ++v) {
        int dims[4] = {kv_dim, kv_dim, D, D};
        for (int t = 0; t < 4; ++t) {
            int idx = v * 4 + t;
            h_dims[idx] = dims[t];
            size_t st_n = (dims[t] == kv_dim) ? kv_elems : d_elems;
            size_t sn_n = (dims[t] == kv_dim) ? kv_snap_elems : d_snap_elems;
            CHECK_CUDA_TEST(cudaMalloc(&d_dst[idx], st_n * sizeof(__nv_bfloat16)));
            CHECK_CUDA_TEST(cudaMalloc(&d_src[idx], sn_n * sizeof(__nv_bfloat16)));
            CHECK_CUDA_TEST(cudaMemset(d_dst[idx], 0, st_n * sizeof(__nv_bfloat16)));
            std::vector<__nv_bfloat16> h_sn(sn_n);
            for (size_t i = 0; i < sn_n; ++i) {
                h_sn[i] = __float2bfloat16((float)((i + idx * 13) % 97) * 0.125f);
            }
            CHECK_CUDA_TEST(cudaMemcpy(d_src[idx], h_sn.data(), sn_n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        }
    }

    __nv_bfloat16** d_dst_ptrs = nullptr;
    __nv_bfloat16** d_src_ptrs = nullptr;
    int32_t* d_dims = nullptr;
    int32_t* d_slots = nullptr;
    int32_t* d_emitted = nullptr;
    int32_t h_slots[3] = {0, 2, 3};
    int32_t h_emitted[3] = {1, 4, 7};
    CHECK_CUDA_TEST(cudaMalloc(&d_dst_ptrs, d_dst.size() * sizeof(__nv_bfloat16*)));
    CHECK_CUDA_TEST(cudaMalloc(&d_src_ptrs, d_src.size() * sizeof(__nv_bfloat16*)));
    CHECK_CUDA_TEST(cudaMalloc(&d_dims, h_dims.size() * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_slots, 3 * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_emitted, 3 * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMemcpy(d_dst_ptrs, d_dst.data(), d_dst.size() * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_src_ptrs, d_src.data(), d_src.size() * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_dims, h_dims.data(), h_dims.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_slots, h_slots, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_emitted, h_emitted, 3 * sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::launch_rollback_conv_states_batch(d_dst_ptrs, d_src_ptrs, d_dims, n_visits * 4, d_slots, d_emitted, 3, D, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    for (int idx = 0; idx < n_visits * 4; ++idx) {
        int C = h_dims[idx];
        size_t st_n = (size_t)n_slots * 3 * C;
        std::vector<__nv_bfloat16> h_got(st_n);
        CHECK_CUDA_TEST(cudaMemcpy(h_got.data(), d_dst[idx], st_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int b = 0; b < 3; ++b) {
            int s = h_slots[b];
            int em = h_emitted[b];
            size_t dst_off = (size_t)s * 3 * C;
            size_t snap_off = (size_t)(s * 8 + em - 1) * 3 * C;
            for (int c = 0; c < 3 * C; ++c) {
                float ref = (float)((snap_off + (size_t)c + (size_t)idx * 13) % 97) * 0.125f;
                EXPECT_TRUE(std::fabs(__bfloat162float(h_got[dst_off + c]) - ref) < 1e-3f);
            }
        }
        cudaFree(d_dst[idx]);
        cudaFree(d_src[idx]);
    }
    cudaFree(d_dst_ptrs);
    cudaFree(d_src_ptrs);
    cudaFree(d_dims);
    cudaFree(d_slots);
    cudaFree(d_emitted);
}

static void test_blackwell_moe_nvfp4_tc_bm16_parity() {
    for (int T : {8, 16}) {
    const int D = 256;
    const int inter = 128;
    const int E = 16;
    const int K = 4;
    const float gate_cap = 4.0f;
    const float up_cap = 25.0f;

    std::vector<__nv_bfloat16> h_x((size_t)T * D);
    for (int i = 0; i < T * D; ++i) {
        h_x[i] = __float2bfloat16(0.2f * sinf((float)i * 0.031f));
    }
    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            h_ids[t * K + k] = (t * 3 + k * 5) % E;
            h_wts[t * K + k] = 0.25f;
        }
    }

    const size_t w13_n = (size_t)E * (2 * inter) * (D / 2);
    const size_t s13_n = (size_t)E * (2 * inter) * (D / 16);
    const size_t w2_n = (size_t)E * D * (inter / 2);
    const size_t s2_n = (size_t)E * D * (inter / 16);
    std::vector<uint8_t> h_w13(w13_n), h_s13(s13_n), h_w2(w2_n), h_s2(s2_n);
    for (size_t i = 0; i < w13_n; ++i) h_w13[i] = (uint8_t)(((i * 17) & 0x77) | 0x11);
    for (size_t i = 0; i < s13_n; ++i) h_s13[i] = 0x38;
    for (size_t i = 0; i < w2_n; ++i) h_w2[i] = (uint8_t)(((i * 13) & 0x77) | 0x11);
    for (size_t i = 0; i < s2_n; ++i) h_s2[i] = 0x38;
    std::vector<float> h_amax(E, 1.0f);
    float h_denom = 1.0f;

    __nv_bfloat16 *d_x = nullptr, *d_out_tc = nullptr, *d_out_ref = nullptr;
    int32_t *d_ids = nullptr, *d_offs = nullptr, *d_stok = nullptr, *d_tiles = nullptr, *d_tcnt = nullptr;
    float *d_wts = nullptr, *d_swt = nullptr, *d_a13 = nullptr, *d_d13 = nullptr, *d_a2 = nullptr, *d_d2 = nullptr, *d_of32 = nullptr;
    uint8_t *d_w13 = nullptr, *d_s13 = nullptr, *d_w2 = nullptr, *d_s2 = nullptr;
    uint8_t *d_xf4 = nullptr, *d_xsc = nullptr, *d_af4 = nullptr, *d_asc = nullptr;
    __nv_bfloat16* d_abf16 = nullptr;

    CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_tc, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13, w13_n));
    CHECK_CUDA_TEST(cudaMalloc(&d_s13, s13_n));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2, w2_n));
    CHECK_CUDA_TEST(cudaMalloc(&d_s2, s2_n));
    CHECK_CUDA_TEST(cudaMalloc(&d_a13, E * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_d13, sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_a2, E * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_d2, sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_offs, (E + 1) * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_stok, T * K * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_swt, T * K * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_tiles, (T * K + E) * 2 * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_tcnt, sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_xf4, (size_t)T * (D / 2)));
    CHECK_CUDA_TEST(cudaMalloc(&d_xsc, (size_t)T * (D / 16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_af4, (size_t)T * K * (inter / 2)));
    CHECK_CUDA_TEST(cudaMalloc(&d_asc, (size_t)T * K * (inter / 16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_abf16, (size_t)T * K * inter * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_of32, (size_t)T * D * sizeof(float)));

    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13, h_w13.data(), w13_n, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s13, h_s13.data(), s13_n, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2, h_w2.data(), w2_n, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s2, h_s2.data(), s2_n, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_a13, h_amax.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_d13, &h_denom, sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_a2, h_amax.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_d2, &h_denom, sizeof(float), cudaMemcpyHostToDevice));

    ink::launch_moe_fused_tc_nvfp4(
        d_x, d_ids, d_wts, d_w13, d_s13, d_a13, d_d13, d_w2, d_s2, d_a2, d_d2,
        d_offs, d_stok, d_swt, d_tiles, d_tcnt,
        d_xf4, d_xsc, d_af4, d_asc, d_of32, d_out_tc,
        T, D, inter, E, K, gate_cap, up_cap, 0);
    ink::launch_moe_worklist_nvfp4(
        d_x, d_ids, d_wts, d_w13, d_s13, d_a13, d_d13, d_w2, d_s2, d_a2, d_d2,
        d_offs, d_stok, d_swt, d_tiles, d_tcnt,
        d_abf16, d_of32, d_out_ref,
        T, D, inter, E, K, gate_cap, up_cap, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_tc(h_x.size()), h_ref(h_x.size());
    CHECK_CUDA_TEST(cudaMemcpy(h_tc.data(), d_out_tc, h_tc.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    double dot = 0.0, n_tc = 0.0, n_ref = 0.0;
    for (size_t i = 0; i < h_tc.size(); ++i) {
        double a = __bfloat162float(h_tc[i]);
        double b = __bfloat162float(h_ref[i]);
        EXPECT_TRUE(std::isfinite(a));
        dot += a * b;
        n_tc += a * a;
        n_ref += b * b;
    }
    double cos_sim = dot / (std::sqrt(n_tc * n_ref) + 1e-12);
    EXPECT_TRUE(cos_sim > 0.99);

    cudaFree(d_x); cudaFree(d_out_tc); cudaFree(d_out_ref); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_w13); cudaFree(d_s13); cudaFree(d_w2); cudaFree(d_s2);
    cudaFree(d_a13); cudaFree(d_d13); cudaFree(d_a2); cudaFree(d_d2);
    cudaFree(d_offs); cudaFree(d_stok); cudaFree(d_swt); cudaFree(d_tiles); cudaFree(d_tcnt);
    cudaFree(d_xf4); cudaFree(d_xsc); cudaFree(d_af4); cudaFree(d_asc);
    cudaFree(d_abf16); cudaFree(d_of32);
    }
}

static void test_bf16x_lm_head_cuda_parity() {
    const int K = 128;
    const int N = 139;
    const int ms[4] = {8, 16, 32, 64};
    std::vector<__nv_bfloat16> h_w((size_t)N * K);
    std::vector<uint16_t> h_w_u16((size_t)N * K);
    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            float v = (n >= 8 && n < 16 && k == 0)
                ? 1e-6f
                : (0.05f * std::sin((float)(n * 7 + k * 13) * 0.17f));
            __nv_bfloat16 bv = __float2bfloat16(v);
            h_w[(size_t)n * K + k] = bv;
            std::memcpy(&h_w_u16[(size_t)n * K + k], &bv, sizeof(uint16_t));
        }
    }
    ink::Bf16xBuffer enc = ink::bf16x_encode_host(h_w_u16.data(), N, K);
    EXPECT_TRUE(enc.num_raw_tiles >= 1);

    uint8_t* d_w = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_w, enc.data.size()));
    CHECK_CUDA_TEST(cudaMemcpy(d_w, enc.data.data(), enc.data.size(), cudaMemcpyHostToDevice));

    for (int mi = 0; mi < 4; ++mi) {
        int M = ms[mi];
        std::vector<__nv_bfloat16> h_x((size_t)M * K);
        for (int m = 0; m < M; ++m) {
            for (int k = 0; k < K; ++k) {
                h_x[(size_t)m * K + k] = __float2bfloat16(0.25f * std::cos((float)(m * 11 + k * 5) * 0.13f));
            }
        }
        __nv_bfloat16* d_x = nullptr;
        float* d_out = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_out, (size_t)M * N * sizeof(float)));
        CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        float cap = (mi == 3) ? 30.0f : 0.0f;
        ink::launch_bf16x_lm_head(d_x, d_w, d_out, M, N, K, cap, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<float> h_out((size_t)M * N);
        CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float max_diff = 0.0f;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) {
                    ref += __bfloat162float(h_x[(size_t)m * K + k]) * __bfloat162float(h_w[(size_t)n * K + k]);
                }
                if (cap > 0.0f) ref = std::tanh(ref / cap) * cap;
                float diff = std::fabs(h_out[(size_t)m * N + n] - ref);
                if (diff > max_diff) max_diff = diff;
            }
        }
        EXPECT_TRUE(max_diff < 1e-4f);
        cudaFree(d_x);
        cudaFree(d_out);
    }
    cudaFree(d_w);
}

static void test_dflash2_keyed_select_and_preconf_cuda() {
    const int nd = 4;
    const int rank = 16;
    const int V = 32;
    int32_t h_anchor = 2;
    std::vector<float> h_top_v((size_t)nd * 16);
    std::vector<int32_t> h_top_i((size_t)nd * 16);
    for (int p = 0; p < nd; ++p) {
        for (int k = 0; k < 16; ++k) {
            h_top_v[(size_t)p * 16 + k] = (k == 0) ? 5.0f : (1.0f - 0.1f * (float)k);
            h_top_i[(size_t)p * 16 + k] = k + 1;
        }
    }
    std::vector<__nv_bfloat16> h_zero_h((size_t)nd * rank, __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> h_zero_cb((size_t)V * rank, __float2bfloat16(0.0f));

    int32_t *d_anchor = nullptr, *d_top_i = nullptr, *d_out_tok = nullptr;
    float* d_top_v = nullptr;
    __nv_bfloat16 *d_h = nullptr, *d_cb = nullptr;
    ink::DFlash2SelectParams* d_sp = nullptr;
    ink::DraftTokenDist* d_q = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_top_v, h_top_v.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_top_i, h_top_i.size() * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_h, h_zero_h.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_cb, h_zero_cb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_tok, nd * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_sp, sizeof(ink::DFlash2SelectParams)));
    CHECK_CUDA_TEST(cudaMalloc(&d_q, nd * sizeof(ink::DraftTokenDist)));
    CHECK_CUDA_TEST(cudaMemcpy(d_anchor, &h_anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_top_v, h_top_v.data(), h_top_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_top_i, h_top_i.data(), h_top_i.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_h, h_zero_h.data(), h_zero_h.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_cb, h_zero_cb.data(), h_zero_cb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    ink::DFlash2SelectParams sp{};
    sp.inv_temp = 1.0f / 0.7f;
    sp.top_p = 1.0f;
    sp.top_k = 16;
    sp.softcap = 0.0f;
    sp.keyed_seed = 0x123456789abcdef0ULL;
    sp.keyed_base_pos = 10u;
    sp.use_keyed_coupling = 1;
    CHECK_CUDA_TEST(cudaMemcpy(d_sp, &sp, sizeof(sp), cudaMemcpyHostToDevice));

    ink::launch_dflash2_select_path(d_anchor, d_top_v, d_top_i, d_h, d_cb, d_cb, d_out_tok, nd, rank, 0, d_sp, d_q);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<int32_t> h_out_tok(nd);
    std::vector<ink::DraftTokenDist> h_q(nd);
    CHECK_CUDA_TEST(cudaMemcpy(h_out_tok.data(), d_out_tok, nd * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(h_q.data(), d_q, nd * sizeof(ink::DraftTokenDist), cudaMemcpyDeviceToHost));

    for (int p = 0; p < nd; ++p) {
        EXPECT_TRUE(h_q[(size_t)p].pre_conf > 0.85f && h_q[(size_t)p].pre_conf <= 1.0f);
        auto dist_vec = ink::draft_token_dists_to_vec(&h_q[(size_t)p], 1);
        int32_t expected_tok = ink::sample_keyed_gumbel_from_dist(dist_vec[0], sp.keyed_seed, sp.keyed_base_pos + (uint32_t)p);
        EXPECT_TRUE(h_out_tok[(size_t)p] == expected_tok);
    }

    cudaFree(d_anchor); cudaFree(d_top_v); cudaFree(d_top_i); cudaFree(d_h);
    cudaFree(d_cb); cudaFree(d_out_tok); cudaFree(d_sp); cudaFree(d_q);
}

static void test_gpu_block_verify_kernel_cuda() {
    const int B = 2;
    const int L = 4;
    const int num_draft = L - 1;
    const int V = 32;
    std::vector<ink::SampledRowSummary> h_sums((size_t)(B * L));
    std::vector<ink::SampledCand> h_cands((size_t)(B * L) * ink::kSampledVerifyMaxCand);
    std::vector<ink::DraftTokenDist> h_q((size_t)(B * num_draft));
    std::vector<int32_t> h_toks((size_t)(B * L), 0);

    for (int b = 0; b < B; ++b) {
        h_toks[(size_t)(b * L + 0)] = 1;
        for (int r = 0; r < L; ++r) {
            int gm = b * L + r;
            h_sums[(size_t)gm] = {5.0f, 1.0f, 0.0f, 4};
            ink::SampledCand* row = h_cands.data() + (size_t)gm * ink::kSampledVerifyMaxCand;
            row[0] = {0.70f, 2};
            row[1] = {0.15f, 3};
            row[2] = {0.10f, 4};
            row[3] = {0.05f, 5};
        }
        for (int j = 0; j < num_draft; ++j) {
            h_toks[(size_t)(b * L + j + 1)] = (b == 0) ? 2 : 5;
            auto& q = h_q[(size_t)(b * num_draft + j)];
            q = {};
            q.count = 4;
            q.probs[0] = 0.70f; q.ids[0] = 2;
            q.probs[1] = 0.15f; q.ids[1] = 3;
            q.probs[2] = 0.10f; q.ids[2] = 4;
            q.probs[3] = 0.05f; q.ids[3] = 5;
            q.pre_conf = 0.70f;
        }
    }

    ink::SampledRowSummary* d_sums = nullptr;
    ink::SampledCand* d_cands = nullptr;
    ink::DraftTokenDist* d_q = nullptr;
    int32_t* d_toks = nullptr;
    ink::SpecVerifyResult* d_res = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_sums, h_sums.size() * sizeof(ink::SampledRowSummary)));
    CHECK_CUDA_TEST(cudaMalloc(&d_cands, h_cands.size() * sizeof(ink::SampledCand)));
    CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * sizeof(ink::DraftTokenDist)));
    CHECK_CUDA_TEST(cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_res, B * sizeof(ink::SpecVerifyResult)));
    CHECK_CUDA_TEST(cudaMemcpy(d_sums, h_sums.data(), h_sums.size() * sizeof(ink::SampledRowSummary), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(ink::SampledCand), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(ink::DraftTokenDist), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::GpuBlockVerifyParams params{};
    params.draft_stride = num_draft;
    params.vocab_size = V;
    for (int b = 0; b < B; ++b) {
        params.temps[b] = 0.7f;
        params.top_ps[b] = 1.0f;
        params.top_ks[b] = 4;
        params.seeds[b] = 0x1122334455667788ULL + (uint64_t)b;
    }

    ink::launch_gpu_block_verify(d_sums, d_cands, d_q, d_toks, d_res, B, L, params, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    ink::SpecVerifyResult h_res[2];
    CHECK_CUDA_TEST(cudaMemcpy(h_res, d_res, B * sizeof(ink::SpecVerifyResult), cudaMemcpyDeviceToHost));
    for (int b = 0; b < B; ++b) {
        EXPECT_TRUE(h_res[b].accepted == num_draft);
        EXPECT_TRUE(h_res[b].next_token >= 2 && h_res[b].next_token <= 5);
    }

    cudaFree(d_sums); cudaFree(d_cands); cudaFree(d_q); cudaFree(d_toks); cudaFree(d_res);
}

static void test_blackwell_longctx_fp8_decode_verify_parity() {
    auto quant_e4m3 = [](float v) -> uint8_t {
        __nv_fp8_e4m3 q(v);
        return q.__x;
    };
    auto dequant_e4m3 = [](uint8_t b) -> float {
        __nv_fp8_e4m3 q;
        q.__x = b;
        return float(q);
    };

    const int head_dim = 128;
    const int rel_extent = 128;
    const int max_seq = 131072;
    const int max_pages = (max_seq + 63) / 64;
    const int max_T = 8;
    const int max_heads = 24;
    const int max_kv_heads = 8;
    const float inv_sqrt_d = 1.0f / std::sqrt((float)head_dim);

    uint8_t* d_k_fp8 = nullptr;
    uint8_t* d_v_fp8 = nullptr;
    float* d_k_sc = nullptr;
    float* d_v_sc = nullptr;
    int32_t* d_bt = nullptr;
    int32_t* d_pos = nullptr;
    __nv_bfloat16* d_Q = nullptr;
    __nv_bfloat16* d_rel = nullptr;
    __nv_bfloat16* d_gate = nullptr;
    __nv_bfloat16* d_sinks = nullptr;
    __nv_bfloat16* d_out = nullptr;
    float* d_split = nullptr;

    CHECK_CUDA_TEST(cudaMalloc(&d_k_fp8, (size_t)max_seq * max_kv_heads * head_dim));
    CHECK_CUDA_TEST(cudaMalloc(&d_v_fp8, (size_t)max_seq * max_kv_heads * head_dim));
    CHECK_CUDA_TEST(cudaMalloc(&d_k_sc, (size_t)max_seq * max_kv_heads * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_v_sc, (size_t)max_seq * max_kv_heads * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_bt, (size_t)max_pages * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_pos, sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_Q, (size_t)max_T * max_heads * head_dim * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_rel, (size_t)max_T * max_heads * rel_extent * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gate, (size_t)max_T * max_heads * head_dim * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_sinks, (size_t)max_T * max_heads * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, (size_t)max_T * max_heads * head_dim * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_split, (size_t)64 * max_heads * 32 * (head_dim + 2) * sizeof(float)));

    struct CaseCfg {
        int seq_len;
        int T;
        int n_kv_heads;
        bool use_d_pos;
    };
    const CaseCfg cases[] = {
        {37, 1, 8, true},
        {37, 8, 8, true},
        {32768, 1, 8, true},
        {32768, 8, 8, true},
        {32768, 8, 4, true},
        {131072, 1, 8, true},
        {131072, 8, 8, true},
        {131072, 8, 4, false},
    };

    for (const auto& cc : cases) {
        const int n_kv = cc.n_kv_heads;
        const int n_h = n_kv * 3;
        const int T = cc.T;
        const int start_pos = cc.seq_len - T;
        const int num_pages = (cc.seq_len + 63) / 64;

        std::vector<int32_t> h_bt(num_pages);
        for (int p = 0; p < num_pages; ++p) h_bt[p] = (num_pages - 1 - p);

        const int pool_toks = num_pages * 64;
        std::vector<uint8_t> h_k((size_t)pool_toks * n_kv * head_dim);
        std::vector<uint8_t> h_v((size_t)pool_toks * n_kv * head_dim);
        std::vector<float> h_ks((size_t)pool_toks * n_kv);
        std::vector<float> h_vs((size_t)pool_toks * n_kv);

        const int k_templates = 16;
        uint8_t k_tmpl[16][128];
        uint8_t v_tmpl[16][128];
        for (int tm = 0; tm < k_templates; ++tm) {
            for (int d = 0; d < head_dim; ++d) {
                float kv = 0.25f * std::sin((float)(tm * 13 + d * 7) * 0.19f);
                float vv = 0.50f * std::cos((float)(tm * 11 + d * 5) * 0.23f);
                k_tmpl[tm][d] = quant_e4m3(kv);
                v_tmpl[tm][d] = quant_e4m3(vv);
            }
        }

        const int needle_pos = (cc.seq_len > 1000) ? (cc.seq_len / 3 + 17) : (cc.seq_len / 2);
        for (int kp = 0; kp < cc.seq_len; ++kp) {
            int64_t slot = (int64_t)h_bt[kp >> 6] * 64 + (kp & 63);
            int tm = (kp * 3 + (kp >> 6)) & 15;
            bool is_needle = (kp == needle_pos);
            for (int kv_h = 0; kv_h < n_kv; ++kv_h) {
                int64_t sc_idx = slot * n_kv + kv_h;
                h_ks[sc_idx] = is_needle ? 1.75f : (0.04f + 0.01f * (float)((kp + kv_h) & 3));
                h_vs[sc_idx] = is_needle ? 1.25f : (0.15f + 0.03f * (float)((kp + kv_h) & 3));
                uint8_t* kp_dst = h_k.data() + sc_idx * head_dim;
                uint8_t* vp_dst = h_v.data() + sc_idx * head_dim;
                if (is_needle) {
                    for (int d = 0; d < head_dim; ++d) {
                        kp_dst[d] = quant_e4m3(0.6f * std::cos((float)(kv_h * 5 + d) * 0.13f));
                        vp_dst[d] = quant_e4m3(0.8f * std::sin((float)(kv_h * 3 + d) * 0.17f));
                    }
                } else {
                    std::memcpy(kp_dst, k_tmpl[(tm + kv_h) & 15], head_dim);
                    std::memcpy(vp_dst, v_tmpl[(tm + kv_h) & 15], head_dim);
                }
            }
        }

        std::vector<__nv_bfloat16> h_Q((size_t)T * n_h * head_dim);
        std::vector<__nv_bfloat16> h_rel((size_t)T * n_h * rel_extent);
        std::vector<__nv_bfloat16> h_gate((size_t)T * n_h * head_dim);
        std::vector<__nv_bfloat16> h_sinks((size_t)T * n_h);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < n_h; ++h) {
                int kv_h = h / 3;
                h_sinks[(size_t)t * n_h + h] = __float2bfloat16(-1.5f + 0.1f * (float)(h & 7));
                for (int d = 0; d < head_dim; ++d) {
                    float qv = 0.55f * std::cos((float)(kv_h * 5 + d) * 0.13f) + 0.1f * std::sin((float)(t * 7 + h * 3 + d) * 0.11f);
                    h_Q[((size_t)t * n_h + h) * head_dim + d] = __float2bfloat16(qv);
                    h_gate[((size_t)t * n_h + h) * head_dim + d] = __float2bfloat16(0.4f * std::sin((float)(t + h + d) * 0.07f));
                }
                for (int r = 0; r < rel_extent; ++r) {
                    h_rel[((size_t)t * n_h + h) * rel_extent + r] = __float2bfloat16(0.25f * std::cos((float)(r + h + t) * 0.15f));
                }
            }
        }

        CHECK_CUDA_TEST(cudaMemcpy(d_bt, h_bt.data(), (size_t)num_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_k_fp8, h_k.data(), h_k.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_v_fp8, h_v.data(), h_v.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_k_sc, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_v_sc, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemset(d_out, 0, (size_t)T * n_h * head_dim * sizeof(__nv_bfloat16)));

        ink::launch_attention(
            d_Q, nullptr, nullptr, d_rel, d_gate, d_sinks, d_out, d_split,
            cc.use_d_pos ? 0 : start_pos, cc.use_d_pos ? d_pos : nullptr,
            T, pool_toks, false, 128, n_h, n_kv, head_dim, rel_extent, 0,
            d_k_fp8, d_v_fp8, d_k_sc, d_v_sc, d_bt, nullptr, nullptr, 0, nullptr, nullptr);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> h_out((size_t)T * n_h * head_dim);
        CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        int check_ts[2] = {0, T - 1};
        int n_check_t = (T > 1) ? 2 : 1;
        int check_hs[4] = {0, 1, 2, n_h - 1};
        float max_err = 0.0f;

        for (int ti = 0; ti < n_check_t; ++ti) {
            int t = check_ts[ti];
            int q_pos = start_pos + t;
            for (int hi = 0; hi < 4; ++hi) {
                int h = check_hs[hi];
                int kv_h = h / 3;
                float qf[128];
                for (int d = 0; d < head_dim; ++d) qf[d] = __bfloat162float(h_Q[((size_t)t * n_h + h) * head_dim + d]);
                double m_val = (double)__bfloat162float(h_sinks[(size_t)t * n_h + h]);
                double l_val = 1.0;
                double acc[128] = {};
                for (int kp = 0; kp <= q_pos; ++kp) {
                    int64_t slot = (int64_t)h_bt[kp >> 6] * 64 + (kp & 63);
                    int64_t sc_idx = slot * n_kv + kv_h;
                    const uint8_t* kptr = h_k.data() + sc_idx * head_dim;
                    const uint8_t* vptr = h_v.data() + sc_idx * head_dim;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) dot += qf[d] * dequant_e4m3(kptr[d]);
                    dot *= inv_sqrt_d * h_ks[sc_idx];
                    int dist = q_pos - kp;
                    if (dist >= 0 && dist < rel_extent) {
                        dot += __bfloat162float(h_rel[((size_t)t * n_h + h) * rel_extent + dist]);
                    }
                    double m_new = std::max(m_val, (double)dot);
                    double alpha = std::exp(m_val - m_new);
                    double p = std::exp((double)dot - m_new);
                    l_val = l_val * alpha + p;
                    double vs = (double)h_vs[sc_idx];
                    for (int d = 0; d < head_dim; ++d) {
                        acc[d] = acc[d] * alpha + p * ((double)dequant_e4m3(vptr[d]) * vs);
                    }
                    m_val = m_new;
                }
                for (int d = 0; d < head_dim; ++d) {
                    float gv = __bfloat162float(h_gate[((size_t)t * n_h + h) * head_dim + d]);
                    float sig = 1.0f / (1.0f + std::exp(-gv));
                    float ref = (float)(acc[d] / l_val) * sig;
                    float got = __bfloat162float(h_out[((size_t)t * n_h + h) * head_dim + d]);
                    EXPECT_TRUE(std::isfinite(got));
                    float err = std::fabs(got - ref);
                    if (!(err <= max_err)) max_err = err;
                }
            }
        }
        EXPECT_TRUE(max_err < 0.025f);
    }

    cudaFree(d_k_fp8); cudaFree(d_v_fp8); cudaFree(d_k_sc); cudaFree(d_v_sc);
    cudaFree(d_bt); cudaFree(d_pos);
    cudaFree(d_Q); cudaFree(d_rel); cudaFree(d_gate); cudaFree(d_sinks); cudaFree(d_out); cudaFree(d_split);
}

static void test_nvfp4_w4a16_gemm_parity() {
    const int N = 512;
    const int K = 256;
    const int ms[] = {1, 4, 8, 16, 32, 96, 128};
    const int max_m = 128;

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.025f, 0.025f);
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    std::vector<__nv_bfloat16> h_W((size_t)N * K);
    std::vector<__nv_bfloat16> h_X((size_t)max_m * K);
    for (auto& v : h_W) v = __float2bfloat16(dist(rng));
    for (auto& v : h_X) v = __float2bfloat16(xdist(rng));

    __nv_bfloat16 *d_W = nullptr, *d_X = nullptr, *d_Y_bf16 = nullptr;
    uint8_t *d_W_fp4 = nullptr, *d_W_sc = nullptr;
    float* d_Y_fp32 = nullptr;
    cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_W_fp4, (size_t)N * (K / 2));
    cudaMalloc(&d_W_sc, (size_t)N * (K / 16));
    cudaMalloc(&d_Y_bf16, (size_t)max_m * N * sizeof(__nv_bfloat16));
    cudaMalloc(&d_Y_fp32, (size_t)max_m * N * sizeof(float));

    cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

    ink::launch_quantize_bf16_to_nvfp4(d_W, d_W_fp4, d_W_sc, N, K, 0);
    cudaDeviceSynchronize();

    for (int M : ms) {
        std::vector<float> h_ref((size_t)M * N, 0.0f);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int k = 0; k < K; ++k) {
                    acc += __bfloat162float(h_X[(size_t)m * K + k]) * __bfloat162float(h_W[(size_t)n * K + k]);
                }
                h_ref[(size_t)m * N + n] = acc;
            }
        }

        ink::launch_nvfp4_w4a16_gemm(d_X, d_W_fp4, d_W_sc, nullptr, d_Y_fp32, M, N, K, 0);
        ink::launch_nvfp4_w4a16_gemm(d_X, d_W_fp4, d_W_sc, d_Y_bf16, nullptr, M, N, K, 0);
        cudaDeviceSynchronize();

        std::vector<float> h_fp32((size_t)M * N);
        std::vector<__nv_bfloat16> h_bf16((size_t)M * N);
        cudaMemcpy(h_fp32.data(), d_Y_fp32, h_fp32.size() * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bf16.data(), d_Y_bf16, h_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

        double dot32 = 0.0, n_ref = 0.0, n_32 = 0.0, dot16 = 0.0, n_16 = 0.0;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            EXPECT_TRUE(std::isfinite(h_fp32[i]));
            float v16 = __bfloat162float(h_bf16[i]);
            EXPECT_TRUE(std::isfinite(v16));
            dot32 += (double)h_ref[i] * (double)h_fp32[i];
            dot16 += (double)h_ref[i] * (double)v16;
            n_ref += (double)h_ref[i] * (double)h_ref[i];
            n_32  += (double)h_fp32[i] * (double)h_fp32[i];
            n_16  += (double)v16 * (double)v16;
        }
        double cos32 = dot32 / (std::sqrt(n_ref * n_32) + 1e-12);
        double cos16 = dot16 / (std::sqrt(n_ref * n_16) + 1e-12);
        EXPECT_TRUE(cos32 > 0.990);
        EXPECT_TRUE(cos16 > 0.990);
    }

    cudaFree(d_W); cudaFree(d_X); cudaFree(d_W_fp4); cudaFree(d_W_sc);
    cudaFree(d_Y_bf16); cudaFree(d_Y_fp32);
}

static void test_gpu_block_verify_c24_and_batch_attn() {
    const int B = 24;
    const int L = 4;
    const int T = B * L;
    const int V = 128;

    std::vector<ink::SampledRowSummary> h_sums(T);
    std::vector<ink::SampledCand> h_cands((size_t)T * ink::kSampledVerifyMaxCand);
    std::vector<ink::DraftTokenDist> h_q((size_t)B * (L - 1));
    std::vector<int32_t> h_toks(T);
    ink::GpuBlockVerifyParams bv{};
    bv.draft_stride = L - 1;
    bv.vocab_size = V;

    for (int b = 0; b < B; ++b) {
        bv.temps[b] = 0.6f;
        bv.top_ps[b] = 0.95f;
        bv.top_ks[b] = 2;
        bv.seeds[b] = 1000ULL + (uint64_t)b * 7919ULL;
        h_toks[b * L + 0] = 1;
        for (int j = 0; j < L - 1; ++j) {
            int32_t tid = 10 + ((b + j) % 50);
            h_toks[b * L + j + 1] = tid;
            auto& qd = h_q[b * (L - 1) + j];
            qd.count = 2;
            qd.ids[0] = tid;
            qd.probs[0] = 0.9f;
            qd.ids[1] = tid + 1;
            qd.probs[1] = 0.1f;
            qd.pre_conf = 0.9f;
        }
        for (int l = 0; l < L; ++l) {
            int row = b * L + l;
            int32_t target_id = (l < L - 1) ? h_toks[b * L + l + 1] : (70 + (b % 20));
            h_sums[row].local_max = 10.0f;
            h_sums[row].local_sum = 1.05f;
            h_sums[row].u_bound = 0.0f;
            h_sums[row].count = 2;
            h_cands[(size_t)row * ink::kSampledVerifyMaxCand + 0] = {1.0f, target_id};
            h_cands[(size_t)row * ink::kSampledVerifyMaxCand + 1] = {0.05f, target_id + 1};
        }
    }

    ink::SampledRowSummary* d_sums = nullptr;
    ink::SampledCand* d_cands = nullptr;
    ink::DraftTokenDist* d_q = nullptr;
    int32_t* d_toks = nullptr;
    ink::SpecVerifyResult* d_res = nullptr;
    cudaMalloc(&d_sums, h_sums.size() * sizeof(ink::SampledRowSummary));
    cudaMalloc(&d_cands, h_cands.size() * sizeof(ink::SampledCand));
    cudaMalloc(&d_q, h_q.size() * sizeof(ink::DraftTokenDist));
    cudaMalloc(&d_toks, h_toks.size() * sizeof(int32_t));
    cudaMalloc(&d_res, (size_t)B * sizeof(ink::SpecVerifyResult));
    cudaMemcpy(d_sums, h_sums.data(), h_sums.size() * sizeof(ink::SampledRowSummary), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cands, h_cands.data(), h_cands.size() * sizeof(ink::SampledCand), cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(ink::DraftTokenDist), cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), h_toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    ink::launch_gpu_block_verify(d_sums, d_cands, d_q, d_toks, d_res, B, L, bv, 0);
    std::vector<ink::SpecVerifyResult> h_res(B);
    cudaMemcpy(h_res.data(), d_res, (size_t)B * sizeof(ink::SpecVerifyResult), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    for (int b = 0; b < B; ++b) {
        EXPECT_TRUE(h_res[b].accepted >= 0 && h_res[b].accepted <= L - 1);
        EXPECT_TRUE(h_res[b].next_token >= 0 && h_res[b].next_token < V);
    }

    cudaFree(d_sums); cudaFree(d_cands); cudaFree(d_q); cudaFree(d_toks); cudaFree(d_res);

    const int n_h = 24, n_kv = 8, head_dim = 128, rel_extent = 64;
    const int blocks_per_seq = 4;
    const int total_blocks = B * blocks_per_seq;
    const int total_pos = total_blocks * 64;
    std::vector<__nv_bfloat16> h_Q((size_t)T * n_h * head_dim, __float2bfloat16(0.1f));
    std::vector<__nv_bfloat16> h_rel((size_t)T * n_h * rel_extent, __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> h_gate((size_t)T * n_h * head_dim, __float2bfloat16(0.5f));
    std::vector<__nv_bfloat16> h_sinks((size_t)T * n_h, __float2bfloat16(0.0f));
    std::vector<uint8_t> h_k((size_t)total_pos * n_kv * head_dim, 0x38);
    std::vector<uint8_t> h_v((size_t)total_pos * n_kv * head_dim, 0x38);
    std::vector<float> h_ks((size_t)total_pos * n_kv, 0.25f);
    std::vector<float> h_vs((size_t)total_pos * n_kv, 0.25f);
    std::vector<int32_t> h_slots(B), h_pos(B), h_bt((size_t)B * blocks_per_seq);
    for (int b = 0; b < B; ++b) {
        h_slots[b] = b;
        h_pos[b] = 120 + (b % 32);
        for (int blk = 0; blk < blocks_per_seq; ++blk) h_bt[b * blocks_per_seq + blk] = b * blocks_per_seq + blk;
    }

    __nv_bfloat16 *d_Q = nullptr, *d_rel = nullptr, *d_gate = nullptr, *d_sinks = nullptr, *d_out = nullptr;
    uint8_t *d_k = nullptr, *d_v = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr, *d_split = nullptr;
    int32_t *d_slots = nullptr, *d_pos = nullptr, *d_bt = nullptr;
    cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_rel, h_rel.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_gate, h_gate.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_sinks, h_sinks.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_out, h_Q.size() * sizeof(__nv_bfloat16));
    cudaMalloc(&d_k, h_k.size());
    cudaMalloc(&d_v, h_v.size());
    cudaMalloc(&d_ks, h_ks.size() * sizeof(float));
    cudaMalloc(&d_vs, h_vs.size() * sizeof(float));
    cudaMalloc(&d_split, (size_t)T * 16 * n_h * (head_dim + 2) * sizeof(float));
    cudaMalloc(&d_slots, (size_t)B * sizeof(int32_t));
    cudaMalloc(&d_pos, (size_t)B * sizeof(int32_t));
    cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t));
    cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_k, h_k.data(), h_k.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v, h_v.data(), h_v.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_slots, h_slots.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_pos, h_pos.data(), (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    ink::launch_attention_batch_verify(
        d_Q, nullptr, nullptr, d_rel, d_gate, d_sinks, d_out,
        d_slots, d_pos, B, L, blocks_per_seq * 64, false, 1024,
        n_h, n_kv, head_dim, rel_extent, 0,
        d_k, d_v, d_ks, d_vs, d_split, d_bt, blocks_per_seq);
    std::vector<__nv_bfloat16> h_out(h_Q.size());
    cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    cudaDeviceSynchronize();
    for (size_t i = 0; i < h_out.size(); i += 17) {
        EXPECT_TRUE(std::isfinite(__bfloat162float(h_out[i])));
    }

    cudaFree(d_Q); cudaFree(d_rel); cudaFree(d_gate); cudaFree(d_sinks); cudaFree(d_out);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_ks); cudaFree(d_vs); cudaFree(d_split);
    cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_bt);
}

static void test_swap_ab_fp8_and_nvfp4_tc_small_m_parity() {
    const int K = 256;
    const int Ns[] = {64, 216};
    const int Ms[] = {2, 3, 4, 5, 7, 8};
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    for (int N : Ns) {
        std::vector<__nv_bfloat16> h_W((size_t)N * K);
        for (auto& v : h_W) v = __float2bfloat16(dist(rng));
        __nv_bfloat16* d_W = nullptr;
        uint8_t* d_W_fp8 = nullptr;
        float* d_W_fp8_sc = nullptr;
        uint8_t* d_W_fp4 = nullptr;
        uint8_t* d_W_fp4_sc = nullptr;
        cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_W_fp8, (size_t)N * K);
        cudaMalloc(&d_W_fp8_sc, (size_t)N * sizeof(float));
        cudaMalloc(&d_W_fp4, (size_t)N * (K / 2));
        cudaMalloc(&d_W_fp4_sc, (size_t)N * (K / 16));
        cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        ink::launch_quantize_bf16_to_fp8_rowwise(d_W, d_W_fp8, d_W_fp8_sc, N, K, 0);
        ink::launch_quantize_bf16_to_nvfp4(d_W, d_W_fp4, d_W_fp4_sc, N, K, 0);
        cudaDeviceSynchronize();

        std::vector<uint8_t> h_W_fp8((size_t)N * K);
        std::vector<float> h_W_fp8_sc(N);
        cudaMemcpy(h_W_fp8.data(), d_W_fp8, h_W_fp8.size(), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_W_fp8_sc.data(), d_W_fp8_sc, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);

        for (int M : Ms) {
            std::vector<__nv_bfloat16> h_X((size_t)M * K);
            for (auto& v : h_X) v = __float2bfloat16(dist(rng));
            __nv_bfloat16* d_X = nullptr;
            __nv_bfloat16* d_Y_bf16 = nullptr;
            float* d_Y_fp32 = nullptr;
            cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16));
            cudaMalloc(&d_Y_bf16, (size_t)M * N * sizeof(__nv_bfloat16));
            cudaMalloc(&d_Y_fp32, (size_t)M * N * sizeof(float));
            cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

            ink::launch_fp8_small_gemm(d_X, d_W_fp8, d_W_fp8_sc, d_Y_bf16, d_Y_fp32, M, N, K, 0);
            cudaDeviceSynchronize();
            std::vector<__nv_bfloat16> h_Y_bf16((size_t)M * N);
            std::vector<float> h_Y_fp32((size_t)M * N);
            cudaMemcpy(h_Y_bf16.data(), d_Y_bf16, h_Y_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_Y_fp32.data(), d_Y_fp32, h_Y_fp32.size() * sizeof(float), cudaMemcpyDeviceToHost);

            float max_err_fp8 = 0.0f;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        __nv_fp8_e4m3 fw;
                        fw.__x = h_W_fp8[(size_t)n * K + k];
                        ref += __bfloat162float(h_X[(size_t)m * K + k]) * (float)fw * h_W_fp8_sc[n];
                    }
                    float got = h_Y_fp32[(size_t)m * N + n];
                    EXPECT_TRUE(std::isfinite(got));
                    max_err_fp8 = std::max(max_err_fp8, std::fabs(got - ref));
                    float bf_err = std::fabs(__bfloat162float(h_Y_bf16[(size_t)m * N + n]) - ref);
                    EXPECT_TRUE(bf_err < 0.15f);
                }
            }
            EXPECT_TRUE(max_err_fp8 < 0.05f);

            ink::launch_nvfp4_w4a16_gemm(d_X, d_W_fp4, d_W_fp4_sc, d_Y_bf16, d_Y_fp32, M, N, K, 0);
            cudaDeviceSynchronize();
            cudaMemcpy(h_Y_fp32.data(), d_Y_fp32, h_Y_fp32.size() * sizeof(float), cudaMemcpyDeviceToHost);
            float max_err_fp4 = 0.0f;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    float ref = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        ref += __bfloat162float(h_X[(size_t)m * K + k]) * __bfloat162float(h_W[(size_t)n * K + k]);
                    }
                    float got = h_Y_fp32[(size_t)m * N + n];
                    EXPECT_TRUE(std::isfinite(got));
                    max_err_fp4 = std::max(max_err_fp4, std::fabs(got - ref));
                }
            }
            EXPECT_TRUE(max_err_fp4 < 2.5f);

            cudaFree(d_X); cudaFree(d_Y_bf16); cudaFree(d_Y_fp32);
        }
        cudaFree(d_W); cudaFree(d_W_fp8); cudaFree(d_W_fp8_sc); cudaFree(d_W_fp4); cudaFree(d_W_fp4_sc);
    }
}

static void test_moe_small_batch_nvfp4_swap_ab_parity() {
    const int D = 256, inter = 128, E = 16, K = 8;
    const int Ts[] = {2, 4, 6, 8};
    std::mt19937 rng(7373);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<uint8_t> h_w13((size_t)E * (2 * inter) * (D / 2));
    std::vector<uint8_t> h_s13((size_t)E * (2 * inter) * (D / 16));
    std::vector<float> h_a13(E, 25.0f), h_d13(1, 200.0f);
    std::vector<uint8_t> h_w2((size_t)E * D * (inter / 2));
    std::vector<uint8_t> h_s2((size_t)E * D * (inter / 16));
    std::vector<float> h_a2(E, 25.0f), h_d2(1, 200.0f);
    for (auto& b : h_w13) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_s13) b = 0x38;
    for (auto& b : h_w2) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_s2) b = 0x38;

    uint8_t *d_w13 = nullptr, *d_s13 = nullptr, *d_w2 = nullptr, *d_s2 = nullptr;
    float *d_a13 = nullptr, *d_d13 = nullptr, *d_a2 = nullptr, *d_d2 = nullptr;
    cudaMalloc(&d_w13, h_w13.size()); cudaMalloc(&d_s13, h_s13.size());
    cudaMalloc(&d_a13, h_a13.size() * sizeof(float)); cudaMalloc(&d_d13, sizeof(float));
    cudaMalloc(&d_w2, h_w2.size()); cudaMalloc(&d_s2, h_s2.size());
    cudaMalloc(&d_a2, h_a2.size() * sizeof(float)); cudaMalloc(&d_d2, sizeof(float));
    cudaMemcpy(d_w13, h_w13.data(), h_w13.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s13, h_s13.data(), h_s13.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a13, h_a13.data(), h_a13.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_d13, h_d13.data(), sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s2, h_s2.data(), h_s2.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a2, h_a2.data(), h_a2.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_d2, h_d2.data(), sizeof(float), cudaMemcpyHostToDevice);

    auto lut_fp4 = [](int nib) -> float {
        static const float kLut[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                       -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        return kLut[nib & 15];
    };

    for (int T : Ts) {
        std::vector<__nv_bfloat16> h_x((size_t)T * D);
        for (auto& v : h_x) v = __float2bfloat16(dist(rng));
        std::vector<int32_t> h_ids((size_t)T * K);
        std::vector<float> h_wts((size_t)T * K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                h_ids[t * K + k] = (k < 3) ? k : ((t + k) % E);
                h_wts[t * K + k] = 0.125f;
            }
        }
        __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
        int32_t *d_ids = nullptr, *d_uniq = nullptr;
        float *d_wts = nullptr, *d_act = nullptr;
        cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_out, h_x.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t));
        cudaMalloc(&d_wts, h_wts.size() * sizeof(float));
        cudaMalloc(&d_uniq, 4096 * sizeof(int32_t));
        cudaMalloc(&d_act, ((size_t)T * K * inter + (size_t)T * D) * sizeof(float));
        cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice);

        ink::launch_moe_small_batch_nvfp4(
            d_x, d_ids, d_wts, d_w13, d_s13, d_a13, d_d13, d_w2, d_s2, d_a2, d_d2,
            d_uniq, d_act, d_out, T, D, inter, K, 15.0f, 15.0f, 0);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> h_out((size_t)T * D);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

        float gscale = 25.0f / 200.0f;
        float max_err = 0.0f;
        float max_ref = 0.0f;
        for (int t = 0; t < T; ++t) {
            std::vector<float> ref(D, 0.0f);
            for (int k = 0; k < K; ++k) {
                int e = h_ids[t * K + k];
                float w = h_wts[t * K + k];
                std::vector<float> act(inter, 0.0f);
                for (int j = 0; j < inter; ++j) {
                    float ag = 0.0f, au = 0.0f;
                    const uint8_t* wg = h_w13.data() + ((size_t)e * 2 * inter + 2 * j) * (D / 2);
                    const uint8_t* wu = h_w13.data() + ((size_t)e * 2 * inter + 2 * j + 1) * (D / 2);
                    for (int d = 0; d < D; ++d) {
                        float xv = __bfloat162float(h_x[(size_t)t * D + d]);
                        int shift = (d & 1) * 4;
                        ag += xv * lut_fp4((wg[d >> 1] >> shift) & 15);
                        au += xv * lut_fp4((wu[d >> 1] >> shift) & 15);
                    }
                    ag *= gscale;
                    au *= gscale;
                    float sig = 1.0f / (1.0f + std::exp(-ag));
                    float gc = std::tanh(ag / 15.0f) * 15.0f;
                    float uc = std::tanh(au / 15.0f) * 15.0f;
                    act[j] = (gc * sig * uc) * w;
                }
                for (int d = 0; d < D; ++d) {
                    const uint8_t* w2r = h_w2.data() + ((size_t)e * D + d) * (inter / 2);
                    float sum = 0.0f;
                    for (int j = 0; j < inter; ++j) {
                        int shift = (j & 1) * 4;
                        sum += act[j] * lut_fp4((w2r[j >> 1] >> shift) & 15);
                    }
                    ref[d] += sum * gscale;
                }
            }
            for (int d = 0; d < D; ++d) {
                float got = __bfloat162float(h_out[(size_t)t * D + d]);
                EXPECT_TRUE(std::isfinite(got));
                max_ref = std::max(max_ref, std::fabs(ref[d]));
                max_err = std::max(max_err, std::fabs(got - ref[d]));
            }
        }
        EXPECT_TRUE(max_ref > 0.5f);
        EXPECT_TRUE(max_err < 0.05f * max_ref);

        cudaFree(d_x); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_wts); cudaFree(d_uniq); cudaFree(d_act);
    }
    cudaFree(d_w13); cudaFree(d_s13); cudaFree(d_a13); cudaFree(d_d13);
    cudaFree(d_w2); cudaFree(d_s2); cudaFree(d_a2); cudaFree(d_d2);
}

static void test_high_concurrency_batch_verify_fp8_tc_and_nvfp4_tc() {
    auto quant_e4m3 = [](float x) -> uint8_t {
        __nv_fp8_e4m3 v(x);
        return *reinterpret_cast<uint8_t*>(&v);
    };
    auto dequant_e4m3 = [](uint8_t b) -> float {
        __nv_fp8_e4m3 v;
        *reinterpret_cast<uint8_t*>(&v) = b;
        return float(v);
    };

    const int B = 8;
    const int L = 6;
    const int T = B * L;
    const int n_heads = 24;
    const int n_kv_heads = 8;
    const int head_dim = 128;
    const int rel_extent = 1024;
    const int max_blocks_per_seq = 16;
    const int num_phys_blocks = B * 8;
    const int cache_cap = num_phys_blocks * 64;

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> udist(-0.35f, 0.35f);
    std::vector<int32_t> h_slots(B), h_pos(B);
    std::vector<int32_t> h_bt((size_t)B * max_blocks_per_seq, 0);
    for (int b = 0; b < B; ++b) {
        h_slots[b] = b;
        h_pos[b] = 192 + b * 24;
        for (int p = 0; p < 8; ++p) {
            h_bt[(size_t)b * max_blocks_per_seq + p] = (b * 8 + ((p * 5 + 3) % 8));
        }
    }

    std::vector<__nv_bfloat16> h_Q((size_t)T * n_heads * head_dim);
    std::vector<__nv_bfloat16> h_rel((size_t)T * n_heads * rel_extent);
    std::vector<__nv_bfloat16> h_gate((size_t)T * n_heads * head_dim);
    std::vector<__nv_bfloat16> h_sinks((size_t)T * n_heads);
    for (auto& v : h_Q) v = __float2bfloat16(udist(rng));
    for (auto& v : h_rel) v = __float2bfloat16(udist(rng) * 0.25f);
    for (auto& v : h_gate) v = __float2bfloat16(0.5f + udist(rng));
    for (auto& v : h_sinks) v = __float2bfloat16(-1.5f + udist(rng));

    std::vector<uint8_t> h_kfp8((size_t)cache_cap * n_kv_heads * head_dim);
    std::vector<uint8_t> h_vfp8((size_t)cache_cap * n_kv_heads * head_dim);
    std::vector<float> h_ksc((size_t)cache_cap * n_kv_heads, 1.0f);
    std::vector<float> h_vsc((size_t)cache_cap * n_kv_heads, 1.0f);
    for (size_t i = 0; i < h_ksc.size(); ++i) {
        h_ksc[i] = 0.08f + 0.02f * float(i % 5);
        h_vsc[i] = 0.07f + 0.02f * float((i + 2) % 5);
    }
    for (size_t i = 0; i < h_kfp8.size(); ++i) {
        h_kfp8[i] = quant_e4m3(udist(rng) * 4.0f);
        h_vfp8[i] = quant_e4m3(udist(rng) * 4.0f);
    }

    __nv_bfloat16 *d_Q, *d_rel, *d_gate, *d_sinks, *d_out;
    uint8_t *d_kfp8, *d_vfp8;
    float *d_ksc, *d_vsc, *d_split;
    int32_t *d_slots, *d_pos, *d_bt;
    CHECK_CUDA_TEST(cudaMalloc(&d_Q, h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_rel, h_rel.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gate, h_gate.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, h_Q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_kfp8, h_kfp8.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_vfp8, h_vfp8.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_ksc, h_ksc.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_vsc, h_vsc.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_split, (size_t)T * n_heads * 16 * 130 * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_slots, B * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_pos, B * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));

    CHECK_CUDA_TEST(cudaMemcpy(d_Q, h_Q.data(), h_Q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_kfp8, h_kfp8.data(), h_kfp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_vfp8, h_vfp8.data(), h_vfp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_slots, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_pos, h_pos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::launch_attention_batch_verify(
        d_Q, nullptr, nullptr, d_rel, d_gate, d_sinks, d_out,
        d_slots, d_pos, B, L, cache_cap, false, 1024,
        n_heads, n_kv_heads, head_dim, rel_extent, 0,
        d_kfp8, d_vfp8, d_ksc, d_vsc, d_split, d_bt, max_blocks_per_seq);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_out(h_Q.size());
    CHECK_CUDA_TEST(cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    float max_attn_err = 0.0f;
    const float inv_sqrt_d = 1.0f / std::sqrt(float(head_dim));
    for (int b = 0; b < B; b += 3) {
        int sp = h_pos[b];
        for (int j = 0; j < L; j += 2) {
            int t = b * L + j;
            int q_pos = sp + j;
            for (int h = 0; h < n_heads; h += 5) {
                int kv_h = h / 3;
                std::vector<float> scores(q_pos + 1, 0.0f);
                float max_s = __bfloat162float(h_sinks[(size_t)t * n_heads + h]);
                for (int kp = 0; kp <= q_pos; ++kp) {
                    int pb = h_bt[(size_t)b * max_blocks_per_seq + (kp >> 6)];
                    int64_t sc_idx = ((int64_t)pb * 64 + (kp & 63)) * n_kv_heads + kv_h;
                    float ks = h_ksc[sc_idx];
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        float qv = __bfloat162float(h_Q[((size_t)t * n_heads + h) * head_dim + d]);
                        float kv = dequant_e4m3(h_kfp8[sc_idx * head_dim + d]) * ks;
                        dot += qv * kv;
                    }
                    dot *= inv_sqrt_d;
                    int dist = q_pos - kp;
                    if (dist >= 0 && dist < rel_extent) {
                        dot += __bfloat162float(h_rel[((size_t)t * n_heads + h) * rel_extent + dist]);
                    }
                    scores[kp] = dot;
                    if (dot > max_s) max_s = dot;
                }
                float denom = std::exp(__bfloat162float(h_sinks[(size_t)t * n_heads + h]) - max_s);
                std::vector<float> acc(head_dim, 0.0f);
                for (int kp = 0; kp <= q_pos; ++kp) {
                    float w = std::exp(scores[kp] - max_s);
                    denom += w;
                    int pb = h_bt[(size_t)b * max_blocks_per_seq + (kp >> 6)];
                    int64_t sc_idx = ((int64_t)pb * 64 + (kp & 63)) * n_kv_heads + kv_h;
                    float vs = h_vsc[sc_idx];
                    for (int d = 0; d < head_dim; ++d) {
                        acc[d] += w * dequant_e4m3(h_vfp8[sc_idx * head_dim + d]) * vs;
                    }
                }
                for (int d = 0; d < head_dim; ++d) {
                    float g = __bfloat162float(h_gate[((size_t)t * n_heads + h) * head_dim + d]);
                    float sig = 1.0f / (1.0f + std::exp(-g));
                    float ref = (acc[d] / denom) * sig;
                    float got = __bfloat162float(h_out[((size_t)t * n_heads + h) * head_dim + d]);
                    EXPECT_TRUE(std::isfinite(got));
                    max_attn_err = std::max(max_attn_err, std::fabs(got - ref));
                }
            }
        }
    }
    EXPECT_TRUE(max_attn_err < 0.03f);

    cudaFree(d_Q); cudaFree(d_rel); cudaFree(d_gate); cudaFree(d_sinks); cudaFree(d_out);
    cudaFree(d_kfp8); cudaFree(d_vfp8); cudaFree(d_ksc); cudaFree(d_vsc); cudaFree(d_split);
    cudaFree(d_slots); cudaFree(d_pos); cudaFree(d_bt);

    const int M_list[] = {96, 144, 192};
    const int N_gemm = 256;
    const int K_gemm = 256;
    std::vector<__nv_bfloat16> h_W((size_t)N_gemm * K_gemm);
    for (auto& v : h_W) v = __float2bfloat16(udist(rng));
    __nv_bfloat16* d_W = nullptr;
    uint8_t *d_W_fp4 = nullptr, *d_W_sc = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_W_fp4, (size_t)N_gemm * (K_gemm / 2)));
    CHECK_CUDA_TEST(cudaMalloc(&d_W_sc, (size_t)N_gemm * (K_gemm / 16)));
    CHECK_CUDA_TEST(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ink::launch_quantize_bf16_to_nvfp4(d_W, d_W_fp4, d_W_sc, N_gemm, K_gemm, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    for (int M : M_list) {
        std::vector<__nv_bfloat16> h_X((size_t)M * K_gemm);
        for (auto& v : h_X) v = __float2bfloat16(udist(rng));
        __nv_bfloat16 *d_X = nullptr, *d_Y_bf16 = nullptr;
        float* d_Y_fp32 = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_Y_bf16, (size_t)M * N_gemm * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_Y_fp32, (size_t)M * N_gemm * sizeof(float)));
        CHECK_CUDA_TEST(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        ink::launch_nvfp4_w4a4_gemm(d_X, d_W_fp4, d_W_sc, d_Y_bf16, d_Y_fp32, M, N_gemm, K_gemm, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<float> h_Y((size_t)M * N_gemm);
        CHECK_CUDA_TEST(cudaMemcpy(h_Y.data(), d_Y_fp32, h_Y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_ref = 0.0f, max_err = 0.0f;
        for (int m = 0; m < M; m += 13) {
            for (int n = 0; n < N_gemm; n += 17) {
                float ref = 0.0f;
                for (int k = 0; k < K_gemm; ++k) {
                    ref += __bfloat162float(h_X[(size_t)m * K_gemm + k]) * __bfloat162float(h_W[(size_t)n * K_gemm + k]);
                }
                float got = h_Y[(size_t)m * N_gemm + n];
                EXPECT_TRUE(std::isfinite(got));
                max_ref = std::max(max_ref, std::fabs(ref));
                max_err = std::max(max_err, std::fabs(got - ref));
            }
        }
        EXPECT_TRUE(max_ref > 0.2f);
        EXPECT_TRUE(max_err < 0.35f * max_ref + 0.20f);
        cudaFree(d_X); cudaFree(d_Y_bf16); cudaFree(d_Y_fp32);
    }
    cudaFree(d_W); cudaFree(d_W_fp4); cudaFree(d_W_sc);

    {
        const int Bl = 4, Ll = 5, Tl = Bl * Ll;
        const int cap_l = 128;
        const int win_l = 64;
        std::vector<int32_t> sl_l(Bl), pos_l(Bl);
        for (int b = 0; b < Bl; ++b) { sl_l[b] = b; pos_l[b] = 48 + b * 12; }
        std::vector<__nv_bfloat16> q_l((size_t)Tl * n_heads * head_dim);
        std::vector<__nv_bfloat16> r_l((size_t)Tl * n_heads * rel_extent);
        std::vector<__nv_bfloat16> g_l((size_t)Tl * n_heads * head_dim);
        std::vector<__nv_bfloat16> s_l((size_t)Tl * n_heads);
        std::vector<__nv_bfloat16> kc_l((size_t)Bl * cap_l * n_kv_heads * head_dim);
        std::vector<__nv_bfloat16> vc_l((size_t)Bl * cap_l * n_kv_heads * head_dim);
        for (auto& v : q_l) v = __float2bfloat16(udist(rng));
        for (auto& v : r_l) v = __float2bfloat16(udist(rng) * 0.2f);
        for (auto& v : g_l) v = __float2bfloat16(0.5f + udist(rng));
        for (auto& v : s_l) v = __float2bfloat16(-1.2f + udist(rng));
        for (auto& v : kc_l) v = __float2bfloat16(udist(rng));
        for (auto& v : vc_l) v = __float2bfloat16(udist(rng));

        __nv_bfloat16 *dq, *dr, *dg, *ds, *dkc, *dvc, *dout;
        float* dspl;
        int32_t *dsl, *dpos;
        CHECK_CUDA_TEST(cudaMalloc(&dq, q_l.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&dr, r_l.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&dg, g_l.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&ds, s_l.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&dkc, kc_l.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&dvc, vc_l.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&dout, q_l.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&dspl, (size_t)Tl * n_heads * 8 * 130 * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&dsl, Bl * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&dpos, Bl * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMemcpy(dq, q_l.data(), q_l.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dr, r_l.data(), r_l.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dg, g_l.data(), g_l.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(ds, s_l.data(), s_l.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dkc, kc_l.data(), kc_l.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dvc, vc_l.data(), vc_l.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dsl, sl_l.data(), Bl * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(dpos, pos_l.data(), Bl * sizeof(int32_t), cudaMemcpyHostToDevice));

        ink::launch_attention_batch_verify(
            dq, dkc, dvc, dr, dg, ds, dout,
            dsl, dpos, Bl, Ll, cap_l, true, win_l,
            n_heads, n_kv_heads, head_dim, rel_extent, 0,
            nullptr, nullptr, nullptr, nullptr, dspl, nullptr, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hout(q_l.size());
        CHECK_CUDA_TEST(cudaMemcpy(hout.data(), dout, hout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        float max_lerr = 0.0f;
        for (int b = 0; b < Bl; ++b) {
            int sp = pos_l[b];
            for (int j = 0; j < Ll; j += 2) {
                int t = b * Ll + j;
                int q_pos = sp + j;
                int ks = std::max(0, q_pos - win_l + 1);
                for (int h = 0; h < n_heads; h += 7) {
                    int kv_h = h / 3;
                    float ms = __bfloat162float(s_l[(size_t)t * n_heads + h]);
                    std::vector<float> scs(q_pos - ks + 1, 0.0f);
                    for (int kp = ks; kp <= q_pos; ++kp) {
                        int kslot = kp % cap_l;
                        float dot = 0.0f;
                        for (int d = 0; d < head_dim; ++d) {
                            float qv = __bfloat162float(q_l[((size_t)t * n_heads + h) * head_dim + d]);
                            float kv = __bfloat162float(kc_l[(((size_t)b * cap_l + kslot) * n_kv_heads + kv_h) * head_dim + d]);
                            dot += qv * kv;
                        }
                        dot *= inv_sqrt_d;
                        int dist = q_pos - kp;
                        if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_l[((size_t)t * n_heads + h) * rel_extent + dist]);
                        scs[kp - ks] = dot;
                        if (dot > ms) ms = dot;
                    }
                    float den = std::exp(__bfloat162float(s_l[(size_t)t * n_heads + h]) - ms);
                    std::vector<float> acc(head_dim, 0.0f);
                    for (int kp = ks; kp <= q_pos; ++kp) {
                        int kslot = kp % cap_l;
                        float w = std::exp(scs[kp - ks] - ms);
                        den += w;
                        for (int d = 0; d < head_dim; ++d) {
                            acc[d] += w * __bfloat162float(vc_l[(((size_t)b * cap_l + kslot) * n_kv_heads + kv_h) * head_dim + d]);
                        }
                    }
                    for (int d = 0; d < head_dim; ++d) {
                        float gv = __bfloat162float(g_l[((size_t)t * n_heads + h) * head_dim + d]);
                        float ref = (acc[d] / den) * (1.0f / (1.0f + std::exp(-gv)));
                        float got = __bfloat162float(hout[((size_t)t * n_heads + h) * head_dim + d]);
                        EXPECT_TRUE(std::isfinite(got));
                        max_lerr = std::max(max_lerr, std::fabs(got - ref));
                    }
                }
            }
        }
        EXPECT_TRUE(max_lerr < 0.02f);
        cudaFree(dq); cudaFree(dr); cudaFree(dg); cudaFree(ds); cudaFree(dkc); cudaFree(dvc); cudaFree(dout);
        cudaFree(dspl); cudaFree(dsl); cudaFree(dpos);
    }
}

void test_tp_gpu_rdma_allreduce_and_graph_replay() {
    constexpr size_t kSlotBytes = 65536;
    uint8_t* h_send = nullptr;
    uint8_t* h_recv = nullptr;
    ink::RdmaCtrlBlock* h_ctrl = nullptr;
    CHECK_CUDA_TEST(cudaHostAlloc(&h_send, 2 * kSlotBytes, cudaHostAllocMapped));
    CHECK_CUDA_TEST(cudaHostAlloc(&h_recv, 2 * kSlotBytes, cudaHostAllocMapped));
    CHECK_CUDA_TEST(cudaHostAlloc(&h_ctrl, sizeof(ink::RdmaCtrlBlock), cudaHostAllocMapped));
    std::memset(h_send, 0, 2 * kSlotBytes);
    std::memset(h_recv, 0, 2 * kSlotBytes);
    std::memset(h_ctrl, 0, sizeof(ink::RdmaCtrlBlock));

    void* d_send = nullptr;
    void* d_recv = nullptr;
    ink::RdmaCtrlBlock* d_ctrl = nullptr;
    CHECK_CUDA_TEST(cudaHostGetDevicePointer(&d_send, h_send, 0));
    CHECK_CUDA_TEST(cudaHostGetDevicePointer(&d_recv, h_recv, 0));
    CHECK_CUDA_TEST(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));

    std::atomic<bool> stop{false};
    std::thread poller([&]() {
        uint32_t expected = 1;
        while (!stop.load(std::memory_order_relaxed)) {
            uint32_t req = __atomic_load_n(&h_ctrl->req_tag, __ATOMIC_ACQUIRE);
            if (req >= expected) {
                uint32_t bytes = h_ctrl->bytes;
                uint32_t slot = h_ctrl->slot & 1u;
                const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(h_send + slot * kSlotBytes);
                __nv_bfloat16* rp = reinterpret_cast<__nv_bfloat16*>(h_recv + slot * kSlotBytes);
                size_t cnt = bytes / 2;
                for (size_t i = 0; i < cnt; ++i) {
                    float v = __bfloat162float(sp[i]);
                    rp[i] = __float2bfloat16(v * 0.5f + 1.0f);
                }
                __atomic_store_n(&h_ctrl->done_tag, expected, __ATOMIC_RELEASE);
                expected++;
            } else {
                std::this_thread::yield();
            }
        }
    });

    cudaStream_t st = nullptr;
    CHECK_CUDA_TEST(cudaStreamCreate(&st));
    for (size_t cnt : {size_t(37), size_t(2048), size_t(16384)}) {
        std::vector<__nv_bfloat16> h_in(cnt), h_out(cnt);
        for (size_t i = 0; i < cnt; ++i) {
            h_in[i] = __float2bfloat16(static_cast<float>((i % 17) - 8) * 0.25f);
        }
        __nv_bfloat16* d_buf = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_buf, cnt * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMemcpy(d_buf, h_in.data(), cnt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        ink::launch_rdma_allreduce_bf16(d_buf, d_send, d_recv, d_ctrl, cnt, kSlotBytes, st);
        CHECK_CUDA_TEST(cudaMemcpyAsync(h_out.data(), d_buf, cnt * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));
        for (size_t i = 0; i < cnt; ++i) {
            float v = __bfloat162float(h_in[i]);
            float peer = __bfloat162float(__float2bfloat16(v * 0.5f + 1.0f));
            float ref = __bfloat162float(__float2bfloat16(v + peer));
            float got = __bfloat162float(h_out[i]);
            EXPECT_TRUE(std::fabs(got - ref) < 1e-2f);
        }
        CHECK_CUDA_TEST(cudaFree(d_buf));
    }

    constexpr size_t kGraphCnt = 16384;
    __nv_bfloat16* d_gbuf = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_gbuf, kGraphCnt * sizeof(__nv_bfloat16)));
    std::vector<__nv_bfloat16> h_gin(kGraphCnt), h_gout(kGraphCnt);
    for (size_t i = 0; i < kGraphCnt; ++i) {
        h_gin[i] = __float2bfloat16(static_cast<float>((i % 9) - 4) * 0.125f);
    }

    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CHECK_CUDA_TEST(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    for (int step = 0; step < 4; ++step) {
        ink::launch_rdma_allreduce_bf16(d_gbuf, d_send, d_recv, d_ctrl, kGraphCnt, kSlotBytes, st);
    }
    CHECK_CUDA_TEST(cudaStreamEndCapture(st, &g));
    CHECK_CUDA_TEST(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

    for (int rep = 0; rep < 5; ++rep) {
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_gbuf, h_gin.data(), kGraphCnt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaGraphLaunch(ge, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(h_gout.data(), d_gbuf, kGraphCnt * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));
        for (size_t i = 0; i < kGraphCnt; ++i) {
            float v = __bfloat162float(h_gin[i]);
            for (int step = 0; step < 4; ++step) {
                float peer = __bfloat162float(__float2bfloat16(v * 0.5f + 1.0f));
                v = __bfloat162float(__float2bfloat16(v + peer));
            }
            float got = __bfloat162float(h_gout[i]);
            EXPECT_TRUE(std::fabs(got - v) < 0.05f);
        }
    }

    stop.store(true, std::memory_order_relaxed);
    poller.join();

    __atomic_store_n(&h_ctrl->error_flag, 1u, __ATOMIC_RELEASE);
    CHECK_CUDA_TEST(cudaMemcpyAsync(d_gbuf, h_gin.data(), kGraphCnt * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
    CHECK_CUDA_TEST(cudaGraphLaunch(ge, st));
    CHECK_CUDA_TEST(cudaMemcpyAsync(h_gout.data(), d_gbuf, kGraphCnt * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_TEST(cudaStreamSynchronize(st));
    for (size_t i = 0; i < kGraphCnt; ++i) {
        EXPECT_TRUE(__bfloat162float(h_gout[i]) == __bfloat162float(h_gin[i]));
    }

    CHECK_CUDA_TEST(cudaGraphExecDestroy(ge));
    CHECK_CUDA_TEST(cudaGraphDestroy(g));
    CHECK_CUDA_TEST(cudaFree(d_gbuf));
    CHECK_CUDA_TEST(cudaStreamDestroy(st));
    CHECK_CUDA_TEST(cudaFreeHost(h_ctrl));
    CHECK_CUDA_TEST(cudaFreeHost(h_recv));
    CHECK_CUDA_TEST(cudaFreeHost(h_send));
}

static void test_fp8_local_swa_tc_attention_and_splitk_dflash2_attn() {
    const int n_heads = 24;
    const int n_kv_heads = 8;
    const int head_dim = 128;
    const int rel_extent = 128;
    const int window_size = 1024;
    const int cache_cap = 1280;
    const int max_slots = 8;
    const int B = 8;
    const int L = 8;

    cudaStream_t st = nullptr;
    CHECK_CUDA_TEST(cudaStreamCreate(&st));

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    const size_t kv_elems = static_cast<size_t>(max_slots) * cache_cap * n_kv_heads * head_dim;
    const size_t sc_elems = static_cast<size_t>(max_slots) * cache_cap * n_kv_heads;
    std::vector<__nv_bfloat16> h_k_bf16(kv_elems), h_v_bf16(kv_elems);
    std::vector<uint8_t> h_k_fp8(kv_elems), h_v_fp8(kv_elems);
    std::vector<float> h_k_sc(sc_elems), h_v_sc(sc_elems);

    for (size_t idx = 0; idx < sc_elems; ++idx) {
        float km = 0.0f, vm = 0.0f;
        float kb[128], vb[128];
        for (int d = 0; d < head_dim; ++d) {
            kb[d] = dist(rng);
            vb[d] = dist(rng);
            h_k_bf16[idx * head_dim + d] = __float2bfloat16(kb[d]);
            h_v_bf16[idx * head_dim + d] = __float2bfloat16(vb[d]);
            km = std::max(km, std::fabs(kb[d]));
            vm = std::max(vm, std::fabs(vb[d]));
        }
        float ks = (km > 0.0f) ? (km / 448.0f) : 1.0f;
        float vs = (vm > 0.0f) ? (vm / 448.0f) : 1.0f;
        h_k_sc[idx] = ks;
        h_v_sc[idx] = vs;
        for (int d = 0; d < head_dim; ++d) {
            h_k_fp8[idx * head_dim + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(kb[d] / ks, __NV_SATFINITE, __NV_E4M3));
            h_v_fp8[idx * head_dim + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vb[d] / vs, __NV_SATFINITE, __NV_E4M3));
        }
    }

    const int T = B * L;
    std::vector<__nv_bfloat16> h_q(static_cast<size_t>(T) * n_heads * head_dim);
    std::vector<__nv_bfloat16> h_rel(static_cast<size_t>(T) * n_heads * rel_extent);
    std::vector<__nv_bfloat16> h_gate(static_cast<size_t>(T) * n_heads * head_dim);
    std::vector<__nv_bfloat16> h_sinks(static_cast<size_t>(T) * n_heads);
    for (auto& v : h_q) v = __float2bfloat16(dist(rng));
    for (auto& v : h_rel) v = __float2bfloat16(dist(rng) * 0.25f);
    for (auto& v : h_gate) v = __float2bfloat16(dist(rng));
    for (auto& v : h_sinks) v = __float2bfloat16(dist(rng) * 0.5f);

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_rel = nullptr, *d_gate = nullptr, *d_sinks = nullptr;
    __nv_bfloat16 *d_out_ref = nullptr, *d_out_fp8 = nullptr;
    uint8_t *d_k_fp8 = nullptr, *d_v_fp8 = nullptr;
    float *d_k_sc = nullptr, *d_v_sc = nullptr, *d_split = nullptr;
    int32_t *d_slots = nullptr, *d_pos = nullptr;

    CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_k, kv_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_v, kv_elems * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_k_fp8, kv_elems * sizeof(uint8_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_v_fp8, kv_elems * sizeof(uint8_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_k_sc, sc_elems * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_v_sc, sc_elems * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_rel, h_rel.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gate, h_gate.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_sinks, h_sinks.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_fp8, h_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_split, static_cast<size_t>(T) * n_heads * 24 * 130 * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_slots, B * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_pos, B * sizeof(int32_t)));

    CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_k, h_k_bf16.data(), kv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_v, h_v_bf16.data(), kv_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_k_fp8, h_k_fp8.data(), kv_elems * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_v_fp8, h_v_fp8.data(), kv_elems * sizeof(uint8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_k_sc, h_k_sc.data(), sc_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_v_sc, h_v_sc.data(), sc_elems * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    int32_t h_single_pos = 1500;
    CHECK_CUDA_TEST(cudaMemcpy(d_pos, &h_single_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int single_t : {1, 4, 8}) {
        ink::launch_attention(
            d_q, d_k, d_v, d_rel, d_gate, d_sinks, d_out_ref, d_split,
            h_single_pos, d_pos, single_t, cache_cap, true, window_size,
            n_heads, n_kv_heads, head_dim, rel_extent, st,
            nullptr, nullptr, nullptr, nullptr, nullptr);
        ink::launch_attention(
            d_q, nullptr, nullptr, d_rel, d_gate, d_sinks, d_out_fp8, d_split,
            h_single_pos, d_pos, single_t, cache_cap, true, window_size,
            n_heads, n_kv_heads, head_dim, rel_extent, st,
            d_k_fp8, d_v_fp8, d_k_sc, d_v_sc, nullptr);
        std::vector<__nv_bfloat16> ref(static_cast<size_t>(single_t) * n_heads * head_dim);
        std::vector<__nv_bfloat16> got(ref.size());
        CHECK_CUDA_TEST(cudaMemcpyAsync(ref.data(), d_out_ref, ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(got.data(), d_out_fp8, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(__bfloat162float(ref[i]) - __bfloat162float(got[i])));
        }
        EXPECT_TRUE(max_diff < 0.06f);
    }

    int32_t h_slots[B] = {0, 1, 2, 3, 4, 5, 6, 7};
    int32_t h_positions[B] = {12, 64, 511, 1023, 1275, 1500, 2100, 3200};
    CHECK_CUDA_TEST(cudaMemcpy(d_slots, h_slots, B * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_pos, h_positions, B * sizeof(int32_t), cudaMemcpyHostToDevice));
    for (int test_l : {2, 5, 8}) {
        ink::launch_attention_batch_verify(
            d_q, d_k, d_v, d_rel, d_gate, d_sinks, d_out_ref,
            d_slots, d_pos, B, test_l, cache_cap, true, window_size,
            n_heads, n_kv_heads, head_dim, rel_extent, st,
            nullptr, nullptr, nullptr, nullptr, d_split, nullptr, 0);
        ink::launch_attention_batch_verify(
            d_q, nullptr, nullptr, d_rel, d_gate, d_sinks, d_out_fp8,
            d_slots, d_pos, B, test_l, cache_cap, true, window_size,
            n_heads, n_kv_heads, head_dim, rel_extent, st,
            d_k_fp8, d_v_fp8, d_k_sc, d_v_sc, d_split, nullptr, 0);
        std::vector<__nv_bfloat16> ref(static_cast<size_t>(B) * test_l * n_heads * head_dim);
        std::vector<__nv_bfloat16> got(ref.size());
        CHECK_CUDA_TEST(cudaMemcpyAsync(ref.data(), d_out_ref, ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(got.data(), d_out_fp8, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));
        float max_diff = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            max_diff = std::max(max_diff, std::fabs(__bfloat162float(ref[i]) - __bfloat162float(got[i])));
        }
        EXPECT_TRUE(max_diff < 0.06f);
    }

    const int df_heads = 32;
    const int df_kv_heads = 8;
    const int df_cap = 2048;
    const int df_win = 2048;
    const int df_blk = 8;
    std::vector<__nv_bfloat16> h_df_q(static_cast<size_t>(df_blk) * df_heads * head_dim);
    std::vector<__nv_bfloat16> h_df_k(static_cast<size_t>(df_blk) * df_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_df_v(static_cast<size_t>(df_blk) * df_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_df_kc(static_cast<size_t>(df_cap) * df_kv_heads * head_dim);
    std::vector<__nv_bfloat16> h_df_vc(static_cast<size_t>(df_cap) * df_kv_heads * head_dim);
    for (auto& v : h_df_q) v = __float2bfloat16(dist(rng));
    for (auto& v : h_df_k) v = __float2bfloat16(dist(rng));
    for (auto& v : h_df_v) v = __float2bfloat16(dist(rng));
    for (auto& v : h_df_kc) v = __float2bfloat16(dist(rng));
    for (auto& v : h_df_vc) v = __float2bfloat16(dist(rng));

    __nv_bfloat16 *d_df_q = nullptr, *d_df_k = nullptr, *d_df_v = nullptr, *d_df_kc = nullptr, *d_df_vc = nullptr, *d_df_out = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_df_q, h_df_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_df_k, h_df_k.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_df_v, h_df_v.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_df_kc, h_df_kc.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_df_vc, h_df_vc.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_df_out, h_df_q.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMemcpy(d_df_q, h_df_q.data(), h_df_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_df_k, h_df_k.data(), h_df_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_df_v, h_df_v.data(), h_df_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_df_kc, h_df_kc.data(), h_df_kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_df_vc, h_df_vc.data(), h_df_vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int ap : {16, 1500, 2500}) {
        CHECK_CUDA_TEST(cudaMemcpy(d_pos, &ap, sizeof(int32_t), cudaMemcpyHostToDevice));
        for (float* scratch : {(float*)nullptr, d_split}) {
        ink::launch_dflash2_block_attn(
            d_df_q, d_df_k, d_df_v, d_df_kc, d_df_vc, d_df_out,
            0, d_pos, df_blk, df_cap, df_win, df_heads, df_kv_heads, head_dim, st, scratch);
        std::vector<__nv_bfloat16> got(h_df_q.size());
        CHECK_CUDA_TEST(cudaMemcpyAsync(got.data(), d_df_out, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));

        const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
        float max_diff = 0.0f;
        for (int t = 0; t < df_blk; ++t) {
            int c_start = (ap + t + 1 > df_win) ? (ap + t + 1 - df_win) : 0;
            for (int h = 0; h < df_heads; h += 7) {
                int kv_h = h / 4;
                std::vector<float> scores;
                scores.reserve(static_cast<size_t>(ap - c_start + df_blk));
                float max_s = -1e30f;
                for (int kp = c_start; kp < ap; ++kp) {
                    int slot = kp % df_cap;
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += __bfloat162float(h_df_q[(static_cast<size_t>(t) * df_heads + h) * head_dim + d]) *
                               __bfloat162float(h_df_kc[(static_cast<size_t>(slot) * df_kv_heads + kv_h) * head_dim + d]);
                    }
                    dot *= inv_sqrt_d;
                    scores.push_back(dot);
                    max_s = std::max(max_s, dot);
                }
                for (int kk = 0; kk < df_blk; ++kk) {
                    float dot = 0.0f;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += __bfloat162float(h_df_q[(static_cast<size_t>(t) * df_heads + h) * head_dim + d]) *
                               __bfloat162float(h_df_k[(static_cast<size_t>(kk) * df_kv_heads + kv_h) * head_dim + d]);
                    }
                    dot *= inv_sqrt_d;
                    scores.push_back(dot);
                    max_s = std::max(max_s, dot);
                }
                double sum_w = 0.0;
                for (float& s : scores) {
                    s = std::exp(s - max_s);
                    sum_w += s;
                }
                for (int d = 0; d < head_dim; d += 16) {
                    double acc = 0.0;
                    size_t si = 0;
                    for (int kp = c_start; kp < ap; ++kp, ++si) {
                        int slot = kp % df_cap;
                        acc += static_cast<double>(scores[si]) *
                               __bfloat162float(h_df_vc[(static_cast<size_t>(slot) * df_kv_heads + kv_h) * head_dim + d]);
                    }
                    for (int kk = 0; kk < df_blk; ++kk, ++si) {
                        acc += static_cast<double>(scores[si]) *
                               __bfloat162float(h_df_v[(static_cast<size_t>(kk) * df_kv_heads + kv_h) * head_dim + d]);
                    }
                    float ref_v = static_cast<float>(acc / sum_w);
                    float got_v = __bfloat162float(got[(static_cast<size_t>(t) * df_heads + h) * head_dim + d]);
                    max_diff = std::max(max_diff, std::fabs(ref_v - got_v));
                }
            }
        }
        EXPECT_TRUE(max_diff < 0.02f);
        }
    }

    const int gm = 64, gn = 2304, gk = 2304;
    std::vector<__nv_bfloat16> h_gx(static_cast<size_t>(gm) * gk);
    std::vector<__nv_bfloat16> h_gw(static_cast<size_t>(gn) * gk);
    for (auto& v : h_gx) v = __float2bfloat16(dist(rng));
    for (auto& v : h_gw) v = __float2bfloat16(dist(rng));
    __nv_bfloat16 *d_gx = nullptr, *d_gw = nullptr, *d_gy_ref = nullptr, *d_gy_w4a4 = nullptr;
    uint8_t *d_gw_fp4 = nullptr, *d_gw_sc = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_gx, h_gx.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gw, h_gw.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gw_fp4, static_cast<size_t>(gn) * (gk / 2)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gw_sc, static_cast<size_t>(gn) * (gk / 16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gy_ref, static_cast<size_t>(gm) * gn * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gy_w4a4, static_cast<size_t>(gm) * gn * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMemcpy(d_gx, h_gx.data(), h_gx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_gw, h_gw.data(), h_gw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    ink::launch_quantize_bf16_to_nvfp4(d_gw, d_gw_fp4, d_gw_sc, gn, gk, st);
    ink::launch_nvfp4_w4a16_gemm(d_gx, d_gw_fp4, d_gw_sc, d_gy_ref, nullptr, gm, gn, gk, st);
    ink::launch_nvfp4_w4a4_gemm(d_gx, d_gw_fp4, d_gw_sc, d_gy_w4a4, nullptr, gm, gn, gk, st);
    std::vector<__nv_bfloat16> h_gy_ref(static_cast<size_t>(gm) * gn), h_gy_w4a4(static_cast<size_t>(gm) * gn);
    CHECK_CUDA_TEST(cudaMemcpyAsync(h_gy_ref.data(), d_gy_ref, h_gy_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_TEST(cudaMemcpyAsync(h_gy_w4a4.data(), d_gy_w4a4, h_gy_w4a4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA_TEST(cudaStreamSynchronize(st));
    double dot = 0.0, n_ref = 0.0, n_got = 0.0;
    for (size_t i = 0; i < h_gy_ref.size(); ++i) {
        double a = __bfloat162float(h_gy_ref[i]);
        double b = __bfloat162float(h_gy_w4a4[i]);
        dot += a * b;
        n_ref += a * a;
        n_got += b * b;
    }
    double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-12);
    EXPECT_TRUE(cos_sim > 0.985);
    CHECK_CUDA_TEST(cudaFree(d_gy_w4a4));
    CHECK_CUDA_TEST(cudaFree(d_gy_ref));
    CHECK_CUDA_TEST(cudaFree(d_gw_sc));
    CHECK_CUDA_TEST(cudaFree(d_gw_fp4));
    CHECK_CUDA_TEST(cudaFree(d_gw));
    CHECK_CUDA_TEST(cudaFree(d_gx));

    CHECK_CUDA_TEST(cudaFree(d_df_out));
    CHECK_CUDA_TEST(cudaFree(d_df_vc));
    CHECK_CUDA_TEST(cudaFree(d_df_kc));
    CHECK_CUDA_TEST(cudaFree(d_df_v));
    CHECK_CUDA_TEST(cudaFree(d_df_k));
    CHECK_CUDA_TEST(cudaFree(d_df_q));
    CHECK_CUDA_TEST(cudaFree(d_pos));
    CHECK_CUDA_TEST(cudaFree(d_slots));
    CHECK_CUDA_TEST(cudaFree(d_split));
    CHECK_CUDA_TEST(cudaFree(d_out_fp8));
    CHECK_CUDA_TEST(cudaFree(d_out_ref));
    CHECK_CUDA_TEST(cudaFree(d_sinks));
    CHECK_CUDA_TEST(cudaFree(d_gate));
    CHECK_CUDA_TEST(cudaFree(d_rel));
    CHECK_CUDA_TEST(cudaFree(d_v_sc));
    CHECK_CUDA_TEST(cudaFree(d_k_sc));
    CHECK_CUDA_TEST(cudaFree(d_v_fp8));
    CHECK_CUDA_TEST(cudaFree(d_k_fp8));
    CHECK_CUDA_TEST(cudaFree(d_v));
    CHECK_CUDA_TEST(cudaFree(d_k));
    CHECK_CUDA_TEST(cudaFree(d_q));
    CHECK_CUDA_TEST(cudaStreamDestroy(st));
}

static void test_spark_last2_cells_kernels() {
    cudaStream_t st = nullptr;
    CHECK_CUDA_TEST(cudaStreamCreate(&st));

    {
        const int dims[][3] = {{64, 2304, 2304}, {192, 2304, 2304}, {192, 6912, 2304}};
        for (const auto& dm : dims) {
            const int M = dm[0], N = dm[1], K = dm[2];
            std::vector<__nv_bfloat16> hx((size_t)M * K), hw((size_t)N * K);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(0.2f * sinf(0.031f * (float)(i % 4093)));
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(0.15f * cosf(0.017f * (float)(i % 8191)));
            __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dy_bf16 = nullptr;
            float* dy_fp32 = nullptr;
            uint8_t *dw_fp4 = nullptr, *dw_sc = nullptr;
            CHECK_CUDA_TEST(cudaMalloc(&dx, hx.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dw, hw.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dw_fp4, (size_t)N * (K / 2)));
            CHECK_CUDA_TEST(cudaMalloc(&dw_sc, (size_t)N * (K / 16)));
            CHECK_CUDA_TEST(cudaMalloc(&dy_bf16, (size_t)M * N * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dy_fp32, (size_t)M * N * 4));
            CHECK_CUDA_TEST(cudaMemcpyAsync(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA_TEST(cudaMemcpyAsync(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice, st));
            ink::launch_quantize_bf16_to_nvfp4(dw, dw_fp4, dw_sc, N, K, st);
            ink::launch_nvfp4_w4a4_gemm(dx, dw_fp4, dw_sc, dy_bf16, nullptr, M, N, K, st);
            ink::launch_nvfp4_w4a4_gemm(dx, dw_fp4, dw_sc, nullptr, dy_fp32, M, N, K, st);
            CHECK_CUDA_TEST(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> hy_b((size_t)M * N);
            std::vector<float> hy_f((size_t)M * N);
            CHECK_CUDA_TEST(cudaMemcpy(hy_b.data(), dy_bf16, hy_b.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA_TEST(cudaMemcpy(hy_f.data(), dy_fp32, hy_f.size() * 4, cudaMemcpyDeviceToHost));
            double dot_b = 0.0, n_ref = 0.0, n_b = 0.0, dot_f = 0.0, n_f = 0.0;
            for (int r = 0; r < M; r += 13) {
                for (int c = 0; c < N; c += 37) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += (double)__bfloat162float(hx[(size_t)r * K + k]) * (double)__bfloat162float(hw[(size_t)c * K + k]);
                    }
                    double vb = __bfloat162float(hy_b[(size_t)r * N + c]);
                    double vf = hy_f[(size_t)r * N + c];
                    dot_b += ref * vb; n_ref += ref * ref; n_b += vb * vb;
                    dot_f += ref * vf; n_f += vf * vf;
                }
            }
            double cos_b = dot_b / (std::sqrt(n_ref) * std::sqrt(n_b) + 1e-12);
            double cos_f = dot_f / (std::sqrt(n_ref) * std::sqrt(n_f) + 1e-12);
            EXPECT_TRUE(cos_b > 0.985);
            EXPECT_TRUE(cos_f > 0.985);
            CHECK_CUDA_TEST(cudaFree(dy_fp32));
            CHECK_CUDA_TEST(cudaFree(dy_bf16));
            CHECK_CUDA_TEST(cudaFree(dw_sc));
            CHECK_CUDA_TEST(cudaFree(dw_fp4));
            CHECK_CUDA_TEST(cudaFree(dw));
            CHECK_CUDA_TEST(cudaFree(dx));
        }
    }

    {
        const int Ts[2] = {64, 192};
        const int D = 2304, rank = 64;
        const float eps = 1e-6f;
        for (int T : Ts) {
            std::vector<__nv_bfloat16> hdest((size_t)T * D), hmsg((size_t)T * D);
            std::vector<__nv_bfloat16> hw_down((size_t)rank * 2 * D), hgain((size_t)D * rank), hforget((size_t)D * rank), hnw(D);
            for (size_t i = 0; i < hdest.size(); ++i) {
                hdest[i] = __float2bfloat16(0.4f * sinf(0.05f * (float)(i % 2053)));
                hmsg[i] = __float2bfloat16(0.4f * cosf(0.07f * (float)(i % 2053)));
            }
            for (size_t i = 0; i < hw_down.size(); ++i) hw_down[i] = __float2bfloat16(0.03f * sinf(0.03f * (float)(i % 1031)));
            for (size_t i = 0; i < hgain.size(); ++i) {
                hgain[i] = __float2bfloat16(0.05f * cosf(0.04f * (float)(i % 997)));
                hforget[i] = __float2bfloat16(0.05f * sinf(0.06f * (float)(i % 991)));
            }
            for (int i = 0; i < D; ++i) hnw[i] = __float2bfloat16(1.0f + 0.1f * sinf(0.02f * (float)i));

            __nv_bfloat16 *ddest = nullptr, *dmsg = nullptr, *dw_down = nullptr, *dctrl = nullptr;
            __nv_bfloat16 *dgain = nullptr, *dforget = nullptr, *dnw = nullptr, *dout = nullptr;
            CHECK_CUDA_TEST(cudaMalloc(&ddest, hdest.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dmsg, hmsg.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dw_down, hw_down.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dctrl, (size_t)T * rank * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dgain, hgain.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dforget, hforget.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dnw, hnw.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dout, hdest.size() * 2));
            CHECK_CUDA_TEST(cudaMemcpyAsync(ddest, hdest.data(), hdest.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA_TEST(cudaMemcpyAsync(dmsg, hmsg.data(), hmsg.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA_TEST(cudaMemcpyAsync(dw_down, hw_down.data(), hw_down.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA_TEST(cudaMemcpyAsync(dgain, hgain.data(), hgain.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA_TEST(cudaMemcpyAsync(dforget, hforget.data(), hforget.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA_TEST(cudaMemcpyAsync(dnw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice, st));

            ink::launch_ctrl_pair_rms_down_tc_bf16(ddest, dmsg, dw_down, dctrl, T, D, rank, eps, st);
            ink::launch_ctrl_up_blend_rmsnorm_tc_bf16(dctrl, dgain, dforget, ddest, dmsg, dnw, dout, T, D, rank, eps, st);
            CHECK_CUDA_TEST(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> hctrl((size_t)T * rank), hout((size_t)T * D);
            CHECK_CUDA_TEST(cudaMemcpy(hctrl.data(), dctrl, hctrl.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA_TEST(cudaMemcpy(hout.data(), dout, hout.size() * 2, cudaMemcpyDeviceToHost));

            float max_ctrl_err = 0.0f;
            float max_out_err = 0.0f;
            for (int r : {0, T / 2, T - 1}) {
                double ssd = 0.0, ssm = 0.0;
                for (int k = 0; k < D; ++k) {
                    double dv = __bfloat162float(hdest[(size_t)r * D + k]);
                    double mv = __bfloat162float(hmsg[(size_t)r * D + k]);
                    ssd += dv * dv; ssm += mv * mv;
                }
                float rstd_d = 1.0f / std::sqrt((float)(ssd / D) + eps);
                float rstd_m = 1.0f / std::sqrt((float)(ssm / D) + eps);
                std::vector<float> ref_ctrl(rank, 0.0f);
                for (int c = 0; c < rank; ++c) {
                    double s = 0.0;
                    for (int k = 0; k < D; ++k) {
                        s += (double)(__bfloat162float(hdest[(size_t)r * D + k]) * rstd_d) * __bfloat162float(hw_down[(size_t)c * (2 * D) + k]);
                        s += (double)(__bfloat162float(hmsg[(size_t)r * D + k]) * rstd_m) * __bfloat162float(hw_down[(size_t)c * (2 * D) + D + k]);
                    }
                    ref_ctrl[c] = (float)s;
                    max_ctrl_err = std::max(max_ctrl_err, fabsf(__bfloat162float(hctrl[(size_t)r * rank + c]) - ref_ctrl[c]));
                }
                std::vector<float> blended(D, 0.0f);
                double ssb = 0.0;
                for (int d = 0; d < D; ++d) {
                    double g = 0.0, f = 0.0;
                    for (int c = 0; c < rank; ++c) {
                        float ch = __bfloat162float(hctrl[(size_t)r * rank + c]);
                        g += ch * __bfloat162float(hgain[(size_t)d * rank + c]);
                        f += ch * __bfloat162float(hforget[(size_t)d * rank + c]);
                    }
                    float sg = tanhf((float)g);
                    float sf = tanhf((float)f);
                    float bv = __bfloat162float(hdest[(size_t)r * D + d]) * (1.0f - sf) + __bfloat162float(hmsg[(size_t)r * D + d]) * sg;
                    blended[d] = bv;
                    ssb += (double)bv * bv;
                }
                float rstd_b = 1.0f / std::sqrt((float)(ssb / D) + eps);
                for (int d = 0; d < D; ++d) {
                    float ref_o = blended[d] * rstd_b * __bfloat162float(hnw[d]);
                    max_out_err = std::max(max_out_err, fabsf(__bfloat162float(hout[(size_t)r * D + d]) - ref_o));
                }
            }
            EXPECT_TRUE(max_ctrl_err < 5e-2f);
            EXPECT_TRUE(max_out_err < 5e-2f);

            CHECK_CUDA_TEST(cudaFree(dout));
            CHECK_CUDA_TEST(cudaFree(dnw));
            CHECK_CUDA_TEST(cudaFree(dforget));
            CHECK_CUDA_TEST(cudaFree(dgain));
            CHECK_CUDA_TEST(cudaFree(dctrl));
            CHECK_CUDA_TEST(cudaFree(dw_down));
            CHECK_CUDA_TEST(cudaFree(dmsg));
            CHECK_CUDA_TEST(cudaFree(ddest));
        }
    }

    {
        const int n_heads = 32, n_kv = 8, hd = 128, blk = 8, cap = 2048, win = 2048;
        const int B_seq = 4;
        const int anchor = 512;
        std::vector<__nv_bfloat16> hq((size_t)B_seq * blk * n_heads * hd);
        std::vector<__nv_bfloat16> hk((size_t)B_seq * blk * n_kv * hd);
        std::vector<__nv_bfloat16> hv((size_t)B_seq * blk * n_kv * hd);
        std::vector<__nv_bfloat16> hkc((size_t)B_seq * cap * n_kv * hd);
        std::vector<__nv_bfloat16> hvc((size_t)B_seq * cap * n_kv * hd);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = __float2bfloat16(0.25f * sinf(0.013f * (float)(i % 4093)));
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i] = __float2bfloat16(0.25f * cosf(0.019f * (float)(i % 4093)));
            hv[i] = __float2bfloat16(0.25f * sinf(0.023f * (float)(i % 4093)));
        }
        for (size_t i = 0; i < hkc.size(); ++i) {
            hkc[i] = __float2bfloat16(0.25f * sinf(0.011f * (float)(i % 8191)));
            hvc[i] = __float2bfloat16(0.25f * cosf(0.017f * (float)(i % 8191)));
        }
        std::vector<int32_t> hslots = {0, 1, 2, 3};
        std::vector<int32_t> hanchors = {anchor, anchor - 37, anchor + 64, 192};

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dkc = nullptr, *dvc = nullptr;
        __nv_bfloat16 *dout_ref = nullptr, *dout_fp8 = nullptr;
        uint8_t *dkc_fp8 = nullptr, *dvc_fp8 = nullptr;
        float *dkc_sc = nullptr, *dvc_sc = nullptr, *dsplit = nullptr;
        int32_t *dslots = nullptr, *danchors = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&dq, hq.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dk, hk.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dv, hv.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dkc, hkc.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dvc, hvc.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dkc_fp8, hkc.size()));
        CHECK_CUDA_TEST(cudaMalloc(&dvc_fp8, hvc.size()));
        CHECK_CUDA_TEST(cudaMalloc(&dkc_sc, (size_t)B_seq * cap * n_kv * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dvc_sc, (size_t)B_seq * cap * n_kv * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dout_ref, hq.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dout_fp8, hq.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dsplit, (size_t)B_seq * blk * n_heads * 8 * 130 * 4));
        CHECK_CUDA_TEST(cudaMalloc(&dslots, B_seq * 4));
        CHECK_CUDA_TEST(cudaMalloc(&danchors, B_seq * 4));
        CHECK_CUDA_TEST(cudaMemcpyAsync(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(dkc, hkc.data(), hkc.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(dvc, hvc.data(), hvc.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(dslots, hslots.data(), B_seq * 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(danchors, hanchors.data(), B_seq * 4, cudaMemcpyHostToDevice, st));

        ink::launch_quantize_bf16_to_fp8_rowwise(dkc, dkc_fp8, dkc_sc, B_seq * cap * n_kv, hd, st);
        ink::launch_quantize_bf16_to_fp8_rowwise(dvc, dvc_fp8, dvc_sc, B_seq * cap * n_kv, hd, st);

        ink::launch_dflash2_block_attn(
            dq, dk, dv, dkc, dvc, dout_ref, anchor, nullptr, blk, cap, win, n_heads, n_kv, hd, st, dsplit);
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> href_1((size_t)blk * n_heads * hd), hgot_1((size_t)blk * n_heads * hd);
        CHECK_CUDA_TEST(cudaMemcpy(href_1.data(), dout_ref, href_1.size() * 2, cudaMemcpyDeviceToHost));
        double nr1 = 0.0;
        for (size_t i = 0; i < href_1.size(); ++i) {
            double a = __bfloat162float(href_1[i]);
            nr1 += a * a;
        }
        if (test_device_has_fp8_tc()) {
            ink::launch_dflash2_block_attn_fp8_tc(
                dq, dk, dv, dkc_fp8, dvc_fp8, dkc_sc, dvc_sc, dout_fp8,
                anchor, nullptr, nullptr, blk, 1, cap, win, n_heads, n_kv, hd, dsplit, st);
            CHECK_CUDA_TEST(cudaStreamSynchronize(st));
            CHECK_CUDA_TEST(cudaMemcpy(hgot_1.data(), dout_fp8, hgot_1.size() * 2, cudaMemcpyDeviceToHost));
            double dot1 = 0.0, ng1 = 0.0;
            for (size_t i = 0; i < href_1.size(); ++i) {
                double a = __bfloat162float(href_1[i]), b = __bfloat162float(hgot_1[i]);
                dot1 += a * b; ng1 += b * b;
            }
            EXPECT_TRUE(dot1 / (std::sqrt(nr1) * std::sqrt(ng1) + 1e-12) > 0.995);
        }

        ink::launch_dflash2_block_attn_bf16_tc(
            dq, dk, dv, dkc, dvc, dout_fp8,
            anchor, nullptr, nullptr, blk, 1, cap, win, n_heads, n_kv, hd, dsplit, st);
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));
        CHECK_CUDA_TEST(cudaMemcpy(hgot_1.data(), dout_fp8, hgot_1.size() * 2, cudaMemcpyDeviceToHost));
        double dot1_bf = 0.0, ng1_bf = 0.0;
        for (size_t i = 0; i < href_1.size(); ++i) {
            double a = __bfloat162float(href_1[i]), b = __bfloat162float(hgot_1[i]);
            dot1_bf += a * b; ng1_bf += b * b;
        }
        EXPECT_TRUE(dot1_bf / (std::sqrt(nr1) * std::sqrt(ng1_bf) + 1e-12) > 0.9999);

        for (int b = 0; b < B_seq; ++b) {
            ink::launch_dflash2_block_attn(
                dq + (size_t)b * blk * n_heads * hd,
                dk + (size_t)b * blk * n_kv * hd,
                dv + (size_t)b * blk * n_kv * hd,
                dkc + (size_t)hslots[b] * cap * n_kv * hd,
                dvc + (size_t)hslots[b] * cap * n_kv * hd,
                dout_ref + (size_t)b * blk * n_heads * hd,
                hanchors[b], nullptr, blk, cap, win, n_heads, n_kv, hd, st, dsplit);
        }
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> href_b(hq.size()), hgot_b(hq.size());
        CHECK_CUDA_TEST(cudaMemcpy(href_b.data(), dout_ref, href_b.size() * 2, cudaMemcpyDeviceToHost));
        double nrb = 0.0;
        for (size_t i = 0; i < href_b.size(); ++i) {
            double a = __bfloat162float(href_b[i]);
            nrb += a * a;
        }
        if (test_device_has_fp8_tc()) {
            ink::launch_dflash2_block_attn_fp8_tc(
                dq, dk, dv, dkc_fp8, dvc_fp8, dkc_sc, dvc_sc, dout_fp8,
                0, dslots, danchors, blk, B_seq, cap, win, n_heads, n_kv, hd, dsplit, st);
            CHECK_CUDA_TEST(cudaStreamSynchronize(st));
            CHECK_CUDA_TEST(cudaMemcpy(hgot_b.data(), dout_fp8, hgot_b.size() * 2, cudaMemcpyDeviceToHost));
            double dotb = 0.0, ngb = 0.0;
            for (size_t i = 0; i < href_b.size(); ++i) {
                double a = __bfloat162float(href_b[i]), b = __bfloat162float(hgot_b[i]);
                dotb += a * b; ngb += b * b;
            }
            EXPECT_TRUE(dotb / (std::sqrt(nrb) * std::sqrt(ngb) + 1e-12) > 0.995);
        }

        ink::launch_dflash2_block_attn_bf16_tc(
            dq, dk, dv, dkc, dvc, dout_fp8,
            0, dslots, danchors, blk, B_seq, cap, win, n_heads, n_kv, hd, dsplit, st);
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));
        CHECK_CUDA_TEST(cudaMemcpy(hgot_b.data(), dout_fp8, hgot_b.size() * 2, cudaMemcpyDeviceToHost));
        double dotb_bf = 0.0, ngb_bf = 0.0;
        for (size_t i = 0; i < href_b.size(); ++i) {
            double a = __bfloat162float(href_b[i]), b = __bfloat162float(hgot_b[i]);
            dotb_bf += a * b; ngb_bf += b * b;
        }
        EXPECT_TRUE(dotb_bf / (std::sqrt(nrb) * std::sqrt(ngb_bf) + 1e-12) > 0.9999);

        CHECK_CUDA_TEST(cudaFree(danchors));
        CHECK_CUDA_TEST(cudaFree(dslots));
        CHECK_CUDA_TEST(cudaFree(dsplit));
        CHECK_CUDA_TEST(cudaFree(dout_fp8));
        CHECK_CUDA_TEST(cudaFree(dout_ref));
        CHECK_CUDA_TEST(cudaFree(dvc_sc));
        CHECK_CUDA_TEST(cudaFree(dkc_sc));
        CHECK_CUDA_TEST(cudaFree(dvc_fp8));
        CHECK_CUDA_TEST(cudaFree(dkc_fp8));
        CHECK_CUDA_TEST(cudaFree(dvc));
        CHECK_CUDA_TEST(cudaFree(dkc));
        CHECK_CUDA_TEST(cudaFree(dv));
        CHECK_CUDA_TEST(cudaFree(dk));
        CHECK_CUDA_TEST(cudaFree(dq));
    }

    CHECK_CUDA_TEST(cudaStreamDestroy(st));
}

static void test_sampled_verify_extract_sparse_dry_fp32_bf16_tp2() {
    const int T = 4;
    const int num_draft = T - 1;
    const int V = 16384;
    const int V0 = V / 2;
    const int V1 = V - V0;
    const float softcap = 30.0f;

    ink::DryRepetitionTracker tr;
    tr.multiplier = 4.5f;
    tr.base = 1.75f;
    tr.allowed_length = 3;
    tr.penalty_last_n = 1024;
    std::vector<int32_t> hist = {10, 20, 9000, 40, 10, 20, 9000, 40, 10, 20};
    for (int32_t tok : hist) tr.on_token(tok);
    EXPECT_TRUE(tr.is_armed());

    int32_t drafts[3] = {9000, 40, 10};
    std::vector<int32_t> h_dry_off(T + 1, 0);
    std::vector<ink::SparseDryEntry> h_dry_ent;
    EXPECT_TRUE(ink::pack_sparse_dry_block(&tr, drafts, num_draft, 0, h_dry_off.data(), h_dry_ent));
    EXPECT_TRUE(!h_dry_ent.empty());

    std::vector<float> h_logits((size_t)T * (size_t)V, -5.0f);
    std::vector<__nv_bfloat16> h_logits_bf16((size_t)T * (size_t)V);
    for (int m = 0; m < T; ++m) {
        float* row = h_logits.data() + (size_t)m * (size_t)V;
        for (int i = 0; i < V; ++i) {
            row[i] = -6.0f + 0.25f * std::sin(0.017f * (float)(i + m * 31));
        }
        row[9000] = 28.0f;
        row[40] = 26.0f;
        row[10] = 25.0f;
        row[777] = 30.0f;
        row[12000] = 40.0f;
        for (int i = 0; i < V; ++i) {
            h_logits_bf16[(size_t)m * (size_t)V + (size_t)i] = __float2bfloat16(row[i]);
            row[i] = __bfloat162float(h_logits_bf16[(size_t)m * (size_t)V + (size_t)i]);
        }
    }

    float* d_logits = nullptr;
    __nv_bfloat16* d_logits_bf16 = nullptr;
    float* d_s0 = nullptr;
    float* d_s1 = nullptr;
    ink::SampledRowSummary* d_sums = nullptr;
    ink::SampledCand* d_cands = nullptr;
    ink::SparseDryEntry* d_dry_ent = nullptr;
    int32_t* d_dry_off = nullptr;

    CHECK_CUDA_TEST(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_logits_bf16, h_logits_bf16.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_s0, (size_t)T * (size_t)V0 * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_s1, (size_t)T * (size_t)V1 * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_sums, 16 * sizeof(ink::SampledRowSummary)));
    CHECK_CUDA_TEST(cudaMalloc(&d_cands, 16 * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand)));
    CHECK_CUDA_TEST(cudaMalloc(&d_dry_ent, h_dry_ent.size() * sizeof(ink::SparseDryEntry)));
    CHECK_CUDA_TEST(cudaMalloc(&d_dry_off, h_dry_off.size() * sizeof(int32_t)));

    CHECK_CUDA_TEST(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_logits_bf16, h_logits_bf16.data(), h_logits_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_dry_ent, h_dry_ent.data(), h_dry_ent.size() * sizeof(ink::SparseDryEntry), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_dry_off, h_dry_off.data(), h_dry_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    std::vector<float> s0((size_t)T * (size_t)V0), s1((size_t)T * (size_t)V1);
    for (int m = 0; m < T; ++m) {
        std::memcpy(s0.data() + (size_t)m * (size_t)V0, h_logits.data() + (size_t)m * (size_t)V, (size_t)V0 * sizeof(float));
        std::memcpy(s1.data() + (size_t)m * (size_t)V1, h_logits.data() + (size_t)m * (size_t)V + V0, (size_t)V1 * sizeof(float));
    }
    CHECK_CUDA_TEST(cudaMemcpy(d_s0, s0.data(), s0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_s1, s1.data(), s1.size() * sizeof(float), cudaMemcpyHostToDevice));

    const float test_temps[2] = {0.0f, 0.8f};
    for (float temp : test_temps) {
        const float top_p = 0.95f;
        ink::SampledVerifyExtractArgs args{};
        ink::fill_verify_row_args(args, 0, num_draft, drafts, temp, top_p, nullptr);

        ink::launch_sampled_verify_extract(
            d_logits, d_sums, d_cands, T, 0, V, 0, V, softcap, args, 0, d_dry_ent, d_dry_off);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<ink::SampledRowSummary> h_sums(T);
        std::vector<ink::SampledCand> h_cands((size_t)T * ink::kSampledVerifyMaxCand);
        CHECK_CUDA_TEST(cudaMemcpy(h_sums.data(), d_sums, T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(h_cands.data(), d_cands, h_cands.size() * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));

        ink::launch_sampled_verify_extract_bf16(
            d_logits_bf16, d_sums, d_cands, T, 0, V, 0, V, softcap, args, 0, d_dry_ent, d_dry_off);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<ink::SampledRowSummary> h_sums_bf16(T);
        std::vector<ink::SampledCand> h_cands_bf16((size_t)T * ink::kSampledVerifyMaxCand);
        CHECK_CUDA_TEST(cudaMemcpy(h_sums_bf16.data(), d_sums, T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(h_cands_bf16.data(), d_cands, h_cands_bf16.size() * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));

        std::vector<ink::SampledRowSummary> tp_sums(2 * T);
        std::vector<ink::SampledCand> tp_cands((size_t)2 * (size_t)T * ink::kSampledVerifyMaxCand);
        ink::launch_sampled_verify_extract(d_s0, d_sums, d_cands, T, 0, V0, 0, V, softcap, args, 0, d_dry_ent, d_dry_off);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        CHECK_CUDA_TEST(cudaMemcpy(tp_sums.data(), d_sums, T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(tp_cands.data(), d_cands, (size_t)T * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));
        ink::launch_sampled_verify_extract(d_s1, d_sums, d_cands, T, 0, V1, V0, V, softcap, args, 0, d_dry_ent, d_dry_off);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        CHECK_CUDA_TEST(cudaMemcpy(tp_sums.data() + T, d_sums, T * sizeof(ink::SampledRowSummary), cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(tp_cands.data() + (size_t)T * ink::kSampledVerifyMaxCand, d_cands, (size_t)T * ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand), cudaMemcpyDeviceToHost));

        for (int m = 0; m < T; ++m) {
            std::vector<std::pair<int32_t, float>> dry_pens;
            tr.compute_penalties(drafts, m, dry_pens, true);
            auto cpu_dist = ink::build_filtered_distribution(
                h_logits.data() + (size_t)m * (size_t)V, V, temp, top_p, softcap, -1, 0.0f, 0, 0.0f, &dry_pens);
            const ink::SampledCand* rc_f32[1] = {h_cands.data() + (size_t)m * ink::kSampledVerifyMaxCand};
            const ink::SampledCand* rc_bf16[1] = {h_cands_bf16.data() + (size_t)m * ink::kSampledVerifyMaxCand};
            std::vector<std::pair<double, int32_t>> gpu_f32, gpu_bf16;
            EXPECT_TRUE(ink::build_filtered_distribution_from_shards(&h_sums[m], rc_f32, 1, V, temp, top_p, gpu_f32));
            EXPECT_TRUE(ink::build_filtered_distribution_from_shards(&h_sums_bf16[m], rc_bf16, 1, V, temp, top_p, gpu_bf16));
            EXPECT_TRUE((int)gpu_f32.size() == (int)cpu_dist.size());
            EXPECT_TRUE((int)gpu_bf16.size() == (int)cpu_dist.size());
            for (size_t k = 0; k < cpu_dist.size(); ++k) {
                EXPECT_TRUE(gpu_f32[k].second == cpu_dist[k].second);
                EXPECT_TRUE(std::fabs(gpu_f32[k].first - cpu_dist[k].first) < 1e-4);
                EXPECT_TRUE(gpu_bf16[k].second == cpu_dist[k].second);
                EXPECT_TRUE(std::fabs(gpu_bf16[k].first - cpu_dist[k].first) < 1e-4);
            }
        }
        for (uint32_t seed = 1; seed <= 8; ++seed) {
            std::mt19937 r_cpu(seed), r_gpu(seed), r_tp2(seed);
            auto cpu_sr = ink::speculative_verify_sequence(
                h_logits.data(), num_draft, V, drafts, temp, top_p, r_cpu, softcap, nullptr, nullptr, 0, 0.0f, &tr);
            ink::SpecVerifyResult gpu_sr{}, tp2_sr{};
            EXPECT_TRUE(ink::speculative_verify_from_shards(
                h_sums.data(), h_cands.data(), 1, T, 0, num_draft, V, drafts, temp, top_p, r_gpu, gpu_sr));
            EXPECT_TRUE(ink::speculative_verify_from_shards(
                tp_sums.data(), tp_cands.data(), 2, T, 0, num_draft, V, drafts, temp, top_p, r_tp2, tp2_sr));
            EXPECT_TRUE(gpu_sr.accepted == cpu_sr.accepted);
            EXPECT_TRUE(gpu_sr.next_token == cpu_sr.next_token);
            EXPECT_TRUE(tp2_sr.accepted == cpu_sr.accepted);
            EXPECT_TRUE(tp2_sr.next_token == cpu_sr.next_token);
        }
    }

    CHECK_CUDA_TEST(cudaFree(d_dry_off));
    CHECK_CUDA_TEST(cudaFree(d_dry_ent));
    CHECK_CUDA_TEST(cudaFree(d_cands));
    CHECK_CUDA_TEST(cudaFree(d_sums));
    CHECK_CUDA_TEST(cudaFree(d_s1));
    CHECK_CUDA_TEST(cudaFree(d_s0));
    CHECK_CUDA_TEST(cudaFree(d_logits_bf16));
    CHECK_CUDA_TEST(cudaFree(d_logits));
}

static void test_batched_fp8_attn_overlay_and_nvfp4_grid_parity() {
    cudaStream_t st = nullptr;
    CHECK_CUDA_TEST(cudaStreamCreate(&st));

    const int n_heads = 12, n_kv_heads = 4, head_dim = 128, rel_extent = 1024;
    const int cache_cap = 1032, window_size = 1024;
    const int batch_cases[2] = {8, 24};
    for (int B : batch_cases) {
        const int L = 8;
        const int T = B * L;
        std::vector<int32_t> h_slots(B), h_pos(B);
        for (int b = 0; b < B; ++b) {
            h_slots[b] = b;
            h_pos[b] = 1100 + (b % 7) * 19;
        }
        size_t kv_elems = (size_t)B * cache_cap * n_kv_heads * head_dim;
        size_t sc_elems = (size_t)B * cache_cap * n_kv_heads;
        std::vector<__nv_bfloat16> h_q((size_t)T * n_heads * head_dim);
        std::vector<__nv_bfloat16> h_k(kv_elems), h_v(kv_elems);
        std::vector<uint8_t> h_k_fp8(kv_elems), h_v_fp8(kv_elems);
        std::vector<float> h_k_sc(sc_elems), h_v_sc(sc_elems);
        std::vector<__nv_bfloat16> h_rel((size_t)T * n_heads * rel_extent);
        std::vector<__nv_bfloat16> h_gate((size_t)T * n_heads * head_dim);
        std::vector<__nv_bfloat16> h_sinks((size_t)T * n_heads);

        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2bfloat16(0.25f * sinf(0.013f * (float)(i % 4093)));
        for (size_t i = 0; i < h_rel.size(); ++i) h_rel[i] = __float2bfloat16(0.08f * cosf(0.019f * (float)(i % 2039)));
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = __float2bfloat16(0.5f + 0.3f * sinf(0.011f * (float)(i % 1021)));
        for (size_t i = 0; i < h_sinks.size(); ++i) h_sinks[i] = __float2bfloat16(-1.5f + 0.1f * (float)(i % 7));
        for (size_t p = 0; p < sc_elems; ++p) {
            float ka = 0.0f, va = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float kv = 0.35f * sinf(0.029f * (float)((p * 17 + d) % 3001));
                float vv = 0.25f + 0.24f * cosf(0.023f * (float)((p * 19 + d) % 3011));
                h_k[p * head_dim + d] = __float2bfloat16(kv);
                h_v[p * head_dim + d] = __float2bfloat16(vv);
                ka = fmaxf(ka, fabsf(kv));
                va = fmaxf(va, fabsf(vv));
            }
            float ks = (ka > 0.0f) ? (ka / 448.0f) : 1.0f;
            float vs = (va > 0.0f) ? (va / 448.0f) : 1.0f;
            h_k_sc[p] = ks;
            h_v_sc[p] = vs;
            for (int d = 0; d < head_dim; ++d) {
                float kv = __bfloat162float(h_k[p * head_dim + d]);
                float vv = __bfloat162float(h_v[p * head_dim + d]);
                h_k_fp8[p * head_dim + d] = __nv_cvt_float_to_fp8(kv / ks, __NV_SATFINITE, __NV_E4M3);
                h_v_fp8[p * head_dim + d] = __nv_cvt_float_to_fp8(vv / vs, __NV_SATFINITE, __NV_E4M3);
            }
        }

        __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_rel = nullptr, *d_gate = nullptr, *d_sinks = nullptr;
        __nv_bfloat16 *d_out_ref = nullptr, *d_out_fp8 = nullptr;
        uint8_t *d_k_fp8 = nullptr, *d_v_fp8 = nullptr;
        float *d_k_sc = nullptr, *d_v_sc = nullptr, *d_split = nullptr;
        int32_t *d_slots = nullptr, *d_pos = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_k, h_k.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_v, h_v.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_k_fp8, h_k_fp8.size()));
        CHECK_CUDA_TEST(cudaMalloc(&d_v_fp8, h_v_fp8.size()));
        CHECK_CUDA_TEST(cudaMalloc(&d_k_sc, h_k_sc.size() * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_v_sc, h_v_sc.size() * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_rel, h_rel.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_gate, h_gate.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_sinks, h_sinks.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_fp8, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_split, (size_t)T * n_heads * 12 * 130 * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_slots, B * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_pos, B * sizeof(int32_t)));

        CHECK_CUDA_TEST(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_k_fp8, h_k_fp8.data(), h_k_fp8.size(), cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_v_fp8, h_v_fp8.data(), h_v_fp8.size(), cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_k_sc, h_k_sc.data(), h_k_sc.size() * 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_v_sc, h_v_sc.data(), h_v_sc.size() * 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_rel, h_rel.data(), h_rel.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_sinks, h_sinks.data(), h_sinks.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_slots, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_pos, h_pos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice, st));

        ink::launch_attention_batch_verify(
            d_q, d_k, d_v, d_rel, d_gate, d_sinks, d_out_ref, d_slots, d_pos,
            B, L, cache_cap, true, window_size, n_heads, n_kv_heads, head_dim, rel_extent, st,
            nullptr, nullptr, nullptr, nullptr, d_split, nullptr, 0);
        ink::launch_attention_batch_verify(
            d_q, d_k, d_v, d_rel, d_gate, d_sinks, d_out_fp8, d_slots, d_pos,
            B, L, cache_cap, true, window_size, n_heads, n_kv_heads, head_dim, rel_extent, st,
            d_k_fp8, d_v_fp8, d_k_sc, d_v_sc, d_split, nullptr, 0);
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));

        std::vector<__nv_bfloat16> h_ref(h_q.size()), h_got(h_q.size());
        CHECK_CUDA_TEST(cudaMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(h_got.data(), d_out_fp8, h_got.size() * 2, cudaMemcpyDeviceToHost));
        double dot = 0.0, nr = 0.0, ng = 0.0;
        float max_diff = 0.0f;
        for (size_t i = 0; i < h_ref.size(); ++i) {
            float a = __bfloat162float(h_ref[i]);
            float b = __bfloat162float(h_got[i]);
            dot += (double)a * b;
            nr += (double)a * a;
            ng += (double)b * b;
            max_diff = fmaxf(max_diff, fabsf(a - b));
        }
        double cos_sim = dot / (std::sqrt(nr) * std::sqrt(ng) + 1e-12);
        EXPECT_TRUE(cos_sim > 0.998);
        EXPECT_TRUE(max_diff < 0.03f);

        CHECK_CUDA_TEST(cudaFree(d_pos));
        CHECK_CUDA_TEST(cudaFree(d_slots));
        CHECK_CUDA_TEST(cudaFree(d_split));
        CHECK_CUDA_TEST(cudaFree(d_out_fp8));
        CHECK_CUDA_TEST(cudaFree(d_out_ref));
        CHECK_CUDA_TEST(cudaFree(d_sinks));
        CHECK_CUDA_TEST(cudaFree(d_gate));
        CHECK_CUDA_TEST(cudaFree(d_rel));
        CHECK_CUDA_TEST(cudaFree(d_v_sc));
        CHECK_CUDA_TEST(cudaFree(d_k_sc));
        CHECK_CUDA_TEST(cudaFree(d_v_fp8));
        CHECK_CUDA_TEST(cudaFree(d_k_fp8));
        CHECK_CUDA_TEST(cudaFree(d_v));
        CHECK_CUDA_TEST(cudaFree(d_k));
        CHECK_CUDA_TEST(cudaFree(d_q));
    }

    {
        const int dims[][3] = {{64, 512, 2304}, {64, 10240, 2304}, {192, 512, 2304}, {192, 1024, 2304}, {192, 2304, 1536}, {192, 3852, 2304}};
        for (const auto& dm : dims) {
            const int M = dm[0], N = dm[1], K = dm[2];
            std::vector<__nv_bfloat16> hx((size_t)M * K), hw((size_t)N * K);
            for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(0.2f * sinf(0.031f * (float)(i % 4093)));
            for (size_t i = 0; i < hw.size(); ++i) hw[i] = __float2bfloat16(0.15f * cosf(0.017f * (float)(i % 8191)));
            __nv_bfloat16 *dx = nullptr, *dw = nullptr, *dy_bf16 = nullptr;
            uint8_t *dw_fp4 = nullptr, *dw_sc = nullptr;
            CHECK_CUDA_TEST(cudaMalloc(&dx, hx.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dw, hw.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&dw_fp4, (size_t)N * (K / 2)));
            CHECK_CUDA_TEST(cudaMalloc(&dw_sc, (size_t)N * (K / 16)));
            CHECK_CUDA_TEST(cudaMalloc(&dy_bf16, (size_t)M * N * 2));
            CHECK_CUDA_TEST(cudaMemcpyAsync(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice, st));
            CHECK_CUDA_TEST(cudaMemcpyAsync(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice, st));
            ink::launch_quantize_bf16_to_nvfp4(dw, dw_fp4, dw_sc, N, K, st);
            ink::launch_nvfp4_w4a4_gemm(dx, dw_fp4, dw_sc, dy_bf16, nullptr, M, N, K, st);
            CHECK_CUDA_TEST(cudaStreamSynchronize(st));
            std::vector<__nv_bfloat16> hy((size_t)M * N);
            CHECK_CUDA_TEST(cudaMemcpy(hy.data(), dy_bf16, hy.size() * 2, cudaMemcpyDeviceToHost));
            double dot = 0.0, n_ref = 0.0, n_got = 0.0;
            for (int r = 0; r < M; r += 11) {
                for (int c = 0; c < N; c += 19) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) {
                        ref += (double)__bfloat162float(hx[(size_t)r * K + k]) * (double)__bfloat162float(hw[(size_t)c * K + k]);
                    }
                    double v = __bfloat162float(hy[(size_t)r * N + c]);
                    dot += ref * v;
                    n_ref += ref * ref;
                    n_got += v * v;
                }
            }
            double cos_sim = dot / (std::sqrt(n_ref) * std::sqrt(n_got) + 1e-12);
            EXPECT_TRUE(cos_sim > 0.985);
            CHECK_CUDA_TEST(cudaFree(dy_bf16));
            CHECK_CUDA_TEST(cudaFree(dw_sc));
            CHECK_CUDA_TEST(cudaFree(dw_fp4));
            CHECK_CUDA_TEST(cudaFree(dw));
            CHECK_CUDA_TEST(cudaFree(dx));
        }
    }

    {
        const int M = 14, V = 65536;
        std::vector<float> h_log_f((size_t)M * V);
        std::vector<__nv_bfloat16> h_log_b((size_t)M * V);
        for (int m = 0; m < M; ++m) {
            for (int v = 0; v < V; ++v) {
                float val = -3.0f + 0.0001f * (float)((v * 17 + m * 31) % 10000);
                h_log_f[(size_t)m * V + v] = val;
                h_log_b[(size_t)m * V + v] = __float2bfloat16(val);
            }
            for (int k = 0; k < 16; ++k) {
                int idx = (m * 997 + k * 2027) % V;
                float val = 10.0f + (float)k * 0.5f;
                h_log_f[(size_t)m * V + idx] = val;
                h_log_b[(size_t)m * V + idx] = __float2bfloat16(val);
            }
        }
        float *d_lf = nullptr, *d_vf = nullptr, *d_vb = nullptr;
        __nv_bfloat16* d_lb = nullptr;
        int32_t *d_if = nullptr, *d_ib = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_lf, h_log_f.size() * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_lb, h_log_b.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_vf, (size_t)M * 16 * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_vb, (size_t)M * 16 * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_if, (size_t)M * 16 * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_ib, (size_t)M * 16 * 4));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_lf, h_log_f.data(), h_log_f.size() * 4, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(d_lb, h_log_b.data(), h_log_b.size() * 2, cudaMemcpyHostToDevice, st));
        ink::launch_dflash2_topk16(d_lf, d_vf, d_if, nullptr, M, V, st);
        ink::launch_dflash2_topk16_bf16(d_lb, d_vb, d_ib, nullptr, M, V, st);
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));
        std::vector<float> h_vf((size_t)M * 16), h_vb((size_t)M * 16);
        std::vector<int32_t> h_if((size_t)M * 16), h_ib((size_t)M * 16);
        CHECK_CUDA_TEST(cudaMemcpy(h_vf.data(), d_vf, h_vf.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(h_vb.data(), d_vb, h_vb.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(h_if.data(), d_if, h_if.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(h_ib.data(), d_ib, h_ib.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_if.size(); ++i) {
            EXPECT_TRUE(h_if[i] == h_ib[i]);
            EXPECT_TRUE(fabsf(h_vf[i] - h_vb[i]) < 0.1f);
        }
        CHECK_CUDA_TEST(cudaFree(d_ib));
        CHECK_CUDA_TEST(cudaFree(d_if));
        CHECK_CUDA_TEST(cudaFree(d_vb));
        CHECK_CUDA_TEST(cudaFree(d_vf));
        CHECK_CUDA_TEST(cudaFree(d_lb));
        CHECK_CUDA_TEST(cudaFree(d_lf));
    }

    {
        const int T = 64, D = 2304, R = 64;
        std::vector<__nv_bfloat16> h_d((size_t)3 * T * D), h_m((size_t)3 * T * D), h_w((size_t)3 * R * 2 * D);
        for (size_t i = 0; i < h_d.size(); ++i) h_d[i] = __float2bfloat16(0.2f * sinf(0.017f * (float)(i % 4093)));
        for (size_t i = 0; i < h_m.size(); ++i) h_m[i] = __float2bfloat16(0.2f * cosf(0.013f * (float)(i % 4091)));
        for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = __float2bfloat16(0.1f * sinf(0.011f * (float)(i % 8191)));
        __nv_bfloat16 *dd = nullptr, *dm = nullptr, *dw = nullptr, *do_ref = nullptr, *do_qkv = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&dd, h_d.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dm, h_m.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&dw, h_w.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&do_ref, (size_t)3 * T * R * 2));
        CHECK_CUDA_TEST(cudaMalloc(&do_qkv, (size_t)3 * T * R * 2));
        CHECK_CUDA_TEST(cudaMemcpyAsync(dd, h_d.data(), h_d.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(dm, h_m.data(), h_m.size() * 2, cudaMemcpyHostToDevice, st));
        CHECK_CUDA_TEST(cudaMemcpyAsync(dw, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice, st));
        for (int s = 0; s < 3; ++s) {
            ink::launch_ctrl_pair_rms_down_tc_bf16(
                dd + (size_t)s * T * D, dm + (size_t)s * T * D, dw + (size_t)s * R * 2 * D,
                do_ref + (size_t)s * T * R, T, D, R, 1e-6f, st);
        }
        ink::launch_ctrl_pair_rms_down_qkv_tc_bf16(
            dd, dd + (size_t)T * D, dd + (size_t)2 * T * D,
            dm, dm + (size_t)T * D, dm + (size_t)2 * T * D,
            dw, dw + (size_t)R * 2 * D, dw + (size_t)2 * R * 2 * D,
            do_qkv, do_qkv + (size_t)T * R, do_qkv + (size_t)2 * T * R,
            T, D, R, 1e-6f, st);
        CHECK_CUDA_TEST(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> hr((size_t)3 * T * R), hq((size_t)3 * T * R);
        CHECK_CUDA_TEST(cudaMemcpy(hr.data(), do_ref, hr.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(hq.data(), do_qkv, hq.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < hr.size(); ++i) {
            EXPECT_TRUE(fabsf(__bfloat162float(hr[i]) - __bfloat162float(hq[i])) < 1e-3f);
        }
        CHECK_CUDA_TEST(cudaFree(do_qkv));
        CHECK_CUDA_TEST(cudaFree(do_ref));
        CHECK_CUDA_TEST(cudaFree(dw));
        CHECK_CUDA_TEST(cudaFree(dm));
        CHECK_CUDA_TEST(cudaFree(dd));
    }

    CHECK_CUDA_TEST(cudaStreamDestroy(st));
}

static void test_spark_architectural_trio_inline_rel_k256_moe_and_df2_head() {
    cudaStream_t st = nullptr;
    CHECK_CUDA_TEST(cudaStreamCreate(&st));

    if (test_device_has_fp8_tc()) {
        const int n_heads = 24;
        const int n_kv_heads = 8;
        const int head_dim = 128;
        const int d_rel = 16;
        const int rel_extent = 1024;
        const int window_size = 1024;
        const int cache_cap = 1280;
        const int max_slots = 4;
        const int B = 4;
        const int L = 8;
        const int T = B * L;

        std::mt19937 rng(7331);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

        const size_t kv_elems = static_cast<size_t>(max_slots) * cache_cap * n_kv_heads * head_dim;
        const size_t sc_elems = static_cast<size_t>(max_slots) * cache_cap * n_kv_heads;
        std::vector<uint8_t> h_k_fp8(kv_elems), h_v_fp8(kv_elems);
        std::vector<float> h_k_sc(sc_elems), h_v_sc(sc_elems);
        for (size_t idx = 0; idx < sc_elems; ++idx) {
            float km = 0.0f, vm = 0.0f;
            float kb[128], vb[128];
            for (int d = 0; d < head_dim; ++d) {
                kb[d] = dist(rng);
                vb[d] = dist(rng);
                km = std::max(km, std::fabs(kb[d]));
                vm = std::max(vm, std::fabs(vb[d]));
            }
            float ks = (km > 0.0f) ? (km / 448.0f) : 1.0f;
            float vs = (vm > 0.0f) ? (vm / 448.0f) : 1.0f;
            h_k_sc[idx] = ks;
            h_v_sc[idx] = vs;
            for (int d = 0; d < head_dim; ++d) {
                h_k_fp8[idx * head_dim + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(kb[d] / ks, __NV_SATFINITE, __NV_E4M3));
                h_v_fp8[idx * head_dim + d] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(vb[d] / vs, __NV_SATFINITE, __NV_E4M3));
            }
        }

        std::vector<__nv_bfloat16> h_q(static_cast<size_t>(T) * n_heads * head_dim);
        std::vector<__nv_bfloat16> h_R(static_cast<size_t>(T) * n_heads * d_rel);
        std::vector<__nv_bfloat16> h_rel_proj(static_cast<size_t>(d_rel) * rel_extent);
        std::vector<__nv_bfloat16> h_rel_logits(static_cast<size_t>(T) * n_heads * rel_extent);
        std::vector<__nv_bfloat16> h_gate(static_cast<size_t>(T) * n_heads * head_dim);
        std::vector<__nv_bfloat16> h_sinks(static_cast<size_t>(T) * n_heads);
        for (auto& v : h_q) v = __float2bfloat16(dist(rng));
        for (auto& v : h_R) v = __float2bfloat16(dist(rng));
        for (auto& v : h_rel_proj) v = __float2bfloat16(dist(rng) * 0.5f);
        for (auto& v : h_gate) v = __float2bfloat16(dist(rng));
        for (auto& v : h_sinks) v = __float2bfloat16(dist(rng) * 0.5f);

        for (int row = 0; row < T * n_heads; ++row) {
            for (int c = 0; c < rel_extent; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    acc += __bfloat162float(h_R[static_cast<size_t>(row) * d_rel + k]) *
                           __bfloat162float(h_rel_proj[static_cast<size_t>(k) * rel_extent + c]);
                }
                h_rel_logits[static_cast<size_t>(row) * rel_extent + c] = __float2bfloat16(acc);
            }
        }

        __nv_bfloat16 *d_q = nullptr, *d_R = nullptr, *d_rp = nullptr, *d_rl = nullptr, *d_g = nullptr, *d_s = nullptr;
        __nv_bfloat16 *d_out_ref = nullptr, *d_out_inl = nullptr;
        uint8_t *d_kf = nullptr, *d_vf = nullptr;
        float *d_ks = nullptr, *d_vs = nullptr, *d_split = nullptr;
        int32_t *d_slots = nullptr, *d_pos = nullptr, *d_bt = nullptr;

        CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_R, h_R.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_rp, h_rel_proj.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_rl, h_rel_logits.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_g, h_gate.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_s, h_sinks.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_inl, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_kf, kv_elems));
        CHECK_CUDA_TEST(cudaMalloc(&d_vf, kv_elems));
        CHECK_CUDA_TEST(cudaMalloc(&d_ks, sc_elems * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_vs, sc_elems * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_split, static_cast<size_t>(T) * n_heads * 24 * 130 * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_slots, B * 4));
        CHECK_CUDA_TEST(cudaMalloc(&d_pos, B * 4));

        const int max_blocks_per_seq = 32;
        std::vector<int32_t> h_bt(max_slots * max_blocks_per_seq);
        for (int sl = 0; sl < max_slots; ++sl) {
            for (int blk = 0; blk < max_blocks_per_seq; ++blk) {
                h_bt[sl * max_blocks_per_seq + blk] = (sl * 19 + blk) % (max_slots * (cache_cap / 64));
            }
        }
        CHECK_CUDA_TEST(cudaMalloc(&d_bt, h_bt.size() * 4));
        CHECK_CUDA_TEST(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_R, h_R.data(), h_R.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_rp, h_rel_proj.data(), h_rel_proj.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_rl, h_rel_logits.data(), h_rel_logits.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_g, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_s, h_sinks.data(), h_sinks.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_kf, h_k_fp8.data(), kv_elems, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_vf, h_v_fp8.data(), kv_elems, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_ks, h_k_sc.data(), sc_elems * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_vs, h_v_sc.data(), sc_elems * 4, cudaMemcpyHostToDevice));

        int32_t h_single_pos = 1450;
        CHECK_CUDA_TEST(cudaMemcpy(d_pos, &h_single_pos, 4, cudaMemcpyHostToDevice));
        for (bool is_local : {true, false}) {
            for (int single_t : {1, 5, 8}) {
                ink::launch_attention(
                    d_q, nullptr, nullptr, d_rl, d_g, d_s, d_out_ref, d_split,
                    h_single_pos, d_pos, single_t, cache_cap, is_local, window_size,
                    n_heads, n_kv_heads, head_dim, rel_extent, st,
                    d_kf, d_vf, d_ks, d_vs, is_local ? nullptr : d_bt);
                ink::launch_attention(
                    d_q, nullptr, nullptr, nullptr, d_g, d_s, d_out_inl, d_split,
                    h_single_pos, d_pos, single_t, cache_cap, is_local, window_size,
                    n_heads, n_kv_heads, head_dim, rel_extent, st,
                    d_kf, d_vf, d_ks, d_vs, is_local ? nullptr : d_bt,
                    d_R, d_rp, 0);
                CHECK_CUDA_TEST(cudaStreamSynchronize(st));
                size_t n_el = static_cast<size_t>(single_t) * n_heads * head_dim;
                std::vector<__nv_bfloat16> hr(n_el), hi(n_el);
                CHECK_CUDA_TEST(cudaMemcpy(hr.data(), d_out_ref, n_el * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA_TEST(cudaMemcpy(hi.data(), d_out_inl, n_el * 2, cudaMemcpyDeviceToHost));
                float max_err = 0.0f;
                for (size_t i = 0; i < n_el; ++i) {
                    max_err = std::max(max_err, fabsf(__bfloat162float(hr[i]) - __bfloat162float(hi[i])));
                }
                EXPECT_TRUE(max_err < 1.5e-2f);
            }
        }

        int32_t h_slots[4] = {0, 1, 2, 3};
        int32_t h_bpos[4] = {200, 1020, 1450, 1600};
        CHECK_CUDA_TEST(cudaMemcpy(d_slots, h_slots, 4 * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_pos, h_bpos, 4 * 4, cudaMemcpyHostToDevice));
        for (bool is_local : {true, false}) {
            for (int cur_l : {5, 8}) {
                ink::launch_attention_batch_verify(
                    d_q, nullptr, nullptr, d_rl, d_g, d_s, d_out_ref,
                    d_slots, d_pos, B, cur_l, cache_cap, is_local, window_size,
                    n_heads, n_kv_heads, head_dim, rel_extent, st,
                    d_kf, d_vf, d_ks, d_vs, d_split,
                    is_local ? nullptr : d_bt, is_local ? 0 : max_blocks_per_seq);
                ink::launch_attention_batch_verify(
                    d_q, nullptr, nullptr, nullptr, d_g, d_s, d_out_inl,
                    d_slots, d_pos, B, cur_l, cache_cap, is_local, window_size,
                    n_heads, n_kv_heads, head_dim, rel_extent, st,
                    d_kf, d_vf, d_ks, d_vs, d_split,
                    is_local ? nullptr : d_bt, is_local ? 0 : max_blocks_per_seq,
                    d_R, d_rp);
                CHECK_CUDA_TEST(cudaStreamSynchronize(st));
                size_t n_el = static_cast<size_t>(B) * cur_l * n_heads * head_dim;
                std::vector<__nv_bfloat16> hr(n_el), hi(n_el);
                CHECK_CUDA_TEST(cudaMemcpy(hr.data(), d_out_ref, n_el * 2, cudaMemcpyDeviceToHost));
                CHECK_CUDA_TEST(cudaMemcpy(hi.data(), d_out_inl, n_el * 2, cudaMemcpyDeviceToHost));
                float max_err = 0.0f;
                for (size_t i = 0; i < n_el; ++i) {
                    max_err = std::max(max_err, fabsf(__bfloat162float(hr[i]) - __bfloat162float(hi[i])));
                }
                EXPECT_TRUE(max_err < 1.5e-2f);
            }
        }

        CHECK_CUDA_TEST(cudaFree(d_bt));
        CHECK_CUDA_TEST(cudaFree(d_pos));
        CHECK_CUDA_TEST(cudaFree(d_slots));
        CHECK_CUDA_TEST(cudaFree(d_split));
        CHECK_CUDA_TEST(cudaFree(d_vs));
        CHECK_CUDA_TEST(cudaFree(d_ks));
        CHECK_CUDA_TEST(cudaFree(d_vf));
        CHECK_CUDA_TEST(cudaFree(d_kf));
        CHECK_CUDA_TEST(cudaFree(d_out_inl));
        CHECK_CUDA_TEST(cudaFree(d_out_ref));
        CHECK_CUDA_TEST(cudaFree(d_s));
        CHECK_CUDA_TEST(cudaFree(d_g));
        CHECK_CUDA_TEST(cudaFree(d_rl));
        CHECK_CUDA_TEST(cudaFree(d_rp));
        CHECK_CUDA_TEST(cudaFree(d_R));
        CHECK_CUDA_TEST(cudaFree(d_q));
    }

    if (test_device_is_blackwell()) {
        for (int T : {8, 64, 192}) {
            const int D = 512;
            const int inter = 384;
            const int E = 16;
            const int K = 4;
            const float gate_cap = 4.0f;
            const float up_cap = 25.0f;

            std::vector<__nv_bfloat16> h_x(static_cast<size_t>(T) * D);
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_x[i] = __float2bfloat16(0.2f * sinf(static_cast<float>(i) * 0.027f));
            }
            std::vector<int32_t> h_ids(static_cast<size_t>(T) * K);
            std::vector<float> h_wts(static_cast<size_t>(T) * K);
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    h_ids[t * K + k] = (t * 3 + k * 5) % E;
                    h_wts[t * K + k] = 0.25f;
                }
            }

            const size_t w13_n = static_cast<size_t>(E) * (2 * inter) * (D / 2);
            const size_t s13_n = static_cast<size_t>(E) * (2 * inter) * (D / 16);
            const size_t w2_n = static_cast<size_t>(E) * D * (inter / 2);
            const size_t s2_n = static_cast<size_t>(E) * D * (inter / 16);
            std::vector<uint8_t> h_w13(w13_n), h_s13(s13_n), h_w2(w2_n), h_s2(s2_n);
            for (size_t i = 0; i < w13_n; ++i) h_w13[i] = static_cast<uint8_t>(((i * 19) & 0x77) | 0x11);
            for (size_t i = 0; i < s13_n; ++i) h_s13[i] = 0x38;
            for (size_t i = 0; i < w2_n; ++i) h_w2[i] = static_cast<uint8_t>(((i * 11) & 0x77) | 0x11);
            for (size_t i = 0; i < s2_n; ++i) h_s2[i] = 0x38;
            std::vector<float> h_amax(E, 1.0f);
            float h_denom = 1.0f;

            __nv_bfloat16 *d_x = nullptr, *d_out_tc = nullptr, *d_out_ref = nullptr, *d_abf16 = nullptr;
            int32_t *d_ids = nullptr, *d_offs = nullptr, *d_stok = nullptr, *d_tiles = nullptr, *d_tcnt = nullptr;
            float *d_wts = nullptr, *d_swt = nullptr, *d_a13 = nullptr, *d_d13 = nullptr, *d_a2 = nullptr, *d_d2 = nullptr, *d_of32 = nullptr;
            uint8_t *d_w13 = nullptr, *d_s13 = nullptr, *d_w2 = nullptr, *d_s2 = nullptr;
            uint8_t *d_xf4 = nullptr, *d_xsc = nullptr, *d_af4 = nullptr, *d_asc = nullptr;

            CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&d_out_tc, h_x.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_x.size() * 2));
            CHECK_CUDA_TEST(cudaMalloc(&d_ids, h_ids.size() * 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_wts, h_wts.size() * 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_w13, w13_n));
            CHECK_CUDA_TEST(cudaMalloc(&d_s13, s13_n));
            CHECK_CUDA_TEST(cudaMalloc(&d_w2, w2_n));
            CHECK_CUDA_TEST(cudaMalloc(&d_s2, s2_n));
            CHECK_CUDA_TEST(cudaMalloc(&d_a13, E * 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_d13, 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_a2, E * 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_d2, 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_offs, (E + 1) * 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_stok, T * K * 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_swt, T * K * 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_tiles, (T * K + E) * 2 * 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_tcnt, 4));
            CHECK_CUDA_TEST(cudaMalloc(&d_xf4, static_cast<size_t>(T) * (D / 2)));
            CHECK_CUDA_TEST(cudaMalloc(&d_xsc, static_cast<size_t>(T) * (D / 16)));
            CHECK_CUDA_TEST(cudaMalloc(&d_af4, static_cast<size_t>(T) * K * (inter / 2)));
            CHECK_CUDA_TEST(cudaMalloc(&d_asc, static_cast<size_t>(T) * K * (inter / 16)));
            CHECK_CUDA_TEST(cudaMalloc(&d_abf16, static_cast<size_t>(T) * K * inter * 2));
            CHECK_CUDA_TEST(cudaMalloc(&d_of32, static_cast<size_t>(T) * D * 4));

            CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_w13, h_w13.data(), w13_n, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_s13, h_s13.data(), s13_n, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_w2, h_w2.data(), w2_n, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_s2, h_s2.data(), s2_n, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_a13, h_amax.data(), E * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_d13, &h_denom, 4, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_a2, h_amax.data(), E * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA_TEST(cudaMemcpy(d_d2, &h_denom, 4, cudaMemcpyHostToDevice));

            ink::launch_moe_fused_tc_nvfp4(
                d_x, d_ids, d_wts, d_w13, d_s13, d_a13, d_d13, d_w2, d_s2, d_a2, d_d2,
                d_offs, d_stok, d_swt, d_tiles, d_tcnt,
                d_xf4, d_xsc, d_af4, d_asc, d_of32, d_out_tc,
                T, D, inter, E, K, gate_cap, up_cap, st);
            ink::launch_moe_worklist_nvfp4(
                d_x, d_ids, d_wts, d_w13, d_s13, d_a13, d_d13, d_w2, d_s2, d_a2, d_d2,
                d_offs, d_stok, d_swt, d_tiles, d_tcnt,
                d_abf16, d_of32, d_out_ref,
                T, D, inter, E, K, gate_cap, up_cap, st);
            CHECK_CUDA_TEST(cudaStreamSynchronize(st));

            std::vector<__nv_bfloat16> h_tc(h_x.size()), h_ref(h_x.size());
            CHECK_CUDA_TEST(cudaMemcpy(h_tc.data(), d_out_tc, h_x.size() * 2, cudaMemcpyDeviceToHost));
            CHECK_CUDA_TEST(cudaMemcpy(h_ref.data(), d_out_ref, h_x.size() * 2, cudaMemcpyDeviceToHost));

            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < h_x.size(); ++i) {
                float a = __bfloat162float(h_tc[i]);
                float b = __bfloat162float(h_ref[i]);
                EXPECT_TRUE(std::isfinite(a));
                dot += static_cast<double>(a) * static_cast<double>(b);
                na += static_cast<double>(a) * static_cast<double>(a);
                nb += static_cast<double>(b) * static_cast<double>(b);
            }
            double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
            EXPECT_TRUE(cos_sim > 0.99);

            CHECK_CUDA_TEST(cudaFree(d_of32));
            CHECK_CUDA_TEST(cudaFree(d_abf16));
            CHECK_CUDA_TEST(cudaFree(d_asc));
            CHECK_CUDA_TEST(cudaFree(d_af4));
            CHECK_CUDA_TEST(cudaFree(d_xsc));
            CHECK_CUDA_TEST(cudaFree(d_xf4));
            CHECK_CUDA_TEST(cudaFree(d_tcnt));
            CHECK_CUDA_TEST(cudaFree(d_tiles));
            CHECK_CUDA_TEST(cudaFree(d_swt));
            CHECK_CUDA_TEST(cudaFree(d_stok));
            CHECK_CUDA_TEST(cudaFree(d_offs));
            CHECK_CUDA_TEST(cudaFree(d_d2));
            CHECK_CUDA_TEST(cudaFree(d_a2));
            CHECK_CUDA_TEST(cudaFree(d_d13));
            CHECK_CUDA_TEST(cudaFree(d_a13));
            CHECK_CUDA_TEST(cudaFree(d_s2));
            CHECK_CUDA_TEST(cudaFree(d_w2));
            CHECK_CUDA_TEST(cudaFree(d_s13));
            CHECK_CUDA_TEST(cudaFree(d_w13));
            CHECK_CUDA_TEST(cudaFree(d_wts));
            CHECK_CUDA_TEST(cudaFree(d_ids));
            CHECK_CUDA_TEST(cudaFree(d_out_ref));
            CHECK_CUDA_TEST(cudaFree(d_out_tc));
            CHECK_CUDA_TEST(cudaFree(d_x));
        }
    }

    CHECK_CUDA_TEST(cudaStreamDestroy(st));
}

// H2 (E1 cross-review): a zero weight code against a huge finite BF16 activation (2^126) must give
// exactly 0 * x == 0. The old biased (q + 8) * x - 8 * x fold overflowed to inf there.
static void test_q3_q2_huge_finite_bf16_zero_code_no_overflow() {
    const int D = 64, inter = 64;
    const float gate_cap = 4.0f, up_cap = 25.0f;
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> xdist(-0.6f, 0.6f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.08f);
    std::uniform_real_distribution<float> mdist(-0.25f, 0.05f);

    std::vector<__nv_bfloat16> h_x(D);
    for (auto& v : h_x) v = __float2bfloat16(xdist(rng));
    h_x[0] = __float2bfloat16(std::ldexp(1.0f, 126)); // finite BF16, exact
    std::vector<uint16_t> h_x_u16(D);
    std::memcpy(h_x_u16.data(), h_x.data(), D * sizeof(uint16_t));

    // Random codes everywhere except column 0 of every w13 row (code 0). w13 min = 0 so the exact
    // reference stays finite; w2 is fully random.
    std::vector<uint8_t> w13_lo((size_t)(2 * inter) * (D / 4)), w13_hi((size_t)(2 * inter) * (D / 8));
    std::vector<__half> w13_sc((size_t)(2 * inter) * (D / 64)), w13_mn((size_t)(2 * inter) * (D / 64));
    std::vector<uint8_t> w2_lo((size_t)D * (inter / 4)), w2_hi((size_t)D * (inter / 8));
    std::vector<__half> w2_sc((size_t)D * (inter / 64)), w2_mn((size_t)D * (inter / 64));
    for (auto& b : w13_lo) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w13_hi) b = (uint8_t)(rng() & 0xFF);
    for (int r = 0; r < 2 * inter; ++r) {
        w13_lo[(size_t)r * (D / 4)] &= 0xFCu;
        w13_hi[(size_t)r * (D / 8)] &= 0xFEu;
    }
    for (auto& v : w13_sc) v = __float2half(sdist(rng));
    for (auto& v : w13_mn) v = __float2half(0.0f);
    for (auto& b : w2_lo) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2_hi) b = (uint8_t)(rng() & 0xFF);
    for (auto& v : w2_sc) v = __float2half(sdist(rng));
    for (auto& v : w2_mn) v = __float2half(mdist(rng));

    __nv_bfloat16* d_x = nullptr;
    int32_t* d_tok = nullptr;
    float *d_gam = nullptr, *d_act = nullptr, *d_out = nullptr;
    uint8_t *d_w13_lo = nullptr, *d_w13_hi = nullptr, *d_w2_lo = nullptr, *d_w2_hi = nullptr;
    __half *d_w13_sc = nullptr, *d_w13_mn = nullptr, *d_w2_sc = nullptr, *d_w2_mn = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_x, D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_tok, sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gam, sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_act, inter * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, D * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13_lo, w13_lo.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13_hi, w13_hi.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13_sc, w13_sc.size() * sizeof(__half)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13_mn, w13_mn.size() * sizeof(__half)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2_lo, w2_lo.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2_hi, w2_hi.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2_sc, w2_sc.size() * sizeof(__half)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2_mn, w2_mn.size() * sizeof(__half)));
    const int32_t tok = 0;
    const float gam = 0.75f;
    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_tok, &tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_gam, &gam, sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13_lo, w13_lo.data(), w13_lo.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13_hi, w13_hi.data(), w13_hi.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13_sc, w13_sc.data(), w13_sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13_mn, w13_mn.data(), w13_mn.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2_lo, w2_lo.data(), w2_lo.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2_hi, w2_hi.data(), w2_hi.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2_sc, w2_sc.data(), w2_sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2_mn, w2_mn.data(), w2_mn.size() * sizeof(__half), cudaMemcpyHostToDevice));

    ink::CpuMoeExecutor cpu_exec(2);
    for (int pass = 0; pass < 2; ++pass) {
        const bool q3 = (pass == 0);
        ink::ExpertWeightView vw{};
        vw.kind = q3 ? ink::MoeQuantKind::Q3_G64 : ink::MoeQuantKind::Q2_G64;
        vw.w13_a = w13_lo.data();
        vw.w13_b = q3 ? w13_hi.data() : nullptr;
        vw.w13_sc_f16 = reinterpret_cast<const uint16_t*>(w13_sc.data());
        vw.w13_mn_f16 = reinterpret_cast<const uint16_t*>(w13_mn.data());
        vw.w2_a = w2_lo.data();
        vw.w2_b = q3 ? w2_hi.data() : nullptr;
        vw.w2_sc_f16 = reinterpret_cast<const uint16_t*>(w2_sc.data());
        vw.w2_mn_f16 = reinterpret_cast<const uint16_t*>(w2_mn.data());
        std::vector<float> cpu_out(D, 0.0f);
        cpu_exec.run_single_expert(vw, h_x_u16.data(), &tok, &gam, cpu_out.data(), 1, D, inter, gate_cap, up_cap);

        CHECK_CUDA_TEST(cudaMemset(d_out, 0, D * sizeof(float)));
        if (q3) {
            ink::launch_moe_single_expert_q3(d_x, d_tok, d_gam, d_w13_lo, d_w13_hi, d_w13_sc, d_w13_mn,
                                             d_w2_lo, d_w2_hi, d_w2_sc, d_w2_mn, d_act, d_out,
                                             1, D, inter, gate_cap, up_cap, 0);
        } else {
            ink::launch_moe_single_expert_q2(d_x, d_tok, d_gam, d_w13_lo, d_w13_sc, d_w13_mn,
                                             d_w2_lo, d_w2_sc, d_w2_mn, d_act, d_out,
                                             1, D, inter, gate_cap, up_cap, 0);
        }
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<float> gpu_out(D);
        CHECK_CUDA_TEST(cudaMemcpy(gpu_out.data(), d_out, D * sizeof(float), cudaMemcpyDeviceToHost));
        bool all_finite = true;
        float max_err = 0.0f;
        for (int i = 0; i < D; ++i) {
            all_finite = all_finite && std::isfinite(gpu_out[i]) && std::isfinite(cpu_out[i]);
            max_err = std::max(max_err, std::fabs(gpu_out[i] - cpu_out[i]));
        }
        EXPECT_TRUE(all_finite);
        EXPECT_TRUE(max_err < 1e-3f);
    }
    cudaFree(d_x); cudaFree(d_tok); cudaFree(d_gam); cudaFree(d_act); cudaFree(d_out);
    cudaFree(d_w13_lo); cudaFree(d_w13_hi); cudaFree(d_w13_sc); cudaFree(d_w13_mn);
    cudaFree(d_w2_lo); cudaFree(d_w2_hi); cudaFree(d_w2_sc); cudaFree(d_w2_mn);
}

static void test_q3_q2_and_single_expert_cuda_vs_cpu_golden() {
    const int T = 3, D = 256, inter = 128, E = 4, K = 2;
    const float gate_cap = 4.0f, up_cap = 25.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> xdist(-0.6f, 0.6f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.08f);
    std::uniform_real_distribution<float> mdist(-0.25f, 0.05f);

    std::vector<__nv_bfloat16> h_x((size_t)T * D);
    for (auto& v : h_x) v = __float2bfloat16(xdist(rng));
    std::vector<uint16_t> h_x_u16((size_t)T * D);
    std::memcpy(h_x_u16.data(), h_x.data(), h_x.size() * sizeof(uint16_t));

    std::vector<int32_t> h_ids = {0, 2, 1, 2, 0, 3};
    std::vector<float> h_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.55f, 0.45f};

    // --- 1. Q3_G64 ---
    std::vector<uint8_t> w13_lo((size_t)E * (2 * inter) * (D / 4));
    std::vector<uint8_t> w13_hi((size_t)E * (2 * inter) * (D / 8));
    std::vector<__half>  w13_sc((size_t)E * (2 * inter) * (D / 64));
    std::vector<__half>  w13_mn((size_t)E * (2 * inter) * (D / 64));
    std::vector<uint8_t> w2_lo((size_t)E * D * (inter / 4));
    std::vector<uint8_t> w2_hi((size_t)E * D * (inter / 8));
    std::vector<__half>  w2_sc((size_t)E * D * (inter / 64));
    std::vector<__half>  w2_mn((size_t)E * D * (inter / 64));
    for (auto& b : w13_lo) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w13_hi) b = (uint8_t)(rng() & 0xFF);
    for (auto& v : w13_sc) v = __float2half(sdist(rng));
    for (auto& v : w13_mn) v = __float2half(mdist(rng));
    for (auto& b : w2_lo)  b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2_hi)  b = (uint8_t)(rng() & 0xFF);
    for (auto& v : w2_sc)  v = __float2half(sdist(rng));
    for (auto& v : w2_mn)  v = __float2half(mdist(rng));

    __nv_bfloat16 *d_x = nullptr, *d_out = nullptr, *d_deq = nullptr;
    int32_t *d_ids = nullptr, *d_tok = nullptr;
    float *d_wts = nullptr, *d_act = nullptr, *d_out_f32 = nullptr, *d_gam = nullptr;
    uint8_t *d_w13_lo = nullptr, *d_w13_hi = nullptr, *d_w2_lo = nullptr, *d_w2_hi = nullptr;
    __half *d_w13_sc = nullptr, *d_w13_mn = nullptr, *d_w2_sc = nullptr, *d_w2_mn = nullptr;

    CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_deq, (size_t)(2 * inter) * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_act, (size_t)T * K * inter * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_f32, (size_t)T * D * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_tok, (size_t)T * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_gam, (size_t)T * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13_lo, w13_lo.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13_hi, w13_hi.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13_sc, w13_sc.size() * sizeof(__half)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13_mn, w13_mn.size() * sizeof(__half)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2_lo, w2_lo.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2_hi, w2_hi.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2_sc, w2_sc.size() * sizeof(__half)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2_mn, w2_mn.size() * sizeof(__half)));

    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13_lo, w13_lo.data(), w13_lo.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13_hi, w13_hi.data(), w13_hi.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13_sc, w13_sc.data(), w13_sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w13_mn, w13_mn.data(), w13_mn.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2_lo, w2_lo.data(), w2_lo.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2_hi, w2_hi.data(), w2_hi.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2_sc, w2_sc.data(), w2_sc.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_w2_mn, w2_mn.data(), w2_mn.size() * sizeof(__half), cudaMemcpyHostToDevice));

    // CPU reference via CpuMoeExecutor
    ink::CpuMoeExecutor cpu_exec(4);
    std::vector<float> cpu_q3((size_t)T * D, 0.0f);
    for (int e = 0; e < E; ++e) {
        std::vector<int32_t> toks;
        std::vector<float> gams;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                if (h_ids[t * K + k] == e) {
                    toks.push_back(t);
                    gams.push_back(h_wts[t * K + k]);
                }
            }
        }
        if (toks.empty()) continue;
        ink::ExpertWeightView vw{};
        vw.kind = ink::MoeQuantKind::Q3_G64;
        vw.w13_a = w13_lo.data() + (size_t)e * (2 * inter) * (D / 4);
        vw.w13_b = w13_hi.data() + (size_t)e * (2 * inter) * (D / 8);
        vw.w13_sc_f16 = reinterpret_cast<const uint16_t*>(w13_sc.data() + (size_t)e * (2 * inter) * (D / 64));
        vw.w13_mn_f16 = reinterpret_cast<const uint16_t*>(w13_mn.data() + (size_t)e * (2 * inter) * (D / 64));
        vw.w2_a = w2_lo.data() + (size_t)e * D * (inter / 4);
        vw.w2_b = w2_hi.data() + (size_t)e * D * (inter / 8);
        vw.w2_sc_f16 = reinterpret_cast<const uint16_t*>(w2_sc.data() + (size_t)e * D * (inter / 64));
        vw.w2_mn_f16 = reinterpret_cast<const uint16_t*>(w2_mn.data() + (size_t)e * D * (inter / 64));
        cpu_exec.run_single_expert(vw, h_x_u16.data(), toks.data(), gams.data(), cpu_q3.data(),
                                   (int)toks.size(), D, inter, gate_cap, up_cap);
    }

    // CUDA full launch_moe_q3
    ink::launch_moe_q3(d_x, d_ids, d_wts, d_w13_lo, d_w13_hi, d_w13_sc, d_w13_mn,
                       d_w2_lo, d_w2_hi, d_w2_sc, d_w2_mn, d_act, d_out, T, D, inter, K, gate_cap, up_cap, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> gpu_q3((size_t)T * D);
    CHECK_CUDA_TEST(cudaMemcpy(gpu_q3.data(), d_out, gpu_q3.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    // CUDA single-expert accumulation
    CHECK_CUDA_TEST(cudaMemset(d_out_f32, 0, (size_t)T * D * sizeof(float)));
    for (int e = 0; e < E; ++e) {
        std::vector<int32_t> toks;
        std::vector<float> gams;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                if (h_ids[t * K + k] == e) { toks.push_back(t); gams.push_back(h_wts[t * K + k]); }
            }
        }
        if (toks.empty()) continue;
        CHECK_CUDA_TEST(cudaMemcpy(d_tok, toks.data(), toks.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_gam, gams.data(), gams.size() * sizeof(float), cudaMemcpyHostToDevice));
        ink::launch_moe_single_expert_q3(
            d_x, d_tok, d_gam,
            d_w13_lo + (size_t)e * (2 * inter) * (D / 4),
            d_w13_hi + (size_t)e * (2 * inter) * (D / 8),
            d_w13_sc + (size_t)e * (2 * inter) * (D / 64),
            d_w13_mn + (size_t)e * (2 * inter) * (D / 64),
            d_w2_lo + (size_t)e * D * (inter / 4),
            d_w2_hi + (size_t)e * D * (inter / 8),
            d_w2_sc + (size_t)e * D * (inter / 64),
            d_w2_mn + (size_t)e * D * (inter / 64),
            d_act, d_out_f32, (int)toks.size(), D, inter, gate_cap, up_cap, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
    }
    std::vector<float> gpu_q3_single((size_t)T * D);
    CHECK_CUDA_TEST(cudaMemcpy(gpu_q3_single.data(), d_out_f32, gpu_q3_single.size() * sizeof(float), cudaMemcpyDeviceToHost));

    float max_q3_err = 0.0f, max_q3_s_err = 0.0f;
    for (int i = 0; i < T * D; ++i) {
        max_q3_err = std::max(max_q3_err, std::fabs(__bfloat162float(gpu_q3[i]) - cpu_q3[i]));
        max_q3_s_err = std::max(max_q3_s_err, std::fabs(gpu_q3_single[i] - cpu_q3[i]));
    }
    EXPECT_TRUE(max_q3_err < 0.05f);
    EXPECT_TRUE(max_q3_s_err < 1e-3f);

    // Check dequant_q3_matrix bit-exactness on expert 1
    ink::launch_dequant_q3_matrix(d_w13_lo, d_w13_hi, d_w13_sc, d_w13_mn, 1, d_deq, 2 * inter, D, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> h_deq((size_t)(2 * inter) * D);
    CHECK_CUDA_TEST(cudaMemcpy(h_deq.data(), d_deq, h_deq.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (int r = 0; r < 2 * inter; r += 17) {
        for (int c = 0; c < D; c += 13) {
            int64_t row_abs = (int64_t)1 * (2 * inter) + r;
            uint32_t lo_b = w13_lo[row_abs * (D / 4) + (c >> 2)];
            uint32_t hi_b = w13_hi[row_abs * (D / 8) + (c >> 3)];
            uint32_t q = ((lo_b >> ((c & 3) * 2)) & 3u) | (((hi_b >> (c & 7)) & 1u) << 2);
            float ref = (float)q * __half2float(w13_sc[row_abs * (D / 64) + (c >> 6)])
                      + __half2float(w13_mn[row_abs * (D / 64) + (c >> 6)]);
            float got = __bfloat162float(h_deq[(size_t)r * D + c]);
            EXPECT_TRUE(std::fabs(got - __bfloat162float(__float2bfloat16(ref))) <= 1e-5f);
        }
    }

    // --- 2. Q2_G64 ---
    std::vector<float> cpu_q2((size_t)T * D, 0.0f);
    for (int e = 0; e < E; ++e) {
        std::vector<int32_t> toks;
        std::vector<float> gams;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                if (h_ids[t * K + k] == e) { toks.push_back(t); gams.push_back(h_wts[t * K + k]); }
            }
        }
        if (toks.empty()) continue;
        ink::ExpertWeightView vw{};
        vw.kind = ink::MoeQuantKind::Q2_G64;
        vw.w13_a = w13_lo.data() + (size_t)e * (2 * inter) * (D / 4);
        vw.w13_sc_f16 = reinterpret_cast<const uint16_t*>(w13_sc.data() + (size_t)e * (2 * inter) * (D / 64));
        vw.w13_mn_f16 = reinterpret_cast<const uint16_t*>(w13_mn.data() + (size_t)e * (2 * inter) * (D / 64));
        vw.w2_a = w2_lo.data() + (size_t)e * D * (inter / 4);
        vw.w2_sc_f16 = reinterpret_cast<const uint16_t*>(w2_sc.data() + (size_t)e * D * (inter / 64));
        vw.w2_mn_f16 = reinterpret_cast<const uint16_t*>(w2_mn.data() + (size_t)e * D * (inter / 64));
        cpu_exec.run_single_expert(vw, h_x_u16.data(), toks.data(), gams.data(), cpu_q2.data(),
                                   (int)toks.size(), D, inter, gate_cap, up_cap);
    }
    ink::launch_moe_q2(d_x, d_ids, d_wts, d_w13_lo, d_w13_sc, d_w13_mn,
                       d_w2_lo, d_w2_sc, d_w2_mn, d_act, d_out, T, D, inter, K, gate_cap, up_cap, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> gpu_q2((size_t)T * D);
    CHECK_CUDA_TEST(cudaMemcpy(gpu_q2.data(), d_out, gpu_q2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    float max_q2_err = 0.0f;
    for (int i = 0; i < T * D; ++i) {
        max_q2_err = std::max(max_q2_err, std::fabs(__bfloat162float(gpu_q2[i]) - cpu_q2[i]));
    }
    EXPECT_TRUE(max_q2_err < 0.05f);

    // --- 3. dequant_fp8_rowwise_to_bf16 ---
    {
        const int R = 64, C = 128;
        std::vector<uint8_t> h_fp8((size_t)R * C);
        std::vector<float> h_sc(R, 0.25f);
        for (size_t i = 0; i < h_fp8.size(); ++i) {
            __nv_fp8_e4m3 v(xdist(rng));
            h_fp8[i] = *reinterpret_cast<uint8_t*>(&v);
        }
        uint8_t* d_fp8 = nullptr; float* d_sc = nullptr; __nv_bfloat16* d_bf = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_fp8, h_fp8.size()));
        CHECK_CUDA_TEST(cudaMalloc(&d_sc, h_sc.size() * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_bf, (size_t)R * C * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMemcpy(d_fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        ink::launch_dequant_fp8_rowwise_to_bf16(d_fp8, d_sc, d_bf, R, C, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_bf((size_t)R * C);
        CHECK_CUDA_TEST(cudaMemcpy(h_bf.data(), d_bf, h_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                __nv_fp8_e4m3 v;
                *reinterpret_cast<uint8_t*>(&v) = h_fp8[(size_t)r * C + c];
                float ref = __bfloat162float(__float2bfloat16(float(v) * h_sc[r]));
                float got = __bfloat162float(h_bf[(size_t)r * C + c]);
                EXPECT_TRUE(std::fabs(got - ref) <= 1e-5f);
            }
        }
        cudaFree(d_fp8); cudaFree(d_sc); cudaFree(d_bf);
    }

    cudaFree(d_x); cudaFree(d_out); cudaFree(d_deq); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_act); cudaFree(d_out_f32); cudaFree(d_tok); cudaFree(d_gam);
    cudaFree(d_w13_lo); cudaFree(d_w13_hi); cudaFree(d_w13_sc); cudaFree(d_w13_mn);
    cudaFree(d_w2_lo); cudaFree(d_w2_hi); cudaFree(d_w2_sc); cudaFree(d_w2_mn);
}

static void test_tier_lfu_aged_lru_phase_change() {
    const int slots = 2;
    EXPECT_TRUE(ink::TierLfuAgedLruPolicy::decay_period(slots) == 256u);

    std::vector<uint32_t> hits = {64u, 8u};
    std::vector<uint64_t> scores = {64u, 8u};
    std::vector<uint64_t> last_steps = {250u, 255u};
    auto select = [&](uint64_t candidate_score, uint64_t now) {
        return ink::TierLfuAgedLruPolicy::select_slot(
            slots, candidate_score, now,
            [](int) { return true; },
            [&](int s) { return scores[(size_t)s]; },
            [&](int s) { return last_steps[(size_t)s]; });
    };

    // A new phase cannot immediately displace the still-frequent old working set.
    EXPECT_TRUE(select(4u, 256u) == -1);

    // After periodic aging, the once-hot but now-old entry becomes the eviction victim.
    for (int i = 0; i < 6; ++i) ink::TierLfuAgedLruPolicy::decay(hits);
    for (int i = 0; i < slots; ++i) scores[(size_t)i] = std::max<uint64_t>(1u, hits[(size_t)i]);
    EXPECT_TRUE(hits[0] == 1u && hits[1] == 0u);
    EXPECT_TRUE(select(4u, 6u * 256u) == 0);
}

static void test_aarch64_cuda_build_host_code_has_neon_dot() {
#if defined(__linux__) && defined(__aarch64__)
    constexpr unsigned long kHwcapAsimddp = 1UL << 20;
    if ((::getauxval(AT_HWCAP) & kHwcapAsimddp) == 0) return;
#if defined(__ARM_FEATURE_DOTPROD)
    EXPECT_TRUE(true);
#else
    EXPECT_TRUE(false);
#endif
#endif
}

static void run_moe_tier_manager_3tier_case(bool integrated_mode, int passes = 1, bool opt_in_features = true) {
    // Build a synthetic 2-layer Q3_G64 safetensors checkpoint on disk and run MoeTierManager
    // exercising ALL 3 tiers: VRAM slot hits + overlapped CPU AVX2 misses + async PCIe streaming + bounded RAM LRU!
    const int num_layers = 2, E = 4, D = 256, inter = 128, K = 2, T = 4;
    const float gate_cap = 4.0f, up_cap = 25.0f;
    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> xdist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> sdist(0.01f, 0.06f);
    std::uniform_real_distribution<float> mdist(-0.20f, 0.05f);

    std::string st_path = "/tmp/warpgrid_tier_test_" + std::to_string((int)getpid()) + ".safetensors";
    struct TensorBlob { std::string name, dtype; std::vector<int64_t> shape; std::vector<uint8_t> data; };
    std::vector<TensorBlob> blobs;

    auto make_rand_u8 = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& b : v) b = (uint8_t)(rng() & 0xFF);
        return v;
    };
    auto make_rand_f16 = [&](size_t n, std::uniform_real_distribution<float>& dist) {
        std::vector<__half> h(n);
        for (auto& x : h) x = __float2half(dist(rng));
        std::vector<uint8_t> v(n * sizeof(__half));
        std::memcpy(v.data(), h.data(), v.size());
        return v;
    };

    for (int l = 0; l < num_layers; ++l) {
        std::string p = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
        blobs.push_back({p + "w13_q3_lo", "U8", {E, 2 * inter, D / 4}, make_rand_u8((size_t)E * (2 * inter) * (D / 4))});
        blobs.push_back({p + "w13_q3_hi", "U8", {E, 2 * inter, D / 8}, make_rand_u8((size_t)E * (2 * inter) * (D / 8))});
        blobs.push_back({p + "w13_q3_scale", "F16", {E, 2 * inter, D / 64}, make_rand_f16((size_t)E * (2 * inter) * (D / 64), sdist)});
        blobs.push_back({p + "w13_q3_min", "F16", {E, 2 * inter, D / 64}, make_rand_f16((size_t)E * (2 * inter) * (D / 64), mdist)});
        blobs.push_back({p + "w2_q3_lo", "U8", {E, D, inter / 4}, make_rand_u8((size_t)E * D * (inter / 4))});
        blobs.push_back({p + "w2_q3_hi", "U8", {E, D, inter / 8}, make_rand_u8((size_t)E * D * (inter / 8))});
        blobs.push_back({p + "w2_q3_scale", "F16", {E, D, inter / 64}, make_rand_f16((size_t)E * D * (inter / 64), sdist)});
        blobs.push_back({p + "w2_q3_min", "F16", {E, D, inter / 64}, make_rand_f16((size_t)E * D * (inter / 64), mdist)});
    }
    // Write safetensors file
    {
        std::string hdr = "{";
        size_t off = 0;
        for (size_t i = 0; i < blobs.size(); ++i) {
            if (i > 0) hdr += ",";
            hdr += "\"" + blobs[i].name + "\":{\"dtype\":\"" + blobs[i].dtype + "\",\"shape\":[";
            for (size_t j = 0; j < blobs[i].shape.size(); ++j) {
                if (j > 0) hdr += ",";
                hdr += std::to_string(blobs[i].shape[j]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + blobs[i].data.size()) + "]}";
            off += blobs[i].data.size();
        }
        hdr += "}";
        std::ofstream f(st_path, std::ios::binary);
        uint64_t hlen = hdr.size();
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), (std::streamsize)hdr.size());
        for (const auto& b : blobs) f.write(reinterpret_cast<const char*>(b.data.data()), (std::streamsize)b.data.size());
    }

    SafetensorsFile st;
    st.open(st_path);
    ::unlink(st_path.c_str());

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    CHECK_CUDA_TEST(cudaStreamCreate(&stream));
    cublasCreate(&cublas);
    cublasSetStream(cublas, stream);

    // Constrain VRAM so only a subset fits, bound RAM to force Tier-3 paging, and stream
    // every miss so the test covers both pinned DMA and mapped-host UVA for cold M=1.
    size_t free_m = 0, total_m = 0;
    CHECK_CUDA_TEST(cudaMemGetInfo(&free_m, &total_m));
    double used_gb = (double)(total_m - free_m) / (1024.0 * 1024.0 * 1024.0);
    // Allow ~2 experts in VRAM pool (each synthetic expert is ~44 KB)
    ink::MoeTierManager tm;
    tm.set_uva_zerocopy(true);
    tm.set_integrated_memory(integrated_mode);
    EXPECT_TRUE(!tm.expert_reads_direct());
    EXPECT_TRUE(!tm.expert_prefetch());
    EXPECT_TRUE(tm.lru_eviction());
    if (integrated_mode && opt_in_features) {
        tm.set_expert_direct_io(true);
        tm.set_expert_prefetch(true);
        tm.set_expert_loop_eviction(true);
    }
    tm.register_layers(&st, num_layers, E, D, inter, K, T, gate_cap, up_cap, 1, 2, 3);
    tm.finalize_allocations(used_gb + 0.00012, 0.00020, 4, 0, stream);
    EXPECT_TRUE(tm.active());
    EXPECT_TRUE(tm.bounded_ram_mode());
    EXPECT_TRUE(tm.ram_pool_is_pinned());
    EXPECT_TRUE(tm.uva_zerocopy_available());

    std::vector<__nv_bfloat16> h_x((size_t)T * D);
    for (auto& v : h_x) v = __float2bfloat16(xdist(rng));
    std::vector<uint16_t> h_x_u16((size_t)T * D);
    std::memcpy(h_x_u16.data(), h_x.data(), h_x.size() * sizeof(uint16_t));

    // Expert 0 gets M=3 (PCIe stream or VRAM hit), Expert 1 gets M=1 (CPU AVX2 if miss),
    // Expert 2 gets M=2 (PCIe stream), Expert 3 gets M=2 (PCIe stream)
    std::vector<int32_t> h_ids = {0, 2,  0, 3,  0, 2,  1, 3};
    std::vector<float> h_wts = {0.6f, 0.4f, 0.5f, 0.5f, 0.7f, 0.3f, 0.45f, 0.55f};

    __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
    __nv_bfloat16 *d_w13 = nullptr, *d_w2 = nullptr, *d_ex = nullptr, *d_egu = nullptr, *d_ea = nullptr, *d_ed = nullptr;
    int32_t *d_ids = nullptr, *d_etok = nullptr;
    float *d_wts = nullptr, *d_egam = nullptr, *d_act = nullptr, *d_of32 = nullptr;

    CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_etok, h_ids.size() * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_egam, h_wts.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_act, (size_t)T * K * inter * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_of32, (size_t)T * D * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13, (size_t)(2 * inter) * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2, (size_t)D * inter * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ex, (size_t)T * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_egu, (size_t)(T + 16) * 2 * inter * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ea, (size_t)T * inter * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ed, (size_t)(T + 16) * D * sizeof(__nv_bfloat16)));

    CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    ink::CpuMoeExecutor ref_cpu(4);
    for (int step = 0; step < num_layers * passes; ++step) {
        const int l = step % num_layers;
        tm.execute_layer_moe(l, d_x, d_ids, d_wts, d_etok, d_egam, d_act, d_of32, d_out,
                             d_w13, d_w2, d_ex, d_egu, d_ea, d_ed, T, cublas, stream);
        CHECK_CUDA_TEST(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> got((size_t)T * D);
        CHECK_CUDA_TEST(cudaMemcpy(got.data(), d_out, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        // Exact reference via CpuMoeExecutor directly on safetensors
        std::string p = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
        std::vector<float> ref((size_t)T * D, 0.0f);
        for (int e = 0; e < E; ++e) {
            std::vector<int32_t> toks; std::vector<float> gams;
            for (int t = 0; t < T; ++t) for (int k = 0; k < K; ++k) {
                if (h_ids[t * K + k] == e) { toks.push_back(t); gams.push_back(h_wts[t * K + k]); }
            }
            if (toks.empty()) continue;
            ink::ExpertWeightView vw{};
            vw.kind = ink::MoeQuantKind::Q3_G64;
            vw.w13_a = st.tensor_ptr(p + "w13_q3_lo") + (size_t)e * (2 * inter) * (D / 4);
            vw.w13_b = st.tensor_ptr(p + "w13_q3_hi") + (size_t)e * (2 * inter) * (D / 8);
            vw.w13_sc_f16 = reinterpret_cast<const uint16_t*>(st.tensor_ptr(p + "w13_q3_scale") + (size_t)e * (2 * inter) * (D / 64) * 2);
            vw.w13_mn_f16 = reinterpret_cast<const uint16_t*>(st.tensor_ptr(p + "w13_q3_min") + (size_t)e * (2 * inter) * (D / 64) * 2);
            vw.w2_a = st.tensor_ptr(p + "w2_q3_lo") + (size_t)e * D * (inter / 4);
            vw.w2_b = st.tensor_ptr(p + "w2_q3_hi") + (size_t)e * D * (inter / 8);
            vw.w2_sc_f16 = reinterpret_cast<const uint16_t*>(st.tensor_ptr(p + "w2_q3_scale") + (size_t)e * D * (inter / 64) * 2);
            vw.w2_mn_f16 = reinterpret_cast<const uint16_t*>(st.tensor_ptr(p + "w2_q3_min") + (size_t)e * D * (inter / 64) * 2);
            ref_cpu.run_single_expert(vw, h_x_u16.data(), toks.data(), gams.data(), ref.data(),
                                      (int)toks.size(), D, inter, gate_cap, up_cap);
        }
        float max_err = 0.0f;
        for (int i = 0; i < T * D; ++i) {
            const float cpu_bf16 = __bfloat162float(__float2bfloat16(ref[i]));
            max_err = std::max(max_err, std::fabs(__bfloat162float(got[i]) - cpu_bf16));
        }
        EXPECT_TRUE(max_err < 5e-3f);
    }

    // Verify resident VRAM (when budget leaves >=1 slot after staging on unified-memory GPUs),
    // direct pinned DMA, and cold mapped-host zero-copy all ran.
    EXPECT_TRUE(tm.stats().total_expert_calls == (uint64_t)(8 * passes));
    if (integrated_mode) {
        EXPECT_TRUE(tm.integrated_memory());
        EXPECT_TRUE(tm.num_vram_slots() == 0);
        EXPECT_TRUE(tm.cpu_pcie_threshold() == 1);
        EXPECT_TRUE(!tm.auto_cpu_pcie_split());
        EXPECT_TRUE(tm.stats().ram_pinned_dmas == 0);
        EXPECT_TRUE(tm.stats().cpu_executions == 0);
        EXPECT_TRUE(tm.stats().ram_uva_zerocopy == (uint64_t)(8 * passes));
        EXPECT_TRUE(tm.expert_reads_direct() == opt_in_features);
        EXPECT_TRUE(tm.expert_prefetch() == opt_in_features);
        EXPECT_TRUE(tm.lru_eviction() == !opt_in_features);
        if (st.direct_io_available()) EXPECT_TRUE((st.direct_bytes_read() > 0) == opt_in_features);
        if (passes >= 3 && opt_in_features) {
            EXPECT_TRUE(tm.stats().prefetch_issued >= 1);
            EXPECT_TRUE(tm.stats().prefetch_hits >= 1);
            EXPECT_TRUE(tm.stats().prefetch_hits <= tm.stats().prefetch_issued);
        } else {
            EXPECT_TRUE(tm.stats().prefetch_issued == 0);
        }
    } else {
        EXPECT_TRUE(!tm.expert_reads_direct());
        EXPECT_TRUE(!tm.expert_prefetch());
        EXPECT_TRUE(tm.stats().prefetch_issued == 0);
        int dev = 0;
        cudaDeviceProp prop{};
        CHECK_CUDA_TEST(cudaGetDevice(&dev));
        CHECK_CUDA_TEST(cudaGetDeviceProperties(&prop, dev));
        if (tm.num_vram_slots() > 0) EXPECT_TRUE(tm.stats().vram_hits >= 1);
        if (!prop.integrated) EXPECT_TRUE(tm.stats().ram_pinned_dmas >= 1);
        EXPECT_TRUE(tm.stats().ram_uva_zerocopy >= 1);
    }

    cudaFree(d_x); cudaFree(d_out); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_etok); cudaFree(d_egam); cudaFree(d_act); cudaFree(d_of32);
    cudaFree(d_w13); cudaFree(d_w2); cudaFree(d_ex); cudaFree(d_egu); cudaFree(d_ea); cudaFree(d_ed);
    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
}

static void test_moe_tier_manager_3tier_parity() { run_moe_tier_manager_3tier_case(false); }

static void test_moe_tier_manager_integrated_single_pool_zero_copy() { run_moe_tier_manager_3tier_case(true); }

static void test_moe_tier_manager_integrated_prefetch_next_layer_parity() { run_moe_tier_manager_3tier_case(true, 4); }

static void test_moe_tier_manager_integrated_defaults_buffered_lru_without_prefetch() {
    run_moe_tier_manager_3tier_case(true, 4, false);
}

static void test_qwen4_ple_staged_rows_match_resident_lookup() {
    const int T = 5;
    const int H = 16;
    const int64_t rows_per_shard = 64;
    const int n_shards = 7;
    const int32_t eos = 7;
    const float scale = 0.37f;
    int64_t mult[3] = {1000003, 99991, 7919};
    int64_t vs[16], off[16];
    int64_t acc = 0;
    for (int h = 0; h < H; ++h) {
        vs[h] = 17 + h;
        off[h] = acc;
        acc += vs[h];
    }
    EXPECT_TRUE(acc <= rows_per_shard * n_shards);
    std::vector<std::vector<uint8_t>> shards(n_shards, std::vector<uint8_t>((size_t)rows_per_shard * 128));
    uint32_t seed = 12345;
    for (auto& sh : shards)
        for (auto& b : sh) {
            seed = seed * 1664525u + 1013904223u;
            b = (uint8_t)((seed >> 24) & 0x7E);
        }
    const int32_t toks[T] = {11, eos, 42, 42, 9};
    int64_t hist[2] = {eos, 3};

    std::vector<uint8_t*> d_shards(n_shards, nullptr);
    for (int s = 0; s < n_shards; ++s) {
        CHECK_CUDA_TEST(cudaMalloc(&d_shards[s], shards[s].size()));
        CHECK_CUDA_TEST(cudaMemcpy(d_shards[s], shards[s].data(), shards[s].size(), cudaMemcpyHostToDevice));
    }
    uint8_t** d_ptrs = nullptr;
    int32_t* d_toks = nullptr;
    int64_t *d_hist = nullptr, *d_mult = nullptr, *d_vs = nullptr, *d_off = nullptr;
    __nv_bfloat16 *d_ref = nullptr, *d_out = nullptr;
    uint8_t* d_rows = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_ptrs, sizeof(uint8_t*) * n_shards));
    CHECK_CUDA_TEST(cudaMemcpy(d_ptrs, d_shards.data(), sizeof(uint8_t*) * n_shards, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMalloc(&d_toks, sizeof(toks)));
    CHECK_CUDA_TEST(cudaMemcpy(d_toks, toks, sizeof(toks), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMalloc(&d_hist, sizeof(hist)));
    CHECK_CUDA_TEST(cudaMemcpy(d_hist, hist, sizeof(hist), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMalloc(&d_mult, sizeof(mult)));
    CHECK_CUDA_TEST(cudaMemcpy(d_mult, mult, sizeof(mult), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMalloc(&d_vs, sizeof(vs)));
    CHECK_CUDA_TEST(cudaMemcpy(d_vs, vs, sizeof(vs), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMalloc(&d_off, sizeof(off)));
    CHECK_CUDA_TEST(cudaMemcpy(d_off, off, sizeof(off), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMalloc(&d_ref, sizeof(__nv_bfloat16) * T * 2048));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, sizeof(__nv_bfloat16) * T * 2048));
    CHECK_CUDA_TEST(cudaMalloc(&d_rows, (size_t)T * H * 128));

    ink::launch_qwen4_ple_ngram_lookup(d_toks, T, eos, d_hist, d_mult, d_vs, d_off,
                                       (const uint8_t* const*)d_ptrs, rows_per_shard, scale, d_ref, 0);

    std::vector<uint8_t> staged((size_t)T * H * 128);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; ++h) {
            auto loc = ink::qwen4_ple_ngram_locate(toks, hist, mult, vs, off, eos, rows_per_shard, (uint32_t)t, (uint32_t)h);
            std::memcpy(staged.data() + ((size_t)t * H + h) * 128,
                        shards[(size_t)loc.shard].data() + (size_t)loc.local_row * 128, 128);
        }
    CHECK_CUDA_TEST(cudaMemcpy(d_rows, staged.data(), staged.size(), cudaMemcpyHostToDevice));
    ink::launch_qwen4_ple_staged_rows(d_rows, T, scale, d_out, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> ref((size_t)T * 2048), out((size_t)T * 2048);
    int64_t gpu_hist[2];
    CHECK_CUDA_TEST(cudaMemcpy(ref.data(), d_ref, sizeof(__nv_bfloat16) * ref.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(out.data(), d_out, sizeof(__nv_bfloat16) * out.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(gpu_hist, d_hist, sizeof(gpu_hist), cudaMemcpyDeviceToHost));
    EXPECT_TRUE(std::memcmp(ref.data(), out.data(), sizeof(__nv_bfloat16) * ref.size()) == 0);
    ink::qwen4_ple_advance_hist(hist, toks, T);
    EXPECT_TRUE(hist[0] == gpu_hist[0] && hist[1] == gpu_hist[1]);

    for (auto* p : d_shards) cudaFree(p);
    cudaFree(d_ptrs); cudaFree(d_toks); cudaFree(d_hist); cudaFree(d_mult); cudaFree(d_vs); cudaFree(d_off);
    cudaFree(d_ref); cudaFree(d_out); cudaFree(d_rows);
}

static void run_qwen4_moe_pool_remap_case(int T) {
    const int E = 12, S = 20, K = 8, D = 2048, inter = 512;
    const size_t gw = (size_t)inter * (D / 2), gsc = (size_t)inter * (D / 16);
    const size_t dw = (size_t)D * (inter / 2), dsc = (size_t)D * (inter / 16);
    uint32_t seed = 777u + (uint32_t)T;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    std::vector<uint8_t> wg(E * gw), wu(E * gw), wd(E * dw), sg(E * gsc), su(E * gsc), sd(E * dsc);
    for (auto* v : {&wg, &wu, &wd}) for (auto& b : *v) b = (uint8_t)rnd();
    for (auto* v : {&sg, &su, &sd}) for (auto& b : *v) b = (uint8_t)(0x30 + rnd() % 12);
    std::vector<float> gg(E), gu(E), gd(E);
    for (int e = 0; e < E; ++e) { gg[e] = 0.01f + 0.001f * e; gu[e] = 0.012f - 0.0005f * e; gd[e] = 0.02f + 0.0007f * e; }
    std::vector<int> slot_of(E);
    for (int e = 0; e < E; ++e) slot_of[e] = (e * 7 + 3) % S;
    std::vector<uint8_t> pwg(S * gw, 0), pwu(S * gw, 0), pwd(S * dw, 0), psg(S * gsc, 0), psu(S * gsc, 0), psd(S * dsc, 0);
    std::vector<float> pgg(S, 0.f), pgu(S, 0.f), pgd(S, 0.f);
    for (int e = 0; e < E; ++e) {
        const int s = slot_of[e];
        std::memcpy(&pwg[s * gw], &wg[e * gw], gw); std::memcpy(&pwu[s * gw], &wu[e * gw], gw);
        std::memcpy(&pwd[s * dw], &wd[e * dw], dw); std::memcpy(&psg[s * gsc], &sg[e * gsc], gsc);
        std::memcpy(&psu[s * gsc], &su[e * gsc], gsc); std::memcpy(&psd[s * dsc], &sd[e * dsc], dsc);
        pgg[s] = gg[e]; pgu[s] = gu[e]; pgd[s] = gd[e];
    }
    std::vector<int32_t> ids((size_t)T * K), slot_ids((size_t)T * K);
    std::vector<float> wts((size_t)T * K);
    for (int t = 0; t < T; ++t) {
        int start = (int)(rnd() % E);
        for (int k = 0; k < K; ++k) {
            ids[t * K + k] = (start + k) % E;
            slot_ids[t * K + k] = slot_of[ids[t * K + k]];
            wts[t * K + k] = 0.05f + 0.01f * (float)(rnd() % 10);
        }
    }
    std::vector<__nv_bfloat16> x((size_t)T * D);
    for (auto& v : x) v = __float2bfloat16(((float)(rnd() % 2001) - 1000.f) / 1000.f);

    auto up = [&](const void* h, size_t n) { void* d = nullptr; cudaMalloc(&d, n); cudaMemcpy(d, h, n, cudaMemcpyHostToDevice); return d; };
    const int cap = std::max(E, S) + 1;
    int32_t *d_counts = nullptr, *d_offsets = nullptr, *d_cursors = nullptr, *d_sorted = nullptr, *d_t2s = nullptr;
    __nv_bfloat16 *d_xs = nullptr, *d_act = nullptr, *d_down = nullptr, *d_ref = nullptr, *d_out = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_counts, sizeof(int32_t) * cap));
    CHECK_CUDA_TEST(cudaMalloc(&d_offsets, sizeof(int32_t) * (cap + 1)));
    CHECK_CUDA_TEST(cudaMalloc(&d_cursors, sizeof(int32_t) * cap));
    CHECK_CUDA_TEST(cudaMalloc(&d_sorted, sizeof(int32_t) * T * K));
    CHECK_CUDA_TEST(cudaMalloc(&d_t2s, sizeof(int32_t) * T * K));
    CHECK_CUDA_TEST(cudaMalloc(&d_xs, sizeof(__nv_bfloat16) * (size_t)T * K * D));
    CHECK_CUDA_TEST(cudaMalloc(&d_act, sizeof(__nv_bfloat16) * (size_t)T * K * inter));
    CHECK_CUDA_TEST(cudaMalloc(&d_down, sizeof(__nv_bfloat16) * (size_t)T * K * D));
    CHECK_CUDA_TEST(cudaMalloc(&d_ref, sizeof(__nv_bfloat16) * (size_t)T * D));
    CHECK_CUDA_TEST(cudaMalloc(&d_out, sizeof(__nv_bfloat16) * (size_t)T * D));
    auto* d_x = (__nv_bfloat16*)up(x.data(), sizeof(__nv_bfloat16) * x.size());
    auto* d_ids = (int32_t*)up(ids.data(), sizeof(int32_t) * ids.size());
    auto* d_sids = (int32_t*)up(slot_ids.data(), sizeof(int32_t) * slot_ids.size());
    auto* d_w = (float*)up(wts.data(), sizeof(float) * wts.size());
    auto *r_wg = (uint8_t*)up(wg.data(), wg.size()), *r_wu = (uint8_t*)up(wu.data(), wu.size()), *r_wd = (uint8_t*)up(wd.data(), wd.size());
    auto *r_sg = (uint8_t*)up(sg.data(), sg.size()), *r_su = (uint8_t*)up(su.data(), su.size()), *r_sd = (uint8_t*)up(sd.data(), sd.size());
    auto *r_gg = (float*)up(gg.data(), 4 * E), *r_gu = (float*)up(gu.data(), 4 * E), *r_gd = (float*)up(gd.data(), 4 * E);
    auto *p_wg = (uint8_t*)up(pwg.data(), pwg.size()), *p_wu = (uint8_t*)up(pwu.data(), pwu.size()), *p_wd = (uint8_t*)up(pwd.data(), pwd.size());
    auto *p_sg = (uint8_t*)up(psg.data(), psg.size()), *p_su = (uint8_t*)up(psu.data(), psu.size()), *p_sd = (uint8_t*)up(psd.data(), psd.size());
    auto *p_gg = (float*)up(pgg.data(), 4 * S), *p_gu = (float*)up(pgu.data(), 4 * S), *p_gd = (float*)up(pgd.data(), 4 * S);

    if (T == 1) {
        ink::launch_qwen4_moe_nvfp4(d_x, d_ids, d_w, r_wg, r_sg, r_gg, r_wu, r_su, r_gu, r_wd, r_sd, r_gd,
                                    d_act, d_ref, T, D, inter, K, 0, 0, E);
        ink::launch_qwen4_moe_nvfp4(d_x, d_sids, d_w, p_wg, p_sg, p_gg, p_wu, p_su, p_gu, p_wd, p_sd, p_gd,
                                    d_act, d_out, T, D, inter, K, 0, 0, S);
    } else {
        ink::launch_qwen4_moe_nvfp4_prefill(d_x, d_ids, d_w, r_wg, r_sg, r_gg, r_wu, r_su, r_gu, r_wd, r_sd, r_gd,
                                            d_counts, d_offsets, d_cursors, d_sorted, d_t2s, d_xs, d_act, d_down,
                                            d_ref, T, E, D, inter, K, 0, 0, E, false);
        ink::launch_qwen4_moe_nvfp4_prefill(d_x, d_sids, d_w, p_wg, p_sg, p_gg, p_wu, p_su, p_gu, p_wd, p_sd, p_gd,
                                            d_counts, d_offsets, d_cursors, d_sorted, d_t2s, d_xs, d_act, d_down,
                                            d_out, T, S, D, inter, K, 0, 0, S, false);
    }
    CHECK_CUDA_TEST(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> ref((size_t)T * D), out((size_t)T * D);
    CHECK_CUDA_TEST(cudaMemcpy(ref.data(), d_ref, sizeof(__nv_bfloat16) * ref.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(out.data(), d_out, sizeof(__nv_bfloat16) * out.size(), cudaMemcpyDeviceToHost));
    double max_ref = 0.0, max_diff = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = __bfloat162float(ref[i]), b = __bfloat162float(out[i]);
        EXPECT_TRUE(std::isfinite(a) && std::isfinite(b));
        max_ref = std::max(max_ref, std::fabs(a));
        max_diff = std::max(max_diff, std::fabs(a - b));
    }
    EXPECT_TRUE(max_ref > 0.0);
    EXPECT_TRUE(max_diff <= 1e-2 * max_ref);

    for (void* p : std::initializer_list<void*>{d_counts, d_offsets, d_cursors, d_sorted, d_t2s, d_xs, d_act, d_down, d_ref, d_out,
                                                d_x, d_ids, d_sids, d_w, r_wg, r_wu, r_wd, r_sg, r_su, r_sd, r_gg, r_gu, r_gd,
                                                p_wg, p_wu, p_wd, p_sg, p_su, p_sd, p_gg, p_gu, p_gd})
        cudaFree(p);
}

static void test_qwen4_moe_slot_pool_remap_matches_resident_experts() {
    run_qwen4_moe_pool_remap_case(1);
    run_qwen4_moe_pool_remap_case(40);
    run_qwen4_moe_pool_remap_case(120);
}

static void test_moe_tier_manager_depth_first_mega_parity() {
    // End-to-end parity & transfer-reduction test for 3-Tier Depth-First Mega-Batch Prefill:
    // - 4 layers, E=8, D=256, inter=128, K=2, loop core L1..L2 x 2 passes (6 visits total)
    // - micro = 16, mega_T = 64 (= 4 * micro), verifying M > max_T_ slicing in launch_gpu_expert_blob
    // - Compares Breadth-First (4 x 16) vs Depth-First (1 x 64) across hidden states, SConv states,
    //   and AttnRes block stack, plus verifies ~4x fewer cold PCIe/NVMe transfers and warm LRU pools.
    const int num_layers = 4, E = 8, D = 256, inter = 128, K = 2;
    const int micro = 16, mega_T = 64;
    const float gate_cap = 4.0f, up_cap = 25.0f, eps = 1e-6f;
    const std::vector<std::pair<int, int>> visits = {
        {0, 0}, {1, 0}, {2, 0}, {1, 1}, {2, 1}, {3, 0}
    };
    const int num_visits = (int)visits.size();

    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> xdist(-0.4f, 0.4f);
    std::uniform_real_distribution<float> sdist(0.005f, 0.015f);
    std::uniform_real_distribution<float> mdist(-0.045f, -0.025f); // zero-mean Q3: min + 3.5*scale ~= 0

    std::string st_path = "/tmp/warpgrid_tier_df_test_" + std::to_string((int)getpid()) + ".safetensors";
    struct TensorBlob { std::string name, dtype; std::vector<int64_t> shape; std::vector<uint8_t> data; };
    std::vector<TensorBlob> blobs;

    auto make_rand_u8 = [&](size_t n) {
        std::vector<uint8_t> v(n);
        for (auto& b : v) b = (uint8_t)(rng() & 0xFF);
        return v;
    };
    auto make_rand_f16 = [&](size_t n, std::uniform_real_distribution<float>& dist) {
        std::vector<__half> h(n);
        for (auto& x : h) x = __float2half(dist(rng));
        std::vector<uint8_t> v(n * sizeof(__half));
        std::memcpy(v.data(), h.data(), v.size());
        return v;
    };

    for (int l = 0; l < num_layers; ++l) {
        std::string p = "model.llm.layers." + std::to_string(l) + ".mlp.experts.";
        blobs.push_back({p + "w13_q3_lo", "U8", {E, 2 * inter, D / 4}, make_rand_u8((size_t)E * (2 * inter) * (D / 4))});
        blobs.push_back({p + "w13_q3_hi", "U8", {E, 2 * inter, D / 8}, make_rand_u8((size_t)E * (2 * inter) * (D / 8))});
        blobs.push_back({p + "w13_q3_scale", "F16", {E, 2 * inter, D / 64}, make_rand_f16((size_t)E * (2 * inter) * (D / 64), sdist)});
        blobs.push_back({p + "w13_q3_min", "F16", {E, 2 * inter, D / 64}, make_rand_f16((size_t)E * (2 * inter) * (D / 64), mdist)});
        blobs.push_back({p + "w2_q3_lo", "U8", {E, D, inter / 4}, make_rand_u8((size_t)E * D * (inter / 4))});
        blobs.push_back({p + "w2_q3_hi", "U8", {E, D, inter / 8}, make_rand_u8((size_t)E * D * (inter / 8))});
        blobs.push_back({p + "w2_q3_scale", "F16", {E, D, inter / 64}, make_rand_f16((size_t)E * D * (inter / 64), sdist)});
        blobs.push_back({p + "w2_q3_min", "F16", {E, D, inter / 64}, make_rand_f16((size_t)E * D * (inter / 64), mdist)});
    }
    {
        std::string hdr = "{";
        size_t off = 0;
        for (size_t i = 0; i < blobs.size(); ++i) {
            if (i > 0) hdr += ",";
            hdr += "\"" + blobs[i].name + "\":{\"dtype\":\"" + blobs[i].dtype + "\",\"shape\":[";
            for (size_t j = 0; j < blobs[i].shape.size(); ++j) {
                if (j > 0) hdr += ",";
                hdr += std::to_string(blobs[i].shape[j]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + blobs[i].data.size()) + "]}";
            off += blobs[i].data.size();
        }
        hdr += "}";
        std::ofstream f(st_path, std::ios::binary);
        uint64_t hlen = hdr.size();
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), (std::streamsize)hdr.size());
        for (const auto& b : blobs) f.write(reinterpret_cast<const char*>(b.data.data()), (std::streamsize)b.data.size());
    }

    SafetensorsFile st;
    st.open(st_path);
    ::unlink(st_path.c_str());

    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    CHECK_CUDA_TEST(cudaStreamCreate(&stream));
    cublasCreate(&cublas);
    cublasSetStream(cublas, stream);

    // Prepare inputs, routing (all 8 experts active in every 16-token chunk, with expert 0 getting > micro tokens
    // across the 64-token mega-batch to exercise M > max_T_ slicing!), AttnRes queries, norms, and SConv weights.
    std::vector<__nv_bfloat16> h_x0((size_t)mega_T * D);
    for (auto& v : h_x0) v = __float2bfloat16(xdist(rng));

    std::vector<std::vector<int32_t>> h_ids(num_visits, std::vector<int32_t>((size_t)mega_T * K));
    std::vector<std::vector<float>> h_wts(num_visits, std::vector<float>((size_t)mega_T * K));
    for (int v = 0; v < num_visits; ++v) {
        for (int t = 0; t < mega_T; ++t) {
            // Ensure every 16-token micro-chunk hits all 8 experts AND expert 0 gets >= 24 tokens (> micro=16)
            int e0 = (t % 2 == 0) ? 0 : ((t + v) % E);
            int e1 = (t + 1 + v) % E;
            if (e1 == e0) e1 = (e0 + 1) % E;
            h_ids[v][t * K + 0] = e0;
            h_ids[v][t * K + 1] = e1;
            h_wts[v][t * K + 0] = 0.6f;
            h_wts[v][t * K + 1] = 0.4f;
        }
    }

    std::vector<__nv_bfloat16> h_sconv_w((size_t)num_layers * D * 4);
    for (auto& v : h_sconv_w) v = __float2bfloat16(xdist(rng) * 0.5f);
    std::vector<__nv_bfloat16> h_norm_w((size_t)num_layers * D);
    for (auto& v : h_norm_w) v = __float2bfloat16(1.0f + 0.1f * xdist(rng));
    std::vector<float> h_queries((size_t)num_layers * D);
    for (auto& v : h_queries) v = xdist(rng) / std::sqrt((float)D);

    // Constrain VRAM to 4/32 slots deterministically and bound RAM LRU to ~11/32 slots
    // (< 32 experts -> forces Tier-3 NVMe paging when breadth-first thrashes across chunks).
    const double ram_cap_gb = 0.00046; // ~10-11 slots

    auto init_tm = [&](ink::MoeTierManager& tm) {
        tm.set_max_vram_slots(4);
        tm.register_layers(&st, num_layers, E, D, inter, K, micro, gate_cap, up_cap, 1, 3, 2);
        tm.finalize_allocations(0.0, ram_cap_gb, 4, 0, stream);
        EXPECT_TRUE(tm.active());
        EXPECT_TRUE(tm.num_vram_slots() == 4);
        EXPECT_TRUE(tm.bounded_ram_mode());
        EXPECT_TRUE(tm.num_ram_slots() > 0 && tm.num_ram_slots() < num_layers * E);
    };

    // Shared GPU weights + scratch (sized for micro=16 for d_ex/egu/ea/ed, just like Inkling2Model!)
    __nv_bfloat16 *d_sconv_w = nullptr, *d_norm_w = nullptr;
    float* d_queries = nullptr;
    __nv_bfloat16 *d_w13 = nullptr, *d_w2 = nullptr, *d_ex = nullptr, *d_egu = nullptr, *d_ea = nullptr, *d_ed = nullptr;
    float* d_act = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_sconv_w, h_sconv_w.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_norm_w, h_norm_w.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_queries, h_queries.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMemcpy(d_sconv_w, h_sconv_w.data(), h_sconv_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_norm_w, h_norm_w.data(), h_norm_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_queries, h_queries.data(), h_queries.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMalloc(&d_w13, (size_t)(2 * inter) * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_w2, (size_t)D * inter * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ex, (size_t)micro * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_egu, (size_t)(micro + 16) * 2 * inter * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ea, (size_t)micro * inter * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ed, (size_t)(micro + 16) * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA_TEST(cudaMalloc(&d_act, (size_t)micro * K * inter * sizeof(float)));

    std::vector<int32_t*> d_ids_v(num_visits, nullptr);
    std::vector<float*> d_wts_v(num_visits, nullptr);
    for (int v = 0; v < num_visits; ++v) {
        CHECK_CUDA_TEST(cudaMalloc(&d_ids_v[v], (size_t)mega_T * K * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_wts_v[v], (size_t)mega_T * K * sizeof(float)));
        CHECK_CUDA_TEST(cudaMemcpy(d_ids_v[v], h_ids[v].data(), (size_t)mega_T * K * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wts_v[v], h_wts[v].data(), (size_t)mega_T * K * sizeof(float), cudaMemcpyHostToDevice));
    }

    // --- 1. Breadth-First baseline: 4 micro-chunks of 16 through all 6 visits ---
    ink::MoeTierManager tm_bf;
    init_tm(tm_bf);
    tm_bf.reset_stats();

    std::vector<__nv_bfloat16> bf_final((size_t)mega_T * D);
    std::vector<__nv_bfloat16> bf_sconv_states((size_t)num_visits * 3 * D);
    {
        __nv_bfloat16 *d_stack = nullptr, *d_mlp_in = nullptr, *d_mlp_raw = nullptr, *d_cs = nullptr;
        float* d_of32 = nullptr;
        int32_t* d_etok = nullptr;
        float* d_egam = nullptr;
        const int max_blk = 4;
        const int st_stride = micro * D;
        CHECK_CUDA_TEST(cudaMalloc(&d_stack, (size_t)max_blk * st_stride * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_mlp_in, (size_t)micro * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_mlp_raw, (size_t)micro * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_cs, (size_t)num_visits * 3 * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMemset(d_cs, 0, (size_t)num_visits * 3 * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_of32, (size_t)micro * D * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_etok, (size_t)micro * K * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_egam, (size_t)micro * K * sizeof(float)));

        for (int c = 0; c < mega_T; c += micro) {
            CHECK_CUDA_TEST(cudaMemcpyAsync(d_stack, h_x0.data() + (size_t)c * D,
                                            (size_t)micro * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
            int num_blocks = 0;
            for (int v = 0; v < num_visits; ++v) {
                int l = visits[v].first;
                bool first = (v == 0 || v == 1 || v == 3 || v == 5);
                __nv_bfloat16* partial = d_stack + (size_t)num_blocks * st_stride;
                ink::launch_attn_res(d_stack, num_blocks, st_stride, partial, nullptr,
                                     d_queries + (size_t)l * D, 1, d_norm_w + (size_t)l * D,
                                     d_mlp_in, nullptr, micro, D, eps, stream);
                tm_bf.execute_layer_moe(
                    l, d_mlp_in, d_ids_v[v] + (size_t)c * K, d_wts_v[v] + (size_t)c * K,
                    d_etok, d_egam, d_act, d_of32, d_mlp_raw,
                    d_w13, d_w2, d_ex, d_egu, d_ea, d_ed, micro, cublas, stream);
                __nv_bfloat16* cs = d_cs + (size_t)v * 3 * D;
                if (first && num_blocks + 1 < max_blk) {
                    num_blocks += 1;
                    __nv_bfloat16* new_part = d_stack + (size_t)num_blocks * st_stride;
                    ink::launch_sconv_static(d_mlp_raw, d_sconv_w + (size_t)l * D * 4, cs, new_part, micro, D, stream, nullptr, partial, nullptr);
                } else {
                    ink::launch_sconv_static(d_mlp_raw, d_sconv_w + (size_t)l * D * 4, cs, partial, micro, D, stream, nullptr, partial, nullptr);
                }
            }
            CHECK_CUDA_TEST(cudaMemcpyAsync(bf_final.data() + (size_t)c * D,
                                            d_stack + (size_t)num_blocks * st_stride,
                                            (size_t)micro * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        }
        CHECK_CUDA_TEST(cudaMemcpyAsync(bf_sconv_states.data(), d_cs,
                                        bf_sconv_states.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_TEST(cudaStreamSynchronize(stream));
        cudaFree(d_stack); cudaFree(d_mlp_in); cudaFree(d_mlp_raw); cudaFree(d_cs);
        cudaFree(d_of32); cudaFree(d_etok); cudaFree(d_egam);
    }
    const auto bf_stats = tm_bf.stats();
    tm_bf.release();

    // --- 2. Depth-First Mega-Batch: 1 mega-batch of 64 tokens through all 6 visits ---
    ink::MoeTierManager tm_df;
    init_tm(tm_df);
    tm_df.reset_stats();

    std::vector<__nv_bfloat16> df_final((size_t)mega_T * D);
    std::vector<__nv_bfloat16> df_sconv_states((size_t)num_visits * 3 * D);
    {
        __nv_bfloat16 *d_stack = nullptr, *d_mlp_in = nullptr, *d_cs = nullptr;
        float* d_of32 = nullptr;
        int32_t* d_etok = nullptr;
        float* d_egam = nullptr;
        const int max_blk = 4;
        const int mega_stride = mega_T * D;
        CHECK_CUDA_TEST(cudaMalloc(&d_stack, (size_t)max_blk * mega_stride * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_mlp_in, (size_t)mega_T * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_cs, (size_t)num_visits * 3 * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMemset(d_cs, 0, (size_t)num_visits * 3 * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_of32, (size_t)mega_T * D * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_etok, (size_t)mega_T * K * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_egam, (size_t)mega_T * K * sizeof(float)));

        CHECK_CUDA_TEST(cudaMemcpyAsync(d_stack, h_x0.data(),
                                        (size_t)mega_T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        int num_blocks = 0;
        for (int v = 0; v < num_visits; ++v) {
            int l = visits[v].first;
            bool first = (v == 0 || v == 1 || v == 3 || v == 5);
            // Step A: AttnRes per micro-chunk with mega_stride
            for (int c = 0; c < mega_T; c += micro) {
                __nv_bfloat16* stack_c = d_stack + (size_t)c * D;
                __nv_bfloat16* partial_c = stack_c + (size_t)num_blocks * mega_stride;
                ink::launch_attn_res(stack_c, num_blocks, mega_stride, partial_c, nullptr,
                                     d_queries + (size_t)l * D, 1, d_norm_w + (size_t)l * D,
                                     d_mlp_in + (size_t)c * D, nullptr, micro, D, eps, stream);
            }
            // Step B: Depth-First 3-tier MoE ONCE for all mega_T tokens (aliasing d_out = d_mlp_in)
            tm_df.execute_layer_moe(
                l, d_mlp_in, d_ids_v[v], d_wts_v[v],
                d_etok, d_egam, d_act, d_of32, d_mlp_in,
                d_w13, d_w2, d_ex, d_egu, d_ea, d_ed, mega_T, cublas, stream);
            // Step C: Post-MLP SConv + residual across all mega_T tokens
            __nv_bfloat16* cs = d_cs + (size_t)v * 3 * D;
            __nv_bfloat16* prev_part = d_stack + (size_t)num_blocks * mega_stride;
            if (first && num_blocks + 1 < max_blk) {
                num_blocks += 1;
                __nv_bfloat16* new_part = d_stack + (size_t)num_blocks * mega_stride;
                ink::launch_sconv_static(d_mlp_in, d_sconv_w + (size_t)l * D * 4, cs, new_part, mega_T, D, stream, nullptr, prev_part, nullptr);
            } else {
                ink::launch_sconv_static(d_mlp_in, d_sconv_w + (size_t)l * D * 4, cs, prev_part, mega_T, D, stream, nullptr, prev_part, nullptr);
            }
        }
        CHECK_CUDA_TEST(cudaMemcpyAsync(df_final.data(), d_stack + (size_t)num_blocks * mega_stride,
                                        (size_t)mega_T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_TEST(cudaMemcpyAsync(df_sconv_states.data(), d_cs,
                                        df_sconv_states.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA_TEST(cudaStreamSynchronize(stream));
        cudaFree(d_stack); cudaFree(d_mlp_in); cudaFree(d_cs);
        cudaFree(d_of32); cudaFree(d_etok); cudaFree(d_egam);
    }
    const auto df_stats = tm_df.stats();

    // 3. Verify numerical parity across ALL hidden states & SConv states!
    float max_h_err = 0.0f, max_h_abs = 0.0f;
    for (size_t i = 0; i < bf_final.size(); ++i) {
        float bv = __bfloat162float(bf_final[i]);
        float dv = __bfloat162float(df_final[i]);
        max_h_abs = std::max(max_h_abs, std::fabs(bv));
        max_h_err = std::max(max_h_err, std::fabs(bv - dv));
    }
    float max_cs_err = 0.0f;
    for (size_t i = 0; i < bf_sconv_states.size(); ++i) {
        max_cs_err = std::max(max_cs_err, std::fabs(__bfloat162float(bf_sconv_states[i]) - __bfloat162float(df_sconv_states[i])));
    }
    printf("  [tier-df] max_h_err=%.6f (max_abs=%.3f) max_cs_err=%.6f | BF calls=%llu pcie=%llu ram_miss=%llu | DF calls=%llu pcie=%llu ram_miss=%llu (%.2fx fewer pcie, %.2fx fewer ram_miss) | warm vram=%d/%d ram=%d/%d\n",
           max_h_err, max_h_abs, max_cs_err,
           (unsigned long long)bf_stats.total_expert_calls,
           (unsigned long long)bf_stats.pcie_streams,
           (unsigned long long)bf_stats.ram_lru_misses,
           (unsigned long long)df_stats.total_expert_calls,
           (unsigned long long)df_stats.pcie_streams,
           (unsigned long long)df_stats.ram_lru_misses,
           df_stats.pcie_streams ? ((double)bf_stats.pcie_streams / (double)df_stats.pcie_streams) : 0.0,
           df_stats.ram_lru_misses ? ((double)bf_stats.ram_lru_misses / (double)df_stats.ram_lru_misses) : 0.0,
           tm_df.populated_vram_slots(), tm_df.num_vram_slots(),
           tm_df.populated_ram_slots(), tm_df.num_ram_slots());

    EXPECT_TRUE(max_h_err < 2e-2f);
    EXPECT_TRUE(max_cs_err < 2e-2f);

    // 4. Verify ~4x reduction in expert calls, PCIe streams, and Tier-3 NVMe->RAM LRU misses!
    EXPECT_TRUE(bf_stats.total_expert_calls == df_stats.total_expert_calls * 4);
    EXPECT_TRUE(df_stats.pcie_streams > 0);
    EXPECT_TRUE(df_stats.pcie_streams * 3 <= bf_stats.pcie_streams);
    EXPECT_TRUE(df_stats.ram_lru_misses > 0);
    EXPECT_TRUE(df_stats.ram_lru_misses * 3 <= bf_stats.ram_lru_misses);

    // 5. Verify VRAM and RAM LRU pools remain populated for immediate fast decode!
    EXPECT_TRUE(tm_df.populated_vram_slots() == tm_df.num_vram_slots());
    EXPECT_TRUE(tm_df.populated_ram_slots() == tm_df.num_ram_slots());

    for (int v = 0; v < num_visits; ++v) {
        cudaFree(d_ids_v[v]);
        cudaFree(d_wts_v[v]);
    }
    cudaFree(d_sconv_w); cudaFree(d_norm_w); cudaFree(d_queries);
    cudaFree(d_w13); cudaFree(d_w2); cudaFree(d_ex); cudaFree(d_egu); cudaFree(d_ea); cudaFree(d_ed); cudaFree(d_act);
    cublasDestroy(cublas);
    cudaStreamDestroy(stream);
}

static void test_shared_prefix_cascade_attention_parity() {
    int dev = 0;
    cudaDeviceProp prop{};
    CHECK_CUDA_TEST(cudaGetDevice(&dev));
    CHECK_CUDA_TEST(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 9) {
        g_skipped++;
        return;
    }

    const int n_kv_heads = 8;
    const int n_heads = 24;
    const int head_dim = 128;
    const int rel_extent = 128;
    const int shared_pages = 8;
    const int priv_pages_per_slot = 4;
    const int max_blocks_per_seq = shared_pages + priv_pages_per_slot;
    const int num_slots = 8;
    const int total_phys_blocks = shared_pages + num_slots * priv_pages_per_slot;
    const int total_kv_rows = total_phys_blocks * 64;

    std::vector<int32_t> h_bt(num_slots * max_blocks_per_seq, 0);
    for (int s = 0; s < num_slots; ++s) {
        for (int p = 0; p < shared_pages; ++p) h_bt[s * max_blocks_per_seq + p] = p;
        for (int p = 0; p < priv_pages_per_slot; ++p) {
            h_bt[s * max_blocks_per_seq + shared_pages + p] = shared_pages + s * priv_pages_per_slot + p;
        }
    }

    std::vector<uint8_t> h_k_fp8((size_t)total_kv_rows * n_kv_heads * head_dim);
    std::vector<uint8_t> h_v_fp8((size_t)total_kv_rows * n_kv_heads * head_dim);
    std::vector<float> h_ks((size_t)total_kv_rows * n_kv_heads);
    std::vector<float> h_vs((size_t)total_kv_rows * n_kv_heads);
    for (size_t i = 0; i < h_ks.size(); ++i) {
        h_ks[i] = 0.015f + 0.005f * sinf(0.11f * (float)i);
        h_vs[i] = 0.015f + 0.005f * cosf(0.07f * (float)i);
    }
    for (size_t i = 0; i < h_k_fp8.size(); ++i) {
        float fk = 12.0f * sinf(0.031f * (float)(i & 16383));
        float fv = 12.0f * cosf(0.029f * (float)(i & 16383));
        h_k_fp8[i] = (uint8_t)__nv_cvt_float_to_fp8(fk, __NV_SATFINITE, __NV_E4M3);
        h_v_fp8[i] = (uint8_t)__nv_cvt_float_to_fp8(fv, __NV_SATFINITE, __NV_E4M3);
    }

    uint8_t *d_k_fp8 = nullptr, *d_v_fp8 = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr, *d_split = nullptr;
    int32_t *d_bt = nullptr, *d_spages = nullptr;
    const size_t split_slots = 4096;
    CHECK_CUDA_TEST(cudaMalloc(&d_k_fp8, h_k_fp8.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_v_fp8, h_v_fp8.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_vs, h_vs.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_bt, h_bt.size() * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_spages, sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_split, split_slots * n_heads * (head_dim + 2) * sizeof(float)));
    CHECK_CUDA_TEST(cudaMemcpy(d_k_fp8, h_k_fp8.data(), h_k_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_v_fp8, h_v_fp8.data(), h_v_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_spages, &shared_pages, sizeof(int32_t), cudaMemcpyHostToDevice));

    {
        const int B = 8;
        const int L = 8;
        const int T = B * L;
        std::vector<int32_t> h_slots(B), h_pos(B);
        for (int b = 0; b < B; ++b) {
            h_slots[b] = b;
            h_pos[b] = shared_pages * 64 + rel_extent + 8 + b * 7;
        }
        std::vector<__nv_bfloat16> h_q(T * n_heads * head_dim);
        std::vector<__nv_bfloat16> h_rel(T * n_heads * rel_extent);
        std::vector<__nv_bfloat16> h_gate(T * n_heads * head_dim);
        std::vector<__nv_bfloat16> h_sinks(T * n_heads);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2bfloat16(0.35f * sinf(0.017f * (float)i));
        for (size_t i = 0; i < h_rel.size(); ++i) h_rel[i] = __float2bfloat16(0.25f * cosf(0.023f * (float)i));
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = __float2bfloat16(0.4f * sinf(0.013f * (float)i));
        for (size_t i = 0; i < h_sinks.size(); ++i) h_sinks[i] = __float2bfloat16(-0.5f + 0.3f * cosf(0.19f * (float)i));

        __nv_bfloat16 *d_q, *d_rel, *d_gate, *d_sinks, *d_out_ref, *d_out_cas;
        int32_t *d_slots, *d_pos;
        CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_rel, h_rel.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_gate, h_gate.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_sinks, h_sinks.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_cas, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_slots, B * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_pos, B * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_slots, h_slots.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_pos, h_pos.data(), B * sizeof(int32_t), cudaMemcpyHostToDevice));

        ink::launch_attention_batch_verify(
            d_q, nullptr, nullptr, d_rel, d_gate, d_sinks, d_out_ref,
            d_slots, d_pos, B, L, 0, false, 0, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
            d_k_fp8, d_v_fp8, d_ks, d_vs, d_split, d_bt, max_blocks_per_seq,
            nullptr, nullptr, nullptr, false, split_slots);
        ink::launch_attention_batch_verify(
            d_q, nullptr, nullptr, d_rel, d_gate, d_sinks, d_out_cas,
            d_slots, d_pos, B, L, 0, false, 0, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
            d_k_fp8, d_v_fp8, d_ks, d_vs, d_split, d_bt, max_blocks_per_seq,
            nullptr, nullptr, d_spages, true, split_slots);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> oref(h_q.size()), ocas(h_q.size());
        CHECK_CUDA_TEST(cudaMemcpy(oref.data(), d_out_ref, h_q.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(ocas.data(), d_out_cas, h_q.size() * 2, cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (size_t i = 0; i < oref.size(); ++i) {
            max_diff = std::max(max_diff, fabsf(__bfloat162float(oref[i]) - __bfloat162float(ocas[i])));
        }
        EXPECT_TRUE(max_diff < 1.5e-2f);

        cudaFree(d_q); cudaFree(d_rel); cudaFree(d_gate); cudaFree(d_sinks);
        cudaFree(d_out_ref); cudaFree(d_out_cas); cudaFree(d_slots); cudaFree(d_pos);
    }

    {
        const int B_slots = 7;
        const int tok_per_slot = 35;
        const int total_T = B_slots * tok_per_slot;
        std::vector<int32_t> h_tok_slots(total_T), h_tok_pos(total_T);
        for (int s = 0; s < B_slots; ++s) {
            for (int j = 0; j < tok_per_slot; ++j) {
                int idx = s * tok_per_slot + j;
                h_tok_slots[idx] = s + 1;
                h_tok_pos[idx] = shared_pages * 64 + rel_extent + 4 + j;
            }
        }
        std::vector<__nv_bfloat16> h_q(total_T * n_heads * head_dim);
        std::vector<__nv_bfloat16> h_rel(total_T * n_heads * rel_extent);
        std::vector<__nv_bfloat16> h_gate(total_T * n_heads * head_dim);
        std::vector<__nv_bfloat16> h_sinks(total_T * n_heads);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2bfloat16(0.35f * cosf(0.019f * (float)(i & 65535)));
        for (size_t i = 0; i < h_rel.size(); ++i) h_rel[i] = __float2bfloat16(0.25f * sinf(0.027f * (float)(i & 65535)));
        for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = __float2bfloat16(0.4f * cosf(0.011f * (float)(i & 65535)));
        for (size_t i = 0; i < h_sinks.size(); ++i) h_sinks[i] = __float2bfloat16(-0.4f + 0.25f * sinf(0.17f * (float)i));

        __nv_bfloat16 *d_q, *d_rel, *d_gate, *d_sinks, *d_out_ref, *d_out_cas;
        int32_t *d_slots, *d_pos;
        CHECK_CUDA_TEST(cudaMalloc(&d_q, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_rel, h_rel.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_gate, h_gate.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_sinks, h_sinks.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_ref, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_cas, h_q.size() * 2));
        CHECK_CUDA_TEST(cudaMalloc(&d_slots, total_T * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_pos, total_T * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_rel, h_rel.data(), h_rel.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_sinks, h_sinks.data(), h_sinks.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_slots, h_tok_slots.data(), total_T * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_pos, h_tok_pos.data(), total_T * sizeof(int32_t), cudaMemcpyHostToDevice));

        ink::launch_attention_batched(
            d_q, nullptr, nullptr, d_rel, d_gate, d_sinks, d_out_ref,
            d_slots, d_pos, total_T, 0, false, 0, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
            d_k_fp8, d_v_fp8, d_ks, d_vs, d_bt, max_blocks_per_seq,
            nullptr, 0, 0);
        ink::launch_attention_batched(
            d_q, nullptr, nullptr, d_rel, d_gate, d_sinks, d_out_cas,
            d_slots, d_pos, total_T, 0, false, 0, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
            d_k_fp8, d_v_fp8, d_ks, d_vs, d_bt, max_blocks_per_seq,
            d_split, split_slots, shared_pages);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> oref(h_q.size()), ocas(h_q.size());
        CHECK_CUDA_TEST(cudaMemcpy(oref.data(), d_out_ref, h_q.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(ocas.data(), d_out_cas, h_q.size() * 2, cudaMemcpyDeviceToHost));
        float max_diff = 0.0f;
        for (size_t i = 0; i < oref.size(); ++i) {
            max_diff = std::max(max_diff, fabsf(__bfloat162float(oref[i]) - __bfloat162float(ocas[i])));
        }
        EXPECT_TRUE(max_diff < 1.5e-2f);

        cudaFree(d_q); cudaFree(d_rel); cudaFree(d_gate); cudaFree(d_sinks);
        cudaFree(d_out_ref); cudaFree(d_out_cas); cudaFree(d_slots); cudaFree(d_pos);
    }

    cudaFree(d_k_fp8); cudaFree(d_v_fp8); cudaFree(d_ks); cudaFree(d_vs);
    cudaFree(d_bt); cudaFree(d_spages); cudaFree(d_split);
}

// ---------------------------------------------------------------------------
// SealKV INT4+BMS (--kv-int4) parity: prep (lead + seal16 + tail, unsealed
// decode/verify, batched, batch-verify) + attention (tiled prefill, split-K
// decode/verify, batched, batch-verify) against an FP32 reference computed on
// the unquantized (clipped K / RMS-normalised V) cache.
// ---------------------------------------------------------------------------
namespace sealkv_test {

constexpr int kH = 6;
constexpr int kKVH = 2;
constexpr int kHD = 128;
constexpr int kDRel = 16;
constexpr int kRel = 64;
constexpr float kQkClip = 4.0f;
constexpr float kRelClip = 2.0f;
constexpr float kLogFloor = 16.0f;
constexpr float kLogAlpha = 0.1f;
constexpr float kEps = 1e-6f;

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    float uni() {  // [-1, 1)
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return (float)((s >> 40) & 0xFFFFFFu) / 8388608.0f - 1.0f;
    }
};

struct Seq {
    std::vector<float> k, v;  // [pos, kKVH, kHD] processed (clipped K, rms-normed V)
    void ensure(int n) {
        size_t need = (size_t)n * kKVH * kHD;
        if (k.size() < need) { k.resize(need, 0.0f); v.resize(need, 0.0f); }
    }
};

struct Metrics {
    double cos = 0.0;
    double min_row_cos = 1.0;
    double max_abs = 0.0;
    double q_rel_err = 0.0;
    double r_rel_err = 0.0;
    bool finite = true;
};

static float bf(float x) { return __bfloat162float(__float2bfloat16(x)); }

static float tau_of(int pos) {
    float ratio = std::max(1.0f, (float)(pos + 1) / kLogFloor);
    return 1.0f + kLogAlpha * std::log(ratio);
}

// Append processed K/V rows (bf16 inputs) for one token at `pos`.
static void host_kv_append(Seq& sq, const __nv_bfloat16* k_row, const __nv_bfloat16* v_row, int pos) {
    sq.ensure(pos + 1);
    for (int h = 0; h < kKVH; ++h) {
        const __nv_bfloat16* kr = k_row + (size_t)h * kHD;
        const __nv_bfloat16* vr = v_row + (size_t)h * kHD;
        double ks = 0.0, vs = 0.0;
        for (int d = 0; d < kHD; ++d) {
            float kf = __bfloat162float(kr[d]);
            float vf = __bfloat162float(vr[d]);
            ks += (double)kf * kf;
            vs += (double)vf * vf;
        }
        float k_sc = std::min(1.0f, kQkClip / ((float)std::sqrt(ks) + 1e-6f));
        float v_rstd = 1.0f / std::sqrt((float)(vs / kHD) + kEps);
        float* kd = sq.k.data() + ((size_t)pos * kKVH + h) * kHD;
        float* vd = sq.v.data() + ((size_t)pos * kKVH + h) * kHD;
        for (int d = 0; d < kHD; ++d) {
            kd[d] = __bfloat162float(kr[d]) * k_sc;
            vd[d] = __bfloat162float(vr[d]) * v_rstd;
        }
    }
}

// Expected Q/R after prep (clip, scale, log-scaling) for one token at `pos`.
static void host_qr_prep(const __nv_bfloat16* q_row, const __nv_bfloat16* r_row,
                         const std::vector<__nv_bfloat16>& qs, const std::vector<__nv_bfloat16>& rs,
                         int pos, float* q_out, float* r_out) {
    float tau = tau_of(pos);
    for (int h = 0; h < kH; ++h) {
        double ss = 0.0;
        float tmp[kHD];
        for (int d = 0; d < kHD; ++d) {
            tmp[d] = __bfloat162float(q_row[h * kHD + d]) * __bfloat162float(qs[h * kHD + d]);
            ss += (double)tmp[d] * tmp[d];
        }
        float sc = std::min(1.0f, kQkClip / ((float)std::sqrt(ss) + 1e-6f)) * tau;
        for (int d = 0; d < kHD; ++d) q_out[h * kHD + d] = tmp[d] * sc;
        double rss = 0.0;
        float rt[kDRel];
        for (int d = 0; d < kDRel; ++d) {
            rt[d] = __bfloat162float(r_row[h * kDRel + d]) * __bfloat162float(rs[h * kDRel + d]);
            rss += (double)rt[d] * rt[d];
        }
        float rsc = std::min(1.0f, kRelClip / ((float)std::sqrt(rss) + 1e-6f)) * tau;
        for (int d = 0; d < kDRel; ++d) r_out[h * kDRel + d] = rt[d] * rsc;
    }
}

// FP32 reference for one (token, head) row of global attention with sink + sigmoid gate.
static void host_attn_row(const float* q, const Seq& sq, int kvh, int q_pos,
                          const __nv_bfloat16* rel, const __nv_bfloat16* gate, float sink, float* out) {
    const float inv_sqrt_d = 1.0f / std::sqrt((float)kHD);
    std::vector<double> sc((size_t)q_pos + 1);
    double m = sink;
    for (int kp = 0; kp <= q_pos; ++kp) {
        const float* kr = sq.k.data() + ((size_t)kp * kKVH + kvh) * kHD;
        double dot = 0.0;
        for (int d = 0; d < kHD; ++d) dot += (double)q[d] * kr[d];
        dot *= inv_sqrt_d;
        int dist = q_pos - kp;
        if (dist < kRel) dot += __bfloat162float(rel[dist]);
        sc[kp] = dot;
        m = std::max(m, dot);
    }
    double l = std::exp((double)sink - m);
    std::vector<double> acc(kHD, 0.0);
    for (int kp = 0; kp <= q_pos; ++kp) {
        double p = std::exp(sc[kp] - m);
        l += p;
        const float* vr = sq.v.data() + ((size_t)kp * kKVH + kvh) * kHD;
        for (int d = 0; d < kHD; ++d) acc[d] += p * vr[d];
    }
    for (int d = 0; d < kHD; ++d) {
        double g = 1.0 / (1.0 + std::exp(-(double)__bfloat162float(gate[d])));
        out[d] = (float)(acc[d] / l * g);
    }
}

struct Bufs {
    ink::SealKvPointers kv{};
    __nv_bfloat16 *Q = nullptr, *R = nullptr, *K = nullptr, *V = nullptr;
    __nv_bfloat16 *qs = nullptr, *rs = nullptr, *rel = nullptr, *gate = nullptr, *sinks = nullptr, *out = nullptr;
    float* split = nullptr;
    int32_t *bt = nullptr, *dpos = nullptr, *slots = nullptr, *posv = nullptr;
    std::vector<void*> all;
    ~Bufs() { for (void* p : all) cudaFree(p); }
    template <typename T> cudaError_t alloc(T** p, size_t bytes, int fill) {
        cudaError_t e = cudaMalloc((void**)p, bytes);
        if (e != cudaSuccess) return e;
        all.push_back((void*)*p);
        return cudaMemset(*p, fill, bytes);
    }
};

// Collect cos / max-abs between device output rows and reference rows.
static void accumulate(const std::vector<__nv_bfloat16>& got, const std::vector<float>& ref, int rows, Metrics& m) {
    double dot = 0.0, ng = 0.0, nr = 0.0;
    for (int r = 0; r < rows; ++r) {
        double rd = 0.0, rg = 0.0, rr = 0.0;
        for (int d = 0; d < kHD; ++d) {
            double g = __bfloat162float(got[(size_t)r * kHD + d]);
            double f = ref[(size_t)r * kHD + d];
            if (!std::isfinite(g)) m.finite = false;
            m.max_abs = std::max(m.max_abs, std::fabs(g - f));
            rd += g * f; rg += g * g; rr += f * f;
        }
        dot += rd; ng += rg; nr += rr;
        double rc = rd / (std::sqrt(rg * rr) + 1e-30);
        m.min_row_cos = std::min(m.min_row_cos, rc);
    }
    m.cos = dot / (std::sqrt(ng * nr) + 1e-30);
}

}  // namespace sealkv_test

static void test_sealkv_int4_bms_parity() {
    using namespace sealkv_test;
    const int num_phys = 8;
    const int max_tok = 96;
    const int max_blocks_per_seq = 2;
    const size_t kv_dim = (size_t)kKVH * kHD;
    const size_t total_pos = (size_t)num_phys * 64;
    const size_t total_sb = (size_t)num_phys * 4;

    Bufs b;
    // Caches start as 0x7F7F (FP16 NaN scales / garbage nibbles): any read of a
    // position the prep kernels did not write shows up as a non-finite output.
    CHECK_CUDA_TEST(b.alloc(&b.kv.k_cache, total_pos * kv_dim / 2, 0x7F));
    CHECK_CUDA_TEST(b.alloc(&b.kv.v_cache, total_pos * kv_dim / 2, 0x7F));
    CHECK_CUDA_TEST(b.alloc(&b.kv.k_scale, total_pos * kKVH * sizeof(__half), 0x7F));
    CHECK_CUDA_TEST(b.alloc(&b.kv.v_scale, total_pos * kKVH * sizeof(__half), 0x7F));
    CHECK_CUDA_TEST(b.alloc(&b.kv.k_mu, total_sb * kv_dim / 2, 0x7F));
    CHECK_CUDA_TEST(b.alloc(&b.kv.v_mu, total_sb * kv_dim / 2, 0x7F));
    CHECK_CUDA_TEST(b.alloc(&b.kv.k_mu_scale, total_sb * kKVH * sizeof(__half), 0x7F));
    CHECK_CUDA_TEST(b.alloc(&b.kv.v_mu_scale, total_sb * kKVH * sizeof(__half), 0x7F));
    CHECK_CUDA_TEST(b.alloc(&b.Q, (size_t)max_tok * kH * kHD * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.R, (size_t)max_tok * kH * kDRel * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.K, (size_t)max_tok * kv_dim * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.V, (size_t)max_tok * kv_dim * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.qs, (size_t)kH * kHD * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.rs, (size_t)kH * kDRel * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.rel, (size_t)max_tok * kH * kRel * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.gate, (size_t)max_tok * kH * kHD * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.sinks, (size_t)max_tok * kH * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.out, (size_t)max_tok * kH * kHD * 2, 0));
    CHECK_CUDA_TEST(b.alloc(&b.split, (size_t)8 * kH * 32 * (kHD + 2) * sizeof(float), 0));
    CHECK_CUDA_TEST(b.alloc(&b.bt, (size_t)8 * max_blocks_per_seq * sizeof(int32_t), 0));
    CHECK_CUDA_TEST(b.alloc(&b.dpos, sizeof(int32_t), 0));
    CHECK_CUDA_TEST(b.alloc(&b.slots, (size_t)16 * sizeof(int32_t), 0));
    CHECK_CUDA_TEST(b.alloc(&b.posv, (size_t)16 * sizeof(int32_t), 0));

    Rng rng(0x5EA1C0DEULL);
    std::vector<__nv_bfloat16> h_qs((size_t)kH * kHD), h_rs((size_t)kH * kDRel);
    for (auto& x : h_qs) x = __float2bfloat16(1.0f + 0.25f * rng.uni());
    for (auto& x : h_rs) x = __float2bfloat16(1.0f + 0.25f * rng.uni());
    CHECK_CUDA_TEST(cudaMemcpy(b.qs, h_qs.data(), h_qs.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(b.rs, h_rs.data(), h_rs.size() * 2, cudaMemcpyHostToDevice));
    // Per-channel K/V bias so 16-token block means are far from zero (exercises BMS).
    std::vector<float> k_bias(kv_dim), v_bias(kv_dim);
    for (auto& x : k_bias) x = 0.8f * rng.uni();
    for (auto& x : v_bias) x = 0.8f * rng.uni();

    // Physical block tables (scrambled): seq0 -> {5, 2}, seq1 -> {0, 7}, seq2 -> {3, 6}, seq3 -> {1, 4}.
    const int32_t h_bt[8] = {5, 2, 0, 7, 3, 6, 1, 4};
    CHECK_CUDA_TEST(cudaMemcpy(b.bt, h_bt, sizeof(h_bt), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> hQ, hR, hK, hV, hRel, hGate, hSink;
    auto gen = [&](int T) {
        hQ.resize((size_t)T * kH * kHD); hR.resize((size_t)T * kH * kDRel);
        hK.resize((size_t)T * kv_dim); hV.resize((size_t)T * kv_dim);
        hRel.resize((size_t)T * kH * kRel); hGate.resize((size_t)T * kH * kHD); hSink.resize((size_t)T * kH);
        for (auto& x : hQ) x = __float2bfloat16(rng.uni());
        for (auto& x : hR) x = __float2bfloat16(rng.uni());
        for (int t = 0; t < T; ++t)
            for (size_t c = 0; c < kv_dim; ++c) {
                hK[t * kv_dim + c] = __float2bfloat16(k_bias[c] + 0.5f * rng.uni());
                hV[t * kv_dim + c] = __float2bfloat16(v_bias[c] + rng.uni());
            }
        for (auto& x : hRel) x = __float2bfloat16(0.5f * rng.uni());
        for (auto& x : hGate) x = __float2bfloat16(2.0f * rng.uni());
        for (auto& x : hSink) x = __float2bfloat16(rng.uni());
    };
    auto upload = [&](int T) -> cudaError_t {
        cudaError_t e;
        if ((e = cudaMemcpy(b.Q, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return e;
        if ((e = cudaMemcpy(b.R, hR.data(), hR.size() * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return e;
        if ((e = cudaMemcpy(b.K, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return e;
        if ((e = cudaMemcpy(b.V, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return e;
        if ((e = cudaMemcpy(b.rel, hRel.data(), hRel.size() * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return e;
        if ((e = cudaMemcpy(b.gate, hGate.data(), hGate.size() * 2, cudaMemcpyHostToDevice)) != cudaSuccess) return e;
        (void)T;
        return cudaMemcpy(b.sinks, hSink.data(), hSink.size() * 2, cudaMemcpyHostToDevice);
    };
    // Compare device-prepped Q/R with host prep; fills dQf with the device Q (as float).
    auto check_qr = [&](int T, const std::vector<int>& tok_pos, std::vector<float>& dQf, Metrics& m) -> cudaError_t {
        std::vector<__nv_bfloat16> gQ((size_t)T * kH * kHD), gR((size_t)T * kH * kDRel);
        cudaError_t e;
        if ((e = cudaMemcpy(gQ.data(), b.Q, gQ.size() * 2, cudaMemcpyDeviceToHost)) != cudaSuccess) return e;
        if ((e = cudaMemcpy(gR.data(), b.R, gR.size() * 2, cudaMemcpyDeviceToHost)) != cudaSuccess) return e;
        dQf.resize(gQ.size());
        std::vector<float> eq((size_t)kH * kHD), er((size_t)kH * kDRel);
        for (int t = 0; t < T; ++t) {
            host_qr_prep(hQ.data() + (size_t)t * kH * kHD, hR.data() + (size_t)t * kH * kDRel, h_qs, h_rs,
                         tok_pos[t], eq.data(), er.data());
            for (int i = 0; i < kH * kHD; ++i) {
                float g = __bfloat162float(gQ[(size_t)t * kH * kHD + i]);
                dQf[(size_t)t * kH * kHD + i] = g;
                m.q_rel_err = std::max(m.q_rel_err, (double)std::fabs(g - eq[i]) / (std::fabs(eq[i]) + 0.05));
            }
            for (int i = 0; i < kH * kDRel; ++i) {
                float g = __bfloat162float(gR[(size_t)t * kH * kDRel + i]);
                m.r_rel_err = std::max(m.r_rel_err, (double)std::fabs(g - er[i]) / (std::fabs(er[i]) + 0.05));
            }
        }
        return cudaSuccess;
    };
    auto ref_rows = [&](int T, const std::vector<float>& dQf, const std::vector<const Seq*>& seq_of,
                        const std::vector<int>& tok_pos, std::vector<float>& ref) {
        ref.assign((size_t)T * kH * kHD, 0.0f);
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < kH; ++h) {
                size_t row = (size_t)t * kH + h;
                host_attn_row(dQf.data() + row * kHD, *seq_of[t], h / (kH / kKVH), tok_pos[t],
                              hRel.data() + row * kRel, hGate.data() + row * kHD,
                              __bfloat162float(hSink[row]), ref.data() + row * kHD);
            }
    };
    auto check_metrics = [&](const char* tag, const Metrics& m) -> bool {
        printf("  [sealkv] %-34s cos=%.5f min_row_cos=%.5f max_abs=%.4f q_err=%.4f r_err=%.4f\n",
               tag, m.cos, m.min_row_cos, m.max_abs, m.q_rel_err, m.r_rel_err);
        return m.finite && std::isfinite(m.cos) && m.cos > 0.99 && m.min_row_cos > 0.95 &&
               m.q_rel_err < 0.02 && m.r_rel_err < 0.02;
    };

    // ---------------- single-sequence path (seq0: block table {5, 2}) ----------------
    Seq s0;
    const int32_t* bt0 = b.bt + 0;
    // One single-sequence step: prep + attention + host reference + metrics.
    auto single_step = [&](int start_pos, int T, bool use_dpos, Metrics& m) -> cudaError_t {
        gen(T);
        cudaError_t e = upload(T);
        if (e != cudaSuccess) return e;
        if (use_dpos && (e = cudaMemcpy(b.dpos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice)) != cudaSuccess) return e;
        // With d_pos the host start_pos is deliberately bogus: kernels must read the device value.
        int host_sp = use_dpos ? 0 : start_pos;
        const int32_t* dp = use_dpos ? b.dpos : nullptr;
        ink::launch_attn_prep_sealkv(b.Q, b.K, b.V, b.R, b.qs, b.rs, b.kv, host_sp, dp, T,
                                     kH, kKVH, kHD, kDRel, kQkClip, kRelClip, kLogFloor, kLogAlpha, kEps,
                                     bt0, 0, 0);
        ink::launch_attention_sealkv(b.Q, b.kv, b.rel, b.gate, b.sinks, b.out, b.split, host_sp, dp, T,
                                     kH, kKVH, kHD, kRel, bt0, 0, 0);
        if ((e = cudaDeviceSynchronize()) != cudaSuccess) return e;
        for (int t = 0; t < T; ++t)
            host_kv_append(s0, hK.data() + (size_t)t * kv_dim, hV.data() + (size_t)t * kv_dim, start_pos + t);
        std::vector<int> tok_pos(T);
        for (int t = 0; t < T; ++t) tok_pos[t] = start_pos + t;
        std::vector<float> dQf, ref;
        if ((e = check_qr(T, tok_pos, dQf, m)) != cudaSuccess) return e;
        ref_rows(T, dQf, std::vector<const Seq*>(T, &s0), tok_pos, ref);
        std::vector<__nv_bfloat16> got((size_t)T * kH * kHD);
        if ((e = cudaMemcpy(got.data(), b.out, got.size() * 2, cudaMemcpyDeviceToHost)) != cudaSuccess) return e;
        accumulate(got, ref, T * kH, m);
        return cudaSuccess;
    };

    struct Step { const char* tag; int start; int T; bool dpos; };
    const Step steps[] = {
        {"prefill T=3 (tok, split-K)", 0, 3, false},
        {"prefill sp=3 T=37 (lead+seal+tail)", 3, 37, false},
        {"prefill sp=40 T=45 (seal x block)", 40, 45, false},
        {"decode T=1 (split-K)", 85, 1, false},
        {"decode T=1 d_pos (split-K, 16 sp)", 86, 1, true},
        {"verify T=4 (split-K)", 87, 4, false},
        {"verify T=4 d_pos (split-K)", 91, 4, true},
        {"verify T=12 d_pos (tiled prefill)", 95, 12, true},
    };
    for (const Step& st : steps) {
        Metrics m;
        CHECK_CUDA_TEST(single_step(st.start, st.T, st.dpos, m));
        EXPECT_TRUE(check_metrics(st.tag, m));
    }
    // BMS sealing really happened: seq0 sub-block 1 (pos 16..31, sealed by the
    // sp=3/T=37 prefill) has a non-zero mean scale; sub-block 0 (pos 0..15, written
    // unsealed) and sub-block 2 (pos 32..39 tail, then 40..47 lead) keep a zero mean.
    {
        std::vector<__half> musc(total_sb * kKVH);
        CHECK_CUDA_TEST(cudaMemcpy(musc.data(), b.kv.k_mu_scale, musc.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        auto mu_sc = [&](int pos, int h) { return __half2float(musc[((size_t)h_bt[pos >> 6] * 4 + ((pos >> 4) & 3)) * kKVH + h]); };
        for (int h = 0; h < kKVH; ++h) {
            EXPECT_TRUE(mu_sc(0, h) == 0.0f);
            EXPECT_TRUE(mu_sc(16, h) > 0.0f);
            EXPECT_TRUE(mu_sc(32, h) == 0.0f);
            EXPECT_TRUE(mu_sc(48, h) > 0.0f);   // sealed by sp=40/T=45 (48..63)
            EXPECT_TRUE(mu_sc(64, h) > 0.0f);   // sealed across the physical block boundary (64..79)
        }
    }

    // ---------------- batched decode + batch-verify (seq1..seq3) ----------------
    Seq seqs[3];
    const int hist[3] = {16, 47, 64};
    for (int s = 0; s < 3; ++s) {
        // Build history through the single-sequence prep on this sequence's block table.
        const int32_t* bts = b.bt + (size_t)(s + 1) * max_blocks_per_seq;
        gen(hist[s]);
        CHECK_CUDA_TEST(upload(hist[s]));
        ink::launch_attn_prep_sealkv(b.Q, b.K, b.V, b.R, b.qs, b.rs, b.kv, 0, nullptr, hist[s],
                                     kH, kKVH, kHD, kDRel, kQkClip, kRelClip, kLogFloor, kLogAlpha, kEps,
                                     bts, 0, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        for (int t = 0; t < hist[s]; ++t)
            host_kv_append(seqs[s], hK.data() + (size_t)t * kv_dim, hV.data() + (size_t)t * kv_dim, t);
    }
    const int32_t* bt_pool = b.bt + max_blocks_per_seq;  // slot i -> seqs[i]
    {
        // Token order scrambled vs slot order to exercise d_slots indirection.
        const int B = 3;
        const int32_t h_slots[B] = {2, 0, 1};
        const int32_t h_pos[B] = {hist[2], hist[0], hist[1]};  // 64 (block edge), 16 (sub-block edge), 47
        CHECK_CUDA_TEST(cudaMemcpy(b.slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(b.posv, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice));
        gen(B);
        CHECK_CUDA_TEST(upload(B));
        ink::launch_attn_prep_sealkv_batched(b.Q, b.K, b.V, b.R, b.qs, b.rs, b.kv, b.slots, b.posv, B,
                                             kH, kKVH, kHD, kDRel, kQkClip, kRelClip, kLogFloor, kLogAlpha, kEps,
                                             bt_pool, max_blocks_per_seq, 0);
        ink::launch_attention_sealkv_batched(b.Q, b.kv, b.rel, b.gate, b.sinks, b.out, b.slots, b.posv, B,
                                             kH, kKVH, kHD, kRel, bt_pool, max_blocks_per_seq, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<int> tok_pos(B);
        std::vector<const Seq*> seq_of(B);
        for (int t = 0; t < B; ++t) {
            host_kv_append(seqs[h_slots[t]], hK.data() + (size_t)t * kv_dim, hV.data() + (size_t)t * kv_dim, h_pos[t]);
            tok_pos[t] = h_pos[t];
            seq_of[t] = &seqs[h_slots[t]];
        }
        Metrics m;
        std::vector<float> dQf, ref;
        CHECK_CUDA_TEST(check_qr(B, tok_pos, dQf, m));
        ref_rows(B, dQf, seq_of, tok_pos, ref);
        std::vector<__nv_bfloat16> got((size_t)B * kH * kHD);
        CHECK_CUDA_TEST(cudaMemcpy(got.data(), b.out, got.size() * 2, cudaMemcpyDeviceToHost));
        accumulate(got, ref, B * kH, m);
        EXPECT_TRUE(check_metrics("batched decode B=3", m));
    }
    {
        const int B = 2, L = 3;
        const int32_t h_slots[B] = {1, 2};
        const int32_t h_pos[B] = {hist[1] + 1, hist[2] + 1};  // 48 (sub-block edge), 65
        CHECK_CUDA_TEST(cudaMemcpy(b.slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(b.posv, h_pos, sizeof(h_pos), cudaMemcpyHostToDevice));
        gen(B * L);
        CHECK_CUDA_TEST(upload(B * L));
        ink::launch_attn_prep_sealkv_batch_verify(b.Q, b.K, b.V, b.R, b.qs, b.rs, b.kv, b.slots, b.posv, B, L,
                                                  kH, kKVH, kHD, kDRel, kQkClip, kRelClip, kLogFloor, kLogAlpha, kEps,
                                                  bt_pool, max_blocks_per_seq, 0);
        ink::launch_attention_sealkv_batch_verify(b.Q, b.kv, b.rel, b.gate, b.sinks, b.out, b.slots, b.posv, B, L,
                                                  kH, kKVH, kHD, kRel, bt_pool, max_blocks_per_seq, 0);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        std::vector<int> tok_pos(B * L);
        std::vector<const Seq*> seq_of(B * L);
        for (int bb = 0; bb < B; ++bb)
            for (int l = 0; l < L; ++l) {
                int t = bb * L + l;
                host_kv_append(seqs[h_slots[bb]], hK.data() + (size_t)t * kv_dim, hV.data() + (size_t)t * kv_dim, h_pos[bb] + l);
                tok_pos[t] = h_pos[bb] + l;
                seq_of[t] = &seqs[h_slots[bb]];
            }
        Metrics m;
        std::vector<float> dQf, ref;
        CHECK_CUDA_TEST(check_qr(B * L, tok_pos, dQf, m));
        ref_rows(B * L, dQf, seq_of, tok_pos, ref);
        std::vector<__nv_bfloat16> got((size_t)B * L * kH * kHD);
        CHECK_CUDA_TEST(cudaMemcpy(got.data(), b.out, got.size() * 2, cudaMemcpyDeviceToHost));
        accumulate(got, ref, B * L * kH, m);
        EXPECT_TRUE(check_metrics("batch-verify B=2 L=3", m));
    }
}

static float ref_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t u = (uint32_t)b;
    uint32_t sign = (u & 0x80u) << 24;
    uint32_t mag = u & 0x7Fu;
    if (mag < 8u) {
        if (mag == 0u) return std::bit_cast<float>(sign);
        uint32_t fbits = std::bit_cast<uint32_t>((float)mag * (1.0f / 512.0f));
        return std::bit_cast<float>(sign | (fbits & 0x7FFFFFFFu));
    }
    if (mag == 0x7Fu) return std::bit_cast<float>(0x7FC00000u);
    uint32_t exp = (mag >> 3) + 120u;
    uint32_t mant = (mag & 7u) << 20;
    return std::bit_cast<float>(sign | (exp << 23) | mant);
}

static void test_qwen4_moe_fp8_b128_cuda_parity() {
    constexpr int E = 16;
    constexpr int D = 2048;
    constexpr int inter = 512;
    constexpr int K = 8;
    constexpr int d_blk = D / 128;
    constexpr int inter_blk = inter / 128;

    std::mt19937 rng(4242);
    std::uniform_int_distribution<int> fp8_dist(0, 126);
    std::uniform_real_distribution<float> sc_dist(0.004f, 0.03f);
    std::uniform_real_distribution<float> x_dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_wg((size_t)E * inter * D);
    std::vector<uint8_t> h_wu((size_t)E * inter * D);
    std::vector<uint8_t> h_wd((size_t)E * D * inter);
    std::vector<float> h_wg_sc((size_t)E * inter_blk * d_blk);
    std::vector<float> h_wu_sc((size_t)E * inter_blk * d_blk);
    std::vector<float> h_wd_sc((size_t)E * d_blk * inter_blk);

    auto gen_fp8 = [&]() -> uint8_t {
        int v = fp8_dist(rng);
        uint8_t sign = (rng() & 1u) ? 0x80u : 0x00u;
        return static_cast<uint8_t>(sign | (uint8_t)v);
    };
    for (auto& v : h_wg) v = gen_fp8();
    for (auto& v : h_wu) v = gen_fp8();
    for (auto& v : h_wd) v = gen_fp8();
    for (auto& v : h_wg_sc) v = sc_dist(rng);
    for (auto& v : h_wu_sc) v = sc_dist(rng);
    for (auto& v : h_wd_sc) v = sc_dist(rng);

    uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    float *d_wg_sc = nullptr, *d_wu_sc = nullptr, *d_wd_sc = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_wg, h_wg.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_wu, h_wu.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_wd, h_wd.size()));
    CHECK_CUDA_TEST(cudaMalloc(&d_wg_sc, h_wg_sc.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_wu_sc, h_wu_sc.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_wd_sc, h_wd_sc.size() * sizeof(float)));
    CHECK_CUDA_TEST(cudaMemcpy(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wd, h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wg_sc, h_wg_sc.data(), h_wg_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wu_sc, h_wu_sc.data(), h_wu_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_wd_sc, h_wd_sc.data(), h_wd_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

    const int test_Ts[] = {1, 4, 8, 32};
    for (int T : test_Ts) {
        const int TK = T * K;
        std::vector<__nv_bfloat16> h_x((size_t)T * D);
        std::vector<float> h_xf((size_t)T * D);
        for (size_t i = 0; i < h_x.size(); ++i) {
            float v = x_dist(rng);
            h_x[i] = __float2bfloat16(v);
            h_xf[i] = __bfloat162float(h_x[i]);
        }
        std::vector<int32_t> h_ids(TK);
        std::vector<float> h_wts(TK);
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                h_ids[t * K + k] = (t * 3 + k * 2) % E;
                float w = 0.05f + 0.1f * (float)(k + 1);
                h_wts[t * K + k] = w;
                sum += w;
            }
            for (int k = 0; k < K; ++k) h_wts[t * K + k] /= sum;
        }

        std::vector<float> ref_out((size_t)T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            const float* xr = h_xf.data() + (size_t)t * D;
            for (int k = 0; k < K; ++k) {
                int e = h_ids[t * K + k];
                float rw = h_wts[t * K + k];
                std::vector<float> act(inter, 0.0f);
                for (int r = 0; r < inter; ++r) {
                    int rb = r >> 7;
                    float ag = 0.0f, au = 0.0f;
                    const uint8_t* wgr = h_wg.data() + ((size_t)e * inter + r) * D;
                    const uint8_t* wur = h_wu.data() + ((size_t)e * inter + r) * D;
                    const float* scg = h_wg_sc.data() + ((size_t)e * inter_blk + rb) * d_blk;
                    const float* scu = h_wu_sc.data() + ((size_t)e * inter_blk + rb) * d_blk;
                    for (int cb = 0; cb < d_blk; ++cb) {
                        float sg = scg[cb], su = scu[cb];
                        float pg = 0.0f, pu = 0.0f;
                        for (int c = cb * 128; c < (cb + 1) * 128; ++c) {
                            pg += ref_fp8_e4m3_to_f32(wgr[c]) * xr[c];
                            pu += ref_fp8_e4m3_to_f32(wur[c]) * xr[c];
                        }
                        ag += pg * sg;
                        au += pu * su;
                    }
                    float silu_g = ag / (1.0f + std::exp(-ag));
                    act[r] = __bfloat162float(__float2bfloat16(silu_g * au));
                }
                for (int d = 0; d < D; ++d) {
                    int db = d >> 7;
                    float ad = 0.0f;
                    const uint8_t* wdr = h_wd.data() + ((size_t)e * D + d) * inter;
                    const float* scd = h_wd_sc.data() + ((size_t)e * d_blk + db) * inter_blk;
                    for (int cb = 0; cb < inter_blk; ++cb) {
                        float sd = scd[cb];
                        float pd = 0.0f;
                        for (int c = cb * 128; c < (cb + 1) * 128; ++c) {
                            pd += ref_fp8_e4m3_to_f32(wdr[c]) * act[c];
                        }
                        ad += pd * sd;
                    }
                    ref_out[(size_t)t * D + d] += ad * rw;
                }
            }
        }

        __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out = nullptr;
        __nv_bfloat16 *d_x_sorted = nullptr, *d_down_sorted = nullptr;
        int32_t *d_ids = nullptr, *d_counts = nullptr, *d_offsets = nullptr, *d_cursors = nullptr;
        int32_t *d_sorted_tk = nullptr, *d_tk_to_sorted = nullptr;
        float* d_wts = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_act, (size_t)TK * inter * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_out, (size_t)T * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_x_sorted, (size_t)TK * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_down_sorted, (size_t)TK * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_counts, E * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_offsets, (E + 1) * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_cursors, E * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_sorted_tk, TK * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_tk_to_sorted, TK * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto verify_out = [&](const char* label, float tol_cos, float tol_rel) {
            std::vector<__nv_bfloat16> got((size_t)T * D);
            CHECK_CUDA_TEST(cudaMemcpy(got.data(), d_out, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0;
            for (size_t i = 0; i < got.size(); ++i) {
                double g = (double)__bfloat162float(got[i]);
                double r = (double)ref_out[i];
                EXPECT_TRUE(std::isfinite(g));
                dot += g * r;
                ng += g * g;
                nr += r * r;
                err2 += (g - r) * (g - r);
            }
            double cos_sim = dot / (std::sqrt(ng * nr) + 1e-12);
            double rel_l2 = std::sqrt(err2 / (nr + 1e-12));
            if (cos_sim < tol_cos || rel_l2 > tol_rel) {
                fprintf(stderr, "FAIL %s T=%d: cos=%.6f rel_l2=%.6f\n", label, T, cos_sim, rel_l2);
            }
            EXPECT_TRUE(cos_sim >= tol_cos);
            EXPECT_TRUE(rel_l2 <= tol_rel);
        };

        ink::launch_qwen4_moe_fp8_b128(
            d_x, d_ids, d_wts, d_wg, d_wg_sc, d_wu, d_wu_sc, d_wd, d_wd_sc,
            d_act, d_out, T, D, inter, K, 0, 0, E);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());
        verify_out("fp8_b128_decode", 0.9999f, 0.02f);

        if (T >= 4) {
            ink::launch_qwen4_moe_fp8_b128_prefill(
                d_x, d_ids, d_wts, d_wg, d_wg_sc, d_wu, d_wu_sc, d_wd, d_wd_sc,
                d_counts, d_offsets, d_cursors, d_sorted_tk, d_tk_to_sorted,
                d_x_sorted, d_act, d_down_sorted, d_out, T, E, D, inter, K, 0, 0, E, false);
            CHECK_CUDA_TEST(cudaDeviceSynchronize());
            verify_out("fp8_b128_prefill_bf16", 0.9998f, 0.03f);
        }

        CHECK_CUDA_TEST(cudaFree(d_x));
        CHECK_CUDA_TEST(cudaFree(d_ids));
        CHECK_CUDA_TEST(cudaFree(d_wts));
        CHECK_CUDA_TEST(cudaFree(d_act));
        CHECK_CUDA_TEST(cudaFree(d_out));
        CHECK_CUDA_TEST(cudaFree(d_x_sorted));
        CHECK_CUDA_TEST(cudaFree(d_down_sorted));
        CHECK_CUDA_TEST(cudaFree(d_counts));
        CHECK_CUDA_TEST(cudaFree(d_offsets));
        CHECK_CUDA_TEST(cudaFree(d_cursors));
        CHECK_CUDA_TEST(cudaFree(d_sorted_tk));
        CHECK_CUDA_TEST(cudaFree(d_tk_to_sorted));
    }

    {
        constexpr int T_hi = 16;
        constexpr int TK_hi = T_hi * K;
        std::vector<__nv_bfloat16> h_x_hi((size_t)T_hi * D, __float2bfloat16(1.0f));
        std::vector<uint8_t> h_w_one((size_t)E * inter * D, 0x38u);
        std::vector<uint8_t> h_wd_one((size_t)E * D * inter, 0x38u);
        std::vector<float> h_sc_one((size_t)E * inter_blk * d_blk, 1.0f);
        std::vector<float> h_scd_one((size_t)E * d_blk * inter_blk, 1e-4f);
        std::vector<int32_t> h_ids_hi(TK_hi);
        std::vector<float> h_wts_hi(TK_hi, 1.0f / (float)K);
        for (int t = 0; t < T_hi; ++t) {
            for (int k = 0; k < K; ++k) h_ids_hi[t * K + k] = k % E;
        }
        CHECK_CUDA_TEST(cudaMemcpy(d_wg, h_w_one.data(), h_w_one.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wu, h_w_one.data(), h_w_one.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wd, h_wd_one.data(), h_wd_one.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wg_sc, h_sc_one.data(), h_sc_one.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wu_sc, h_sc_one.data(), h_sc_one.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wd_sc, h_scd_one.data(), h_scd_one.size() * sizeof(float), cudaMemcpyHostToDevice));

        __nv_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out_dec = nullptr, *d_out_pre = nullptr;
        __nv_bfloat16 *d_x_sorted = nullptr, *d_down_sorted = nullptr;
        int32_t *d_ids = nullptr, *d_counts = nullptr, *d_offsets = nullptr, *d_cursors = nullptr;
        int32_t *d_sorted_tk = nullptr, *d_tk_to_sorted = nullptr;
        float* d_wts = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x_hi.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_ids, h_ids_hi.size() * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_wts, h_wts_hi.size() * sizeof(float)));
        CHECK_CUDA_TEST(cudaMalloc(&d_act, (size_t)TK_hi * inter * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_dec, (size_t)T_hi * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_out_pre, (size_t)T_hi * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_x_sorted, (size_t)TK_hi * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_down_sorted, (size_t)TK_hi * D * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_counts, E * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_offsets, (E + 1) * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_cursors, E * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_sorted_tk, TK_hi * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_tk_to_sorted, TK_hi * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x_hi.data(), h_x_hi.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_ids, h_ids_hi.data(), h_ids_hi.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA_TEST(cudaMemcpy(d_wts, h_wts_hi.data(), h_wts_hi.size() * sizeof(float), cudaMemcpyHostToDevice));

        ink::launch_qwen4_moe_fp8_b128(
            d_x, d_ids, d_wts, d_wg, d_wg_sc, d_wu, d_wu_sc, d_wd, d_wd_sc,
            d_act, d_out_dec, T_hi, D, inter, K, 0, 0, E);
        ink::launch_qwen4_moe_fp8_b128_prefill(
            d_x, d_ids, d_wts, d_wg, d_wg_sc, d_wu, d_wu_sc, d_wd, d_wd_sc,
            d_counts, d_offsets, d_cursors, d_sorted_tk, d_tk_to_sorted,
            d_x_sorted, d_act, d_down_sorted, d_out_pre, T_hi, E, D, inter, K, 0, 0, E, false);
        CHECK_CUDA_TEST(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> got_dec((size_t)T_hi * D), got_pre((size_t)T_hi * D);
        CHECK_CUDA_TEST(cudaMemcpy(got_dec.data(), d_out_dec, got_dec.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CHECK_CUDA_TEST(cudaMemcpy(got_pre.data(), d_out_pre, got_pre.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < got_pre.size(); ++i) {
            float vd = __bfloat162float(got_dec[i]);
            float vp = __bfloat162float(got_pre[i]);
            EXPECT_TRUE(std::isfinite(vd));
            EXPECT_TRUE(std::isfinite(vp));
            EXPECT_TRUE(std::fabs(vp - vd) <= 0.02f * std::fabs(vd) + 1.0f);
        }

        CHECK_CUDA_TEST(cudaFree(d_x));
        CHECK_CUDA_TEST(cudaFree(d_ids));
        CHECK_CUDA_TEST(cudaFree(d_wts));
        CHECK_CUDA_TEST(cudaFree(d_act));
        CHECK_CUDA_TEST(cudaFree(d_out_dec));
        CHECK_CUDA_TEST(cudaFree(d_out_pre));
        CHECK_CUDA_TEST(cudaFree(d_x_sorted));
        CHECK_CUDA_TEST(cudaFree(d_down_sorted));
        CHECK_CUDA_TEST(cudaFree(d_counts));
        CHECK_CUDA_TEST(cudaFree(d_offsets));
        CHECK_CUDA_TEST(cudaFree(d_cursors));
        CHECK_CUDA_TEST(cudaFree(d_sorted_tk));
        CHECK_CUDA_TEST(cudaFree(d_tk_to_sorted));
    }

    CHECK_CUDA_TEST(cudaFree(d_wg));
    CHECK_CUDA_TEST(cudaFree(d_wu));
    CHECK_CUDA_TEST(cudaFree(d_wd));
    CHECK_CUDA_TEST(cudaFree(d_wg_sc));
    CHECK_CUDA_TEST(cudaFree(d_wu_sc));
    CHECK_CUDA_TEST(cudaFree(d_wd_sc));
}

static void test_qwen4_fp8_decode_hillclimb_parity() {
    std::mt19937 rng(7777);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    {
        constexpr int T = 6;
        constexpr int E = 256;
        constexpr int K = 8;
        std::vector<__nv_bfloat16> h_logits((size_t)T * E);
        for (int t = 0; t < T; ++t) {
            for (int e = 0; e < E; ++e) {
                float v = (t == 0 && (e == 5 || e == 13 || e == 137)) ? 3.5f : dist(rng);
                h_logits[(size_t)t * E + e] = __float2bfloat16(v);
            }
        }
        __nv_bfloat16* d_logits = nullptr;
        int32_t* d_ids = nullptr;
        float* d_wts = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_logits, h_logits.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t)));
        CHECK_CUDA_TEST(cudaMalloc(&d_wts, (size_t)T * K * sizeof(float)));
        CHECK_CUDA_TEST(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        for (bool norm_prob : {true, false}) {
            ink::launch_qwen4_moe_router(d_logits, d_ids, d_wts, T, E, K, norm_prob, 0);
            CHECK_CUDA_TEST(cudaDeviceSynchronize());
            std::vector<int32_t> got_ids((size_t)T * K);
            std::vector<float> got_wts((size_t)T * K);
            CHECK_CUDA_TEST(cudaMemcpy(got_ids.data(), d_ids, got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CHECK_CUDA_TEST(cudaMemcpy(got_wts.data(), d_wts, got_wts.size() * sizeof(float), cudaMemcpyDeviceToHost));

            for (int t = 0; t < T; ++t) {
                std::vector<float> probs(E);
                float mx = -1e30f;
                for (int e = 0; e < E; ++e) {
                    float v = __bfloat162float(h_logits[(size_t)t * E + e]);
                    probs[e] = v;
                    if (v > mx) mx = v;
                }
                float sum = 0.0f;
                for (int e = 0; e < E; ++e) {
                    probs[e] = std::exp(probs[e] - mx);
                    sum += probs[e];
                }
                for (int e = 0; e < E; ++e) probs[e] /= sum;

                std::vector<int32_t> ref_ids(K);
                std::vector<float> ref_wts(K);
                float wsum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float bv = -1.0f;
                    int bi = 0;
                    for (int e = 0; e < E; ++e) {
                        if (probs[e] > bv) {
                            bv = probs[e];
                            bi = e;
                        }
                    }
                    ref_ids[k] = bi;
                    ref_wts[k] = bv;
                    wsum += bv;
                    probs[bi] = -2.0f;
                }
                if (norm_prob && wsum > 0.0f) {
                    for (int k = 0; k < K; ++k) ref_wts[k] /= wsum;
                }
                for (int k = 0; k < K; ++k) {
                    EXPECT_TRUE(got_ids[t * K + k] == ref_ids[k]);
                    EXPECT_TRUE(std::fabs(got_wts[t * K + k] - ref_wts[k]) < 1e-4f);
                }
            }
        }
        CHECK_CUDA_TEST(cudaFree(d_logits));
        CHECK_CUDA_TEST(cudaFree(d_ids));
        CHECK_CUDA_TEST(cudaFree(d_wts));
    }

    {
        constexpr int N = 2048;
        constexpr int K = 2048;
        std::vector<__nv_bfloat16> h_w((size_t)N * K);
        for (auto& v : h_w) v = __float2bfloat16(dist(rng) * 0.1f);
        __nv_bfloat16* d_w = nullptr;
        CHECK_CUDA_TEST(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA_TEST(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        for (int M : {2, 4, 6, 8}) {
            std::vector<__nv_bfloat16> h_x((size_t)M * K);
            for (auto& v : h_x) v = __float2bfloat16(dist(rng) * 0.25f);
            __nv_bfloat16 *d_x = nullptr, *d_out = nullptr;
            CHECK_CUDA_TEST(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
            CHECK_CUDA_TEST(cudaMalloc(&d_out, (size_t)M * N * sizeof(__nv_bfloat16)));
            CHECK_CUDA_TEST(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

            ink::launch_qwen4_bf16_gemm_small_m_wide(d_x, d_w, d_out, M, N, K, 0);
            CHECK_CUDA_TEST(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> got((size_t)M * N);
            CHECK_CUDA_TEST(cudaMemcpy(got.data(), d_out, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; n += 17) {
                    float ref = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        ref += __bfloat162float(h_x[(size_t)m * K + k]) * __bfloat162float(h_w[(size_t)n * K + k]);
                    }
                    float g = __bfloat162float(got[(size_t)m * N + n]);
                    EXPECT_TRUE(std::isfinite(g));
                    dot += (double)g * (double)ref;
                    ng += (double)g * (double)g;
                    nr += (double)ref * (double)ref;
                }
            }
            double cos_sim = dot / (std::sqrt(ng * nr) + 1e-12);
            EXPECT_TRUE(cos_sim >= 0.9999);
            CHECK_CUDA_TEST(cudaFree(d_x));
            CHECK_CUDA_TEST(cudaFree(d_out));
        }
        CHECK_CUDA_TEST(cudaFree(d_w));
    }
}

static void test_dflash2_single_pass_topk32_and_distributed_merge_cuda() {
    const int M = 4;
    const int V_half = 131072;
    const int V = V_half * 2;
    const int K = 32;
    std::vector<float> h_full((size_t)M * (size_t)V);
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < V; ++i) {
            h_full[(size_t)m * (size_t)V + (size_t)i] = -8.0f + 1e-5f * (float)((i * 73 + m * 193) % 10000);
        }
    }
    for (int k = 0; k < K; ++k) {
        h_full[(size_t)0 * (size_t)V + (size_t)(k * 256)] = 25.0f - 0.1f * (float)k;
    }
    for (int k = 0; k < K; ++k) {
        h_full[(size_t)1 * (size_t)V + (size_t)(V_half + k * 256)] = 22.0f - 0.1f * (float)k;
    }
    for (int k = 0; k < 20; ++k) {
        h_full[(size_t)2 * (size_t)V + (size_t)(k * 5)] = 14.0f;
        h_full[(size_t)2 * (size_t)V + (size_t)(V_half + k * 5)] = 14.0f;
    }
    for (int k = 0; k < K; ++k) {
        h_full[(size_t)3 * (size_t)V + (size_t)(V - 1 - k)] = 30.0f - 0.05f * (float)k;
    }

    float *d_r0 = nullptr, *d_r1 = nullptr;
    float *d_tv0 = nullptr, *d_tv1 = nullptr, *d_tv_out = nullptr;
    int32_t *d_ti0 = nullptr, *d_ti1 = nullptr, *d_ti_out = nullptr;
    float *d_all = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_r0, (size_t)M * (size_t)V_half * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_r1, (size_t)M * (size_t)V_half * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_tv0, (size_t)M * (size_t)K * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_tv1, (size_t)M * (size_t)K * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ti0, (size_t)M * (size_t)K * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ti1, (size_t)M * (size_t)K * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_all, (size_t)2 * (size_t)2 * (size_t)M * (size_t)K * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_tv_out, (size_t)M * (size_t)K * sizeof(float)));
    CHECK_CUDA_TEST(cudaMalloc(&d_ti_out, (size_t)M * (size_t)K * sizeof(int32_t)));

    std::vector<float> h_r0((size_t)M * (size_t)V_half), h_r1((size_t)M * (size_t)V_half);
    for (int m = 0; m < M; ++m) {
        std::memcpy(h_r0.data() + (size_t)m * (size_t)V_half, h_full.data() + (size_t)m * (size_t)V, (size_t)V_half * sizeof(float));
        std::memcpy(h_r1.data() + (size_t)m * (size_t)V_half, h_full.data() + (size_t)m * (size_t)V + (size_t)V_half, (size_t)V_half * sizeof(float));
    }
    CHECK_CUDA_TEST(cudaMemcpy(d_r0, h_r0.data(), h_r0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_r1, h_r1.data(), h_r1.size() * sizeof(float), cudaMemcpyHostToDevice));

    ink::dflash2_cuda::launch_topk_f32(d_r0, d_tv0, d_ti0, nullptr, M, V_half, K, 0, 0);
    ink::dflash2_cuda::launch_topk_f32(d_r1, d_tv1, d_ti1, nullptr, M, V_half, K, 0, V_half);
    const size_t rank_floats = (size_t)2 * (size_t)M * (size_t)K;
    ink::dflash2_cuda::launch_pack_topk_f32(d_tv0, d_ti0, d_all, M * K, 0);
    ink::dflash2_cuda::launch_pack_topk_f32(d_tv1, d_ti1, d_all + rank_floats, M * K, 0);
    ink::dflash2_cuda::launch_merge_topk_f32(d_all, d_tv_out, d_ti_out, M, K, 2, 0);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<float> got_v((size_t)M * (size_t)K);
    std::vector<int32_t> got_i((size_t)M * (size_t)K);
    CHECK_CUDA_TEST(cudaMemcpy(got_v.data(), d_tv_out, got_v.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(got_i.data(), d_ti_out, got_i.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int m = 0; m < M; ++m) {
        const float* row = h_full.data() + (size_t)m * (size_t)V;
        std::vector<int32_t> ord((size_t)V);
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int32_t a, int32_t b) {
            if (row[a] != row[b]) return row[a] > row[b];
            return a < b;
        });
        for (int k = 0; k < K; ++k) {
            EXPECT_TRUE(got_i[(size_t)m * (size_t)K + (size_t)k] == ord[(size_t)k]);
            EXPECT_TRUE(fabsf(got_v[(size_t)m * (size_t)K + (size_t)k] - row[ord[(size_t)k]]) < 1e-6f);
        }
    }

    int32_t h_anchor = 5;
    ink::DFlash2SelectParams h_sp{};
    h_sp.inv_temp = 1.0f;
    h_sp.top_p = 0.9f;
    h_sp.top_k = 12;
    for (int m = 0; m < M; ++m) h_sp.u[m] = 0.25f + 0.15f * (float)m;

    int32_t* d_anchor = nullptr;
    int32_t* d_out_tok = nullptr;
    ink::DFlash2SelectParams* d_sp = nullptr;
    ink::DraftTokenDist* d_qo = nullptr;
    CHECK_CUDA_TEST(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_out_tok, (size_t)M * sizeof(int32_t)));
    CHECK_CUDA_TEST(cudaMalloc(&d_sp, sizeof(ink::DFlash2SelectParams)));
    CHECK_CUDA_TEST(cudaMalloc(&d_qo, (size_t)M * sizeof(ink::DraftTokenDist)));
    CHECK_CUDA_TEST(cudaMemcpy(d_anchor, &h_anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA_TEST(cudaMemcpy(d_sp, &h_sp, sizeof(ink::DFlash2SelectParams), cudaMemcpyHostToDevice));

    ink::dflash2_cuda::launch_select_path(
        d_anchor, d_tv_out, d_ti_out, nullptr, nullptr, nullptr,
        d_out_tok, d_qo, M, 0, K, 0, d_sp);
    CHECK_CUDA_TEST(cudaDeviceSynchronize());

    std::vector<int32_t> gpu_tok((size_t)M), ref_tok((size_t)M);
    std::vector<ink::DraftTokenDist> gpu_q((size_t)M), ref_q((size_t)M);
    CHECK_CUDA_TEST(cudaMemcpy(gpu_tok.data(), d_out_tok, (size_t)M * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA_TEST(cudaMemcpy(gpu_q.data(), d_qo, (size_t)M * sizeof(ink::DraftTokenDist), cudaMemcpyDeviceToHost));
    ink::dflash2_select_path_host(
        h_anchor, got_v.data(), got_i.data(), nullptr, nullptr, nullptr,
        M, 0, K, ref_tok.data(), ref_q.data(), nullptr, &h_sp);

    for (int m = 0; m < M; ++m) {
        EXPECT_TRUE(gpu_tok[(size_t)m] == ref_tok[(size_t)m]);
        EXPECT_TRUE(gpu_q[(size_t)m].count == ref_q[(size_t)m].count);
        for (int k = 0; k < ref_q[(size_t)m].count; ++k) {
            EXPECT_TRUE(gpu_q[(size_t)m].ids[k] == ref_q[(size_t)m].ids[k]);
            EXPECT_TRUE(fabsf(gpu_q[(size_t)m].probs[k] - ref_q[(size_t)m].probs[k]) < 1e-4f);
        }
    }

    cudaFree(d_r0); cudaFree(d_r1);
    cudaFree(d_tv0); cudaFree(d_tv1); cudaFree(d_ti0); cudaFree(d_ti1);
    cudaFree(d_all); cudaFree(d_tv_out); cudaFree(d_ti_out);
    cudaFree(d_anchor); cudaFree(d_out_tok); cudaFree(d_sp); cudaFree(d_qo);
}

int main() {
    run_test("test_dflash2_concat_taps", test_dflash2_concat_taps);
    run_test("test_dflash2_grouped_dyn_conv", test_dflash2_grouped_dyn_conv);
    run_test("test_dflash2_block_attn", test_dflash2_block_attn);
    run_test("test_dflash2_topk16_and_select_path", test_dflash2_topk16_and_select_path);
    run_test("test_sconv_prefill_parity", test_sconv_prefill_parity);
    run_test("test_moe_worklist_wmma_parity", test_moe_worklist_wmma_parity);
    run_test("test_attn_prefill_gqa3_parity", test_attn_prefill_gqa3_parity);
    run_test("test_vision_cuda_kernels", test_vision_cuda_kernels);
    run_test("test_sm120_wide_gemv_router_and_worklist", test_sm120_wide_gemv_router_and_worklist);
    run_test("test_sm120_fused_pair_ctrl_down", test_sm120_fused_pair_ctrl_down);
    run_test("test_sm120_fused_sconv_and_ragged_prefill", test_sm120_fused_sconv_and_ragged_prefill);
    run_test("test_spark_hot_vocab_and_gather64k", test_spark_hot_vocab_and_gather64k);
    run_test("test_spark_vocab_parallel_argmax_val", test_spark_vocab_parallel_argmax_val);
    run_test("test_spark_attn_res_singlepass_parity", test_spark_attn_res_singlepass_parity);
    run_test("test_spark_attn_prefill_inline_rel_parity", test_spark_attn_prefill_inline_rel_parity);
    run_test("test_sampled_verify_extract_and_tp2_parity", test_sampled_verify_extract_and_tp2_parity);
    run_test("test_blackwell_fa2_prefill_parity", test_blackwell_fa2_prefill_parity);
    run_blackwell_test("test_blackwell_mxfp8_quant_and_matmul_parity", test_blackwell_mxfp8_quant_and_matmul_parity);
    run_test("test_blackwell_fused_loop_ctrl_and_multiq_attn_res_parity", test_blackwell_fused_loop_ctrl_and_multiq_attn_res_parity);
    run_blackwell_test("test_blackwell_moe_nvfp4_tc_prefill_parity", test_blackwell_moe_nvfp4_tc_prefill_parity);
    run_blackwell_test("test_blackwell_moe_mxfp8_tc_prefill_parity", test_blackwell_moe_mxfp8_tc_prefill_parity);
    run_blackwell_test("test_blackwell_fused_mxfp8_epilogue_parity", test_blackwell_fused_mxfp8_epilogue_parity);
    run_test("test_sampled_verify_topk_and_block_verify_cuda", test_sampled_verify_topk_and_block_verify_cuda);
    run_test("test_dflash2_topk16_full_vocab_200k", test_dflash2_topk16_full_vocab_200k);
    run_test("test_batched_conv_state_rollback_kernel", test_batched_conv_state_rollback_kernel);
    run_blackwell_test("test_blackwell_moe_nvfp4_tc_bm16_parity", test_blackwell_moe_nvfp4_tc_bm16_parity);
    run_test("test_bf16x_lm_head_cuda_parity", test_bf16x_lm_head_cuda_parity);
    run_test("test_dflash2_keyed_select_and_preconf_cuda", test_dflash2_keyed_select_and_preconf_cuda);
    run_test("test_gpu_block_verify_kernel_cuda", test_gpu_block_verify_kernel_cuda);
    run_test("test_blackwell_longctx_fp8_decode_verify_parity", test_blackwell_longctx_fp8_decode_verify_parity);
    run_test("test_nvfp4_w4a16_gemm_parity", test_nvfp4_w4a16_gemm_parity);
    run_test("test_gpu_block_verify_c24_and_batch_attn", test_gpu_block_verify_c24_and_batch_attn);
    run_test("test_swap_ab_fp8_and_nvfp4_tc_small_m_parity", test_swap_ab_fp8_and_nvfp4_tc_small_m_parity);
    run_test("test_moe_small_batch_nvfp4_swap_ab_parity", test_moe_small_batch_nvfp4_swap_ab_parity);
    run_test("test_high_concurrency_batch_verify_fp8_tc_and_nvfp4_tc", test_high_concurrency_batch_verify_fp8_tc_and_nvfp4_tc);
    run_test("test_tp_gpu_rdma_allreduce_and_graph_replay", test_tp_gpu_rdma_allreduce_and_graph_replay);
    run_test("test_fp8_local_swa_tc_attention_and_splitk_dflash2_attn", test_fp8_local_swa_tc_attention_and_splitk_dflash2_attn);
    run_test("test_spark_last2_cells_kernels", test_spark_last2_cells_kernels);
    run_test("test_sampled_verify_extract_sparse_dry_fp32_bf16_tp2", test_sampled_verify_extract_sparse_dry_fp32_bf16_tp2);
    run_test("test_batched_fp8_attn_overlay_and_nvfp4_grid_parity", test_batched_fp8_attn_overlay_and_nvfp4_grid_parity);
    run_test("test_spark_architectural_trio_inline_rel_k256_moe_and_df2_head", test_spark_architectural_trio_inline_rel_k256_moe_and_df2_head);
    run_test("test_q3_q2_and_single_expert_cuda_vs_cpu_golden", test_q3_q2_and_single_expert_cuda_vs_cpu_golden);
    run_test("test_tier_lfu_aged_lru_phase_change", test_tier_lfu_aged_lru_phase_change);
    run_test("test_q3_q2_huge_finite_bf16_zero_code_no_overflow", test_q3_q2_huge_finite_bf16_zero_code_no_overflow);
    run_test("test_aarch64_cuda_build_host_code_has_neon_dot", test_aarch64_cuda_build_host_code_has_neon_dot);
    run_test("test_moe_tier_manager_3tier_parity", test_moe_tier_manager_3tier_parity);
    run_test("test_moe_tier_manager_integrated_single_pool_zero_copy", test_moe_tier_manager_integrated_single_pool_zero_copy);
    run_test("test_moe_tier_manager_integrated_prefetch_next_layer_parity", test_moe_tier_manager_integrated_prefetch_next_layer_parity);
    run_test("test_moe_tier_manager_integrated_defaults_buffered_lru_without_prefetch", test_moe_tier_manager_integrated_defaults_buffered_lru_without_prefetch);
    run_test("test_qwen4_ple_staged_rows_match_resident_lookup", test_qwen4_ple_staged_rows_match_resident_lookup);
    run_test("test_qwen4_moe_slot_pool_remap_matches_resident_experts", test_qwen4_moe_slot_pool_remap_matches_resident_experts);
    run_test("test_moe_tier_manager_depth_first_mega_parity", test_moe_tier_manager_depth_first_mega_parity);
    run_test("test_shared_prefix_cascade_attention_parity", test_shared_prefix_cascade_attention_parity);
    run_test("test_sealkv_int4_bms_parity", test_sealkv_int4_bms_parity);
    run_test("test_qwen4_moe_fp8_b128_cuda_parity", test_qwen4_moe_fp8_b128_cuda_parity);
    run_test("test_qwen4_fp8_decode_hillclimb_parity", test_qwen4_fp8_decode_hillclimb_parity);
    run_test("test_dflash2_single_pass_topk32_and_distributed_merge_cuda", test_dflash2_single_pass_topk32_and_distributed_merge_cuda);
    run_test("test_dflash2_block_attn_splitk_and_swa_wrap_cuda", []() {
        const int n_heads = 24, n_kv = 8, hd = 128;
        const int q_dim = n_heads * hd, kv_dim = n_kv * hd;
        const int max_blk = 16, max_cap = 8192, max_splits = 16;
        auto to_bf16 = [](float x) -> __nv_bfloat16 { return __float2bfloat16(x); };
        auto fill_vec = [&](size_t n, uint32_t seed) {
            std::vector<__nv_bfloat16> v(n);
            for (size_t i = 0; i < n; ++i) {
                seed = seed * 1664525u + 1013904223u;
                v[i] = to_bf16(((float)(seed >> 8) / 16777216.0f - 0.5f) * 0.4f);
            }
            return v;
        };
        auto h_q = fill_vec((size_t)max_blk * q_dim, 11u);
        auto h_kb = fill_vec((size_t)max_blk * kv_dim, 22u);
        auto h_vb = fill_vec((size_t)max_blk * kv_dim, 33u);
        auto h_kc = fill_vec((size_t)max_cap * kv_dim, 44u);
        auto h_vc = fill_vec((size_t)max_cap * kv_dim, 55u);

        __nv_bfloat16 *d_q = nullptr, *d_kb = nullptr, *d_vb = nullptr, *d_kc = nullptr, *d_vc = nullptr;
        __nv_bfloat16 *d_o_ref = nullptr, *d_o_sk = nullptr;
        float *d_po = nullptr, *d_pml = nullptr;
        int32_t* d_ap = nullptr;
        cudaMalloc(&d_q, h_q.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_kb, h_kb.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_vb, h_vb.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_kc, h_kc.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_vc, h_vc.size() * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o_ref, (size_t)max_blk * q_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_o_sk, (size_t)max_blk * q_dim * sizeof(__nv_bfloat16));
        cudaMalloc(&d_po, (size_t)max_splits * max_blk * q_dim * sizeof(float));
        cudaMalloc(&d_pml, (size_t)max_splits * max_blk * n_heads * 2 * sizeof(float));
        cudaMalloc(&d_ap, sizeof(int32_t));
        cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kb, h_kb.data(), h_kb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vb, h_vb.data(), h_vb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_kc, h_kc.data(), h_kc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
        cudaMemcpy(d_vc, h_vc.data(), h_vc.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);

        struct Case { int apos, blk, cap, win, splits; };
        Case cases[4] = {
            {17, 4, 4096, 4096, 8},
            {5000, 4, 4096, 4096, 8},
            {8192, 4, 8192, 0, 16},
            {6000, 16, 8192, 0, 16}
        };
        std::vector<__nv_bfloat16> h_ref((size_t)max_blk * q_dim), h_sk((size_t)max_blk * q_dim);
        for (const auto& c : cases) {
            cudaMemcpy(d_ap, &c.apos, sizeof(int32_t), cudaMemcpyHostToDevice);
            ink::dflash2_cuda::launch_block_attn(
                d_q, d_kb, d_vb, d_kc, d_vc, d_o_ref, d_ap, c.blk, c.cap, c.win, n_heads, n_kv, hd, 0);
            ink::dflash2_cuda::launch_block_attn_splitk(
                d_q, d_kb, d_vb, d_kc, d_vc, d_po, d_pml, d_o_sk, d_ap, c.blk, c.cap, c.win, n_heads, n_kv, hd, c.splits, 0);
            cudaDeviceSynchronize();
            cudaMemcpy(h_ref.data(), d_o_ref, (size_t)c.blk * q_dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_sk.data(), d_o_sk, (size_t)c.blk * q_dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
            float max_err = 0.0f;
            for (size_t i = 0; i < (size_t)c.blk * q_dim; ++i) {
                max_err = std::max(max_err, std::fabs(__bfloat162float(h_ref[i]) - __bfloat162float(h_sk[i])));
            }
            EXPECT_TRUE(max_err < 2e-3f);
        }
        cudaFree(d_q); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_kc); cudaFree(d_vc);
        cudaFree(d_o_ref); cudaFree(d_o_sk); cudaFree(d_po); cudaFree(d_pml); cudaFree(d_ap);
    });
    printf("CUDA DFlash2 tests: %d passed, %d skipped, %d failed\n", g_passed, g_skipped, g_failed);
    return g_failed == 0 ? 0 : 1;
}
