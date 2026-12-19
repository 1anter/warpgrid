#include "models/nemochonk/config.hpp"
#include "models/nemochonk/cuda/kernels.cuh"
#include "models/nemochonk/cuda/dsa_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_pass = 0;
static int g_fail = 0;

#define CHECK_CUDA(x) do { \
    cudaError_t err__ = (x); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err__), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

#define EXPECT_CLOSE(a, b, tol, msg) do { \
    float da__ = (float)(a), db__ = (float)(b); \
    if (std::fabs(da__ - db__) > (tol) || !std::isfinite(da__)) { \
        fprintf(stderr, "FAIL %s: got=%g ref=%g diff=%g tol=%g\n", (msg), da__, db__, std::fabs(da__ - db__), (float)(tol)); \
        ++g_fail; \
        return; \
    } \
} while (0)

static __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16(x);
}

static float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

static void test_wide_residual() {
    const int T = 2, D = 64, R = 3;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<int32_t> h_ids = {1, 3};
    std::vector<__nv_bfloat16> h_emb(4 * D);
    for (auto& v : h_emb) v = f32_to_bf16(dist(rng));
    std::vector<float> h_read = {-0.5f, 0.25f, 1.0f};
    std::vector<float> h_write = {-1.0f, 0.0f, 0.5f};
    std::vector<float> h_ret = {-2.0f, 0.0f, 2.0f};
    std::vector<__nv_bfloat16> h_norm_w(D);
    for (auto& v : h_norm_w) v = f32_to_bf16(0.5f + 0.5f * dist(rng));
    std::vector<__nv_bfloat16> h_upd(T * D), h_ext(T * D);
    for (int i = 0; i < T * D; ++i) {
        h_upd[i] = f32_to_bf16(dist(rng));
        h_ext[i] = f32_to_bf16(dist(rng));
    }

    int32_t* d_ids; __nv_bfloat16 *d_emb, *d_streams, *d_nw, *d_out, *d_upd, *d_ext;
    float *d_rl, *d_wl, *d_retl;
    CHECK_CUDA(cudaMalloc(&d_ids, T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_emb, h_emb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_streams, T * R * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_nw, D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_out, T * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_upd, T * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ext, T * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_rl, R * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wl, R * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_retl, R * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_emb, h_emb.data(), h_emb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nw, h_norm_w.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_upd, h_upd.data(), T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ext, h_ext.data(), T * D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rl, h_read.data(), R * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wl, h_write.data(), R * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_retl, h_ret.data(), R * sizeof(float), cudaMemcpyHostToDevice));

    ink::launch_nemochonk_embed_broadcast(d_ids, d_emb, d_streams, T, D, R, 0);
    ink::launch_nemochonk_wide_residual_write(d_streams, d_upd, d_ext, d_wl, d_retl, T, D, R, 0.1f, 0);
    ink::launch_nemochonk_wide_residual_read_rmsnorm(d_streams, d_rl, d_nw, d_out, T, D, R, 1e-5f, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got(T * D);
    CHECK_CUDA(cudaMemcpy(got.data(), d_out, T * D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    for (int t = 0; t < T; ++t) {
        std::vector<float> st(R * D);
        for (int s = 0; s < R; ++s) {
            float wf = 2.0f * sig(h_write[s]);
            float rf = 1.0f - 0.1f * sig(-h_ret[s]);
            for (int d = 0; d < D; ++d) {
                float x0 = bf16_to_f32(h_emb[h_ids[t] * D + d]);
                float u = bf16_to_f32(h_upd[t * D + d]) + bf16_to_f32(h_ext[t * D + d]);
                st[s * D + d] = ink::nemochonk_round_bf16_f32(rf * x0 + wf * u);
            }
        }
        std::vector<float> mix(D, 0.0f);
        float sq = 0.0f;
        for (int d = 0; d < D; ++d) {
            float m = 0.0f;
            for (int s = 0; s < R; ++s) {
                float f = ink::nemochonk_round_bf16_f32(sig(h_read[s]));
                m += f * st[s * D + d];
            }
            mix[d] = ink::nemochonk_round_bf16_f32(m);
            sq += mix[d] * mix[d];
        }
        float inv_rms = 1.0f / std::sqrt(sq / D + 1e-5f);
        for (int d = 0; d < D; ++d) {
            float ref = mix[d] * inv_rms * bf16_to_f32(h_norm_w[d]);
            EXPECT_CLOSE(bf16_to_f32(got[t * D + d]), ref, 2e-2f, "wide_residual");
        }
    }

    cudaFree(d_ids); cudaFree(d_emb); cudaFree(d_streams); cudaFree(d_nw);
    cudaFree(d_out); cudaFree(d_upd); cudaFree(d_ext); cudaFree(d_rl); cudaFree(d_wl); cudaFree(d_retl);
    printf("[PASS] test_wide_residual\n");
    ++g_pass;
}

static void test_gdp_kernels() {
    const int T = 3, H = 2, dk = 128, dv = 64, N_h = 3;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_q(T * H * dk), h_k(T * H * N_h * dk), h_v(T * H * N_h * dv);
    std::vector<__nv_bfloat16> h_dec(T * H), h_beta(T * H * N_h), h_gate(T * H * dv), h_onorm(H * dv);
    std::vector<float> h_A(H), h_dt(H);
    for (auto& x : h_q) x = f32_to_bf16(dist(rng));
    for (auto& x : h_k) x = f32_to_bf16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16(dist(rng));
    for (auto& x : h_dec) x = f32_to_bf16(dist(rng));
    for (auto& x : h_beta) x = f32_to_bf16(dist(rng));
    for (auto& x : h_gate) x = f32_to_bf16(dist(rng));
    for (auto& x : h_onorm) x = f32_to_bf16(0.5f + dist(rng));
    for (auto& x : h_A) x = dist(rng);
    for (auto& x : h_dt) x = dist(rng);

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_dec, *d_beta, *d_y, *d_gate, *d_onorm, *d_yn;
    float *d_A, *d_dt, *d_ssm;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_dec, h_dec.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_beta, h_beta.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_y, T * H * dv * 2));
    CHECK_CUDA(cudaMalloc(&d_gate, h_gate.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_onorm, h_onorm.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_yn, T * H * dv * 2));
    CHECK_CUDA(cudaMalloc(&d_A, H * 4));
    CHECK_CUDA(cudaMalloc(&d_dt, H * 4));
    CHECK_CUDA(cudaMalloc(&d_ssm, H * dv * dk * 4));
    CHECK_CUDA(cudaMemset(d_ssm, 0, H * dv * dk * 4));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gate, h_gate.data(), h_gate.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_onorm, h_onorm.data(), h_onorm.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt, h_dt.data(), H * 4, cudaMemcpyHostToDevice));

    ink::launch_nemochonk_gdp_recurrence(d_q, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_ssm, d_y, T, H, dk, dv, N_h, false, 0.0f, 0);
    ink::launch_nemochonk_gdp_gated_rmsnorm(d_y, d_gate, d_onorm, d_yn, T, H, dv, 1e-5f, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got(T * H * dv);
    CHECK_CUDA(cudaMemcpy(got.data(), d_yn, got.size() * 2, cudaMemcpyDeviceToHost));

    std::vector<float> S(H * dv * dk, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float dec = bf16_to_f32(h_dec[t * H + h]);
            float xsp = dec + h_dt[h];
            float sp = xsp > 20.0f ? xsp : std::log1p(std::exp(xsp));
            float dm = std::exp(-std::exp(h_A[h]) * sp);
            for (int i = 0; i < dv * dk; ++i) S[(h * dv * dk) + i] *= dm;
            for (int j = 0; j < N_h; ++j) {
                float b = 1.0f / (1.0f + std::exp(-bf16_to_f32(h_beta[(t * H + h) * N_h + j])));
                std::vector<float> kh(dk);
                float kn = 0.0f;
                for (int c = 0; c < dk; ++c) {
                    kh[c] = bf16_to_f32(h_k[((t * H + h) * N_h + j) * dk + c]);
                    kn += kh[c] * kh[c];
                }
                kn = std::sqrt(kn) + 1e-6f;
                for (int c = 0; c < dk; ++c) kh[c] /= kn;
                for (int r = 0; r < dv; ++r) {
                    float pred = 0.0f;
                    for (int c = 0; c < dk; ++c) pred += S[(h * dv + r) * dk + c] * kh[c];
                    float err = b * (bf16_to_f32(h_v[((t * H + h) * N_h + j) * dv + r]) - pred);
                    for (int c = 0; c < dk; ++c) S[(h * dv + r) * dk + c] += err * kh[c];
                }
            }
            std::vector<float> qh(dk);
            float qn = 0.0f;
            for (int c = 0; c < dk; ++c) {
                qh[c] = bf16_to_f32(h_q[(t * H + h) * dk + c]);
                qn += qh[c] * qh[c];
            }
            qn = std::sqrt(qn) + 1e-6f;
            for (int c = 0; c < dk; ++c) qh[c] /= qn;
            std::vector<float> z(dv);
            float sq = 0.0f;
            for (int r = 0; r < dv; ++r) {
                float dot = 0.0f;
                for (int c = 0; c < dk; ++c) dot += S[(h * dv + r) * dk + c] * qh[c];
                float yv = ink::nemochonk_round_bf16_f32(dot / std::sqrt((float)dk));
                float gv = bf16_to_f32(h_gate[(t * H + h) * dv + r]);
                z[r] = yv * (gv / (1.0f + std::exp(-gv)));
                sq += z[r] * z[r];
            }
            float inv_rms = 1.0f / std::sqrt(sq / dv + 1e-5f);
            for (int r = 0; r < dv; ++r) {
                float ref = z[r] * inv_rms * bf16_to_f32(h_onorm[h * dv + r]);
                EXPECT_CLOSE(bf16_to_f32(got[(t * H + h) * dv + r]), ref, 2e-2f, "gdp_recurrence_gated_norm");
            }
        }
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_dec); cudaFree(d_beta);
    cudaFree(d_y); cudaFree(d_gate); cudaFree(d_onorm); cudaFree(d_yn);
    cudaFree(d_A); cudaFree(d_dt); cudaFree(d_ssm);
    printf("[PASS] test_gdp_kernels\n");
    ++g_pass;
}

static void test_mxfp4_moe_and_router() {
    const int T = 2, E = 8, K = 2, D_lat = 64, I = 64;
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    std::vector<float> h_logits(T * E), h_bias(E);
    for (auto& x : h_logits) x = dist(rng);
    for (auto& x : h_bias) x = dist(rng) * 0.2f;
    std::vector<__nv_bfloat16> h_lat(T * D_lat);
    for (auto& x : h_lat) x = f32_to_bf16(dist(rng));

    std::vector<uint8_t> h_w1(E * I * (D_lat / 2)), h_w1s(E * I * (D_lat / 32), 126);
    std::vector<uint8_t> h_w2(E * D_lat * (I / 2)), h_w2s(E * D_lat * (I / 32), 125);
    for (auto& b : h_w1) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w2) b = (uint8_t)byte_dist(rng);

    float *d_logits, *d_bias, *d_wts;
    int32_t* d_ids;
    __nv_bfloat16 *d_lat, *d_inter, *d_ylat;
    uint8_t *d_w1, *d_w1s, *d_w2, *d_w2s;
    CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_bias, h_bias.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_ids, T * K * 4));
    CHECK_CUDA(cudaMalloc(&d_wts, T * K * 4));
    CHECK_CUDA(cudaMalloc(&d_lat, h_lat.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_inter, T * K * I * 2));
    CHECK_CUDA(cudaMalloc(&d_ylat, T * D_lat * 2));
    CHECK_CUDA(cudaMalloc(&d_w1, h_w1.size()));
    CHECK_CUDA(cudaMalloc(&d_w1s, h_w1s.size()));
    CHECK_CUDA(cudaMalloc(&d_w2, h_w2.size()));
    CHECK_CUDA(cudaMalloc(&d_w2s, h_w2s.size()));

    CHECK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice));

    ink::launch_nemochonk_moe_router_topk(d_logits, d_bias, d_ids, d_wts, T, E, K, 3.16f, false, 0);
    ink::launch_nemochonk_mxfp4_expert_w1_clamped_relu2(d_lat, d_ids, d_w1, d_w1s, d_inter, T, K, I, D_lat, 16.0f, 0);
    ink::launch_nemochonk_mxfp4_expert_w2_accum(d_inter, d_ids, d_wts, d_w2, d_w2s, d_ylat, T, K, D_lat, I, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_y(T * D_lat);
    CHECK_CUDA(cudaMemcpy(got_y.data(), d_ylat, got_y.size() * 2, cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        int32_t rids[2]; float rwts[2];
        ink::nemochonk_route_topk_ref(&h_logits[t * E], h_bias.data(), E, K, 3.16f, ink::NemoChonkRouterBiasSpace::Score, rids, rwts);
        std::vector<float> yref(D_lat, 0.0f);
        for (int ki = 0; ki < K; ++ki) {
            int e = rids[ki];
            std::vector<float> inter(I, 0.0f);
            for (int r = 0; r < I; ++r) {
                float acc = 0.0f;
                for (int blk = 0; blk < D_lat / 32; ++blk) {
                    float sc = ink::nemochonk_e8m0_to_f32(h_w1s[(e * I + r) * (D_lat / 32) + blk]);
                    float bacc = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        uint8_t byte = h_w1[(e * I + r) * (D_lat / 2) + blk * 16 + j];
                        bacc += bf16_to_f32(h_lat[t * D_lat + blk * 32 + 2 * j]) * ink::nemochonk_mxfp4_e2m1(byte & 0xF);
                        bacc += bf16_to_f32(h_lat[t * D_lat + blk * 32 + 2 * j + 1]) * ink::nemochonk_mxfp4_e2m1(byte >> 4);
                    }
                    acc += bacc * sc;
                }
                inter[r] = ink::nemochonk_round_bf16_f32(ink::nemochonk_clamped_relu2(acc, 16.0f));
            }
            for (int r = 0; r < D_lat; ++r) {
                float acc = 0.0f;
                for (int blk = 0; blk < I / 32; ++blk) {
                    float sc = ink::nemochonk_e8m0_to_f32(h_w2s[(e * D_lat + r) * (I / 32) + blk]);
                    float bacc = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        uint8_t byte = h_w2[(e * D_lat + r) * (I / 2) + blk * 16 + j];
                        bacc += inter[blk * 32 + 2 * j] * ink::nemochonk_mxfp4_e2m1(byte & 0xF);
                        bacc += inter[blk * 32 + 2 * j + 1] * ink::nemochonk_mxfp4_e2m1(byte >> 4);
                    }
                    acc += bacc * sc;
                }
                yref[r] += rwts[ki] * acc;
            }
        }
        for (int r = 0; r < D_lat; ++r) {
            EXPECT_CLOSE(bf16_to_f32(got_y[t * D_lat + r]), yref[r], 0.05f + 0.01f * std::fabs(yref[r]), "mxfp4_moe");
        }
    }

    cudaFree(d_logits); cudaFree(d_bias); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_ylat);
    cudaFree(d_w1); cudaFree(d_w1s); cudaFree(d_w2); cudaFree(d_w2s);
    printf("[PASS] test_mxfp4_moe_and_router\n");
    ++g_pass;
}

static void test_dsa_indexer_and_sparse_mqa() {
    const int T = 4, n_heads = 4, head_dim = 256, idx_heads = 4, idx_dim = 128, topk = 8, max_seq = 16;
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<__nv_bfloat16> h_q(T * n_heads * head_dim), h_k(T * head_dim), h_v(T * head_dim);
    std::vector<__nv_bfloat16> h_iq(T * idx_heads * idx_dim), h_ik(T * idx_dim), h_iw(T * idx_heads);
    std::vector<__nv_bfloat16> h_knw(idx_dim), h_knb(idx_dim);
    for (auto& x : h_q) x = f32_to_bf16(dist(rng));
    for (auto& x : h_k) x = f32_to_bf16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16(dist(rng));
    for (auto& x : h_iq) x = f32_to_bf16(dist(rng));
    for (auto& x : h_ik) x = f32_to_bf16(dist(rng));
    for (auto& x : h_iw) x = f32_to_bf16(0.5f + dist(rng));
    for (auto& x : h_knw) x = f32_to_bf16(1.0f);
    for (auto& x : h_knb) x = f32_to_bf16(0.0f);

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_out, *d_iq, *d_ik, *d_iw, *d_knw, *d_knb;
    uint8_t *d_iq_fp8, *d_ik_cache, *d_kv_cache;
    float *d_iw_sc, *d_scores;
    int32_t* d_topk;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_out, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_iq, h_iq.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_ik, h_ik.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_iw, h_iw.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_knw, idx_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_knb, idx_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_iq_fp8, T * idx_heads * idx_dim));
    CHECK_CUDA(cudaMalloc(&d_ik_cache, max_seq * ink::kNemoChonkIndexerRowBytes));
    CHECK_CUDA(cudaMalloc(&d_kv_cache, max_seq * ink::kNemoChonkKvRowBytes));
    CHECK_CUDA(cudaMalloc(&d_iw_sc, T * idx_heads * 4));
    CHECK_CUDA(cudaMalloc(&d_scores, T * max_seq * 4));
    CHECK_CUDA(cudaMalloc(&d_topk, T * topk * 4));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_knw, h_knw.data(), idx_dim * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_knb, h_knb.data(), idx_dim * 2, cudaMemcpyHostToDevice));

    float w_sc = 1.0f / std::sqrt((float)idx_dim * (float)idx_heads);
    ink::launch_nemochonk_indexer_q_quant_scale(d_iq, d_iw, d_iq_fp8, d_iw_sc, T, idx_heads, idx_dim, w_sc, 1e-10f, 0);
    ink::launch_nemochonk_indexer_k_norm_cache_write(d_ik, d_knw, d_knb, d_ik_cache, T, 0, nullptr, idx_dim, 1e-6f, 1e-10f, 0);
    ink::launch_nemochonk_indexer_score_topk(d_iq_fp8, d_iw_sc, d_ik_cache, d_scores, d_topk, T, 0, nullptr, idx_heads, idx_dim, topk, max_seq, 0);
    ink::launch_nemochonk_kv_fp8_cache_write(d_k, d_v, d_kv_cache, T, 0, nullptr, head_dim, 0.0f, 0);
    ink::launch_nemochonk_sparse_mqa_attn(d_q, d_kv_cache, d_topk, d_out, T, n_heads, head_dim, topk, 1.0f / 16.0f, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_out(h_q.size());
    CHECK_CUDA(cudaMemcpy(got_out.data(), d_out, got_out.size() * 2, cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> logits(t + 1);
            float m = -1e30f;
            for (int j = 0; j <= t; ++j) {
                float dot = 0.0f;
                for (int c = 0; c < head_dim; ++c) {
                    dot += bf16_to_f32(h_q[(t * n_heads + h) * head_dim + c]) * bf16_to_f32(h_k[j * head_dim + c]);
                }
                logits[j] = dot / 16.0f;
                if (logits[j] > m) m = logits[j];
            }
            float l = 0.0f;
            for (int j = 0; j <= t; ++j) {
                logits[j] = std::exp(logits[j] - m);
                l += logits[j];
            }
            for (int c = 0; c < head_dim; ++c) {
                float acc = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    acc += (logits[j] / l) * bf16_to_f32(h_v[j * head_dim + c]);
                }
                EXPECT_CLOSE(bf16_to_f32(got_out[(t * n_heads + h) * head_dim + c]), acc, 4e-2f, "dsa_sparse_mqa");
            }
        }
    }

    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_out);
    cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_knw); cudaFree(d_knb);
    cudaFree(d_iq_fp8); cudaFree(d_ik_cache); cudaFree(d_kv_cache);
    cudaFree(d_iw_sc); cudaFree(d_scores); cudaFree(d_topk);
    printf("[PASS] test_dsa_indexer_and_sparse_mqa\n");
    ++g_pass;
}

static void test_dsa_indexer_topk_exceeds_seq() {
    const int T = 12, idx_heads = 4, idx_dim = 128, topk = 4, max_seq = 16;
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<__nv_bfloat16> h_iq(T * idx_heads * idx_dim), h_ik(T * idx_dim), h_iw(T * idx_heads);
    std::vector<__nv_bfloat16> h_knw(idx_dim, f32_to_bf16(1.0f)), h_knb(idx_dim, f32_to_bf16(0.0f));
    for (auto& x : h_iq) x = f32_to_bf16(dist(rng));
    for (auto& x : h_ik) x = f32_to_bf16(dist(rng));
    for (auto& x : h_iw) x = f32_to_bf16(1.0f);

    __nv_bfloat16 *d_iq, *d_ik, *d_iw, *d_knw, *d_knb;
    uint8_t *d_iq_fp8, *d_ik_cache;
    float *d_iw_sc, *d_scores;
    int32_t* d_topk;
    CHECK_CUDA(cudaMalloc(&d_iq, h_iq.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_ik, h_ik.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_iw, h_iw.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_knw, idx_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_knb, idx_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_iq_fp8, T * idx_heads * idx_dim));
    CHECK_CUDA(cudaMalloc(&d_ik_cache, max_seq * ink::kNemoChonkIndexerRowBytes));
    CHECK_CUDA(cudaMalloc(&d_iw_sc, T * idx_heads * 4));
    CHECK_CUDA(cudaMalloc(&d_scores, T * max_seq * 4));
    CHECK_CUDA(cudaMalloc(&d_topk, T * topk * 4));

    CHECK_CUDA(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_knw, h_knw.data(), idx_dim * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_knb, h_knb.data(), idx_dim * 2, cudaMemcpyHostToDevice));

    float w_sc = 1.0f / std::sqrt((float)idx_dim * (float)idx_heads);
    ink::launch_nemochonk_indexer_q_quant_scale(d_iq, d_iw, d_iq_fp8, d_iw_sc, T, idx_heads, idx_dim, w_sc, 1e-10f, 0);
    ink::launch_nemochonk_indexer_k_norm_cache_write(d_ik, d_knw, d_knb, d_ik_cache, T, 0, nullptr, idx_dim, 1e-6f, 1e-10f, 0);
    ink::launch_nemochonk_indexer_score_topk(d_iq_fp8, d_iw_sc, d_ik_cache, d_scores, d_topk, T, 0, nullptr, idx_heads, idx_dim, topk, max_seq, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> got_topk(T * topk);
    CHECK_CUDA(cudaMemcpy(got_topk.data(), d_topk, got_topk.size() * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < topk; ++i) {
        int32_t idx = got_topk[(T - 1) * topk + i];
        if (idx < 0 || idx >= T) {
            fprintf(stderr, "FAIL topk_exceeds_seq: invalid idx=%d\n", idx);
            ++g_fail;
            return;
        }
    }
    cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_knw); cudaFree(d_knb);
    cudaFree(d_iq_fp8); cudaFree(d_ik_cache); cudaFree(d_iw_sc); cudaFree(d_scores); cudaFree(d_topk);
    printf("[PASS] test_dsa_indexer_topk_exceeds_seq\n");
    ++g_pass;
}

static void test_mxfp8_online_linear() {
    const int T = 4, N = 128, K = 128;
    std::mt19937 rng(314);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<__nv_bfloat16> h_x(T * K);
    std::vector<uint16_t> h_w_bf16(N * K);
    for (auto& x : h_x) x = f32_to_bf16(dist(rng));
    for (auto& w : h_w_bf16) {
        __nv_bfloat16 b = f32_to_bf16(dist(rng));
        std::memcpy(&w, &b, 2);
    }
    std::vector<uint8_t> h_w_fp8((size_t)N * (size_t)K), h_w_su8((size_t)N * (size_t)(K / 32));
    ink::nemochonk_quantize_bf16_to_mxfp8_block32(h_w_bf16.data(), h_w_fp8.data(), h_w_su8.data(), N, K);

    __nv_bfloat16 *d_x, *d_y;
    uint8_t *d_w, *d_s;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_y, T * N * 2));
    CHECK_CUDA(cudaMalloc(&d_w, h_w_fp8.size()));
    CHECK_CUDA(cudaMalloc(&d_s, h_w_su8.size()));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w_fp8.data(), h_w_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s, h_w_su8.data(), h_w_su8.size(), cudaMemcpyHostToDevice));

    ink::launch_nemochonk_mxfp8_linear(d_x, d_w, nullptr, d_s, d_y, 1, N, K, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got1(N);
    CHECK_CUDA(cudaMemcpy(got1.data(), d_y, N * 2, cudaMemcpyDeviceToHost));

    ink::launch_nemochonk_mxfp8_linear(d_x, d_w, nullptr, d_s, d_y, T, N, K, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> got4(T * N);
    CHECK_CUDA(cudaMemcpy(got4.data(), d_y, T * N * 2, cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < N; ++r) {
            float ref = 0.0f;
            for (int c = 0; c < K; ++c) {
                float xv = bf16_to_f32(h_x[t * K + c]);
                float sc = ink::nemochonk_e8m0_to_f32(h_w_su8[r * (K / 32) + (c / 32)]);
                float wv = ink::nemochonk_fp8_e4m3_to_f32(h_w_fp8[r * K + c]) * sc;
                ref += xv * wv;
            }
            EXPECT_CLOSE(bf16_to_f32(got4[t * N + r]), ref, 2e-2f, "mxfp8_linear_t4");
            if (t == 0) {
                EXPECT_CLOSE(bf16_to_f32(got1[r]), ref, 2e-2f, "mxfp8_linear_t1");
            }
        }
    }
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_w); cudaFree(d_s);
    printf("[PASS] test_mxfp8_online_linear\n");
    ++g_pass;
}

static void test_gdp_checkpoint_rollback() {
    const int T = 4, H = 2, dk = 128, dv = 64, P = 3, Kconv = 4;
    const int q_dim = H * dk;
    std::mt19937 rng(2718);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);

    std::vector<__nv_bfloat16> h_q(T * q_dim), h_wconv(q_dim * Kconv);
    std::vector<__nv_bfloat16> h_k(T * H * P * dk), h_v(T * H * P * dv);
    std::vector<__nv_bfloat16> h_dec(T * H), h_beta(T * H * P);
    std::vector<float> h_A(H, -0.5f), h_dt(H, 0.1f);
    for (auto& x : h_q) x = f32_to_bf16(dist(rng));
    for (auto& x : h_wconv) x = f32_to_bf16(dist(rng));
    for (auto& x : h_k) x = f32_to_bf16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16(dist(rng));
    for (auto& x : h_dec) x = f32_to_bf16(dist(rng));
    for (auto& x : h_beta) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *d_q, *d_wconv, *d_qout, *d_cstate, *d_cckpt, *d_cstate2;
    __nv_bfloat16 *d_k, *d_v, *d_dec, *d_beta, *d_y;
    float *d_A, *d_dt, *d_ssm, *d_sckpt, *d_ssm2;
    const size_t cbytes = (size_t)q_dim * (Kconv - 1) * 2;
    const size_t sbytes = (size_t)H * dv * dk * 4;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_wconv, h_wconv.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_qout, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_cstate, cbytes));
    CHECK_CUDA(cudaMalloc(&d_cckpt, (size_t)T * cbytes));
    CHECK_CUDA(cudaMalloc(&d_cstate2, cbytes));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_dec, h_dec.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_beta, h_beta.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_y, T * H * dv * 2));
    CHECK_CUDA(cudaMalloc(&d_A, H * 4));
    CHECK_CUDA(cudaMalloc(&d_dt, H * 4));
    CHECK_CUDA(cudaMalloc(&d_ssm, sbytes));
    CHECK_CUDA(cudaMalloc(&d_sckpt, (size_t)T * sbytes));
    CHECK_CUDA(cudaMalloc(&d_ssm2, sbytes));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wconv, h_wconv.data(), h_wconv.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt, h_dt.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_cstate, 0, cbytes));
    CHECK_CUDA(cudaMemset(d_cstate2, 0, cbytes));
    CHECK_CUDA(cudaMemset(d_ssm, 0, sbytes));
    CHECK_CUDA(cudaMemset(d_ssm2, 0, sbytes));

    ink::launch_nemochonk_gdp_conv1d_silu(d_q, d_wconv, d_cstate, d_qout, T, q_dim, Kconv, 0, d_cckpt);
    ink::launch_nemochonk_gdp_recurrence(d_qout, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_ssm, d_y, T, H, dk, dv, P, false, 0.0f, 0, d_sckpt);

    ink::launch_nemochonk_gdp_conv1d_silu(d_q, d_wconv, d_cstate2, d_qout, 2, q_dim, Kconv, 0, nullptr);
    ink::launch_nemochonk_gdp_recurrence(d_qout, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_ssm2, d_y, 2, H, dk, dv, P, false, 0.0f, 0, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> got_c(q_dim * (Kconv - 1)), ref_c(q_dim * (Kconv - 1));
    std::vector<float> got_s(H * dv * dk), ref_s(H * dv * dk);
    CHECK_CUDA(cudaMemcpy(got_c.data(), reinterpret_cast<const uint8_t*>(d_cckpt) + 1 * cbytes, cbytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref_c.data(), d_cstate2, cbytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_s.data(), reinterpret_cast<const uint8_t*>(d_sckpt) + 1 * sbytes, sbytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref_s.data(), d_ssm2, sbytes, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < got_c.size(); ++i) {
        if (got_c[i] != ref_c[i]) {
            fprintf(stderr, "FAIL gdp_conv_ckpt mismatch at %zu\n", i);
            ++g_fail;
            return;
        }
    }
    for (size_t i = 0; i < got_s.size(); ++i) {
        EXPECT_CLOSE(got_s[i], ref_s[i], 1e-6f, "gdp_ssm_ckpt");
    }

    cudaFree(d_q); cudaFree(d_wconv); cudaFree(d_qout); cudaFree(d_cstate); cudaFree(d_cckpt); cudaFree(d_cstate2);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_dec); cudaFree(d_beta); cudaFree(d_y);
    cudaFree(d_A); cudaFree(d_dt); cudaFree(d_ssm); cudaFree(d_sckpt); cudaFree(d_ssm2);
    printf("[PASS] test_gdp_checkpoint_rollback\n");
    ++g_pass;
}

static void test_mxfp8_lm_head_f32_and_batch_gdp_dsa() {
    const int B = 2, N = 128, K = 128;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<__nv_bfloat16> h_x(B * K);
    std::vector<uint16_t> h_w_bf16(N * K);
    for (auto& v : h_x) v = f32_to_bf16(dist(rng));
    for (auto& w : h_w_bf16) {
        __nv_bfloat16 b = f32_to_bf16(dist(rng));
        std::memcpy(&w, &b, 2);
    }
    std::vector<uint8_t> h_w_fp8((size_t)N * K), h_w_su8((size_t)N * (K / 32));
    ink::nemochonk_quantize_bf16_to_mxfp8_block32(h_w_bf16.data(), h_w_fp8.data(), h_w_su8.data(), N, K);

    __nv_bfloat16* d_x = nullptr;
    uint8_t *d_w = nullptr, *d_s = nullptr;
    float* d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_w, h_w_fp8.size()));
    CHECK_CUDA(cudaMalloc(&d_s, h_w_su8.size()));
    CHECK_CUDA(cudaMalloc(&d_y, B * N * 4));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w, h_w_fp8.data(), h_w_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_s, h_w_su8.data(), h_w_su8.size(), cudaMemcpyHostToDevice));

    ink::launch_nemochonk_mxfp8_linear_f32(d_x, d_w, nullptr, d_s, d_y, B, N, K, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<float> got_y(B * N);
    CHECK_CUDA(cudaMemcpy(got_y.data(), d_y, got_y.size() * 4, cudaMemcpyDeviceToHost));
    for (int t = 0; t < B; ++t) {
        for (int r = 0; r < N; ++r) {
            float ref = 0.0f;
            for (int c = 0; c < K; ++c) {
                float xv = bf16_to_f32(h_x[t * K + c]);
                float sc = ink::nemochonk_e8m0_to_f32(h_w_su8[r * (K / 32) + (c / 32)]);
                float wv = ink::nemochonk_fp8_e4m3_to_f32(h_w_fp8[r * K + c]) * sc;
                ref += xv * wv;
            }
            EXPECT_CLOSE(got_y[t * N + r], ref, 2e-2f, "mxfp8_lm_head_f32");
        }
    }
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_s); cudaFree(d_y);

    const int H = 2, dk = 128, dv = 64, P = 3, Kconv = 4;
    const int q_dim = H * dk;
    std::vector<__nv_bfloat16> h_q(B * q_dim), h_wc(q_dim * Kconv);
    std::vector<__nv_bfloat16> h_k(B * H * P * dk), h_v(B * H * P * dv);
    std::vector<__nv_bfloat16> h_dec(B * H), h_beta(B * H * P);
    std::vector<float> h_A(H, -0.4f), h_dt(H, 0.1f);
    for (auto& v : h_q) v = f32_to_bf16(dist(rng));
    for (auto& v : h_wc) v = f32_to_bf16(dist(rng));
    for (auto& v : h_k) v = f32_to_bf16(dist(rng));
    for (auto& v : h_v) v = f32_to_bf16(dist(rng));
    for (auto& v : h_dec) v = f32_to_bf16(dist(rng));
    for (auto& v : h_beta) v = f32_to_bf16(dist(rng));

    const size_t cbytes = (size_t)q_dim * (Kconv - 1) * 2;
    const size_t sbytes = (size_t)H * dv * dk * 4;
    __nv_bfloat16 *d_q, *d_wc, *d_qout_b, *d_qout_s, *d_k, *d_v, *d_dec, *d_beta, *d_yb, *d_ys;
    __nv_bfloat16 *d_cs0, *d_cs1, *d_cs0_ref, *d_cs1_ref;
    float *d_A, *d_dt, *d_ss0, *d_ss1, *d_ss0_ref, *d_ss1_ref;
    __nv_bfloat16** d_cs_ptrs;
    float** d_ss_ptrs;
    int32_t* d_slots;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_wc, h_wc.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_qout_b, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_qout_s, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_dec, h_dec.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_beta, h_beta.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_yb, B * H * dv * 2));
    CHECK_CUDA(cudaMalloc(&d_ys, B * H * dv * 2));
    CHECK_CUDA(cudaMalloc(&d_A, H * 4));
    CHECK_CUDA(cudaMalloc(&d_dt, H * 4));
    CHECK_CUDA(cudaMalloc(&d_cs0, cbytes));
    CHECK_CUDA(cudaMalloc(&d_cs1, cbytes));
    CHECK_CUDA(cudaMalloc(&d_cs0_ref, cbytes));
    CHECK_CUDA(cudaMalloc(&d_cs1_ref, cbytes));
    CHECK_CUDA(cudaMalloc(&d_ss0, sbytes));
    CHECK_CUDA(cudaMalloc(&d_ss1, sbytes));
    CHECK_CUDA(cudaMalloc(&d_ss0_ref, sbytes));
    CHECK_CUDA(cudaMalloc(&d_ss1_ref, sbytes));
    CHECK_CUDA(cudaMalloc(&d_cs_ptrs, 2 * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMalloc(&d_ss_ptrs, 2 * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&d_slots, B * 4));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wc, h_wc.data(), h_wc.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt, h_dt.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_cs0, 0, cbytes)); CHECK_CUDA(cudaMemset(d_cs1, 0, cbytes));
    CHECK_CUDA(cudaMemset(d_cs0_ref, 0, cbytes)); CHECK_CUDA(cudaMemset(d_cs1_ref, 0, cbytes));
    CHECK_CUDA(cudaMemset(d_ss0, 0, sbytes)); CHECK_CUDA(cudaMemset(d_ss1, 0, sbytes));
    CHECK_CUDA(cudaMemset(d_ss0_ref, 0, sbytes)); CHECK_CUDA(cudaMemset(d_ss1_ref, 0, sbytes));

    __nv_bfloat16* h_cs_ptrs[2] = {d_cs0, d_cs1};
    float* h_ss_ptrs[2] = {d_ss0, d_ss1};
    int32_t h_slots[2] = {1, 0};
    CHECK_CUDA(cudaMemcpy(d_cs_ptrs, h_cs_ptrs, sizeof(h_cs_ptrs), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ss_ptrs, h_ss_ptrs, sizeof(h_ss_ptrs), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_slots, h_slots, sizeof(h_slots), cudaMemcpyHostToDevice));

    ink::launch_nemochonk_gdp_conv1d_silu_batch(d_q, d_wc, d_cs_ptrs, d_slots, d_qout_b, B, q_dim, Kconv, 0);
    ink::launch_nemochonk_gdp_recurrence_batch(d_qout_b, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_ss_ptrs, d_slots, d_yb, B, H, dk, dv, P, false, 0.0f, 0);

    ink::launch_nemochonk_gdp_conv1d_silu(d_q, d_wc, d_cs1_ref, d_qout_s, 1, q_dim, Kconv, 0);
    ink::launch_nemochonk_gdp_recurrence(d_qout_s, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_ss1_ref, d_ys, 1, H, dk, dv, P, false, 0.0f, 0);
    ink::launch_nemochonk_gdp_conv1d_silu(d_q + q_dim, d_wc, d_cs0_ref, d_qout_s + q_dim, 1, q_dim, Kconv, 0);
    ink::launch_nemochonk_gdp_recurrence(
        d_qout_s + q_dim, d_k + H * P * dk, d_v + H * P * dv, d_dec + H, d_beta + H * P,
        d_A, d_dt, d_ss0_ref, d_ys + H * dv, 1, H, dk, dv, P, false, 0.0f, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_b(B * H * dv), ref_s(B * H * dv);
    CHECK_CUDA(cudaMemcpy(got_b.data(), d_yb, got_b.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref_s.data(), d_ys, ref_s.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < got_b.size(); ++i) {
        EXPECT_CLOSE(bf16_to_f32(got_b[i]), bf16_to_f32(ref_s[i]), 1e-4f, "batch_gdp_parity");
    }

    cudaFree(d_q); cudaFree(d_wc); cudaFree(d_qout_b); cudaFree(d_qout_s);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_dec); cudaFree(d_beta);
    cudaFree(d_yb); cudaFree(d_ys); cudaFree(d_A); cudaFree(d_dt);
    cudaFree(d_cs0); cudaFree(d_cs1); cudaFree(d_cs0_ref); cudaFree(d_cs1_ref);
    cudaFree(d_ss0); cudaFree(d_ss1); cudaFree(d_ss0_ref); cudaFree(d_ss1_ref);
    cudaFree(d_cs_ptrs); cudaFree(d_ss_ptrs); cudaFree(d_slots);
    printf("[PASS] test_mxfp8_lm_head_f32_and_batch_gdp_dsa\n");
    ++g_pass;
}

static void test_flash_grouped_mxfp4_and_tiled_mxfp8() {
    std::mt19937 rng(5150);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const int T4 = 4, N = 64, K = 5632;
    std::vector<__nv_bfloat16> h_x(T4 * K);
    std::vector<uint16_t> h_w_bf16(N * K);
    for (auto& v : h_x) v = f32_to_bf16(dist(rng));
    for (auto& v : h_w_bf16) {
        __nv_bfloat16 b = f32_to_bf16(dist(rng));
        uint16_t u = 0;
        std::memcpy(&u, &b, 2);
        v = u;
    }
    std::vector<uint8_t> h_fp8(N * K), h_su8(N * (K / 32));
    ink::nemochonk_quantize_bf16_to_mxfp8_block32(h_w_bf16.data(), h_fp8.data(), h_su8.data(), N, K);

    __nv_bfloat16 *d_x, *d_y;
    uint8_t *d_fp8, *d_su8;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_y, T4 * N * 2));
    CHECK_CUDA(cudaMalloc(&d_fp8, h_fp8.size()));
    CHECK_CUDA(cudaMalloc(&d_su8, h_su8.size()));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_fp8, h_fp8.data(), h_fp8.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_su8, h_su8.data(), h_su8.size(), cudaMemcpyHostToDevice));

    ink::launch_nemochonk_mxfp8_linear(d_x, d_fp8, nullptr, d_su8, d_y, T4, N, K, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> got_y(T4 * N);
    CHECK_CUDA(cudaMemcpy(got_y.data(), d_y, got_y.size() * 2, cudaMemcpyDeviceToHost));
    for (int t = 0; t < T4; ++t) {
        for (int n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) {
                __nv_bfloat16 wb;
                std::memcpy(&wb, &h_w_bf16[n * K + k], 2);
                ref += bf16_to_f32(h_x[t * K + k]) * bf16_to_f32(wb);
            }
            EXPECT_CLOSE(bf16_to_f32(got_y[t * N + n]), ref, 2.5f, "tiled_mxfp8_5632");
        }
    }
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_fp8); cudaFree(d_su8);

    const int Tg = 6, topk = 2, E = 3, I = 128, D_lat = 64;
    std::vector<__nv_bfloat16> h_lat(Tg * D_lat);
    for (auto& v : h_lat) v = f32_to_bf16(dist(rng));
    std::vector<int32_t> h_slots = {0, 1, 0, 2, 1, 2, 0, 1, 2, 0, 1, 0};
    std::vector<float> h_wts(Tg * topk, 0.5f);
    std::vector<uint8_t> h_w1(E * I * (D_lat / 2)), h_w1s(E * I * (D_lat / 32), 127u);
    std::vector<uint8_t> h_w2(E * D_lat * (I / 2)), h_w2s(E * D_lat * (I / 32), 127u);
    std::uniform_int_distribution<int> udist(0, 255);
    for (auto& b : h_w1) b = (uint8_t)udist(rng);
    for (auto& b : h_w2) b = (uint8_t)udist(rng);

    __nv_bfloat16 *d_hl, *d_inter, *d_y_ref, *d_y_grp;
    float *d_wts, *d_yf32;
    int32_t *d_sids, *d_gs, *d_go, *d_gt, *d_gk;
    uint8_t *d_w1, *d_w1s, *d_w2, *d_w2s;
    CHECK_CUDA(cudaMalloc(&d_hl, h_lat.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_inter, Tg * topk * I * 2));
    CHECK_CUDA(cudaMalloc(&d_y_ref, Tg * D_lat * 2));
    CHECK_CUDA(cudaMalloc(&d_y_grp, Tg * D_lat * 2));
    CHECK_CUDA(cudaMalloc(&d_wts, h_wts.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_yf32, Tg * D_lat * 4));
    CHECK_CUDA(cudaMalloc(&d_sids, h_slots.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_gs, E * 4));
    CHECK_CUDA(cudaMalloc(&d_go, (E + 1) * 4));
    CHECK_CUDA(cudaMalloc(&d_gt, Tg * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_gk, Tg * topk * 4));
    CHECK_CUDA(cudaMalloc(&d_w1, h_w1.size()));
    CHECK_CUDA(cudaMalloc(&d_w1s, h_w1s.size()));
    CHECK_CUDA(cudaMalloc(&d_w2, h_w2.size()));
    CHECK_CUDA(cudaMalloc(&d_w2s, h_w2s.size()));

    CHECK_CUDA(cudaMemcpy(d_hl, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sids, h_slots.data(), h_slots.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice));

    ink::launch_nemochonk_mxfp4_expert_w1_clamped_relu2(d_hl, d_sids, d_w1, d_w1s, d_inter, Tg, topk, I, D_lat, 16.0f, 0);
    ink::launch_nemochonk_mxfp4_expert_w2_accum(d_inter, d_sids, d_wts, d_w2, d_w2s, d_y_ref, Tg, topk, D_lat, I, 0, d_yf32, false);

    auto run_wave = [&](int e_lo, int e_hi, bool acc) {
        std::vector<int32_t> gs, go = {0}, gt, gk;
        for (int e = e_lo; e < e_hi; ++e) {
            int cnt = 0;
            for (int t = 0; t < Tg; ++t) {
                for (int k = 0; k < topk; ++k) {
                    if (h_slots[t * topk + k] == e) {
                        gt.push_back(t);
                        gk.push_back(k);
                        ++cnt;
                    }
                }
            }
            if (cnt > 0) {
                gs.push_back(e);
                go.push_back(go.back() + cnt);
            }
        }
        CHECK_CUDA(cudaMemcpy(d_gs, gs.data(), gs.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_go, go.data(), go.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gt, gt.data(), gt.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_gk, gk.data(), gk.size() * 4, cudaMemcpyHostToDevice));
        ink::launch_nemochonk_mxfp4_expert_grouped(
            d_hl, d_gs, d_go, d_gt, d_gk, d_wts, d_w1, d_w1s, d_w2, d_w2s,
            d_inter, d_yf32, d_y_grp, Tg, topk, (int)gs.size(), I, D_lat, 16.0f, acc, 0);
    };
    run_wave(0, 2, false);
    run_wave(2, 3, true);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> ref_v(Tg * D_lat), grp_v(Tg * D_lat);
    CHECK_CUDA(cudaMemcpy(ref_v.data(), d_y_ref, ref_v.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(grp_v.data(), d_y_grp, grp_v.size() * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < ref_v.size(); ++i) {
        EXPECT_CLOSE(bf16_to_f32(grp_v[i]), bf16_to_f32(ref_v[i]), 5e-2f, "grouped_mxfp4_parity");
    }

    cudaFree(d_hl); cudaFree(d_inter); cudaFree(d_y_ref); cudaFree(d_y_grp);
    cudaFree(d_wts); cudaFree(d_yf32); cudaFree(d_sids);
    cudaFree(d_gs); cudaFree(d_go); cudaFree(d_gt); cudaFree(d_gk);
    cudaFree(d_w1); cudaFree(d_w1s); cudaFree(d_w2); cudaFree(d_w2s);
    printf("[PASS] test_flash_grouped_mxfp4_and_tiled_mxfp8\n");
    ++g_pass;
}

int main() {
    test_wide_residual();
    test_gdp_kernels();
    test_mxfp4_moe_and_router();
    test_dsa_indexer_and_sparse_mqa();
    test_dsa_indexer_topk_exceeds_seq();
    test_mxfp8_online_linear();
    test_gdp_checkpoint_rollback();
    test_mxfp8_lm_head_f32_and_batch_gdp_dsa();
    test_flash_grouped_mxfp4_and_tiled_mxfp8();
    printf("NemoChonk CUDA kernel tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
