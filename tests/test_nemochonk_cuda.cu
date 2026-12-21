#include "models/nemochonk/config.hpp"
#include "models/nemochonk/cuda/dflash2.cuh"
#include "models/nemochonk/cuda/kernels.cuh"
#include "models/nemochonk/cuda/dsa_kernels.cuh"
#include "models/inkling/cuda/kernels.cuh"
#include "cuda/kernels_exl3.cuh"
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

    {
        const int Tp = 48, Hp = 4, dkp = 128, dvp = 64, Nhp = 3;
        std::vector<__nv_bfloat16> pq(Tp * Hp * dkp), pk(Tp * Hp * Nhp * dkp), pv(Tp * Hp * Nhp * dvp);
        std::vector<__nv_bfloat16> pdec(Tp * Hp), pbeta(Tp * Hp * Nhp);
        std::vector<float> pA(Hp), pdt(Hp);
        for (auto& x : pq) x = f32_to_bf16(dist(rng));
        for (auto& x : pk) x = f32_to_bf16(dist(rng));
        for (auto& x : pv) x = f32_to_bf16(dist(rng));
        for (auto& x : pdec) x = f32_to_bf16(dist(rng));
        for (auto& x : pbeta) x = f32_to_bf16(dist(rng));
        for (auto& x : pA) x = dist(rng) * 0.5f;
        for (auto& x : pdt) x = dist(rng) * 0.5f;

        __nv_bfloat16 *dpq, *dpk, *dpv, *dpdec, *dpbeta, *dpy;
        float *dpA, *dpdt, *dpssm;
        CHECK_CUDA(cudaMalloc(&dpq, pq.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpk, pk.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpv, pv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpdec, pdec.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpbeta, pbeta.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpy, Tp * Hp * dvp * 2));
        CHECK_CUDA(cudaMalloc(&dpA, Hp * 4));
        CHECK_CUDA(cudaMalloc(&dpdt, Hp * 4));
        CHECK_CUDA(cudaMalloc(&dpssm, Hp * dvp * dkp * 4));
        CHECK_CUDA(cudaMemcpy(dpq, pq.data(), pq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpk, pk.data(), pk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpv, pv.data(), pv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpdec, pdec.data(), pdec.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpbeta, pbeta.data(), pbeta.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpA, pA.data(), Hp * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpdt, pdt.data(), Hp * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(dpssm, 0, Hp * dvp * dkp * 4));

        ink::launch_nemochonk_gdp_recurrence(dpq, dpk, dpv, dpdec, dpbeta, dpA, dpdt, dpssm, dpy, Tp, Hp, dkp, dvp, Nhp, true, -20.0f, 0);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> pgot(Tp * Hp * dvp);
        CHECK_CUDA(cudaMemcpy(pgot.data(), dpy, pgot.size() * 2, cudaMemcpyDeviceToHost));

        std::vector<float> pS(Hp * dvp * dkp, 0.0f);
        for (int t = 0; t < Tp; ++t) {
            for (int h = 0; h < Hp; ++h) {
                float dec = bf16_to_f32(pdec[t * Hp + h]);
                float xsp = dec + pdt[h];
                float sp = xsp > 20.0f ? xsp : std::log1p(std::exp(xsp));
                float g = -std::exp(pA[h]) * sp;
                if (g < -20.0f) g = -20.0f;
                float dm = std::exp(g);
                for (int i = 0; i < dvp * dkp; ++i) pS[h * dvp * dkp + i] *= dm;
                for (int j = 0; j < Nhp; ++j) {
                    float b = 1.0f / (1.0f + std::exp(-bf16_to_f32(pbeta[(t * Hp + h) * Nhp + j])));
                    std::vector<float> kh(dkp);
                    float kn = 0.0f;
                    for (int c = 0; c < dkp; ++c) {
                        kh[c] = bf16_to_f32(pk[((t * Hp + h) * Nhp + j) * dkp + c]);
                        kn += kh[c] * kh[c];
                    }
                    kn = std::sqrt(kn) + 1e-6f;
                    for (int c = 0; c < dkp; ++c) kh[c] /= kn;
                    for (int r = 0; r < dvp; ++r) {
                        float pred = 0.0f;
                        for (int c = 0; c < dkp; ++c) pred += pS[(h * dvp + r) * dkp + c] * kh[c];
                        float err = b * (bf16_to_f32(pv[((t * Hp + h) * Nhp + j) * dvp + r]) - pred);
                        for (int c = 0; c < dkp; ++c) pS[(h * dvp + r) * dkp + c] += err * kh[c];
                    }
                }
                std::vector<float> qh(dkp);
                float qn = 0.0f;
                for (int c = 0; c < dkp; ++c) {
                    qh[c] = bf16_to_f32(pq[(t * Hp + h) * dkp + c]);
                    qn += qh[c] * qh[c];
                }
                qn = std::sqrt(qn) + 1e-6f;
                for (int c = 0; c < dkp; ++c) qh[c] /= qn;
                for (int r = 0; r < dvp; ++r) {
                    float dot = 0.0f;
                    for (int c = 0; c < dkp; ++c) dot += pS[(h * dvp + r) * dkp + c] * qh[c];
                    float ref = ink::nemochonk_round_bf16_f32(dot / std::sqrt((float)dkp));
                    EXPECT_CLOSE(bf16_to_f32(pgot[(t * Hp + h) * dvp + r]), ref, 2e-2f, "gdp_recurrence_prefill_t48");
                }
            }
        }
        cudaFree(dpq); cudaFree(dpk); cudaFree(dpv); cudaFree(dpdec); cudaFree(dpbeta);
        cudaFree(dpy); cudaFree(dpA); cudaFree(dpdt); cudaFree(dpssm);
    }

    {
        const int Tc = 48, Cc = 384;
        std::vector<__nv_bfloat16> cx(Tc * Cc), cw(Cc * 4), cst0(Cc * 3);
        for (auto& v : cx) v = f32_to_bf16(dist(rng));
        for (auto& v : cw) v = f32_to_bf16(dist(rng));
        for (auto& v : cst0) v = f32_to_bf16(dist(rng));
        __nv_bfloat16 *dcx, *dcw, *dcst_par, *dcst_ref, *dco_par, *dco_ref;
        CHECK_CUDA(cudaMalloc(&dcx, cx.size() * 2));
        CHECK_CUDA(cudaMalloc(&dcw, cw.size() * 2));
        CHECK_CUDA(cudaMalloc(&dcst_par, cst0.size() * 2));
        CHECK_CUDA(cudaMalloc(&dcst_ref, cst0.size() * 2));
        CHECK_CUDA(cudaMalloc(&dco_par, cx.size() * 2));
        CHECK_CUDA(cudaMalloc(&dco_ref, cx.size() * 2));
        CHECK_CUDA(cudaMemcpy(dcx, cx.data(), cx.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcw, cw.data(), cw.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcst_par, cst0.data(), cst0.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dcst_ref, cst0.data(), cst0.size() * 2, cudaMemcpyHostToDevice));
        ink::launch_nemochonk_gdp_conv1d_silu(dcx, dcw, dcst_par, dco_par, Tc, Cc, 4, 0);
        for (int t = 0; t < Tc; ++t) {
            ink::launch_nemochonk_gdp_conv1d_silu(dcx + (size_t)t * Cc, dcw, dcst_ref, dco_ref + (size_t)t * Cc, 1, Cc, 4, 0);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> o_par(cx.size()), o_ref(cx.size()), s_par(cst0.size()), s_ref(cst0.size());
        CHECK_CUDA(cudaMemcpy(o_par.data(), dco_par, o_par.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(o_ref.data(), dco_ref, o_ref.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(s_par.data(), dcst_par, s_par.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(s_ref.data(), dcst_ref, s_ref.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < o_par.size(); ++i) {
            EXPECT_CLOSE(bf16_to_f32(o_par[i]), bf16_to_f32(o_ref[i]), 1e-3f, "gdp_conv1d_prefill_out");
        }
        for (size_t i = 0; i < s_par.size(); ++i) {
            EXPECT_CLOSE(bf16_to_f32(s_par[i]), bf16_to_f32(s_ref[i]), 1e-5f, "gdp_conv1d_prefill_state");
        }
        cudaFree(dcx); cudaFree(dcw); cudaFree(dcst_par); cudaFree(dcst_ref); cudaFree(dco_par); cudaFree(dco_ref);
    }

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

    {
        const int Tp = 24, Hp = 16, Dp = 256, Kp = 20;
        std::vector<__nv_bfloat16> pq(Tp * Hp * Dp), pk(Tp * Dp), pv(Tp * Dp);
        for (auto& x : pq) x = f32_to_bf16(dist(rng));
        for (auto& x : pk) x = f32_to_bf16(dist(rng));
        for (auto& x : pv) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> ptopk(Tp * Kp, -1);
        for (int t = 0; t < Tp; ++t) {
            int n = std::min(t + 1, Kp);
            for (int i = 0; i < n; ++i) ptopk[t * Kp + i] = t - i;
        }
        __nv_bfloat16 *dpq, *dpk, *dpv, *dpout, *dpref;
        uint8_t* dpkv;
        int32_t* dptopk;
        CHECK_CUDA(cudaMalloc(&dpq, pq.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpk, pk.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpv, pv.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpout, pq.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpref, pq.size() * 2));
        CHECK_CUDA(cudaMalloc(&dpkv, Tp * ink::kNemoChonkKvRowBytes));
        CHECK_CUDA(cudaMalloc(&dptopk, ptopk.size() * 4));
        CHECK_CUDA(cudaMemcpy(dpq, pq.data(), pq.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpk, pk.data(), pk.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dpv, pv.data(), pv.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(dptopk, ptopk.data(), ptopk.size() * 4, cudaMemcpyHostToDevice));
        ink::launch_nemochonk_kv_fp8_cache_write(dpk, dpv, dpkv, Tp, 0, nullptr, Dp, 0.0f, 0);
        ink::launch_nemochonk_sparse_mqa_attn(dpq, dpkv, dptopk, dpout, Tp, Hp, Dp, Kp, 1.0f / 16.0f, 0);
        for (int t = 0; t < Tp; ++t) {
            ink::launch_nemochonk_sparse_mqa_attn(
                dpq + (size_t)t * Hp * Dp, dpkv, dptopk + (size_t)t * Kp,
                dpref + (size_t)t * Hp * Dp, 1, Hp, Dp, Kp, 1.0f / 16.0f, 0);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_got(pq.size()), h_ref(pq.size());
        CHECK_CUDA(cudaMemcpy(h_got.data(), dpout, pq.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_ref.data(), dpref, pq.size() * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < pq.size(); ++i) {
            EXPECT_CLOSE(bf16_to_f32(h_got[i]), bf16_to_f32(h_ref[i]), 1e-2f, "dsa_sparse_mqa_prefill8h");
        }
        cudaFree(dpq); cudaFree(dpk); cudaFree(dpv); cudaFree(dpout); cudaFree(dpref); cudaFree(dpkv); cudaFree(dptopk);

        const int Ts = 16, Hs = 4;
        std::vector<float> h_sc(Ts * Hs * Ts);
        for (auto& x : h_sc) x = dist(rng);
        float* d_sc;
        __nv_bfloat16* d_pr;
        CHECK_CUDA(cudaMalloc(&d_sc, h_sc.size() * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_pr, h_sc.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        ink::launch_nemochonk_causal_softmax_f32_to_bf16(d_sc, d_pr, Ts, Hs, 0.25f, 0);
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> h_pr(h_sc.size());
        CHECK_CUDA(cudaMemcpy(h_pr.data(), d_pr, h_pr.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (int t = 0; t < Ts; ++t) {
            for (int h = 0; h < Hs; ++h) {
                float mx = -1e30f;
                for (int j = 0; j <= t; ++j) mx = std::max(mx, h_sc[(t * Hs + h) * Ts + j] * 0.25f);
                float sum = 0.0f;
                for (int j = 0; j <= t; ++j) sum += std::exp(h_sc[(t * Hs + h) * Ts + j] * 0.25f - mx);
                for (int j = 0; j < Ts; ++j) {
                    float ref = (j <= t) ? (std::exp(h_sc[(t * Hs + h) * Ts + j] * 0.25f - mx) / sum) : 0.0f;
                    EXPECT_CLOSE(bf16_to_f32(h_pr[(t * Hs + h) * Ts + j]), ref, 1e-2f, "dsa_causal_softmax");
                }
            }
        }
        cudaFree(d_sc); cudaFree(d_pr);
    }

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

static void test_exl3_dense_and_moe_clamped_relu2_parity() {
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::uniform_int_distribution<int> byte_dist(0, 255);

    auto f32_to_f16_bits = [](float v) -> uint16_t {
        __half h = __float2half(v);
        uint16_t bits = 0;
        std::memcpy(&bits, &h, 2);
        return bits;
    };

    const int N = 256, K = 256;
    const uint32_t bits = 5u;
    const size_t t_bytes = ink::nemochonk_exl3_trellis_bytes_x2(N, K, bits);
    std::vector<uint8_t> h_t(t_bytes);
    for (auto& b : h_t) b = (uint8_t)byte_dist(rng);
    std::vector<uint16_t> h_suh(K), h_svh(N);
    for (int i = 0; i < K; ++i) h_suh[i] = f32_to_f16_bits((i & 1) ? 1.0f : -1.0f);
    for (int i = 0; i < N; ++i) h_svh[i] = f32_to_f16_bits(0.05f * ((i & 1) ? 1.0f : -1.0f));
    std::vector<__nv_bfloat16> h_x_bf16(K);
    std::vector<float> h_x_f32(K);
    for (int i = 0; i < K; ++i) {
        h_x_bf16[i] = f32_to_bf16(dist(rng));
        h_x_f32[i] = bf16_to_f32(h_x_bf16[i]);
    }

    uint8_t* d_t = nullptr;
    uint16_t *d_suh = nullptr, *d_svh = nullptr;
    __nv_bfloat16* d_x_bf16 = nullptr;
    float *d_x_f32 = nullptr, *d_xh = nullptr, *d_y_ref = nullptr, *d_y_got = nullptr;
    CHECK_CUDA(cudaMalloc(&d_t, t_bytes));
    CHECK_CUDA(cudaMalloc(&d_suh, K * 2));
    CHECK_CUDA(cudaMalloc(&d_svh, N * 2));
    CHECK_CUDA(cudaMalloc(&d_x_bf16, K * 2));
    CHECK_CUDA(cudaMalloc(&d_x_f32, K * 4));
    CHECK_CUDA(cudaMalloc(&d_xh, K * 4));
    CHECK_CUDA(cudaMalloc(&d_y_ref, N * 4));
    CHECK_CUDA(cudaMalloc(&d_y_got, N * 4));
    CHECK_CUDA(cudaMemcpy(d_t, h_t.data(), t_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_suh, h_suh.data(), K * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_svh, h_svh.data(), N * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x_bf16, h_x_bf16.data(), K * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x_f32, h_x_f32.data(), K * 4, cudaMemcpyHostToDevice));

    ink::cuda_exl3::launch_exl3_gemv(d_x_f32, d_t, d_suh, d_svh, d_xh, d_y_ref, 1u, (uint32_t)N, (uint32_t)K, bits, 0);
    ink::cuda_exl3::launch_exl3_gemv_from_bf16(
        reinterpret_cast<const uint16_t*>(d_x_bf16), d_t, d_suh, d_svh, d_xh, d_y_got, 1u, (uint32_t)N, (uint32_t)K, bits, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<float> y_ref(N), y_got(N);
    CHECK_CUDA(cudaMemcpy(y_ref.data(), d_y_ref, N * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(y_got.data(), d_y_got, N * 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < N; ++i) {
        EXPECT_CLOSE(y_got[i], y_ref[i], 1e-4f, "exl3_gemv_from_bf16_m1");
    }
    cudaFree(d_t); cudaFree(d_suh); cudaFree(d_svh); cudaFree(d_x_bf16);
    cudaFree(d_x_f32); cudaFree(d_xh); cudaFree(d_y_ref); cudaFree(d_y_got);

    const int E = 4, topk = 2, D_lat = 128, I = 256;
    const uint32_t e_bits = 5u;
    const size_t w1_stride = ink::nemochonk_exl3_trellis_bytes_x2(I, D_lat, e_bits);
    const size_t w2_stride = ink::nemochonk_exl3_trellis_bytes_x2(D_lat, I, e_bits);
    std::vector<uint8_t> h_w1(E * w1_stride), h_w2(E * w2_stride);
    for (auto& b : h_w1) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w2) b = (uint8_t)byte_dist(rng);
    std::vector<uint16_t> h_w1_suh(E * D_lat), h_w1_svh(E * I), h_w2_suh(E * I), h_w2_svh(E * D_lat);
    for (int i = 0; i < E * D_lat; ++i) h_w1_suh[i] = f32_to_f16_bits((i & 1) ? 1.0f : -1.0f);
    for (int i = 0; i < E * I; ++i) h_w1_svh[i] = f32_to_f16_bits(0.05f * ((i & 1) ? 1.0f : -1.0f));
    for (int i = 0; i < E * I; ++i) h_w2_suh[i] = f32_to_f16_bits((i & 1) ? 1.0f : -1.0f);
    for (int i = 0; i < E * D_lat; ++i) h_w2_svh[i] = f32_to_f16_bits(0.05f * ((i & 1) ? 1.0f : -1.0f));

    uint8_t *d_w1 = nullptr, *d_w2 = nullptr;
    uint16_t *d_w1_suh = nullptr, *d_w1_svh = nullptr, *d_w2_suh = nullptr, *d_w2_svh = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w1, h_w1.size()));
    CHECK_CUDA(cudaMalloc(&d_w2, h_w2.size()));
    CHECK_CUDA(cudaMalloc(&d_w1_suh, h_w1_suh.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_w1_svh, h_w1_svh.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_w2_suh, h_w2_suh.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_w2_svh, h_w2_svh.size() * 2));
    CHECK_CUDA(cudaMemcpy(d_w1, h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2, h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w1_suh, h_w1_suh.data(), h_w1_suh.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w1_svh, h_w1_svh.data(), h_w1_svh.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_suh, h_w2_suh.data(), h_w2_suh.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_svh, h_w2_svh.data(), h_w2_svh.size() * 2, cudaMemcpyHostToDevice));

    for (int T : {1, 4, 40, 130}) {
        std::vector<__nv_bfloat16> h_in(T * D_lat);
        std::vector<float> h_in_f32(T * D_lat);
        for (int i = 0; i < T * D_lat; ++i) {
            h_in[i] = f32_to_bf16(dist(rng));
            h_in_f32[i] = bf16_to_f32(h_in[i]);
        }
        std::vector<int32_t> h_ids(T * topk);
        std::vector<float> h_wts(T * topk);
        for (int t = 0; t < T; ++t) {
            h_ids[t * topk + 0] = t % E;
            h_ids[t * topk + 1] = (t + 1) % E;
            h_wts[t * topk + 0] = 0.6f;
            h_wts[t * topk + 1] = 0.4f;
        }
        __nv_bfloat16* d_in = nullptr;
        int32_t* d_ids = nullptr;
        float *d_wts = nullptr, *d_xh_m = nullptr, *d_out = nullptr;
        uint16_t* d_act_xh = nullptr;
        CHECK_CUDA(cudaMalloc(&d_in, h_in.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_ids, h_ids.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_wts, h_wts.size() * 4));
        CHECK_CUDA(cudaMalloc(&d_xh_m, (size_t)T * topk * I * 4));
        CHECK_CUDA(cudaMalloc(&d_act_xh, (size_t)T * topk * I * 2));
        CHECK_CUDA(cudaMalloc(&d_out, (size_t)T * D_lat * 4));
        CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), h_in.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_out, 0, (size_t)T * D_lat * 4));

        ink::cuda_exl3::launch_exl3_moe_w1_clamped_relu2(
            reinterpret_cast<const uint16_t*>(d_in),
            d_w1, d_w1_suh, d_w1_svh, e_bits, (uint32_t)w1_stride,
            d_ids, d_xh_m, d_act_xh, d_w2_suh,
            (uint32_t)T, (uint32_t)topk, (uint32_t)I, (uint32_t)D_lat,
            0u, (uint32_t)E, 16.0f, 0);
        ink::cuda_exl3::launch_exl3_moe_down_accum(
            reinterpret_cast<const float*>(d_act_xh),
            d_w2, d_w2_suh, d_w2_svh, e_bits, (uint32_t)w2_stride,
            d_ids, d_wts, d_xh_m, d_out,
            (uint32_t)T, (uint32_t)topk, (uint32_t)D_lat, (uint32_t)I,
            0u, (uint32_t)E, 0, true, true);
        CHECK_CUDA(cudaDeviceSynchronize());

        std::vector<float> got(T * D_lat);
        CHECK_CUDA(cudaMemcpy(got.data(), d_out, got.size() * 4, cudaMemcpyDeviceToHost));

        float *d_xr = nullptr, *d_yr1 = nullptr, *d_yr2 = nullptr, *d_xhr = nullptr;
        CHECK_CUDA(cudaMalloc(&d_xr, D_lat * 4));
        CHECK_CUDA(cudaMalloc(&d_yr1, I * 4));
        CHECK_CUDA(cudaMalloc(&d_yr2, D_lat * 4));
        CHECK_CUDA(cudaMalloc(&d_xhr, I * 4));
        std::vector<float> h_yr1(I), h_yr2(D_lat);
        for (int t = 0; t < T; ++t) {
            std::vector<float> ref(D_lat, 0.0f);
            CHECK_CUDA(cudaMemcpy(d_xr, h_in_f32.data() + t * D_lat, D_lat * 4, cudaMemcpyHostToDevice));
            for (int k = 0; k < topk; ++k) {
                int e = h_ids[t * topk + k];
                float w = h_wts[t * topk + k];
                ink::cuda_exl3::launch_exl3_gemv(
                    d_xr, d_w1 + (size_t)e * w1_stride, d_w1_suh + (size_t)e * D_lat, d_w1_svh + (size_t)e * I,
                    d_xhr, d_yr1, 1u, (uint32_t)I, (uint32_t)D_lat, e_bits, 0);
                CHECK_CUDA(cudaMemcpy(h_yr1.data(), d_yr1, I * 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < I; ++i) h_yr1[i] = ink::nemochonk_clamped_relu2(h_yr1[i], 16.0f);
                CHECK_CUDA(cudaMemcpy(d_yr1, h_yr1.data(), I * 4, cudaMemcpyHostToDevice));
                ink::cuda_exl3::launch_exl3_gemv(
                    d_yr1, d_w2 + (size_t)e * w2_stride, d_w2_suh + (size_t)e * I, d_w2_svh + (size_t)e * D_lat,
                    d_xhr, d_yr2, 1u, (uint32_t)D_lat, (uint32_t)I, e_bits, 0);
                CHECK_CUDA(cudaMemcpy(h_yr2.data(), d_yr2, D_lat * 4, cudaMemcpyDeviceToHost));
                for (int d = 0; d < D_lat; ++d) ref[d] += w * h_yr2[d];
            }
            for (int d = 0; d < D_lat; ++d) {
                EXPECT_CLOSE(got[t * D_lat + d], ref[d], 3e-2f, "exl3_moe_clamped_relu2_parity");
            }
        }
        cudaFree(d_xr); cudaFree(d_yr1); cudaFree(d_yr2); cudaFree(d_xhr);
        cudaFree(d_in); cudaFree(d_ids); cudaFree(d_wts);
        cudaFree(d_xh_m); cudaFree(d_act_xh); cudaFree(d_out);
    }

    cudaFree(d_w1); cudaFree(d_w2);
    cudaFree(d_w1_suh); cudaFree(d_w1_svh); cudaFree(d_w2_suh); cudaFree(d_w2_svh);
    printf("[PASS] test_exl3_dense_and_moe_clamped_relu2_parity\n");
    ++g_pass;
}

static void test_dflash2_flash422b_kernels() {
    const int T = 6, D = 5632, G = 16, K = 4;
    const int nG = D / G;
    const int dyn_dim = 2 * K * nG;
    std::vector<__nv_bfloat16> hx(T * D), hb(2 * K * D), hd(T * dyn_dim), ho(T * D);
    for (int i = 0; i < T * D; ++i) hx[i] = f32_to_bf16(0.05f * float((i % 19) - 9));
    for (int i = 0; i < 2 * K * D; ++i) hb[i] = f32_to_bf16((i % (K * D) < D) ? 1.0f : 0.03f * float((i % 7) - 3));
    for (int i = 0; i < T * dyn_dim; ++i) hd[i] = f32_to_bf16(0.02f * float((i % 11) - 5));

    __nv_bfloat16 *d_x, *d_b, *d_d, *d_o;
    CHECK_CUDA(cudaMalloc(&d_x, hx.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_b, hb.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_d, hd.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_o, ho.size() * 2));
    CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_b, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_d, hd.data(), hd.size() * 2, cudaMemcpyHostToDevice));

    for (int half_idx = 0; half_idx < 2; ++half_idx) {
        ink::launch_ncdf_grouped_dyn_conv(d_x, d_b + half_idx * K * D, d_d, d_o, T, D, G, K, half_idx, 0);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK_CUDA(cudaMemcpy(ho.data(), d_o, ho.size() * 2, cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; d += 37) {
                int g = d / G;
                int d_base = t * dyn_dim + half_idx * K * nG + g;
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) {
                    if (t >= k) {
                        float w = bf16_to_f32(hb[(half_idx * K + k) * D + d]) + bf16_to_f32(hd[d_base + k * nG]);
                        ref += w * bf16_to_f32(hx[(t - k) * D + d]);
                    }
                }
                EXPECT_CLOSE(bf16_to_f32(ho[t * D + d]), ref, 2e-2f, "df2_conv4_5632");
            }
        }
    }
    cudaFree(d_x); cudaFree(d_b); cudaFree(d_d); cudaFree(d_o);

    const int H = 44, HKV = 4, HD = 128, B = 2, anchor_pos = 6, cap = 16;
    std::vector<__nv_bfloat16> hq0(B * H * HD), hq1(B * H * HD), hnw(HD, f32_to_bf16(1.0f));
    for (int i = 0; i < B * H * HD; ++i) {
        hq0[i] = f32_to_bf16(0.1f * float((i % 13) - 6));
        hq1[i] = hq0[i];
    }
    __nv_bfloat16 *d_q0, *d_q1, *d_nw;
    CHECK_CUDA(cudaMalloc(&d_q0, hq0.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_q1, hq1.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_nw, hnw.size() * 2));
    CHECK_CUDA(cudaMemcpy(d_q0, hq0.data(), hq0.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_q1, hq1.data(), hq1.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_nw, hnw.data(), hnw.size() * 2, cudaMemcpyHostToDevice));
    ink::launch_ncdf_head_norm_rope(d_q0, d_nw, B, H, HD, 7, nullptr, 10000.0f, 1e-6f, 0, 0);
    ink::launch_ncdf_head_norm_rope(d_q1, d_nw, B, H, HD, 7, nullptr, 10000.0f, 1e-6f, 1, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(hq0.data(), d_q0, hq0.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hq1.data(), d_q1, hq1.size() * 2, cudaMemcpyDeviceToHost));
    float max_diff = 0.0f;
    for (size_t i = 0; i < hq0.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(bf16_to_f32(hq0[i]) - bf16_to_f32(hq1[i])));
    }
    if (max_diff <= 0.1f) { fprintf(stderr, "FAIL df2_nope_vs_rope\n"); ++g_fail; }
    cudaFree(d_q0); cudaFree(d_q1); cudaFree(d_nw);

    std::vector<__nv_bfloat16> qb(B * H * HD, f32_to_bf16(0.0f)), kb(B * HKV * HD, f32_to_bf16(0.0f)), vb(B * HKV * HD, f32_to_bf16(0.0f));
    std::vector<__nv_bfloat16> kc(cap * HKV * HD, f32_to_bf16(0.0f)), vc(cap * HKV * HD, f32_to_bf16(0.0f));
    for (int h = 0; h < H; ++h) qb[h * HD] = f32_to_bf16(8.0f);
    for (int h = 0; h < HKV; ++h) { kc[h * HD] = f32_to_bf16(8.0f); vc[h * HD] = f32_to_bf16(3.0f); }
    __nv_bfloat16 *d_qb, *d_kb, *d_vb, *d_kc, *d_vc, *d_af, *d_as;
    int32_t* d_ap;
    CHECK_CUDA(cudaMalloc(&d_qb, qb.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_kb, kb.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_vb, vb.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_kc, kc.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_vc, vc.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_af, qb.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_as, qb.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_ap, sizeof(int32_t)));
    CHECK_CUDA(cudaMemcpy(d_qb, qb.data(), qb.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kb, kb.data(), kb.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vb, vb.data(), vb.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kc, kc.data(), kc.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_vc, vc.data(), vc.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ap, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice));
    ink::launch_ncdf_block_attn(d_qb, d_kb, d_vb, d_kc, d_vc, d_af, d_ap, B, cap, 0, H, HKV, HD, 0);
    ink::launch_ncdf_block_attn(d_qb, d_kb, d_vb, d_kc, d_vc, d_as, d_ap, B, cap, 3, H, HKV, HD, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> af(qb.size()), as(qb.size());
    CHECK_CUDA(cudaMemcpy(af.data(), d_af, af.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(as.data(), d_as, as.size() * 2, cudaMemcpyDeviceToHost));
    if (bf16_to_f32(af[0]) <= 2.0f || std::fabs(bf16_to_f32(as[0])) >= 1e-3f) {
        fprintf(stderr, "FAIL df2_block_attn full=%f swa=%f\n", bf16_to_f32(af[0]), bf16_to_f32(as[0]));
        ++g_fail;
    }
    cudaFree(d_qb); cudaFree(d_kb); cudaFree(d_vb); cudaFree(d_kc); cudaFree(d_vc);
    cudaFree(d_af); cudaFree(d_as); cudaFree(d_ap);

    const int M_tk = 2, V_tk = 4096, K_tk = 32;
    std::vector<float> hlg(M_tk * V_tk, -5.0f), htv(M_tk * K_tk);
    std::vector<int32_t> hti(M_tk * K_tk);
    for (int m = 0; m < M_tk; ++m) {
        for (int k = 0; k < K_tk; ++k) hlg[m * V_tk + (m * 17 + k * 97) % V_tk] = 100.0f - float(k);
    }
    float *d_lg, *d_tv;
    int32_t* d_ti;
    CHECK_CUDA(cudaMalloc(&d_lg, hlg.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_tv, htv.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_ti, hti.size() * 4));
    CHECK_CUDA(cudaMemcpy(d_lg, hlg.data(), hlg.size() * 4, cudaMemcpyHostToDevice));
    ink::launch_ncdf_topk(d_lg, d_tv, d_ti, M_tk, V_tk, K_tk, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(htv.data(), d_tv, htv.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(hti.data(), d_ti, hti.size() * 4, cudaMemcpyDeviceToHost));
    for (int m = 0; m < M_tk; ++m) {
        if (hti[m * K_tk] != (m * 17) % V_tk) { fprintf(stderr, "FAIL df2_topk id\n"); ++g_fail; }
        EXPECT_CLOSE(htv[m * K_tk], 100.0f, 1e-4f, "df2_topk_v0");
        EXPECT_CLOSE(htv[m * K_tk + K_tk - 1], 100.0f - float(K_tk - 1), 1e-4f, "df2_topk_v31");
    }
    cudaFree(d_lg); cudaFree(d_tv); cudaFree(d_ti);
    printf("[PASS] test_dflash2_flash422b_kernels\n");
    ++g_pass;
}

static void test_shared_dflash2_cuda_select_and_remapped_topk() {
    const int nd = 2;
    const int V = 16;
    const int K = 4;
    const int rank = 4;
    std::vector<float> h_logits(nd * V, -5.0f);
    std::vector<int32_t> h_map(V);
    for (int i = 0; i < V; ++i) h_map[i] = 100 + i;
    h_logits[0 * V + 3] = 2.0f;
    h_logits[0 * V + 5] = 1.9f;
    h_logits[0 * V + 1] = 0.5f;
    h_logits[0 * V + 2] = 0.1f;
    h_logits[1 * V + 7] = 1.2f;
    h_logits[1 * V + 9] = 1.5f;
    h_logits[1 * V + 0] = 0.2f;
    h_logits[1 * V + 4] = 0.1f;

    float *d_lg = nullptr, *d_tv = nullptr;
    int32_t *d_map = nullptr, *d_ti = nullptr, *d_anc = nullptr, *d_out = nullptr;
    ink::DraftTokenDist* d_q = nullptr;
    CHECK_CUDA(cudaMalloc(&d_lg, h_logits.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_map, h_map.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_tv, (size_t)(nd * K) * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ti, (size_t)(nd * K) * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anc, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t)nd * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_q, (size_t)nd * sizeof(ink::DraftTokenDist)));
    CHECK_CUDA(cudaMemcpy(d_lg, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_map, h_map.data(), h_map.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    int32_t h_anc = 0;
    CHECK_CUDA(cudaMemcpy(d_anc, &h_anc, sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::dflash2_cuda::launch_topk_f32(d_lg, d_tv, d_ti, d_map, nd, V, K, 0);
    ink::dflash2_cuda::launch_select_path(d_anc, d_tv, d_ti, nullptr, nullptr, nullptr, d_out, d_q, nd, 0, K, 0);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_out(nd, -1);
    std::vector<ink::DraftTokenDist> h_q(nd);
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, (size_t)nd * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_q.data(), d_q, (size_t)nd * sizeof(ink::DraftTokenDist), cudaMemcpyDeviceToHost));
    if (h_out[0] != 103 || h_out[1] != 109) {
        fprintf(stderr, "FAIL shared_dflash2_cuda argmax fallback: got (%d,%d)\n", h_out[0], h_out[1]);
        ++g_fail;
    }

    const int vocab = 128;
    std::vector<__nv_bfloat16> h_hsel((size_t)(nd * rank), __float2bfloat16(1.0f));
    std::vector<__nv_bfloat16> h_pcb((size_t)(vocab * rank), __float2bfloat16(0.0f));
    std::vector<__nv_bfloat16> h_scb((size_t)(vocab * rank), __float2bfloat16(0.0f));
    for (int r = 0; r < rank; ++r) {
        h_pcb[(size_t)(0 * rank + r)] = __float2bfloat16(1.0f);
        h_scb[(size_t)(105 * rank + r)] = __float2bfloat16(1.0f);
        h_pcb[(size_t)(105 * rank + r)] = __float2bfloat16(1.0f);
        h_scb[(size_t)(107 * rank + r)] = __float2bfloat16(1.0f);
    }
    __nv_bfloat16 *d_hs = nullptr, *d_pc = nullptr, *d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_hs, h_hsel.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_pc, h_pcb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_sc, h_scb.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMemcpy(d_hs, h_hsel.data(), h_hsel.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pc, h_pcb.data(), h_pcb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_sc, h_scb.data(), h_scb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    ink::dflash2_cuda::launch_select_path(d_anc, d_tv, d_ti, d_hs, d_pc, d_sc, d_out, d_q, nd, rank, K, 0);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, (size_t)nd * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (h_out[0] != 105 || h_out[1] != 107) {
        fprintf(stderr, "FAIL shared_dflash2_cuda selector path: got (%d,%d)\n", h_out[0], h_out[1]);
        ++g_fail;
    }

    cudaFree(d_hs); cudaFree(d_pc); cudaFree(d_sc);
    cudaFree(d_lg); cudaFree(d_map); cudaFree(d_tv); cudaFree(d_ti); cudaFree(d_anc); cudaFree(d_out); cudaFree(d_q);
    printf("[PASS] test_shared_dflash2_cuda_select_and_remapped_topk\n");
    ++g_pass;
}

static void test_gdp_tree_conv1d_and_recurrence_parity() {
    const int T = 8, H = 2, dk = 128, dv = 64, P = 3, Kconv = 4;
    const int q_dim = H * dk;
    const int32_t h_parent[T] = {-1, 0, 0, 1, 2, 2, 3, 5};
    std::mt19937 rng(9911);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    std::vector<__nv_bfloat16> h_q(T * q_dim), h_wconv(q_dim * Kconv);
    std::vector<__nv_bfloat16> h_k(T * H * P * dk), h_v(T * H * P * dv);
    std::vector<__nv_bfloat16> h_dec(T * H), h_beta(T * H * P);
    std::vector<__nv_bfloat16> h_cinit(q_dim * (Kconv - 1));
    std::vector<float> h_sinit(H * dv * dk);
    std::vector<float> h_A(H, -0.4f), h_dt(H, 0.15f);
    for (auto& x : h_q) x = f32_to_bf16(dist(rng));
    for (auto& x : h_wconv) x = f32_to_bf16(dist(rng));
    for (auto& x : h_k) x = f32_to_bf16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16(dist(rng));
    for (auto& x : h_dec) x = f32_to_bf16(dist(rng));
    for (auto& x : h_beta) x = f32_to_bf16(dist(rng));
    for (auto& x : h_cinit) x = f32_to_bf16(dist(rng));
    for (auto& x : h_sinit) x = dist(rng);

    const size_t cbytes = (size_t)q_dim * (Kconv - 1) * sizeof(__nv_bfloat16);
    const size_t sbytes = (size_t)H * dv * dk * sizeof(float);

    __nv_bfloat16 *d_q, *d_wconv, *d_qout, *d_cstate, *d_cckpt;
    __nv_bfloat16 *d_k, *d_v, *d_dec, *d_beta, *d_y;
    float *d_A, *d_dt, *d_ssm, *d_sckpt;
    int32_t* d_parent;
    CHECK_CUDA(cudaMalloc(&d_q, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_wconv, h_wconv.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_qout, h_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_cstate, cbytes));
    CHECK_CUDA(cudaMalloc(&d_cckpt, (size_t)T * cbytes));
    CHECK_CUDA(cudaMalloc(&d_k, h_k.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_dec, h_dec.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_beta, h_beta.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_y, T * H * dv * 2));
    CHECK_CUDA(cudaMalloc(&d_A, H * 4));
    CHECK_CUDA(cudaMalloc(&d_dt, H * 4));
    CHECK_CUDA(cudaMalloc(&d_ssm, sbytes));
    CHECK_CUDA(cudaMalloc(&d_sckpt, (size_t)T * sbytes));
    CHECK_CUDA(cudaMalloc(&d_parent, T * sizeof(int32_t)));

    CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wconv, h_wconv.data(), h_wconv.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dec, h_dec.data(), h_dec.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), h_beta.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dt, h_dt.data(), H * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cstate, h_cinit.data(), cbytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ssm, h_sinit.data(), sbytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_parent, h_parent, T * sizeof(int32_t), cudaMemcpyHostToDevice));

    ink::launch_nemochonk_gdp_conv1d_silu_tree(d_q, d_wconv, d_cstate, d_qout, d_parent, T, q_dim, Kconv, 0, d_cckpt);
    ink::launch_nemochonk_gdp_recurrence_tree(
        d_qout, d_k, d_v, d_dec, d_beta, d_A, d_dt, d_ssm, d_y, d_parent,
        T, H, dk, dv, P, false, 0.0f, 0, d_sckpt);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint16_t> c_after(h_cinit.size());
    std::vector<float> s_after(h_sinit.size());
    CHECK_CUDA(cudaMemcpy(c_after.data(), d_cstate, cbytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(s_after.data(), d_ssm, sbytes, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < c_after.size(); ++i) {
        if (c_after[i] != reinterpret_cast<const uint16_t*>(h_cinit.data())[i]) {
            fprintf(stderr, "FAIL gdp_tree: live conv_state mutated at %zu\n", i);
            ++g_fail;
            return;
        }
    }
    for (size_t i = 0; i < s_after.size(); ++i) {
        EXPECT_CLOSE(s_after[i], h_sinit[i], 1e-7f, "gdp_tree live ssm unchanged");
    }

    std::vector<__nv_bfloat16> tree_y(T * H * dv);
    CHECK_CUDA(cudaMemcpy(tree_y.data(), d_y, tree_y.size() * 2, cudaMemcpyDeviceToHost));

    const int path[4] = {0, 2, 5, 7};
    const int L = 4;
    std::vector<__nv_bfloat16> p_q(L * q_dim), p_k(L * H * P * dk), p_v(L * H * P * dv);
    std::vector<__nv_bfloat16> p_dec(L * H), p_beta(L * H * P);
    for (int i = 0; i < L; ++i) {
        int n = path[i];
        std::copy_n(&h_q[n * q_dim], q_dim, &p_q[i * q_dim]);
        std::copy_n(&h_k[n * H * P * dk], H * P * dk, &p_k[i * H * P * dk]);
        std::copy_n(&h_v[n * H * P * dv], H * P * dv, &p_v[i * H * P * dv]);
        std::copy_n(&h_dec[n * H], H, &p_dec[i * H]);
        std::copy_n(&h_beta[n * H * P], H * P, &p_beta[i * H * P]);
    }

    __nv_bfloat16 *d_pq, *d_pk, *d_pv, *d_pdec, *d_pbeta, *d_pqout, *d_py, *d_pcstate;
    float* d_pssm;
    CHECK_CUDA(cudaMalloc(&d_pq, p_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_pk, p_k.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_pv, p_v.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_pdec, p_dec.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_pbeta, p_beta.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_pqout, p_q.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_py, L * H * dv * 2));
    CHECK_CUDA(cudaMalloc(&d_pcstate, cbytes));
    CHECK_CUDA(cudaMalloc(&d_pssm, sbytes));
    CHECK_CUDA(cudaMemcpy(d_pq, p_q.data(), p_q.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pk, p_k.data(), p_k.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pv, p_v.data(), p_v.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pdec, p_dec.data(), p_dec.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pbeta, p_beta.data(), p_beta.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pcstate, h_cinit.data(), cbytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pssm, h_sinit.data(), sbytes, cudaMemcpyHostToDevice));

    ink::launch_nemochonk_gdp_conv1d_silu(d_pq, d_wconv, d_pcstate, d_pqout, L, q_dim, Kconv, 0, nullptr);
    ink::launch_nemochonk_gdp_recurrence(
        d_pqout, d_pk, d_pv, d_pdec, d_pbeta, d_A, d_dt, d_pssm, d_py,
        L, H, dk, dv, P, false, 0.0f, 0, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> ref_y(L * H * dv);
    std::vector<uint16_t> got_c(h_cinit.size()), ref_c(h_cinit.size());
    std::vector<float> got_s(h_sinit.size()), ref_s(h_sinit.size());
    CHECK_CUDA(cudaMemcpy(ref_y.data(), d_py, ref_y.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_c.data(), reinterpret_cast<const uint8_t*>(d_cckpt) + 7 * cbytes, cbytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref_c.data(), d_pcstate, cbytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_s.data(), reinterpret_cast<const uint8_t*>(d_sckpt) + 7 * sbytes, sbytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(ref_s.data(), d_pssm, sbytes, cudaMemcpyDeviceToHost));

    for (int i = 0; i < L; ++i) {
        int n = path[i];
        for (int j = 0; j < H * dv; ++j) {
            EXPECT_CLOSE(bf16_to_f32(tree_y[n * H * dv + j]), bf16_to_f32(ref_y[i * H * dv + j]), 1e-4f, "gdp_tree_y");
        }
    }
    for (size_t i = 0; i < got_c.size(); ++i) {
        if (got_c[i] != ref_c[i]) {
            fprintf(stderr, "FAIL gdp_tree conv_ckpt mismatch at %zu\n", i);
            ++g_fail;
            return;
        }
    }
    for (size_t i = 0; i < got_s.size(); ++i) {
        EXPECT_CLOSE(got_s[i], ref_s[i], 1e-5f, "gdp_tree_ssm_ckpt");
    }

    cudaFree(d_q); cudaFree(d_wconv); cudaFree(d_qout); cudaFree(d_cstate); cudaFree(d_cckpt);
    cudaFree(d_k); cudaFree(d_v); cudaFree(d_dec); cudaFree(d_beta); cudaFree(d_y);
    cudaFree(d_A); cudaFree(d_dt); cudaFree(d_ssm); cudaFree(d_sckpt); cudaFree(d_parent);
    cudaFree(d_pq); cudaFree(d_pk); cudaFree(d_pv); cudaFree(d_pdec); cudaFree(d_pbeta);
    cudaFree(d_pqout); cudaFree(d_py); cudaFree(d_pcstate); cudaFree(d_pssm);
    printf("[PASS] test_gdp_tree_conv1d_and_recurrence_parity\n");
    ++g_pass;
}

static void test_dsa_tree_indexer_masking() {
    const int base_pos = 6, T = 8, idx_heads = 4, idx_dim = 128, max_seq = 32;
    const uint32_t h_amask[T] = {
        0x01u, 0x03u, 0x05u, 0x0Bu, 0x15u, 0x25u, 0x4Bu, 0xA5u
    };
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    std::vector<__nv_bfloat16> h_ik_pre(base_pos * idx_dim);
    std::vector<__nv_bfloat16> h_iq(T * idx_heads * idx_dim), h_ik(T * idx_dim), h_iw(T * idx_heads);
    std::vector<__nv_bfloat16> h_knw(idx_dim, f32_to_bf16(1.0f)), h_knb(idx_dim, f32_to_bf16(0.0f));
    for (auto& x : h_ik_pre) x = f32_to_bf16(dist(rng));
    for (auto& x : h_iq) x = f32_to_bf16(dist(rng));
    for (auto& x : h_ik) x = f32_to_bf16(dist(rng));
    for (auto& x : h_iw) x = f32_to_bf16(1.0f);
    for (int d = 0; d < idx_dim; ++d) {
        h_ik[1 * idx_dim + d] = f32_to_bf16(5.0f);
        h_iq[7 * idx_heads * idx_dim + d] = f32_to_bf16(5.0f);
    }

    __nv_bfloat16 *d_ik_pre, *d_iq, *d_ik, *d_iw, *d_knw, *d_knb;
    uint8_t *d_iq_fp8, *d_ik_cache;
    float *d_iw_sc, *d_scores;
    int32_t *d_topk_fast, *d_topk_long;
    uint32_t* d_amask;
    const int topk_fast = 16;
    const int topk_long = 5;
    CHECK_CUDA(cudaMalloc(&d_ik_pre, h_ik_pre.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_iq, h_iq.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_ik, h_ik.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_iw, h_iw.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_knw, idx_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_knb, idx_dim * 2));
    CHECK_CUDA(cudaMalloc(&d_iq_fp8, T * idx_heads * idx_dim));
    CHECK_CUDA(cudaMalloc(&d_ik_cache, max_seq * ink::kNemoChonkIndexerRowBytes));
    CHECK_CUDA(cudaMalloc(&d_iw_sc, T * idx_heads * 4));
    CHECK_CUDA(cudaMalloc(&d_scores, T * max_seq * 4));
    CHECK_CUDA(cudaMalloc(&d_topk_fast, T * topk_fast * 4));
    CHECK_CUDA(cudaMalloc(&d_topk_long, T * topk_long * 4));
    CHECK_CUDA(cudaMalloc(&d_amask, T * sizeof(uint32_t)));

    CHECK_CUDA(cudaMemcpy(d_ik_pre, h_ik_pre.data(), h_ik_pre.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ik, h_ik.data(), h_ik.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_iw, h_iw.data(), h_iw.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_knw, h_knw.data(), idx_dim * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_knb, h_knb.data(), idx_dim * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_amask, h_amask, T * sizeof(uint32_t), cudaMemcpyHostToDevice));

    float w_sc = 1.0f / std::sqrt((float)idx_dim * (float)idx_heads);
    ink::launch_nemochonk_indexer_k_norm_cache_write(d_ik_pre, d_knw, d_knb, d_ik_cache, base_pos, 0, nullptr, idx_dim, 1e-6f, 1e-10f, 0);
    ink::launch_nemochonk_indexer_q_quant_scale(d_iq, d_iw, d_iq_fp8, d_iw_sc, T, idx_heads, idx_dim, w_sc, 1e-10f, 0);
    ink::launch_nemochonk_indexer_k_norm_cache_write(d_ik, d_knw, d_knb, d_ik_cache, T, base_pos, nullptr, idx_dim, 1e-6f, 1e-10f, 0);

    ink::launch_nemochonk_indexer_score_topk(
        d_iq_fp8, d_iw_sc, d_ik_cache, d_scores, d_topk_fast,
        T, base_pos, nullptr, idx_heads, idx_dim, topk_fast, max_seq, 0, nullptr, nullptr, d_amask);
    ink::launch_nemochonk_indexer_score_topk(
        d_iq_fp8, d_iw_sc, d_ik_cache, d_scores, d_topk_long,
        T, base_pos, nullptr, idx_heads, idx_dim, topk_long, max_seq, 0, nullptr, nullptr, d_amask);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> got_fast(T * topk_fast), got_long(T * topk_long);
    CHECK_CUDA(cudaMemcpy(got_fast.data(), d_topk_fast, got_fast.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_long.data(), d_topk_long, got_long.size() * 4, cudaMemcpyDeviceToHost));

    for (int t = 0; t < T; ++t) {
        std::vector<int32_t> expected;
        for (int j = 0; j < base_pos; ++j) expected.push_back(j);
        for (int s = 0; s <= t; ++s) {
            if ((h_amask[t] >> s) & 1u) expected.push_back(base_pos + s);
        }
        for (int i = 0; i < topk_fast; ++i) {
            int32_t want = (i < (int)expected.size()) ? expected[(size_t)i] : -1;
            if (got_fast[t * topk_fast + i] != want) {
                fprintf(stderr, "FAIL dsa_tree fast path t=%d i=%d got=%d want=%d\n",
                        t, i, got_fast[t * topk_fast + i], want);
                ++g_fail;
                return;
            }
        }
        for (int i = 0; i < topk_long; ++i) {
            int32_t idx = got_long[t * topk_long + i];
            bool ok = (idx >= 0 && idx < base_pos) ||
                      (idx >= base_pos && idx <= base_pos + t && (((h_amask[t] >> (idx - base_pos)) & 1u) != 0u));
            if (!ok) {
                fprintf(stderr, "FAIL dsa_tree long path t=%d i=%d selected non-ancestor idx=%d (amask=0x%x)\n",
                        t, i, idx, h_amask[t]);
                ++g_fail;
                return;
            }
        }
    }

    cudaFree(d_ik_pre); cudaFree(d_iq); cudaFree(d_ik); cudaFree(d_iw); cudaFree(d_knw); cudaFree(d_knb);
    cudaFree(d_iq_fp8); cudaFree(d_ik_cache); cudaFree(d_iw_sc); cudaFree(d_scores);
    cudaFree(d_topk_fast); cudaFree(d_topk_long); cudaFree(d_amask);
    printf("[PASS] test_dsa_tree_indexer_masking\n");
    ++g_pass;
}

static void test_mtp_greedy_accept_setup_and_gdp_rollback() {
    const int T = 4;
    const int next_B = 3;
    const int D = 64;
    const int num_gdp = 3;
    const int q_elems = 16;
    const int k_elems = 24;
    const int v_elems = 24;
    const int ssm_elems = 32;

    int32_t *d_tok_ids = nullptr, *d_verify_argmax = nullptr, *d_verify_pos = nullptr;
    int32_t *d_acc = nullptr, *d_emitted = nullptr, *d_next_anchor = nullptr, *d_next_mtp_pos = nullptr;
    __nv_bfloat16 *d_verify_h = nullptr, *d_last_h = nullptr;
    CHECK_CUDA(cudaMalloc(&d_tok_ids, T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_verify_argmax, T * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_verify_pos, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_acc, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_emitted, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_next_anchor, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_next_mtp_pos, next_B * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_verify_h, T * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_last_h, D * sizeof(__nv_bfloat16)));

    std::vector<__nv_bfloat16> h_vh(T * D);
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) {
            h_vh[t * D + d] = f32_to_bf16((float)(t + 1) * 10.0f + (float)d * 0.25f);
        }
    }
    CHECK_CUDA(cudaMemcpy(d_verify_h, h_vh.data(), h_vh.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16*> gdp_q(num_gdp), gdp_k(num_gdp), gdp_v(num_gdp);
    std::vector<__nv_bfloat16*> ckpt_q(num_gdp), ckpt_k(num_gdp), ckpt_v(num_gdp);
    std::vector<float*> gdp_ssm(num_gdp), ckpt_ssm(num_gdp);
    for (int g = 0; g < num_gdp; ++g) {
        CHECK_CUDA(cudaMalloc(&gdp_q[g], q_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&gdp_k[g], k_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&gdp_v[g], v_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&gdp_ssm[g], ssm_elems * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&ckpt_q[g], T * q_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&ckpt_k[g], T * k_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&ckpt_v[g], T * v_elems * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&ckpt_ssm[g], T * ssm_elems * sizeof(float)));

        std::vector<__nv_bfloat16> cq(T * q_elems), ck(T * k_elems), cv(T * v_elems);
        std::vector<float> cs(T * ssm_elems);
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < q_elems; ++i) cq[t * q_elems + i] = f32_to_bf16((float)(g * 100 + t * 10 + i));
            for (int i = 0; i < k_elems; ++i) ck[t * k_elems + i] = f32_to_bf16((float)(g * 100 + t * 10 + i) + 0.5f);
            for (int i = 0; i < v_elems; ++i) cv[t * v_elems + i] = f32_to_bf16((float)(g * 100 + t * 10 + i) - 0.5f);
            for (int i = 0; i < ssm_elems; ++i) cs[t * ssm_elems + i] = (float)(g * 1000 + t * 100 + i) * 0.125f;
        }
        CHECK_CUDA(cudaMemcpy(ckpt_q[g], cq.data(), cq.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ckpt_k[g], ck.data(), ck.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ckpt_v[g], cv.data(), cv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(ckpt_ssm[g], cs.data(), cs.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    __nv_bfloat16 **d_gq = nullptr, **d_gk = nullptr, **d_gv = nullptr;
    __nv_bfloat16 **d_cq = nullptr, **d_ck = nullptr, **d_cv = nullptr;
    float **d_gs = nullptr, **d_cs = nullptr;
    CHECK_CUDA(cudaMalloc(&d_gq, num_gdp * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMalloc(&d_gk, num_gdp * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMalloc(&d_gv, num_gdp * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMalloc(&d_cq, num_gdp * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMalloc(&d_ck, num_gdp * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMalloc(&d_cv, num_gdp * sizeof(__nv_bfloat16*)));
    CHECK_CUDA(cudaMalloc(&d_gs, num_gdp * sizeof(float*)));
    CHECK_CUDA(cudaMalloc(&d_cs, num_gdp * sizeof(float*)));
    CHECK_CUDA(cudaMemcpy(d_gq, gdp_q.data(), num_gdp * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gk, gdp_k.data(), num_gdp * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gv, gdp_v.data(), num_gdp * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cq, ckpt_q.data(), num_gdp * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_ck, ckpt_k.data(), num_gdp * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cv, ckpt_v.data(), num_gdp * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gs, gdp_ssm.data(), num_gdp * sizeof(float*), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_cs, ckpt_ssm.data(), num_gdp * sizeof(float*), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    ink::launch_nemochonk_mtp_greedy_accept_and_setup(
        d_tok_ids, d_verify_argmax, d_verify_pos, d_verify_h,
        d_acc, d_emitted, d_next_anchor, d_next_mtp_pos, d_last_h,
        T, next_B, D, st);
    ink::launch_nemochonk_gdp_rollback_from_device(
        d_acc, T, num_gdp,
        d_gq, d_cq, q_elems,
        d_gk, d_ck, k_elems,
        d_gv, d_cv, v_elems,
        d_gs, d_cs, ssm_elems, st);
    CHECK_CUDA(cudaStreamEndCapture(st, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int want_acc = 0; want_acc <= T - 1; ++want_acc) {
        int32_t h_tok[T] = {10, 20, 30, 40};
        int32_t h_arg[T] = {99, 98, 97, 96};
        for (int j = 0; j < want_acc; ++j) h_arg[j] = h_tok[j + 1];
        int32_t start_pos = 50 + want_acc * 7;

        for (int g = 0; g < num_gdp; ++g) {
            std::vector<__nv_bfloat16> zq(q_elems, f32_to_bf16(-7.0f));
            std::vector<__nv_bfloat16> zk(k_elems, f32_to_bf16(-8.0f));
            std::vector<__nv_bfloat16> zv(v_elems, f32_to_bf16(-9.0f));
            std::vector<float> zs(ssm_elems, -11.0f);
            CHECK_CUDA(cudaMemcpy(gdp_q[g], zq.data(), q_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(gdp_k[g], zk.data(), k_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(gdp_v[g], zv.data(), v_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(gdp_ssm[g], zs.data(), ssm_elems * sizeof(float), cudaMemcpyHostToDevice));
        }

        CHECK_CUDA(cudaMemcpyAsync(d_tok_ids, h_tok, T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_verify_argmax, h_arg, T * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaMemcpyAsync(d_verify_pos, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        int32_t got_acc = -1, got_em = -1, got_anc = -1;
        int32_t got_pos[next_B] = {};
        std::vector<__nv_bfloat16> got_lh(D);
        CHECK_CUDA(cudaMemcpy(&got_acc, d_acc, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&got_em, d_emitted, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(&got_anc, d_next_anchor, sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_pos, d_next_mtp_pos, next_B * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got_lh.data(), d_last_h, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        if (got_acc != want_acc || got_em != want_acc + 1 || got_anc != h_arg[want_acc]) {
            fprintf(stderr, "FAIL mtp_chain_accept want_acc=%d got_acc=%d got_em=%d got_anc=%d\n",
                    want_acc, got_acc, got_em, got_anc);
            ++g_fail;
            return;
        }
        for (int i = 0; i < next_B; ++i) {
            int32_t exp_p = start_pos + want_acc + i;
            if (got_pos[i] != exp_p) {
                fprintf(stderr, "FAIL mtp_chain_pos want_acc=%d i=%d got=%d exp=%d\n",
                        want_acc, i, got_pos[i], exp_p);
                ++g_fail;
                return;
            }
        }
        for (int d = 0; d < D; ++d) {
            EXPECT_CLOSE(bf16_to_f32(got_lh[d]), bf16_to_f32(h_vh[want_acc * D + d]), 1e-4f, "mtp_last_h");
        }
        for (int g = 0; g < num_gdp; ++g) {
            std::vector<__nv_bfloat16> gq(q_elems), gk(k_elems), gv(v_elems);
            std::vector<float> gs(ssm_elems);
            CHECK_CUDA(cudaMemcpy(gq.data(), gdp_q[g], q_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gk.data(), gdp_k[g], k_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gv.data(), gdp_v[g], v_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(gs.data(), gdp_ssm[g], ssm_elems * sizeof(float), cudaMemcpyDeviceToHost));
            if (want_acc == T - 1) {
                EXPECT_CLOSE(bf16_to_f32(gq[0]), -7.0f, 1e-4f, "rb_noop_q");
                EXPECT_CLOSE(gs[0], -11.0f, 1e-4f, "rb_noop_s");
            } else {
                EXPECT_CLOSE(bf16_to_f32(gq[3]), bf16_to_f32(f32_to_bf16((float)(g * 100 + want_acc * 10 + 3))), 1e-4f, "rb_q");
                EXPECT_CLOSE(bf16_to_f32(gk[5]), bf16_to_f32(f32_to_bf16((float)(g * 100 + want_acc * 10 + 5) + 0.5f)), 1e-4f, "rb_k");
                EXPECT_CLOSE(bf16_to_f32(gv[7]), bf16_to_f32(f32_to_bf16((float)(g * 100 + want_acc * 10 + 7) - 0.5f)), 1e-4f, "rb_v");
                EXPECT_CLOSE(gs[9], (float)(g * 1000 + want_acc * 100 + 9) * 0.125f, 1e-4f, "rb_s");
            }
        }
    }

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(st);
    for (int g = 0; g < num_gdp; ++g) {
        cudaFree(gdp_q[g]); cudaFree(gdp_k[g]); cudaFree(gdp_v[g]); cudaFree(gdp_ssm[g]);
        cudaFree(ckpt_q[g]); cudaFree(ckpt_k[g]); cudaFree(ckpt_v[g]); cudaFree(ckpt_ssm[g]);
    }
    cudaFree(d_gq); cudaFree(d_gk); cudaFree(d_gv); cudaFree(d_gs);
    cudaFree(d_cq); cudaFree(d_ck); cudaFree(d_cv); cudaFree(d_cs);
    cudaFree(d_tok_ids); cudaFree(d_verify_argmax); cudaFree(d_verify_pos);
    cudaFree(d_acc); cudaFree(d_emitted); cudaFree(d_next_anchor); cudaFree(d_next_mtp_pos);
    cudaFree(d_verify_h); cudaFree(d_last_h);
    printf("[PASS] test_mtp_greedy_accept_setup_and_gdp_rollback\n");
    ++g_pass;
}

static void test_mtp_tree_select_and_sampled_draft_kernels() {
    using namespace ink;
    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));
    const int K = 16;
    const int D = 32;
    float* d_v0 = nullptr;
    int32_t* d_i0 = nullptr;
    float* d_v1 = nullptr;
    int32_t* d_i1 = nullptr;
    float* d_v2 = nullptr;
    int32_t* d_i2 = nullptr;
    int32_t* d_anchor = nullptr;
    int32_t* d_s1_toks = nullptr;
    int32_t* d_s2_tok = nullptr;
    __nv_bfloat16* d_h0 = nullptr;
    __nv_bfloat16* d_s1_h = nullptr;
    DFlash2TreeResult* d_tree = nullptr;
    DFlash2SelectParams* d_sel = nullptr;
    int32_t* d_lin_tok = nullptr;
    DraftTokenDist* d_lin_q = nullptr;

    CHECK_CUDA(cudaMalloc(&d_v0, K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_i0, K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_v1, 2 * K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_i1, 2 * K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_v2, K * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_i2, K * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_anchor, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_s1_toks, 2 * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_s2_tok, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_h0, D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_s1_h, 2 * D * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_tree, sizeof(DFlash2TreeResult)));
    CHECK_CUDA(cudaMalloc(&d_sel, sizeof(DFlash2SelectParams)));
    CHECK_CUDA(cudaMalloc(&d_lin_tok, sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_lin_q, sizeof(DraftTokenDist)));

    float h_v0[K], h_v1[2 * K], h_v2[K];
    int32_t h_i0[K], h_i1[2 * K], h_i2[K];
    for (int k = 0; k < K; ++k) {
        h_v0[k] = 5.0f - 0.35f * k;
        h_i0[k] = 100 + k;
        h_v1[k] = 4.0f - 0.3f * k;
        h_i1[k] = 200 + k;
        h_v1[K + k] = 3.5f - 0.25f * k;
        h_i1[K + k] = 300 + k;
        h_v2[k] = 4.5f - 0.4f * k;
        h_i2[k] = 400 + k;
    }
    std::vector<__nv_bfloat16> h_h0(D);
    for (int d = 0; d < D; ++d) h_h0[d] = f32_to_bf16((float)(d + 1) * 0.25f);
    int32_t anchor = 77;
    CHECK_CUDA(cudaMemcpy(d_v0, h_v0, sizeof(h_v0), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_i0, h_i0, sizeof(h_i0), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v1, h_v1, sizeof(h_v1), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_i1, h_i1, sizeof(h_i1), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v2, h_v2, sizeof(h_v2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_i2, h_i2, sizeof(h_i2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_anchor, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_h0, h_h0.data(), D * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int tree_size : {5, 6, 7, 8}) {
        DFlash2SelectParams sp{};
        sp.inv_temp = 0.0f;
        sp.top_p = 1.0f;
        sp.top_k = 0;
        sp.min_p = 0.0f;
        sp.keyed_seed = 0x123456789ABCDEF0ULL;
        CHECK_CUDA(cudaMemcpy(d_sel, &sp, sizeof(sp), cudaMemcpyHostToDevice));

        cudaGraph_t g = nullptr;
        cudaGraphExec_t ge = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        launch_nemochonk_mtp_tree_select_step0(d_anchor, d_v0, d_i0, d_h0, d_s1_toks, d_s1_h, d_tree, d_sel, tree_size, K, D, st);
        launch_nemochonk_mtp_tree_select_step1(d_v1, d_i1, d_s2_tok, d_tree, d_sel, tree_size, K, st);
        if (tree_size >= 6) {
            launch_nemochonk_mtp_tree_select_step2(d_v2, d_i2, d_tree, d_sel, tree_size, K, st);
        }
        CHECK_CUDA(cudaStreamEndCapture(st, &g));
        CHECK_CUDA(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));

        CHECK_CUDA(cudaGraphLaunch(ge, st));
        DFlash2TreeResult got{};
        CHECK_CUDA(cudaMemcpyAsync(&got, d_tree, sizeof(got), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        auto topo = nemochonk_mtp_tree_topology(tree_size);
        if (got.num_nodes != tree_size || got.token_id[0] != anchor || got.token_id[1] != 100 || got.token_id[2] != 101) {
            fprintf(stderr, "[FAIL] mtp_tree greedy sz=%d header mismatch\n", tree_size);
            ++g_fail;
            return;
        }
        for (int i = 0; i < tree_size; ++i) {
            if (got.parent[i] != topo.parent[i] || got.depth[i] != topo.depth[i] || got.ancestor_mask[i] != topo.ancestor_mask[i]) {
                fprintf(stderr, "[FAIL] mtp_tree greedy sz=%d node=%d topo mismatch\n", tree_size, i);
                ++g_fail;
                return;
            }
        }

        sp.inv_temp = 1.0f;
        sp.min_p = 0.005f;
        CHECK_CUDA(cudaMemcpy(d_sel, &sp, sizeof(sp), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaGraphLaunch(ge, st));
        CHECK_CUDA(cudaMemcpyAsync(&got, d_tree, sizeof(got), cudaMemcpyDeviceToHost, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        if (got.token_id[1] == got.token_id[2]) {
            fprintf(stderr, "[FAIL] mtp_tree sampled sz=%d duplicate root siblings\n", tree_size);
            ++g_fail;
            return;
        }
        if (got.q_dist[1].count < 2) {
            fprintf(stderr, "[FAIL] mtp_tree sampled sz=%d empty q_dist\n", tree_size);
            ++g_fail;
            return;
        }
        int32_t host_c0[2] = {};
        DraftTokenDist host_q0{};
        mtp_select_wor_from_topk(h_v0, h_i0, K, 2, sp.inv_temp, sp.top_p, sp.top_k, sp.min_p, sp.keyed_seed, host_c0, &host_q0);
        if (got.token_id[1] != host_c0[0] || got.token_id[2] != host_c0[1]) {
            fprintf(stderr, "[FAIL] mtp_tree sampled sz=%d host/gpu step0 mismatch (%d,%d vs %d,%d)\n",
                    tree_size, got.token_id[1], got.token_id[2], host_c0[0], host_c0[1]);
            ++g_fail;
            return;
        }

        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
    }

    DFlash2SelectParams sp_lin{};
    sp_lin.inv_temp = 1.0f;
    sp_lin.top_p = 1.0f;
    sp_lin.top_k = 0;
    sp_lin.min_p = 0.005f;
    sp_lin.keyed_seed = 0xCAFEBABE12345678ULL;
    CHECK_CUDA(cudaMemcpy(d_sel, &sp_lin, sizeof(sp_lin), cudaMemcpyHostToDevice));
    launch_nemochonk_mtp_sample_step(d_v0, d_i0, d_lin_tok, d_lin_q, d_sel, 2, K, st);
    int32_t got_lin_tok = -1;
    DraftTokenDist got_lin_q{};
    CHECK_CUDA(cudaMemcpyAsync(&got_lin_tok, d_lin_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaMemcpyAsync(&got_lin_q, d_lin_q, sizeof(DraftTokenDist), cudaMemcpyDeviceToHost, st));
    CHECK_CUDA(cudaStreamSynchronize(st));
    int32_t ref_lin_tok = -1;
    DraftTokenDist ref_lin_q{};
    mtp_select_wor_from_topk(h_v0, h_i0, K, 1, sp_lin.inv_temp, sp_lin.top_p, sp_lin.top_k, sp_lin.min_p,
                             sp_lin.keyed_seed + 2ULL * 0x9E3779B97F4A7C15ULL, &ref_lin_tok, &ref_lin_q);
    if (got_lin_tok != ref_lin_tok || got_lin_q.count != ref_lin_q.count) {
        fprintf(stderr, "[FAIL] mtp_sample_step mismatch (%d vs %d)\n", got_lin_tok, ref_lin_tok);
        ++g_fail;
        return;
    }

    cudaStreamDestroy(st);
    cudaFree(d_v0); cudaFree(d_i0); cudaFree(d_v1); cudaFree(d_i1); cudaFree(d_v2); cudaFree(d_i2);
    cudaFree(d_anchor); cudaFree(d_s1_toks); cudaFree(d_s2_tok);
    cudaFree(d_h0); cudaFree(d_s1_h); cudaFree(d_tree); cudaFree(d_sel);
    cudaFree(d_lin_tok); cudaFree(d_lin_q);
    printf("[PASS] test_mtp_tree_select_and_sampled_draft_kernels\n");
    ++g_pass;
}

static void test_mtp_moe_nvfp4_and_bf16_experts_and_lm_head() {
    using namespace ink;
    const int E = 6;
    const int I = 256;
    const int D_lat = 128;
    const int T = 2;
    const int topk = 4;
    const int V = 1024;
    const float clamp_scale = 16.0f;

    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> wdist(-0.35f, 0.35f);
    std::uniform_real_distribution<float> xdist(-0.8f, 0.8f);

    std::vector<__nv_bfloat16> h_w1((size_t)E * I * D_lat);
    std::vector<__nv_bfloat16> h_w2((size_t)E * D_lat * I);
    std::vector<__nv_bfloat16> h_x((size_t)T * D_lat);
    std::vector<__nv_bfloat16> h_lm((size_t)V * D_lat);
    for (auto& v : h_w1) v = f32_to_bf16(wdist(rng));
    for (auto& v : h_w2) v = f32_to_bf16(wdist(rng));
    for (auto& v : h_x) v = f32_to_bf16(xdist(rng));
    for (auto& v : h_lm) v = f32_to_bf16(wdist(rng));

    std::vector<int32_t> h_slots = {0, -1, 3, 5, -1, 2, 4, -1};
    std::vector<float> h_wts = {0.4f, 0.25f, 0.2f, 0.15f, 0.3f, 0.35f, 0.25f, 0.1f};

    std::vector<float> ref_y((size_t)T * D_lat, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < topk; ++k) {
            int sid = h_slots[t * topk + k];
            if (sid < 0) continue;
            float wt = h_wts[t * topk + k];
            std::vector<float> inter(I, 0.0f);
            for (int r = 0; r < I; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < D_lat; ++c) {
                    acc += bf16_to_f32(h_x[t * D_lat + c]) * bf16_to_f32(h_w1[(sid * I + r) * D_lat + c]);
                }
                float cl = clamp_scale * std::tanh(acc / clamp_scale);
                float cb = bf16_to_f32(f32_to_bf16(cl));
                float rl = cb > 0.0f ? cb : 0.0f;
                inter[r] = bf16_to_f32(f32_to_bf16(rl * rl));
            }
            for (int r = 0; r < D_lat; ++r) {
                float acc = 0.0f;
                for (int c = 0; c < I; ++c) {
                    acc += inter[c] * bf16_to_f32(h_w2[(sid * D_lat + r) * I + c]);
                }
                ref_y[t * D_lat + r] += acc * wt;
            }
        }
    }

    std::vector<float> ref_logits((size_t)T * V, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int v = 0; v < V; ++v) {
            float acc = 0.0f;
            for (int c = 0; c < D_lat; ++c) {
                acc += bf16_to_f32(h_x[t * D_lat + c]) * bf16_to_f32(h_lm[v * D_lat + c]);
            }
            ref_logits[t * V + v] = acc;
        }
    }

    __nv_bfloat16 *d_w1_bf16 = nullptr, *d_w2_bf16 = nullptr, *d_x = nullptr, *d_lm_bf16 = nullptr;
    __nv_bfloat16 *d_inter = nullptr, *d_y_bf16 = nullptr, *d_y_nvfp4 = nullptr, *d_y_nvfp4_nosplit = nullptr, *d_y_graph = nullptr;
    uint8_t *d_w1_fp4 = nullptr, *d_w1_sc = nullptr, *d_w2_fp4 = nullptr, *d_w2_sc = nullptr;
    uint8_t *d_lm_fp4 = nullptr, *d_lm_sc = nullptr;
    int32_t* d_slots = nullptr;
    float *d_wts = nullptr, *d_y_f32 = nullptr, *d_logits_eager = nullptr, *d_logits_graph = nullptr;

    CHECK_CUDA(cudaMalloc(&d_w1_bf16, h_w1.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_w2_bf16, h_w2.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_lm_bf16, h_lm.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_inter, (size_t)T * topk * I * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_bf16, (size_t)T * D_lat * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_nvfp4, (size_t)T * D_lat * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_nvfp4_nosplit, (size_t)T * D_lat * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_y_graph, (size_t)T * D_lat * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_w1_fp4, (size_t)E * I * (D_lat / 2)));
    CHECK_CUDA(cudaMalloc(&d_w1_sc, (size_t)E * I * (D_lat / 16)));
    CHECK_CUDA(cudaMalloc(&d_w2_fp4, (size_t)E * D_lat * (I / 2)));
    CHECK_CUDA(cudaMalloc(&d_w2_sc, (size_t)E * D_lat * (I / 16)));
    CHECK_CUDA(cudaMalloc(&d_lm_fp4, (size_t)V * (D_lat / 2)));
    CHECK_CUDA(cudaMalloc(&d_lm_sc, (size_t)V * (D_lat / 16)));
    CHECK_CUDA(cudaMalloc(&d_slots, h_slots.size() * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_f32, (size_t)T * D_lat * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_logits_eager, (size_t)T * V * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_logits_graph, (size_t)T * V * sizeof(float)));

    CHECK_CUDA(cudaMemcpy(d_w1_bf16, h_w1.data(), h_w1.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w2_bf16, h_w2.data(), h_w2.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_lm_bf16, h_lm.data(), h_lm.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_slots, h_slots.data(), h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));

    launch_quantize_bf16_to_nvfp4(d_w1_bf16, d_w1_fp4, d_w1_sc, E * I, D_lat, st);
    launch_quantize_bf16_to_nvfp4(d_w2_bf16, d_w2_fp4, d_w2_sc, E * D_lat, I, st);
    launch_quantize_bf16_to_nvfp4(d_lm_bf16, d_lm_fp4, d_lm_sc, V, D_lat, st);

    launch_nemochonk_bf16_expert_w1_clamped_relu2(d_x, d_slots, d_w1_bf16, d_inter, T, topk, I, D_lat, clamp_scale, st);
    launch_nemochonk_bf16_expert_w2_accum(d_inter, d_slots, d_wts, d_w2_bf16, d_y_bf16, T, topk, D_lat, I, st, d_y_f32);

    launch_nemochonk_nvfp4_expert_w1_clamped_relu2(d_x, d_slots, d_w1_fp4, d_w1_sc, d_inter, T, topk, I, D_lat, clamp_scale, st);
    launch_nemochonk_nvfp4_expert_w2_accum(d_inter, d_slots, d_wts, d_w2_fp4, d_w2_sc, d_y_nvfp4, T, topk, D_lat, I, st, d_y_f32);
    launch_nemochonk_nvfp4_expert_w2_accum(d_inter, d_slots, d_wts, d_w2_fp4, d_w2_sc, d_y_nvfp4_nosplit, T, topk, D_lat, I, st, nullptr);
    launch_nvfp4_w4a16_gemm(d_x, d_lm_fp4, d_lm_sc, nullptr, d_logits_eager, T, V, D_lat, st);

    cudaGraph_t g = nullptr;
    cudaGraphExec_t ge = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    launch_nemochonk_nvfp4_expert_w1_clamped_relu2(d_x, d_slots, d_w1_fp4, d_w1_sc, d_inter, T, topk, I, D_lat, clamp_scale, st);
    launch_nemochonk_nvfp4_expert_w2_accum(d_inter, d_slots, d_wts, d_w2_fp4, d_w2_sc, d_y_graph, T, topk, D_lat, I, st, d_y_f32);
    launch_nvfp4_w4a16_gemm(d_x, d_lm_fp4, d_lm_sc, nullptr, d_logits_graph, T, V, D_lat, st);
    CHECK_CUDA(cudaStreamEndCapture(st, &g));
    CHECK_CUDA(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(ge, st));
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<__nv_bfloat16> got_bf16((size_t)T * D_lat);
    std::vector<__nv_bfloat16> got_nvfp4((size_t)T * D_lat);
    std::vector<__nv_bfloat16> got_nosplit((size_t)T * D_lat);
    std::vector<__nv_bfloat16> got_graph((size_t)T * D_lat);
    std::vector<float> got_le((size_t)T * V), got_lg((size_t)T * V);
    CHECK_CUDA(cudaMemcpy(got_bf16.data(), d_y_bf16, got_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_nvfp4.data(), d_y_nvfp4, got_nvfp4.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_nosplit.data(), d_y_nvfp4_nosplit, got_nosplit.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_graph.data(), d_y_graph, got_graph.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_le.data(), d_logits_eager, got_le.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(got_lg.data(), d_logits_graph, got_lg.size() * sizeof(float), cudaMemcpyDeviceToHost));

    double dot_moe = 0.0, n_ref = 0.0, n_got = 0.0;
    for (size_t i = 0; i < ref_y.size(); ++i) {
        float rb = bf16_to_f32(got_bf16[i]);
        float rn = bf16_to_f32(got_nvfp4[i]);
        float rs = bf16_to_f32(got_nosplit[i]);
        float rg = bf16_to_f32(got_graph[i]);
        EXPECT_CLOSE(rb, ref_y[i], 3e-2f, "bf16_expert_parity");
        EXPECT_CLOSE(rn, rs, 2e-2f, "nvfp4_splitk_vs_nosplit");
        EXPECT_CLOSE(rn, rg, 2e-2f, "nvfp4_graph_vs_eager");
        dot_moe += (double)ref_y[i] * (double)rn;
        n_ref += (double)ref_y[i] * (double)ref_y[i];
        n_got += (double)rn * (double)rn;
    }
    double cos_moe = dot_moe / std::sqrt(std::max(1e-12, n_ref * n_got));
    if (cos_moe < 0.96) {
        fprintf(stderr, "[FAIL] nvfp4_expert cosine similarity too low: %.6f\n", cos_moe);
        ++g_fail;
    }

    double dot_lm = 0.0, lm_ref = 0.0, lm_got = 0.0;
    for (size_t i = 0; i < ref_logits.size(); ++i) {
        EXPECT_CLOSE(got_le[i], got_lg[i], 1e-5f, "nvfp4_lm_head_graph_vs_eager");
        dot_lm += (double)ref_logits[i] * (double)got_le[i];
        lm_ref += (double)ref_logits[i] * (double)ref_logits[i];
        lm_got += (double)got_le[i] * (double)got_le[i];
    }
    double cos_lm = dot_lm / std::sqrt(std::max(1e-12, lm_ref * lm_got));
    if (cos_lm < 0.97) {
        fprintf(stderr, "[FAIL] nvfp4_lm_head cosine similarity too low: %.6f\n", cos_lm);
        ++g_fail;
    }

    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaStreamDestroy(st);
    cudaFree(d_w1_bf16); cudaFree(d_w2_bf16); cudaFree(d_x); cudaFree(d_lm_bf16);
    cudaFree(d_inter); cudaFree(d_y_bf16); cudaFree(d_y_nvfp4); cudaFree(d_y_nvfp4_nosplit); cudaFree(d_y_graph);
    cudaFree(d_w1_fp4); cudaFree(d_w1_sc); cudaFree(d_w2_fp4); cudaFree(d_w2_sc);
    cudaFree(d_lm_fp4); cudaFree(d_lm_sc);
    cudaFree(d_slots); cudaFree(d_wts); cudaFree(d_y_f32);
    cudaFree(d_logits_eager); cudaFree(d_logits_graph);
    printf("[PASS] test_mtp_moe_nvfp4_and_bf16_experts_and_lm_head (cos_moe=%.4f cos_lm=%.4f)\n", cos_moe, cos_lm);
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
    test_exl3_dense_and_moe_clamped_relu2_parity();
    test_dflash2_flash422b_kernels();
    test_shared_dflash2_cuda_select_and_remapped_topk();
    test_gdp_tree_conv1d_and_recurrence_parity();
    test_dsa_tree_indexer_masking();
    test_mtp_greedy_accept_setup_and_gdp_rollback();
    test_mtp_tree_select_and_sampled_draft_kernels();
    test_mtp_moe_nvfp4_and_bf16_experts_and_lm_head();
    printf("NemoChonk CUDA kernel tests: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
