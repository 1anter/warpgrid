#include "dflash2/rocm/kernels.hpp"
#include "models/inkling/rocm/kernels.hpp"
#include "models/qwen4/rocm/kernels.hpp"
#include "models/muse_glimmer/config.hpp"
#include "models/muse_glimmer/rocm/kernels.hpp"
#include "exl3_math.hpp"
#include "exl3_format.hpp"
#include "rocm/kernels_exl3.hpp"
#include "rocm/deepseek_v41_kernels.hpp"
#include "models/nemochonk/config.hpp"
#include "models/nemochonk/rocm/kernels.hpp"
#include "models/nemochonk/rocm/dsa_kernels.hpp"
#include "prefix_cache.hpp"
#include "../src/sampling.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK_HIP(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_e, hipGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static int g_pass = 0;
static int g_fail = 0;

static void check_close(const char* name, const std::vector<float>& got, const std::vector<float>& ref, float atol, float rtol = 1e-2f) {
    float max_diff = 0.0f;
    float worst_limit = atol;
    size_t worst_idx = 0;
    bool failed = false;
    for (size_t i = 0; i < got.size(); ++i) {
        float d = std::fabs(got[i] - ref[i]);
        float limit = atol + rtol * std::fabs(ref[i]);
        if (std::isnan(got[i]) || std::isinf(got[i]) || d > limit) {
            if (!failed || d > max_diff) {
                max_diff = d;
                worst_limit = limit;
                worst_idx = i;
            }
            failed = true;
        } else if (!failed && d > max_diff) {
            max_diff = d;
            worst_limit = limit;
            worst_idx = i;
        }
    }
    if (failed) {
        fprintf(stderr, "FAIL %-40s max_diff=%.6g (limit=%.6g) at idx=%zu (got=%.6g ref=%.6g)\n",
                name, max_diff, worst_limit, worst_idx, got[worst_idx], ref[worst_idx]);
        ++g_fail;
    } else {
        printf("PASS %-40s max_diff=%.6g (limit=%.6g)\n", name, max_diff, worst_limit);
        ++g_pass;
    }
}

static void check_true(const char* name, bool ok) {
    if (ok) {
        printf("PASS %s\n", name);
        ++g_pass;
    } else {
        fprintf(stderr, "FAIL %s\n", name);
        ++g_fail;
    }
}

static __hip_bfloat16 h_f2bf(float x) {
    return __float2bfloat16(x);
}

static float h_bf2f(__hip_bfloat16 x) {
    return __bfloat162float(x);
}

static float cpu_e2m1(uint8_t nib) {
    static const float lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 0xF];
}

static float cpu_e4m3(uint8_t b) {
    int sign = (b >> 7) & 1;
    int exp = (b >> 3) & 0xF;
    int mant = b & 0x7;
    if (exp == 15 && mant == 7) return 0.0f;
    float val;
    if (exp == 0) {
        val = std::ldexp((float)mant, -9);
    } else {
        val = std::ldexp(1.0f + (float)mant / 8.0f, exp - 7);
    }
    return sign ? -val : val;
}

static float cpu_ue8m0(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    uint32_t bits = (uint32_t)e << 23;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static void test_rmsnorm() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int T = 7, D = 2304;
    const float eps = 1e-6f;
    std::vector<__hip_bfloat16> hx(T * D), hw(D), ho(T * D);
    for (int i = 0; i < T * D; ++i) hx[i] = h_f2bf(dist(rng));
    for (int i = 0; i < D; ++i) hw[i] = h_f2bf(0.5f + 0.5f * dist(rng));

    std::vector<float> ref(T * D);
    for (int t = 0; t < T; ++t) {
        float ss = 0.0f;
        for (int d = 0; d < D; ++d) {
            float v = h_bf2f(hx[t * D + d]);
            ss += v * v;
        }
        float rstd = 1.0f / std::sqrt(ss / D + eps);
        for (int d = 0; d < D; ++d) {
            ref[t * D + d] = h_bf2f(hx[t * D + d]) * rstd * h_bf2f(hw[d]);
        }
    }

    __hip_bfloat16 *dx, *dw, *dout;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));

    ink::launch_rmsnorm(dx, dw, dout, T, D, eps, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("rmsnorm", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dout));
}

static void test_sconv_static_and_dynamic() {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int T = 6, C = 1024;
    std::vector<__hip_bfloat16> hx(T * C), hw(C * 4), hs(3 * C), ho(T * C), hsnap(T * 3 * C);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hw) v = h_f2bf(dist(rng));
    for (auto& v : hs) v = h_f2bf(dist(rng));

    std::vector<float> ref(T * C);
    std::vector<float> st(3 * C);
    for (int i = 0; i < 3 * C; ++i) st[i] = h_bf2f(hs[i]);
    const float inv_sqrt5 = 0.44721359549995793f;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            float xt = h_bf2f(hx[t * C + c]);
            float y = (h_bf2f(hw[c * 4 + 0]) * st[0 * C + c] +
                       h_bf2f(hw[c * 4 + 1]) * st[1 * C + c] +
                       h_bf2f(hw[c * 4 + 2]) * st[2 * C + c] +
                       h_bf2f(hw[c * 4 + 3]) * xt + xt) * inv_sqrt5;
            ref[t * C + c] = y;
            st[0 * C + c] = st[1 * C + c];
            st[1 * C + c] = st[2 * C + c];
            st[2 * C + c] = xt;
        }
    }

    __hip_bfloat16 *dx, *dw, *ds, *dout, *dsnap;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&ds, hs.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMalloc(&dsnap, hsnap.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));

    ink::launch_sconv_static(dx, dw, ds, dout, T, C, nullptr, dsnap);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsnap.data(), dsnap, hsnap.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> got(T * C);
    for (int i = 0; i < T * C; ++i) got[i] = h_bf2f(ho[i]);
    check_close("sconv_static", got, ref, 2e-2f);

    std::vector<float> got_last_snap(3 * C);
    for (int i = 0; i < 3 * C; ++i) got_last_snap[i] = h_bf2f(hsnap[(T - 1) * 3 * C + i]);
    check_close("sconv_static_snap", got_last_snap, st, 2e-2f);

    const int n_kv_heads = 8, head_dim = 128;
    std::vector<__hip_bfloat16> hsw(4 * C), hdw(T * n_kv_heads * 4);
    for (auto& v : hsw) v = h_f2bf(dist(rng));
    for (auto& v : hdw) v = h_f2bf(dist(rng));
    for (int i = 0; i < 3 * C; ++i) st[i] = h_bf2f(hs[i]);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            int h = c / head_dim;
            float xt = h_bf2f(hx[t * C + c]);
            float tap0 = h_bf2f(hsw[0 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 0]);
            float tap1 = h_bf2f(hsw[1 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 1]);
            float tap2 = h_bf2f(hsw[2 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 2]);
            float tap3 = h_bf2f(hsw[3 * C + c]) + h_bf2f(hdw[t * n_kv_heads * 4 + h * 4 + 3]);
            ref[t * C + c] = (tap0 * xt + tap1 * st[2 * C + c] + tap2 * st[1 * C + c] + tap3 * st[0 * C + c] + xt) / 3.0f;
            st[0 * C + c] = st[1 * C + c];
            st[1 * C + c] = st[2 * C + c];
            st[2 * C + c] = xt;
        }
    }

    __hip_bfloat16 *dsw, *ddw;
    CHECK_HIP(hipMalloc(&dsw, hsw.size() * 2));
    CHECK_HIP(hipMalloc(&ddw, hdw.size() * 2));
    CHECK_HIP(hipMemcpy(dsw, hsw.data(), hsw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddw, hdw.data(), hdw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));

    ink::launch_sconv_dynamic(dx, dsw, ddw, ds, dout, T, n_kv_heads, head_dim, nullptr, dsnap);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    for (int i = 0; i < T * C; ++i) got[i] = h_bf2f(ho[i]);
    check_close("sconv_dynamic", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(ds));
    CHECK_HIP(hipFree(dout));
    CHECK_HIP(hipFree(dsnap));
    CHECK_HIP(hipFree(dsw));
    CHECK_HIP(hipFree(ddw));
}

static void test_moe_nvfp4_and_mxfp8() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::uniform_int_distribution<int> scdist(48, 72);

    const int T = 2, D = 256, inter = 128, E = 4, K = 2;
    const float gate_cap = 4.0f, up_cap = 25.0f;

    std::vector<__hip_bfloat16> hx(T * D), ho(T * D);
    for (auto& v : hx) v = h_f2bf(fdist(rng));
    std::vector<int32_t> topk_ids = {0, 2, 1, 3};
    std::vector<float> topk_w = {0.6f, 0.4f, 0.3f, 0.7f};

    std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 2));
    std::vector<uint8_t> w13_sc(E * 2 * inter * (D / 16));
    std::vector<float> w13_amax = {1.2f, 0.9f, 1.5f, 1.1f};
    float w13_denom = 6.0f;

    std::vector<uint8_t> w2_u8(E * D * (inter / 2));
    std::vector<uint8_t> w2_sc(E * D * (inter / 16));
    std::vector<float> w2_amax = {0.8f, 1.3f, 0.7f, 1.0f};
    float w2_denom = 6.0f;

    for (auto& b : w13_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w13_sc) b = (uint8_t)scdist(rng);
    for (auto& b : w2_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w2_sc) b = (uint8_t)scdist(rng);

    std::vector<float> ref_nvfp4(T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = topk_ids[t * K + k];
            float gamma = topk_w[t * K + k];
            float gs13 = w13_amax[e] / w13_denom;
            float gs2 = w2_amax[e] / w2_denom;
            std::vector<float> act(inter);
            for (int j = 0; j < inter; ++j) {
                float ag = 0.0f, au = 0.0f;
                for (int blk = 0; blk < D / 16; ++blk) {
                    float bsg = cpu_e4m3(w13_sc[((e * 2 * inter) + 2 * j) * (D / 16) + blk]);
                    float bsu = cpu_e4m3(w13_sc[((e * 2 * inter) + 2 * j + 1) * (D / 16) + blk]);
                    float lg = 0.0f, lu = 0.0f;
                    for (int bi = 0; bi < 8; ++bi) {
                        uint8_t bg = w13_u8[((e * 2 * inter) + 2 * j) * (D / 2) + blk * 8 + bi];
                        uint8_t bu = w13_u8[((e * 2 * inter) + 2 * j + 1) * (D / 2) + blk * 8 + bi];
                        float x0 = h_bf2f(hx[t * D + blk * 16 + bi * 2]);
                        float x1 = h_bf2f(hx[t * D + blk * 16 + bi * 2 + 1]);
                        lg += cpu_e2m1(bg & 0xF) * x0 + cpu_e2m1(bg >> 4) * x1;
                        lu += cpu_e2m1(bu & 0xF) * x0 + cpu_e2m1(bu >> 4) * x1;
                    }
                    ag += lg * bsg;
                    au += lu * bsu;
                }
                ag *= gs13;
                au *= gs13;
                float sig = 1.0f / (1.0f + std::exp(-ag));
                float gc = std::tanh(ag / gate_cap) * gate_cap;
                float uc = std::tanh(au / up_cap) * up_cap;
                act[j] = h_bf2f(h_f2bf((gc * sig * uc) * gamma));
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int blk = 0; blk < inter / 16; ++blk) {
                    float bs = cpu_e4m3(w2_sc[(e * D + d) * (inter / 16) + blk]);
                    float loc = 0.0f;
                    for (int bi = 0; bi < 8; ++bi) {
                        uint8_t bw = w2_u8[(e * D + d) * (inter / 2) + blk * 8 + bi];
                        loc += cpu_e2m1(bw & 0xF) * act[blk * 16 + bi * 2]
                             + cpu_e2m1(bw >> 4) * act[blk * 16 + bi * 2 + 1];
                    }
                    acc += loc * bs;
                }
                ref_nvfp4[t * D + d] += acc * gs2;
            }
        }
    }

    __hip_bfloat16 *dx, *dout;
    int32_t *d_ids;
    float *d_w, *d_act, *d_a13, *d_d13, *d_a2, *d_d2;
    uint8_t *d_w13, *d_s13, *d_w2, *d_s2;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMalloc(&d_ids, topk_ids.size() * 4));
    CHECK_HIP(hipMalloc(&d_w, topk_w.size() * 4));
    CHECK_HIP(hipMalloc(&d_act, T * K * inter * 4));
    CHECK_HIP(hipMalloc(&d_w13, w13_u8.size()));
    CHECK_HIP(hipMalloc(&d_s13, w13_sc.size()));
    CHECK_HIP(hipMalloc(&d_a13, E * 4));
    CHECK_HIP(hipMalloc(&d_d13, 4));
    CHECK_HIP(hipMalloc(&d_w2, w2_u8.size()));
    CHECK_HIP(hipMalloc(&d_s2, w2_sc.size()));
    CHECK_HIP(hipMalloc(&d_a2, E * 4));
    CHECK_HIP(hipMalloc(&d_d2, 4));

    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ids, topk_ids.data(), topk_ids.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, topk_w.data(), topk_w.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w13, w13_u8.data(), w13_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s13, w13_sc.data(), w13_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a13, w13_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d13, &w13_denom, 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2, w2_u8.data(), w2_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s2, w2_sc.data(), w2_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a2, w2_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d2, &w2_denom, 4, hipMemcpyHostToDevice));

    ink::launch_moe_nvfp4(dx, d_ids, d_w, d_w13, d_s13, d_a13, d_d13,
                          d_w2, d_s2, d_a2, d_d2, d_act, dout,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("moe_nvfp4", got, ref_nvfp4, 1e-1f);

    std::vector<uint8_t> mx_w13(E * 2 * inter * D);
    std::vector<uint8_t> mx_s13(E * 2 * inter * (D / 32));
    std::vector<uint8_t> mx_w2(E * D * inter);
    std::vector<uint8_t> mx_s2(E * D * (inter / 32));
    std::uniform_int_distribution<int> e8dist(124, 129);
    for (auto& b : mx_w13) b = (uint8_t)(u8dist(rng) & 0x7F);
    for (auto& b : mx_s13) b = (uint8_t)e8dist(rng);
    for (auto& b : mx_w2) b = (uint8_t)(u8dist(rng) & 0x7F);
    for (auto& b : mx_s2) b = (uint8_t)e8dist(rng);

    std::vector<float> ref_mx(T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) {
            int e = topk_ids[t * K + k];
            float gamma = topk_w[t * K + k];
            std::vector<float> act(inter);
            for (int j = 0; j < inter; ++j) {
                float ag = 0.0f, au = 0.0f;
                for (int blk = 0; blk < D / 32; ++blk) {
                    float bsg = cpu_ue8m0(mx_s13[((e * 2 * inter) + 2 * j) * (D / 32) + blk]);
                    float bsu = cpu_ue8m0(mx_s13[((e * 2 * inter) + 2 * j + 1) * (D / 32) + blk]);
                    float lg = 0.0f, lu = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        float xv = h_bf2f(hx[t * D + blk * 32 + i]);
                        lg += cpu_e4m3(mx_w13[((e * 2 * inter) + 2 * j) * D + blk * 32 + i]) * xv;
                        lu += cpu_e4m3(mx_w13[((e * 2 * inter) + 2 * j + 1) * D + blk * 32 + i]) * xv;
                    }
                    ag += lg * bsg;
                    au += lu * bsu;
                }
                float sig = 1.0f / (1.0f + std::exp(-ag));
                float gc = std::tanh(ag / gate_cap) * gate_cap;
                float uc = std::tanh(au / up_cap) * up_cap;
                act[j] = h_bf2f(h_f2bf((gc * sig * uc) * gamma));
            }
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int blk = 0; blk < inter / 32; ++blk) {
                    float bs = cpu_ue8m0(mx_s2[(e * D + d) * (inter / 32) + blk]);
                    float loc = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        loc += cpu_e4m3(mx_w2[(e * D + d) * inter + blk * 32 + i]) * act[blk * 32 + i];
                    }
                    acc += loc * bs;
                }
                ref_mx[t * D + d] += acc;
            }
        }
    }

    uint8_t *dm13, *dms13, *dm2, *dms2;
    CHECK_HIP(hipMalloc(&dm13, mx_w13.size()));
    CHECK_HIP(hipMalloc(&dms13, mx_s13.size()));
    CHECK_HIP(hipMalloc(&dm2, mx_w2.size()));
    CHECK_HIP(hipMalloc(&dms2, mx_s2.size()));
    CHECK_HIP(hipMemcpy(dm13, mx_w13.data(), mx_w13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms13, mx_s13.data(), mx_s13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dm2, mx_w2.data(), mx_w2.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms2, mx_s2.data(), mx_s2.size(), hipMemcpyHostToDevice));

    ink::launch_moe_mxfp8(dx, d_ids, d_w, dm13, dms13, dm2, dms2, d_act, dout,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("moe_mxfp8", got, ref_mx, 2e-1f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dout));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_act));
    CHECK_HIP(hipFree(d_w13));
    CHECK_HIP(hipFree(d_s13));
    CHECK_HIP(hipFree(d_a13));
    CHECK_HIP(hipFree(d_d13));
    CHECK_HIP(hipFree(d_w2));
    CHECK_HIP(hipFree(d_s2));
    CHECK_HIP(hipFree(d_a2));
    CHECK_HIP(hipFree(d_d2));
    CHECK_HIP(hipFree(dm13));
    CHECK_HIP(hipFree(dms13));
    CHECK_HIP(hipFree(dm2));
    CHECK_HIP(hipFree(dms2));
}

static void test_attention_local_and_global_paged() {
    std::mt19937 rng(999);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int T = 4, n_heads = 6, n_kv_heads = 2, head_dim = 128, d_rel = 16, rel_extent = 16;
    const int cache_cap = 128, window_size = 64;
    const float qk_clip = 22.62741699f, rel_clip = 8.0f, eps = 1e-6f;

    std::vector<__hip_bfloat16> hQ(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hK(T * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hV(T * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hR(T * n_heads * d_rel);
    std::vector<__hip_bfloat16> hqs(n_heads * head_dim, h_f2bf(1.0f));
    std::vector<__hip_bfloat16> hrs(n_heads * d_rel, h_f2bf(1.0f));
    std::vector<__hip_bfloat16> hrel(T * n_heads * rel_extent);
    std::vector<__hip_bfloat16> hgate(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hsinks(T * n_heads);
    std::vector<__hip_bfloat16> hout(T * n_heads * head_dim);

    for (auto& v : hQ) v = h_f2bf(dist(rng));
    for (auto& v : hK) v = h_f2bf(dist(rng));
    for (auto& v : hV) v = h_f2bf(dist(rng));
    for (auto& v : hR) v = h_f2bf(dist(rng));
    for (auto& v : hrel) v = h_f2bf(0.1f * dist(rng));
    for (auto& v : hgate) v = h_f2bf(dist(rng));
    for (auto& v : hsinks) v = h_f2bf(dist(rng));

    std::vector<float> q_ref(hQ.size()), k_ref(hK.size()), v_ref(hV.size());
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float v = h_bf2f(hQ[(t * n_heads + h) * head_dim + d]);
                q_ref[(t * n_heads + h) * head_dim + d] = v;
                ss += v * v;
            }
            float sc = std::min(1.0f, qk_clip / (std::sqrt(ss) + 1e-6f));
            for (int d = 0; d < head_dim; ++d) q_ref[(t * n_heads + h) * head_dim + d] *= sc;
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            float kss = 0.0f, vss = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float kv = h_bf2f(hK[(t * n_kv_heads + h) * head_dim + d]);
                float vv = h_bf2f(hV[(t * n_kv_heads + h) * head_dim + d]);
                k_ref[(t * n_kv_heads + h) * head_dim + d] = kv;
                v_ref[(t * n_kv_heads + h) * head_dim + d] = vv;
                kss += kv * kv;
                vss += vv * vv;
            }
            float ksc = std::min(1.0f, qk_clip / (std::sqrt(kss) + 1e-6f));
            float vrstd = 1.0f / std::sqrt(vss / head_dim + eps);
            for (int d = 0; d < head_dim; ++d) {
                k_ref[(t * n_kv_heads + h) * head_dim + d] *= ksc;
                v_ref[(t * n_kv_heads + h) * head_dim + d] *= vrstd;
            }
        }
    }

    std::vector<float> ref(T * n_heads * head_dim, 0.0f);
    float inv_sd = 1.0f / std::sqrt((float)head_dim);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            int kvh = h / (n_heads / n_kv_heads);
            float m = h_bf2f(hsinks[t * n_heads + h]);
            float l = 1.0f;
            std::vector<float> acc(head_dim, 0.0f);
            for (int kp = 0; kp <= t; ++kp) {
                float dot = 0.0f;
                for (int d = 0; d < head_dim; ++d) {
                    dot += q_ref[(t * n_heads + h) * head_dim + d] * k_ref[(kp * n_kv_heads + kvh) * head_dim + d];
                }
                dot *= inv_sd;
                int dist_k = t - kp;
                if (dist_k >= 0 && dist_k < rel_extent) dot += h_bf2f(hrel[(t * n_heads + h) * rel_extent + dist_k]);
                float mn = std::max(m, dot);
                float alpha = std::exp(m - mn);
                float p = std::exp(dot - mn);
                l = l * alpha + p;
                for (int d = 0; d < head_dim; ++d) {
                    acc[d] = acc[d] * alpha + p * v_ref[(kp * n_kv_heads + kvh) * head_dim + d];
                }
                m = mn;
            }
            for (int d = 0; d < head_dim; ++d) {
                float g = h_bf2f(hgate[(t * n_heads + h) * head_dim + d]);
                float sig = 1.0f / (1.0f + std::exp(-g));
                ref[(t * n_heads + h) * head_dim + d] = (acc[d] / l) * sig;
            }
        }
    }

    __hip_bfloat16 *dQ, *dK, *dV, *dR, *dqs, *drs, *dkc, *dvc, *drel, *dgate, *dsinks, *dout;
    uint8_t *dkf, *dvf;
    float *dks, *dvs;
    int32_t *dbt;
    std::vector<int32_t> hbt = {1, 0};

    CHECK_HIP(hipMalloc(&dQ, hQ.size() * 2));
    CHECK_HIP(hipMalloc(&dK, hK.size() * 2));
    CHECK_HIP(hipMalloc(&dV, hV.size() * 2));
    CHECK_HIP(hipMalloc(&dR, hR.size() * 2));
    CHECK_HIP(hipMalloc(&dqs, hqs.size() * 2));
    CHECK_HIP(hipMalloc(&drs, hrs.size() * 2));
    CHECK_HIP(hipMalloc(&dkc, cache_cap * n_kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dvc, cache_cap * n_kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dkf, cache_cap * n_kv_heads * head_dim));
    CHECK_HIP(hipMalloc(&dvf, cache_cap * n_kv_heads * head_dim));
    CHECK_HIP(hipMalloc(&dks, cache_cap * n_kv_heads * 4));
    CHECK_HIP(hipMalloc(&dvs, cache_cap * n_kv_heads * 4));
    CHECK_HIP(hipMalloc(&dbt, hbt.size() * 4));
    CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
    CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
    CHECK_HIP(hipMalloc(&dsinks, hsinks.size() * 2));
    CHECK_HIP(hipMalloc(&dout, hout.size() * 2));

    CHECK_HIP(hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dK, hK.data(), hK.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dV, hV.data(), hV.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dR, hR.data(), hR.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dqs, hqs.data(), hqs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drs, hrs.data(), hrs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsinks, hsinks.data(), hsinks.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbt, hbt.data(), hbt.size() * 4, hipMemcpyHostToDevice));

    ink::launch_attn_prep(dQ, dK, dV, dR, dqs, drs, dkc, dvc,
                          0, nullptr, T, cache_cap, true,
                          n_heads, n_kv_heads, head_dim, d_rel,
                          qk_clip, rel_clip, 8192.0f, 0.1f, eps, nullptr);
    ink::launch_attention(dQ, dkc, dvc, drel, dgate, dsinks, dout, nullptr,
                          0, nullptr, T, cache_cap, true, window_size,
                          n_heads, n_kv_heads, head_dim, rel_extent, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hout.data(), dout, hout.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(hout.size());
    for (size_t i = 0; i < hout.size(); ++i) got[i] = h_bf2f(hout[i]);
    check_close("attention_local_bf16", got, ref, 2e-2f);

    CHECK_HIP(hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dR, hR.data(), hR.size() * 2, hipMemcpyHostToDevice));
    ink::launch_attn_prep(dQ, dK, dV, dR, dqs, drs, nullptr, nullptr,
                          0, nullptr, T, cache_cap, false,
                          n_heads, n_kv_heads, head_dim, d_rel,
                          qk_clip, rel_clip, 8192.0f, 0.1f, eps, nullptr,
                          dkf, dvf, dks, dvs, dbt);
    ink::launch_attention(dQ, nullptr, nullptr, drel, dgate, dsinks, dout, nullptr,
                          0, nullptr, T, cache_cap, false, window_size,
                          n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
                          dkf, dvf, dks, dvs, dbt);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hout.data(), dout, hout.size() * 2, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < hout.size(); ++i) got[i] = h_bf2f(hout[i]);
    check_close("attention_global_paged_fp8", got, ref, 5e-2f);

    CHECK_HIP(hipFree(dQ));
    CHECK_HIP(hipFree(dK));
    CHECK_HIP(hipFree(dV));
    CHECK_HIP(hipFree(dR));
    CHECK_HIP(hipFree(dqs));
    CHECK_HIP(hipFree(drs));
    CHECK_HIP(hipFree(dkc));
    CHECK_HIP(hipFree(dvc));
    CHECK_HIP(hipFree(dkf));
    CHECK_HIP(hipFree(dvf));
    CHECK_HIP(hipFree(dks));
    CHECK_HIP(hipFree(dvs));
    CHECK_HIP(hipFree(dbt));
    CHECK_HIP(hipFree(drel));
    CHECK_HIP(hipFree(dgate));
    CHECK_HIP(hipFree(dsinks));
    CHECK_HIP(hipFree(dout));
}

static void test_attention_batched_splitk() {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    const int B = 2, L = 4, T = B * L;
    const int n_heads = 6, n_kv_heads = 2, head_dim = 128, rel_extent = 16;
    const int max_slots = 2, cache_cap = 128, max_blocks_per_seq = 4;
    const int kv_len = 84;
    const int total_blocks = max_slots * max_blocks_per_seq;
    const int total_paged = total_blocks * 64;

    std::vector<__hip_bfloat16> hQ(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hrel(T * n_heads * rel_extent);
    std::vector<__hip_bfloat16> hgate(T * n_heads * head_dim);
    std::vector<__hip_bfloat16> hsinks(T * n_heads);
    std::vector<__hip_bfloat16> hkc(max_slots * cache_cap * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hvc(max_slots * cache_cap * n_kv_heads * head_dim);
    std::vector<uint8_t> hkf(total_paged * n_kv_heads * head_dim);
    std::vector<uint8_t> hvf(total_paged * n_kv_heads * head_dim);
    std::vector<float> hks(total_paged * n_kv_heads, 0.01f);
    std::vector<float> hvs(total_paged * n_kv_heads, 0.01f);
    for (auto& v : hQ) v = h_f2bf(dist(rng));
    for (auto& v : hrel) v = h_f2bf(dist(rng));
    for (auto& v : hgate) v = h_f2bf(dist(rng));
    for (auto& v : hsinks) v = h_f2bf(dist(rng));
    for (auto& v : hkc) v = h_f2bf(dist(rng));
    for (auto& v : hvc) v = h_f2bf(dist(rng));
    for (size_t i = 0; i < hkf.size(); ++i) hkf[i] = (uint8_t)((i * 37) % 120);
    for (size_t i = 0; i < hvf.size(); ++i) hvf[i] = (uint8_t)((i * 53) % 120);

    std::vector<int32_t> hslots = {0, 1};
    std::vector<int32_t> hpos = {kv_len - L, 20};
    std::vector<int32_t> hbt(max_slots * max_blocks_per_seq);
    for (int i = 0; i < (int)hbt.size(); ++i) hbt[i] = (int)hbt.size() - 1 - i;

    __hip_bfloat16 *dQ, *drel, *dgate, *dsinks, *dkc, *dvc, *dout_ref, *dout_sk;
    uint8_t *dkf, *dvf;
    float *dks, *dvs, *dscratch;
    int32_t *dslots, *dpos, *dbt;
    CHECK_HIP(hipMalloc(&dQ, hQ.size() * 2));
    CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
    CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
    CHECK_HIP(hipMalloc(&dsinks, hsinks.size() * 2));
    CHECK_HIP(hipMalloc(&dkc, hkc.size() * 2));
    CHECK_HIP(hipMalloc(&dvc, hvc.size() * 2));
    CHECK_HIP(hipMalloc(&dkf, hkf.size()));
    CHECK_HIP(hipMalloc(&dvf, hvf.size()));
    CHECK_HIP(hipMalloc(&dks, hks.size() * 4));
    CHECK_HIP(hipMalloc(&dvs, hvs.size() * 4));
    CHECK_HIP(hipMalloc(&dslots, hslots.size() * 4));
    CHECK_HIP(hipMalloc(&dpos, hpos.size() * 4));
    CHECK_HIP(hipMalloc(&dbt, hbt.size() * 4));
    CHECK_HIP(hipMalloc(&dout_ref, hQ.size() * 2));
    CHECK_HIP(hipMalloc(&dout_sk, hQ.size() * 2));
    CHECK_HIP(hipMalloc(&dscratch, (size_t)T * n_heads * 32 * 130 * sizeof(float)));

    CHECK_HIP(hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsinks, hsinks.data(), hsinks.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dkc, hkc.data(), hkc.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dvc, hvc.data(), hvc.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dkf, hkf.data(), hkf.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dvf, hvf.data(), hvf.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dks, hks.data(), hks.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dvs, hvs.data(), hvs.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dslots, hslots.data(), hslots.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dpos, hpos.data(), hpos.size() * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbt, hbt.data(), hbt.size() * 4, hipMemcpyHostToDevice));

    ink::launch_attention_batched(dQ, dkc, dvc, drel, dgate, dsinks, dout_ref, dslots, dpos,
                                  B, L, cache_cap, true, 64, n_heads, n_kv_heads, head_dim, rel_extent, nullptr);
    ink::launch_attention_batched(dQ, dkc, dvc, drel, dgate, dsinks, dout_sk, dslots, dpos,
                                  B, L, cache_cap, true, 64, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
                                  nullptr, nullptr, nullptr, nullptr, nullptr, 0, dscratch);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<__hip_bfloat16> href_bf(hQ.size()), hsk_bf(hQ.size());
    CHECK_HIP(hipMemcpy(href_bf.data(), dout_ref, href_bf.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsk_bf.data(), dout_sk, hsk_bf.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> fref(hQ.size()), fsk(hQ.size());
    for (size_t i = 0; i < hQ.size(); ++i) { fref[i] = h_bf2f(href_bf[i]); fsk[i] = h_bf2f(hsk_bf[i]); }
    check_close("attention_batched_splitk_local_bf16", fsk, fref, 1e-2f);

    ink::launch_attention_batched(dQ, nullptr, nullptr, drel, dgate, dsinks, dout_ref, dslots, dpos,
                                  B, L, cache_cap, false, 64, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
                                  dkf, dvf, dks, dvs, dbt, max_blocks_per_seq, nullptr);
    ink::launch_attention_batched(dQ, nullptr, nullptr, drel, dgate, dsinks, dout_sk, dslots, dpos,
                                  B, L, cache_cap, false, 64, n_heads, n_kv_heads, head_dim, rel_extent, nullptr,
                                  dkf, dvf, dks, dvs, dbt, max_blocks_per_seq, dscratch);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(href_bf.data(), dout_ref, href_bf.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsk_bf.data(), dout_sk, hsk_bf.size() * 2, hipMemcpyDeviceToHost));
    for (size_t i = 0; i < hQ.size(); ++i) { fref[i] = h_bf2f(href_bf[i]); fsk[i] = h_bf2f(hsk_bf[i]); }
    check_close("attention_batched_splitk_global_fp8", fsk, fref, 1e-2f);

    CHECK_HIP(hipFree(dQ)); CHECK_HIP(hipFree(drel)); CHECK_HIP(hipFree(dgate)); CHECK_HIP(hipFree(dsinks));
    CHECK_HIP(hipFree(dkc)); CHECK_HIP(hipFree(dvc)); CHECK_HIP(hipFree(dkf)); CHECK_HIP(hipFree(dvf));
    CHECK_HIP(hipFree(dks)); CHECK_HIP(hipFree(dvs)); CHECK_HIP(hipFree(dslots)); CHECK_HIP(hipFree(dpos));
    CHECK_HIP(hipFree(dbt)); CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_sk)); CHECK_HIP(hipFree(dscratch));
}

static void test_dflash2_kernels() {
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int T = 4, D = 64, group_size = 16;
    const int n_groups = D / group_size;

    std::vector<__hip_bfloat16> hx(T * D), hbase(2 * D), hdyn(T * 4 * n_groups), ho(T * D);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hbase) v = h_f2bf(dist(rng));
    for (auto& v : hdyn) v = h_f2bf(dist(rng));

    const int half_idx = 1;
    std::vector<float> ref(T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < D; ++c) {
            int g = c / group_size;
            int d_base = t * 4 * n_groups + half_idx * 2 * n_groups + g;
            float w0 = h_bf2f(hbase[c]) + h_bf2f(hdyn[d_base]);
            float w1 = h_bf2f(hbase[D + c]) + h_bf2f(hdyn[d_base + n_groups]);
            float x0 = h_bf2f(hx[t * D + c]);
            float x1 = (t > 0) ? h_bf2f(hx[(t - 1) * D + c]) : 0.0f;
            ref[t * D + c] = w0 * x0 + w1 * x1;
        }
    }

    __hip_bfloat16 *dx, *dbase, *ddyn, *dout;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dbase, hbase.size() * 2));
    CHECK_HIP(hipMalloc(&ddyn, hdyn.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbase, hbase.data(), hbase.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddyn, hdyn.data(), hdyn.size() * 2, hipMemcpyHostToDevice));

    ink::launch_dflash2_grouped_dyn_conv(dx, dbase, ddyn, dout, T, D, group_size, 1, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("dflash2_grouped_dyn_conv", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dbase));
    CHECK_HIP(hipFree(ddyn));
    CHECK_HIP(hipFree(dout));
}

static void test_gpu_sparse_dry_sampled_verify() {
    const int V = 1024;
    const float softcap = 30.0f;
    std::vector<float> hlogits(V);
    for (int i = 0; i < V; ++i) hlogits[i] = -5.0f;
    hlogits[10] = 6.0f;
    hlogits[20] = 5.5f;
    hlogits[30] = 1.0f;

    std::vector<ink::SparseDryEntry> dry_entries = {{10, 4.0f}};
    std::vector<int32_t> dry_offsets = {0, 1};

    float* d_logits;
    ink::SampledRowSummary* d_sum;
    ink::SampledCand* d_cands;
    ink::SparseDryEntry* d_dry;
    int32_t* d_doff;
    CHECK_HIP(hipMalloc(&d_logits, V * 4));
    CHECK_HIP(hipMalloc(&d_sum, sizeof(ink::SampledRowSummary)));
    CHECK_HIP(hipMalloc(&d_cands, ink::kSampledVerifyMaxCand * sizeof(ink::SampledCand)));
    CHECK_HIP(hipMalloc(&d_dry, sizeof(ink::SparseDryEntry)));
    CHECK_HIP(hipMalloc(&d_doff, 2 * sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(d_logits, hlogits.data(), V * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_dry, dry_entries.data(), sizeof(ink::SparseDryEntry), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_doff, dry_offsets.data(), 2 * sizeof(int32_t), hipMemcpyHostToDevice));

    ink::SampledVerifyExtractArgs args{};
    args.inv_temps[0] = 1.0f;
    args.top_ps[0] = 0.95f;
    args.top_ks[0] = 0;
    args.bias_toks[0] = -1;
    args.bias_vals[0] = 0.0f;

    ink::launch_sampled_verify_extract(d_logits, d_sum, d_cands, 1, 0, V, 0, V, softcap, args, nullptr, d_dry, d_doff);
    CHECK_HIP(hipDeviceSynchronize());

    ink::SampledRowSummary hsum{};
    std::vector<ink::SampledCand> hcands(ink::kSampledVerifyMaxCand);
    CHECK_HIP(hipMemcpy(&hsum, d_sum, sizeof(hsum), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hcands.data(), d_cands, hcands.size() * sizeof(ink::SampledCand), hipMemcpyDeviceToHost));

    check_true("gpu_sparse_dry_demotes_penalized_token", hsum.count >= 1 && hcands[0].id == 20);

    CHECK_HIP(hipFree(d_logits));
    CHECK_HIP(hipFree(d_sum));
    CHECK_HIP(hipFree(d_cands));
    CHECK_HIP(hipFree(d_dry));
    CHECK_HIP(hipFree(d_doff));
}

static void test_bf16_and_nvfp4_gemv() {
    std::mt19937 rng(701);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int M = 4, N = 64, K = 256;
    std::vector<__hip_bfloat16> hx(M * K), hw(N * K), hy_bf16(M * N);
    std::vector<float> hy_fp32(M * N), ref(M * N, 0.0f);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hw) v = h_f2bf(dist(rng));
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) acc += h_bf2f(hx[m * K + k]) * h_bf2f(hw[n * K + k]);
            ref[m * N + n] = acc;
        }
    }

    __hip_bfloat16 *dx, *dw, *dy_bf16;
    float* dy_fp32;
    uint8_t *dw_fp4, *dw_sc;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&dy_bf16, hy_bf16.size() * 2));
    CHECK_HIP(hipMalloc(&dy_fp32, hy_fp32.size() * 4));
    CHECK_HIP(hipMalloc(&dw_fp4, (size_t)N * (K >> 1)));
    CHECK_HIP(hipMalloc(&dw_sc, (size_t)N * (K >> 4)));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));

    ink::launch_bf16_gemv(dx, dw, dy_bf16, M, N, K, nullptr);
    ink::launch_bf16_gemv_fp32(dx, dw, dy_fp32, M, N, K, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hy_bf16.data(), dy_bf16, hy_bf16.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy_fp32.data(), dy_fp32, hy_fp32.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> got_bf16(M * N);
    for (int i = 0; i < M * N; ++i) got_bf16[i] = h_bf2f(hy_bf16[i]);
    check_close("bf16_gemv", got_bf16, ref, 2e-2f);
    check_close("bf16_gemv_fp32", hy_fp32, ref, 1e-2f);

    ink::launch_quantize_bf16_to_nvfp4(dw, dw_fp4, dw_sc, N, K, nullptr);
    ink::launch_nvfp4_gemv(dx, dw_fp4, dw_sc, dy_bf16, M, N, K, nullptr);
    ink::launch_nvfp4_gemv_fp32(dx, dw_fp4, dw_sc, dy_fp32, M, N, K, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(hy_bf16.data(), dy_bf16, hy_bf16.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy_fp32.data(), dy_fp32, hy_fp32.size() * 4, hipMemcpyDeviceToHost));
    for (int i = 0; i < M * N; ++i) got_bf16[i] = h_bf2f(hy_bf16[i]);
    check_close("nvfp4_gemv", got_bf16, ref, 2.0f);
    check_close("nvfp4_gemv_fp32", hy_fp32, ref, 2.0f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dy_bf16));
    CHECK_HIP(hipFree(dy_fp32));
    CHECK_HIP(hipFree(dw_fp4));
    CHECK_HIP(hipFree(dw_sc));
}

static void test_moe_router_fused() {
    std::mt19937 rng(702);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    const int T = 4, D = 256, E = 64, K = 8;
    const float route_scale = 2.5f;
    std::vector<__hip_bfloat16> hx(T * D), hw(E * D);
    std::vector<float> hbias(E);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hw) v = h_f2bf(dist(rng));
    for (auto& v : hbias) v = dist(rng) * 0.2f;

    std::vector<int32_t> ref_ids(T * K);
    std::vector<float> ref_w(T * K);
    for (int t = 0; t < T; ++t) {
        std::vector<std::pair<float, int>> sc(E);
        std::vector<float> probs(E);
        for (int e = 0; e < E; ++e) {
            float acc = 0.0f;
            for (int d = 0; d < D; ++d) acc += h_bf2f(hx[t * D + d]) * h_bf2f(hw[e * D + d]);
            float p = 1.0f / (1.0f + std::exp(-acc));
            probs[e] = p;
            sc[e] = {p + hbias[e], -e};
        }
        std::sort(sc.begin(), sc.end(), std::greater<std::pair<float, int>>());
        float sum_w = 0.0f;
        for (int k = 0; k < K; ++k) {
            int e = -sc[k].second;
            ref_ids[t * K + k] = e;
            ref_w[t * K + k] = probs[e];
            sum_w += probs[e];
        }
        for (int k = 0; k < K; ++k) ref_w[t * K + k] *= route_scale / sum_w;
    }

    __hip_bfloat16 *dx, *dw;
    float *dbias, *dlogits, *dtopk_w;
    int32_t* dtopk_i;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
    CHECK_HIP(hipMalloc(&dbias, hbias.size() * 4));
    CHECK_HIP(hipMalloc(&dlogits, T * E * 4));
    CHECK_HIP(hipMalloc(&dtopk_i, T * K * 4));
    CHECK_HIP(hipMalloc(&dtopk_w, T * K * 4));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbias, hbias.data(), hbias.size() * 4, hipMemcpyHostToDevice));

    ink::launch_moe_router(dx, dw, dbias, dlogits, dtopk_i, dtopk_w, T, D, E, K, route_scale, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> got_ids(T * K);
    std::vector<float> got_w(T * K);
    CHECK_HIP(hipMemcpy(got_ids.data(), dtopk_i, got_ids.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(got_w.data(), dtopk_w, got_w.size() * 4, hipMemcpyDeviceToHost));
    check_true("moe_router_fused_ids", got_ids == ref_ids);
    check_close("moe_router_fused_weights", got_w, ref_w, 1e-3f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dbias));
    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(dtopk_i));
    CHECK_HIP(hipFree(dtopk_w));
}

static void test_attention_fa2_mfma_prefill() {
    std::mt19937 rng(703);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    const int T = 48, H = 4, HKV = 2, D = 128, rel_ext = 32, cap = 64, win = 32;
    std::vector<__hip_bfloat16> hq(T * H * D), hk(cap * HKV * D), hv(cap * HKV * D);
    std::vector<__hip_bfloat16> hrel(T * H * rel_ext), hgate(T * H * D), hsinks(T * H);
    for (auto& v : hq) v = h_f2bf(dist(rng));
    for (auto& v : hk) v = h_f2bf(dist(rng));
    for (auto& v : hv) v = h_f2bf(dist(rng));
    for (auto& v : hrel) v = h_f2bf(dist(rng) * 0.2f);
    for (auto& v : hgate) v = h_f2bf(dist(rng));
    for (auto& v : hsinks) v = h_f2bf(dist(rng) * 0.1f);

    std::vector<float> ref(T * H * D, 0.0f);
    float inv_sqrt_d = 1.0f / std::sqrt((float)D);
    for (int t = 0; t < T; ++t) {
        int k_lo = std::max(0, t - win + 1);
        for (int h = 0; h < H; ++h) {
            int kvh = h / (H / HKV);
            float m = h_bf2f(hsinks[t * H + h]);
            std::vector<float> scores(t - k_lo + 1);
            for (int kp = k_lo; kp <= t; ++kp) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) {
                    dot += h_bf2f(hq[(t * H + h) * D + d]) * h_bf2f(hk[(kp * HKV + kvh) * D + d]);
                }
                dot *= inv_sqrt_d;
                int dist_k = t - kp;
                if (dist_k < rel_ext) dot += h_bf2f(hrel[(t * H + h) * rel_ext + dist_k]);
                scores[kp - k_lo] = dot;
                m = std::max(m, dot);
            }
            float l = std::exp(h_bf2f(hsinks[t * H + h]) - m);
            std::vector<float> acc(D, 0.0f);
            for (int kp = k_lo; kp <= t; ++kp) {
                float p = std::exp(scores[kp - k_lo] - m);
                l += p;
                for (int d = 0; d < D; ++d) acc[d] += p * h_bf2f(hv[(kp * HKV + kvh) * D + d]);
            }
            for (int d = 0; d < D; ++d) {
                float gv = h_bf2f(hgate[(t * H + h) * D + d]);
                float sig = 1.0f / (1.0f + std::exp(-gv));
                ref[(t * H + h) * D + d] = (acc[d] / l) * sig;
            }
        }
    }

    __hip_bfloat16 *dq, *dk, *dv, *drel, *dgate, *dsinks, *dout;
    CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
    CHECK_HIP(hipMalloc(&dk, hk.size() * 2));
    CHECK_HIP(hipMalloc(&dv, hv.size() * 2));
    CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
    CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
    CHECK_HIP(hipMalloc(&dsinks, hsinks.size() * 2));
    CHECK_HIP(hipMalloc(&dout, hq.size() * 2));
    CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dv, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsinks, hsinks.data(), hsinks.size() * 2, hipMemcpyHostToDevice));

    ink::launch_attention(dq, dk, dv, drel, dgate, dsinks, dout, nullptr,
                          0, nullptr, T, cap, true, win, H, HKV, D, rel_ext, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<__hip_bfloat16> ho(hq.size());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(hq.size());
    for (size_t i = 0; i < ho.size(); ++i) got[i] = h_bf2f(ho[i]);
    check_close("attention_fa2_mfma_prefill", got, ref, 3e-2f);

    CHECK_HIP(hipFree(dq));
    CHECK_HIP(hipFree(dk));
    CHECK_HIP(hipFree(dv));
    CHECK_HIP(hipFree(drel));
    CHECK_HIP(hipFree(dgate));
    CHECK_HIP(hipFree(dsinks));
    CHECK_HIP(hipFree(dout));
}

static void test_dflash2_batched_conv_and_topk16() {
    std::mt19937 rng(704);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const int B_seq = 4, blk = 8, D = 128, group_size = 16;
    const int T = B_seq * blk;
    const int n_groups = D / group_size;
    std::vector<__hip_bfloat16> hx(T * D), hbase(2 * D), hdyn(T * 4 * n_groups), ho(T * D);
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hbase) v = h_f2bf(dist(rng));
    for (auto& v : hdyn) v = h_f2bf(dist(rng));

    std::vector<float> ref(T * D, 0.0f);
    for (int b = 0; b < B_seq; ++b) {
        for (int l = 0; l < blk; ++l) {
            int row = b * blk + l;
            for (int c = 0; c < D; ++c) {
                int g = c / group_size;
                int d_base = row * 4 * n_groups + g;
                float w0 = h_bf2f(hbase[c]) + h_bf2f(hdyn[d_base]);
                float w1 = h_bf2f(hbase[D + c]) + h_bf2f(hdyn[d_base + n_groups]);
                float x0 = h_bf2f(hx[row * D + c]);
                float x1 = (l > 0) ? h_bf2f(hx[(row - 1) * D + c]) : 0.0f;
                ref[row * D + c] = w0 * x0 + w1 * x1;
            }
        }
    }

    __hip_bfloat16 *dx, *dbase, *ddyn, *dout;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dbase, hbase.size() * 2));
    CHECK_HIP(hipMalloc(&ddyn, hdyn.size() * 2));
    CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbase, hbase.data(), hbase.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddyn, hdyn.data(), hdyn.size() * 2, hipMemcpyHostToDevice));

    ink::launch_dflash2_grouped_dyn_conv_batched(dx, dbase, ddyn, dout, B_seq, blk, D, group_size, 0, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> got(T * D);
    for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
    check_close("dflash2_grouped_dyn_conv_batched", got, ref, 2e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dbase));
    CHECK_HIP(hipFree(ddyn));
    CHECK_HIP(hipFree(dout));

    const int M = 4, V = 4096;
    std::vector<float> hlogits(M * V);
    for (auto& v : hlogits) v = dist(rng) * 5.0f;
    for (int m = 0; m < M; ++m) hlogits[m * V + 100 + m * 17] = 20.0f;

    float *dlogits, *dtopv;
    int32_t* dtopi;
    CHECK_HIP(hipMalloc(&dlogits, hlogits.size() * 4));
    CHECK_HIP(hipMalloc(&dtopv, M * 16 * 4));
    CHECK_HIP(hipMalloc(&dtopi, M * 16 * 4));
    CHECK_HIP(hipMemcpy(dlogits, hlogits.data(), hlogits.size() * 4, hipMemcpyHostToDevice));
    ink::launch_dflash2_topk16(dlogits, dtopv, dtopi, nullptr, M, V, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> htopi(M * 16);
    CHECK_HIP(hipMemcpy(htopi.data(), dtopi, htopi.size() * 4, hipMemcpyDeviceToHost));
    bool ok = true;
    for (int m = 0; m < M; ++m) {
        if (htopi[m * 16] != 100 + m * 17) ok = false;
    }
    check_true("dflash2_topk16_splitv", ok);
    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(dtopv));
    CHECK_HIP(hipFree(dtopi));
}

static void test_attn_res_parN() {
    std::mt19937 rng(705);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int T = 4, D = 2304, num_stack = 3, stack_stride = T * D, num_q = 2;
    const int N = num_stack + 1;
    const float eps = 1e-6f;

    std::vector<__hip_bfloat16> hstack(num_stack * stack_stride);
    std::vector<__hip_bfloat16> hlast(T * D), hadd(T * D), hnw(num_q * D);
    std::vector<float> hq(num_q * D);
    const float block_scales[4] = {0.25f, 4.0f, 16.0f, 0.5f};
    for (int n = 0; n < num_stack; ++n) {
        for (int i = 0; i < stack_stride; ++i) {
            hstack[n * stack_stride + i] = h_f2bf(dist(rng) * block_scales[n]);
        }
    }
    for (auto& v : hlast) v = h_f2bf(dist(rng) * block_scales[3]);
    for (auto& v : hadd) v = h_f2bf(dist(rng) * 0.25f);
    for (auto& v : hnw) v = h_f2bf(0.8f + 0.2f * dist(rng));
    for (auto& v : hq) v = dist(rng);

    std::vector<float> ref_bf16(num_q * T * D, 0.0f);
    std::vector<float> ref_fp32(num_q * T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
        std::vector<std::vector<float>> vals(N, std::vector<float>(D));
        std::vector<float> inv_rms(N);
        for (int n = 0; n < N; ++n) {
            float ss = 0.0f;
            for (int d = 0; d < D; ++d) {
                float v = (n < num_stack)
                    ? h_bf2f(hstack[n * stack_stride + t * D + d])
                    : (h_bf2f(hlast[t * D + d]) + h_bf2f(hadd[t * D + d]));
                vals[n][d] = v;
                ss += v * v;
            }
            inv_rms[n] = 1.0f / std::sqrt(ss / D + 1e-6f);
        }
        for (int qi = 0; qi < num_q; ++qi) {
            std::vector<float> scores(N);
            float max_s = -1e30f;
            for (int n = 0; n < N; ++n) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += vals[n][d] * hq[qi * D + d];
                scores[n] = dot * inv_rms[n];
                max_s = std::max(max_s, scores[n]);
            }
            float sum_e = 0.0f;
            for (int n = 0; n < N; ++n) {
                scores[n] = std::exp(scores[n] - max_s);
                sum_e += scores[n];
            }
            float out_ss = 0.0f;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int n = 0; n < N; ++n) acc += (scores[n] / sum_e) * inv_rms[n] * vals[n][d];
                ref_fp32[(qi * T + t) * D + d] = acc;
                out_ss += acc * acc;
            }
            float rstd = 1.0f / std::sqrt(out_ss / D + eps);
            for (int d = 0; d < D; ++d) {
                float v = ref_fp32[(qi * T + t) * D + d] * rstd * h_bf2f(hnw[qi * D + d]);
                ref_bf16[(qi * T + t) * D + d] = h_bf2f(h_f2bf(v));
            }
        }
    }

    __hip_bfloat16 *dstack, *dlast, *dadd, *dnw, *dout_bf16;
    float *dq, *dout_fp32;
    CHECK_HIP(hipMalloc(&dstack, hstack.size() * 2));
    CHECK_HIP(hipMalloc(&dlast, hlast.size() * 2));
    CHECK_HIP(hipMalloc(&dadd, hadd.size() * 2));
    CHECK_HIP(hipMalloc(&dnw, hnw.size() * 2));
    CHECK_HIP(hipMalloc(&dq, hq.size() * 4));
    CHECK_HIP(hipMalloc(&dout_bf16, num_q * T * D * 2));
    CHECK_HIP(hipMalloc(&dout_fp32, num_q * T * D * 4));
    CHECK_HIP(hipMemcpy(dstack, hstack.data(), hstack.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dlast, hlast.data(), hlast.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dadd, hadd.data(), hadd.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dnw, hnw.data(), hnw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));

    ink::launch_attn_res(dstack, num_stack, stack_stride, dlast, dadd, dq, num_q, dnw,
                         dout_bf16, nullptr, T, D, eps, nullptr);
    ink::launch_attn_res(dstack, num_stack, stack_stride, dlast, dadd, dq, num_q, nullptr,
                         nullptr, dout_fp32, T, D, eps, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<__hip_bfloat16> ho_bf16(num_q * T * D);
    std::vector<float> ho_fp32(num_q * T * D);
    CHECK_HIP(hipMemcpy(ho_bf16.data(), dout_bf16, ho_bf16.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(ho_fp32.data(), dout_fp32, ho_fp32.size() * 4, hipMemcpyDeviceToHost));
    std::vector<float> got_bf16(num_q * T * D);
    for (size_t i = 0; i < ho_bf16.size(); ++i) got_bf16[i] = h_bf2f(ho_bf16[i]);
    check_close("attn_res_parN_bf16", got_bf16, ref_bf16, 2e-2f);
    check_close("attn_res_parN_fp32", ho_fp32, ref_fp32, 2e-2f);

    CHECK_HIP(hipFree(dstack));
    CHECK_HIP(hipFree(dlast));
    CHECK_HIP(hipFree(dadd));
    CHECK_HIP(hipFree(dnw));
    CHECK_HIP(hipFree(dq));
    CHECK_HIP(hipFree(dout_bf16));
    CHECK_HIP(hipFree(dout_fp32));
}

static void test_attn_res_general_inv_rms() {
    auto run_case = [](const char* label, int T, int D, int num_stack) {
        std::mt19937 rng(810 + D + num_stack);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        const int stack_stride = T * D, num_q = 1;
        const int N = num_stack + 1;
        const float eps = 1e-6f;

        std::vector<__hip_bfloat16> hstack(num_stack * stack_stride);
        std::vector<__hip_bfloat16> hlast(T * D), hnw(D);
        std::vector<float> hq(D);
        for (int n = 0; n < num_stack; ++n) {
            float sc = (n % 2 == 0) ? 0.2f : (float)(2 << (n % 4));
            for (int i = 0; i < stack_stride; ++i) hstack[n * stack_stride + i] = h_f2bf(dist(rng) * sc);
        }
        for (auto& v : hlast) v = h_f2bf(dist(rng) * 12.0f);
        for (auto& v : hnw) v = h_f2bf(0.8f + 0.2f * dist(rng));
        for (auto& v : hq) v = dist(rng);

        std::vector<float> ref_bf16(T * D, 0.0f);
        std::vector<float> ref_fp32(T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            std::vector<std::vector<float>> vals(N, std::vector<float>(D));
            std::vector<float> inv_rms(N);
            for (int n = 0; n < N; ++n) {
                float ss = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float v = (n < num_stack)
                        ? h_bf2f(hstack[n * stack_stride + t * D + d])
                        : h_bf2f(hlast[t * D + d]);
                    vals[n][d] = v;
                    ss += v * v;
                }
                inv_rms[n] = 1.0f / std::sqrt(ss / D + 1e-6f);
            }
            std::vector<float> scores(N);
            float max_s = -1e30f;
            for (int n = 0; n < N; ++n) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += vals[n][d] * hq[d];
                scores[n] = dot * inv_rms[n];
                max_s = std::max(max_s, scores[n]);
            }
            float sum_e = 0.0f;
            for (int n = 0; n < N; ++n) {
                scores[n] = std::exp(scores[n] - max_s);
                sum_e += scores[n];
            }
            float out_ss = 0.0f;
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int n = 0; n < N; ++n) acc += (scores[n] / sum_e) * inv_rms[n] * vals[n][d];
                ref_fp32[t * D + d] = acc;
                out_ss += acc * acc;
            }
            float rstd = 1.0f / std::sqrt(out_ss / D + eps);
            for (int d = 0; d < D; ++d) {
                ref_bf16[t * D + d] = h_bf2f(h_f2bf(ref_fp32[t * D + d] * rstd * h_bf2f(hnw[d])));
            }
        }

        __hip_bfloat16 *dstack, *dlast, *dnw, *dout_bf16;
        float *dq, *dout_fp32;
        CHECK_HIP(hipMalloc(&dstack, hstack.size() * 2));
        CHECK_HIP(hipMalloc(&dlast, hlast.size() * 2));
        CHECK_HIP(hipMalloc(&dnw, hnw.size() * 2));
        CHECK_HIP(hipMalloc(&dq, hq.size() * 4));
        CHECK_HIP(hipMalloc(&dout_bf16, T * D * 2));
        CHECK_HIP(hipMalloc(&dout_fp32, T * D * 4));
        CHECK_HIP(hipMemcpy(dstack, hstack.data(), hstack.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dlast, hlast.data(), hlast.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dnw, hnw.data(), hnw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));

        ink::launch_attn_res(dstack, num_stack, stack_stride, dlast, nullptr, dq, num_q, dnw,
                             dout_bf16, nullptr, T, D, eps, nullptr);
        ink::launch_attn_res(dstack, num_stack, stack_stride, dlast, nullptr, dq, num_q, nullptr,
                             nullptr, dout_fp32, T, D, eps, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<__hip_bfloat16> ho_bf16(T * D);
        std::vector<float> ho_fp32(T * D);
        CHECK_HIP(hipMemcpy(ho_bf16.data(), dout_bf16, ho_bf16.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(ho_fp32.data(), dout_fp32, ho_fp32.size() * 4, hipMemcpyDeviceToHost));
        std::vector<float> got_bf16(T * D);
        for (size_t i = 0; i < ho_bf16.size(); ++i) got_bf16[i] = h_bf2f(ho_bf16[i]);
        std::string bname = std::string(label) + "_bf16";
        std::string fname = std::string(label) + "_fp32";
        check_close(bname.c_str(), got_bf16, ref_bf16, 2e-2f);
        check_close(fname.c_str(), ho_fp32, ref_fp32, 2e-2f);

        CHECK_HIP(hipFree(dstack));
        CHECK_HIP(hipFree(dlast));
        CHECK_HIP(hipFree(dnw));
        CHECK_HIP(hipFree(dq));
        CHECK_HIP(hipFree(dout_bf16));
        CHECK_HIP(hipFree(dout_fp32));
    };
    run_case("attn_res_general_vec4", 2, 256, 8);
    run_case("attn_res_general_scalar", 2, 250, 3);
}

static void test_qrgs_and_kv_sconv_prep_fused() {
    std::mt19937 rng(706);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const int T = 4, n_heads = 8, n_kv_heads = 2, head_dim = 128, d_rel = 16, rel_extent = 1024;
    const int cache_cap = 32;
    const int q_dim = n_heads * head_dim;
    const int r_dim = n_heads * d_rel;
    const int qrgs_stride = q_dim + r_dim + q_dim + n_heads;
    const int kv_dim = n_kv_heads * head_dim;
    const float qk_clip = 22.62741699f, rel_clip = 8.0f, eps = 1e-6f;

    std::vector<__hip_bfloat16> hqrgs(T * qrgs_stride), hqs(q_dim), hrs(r_dim);
    std::vector<__hip_bfloat16> hrel_proj(d_rel * rel_extent);
    for (auto& v : hqrgs) v = h_f2bf(dist(rng));
    for (auto& v : hqs) v = h_f2bf(0.8f + 0.2f * dist(rng));
    for (auto& v : hrs) v = h_f2bf(0.8f + 0.2f * dist(rng));
    for (auto& v : hrel_proj) v = h_f2bf(0.2f * dist(rng));

    __hip_bfloat16 *dqrgs, *dqs, *drs, *drel_proj;
    __hip_bfloat16 *dQ_f, *dG_f, *dS_f, *dRel_f;
    CHECK_HIP(hipMalloc(&dqrgs, hqrgs.size() * 2));
    CHECK_HIP(hipMalloc(&dqs, hqs.size() * 2));
    CHECK_HIP(hipMalloc(&drs, hrs.size() * 2));
    CHECK_HIP(hipMalloc(&drel_proj, hrel_proj.size() * 2));
    CHECK_HIP(hipMalloc(&dQ_f, T * q_dim * 2));
    CHECK_HIP(hipMalloc(&dG_f, T * q_dim * 2));
    CHECK_HIP(hipMalloc(&dS_f, T * n_heads * 2));
    CHECK_HIP(hipMalloc(&dRel_f, T * n_heads * rel_extent * 2));
    CHECK_HIP(hipMemcpy(dqrgs, hqrgs.data(), hqrgs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dqs, hqs.data(), hqs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drs, hrs.data(), hrs.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(drel_proj, hrel_proj.data(), hrel_proj.size() * 2, hipMemcpyHostToDevice));

    ink::launch_qrgs_prep_rel_fused(dqrgs, dqs, drs, drel_proj,
                                    dQ_f, dG_f, dS_f, dRel_f,
                                    5, nullptr, T, true,
                                    n_heads, d_rel, rel_extent,
                                    qk_clip, rel_clip, 8192.0f, 0.1f, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<__hip_bfloat16> hQ_f(T * q_dim), hRel_f(T * n_heads * rel_extent);
    CHECK_HIP(hipMemcpy(hQ_f.data(), dQ_f, hQ_f.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hRel_f.data(), dRel_f, hRel_f.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> ref_Q(T * q_dim), ref_Rel(T * n_heads * rel_extent);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < n_heads; ++h) {
            float qss = 0.0f;
            for (int d = 0; d < head_dim; ++d) {
                float v = h_bf2f(hqrgs[t * qrgs_stride + h * head_dim + d]) * h_bf2f(hqs[h * head_dim + d]);
                qss += v * v;
            }
            float qsc = std::min(1.0f, qk_clip / (std::sqrt(qss) + 1e-6f));
            for (int d = 0; d < head_dim; ++d) {
                float v = h_bf2f(hqrgs[t * qrgs_stride + h * head_dim + d]) * h_bf2f(hqs[h * head_dim + d]);
                ref_Q[(t * n_heads + h) * head_dim + d] = v * qsc;
            }
            float rss = 0.0f;
            std::vector<float> rv(d_rel);
            for (int d = 0; d < d_rel; ++d) {
                float v = h_bf2f(hqrgs[t * qrgs_stride + q_dim + h * d_rel + d]) * h_bf2f(hrs[h * d_rel + d]);
                rv[d] = v;
                rss += v * v;
            }
            float rsc = std::min(1.0f, rel_clip / (std::sqrt(rss) + 1e-6f));
            for (int d = 0; d < d_rel; ++d) rv[d] = h_bf2f(h_f2bf(rv[d] * rsc));
            for (int e = 0; e < rel_extent; ++e) {
                float dot = 0.0f;
                for (int d = 0; d < d_rel; ++d) {
                    dot += rv[d] * h_bf2f(hrel_proj[d * rel_extent + e]);
                }
                ref_Rel[(t * n_heads + h) * rel_extent + e] = dot;
            }
        }
    }
    std::vector<float> got_Q(hQ_f.size()), got_Rel(hRel_f.size());
    for (size_t i = 0; i < hQ_f.size(); ++i) got_Q[i] = h_bf2f(hQ_f[i]);
    for (size_t i = 0; i < hRel_f.size(); ++i) got_Rel[i] = h_bf2f(hRel_f[i]);
    check_close("qrgs_prep_rel_fused_Q", got_Q, ref_Q, 2e-2f);
    check_close("qrgs_prep_rel_fused_rel", got_Rel, ref_Rel, 3e-2f);

    CHECK_HIP(hipFree(dqrgs));
    CHECK_HIP(hipFree(dqs));
    CHECK_HIP(hipFree(drs));
    CHECK_HIP(hipFree(drel_proj));
    CHECK_HIP(hipFree(dQ_f));
    CHECK_HIP(hipFree(dG_f));
    CHECK_HIP(hipFree(dS_f));
    CHECK_HIP(hipFree(dRel_f));

    std::vector<__hip_bfloat16> hkv(T * 2 * kv_dim), hwk(kv_dim * 4), hwv(kv_dim * 4);
    std::vector<__hip_bfloat16> hsk(3 * kv_dim), hsv(3 * kv_dim);
    for (auto& v : hkv) v = h_f2bf(dist(rng));
    for (auto& v : hwk) v = h_f2bf(dist(rng));
    for (auto& v : hwv) v = h_f2bf(dist(rng));
    for (auto& v : hsk) v = h_f2bf(dist(rng));
    for (auto& v : hsv) v = h_f2bf(dist(rng));

    __hip_bfloat16 *dkv, *dwk, *dwv, *dsk_f, *dsv_f, *dsk_r, *dsv_r;
    __hip_bfloat16 *dk_tmp, *dv_tmp, *dok_r, *dov_r;
    __hip_bfloat16 *dkc_f, *dvc_f, *dkc_r, *dvc_r, *dsnap_k_f, *dsnap_v_f, *dsnap_k_r, *dsnap_v_r;
    CHECK_HIP(hipMalloc(&dkv, hkv.size() * 2));
    CHECK_HIP(hipMalloc(&dwk, hwk.size() * 2));
    CHECK_HIP(hipMalloc(&dwv, hwv.size() * 2));
    CHECK_HIP(hipMalloc(&dsk_f, hsk.size() * 2));
    CHECK_HIP(hipMalloc(&dsv_f, hsv.size() * 2));
    CHECK_HIP(hipMalloc(&dsk_r, hsk.size() * 2));
    CHECK_HIP(hipMalloc(&dsv_r, hsv.size() * 2));
    CHECK_HIP(hipMalloc(&dk_tmp, T * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dv_tmp, T * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dok_r, T * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dov_r, T * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dkc_f, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dvc_f, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dkc_r, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dvc_r, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dsnap_k_f, T * 3 * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dsnap_v_f, T * 3 * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dsnap_k_r, T * 3 * kv_dim * 2));
    CHECK_HIP(hipMalloc(&dsnap_v_r, T * 3 * kv_dim * 2));

    CHECK_HIP(hipMemcpy(dkv, hkv.data(), hkv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dwk, hwk.data(), hwk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dwv, hwv.data(), hwv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsk_f, hsk.data(), hsk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsv_f, hsv.data(), hsv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsk_r, hsk.data(), hsk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsv_r, hsv.data(), hsv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dkc_f, 0, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMemset(dvc_f, 0, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMemset(dkc_r, 0, cache_cap * kv_dim * 2));
    CHECK_HIP(hipMemset(dvc_r, 0, cache_cap * kv_dim * 2));

    // kv_sconv_prep_fused is a wave64-hardcoded kernel (launches dim3(64),
    // lane=threadIdx.x spans 64 lanes, fp8 path assumes 128 cols/wave).
    // On wave32 (RDNA3) lanes 32-63 are inactive -> V-half unwritten.
    // Reference path is arch-neutral; guard the fused comparison.
    hipDeviceProp_t kv_prop{};
    int kv_dev = 0;
    CHECK_HIP(hipGetDevice(&kv_dev));
    CHECK_HIP(hipGetDeviceProperties(&kv_prop, kv_dev));
    const bool fused_wave64 = (kv_prop.warpSize == 64);
    ink::launch_kv_sconv_prep_fused(dkv, dwk, dsk_f, dwv, dsv_f, dkc_f, dvc_f,
                                    3, nullptr, T, cache_cap, n_kv_heads, head_dim,
                                    qk_clip, eps, nullptr, dsnap_k_f, dsnap_v_f);

    ink::launch_split_kv(dkv, dk_tmp, dv_tmp, T, kv_dim, nullptr);
    ink::launch_sconv_static_kv(dk_tmp, dwk, dsk_r, dok_r,
                                dv_tmp, dwv, dsv_r, dov_r,
                                T, kv_dim, nullptr, dsnap_k_r, dsnap_v_r);
    ink::launch_attn_prep_kv_only(dok_r, dov_r, dkc_r, dvc_r,
                                  3, nullptr, T, cache_cap, true,
                                  n_kv_heads, head_dim, qk_clip, eps, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<__hip_bfloat16> hkc_f(cache_cap * kv_dim), hkc_r(cache_cap * kv_dim);
    std::vector<__hip_bfloat16> hvc_f(cache_cap * kv_dim), hvc_r(cache_cap * kv_dim);
    std::vector<__hip_bfloat16> hsnk_f(T * 3 * kv_dim), hsnk_r(T * 3 * kv_dim);
    CHECK_HIP(hipMemcpy(hkc_f.data(), dkc_f, hkc_f.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hkc_r.data(), dkc_r, hkc_r.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hvc_f.data(), dvc_f, hvc_f.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hvc_r.data(), dvc_r, hvc_r.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsnk_f.data(), dsnap_k_f, hsnk_f.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hsnk_r.data(), dsnap_k_r, hsnk_r.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> fk_f(hkc_f.size()), fk_r(hkc_r.size()), fv_f(hvc_f.size()), fv_r(hvc_r.size());
    std::vector<float> fsn_f(hsnk_f.size()), fsn_r(hsnk_r.size());
    for (size_t i = 0; i < hkc_f.size(); ++i) {
        fk_f[i] = h_bf2f(hkc_f[i]); fk_r[i] = h_bf2f(hkc_r[i]);
        fv_f[i] = h_bf2f(hvc_f[i]); fv_r[i] = h_bf2f(hvc_r[i]);
    }
    for (size_t i = 0; i < hsnk_f.size(); ++i) {
        fsn_f[i] = h_bf2f(hsnk_f[i]); fsn_r[i] = h_bf2f(hsnk_r[i]);
    }
    check_close("kv_sconv_prep_fused_K", fk_f, fk_r, 2e-2f);
    if (fused_wave64) {
        check_close("kv_sconv_prep_fused_V", fv_f, fv_r, 2e-2f);
        check_close("kv_sconv_prep_fused_snap", fsn_f, fsn_r, 1e-3f);
    } else {
        printf("SKIP kv_sconv_prep_fused_V/snap (wave64-only kernel, warpSize=%d)\n", kv_prop.warpSize);
    }

    CHECK_HIP(hipFree(dkv));
    CHECK_HIP(hipFree(dwk));
    CHECK_HIP(hipFree(dwv));
    CHECK_HIP(hipFree(dsk_f));
    CHECK_HIP(hipFree(dsv_f));
    CHECK_HIP(hipFree(dsk_r));
    CHECK_HIP(hipFree(dsv_r));
    CHECK_HIP(hipFree(dk_tmp));
    CHECK_HIP(hipFree(dv_tmp));
    CHECK_HIP(hipFree(dok_r));
    CHECK_HIP(hipFree(dov_r));
    CHECK_HIP(hipFree(dkc_f));
    CHECK_HIP(hipFree(dvc_f));
    CHECK_HIP(hipFree(dkc_r));
    CHECK_HIP(hipFree(dvc_r));
    CHECK_HIP(hipFree(dsnap_k_f));
    CHECK_HIP(hipFree(dsnap_v_f));
    CHECK_HIP(hipFree(dsnap_k_r));
    CHECK_HIP(hipFree(dsnap_v_r));
}

static void test_rollback_conv_states_batch() {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const int num_slots = 6, B = 4, kv_dim = 256, D = 512, max_steps = 8;
    std::vector<int32_t> slot_ids = {5, 1, 3, 0};
    std::vector<int32_t> acc_lens = {1, 3, 6, 2};

    std::vector<__hip_bfloat16> hk_st(num_slots * 3 * kv_dim, h_f2bf(0.0f));
    std::vector<__hip_bfloat16> hv_st(num_slots * 3 * kv_dim, h_f2bf(0.0f));
    std::vector<__hip_bfloat16> ha_st(num_slots * 3 * D, h_f2bf(0.0f));
    std::vector<__hip_bfloat16> hm_st(num_slots * 3 * D, h_f2bf(0.0f));
    std::vector<__hip_bfloat16> hk_sn(num_slots * max_steps * 3 * kv_dim);
    std::vector<__hip_bfloat16> hv_sn(num_slots * max_steps * 3 * kv_dim);
    std::vector<__hip_bfloat16> ha_sn(num_slots * max_steps * 3 * D);
    std::vector<__hip_bfloat16> hm_sn(num_slots * max_steps * 3 * D);
    for (auto& v : hk_sn) v = h_f2bf(dist(rng));
    for (auto& v : hv_sn) v = h_f2bf(dist(rng));
    for (auto& v : ha_sn) v = h_f2bf(dist(rng));
    for (auto& v : hm_sn) v = h_f2bf(dist(rng));

    __hip_bfloat16 *dk_st, *dv_st, *da_st, *dm_st, *dk_sn, *dv_sn, *da_sn, *dm_sn;
    int32_t *d_acc, *d_slots;
    CHECK_HIP(hipMalloc(&dk_st, hk_st.size() * 2));
    CHECK_HIP(hipMalloc(&dv_st, hv_st.size() * 2));
    CHECK_HIP(hipMalloc(&da_st, ha_st.size() * 2));
    CHECK_HIP(hipMalloc(&dm_st, hm_st.size() * 2));
    CHECK_HIP(hipMalloc(&dk_sn, hk_sn.size() * 2));
    CHECK_HIP(hipMalloc(&dv_sn, hv_sn.size() * 2));
    CHECK_HIP(hipMalloc(&da_sn, ha_sn.size() * 2));
    CHECK_HIP(hipMalloc(&dm_sn, hm_sn.size() * 2));
    CHECK_HIP(hipMalloc(&d_acc, B * 4));
    CHECK_HIP(hipMalloc(&d_slots, B * 4));

    CHECK_HIP(hipMemset(dk_st, 0, hk_st.size() * 2));
    CHECK_HIP(hipMemset(dv_st, 0, hv_st.size() * 2));
    CHECK_HIP(hipMemset(da_st, 0, ha_st.size() * 2));
    CHECK_HIP(hipMemset(dm_st, 0, hm_st.size() * 2));
    CHECK_HIP(hipMemcpy(dk_sn, hk_sn.data(), hk_sn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dv_sn, hv_sn.data(), hv_sn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(da_sn, ha_sn.data(), ha_sn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dm_sn, hm_sn.data(), hm_sn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_acc, acc_lens.data(), B * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_slots, slot_ids.data(), B * 4, hipMemcpyHostToDevice));

    ink::launch_rollback_conv_states_batch(dk_st, dk_sn, dv_st, dv_sn, da_st, da_sn, dm_st, dm_sn,
                                           d_acc, d_slots, B, kv_dim, D, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    CHECK_HIP(hipMemcpy(hk_st.data(), dk_st, hk_st.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hm_st.data(), dm_st, hm_st.size() * 2, hipMemcpyDeviceToHost));

    bool ok = true;
    for (int b = 0; b < B; ++b) {
        int s = slot_ids[b];
        int step = acc_lens[b] - 1;
        for (int i = 0; i < 3 * kv_dim; ++i) {
            if (h_bf2f(hk_st[s * 3 * kv_dim + i]) != h_bf2f(hk_sn[(s * max_steps + step) * 3 * kv_dim + i])) ok = false;
        }
        for (int i = 0; i < 3 * D; ++i) {
            if (h_bf2f(hm_st[s * 3 * D + i]) != h_bf2f(hm_sn[(s * max_steps + step) * 3 * D + i])) ok = false;
        }
    }
    check_true("rollback_conv_states_batch", ok);

    CHECK_HIP(hipFree(dk_st));
    CHECK_HIP(hipFree(dv_st));
    CHECK_HIP(hipFree(da_st));
    CHECK_HIP(hipFree(dm_st));
    CHECK_HIP(hipFree(dk_sn));
    CHECK_HIP(hipFree(dv_sn));
    CHECK_HIP(hipFree(da_sn));
    CHECK_HIP(hipFree(dm_sn));
    CHECK_HIP(hipFree(d_acc));
    CHECK_HIP(hipFree(d_slots));
}

static void test_dflash2_singlepass_topk16_and_indexed() {
    std::mt19937 rng(708);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int M = 16, V = 4096;
    std::vector<float> hlogits(M * V);
    for (auto& v : hlogits) v = dist(rng);
    for (int m = 0; m < M; ++m) {
        int base = 256 + m * 31;
        for (int k = 0; k < 20; ++k) {
            hlogits[m * V + base + k] = 10.0f + (float)(20 - k) * 0.5f;
        }
    }

    float *dlogits, *dtopv;
    int32_t* dtopi;
    CHECK_HIP(hipMalloc(&dlogits, hlogits.size() * 4));
    CHECK_HIP(hipMalloc(&dtopv, M * 16 * 4));
    CHECK_HIP(hipMalloc(&dtopi, M * 16 * 4));
    CHECK_HIP(hipMemcpy(dlogits, hlogits.data(), hlogits.size() * 4, hipMemcpyHostToDevice));
    ink::launch_dflash2_topk16(dlogits, dtopv, dtopi, nullptr, M, V, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> htopi(M * 16);
    std::vector<float> htopv(M * 16);
    CHECK_HIP(hipMemcpy(htopi.data(), dtopi, htopi.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(htopv.data(), dtopv, htopv.size() * 4, hipMemcpyDeviceToHost));

    bool ok_topk = true;
    for (int m = 0; m < M; ++m) {
        int base = 256 + m * 31;
        for (int k = 0; k < 16; ++k) {
            if (htopi[m * 16 + k] != base + k) ok_topk = false;
            float exp_v = 10.0f + (float)(20 - k) * 0.5f;
            if (std::fabs(htopv[m * 16 + k] - exp_v) > 1e-4f) ok_topk = false;
        }
    }
    check_true("dflash2_topk16_singlepass_cluster", ok_topk);

    const int V_ovf = 65536;
    std::vector<float> hovf(V_ovf, -10.0f);
    for (int blk = 0; blk < V_ovf; blk += 1024) {
        for (int j = 0; j < 16; ++j) hovf[blk + j] = 5.0f + (float)(blk + j) * 1e-4f;
    }
    for (int k = 0; k < 16; ++k) hovf[V_ovf - 1024 + k] = 50.0f - (float)k;
    float* dlogits_ovf;
    CHECK_HIP(hipMalloc(&dlogits_ovf, V_ovf * 4));
    CHECK_HIP(hipMemcpy(dlogits_ovf, hovf.data(), V_ovf * 4, hipMemcpyHostToDevice));
    ink::launch_dflash2_topk16(dlogits_ovf, dtopv, dtopi, nullptr, 1, V_ovf, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> hovf_i(16);
    std::vector<float> hovf_v(16);
    CHECK_HIP(hipMemcpy(hovf_i.data(), dtopi, 16 * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hovf_v.data(), dtopv, 16 * 4, hipMemcpyDeviceToHost));
    bool ok_ovf = true;
    for (int k = 0; k < 16; ++k) {
        if (hovf_i[k] != V_ovf - 1024 + k) ok_ovf = false;
        if (std::fabs(hovf_v[k] - (50.0f - (float)k)) > 1e-4f) ok_ovf = false;
    }
    check_true("dflash2_topk16_singlepass_overflow", ok_ovf);
    CHECK_HIP(hipFree(dlogits_ovf));

    const int V_tie = 1024;
    std::vector<float> htie(V_tie, 1.0f);
    float* dlogits_tie;
    CHECK_HIP(hipMalloc(&dlogits_tie, V_tie * 4));
    CHECK_HIP(hipMemcpy(dlogits_tie, htie.data(), V_tie * 4, hipMemcpyHostToDevice));
    ink::launch_dflash2_topk16(dlogits_tie, dtopv, dtopi, nullptr, 1, V_tie, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> htie_i(16);
    CHECK_HIP(hipMemcpy(htie_i.data(), dtopi, 16 * 4, hipMemcpyDeviceToHost));
    bool ok_tie = true;
    for (int k = 0; k < 16; ++k) {
        if (htie_i[k] != k) ok_tie = false;
    }
    check_true("dflash2_topk16_singlepass_all_ties", ok_tie);
    CHECK_HIP(hipFree(dlogits_tie));

    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(dtopv));
    CHECK_HIP(hipFree(dtopi));

    const int T = 4, D = 128, max_aux_rows = 16, aux_stride = max_aux_rows * D;
    std::vector<__hip_bfloat16> haux(4 * aux_stride);
    for (auto& v : haux) v = h_f2bf(dist(rng));
    std::vector<int32_t> hidx = {7, 2, 11, 0};
    __hip_bfloat16 *daux, *dcat;
    int32_t* didx;
    CHECK_HIP(hipMalloc(&daux, haux.size() * 2));
    CHECK_HIP(hipMalloc(&dcat, T * 4 * D * 2));
    CHECK_HIP(hipMalloc(&didx, T * 4));
    CHECK_HIP(hipMemcpy(daux, haux.data(), haux.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(didx, hidx.data(), T * 4, hipMemcpyHostToDevice));

    ink::launch_dflash2_concat_taps_indexed(daux, aux_stride, didx, dcat, T, D, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<__hip_bfloat16> hcat(T * 4 * D);
    CHECK_HIP(hipMemcpy(hcat.data(), dcat, hcat.size() * 2, hipMemcpyDeviceToHost));
    bool ok_cat = true;
    for (int t = 0; t < T; ++t) {
        for (int tap = 0; tap < 4; ++tap) {
            for (int d = 0; d < D; ++d) {
                if (h_bf2f(hcat[t * 4 * D + tap * D + d]) != h_bf2f(haux[tap * aux_stride + hidx[t] * D + d])) ok_cat = false;
            }
        }
    }
    check_true("dflash2_concat_taps_indexed", ok_cat);
    CHECK_HIP(hipFree(daux));
    CHECK_HIP(hipFree(dcat));
    CHECK_HIP(hipFree(didx));

    const int kv_heads = 2, head_dim = 64, kv_cap = 16, n_slots = 4;
    std::vector<__hip_bfloat16> hK(T * kv_heads * head_dim), hV(T * kv_heads * head_dim), hkn(head_dim, h_f2bf(1.0f));
    for (auto& v : hK) v = h_f2bf(dist(rng));
    for (auto& v : hV) v = h_f2bf(dist(rng));
    std::vector<int32_t> hslots = {3, 0, 2, 1}, hpos = {4, 7, 1, 9};

    __hip_bfloat16 *dK, *dV, *dkn, *dkpool, *dvpool;
    int32_t *dslots, *dpos;
    CHECK_HIP(hipMalloc(&dK, hK.size() * 2));
    CHECK_HIP(hipMalloc(&dV, hV.size() * 2));
    CHECK_HIP(hipMalloc(&dkn, hkn.size() * 2));
    CHECK_HIP(hipMalloc(&dkpool, n_slots * kv_cap * kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dvpool, n_slots * kv_cap * kv_heads * head_dim * 2));
    CHECK_HIP(hipMalloc(&dslots, T * 4));
    CHECK_HIP(hipMalloc(&dpos, T * 4));
    CHECK_HIP(hipMemcpy(dK, hK.data(), hK.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dV, hV.data(), hV.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dkn, hkn.data(), hkn.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dslots, hslots.data(), T * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dpos, hpos.data(), T * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(dkpool, 0, n_slots * kv_cap * kv_heads * head_dim * 2));
    CHECK_HIP(hipMemset(dvpool, 0, n_slots * kv_cap * kv_heads * head_dim * 2));

    ink::launch_dflash2_k_norm_rope_indexed(dK, dkn, dpos, T, kv_heads, head_dim, 10000.0f, 1e-6f, nullptr);
    ink::launch_dflash2_write_ctx_kv_indexed(dK, dV, dkpool, dvpool, dslots, dpos, T, kv_cap, kv_heads, head_dim, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<__hip_bfloat16> hK_after(hK.size()), hkpool(n_slots * kv_cap * kv_heads * head_dim), hvpool(n_slots * kv_cap * kv_heads * head_dim);
    CHECK_HIP(hipMemcpy(hK_after.data(), dK, hK_after.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hkpool.data(), dkpool, hkpool.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hvpool.data(), dvpool, hvpool.size() * 2, hipMemcpyDeviceToHost));

    bool ok_idx_kv = true;
    for (int t = 0; t < T; ++t) {
        size_t dst_off = ((size_t)hslots[t] * kv_cap + hpos[t]) * kv_heads * head_dim;
        for (int i = 0; i < kv_heads * head_dim; ++i) {
            if (h_bf2f(hkpool[dst_off + i]) != h_bf2f(hK_after[t * kv_heads * head_dim + i])) ok_idx_kv = false;
            if (h_bf2f(hvpool[dst_off + i]) != h_bf2f(hV[t * kv_heads * head_dim + i])) ok_idx_kv = false;
        }
    }
    check_true("dflash2_k_norm_rope_and_write_ctx_kv_indexed", ok_idx_kv);

    CHECK_HIP(hipFree(dK));
    CHECK_HIP(hipFree(dV));
    CHECK_HIP(hipFree(dkn));
    CHECK_HIP(hipFree(dkpool));
    CHECK_HIP(hipFree(dvpool));
    CHECK_HIP(hipFree(dslots));
    CHECK_HIP(hipFree(dpos));
}

static void test_moe_fp8_mfma_and_reduce(bool is_gfx950) {
    std::mt19937 rng(901);
    std::uniform_real_distribution<float> fdist(-0.4f, 0.4f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::uniform_int_distribution<int> scdist(52, 64);
    std::uniform_int_distribution<int> e8dist(125, 128);

    const int T = 16, D = 256, inter = 128, E = 4, K = 2;
    const int TK = T * K;
    const int m_tile = 64;
    const int max_tiles = (TK + m_tile - 1) / m_tile + E;
    const float gate_cap = 4.0f, up_cap = 25.0f;

    std::vector<__hip_bfloat16> hx(T * D);
    for (auto& v : hx) v = h_f2bf(fdist(rng));
    std::vector<int32_t> topk_ids(TK);
    std::vector<float> topk_w(TK);
    for (int t = 0; t < T; ++t) {
        topk_ids[t * K + 0] = t % E;
        topk_ids[t * K + 1] = (t + 1) % E;
        topk_w[t * K + 0] = 0.6f;
        topk_w[t * K + 1] = 0.4f;
    }

    std::vector<uint8_t> w13_u8(E * 2 * inter * (D / 2));
    std::vector<uint8_t> w13_sc(E * 2 * inter * (D / 16));
    std::vector<float> w13_amax = {1.1f, 0.9f, 1.3f, 1.0f};
    float w13_denom = 6.0f;
    std::vector<uint8_t> w2_u8(E * D * (inter / 2));
    std::vector<uint8_t> w2_sc(E * D * (inter / 16));
    std::vector<float> w2_amax = {0.9f, 1.2f, 0.8f, 1.0f};
    float w2_denom = 6.0f;
    for (auto& b : w13_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w13_sc) b = (uint8_t)scdist(rng);
    for (auto& b : w2_u8) b = (uint8_t)u8dist(rng);
    for (auto& b : w2_sc) b = (uint8_t)scdist(rng);

    std::vector<uint8_t> mx_w13(E * 2 * inter * D);
    std::vector<uint8_t> mx_s13(E * 2 * inter * (D / 32));
    std::vector<uint8_t> mx_w2(E * D * inter);
    std::vector<uint8_t> mx_s2(E * D * (inter / 32));
    for (auto& b : mx_w13) b = (uint8_t)((u8dist(rng) & 0x3F) | ((u8dist(rng) & 1) << 7));
    for (auto& b : mx_s13) b = (uint8_t)e8dist(rng);
    for (auto& b : mx_w2) b = (uint8_t)((u8dist(rng) & 0x3F) | ((u8dist(rng) & 1) << 7));
    for (auto& b : mx_s2) b = (uint8_t)e8dist(rng);

    __hip_bfloat16 *dx, *dout_ref, *dout_got, *d_act_bf16, *d_y_exp_bf16, *d_x_perm;
    int32_t *d_ids, *d_tok_idx, *d_inv_idx, *d_tile_e, *d_tile_off, *d_tile_len, *d_num_tiles;
    float *d_w, *d_g_perm, *d_act_f32, *d_y_f32, *d_a13, *d_d13, *d_a2, *d_d2;
    uint8_t *d_w13, *d_s13, *d_w2, *d_s2, *dm13, *dms13, *dm2, *dms2;
    uint8_t *d_x_fp8, *d_x_sc, *d_act_fp8, *d_act_sc;

    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dout_ref, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dout_got, hx.size() * 2));
    CHECK_HIP(hipMalloc(&d_act_bf16, TK * inter * 2));
    CHECK_HIP(hipMalloc(&d_y_exp_bf16, TK * D * 2));
    CHECK_HIP(hipMalloc(&d_x_perm, TK * D * 2));
    CHECK_HIP(hipMalloc(&d_ids, TK * 4));
    CHECK_HIP(hipMalloc(&d_tok_idx, TK * 4));
    CHECK_HIP(hipMalloc(&d_inv_idx, TK * 4));
    CHECK_HIP(hipMalloc(&d_tile_e, max_tiles * 4));
    CHECK_HIP(hipMalloc(&d_tile_off, max_tiles * 4));
    CHECK_HIP(hipMalloc(&d_tile_len, max_tiles * 4));
    CHECK_HIP(hipMalloc(&d_num_tiles, 4));
    CHECK_HIP(hipMalloc(&d_w, TK * 4));
    CHECK_HIP(hipMalloc(&d_g_perm, TK * 4));
    CHECK_HIP(hipMalloc(&d_act_f32, TK * inter * 4));
    CHECK_HIP(hipMalloc(&d_y_f32, T * D * 4));
    CHECK_HIP(hipMalloc(&d_a13, E * 4));
    CHECK_HIP(hipMalloc(&d_d13, 4));
    CHECK_HIP(hipMalloc(&d_a2, E * 4));
    CHECK_HIP(hipMalloc(&d_d2, 4));
    CHECK_HIP(hipMalloc(&d_w13, w13_u8.size()));
    CHECK_HIP(hipMalloc(&d_s13, w13_sc.size()));
    CHECK_HIP(hipMalloc(&d_w2, w2_u8.size()));
    CHECK_HIP(hipMalloc(&d_s2, w2_sc.size()));
    CHECK_HIP(hipMalloc(&dm13, mx_w13.size()));
    CHECK_HIP(hipMalloc(&dms13, mx_s13.size()));
    CHECK_HIP(hipMalloc(&dm2, mx_w2.size()));
    CHECK_HIP(hipMalloc(&dms2, mx_s2.size()));
    CHECK_HIP(hipMalloc(&d_x_fp8, TK * D));
    CHECK_HIP(hipMalloc(&d_x_sc, TK * (D / 128)));
    CHECK_HIP(hipMalloc(&d_act_fp8, TK * inter));
    CHECK_HIP(hipMalloc(&d_act_sc, TK * (inter / 128)));

    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ids, topk_ids.data(), TK * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w, topk_w.data(), TK * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w13, w13_u8.data(), w13_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s13, w13_sc.data(), w13_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a13, w13_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d13, &w13_denom, 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2, w2_u8.data(), w2_u8.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_s2, w2_sc.data(), w2_sc.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a2, w2_amax.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_d2, &w2_denom, 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dm13, mx_w13.data(), mx_w13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms13, mx_s13.data(), mx_s13.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dm2, mx_w2.data(), mx_w2.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dms2, mx_s2.data(), mx_s2.size(), hipMemcpyHostToDevice));

    std::vector<__hip_bfloat16> href_bf(T * D), hgot_bf(T * D);
    if (is_gfx950) {
        ink::launch_moe_nvfp4(dx, d_ids, d_w, d_w13, d_s13, d_a13, d_d13,
                              d_w2, d_s2, d_a2, d_d2, d_act_f32, dout_ref,
                              T, D, inter, K, gate_cap, up_cap, nullptr);
        ink::launch_moe_build_tiles_gpu(d_ids, d_w, d_tok_idx, d_g_perm,
                                        d_tile_e, d_tile_off, d_tile_len, d_num_tiles,
                                        T, K, E, m_tile, nullptr, d_inv_idx);
        ink::launch_gather_bf16_to_fp8_128(dx, d_tok_idx, d_x_fp8, d_x_sc, TK, D, nullptr);
        ink::launch_moe_nvfp4_grouped_fp8_mfma(
            d_x_fp8, d_x_sc, d_g_perm,
            d_tile_e, d_tile_off, d_tile_len, d_num_tiles, max_tiles,
            d_w13, d_s13, d_a13, d_d13,
            d_w2, d_s2, d_a2, d_d2,
            d_act_bf16, d_act_fp8, d_act_sc, d_y_exp_bf16,
            TK, D, inter, gate_cap, up_cap, nullptr);
        ink::launch_moe_reduce_topk_bf16(d_y_exp_bf16, d_inv_idx, dout_got, T, D, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        CHECK_HIP(hipMemcpy(href_bf.data(), dout_ref, href_bf.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hgot_bf.data(), dout_got, hgot_bf.size() * 2, hipMemcpyDeviceToHost));
        double num_nv = 0.0, den_nv = 0.0;
        for (int i = 0; i < T * D; ++i) {
            double r = h_bf2f(href_bf[i]);
            double g = h_bf2f(hgot_bf[i]);
            num_nv += (r - g) * (r - g);
            den_nv += r * r;
        }
        double rel_nv = std::sqrt(num_nv / std::max(den_nv, 1e-12));
        check_true("moe_nvfp4_grouped_fp8_mfma_rel_err", rel_nv < 0.08);
    }

    ink::launch_moe_mxfp8(dx, d_ids, d_w, dm13, dms13, dm2, dms2, d_act_f32, dout_ref,
                          T, D, inter, K, gate_cap, up_cap, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(href_bf.data(), dout_ref, href_bf.size() * 2, hipMemcpyDeviceToHost));
    if (is_gfx950) {
        ink::launch_moe_mxfp8_grouped_fp8_mfma(
            d_x_fp8, d_x_sc, d_g_perm,
            d_tile_e, d_tile_off, d_tile_len, d_num_tiles, max_tiles,
            dm13, dms13, dm2, dms2,
            d_act_bf16, d_act_fp8, d_act_sc, d_y_exp_bf16,
            TK, D, inter, gate_cap, up_cap, nullptr);
        ink::launch_moe_reduce_topk_bf16(d_y_exp_bf16, d_inv_idx, dout_got, T, D, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        CHECK_HIP(hipMemcpy(hgot_bf.data(), dout_got, hgot_bf.size() * 2, hipMemcpyDeviceToHost));
        double num_mx = 0.0, den_mx = 0.0;
        for (int i = 0; i < T * D; ++i) {
            double r = h_bf2f(href_bf[i]);
            double g = h_bf2f(hgot_bf[i]);
            num_mx += (r - g) * (r - g);
            den_mx += r * r;
        }
        double rel_mx = std::sqrt(num_mx / std::max(den_mx, 1e-12));
        check_true("moe_mxfp8_grouped_fp8_mfma_rel_err", rel_mx < 0.08);
    }

    const int m_tile16 = 16;
    const int max_tiles16 = (TK + m_tile16 - 1) / m_tile16 + E;
    int32_t *d_te16, *d_to16, *d_tl16;
    CHECK_HIP(hipMalloc(&d_te16, max_tiles16 * 4));
    CHECK_HIP(hipMalloc(&d_to16, max_tiles16 * 4));
    CHECK_HIP(hipMalloc(&d_tl16, max_tiles16 * 4));
    ink::launch_moe_build_tiles_gpu(d_ids, d_w, d_tok_idx, d_g_perm,
                                    d_te16, d_to16, d_tl16, d_num_tiles,
                                    T, K, E, m_tile16, nullptr);
    ink::launch_gather_bf16(dx, d_tok_idx, d_x_perm, TK, D, nullptr);
    CHECK_HIP(hipMemset(d_y_f32, 0, T * D * 4));
    ink::launch_moe_mxfp8_grouped_smallm(
        d_x_perm, d_tok_idx, d_g_perm,
        d_te16, d_to16, d_tl16, d_num_tiles, max_tiles16,
        dm13, dms13, dm2, dms2,
        d_act_bf16, d_y_f32,
        D, inter, gate_cap, up_cap, nullptr);
    ink::launch_fp32_to_bf16(d_y_f32, dout_got, T * D, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    CHECK_HIP(hipMemcpy(hgot_bf.data(), dout_got, hgot_bf.size() * 2, hipMemcpyDeviceToHost));
    std::vector<float> ref_sm(T * D), got_sm(T * D);
    for (int i = 0; i < T * D; ++i) {
        ref_sm[i] = h_bf2f(href_bf[i]);
        got_sm[i] = h_bf2f(hgot_bf[i]);
    }
    check_close("moe_mxfp8_grouped_smallm_mfma16", got_sm, ref_sm, 2e-1f);

    CHECK_HIP(hipFree(d_te16));
    CHECK_HIP(hipFree(d_to16));
    CHECK_HIP(hipFree(d_tl16));
    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dout_ref));
    CHECK_HIP(hipFree(dout_got));
    CHECK_HIP(hipFree(d_act_bf16));
    CHECK_HIP(hipFree(d_y_exp_bf16));
    CHECK_HIP(hipFree(d_x_perm));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_tok_idx));
    CHECK_HIP(hipFree(d_inv_idx));
    CHECK_HIP(hipFree(d_tile_e));
    CHECK_HIP(hipFree(d_tile_off));
    CHECK_HIP(hipFree(d_tile_len));
    CHECK_HIP(hipFree(d_num_tiles));
    CHECK_HIP(hipFree(d_w));
    CHECK_HIP(hipFree(d_g_perm));
    CHECK_HIP(hipFree(d_act_f32));
    CHECK_HIP(hipFree(d_y_f32));
    CHECK_HIP(hipFree(d_a13));
    CHECK_HIP(hipFree(d_d13));
    CHECK_HIP(hipFree(d_a2));
    CHECK_HIP(hipFree(d_d2));
    CHECK_HIP(hipFree(d_w13));
    CHECK_HIP(hipFree(d_s13));
    CHECK_HIP(hipFree(d_w2));
    CHECK_HIP(hipFree(d_s2));
    CHECK_HIP(hipFree(dm13));
    CHECK_HIP(hipFree(dms13));
    CHECK_HIP(hipFree(dm2));
    CHECK_HIP(hipFree(dms2));
    CHECK_HIP(hipFree(d_x_fp8));
    CHECK_HIP(hipFree(d_x_sc));
    CHECK_HIP(hipFree(d_act_fp8));
    CHECK_HIP(hipFree(d_act_sc));
}

static void test_nvfp4_gemv_dual() {
    std::mt19937 rng(902);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::uniform_int_distribution<int> scdist(48, 68);

    const int M = 4, K = 512, N1 = 192, N2 = 128;
    std::vector<__hip_bfloat16> hx(M * K);
    for (auto& v : hx) v = h_f2bf(fdist(rng));
    std::vector<uint8_t> w1(N1 * (K / 2)), s1(N1 * (K / 16));
    std::vector<uint8_t> w2(N2 * (K / 2)), s2(N2 * (K / 16));
    for (auto& b : w1) b = (uint8_t)u8dist(rng);
    for (auto& b : s1) b = (uint8_t)scdist(rng);
    for (auto& b : w2) b = (uint8_t)u8dist(rng);
    for (auto& b : s2) b = (uint8_t)scdist(rng);

    __hip_bfloat16 *dx, *dy1_ref, *dy2_ref, *dy1_got, *dy2_got;
    uint8_t *dw1, *ds1, *dw2, *ds2;
    CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
    CHECK_HIP(hipMalloc(&dy1_ref, M * N1 * 2));
    CHECK_HIP(hipMalloc(&dy2_ref, M * N2 * 2));
    CHECK_HIP(hipMalloc(&dy1_got, M * N1 * 2));
    CHECK_HIP(hipMalloc(&dy2_got, M * N2 * 2));
    CHECK_HIP(hipMalloc(&dw1, w1.size()));
    CHECK_HIP(hipMalloc(&ds1, s1.size()));
    CHECK_HIP(hipMalloc(&dw2, w2.size()));
    CHECK_HIP(hipMalloc(&ds2, s2.size()));

    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw1, w1.data(), w1.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds1, s1.data(), s1.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw2, w2.data(), w2.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ds2, s2.data(), s2.size(), hipMemcpyHostToDevice));

    ink::launch_nvfp4_gemv(dx, dw1, ds1, dy1_ref, M, N1, K, nullptr);
    ink::launch_nvfp4_gemv(dx, dw2, ds2, dy2_ref, M, N2, K, nullptr);
    ink::launch_nvfp4_gemv_dual(dx, dw1, ds1, dy1_got, N1, dw2, ds2, dy2_got, N2, M, K, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<__hip_bfloat16> hy1r(M * N1), hy1g(M * N1), hy2r(M * N2), hy2g(M * N2);
    CHECK_HIP(hipMemcpy(hy1r.data(), dy1_ref, hy1r.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy1g.data(), dy1_got, hy1g.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy2r.data(), dy2_ref, hy2r.size() * 2, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(hy2g.data(), dy2_got, hy2g.size() * 2, hipMemcpyDeviceToHost));

    std::vector<float> f1r(M * N1), f1g(M * N1), f2r(M * N2), f2g(M * N2);
    for (int i = 0; i < M * N1; ++i) { f1r[i] = h_bf2f(hy1r[i]); f1g[i] = h_bf2f(hy1g[i]); }
    for (int i = 0; i < M * N2; ++i) { f2r[i] = h_bf2f(hy2r[i]); f2g[i] = h_bf2f(hy2g[i]); }
    check_close("nvfp4_gemv_dual_y1", f1g, f1r, 1e-2f);
    check_close("nvfp4_gemv_dual_y2", f2g, f2r, 1e-2f);

    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dy1_ref));
    CHECK_HIP(hipFree(dy2_ref));
    CHECK_HIP(hipFree(dy1_got));
    CHECK_HIP(hipFree(dy2_got));
    CHECK_HIP(hipFree(dw1));
    CHECK_HIP(hipFree(ds1));
    CHECK_HIP(hipFree(dw2));
    CHECK_HIP(hipFree(ds2));
}

static void test_dflash2_topk16_part_merge_large_v() {
    std::mt19937 rng(903);
    std::uniform_real_distribution<float> fdist(-5.0f, 5.0f);
    const int M = 4, V = 65536;
    std::vector<float> hlogits(M * V);
    for (int m = 0; m < M; ++m) {
        for (int v = 0; v < V; ++v) hlogits[m * V + v] = fdist(rng);
        for (int k = 0; k < 16; ++k) {
            int pos = (m * 9973 + k * 3571 + 17) % V;
            hlogits[m * V + pos] = 20.0f - (float)k * 0.5f;
        }
    }

    float* dlogits;
    int32_t* d_ids;
    float* d_vals;
    CHECK_HIP(hipMalloc(&dlogits, hlogits.size() * 4));
    CHECK_HIP(hipMalloc(&d_ids, M * 16 * 4));
    CHECK_HIP(hipMalloc(&d_vals, M * 16 * 4));
    CHECK_HIP(hipMemcpy(dlogits, hlogits.data(), hlogits.size() * 4, hipMemcpyHostToDevice));

    ink::launch_dflash2_topk16(dlogits, d_vals, d_ids, nullptr, M, V, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    std::vector<int32_t> got_ids(M * 16);
    std::vector<float> got_vals(M * 16);
    CHECK_HIP(hipMemcpy(got_ids.data(), d_ids, got_ids.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(got_vals.data(), d_vals, got_vals.size() * 4, hipMemcpyDeviceToHost));

    bool ok = true;
    for (int m = 0; m < M; ++m) {
        std::vector<std::pair<float, int>> pairs(V);
        for (int v = 0; v < V; ++v) pairs[v] = {hlogits[m * V + v], v};
        std::partial_sort(pairs.begin(), pairs.begin() + 16, pairs.end(),
                          [](const auto& a, const auto& b) {
                              return a.first != b.first ? a.first > b.first : a.second < b.second;
                          });
        for (int k = 0; k < 16; ++k) {
            if (got_ids[m * 16 + k] != pairs[k].second ||
                std::fabs(got_vals[m * 16 + k] - pairs[k].first) > 1e-4f) {
                ok = false;
            }
        }
    }
    check_true("dflash2_topk16_part_merge_large_v", ok);

    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(d_ids));
    CHECK_HIP(hipFree(d_vals));
}

static void test_wave4_fused_kernels() {
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    {
        const int N0 = 128, N1 = 64, N2 = 64, K = 256;
        std::vector<__hip_bfloat16> hx0(K), hx1(K), hx2(K);
        std::vector<__hip_bfloat16> hw0(N0 * K), hw1(N1 * K), hw2(N2 * K);
        for (auto& v : hx0) v = h_f2bf(dist(rng));
        for (auto& v : hx1) v = h_f2bf(dist(rng));
        for (auto& v : hx2) v = h_f2bf(dist(rng));
        for (auto& v : hw0) v = h_f2bf(dist(rng));
        for (auto& v : hw1) v = h_f2bf(dist(rng));
        for (auto& v : hw2) v = h_f2bf(dist(rng));

        __hip_bfloat16 *dx0, *dx1, *dx2, *dw0, *dw1, *dw2;
        __hip_bfloat16 *dy0_a, *dy1_a, *dy2_a, *dy0_b, *dy1_b, *dy2_b;
        uint8_t *dw0_q, *dw0_s, *dw1_q, *dw1_s, *dw2_q, *dw2_s;
        CHECK_HIP(hipMalloc(&dx0, K * 2));
        CHECK_HIP(hipMalloc(&dx1, K * 2));
        CHECK_HIP(hipMalloc(&dx2, K * 2));
        CHECK_HIP(hipMalloc(&dw0, N0 * K * 2));
        CHECK_HIP(hipMalloc(&dw1, N1 * K * 2));
        CHECK_HIP(hipMalloc(&dw2, N2 * K * 2));
        CHECK_HIP(hipMalloc(&dy0_a, N0 * 2));
        CHECK_HIP(hipMalloc(&dy1_a, N1 * 2));
        CHECK_HIP(hipMalloc(&dy2_a, N2 * 2));
        CHECK_HIP(hipMalloc(&dy0_b, N0 * 2));
        CHECK_HIP(hipMalloc(&dy1_b, N1 * 2));
        CHECK_HIP(hipMalloc(&dy2_b, N2 * 2));
        CHECK_HIP(hipMalloc(&dw0_q, (size_t)N0 * (K >> 1)));
        CHECK_HIP(hipMalloc(&dw0_s, (size_t)N0 * (K >> 4)));
        CHECK_HIP(hipMalloc(&dw1_q, (size_t)N1 * (K >> 1)));
        CHECK_HIP(hipMalloc(&dw1_s, (size_t)N1 * (K >> 4)));
        CHECK_HIP(hipMalloc(&dw2_q, (size_t)N2 * (K >> 1)));
        CHECK_HIP(hipMalloc(&dw2_s, (size_t)N2 * (K >> 4)));
        CHECK_HIP(hipMemcpy(dx0, hx0.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dx1, hx1.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dx2, hx2.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw0, hw0.data(), N0 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw1, hw1.data(), N1 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw2, hw2.data(), N2 * K * 2, hipMemcpyHostToDevice));

        ink::launch_quantize_bf16_to_nvfp4(dw0, dw0_q, dw0_s, N0, K, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(dw1, dw1_q, dw1_s, N1, K, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(dw2, dw2_q, dw2_s, N2, K, nullptr);

        ink::launch_nvfp4_gemv(dx0, dw0_q, dw0_s, dy0_a, 1, N0, K, nullptr);
        ink::launch_nvfp4_gemv(dx1, dw1_q, dw1_s, dy1_a, 1, N1, K, nullptr);
        ink::launch_nvfp4_gemv(dx2, dw2_q, dw2_s, dy2_a, 1, N2, K, nullptr);
        ink::launch_nvfp4_gemv_triple(
            dx0, dw0_q, dw0_s, dy0_b, N0,
            dx1, dw1_q, dw1_s, dy1_b, N1,
            dx2, dw2_q, dw2_s, dy2_b, N2, 1, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        auto cmp_bf16 = [](const char* name, __hip_bfloat16* da, __hip_bfloat16* db, int n) {
            std::vector<__hip_bfloat16> ha(n), hb(n);
            CHECK_HIP(hipMemcpy(ha.data(), da, n * 2, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(hb.data(), db, n * 2, hipMemcpyDeviceToHost));
            std::vector<float> fa(n), fb(n);
            for (int i = 0; i < n; ++i) { fa[i] = h_bf2f(ha[i]); fb[i] = h_bf2f(hb[i]); }
            check_close(name, fb, fa, 1e-3f);
        };
        cmp_bf16("nvfp4_gemv_triple_y0", dy0_a, dy0_b, N0);
        cmp_bf16("nvfp4_gemv_triple_y1", dy1_a, dy1_b, N1);
        cmp_bf16("nvfp4_gemv_triple_y2", dy2_a, dy2_b, N2);

        std::vector<__hip_bfloat16> hcw(N0 * 4), hcs(3 * N0);
        for (auto& v : hcw) v = h_f2bf(dist(rng));
        for (auto& v : hcs) v = h_f2bf(dist(rng));
        __hip_bfloat16 *dcw, *dcs_a, *dcs_b, *dout_a, *dout_b;
        CHECK_HIP(hipMalloc(&dcw, hcw.size() * 2));
        CHECK_HIP(hipMalloc(&dcs_a, hcs.size() * 2));
        CHECK_HIP(hipMalloc(&dcs_b, hcs.size() * 2));
        CHECK_HIP(hipMalloc(&dout_a, N0 * 2));
        CHECK_HIP(hipMalloc(&dout_b, N0 * 2));
        CHECK_HIP(hipMemcpy(dcw, hcw.data(), hcw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dcs_a, hcs.data(), hcs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dcs_b, hcs.data(), hcs.size() * 2, hipMemcpyHostToDevice));

        ink::launch_sconv_static(dy0_a, dcw, dcs_a, dout_a, 1, N0, nullptr, nullptr);
        ink::launch_nvfp4_gemv(dx0, dw0_q, dw0_s, dout_b, 1, N0, K, nullptr, dcw, dcs_b);
        CHECK_HIP(hipDeviceSynchronize());
        cmp_bf16("nvfp4_gemv_fused_sconv_out", dout_a, dout_b, N0);
        cmp_bf16("nvfp4_gemv_fused_sconv_state", dcs_a, dcs_b, 3 * N0);

        CHECK_HIP(hipFree(dcw));
        CHECK_HIP(hipFree(dcs_a));
        CHECK_HIP(hipFree(dcs_b));
        CHECK_HIP(hipFree(dout_a));
        CHECK_HIP(hipFree(dout_b));
        CHECK_HIP(hipFree(dx0));
        CHECK_HIP(hipFree(dx1));
        CHECK_HIP(hipFree(dx2));
        CHECK_HIP(hipFree(dw0));
        CHECK_HIP(hipFree(dw1));
        CHECK_HIP(hipFree(dw2));
        CHECK_HIP(hipFree(dy0_a));
        CHECK_HIP(hipFree(dy1_a));
        CHECK_HIP(hipFree(dy2_a));
        CHECK_HIP(hipFree(dy0_b));
        CHECK_HIP(hipFree(dy1_b));
        CHECK_HIP(hipFree(dy2_b));
        CHECK_HIP(hipFree(dw0_q));
        CHECK_HIP(hipFree(dw0_s));
        CHECK_HIP(hipFree(dw1_q));
        CHECK_HIP(hipFree(dw1_s));
        CHECK_HIP(hipFree(dw2_q));
        CHECK_HIP(hipFree(dw2_s));
    }

    {
        const int B = 4, L = 5, D = 256, T = B * L;
        std::vector<__hip_bfloat16> hx(T * D), hw(D * 4), hcs(B * 3 * D), hadd_a(T * D), hadd_b(T * D);
        std::vector<int32_t> hslots = {0, 1, 2, 3};
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hw) v = h_f2bf(dist(rng));
        for (auto& v : hcs) v = h_f2bf(dist(rng));
        for (auto& v : hadd_a) v = h_f2bf(dist(rng));
        for (auto& v : hadd_b) v = h_f2bf(dist(rng));

        __hip_bfloat16 *dx, *dw, *dcs_a, *dcs_b, *da, *db, *dout_a, *dout_b;
        int32_t* dslots;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
        CHECK_HIP(hipMalloc(&dcs_a, hcs.size() * 2));
        CHECK_HIP(hipMalloc(&dcs_b, hcs.size() * 2));
        CHECK_HIP(hipMalloc(&da, hadd_a.size() * 2));
        CHECK_HIP(hipMalloc(&db, hadd_b.size() * 2));
        CHECK_HIP(hipMalloc(&dout_a, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dout_b, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dslots, B * 4));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dcs_a, hcs.data(), hcs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dcs_b, hcs.data(), hcs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(da, hadd_a.data(), hadd_a.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(db, hadd_b.data(), hadd_b.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dslots, hslots.data(), B * 4, hipMemcpyHostToDevice));

        ink::launch_sconv_static_batch_verify(dx, dw, dcs_a, nullptr, dslots, dout_a, B, L, D, nullptr);
        ink::launch_add_bf16(dout_a, da, dout_a, T * D, nullptr);
        ink::launch_add_bf16(dout_a, db, dout_a, T * D, nullptr);
        ink::launch_sconv_static_batch_verify(dx, dw, dcs_b, nullptr, dslots, dout_b, B, L, D, nullptr, da, db);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> hoa(T * D), hob(T * D);
        CHECK_HIP(hipMemcpy(hoa.data(), dout_a, hoa.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hob.data(), dout_b, hob.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> fa(T * D), fb(T * D);
        for (int i = 0; i < T * D; ++i) { fa[i] = h_bf2f(hoa[i]); fb[i] = h_bf2f(hob[i]); }
        check_close("sconv_batch_verify_fused_add", fb, fa, 2e-2f);

        CHECK_HIP(hipFree(dx));
        CHECK_HIP(hipFree(dw));
        CHECK_HIP(hipFree(dcs_a));
        CHECK_HIP(hipFree(dcs_b));
        CHECK_HIP(hipFree(da));
        CHECK_HIP(hipFree(db));
        CHECK_HIP(hipFree(dout_a));
        CHECK_HIP(hipFree(dout_b));
        CHECK_HIP(hipFree(dslots));
    }

    {
        const int T = 4, D = 256, G = 16;
        std::vector<__hip_bfloat16> hx(T * D), hbase(4 * D), hdyn(T * 4 * (D / G)), hres(T * D);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hbase) v = h_f2bf(dist(rng));
        for (auto& v : hdyn) v = h_f2bf(dist(rng));
        for (auto& v : hres) v = h_f2bf(dist(rng));

        __hip_bfloat16 *dx, *dbase, *ddyn, *dres, *dout_a, *dout_b;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dbase, hbase.size() * 2));
        CHECK_HIP(hipMalloc(&ddyn, hdyn.size() * 2));
        CHECK_HIP(hipMalloc(&dres, hres.size() * 2));
        CHECK_HIP(hipMalloc(&dout_a, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dout_b, hx.size() * 2));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dbase, hbase.data(), hbase.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddyn, hdyn.data(), hdyn.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dres, hres.data(), hres.size() * 2, hipMemcpyHostToDevice));

        ink::launch_dflash2_grouped_dyn_conv(dx, dbase + 2 * D, ddyn, dout_a, T, D, G, 1, nullptr);
        ink::launch_add_bf16(dout_a, dres, dout_a, T * D, nullptr);
        ink::launch_dflash2_grouped_dyn_conv(dx, dbase + 2 * D, ddyn, dout_b, T, D, G, 1, nullptr, dres);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> hoa(T * D), hob(T * D);
        CHECK_HIP(hipMemcpy(hoa.data(), dout_a, hoa.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hob.data(), dout_b, hob.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> fa(T * D), fb(T * D);
        for (int i = 0; i < T * D; ++i) { fa[i] = h_bf2f(hoa[i]); fb[i] = h_bf2f(hob[i]); }
        check_close("dflash2_dyn_conv_fused_add", fb, fa, 2e-2f);

        CHECK_HIP(hipFree(dx));
        CHECK_HIP(hipFree(dbase));
        CHECK_HIP(hipFree(ddyn));
        CHECK_HIP(hipFree(dres));
        CHECK_HIP(hipFree(dout_a));
        CHECK_HIP(hipFree(dout_b));
    }
}

static void test_qwen4_rocm_kernels_parity() {
    std::mt19937 rng(4040);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    std::uniform_int_distribution<int> scdist(48, 72);

    auto h_silu = [](float x) { return x / (1.0f + std::exp(-x)); };
    auto h_sig  = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto h_sp   = [](float x) { return (x > 20.0f) ? x : std::log1pf(std::exp(x)); };

    // 1. Gemma (1 + w) grouped RMSNorm
    {
        const int T = 4, hc = 4, D = 256, total_dim = hc * D;
        const float eps = 1e-6f;
        std::vector<__hip_bfloat16> hx(T * total_dim), hw(total_dim), ho(T * total_dim);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hw) v = h_f2bf(dist(rng));
        std::vector<float> ref(T * total_dim);
        for (int t = 0; t < T; ++t) {
            for (int g = 0; g < hc; ++g) {
                float ss = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float v = h_bf2f(hx[(t * hc + g) * D + d]);
                    ss += v * v;
                }
                float inv = 1.0f / std::sqrt(ss / D + eps);
                for (int d = 0; d < D; ++d) {
                    float v = h_bf2f(hx[(t * hc + g) * D + d]);
                    float w = 1.0f + h_bf2f(hw[g * D + d]);
                    ref[(t * hc + g) * D + d] = v * inv * w;
                }
            }
        }
        __hip_bfloat16 *dx, *dw, *dout;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dw, hw.size() * 2));
        CHECK_HIP(hipMalloc(&dout, ho.size() * 2));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
        ink::launch_qwen4_rmsnorm(dx, dw, dout, T, total_dim, D, eps, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got(ho.size());
        for (size_t i = 0; i < ho.size(); ++i) got[i] = h_bf2f(ho[i]);
        check_close("qwen4_rmsnorm_grouped_1plusw", got, ref, 2e-2f);
        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dout));
    }

    // 2. Hyper-Connections (repeat, silu_scale, mix, inject, mean)
    {
        const int T = 3, hc = 4, D = 128, hc_D = hc * D;
        std::vector<__hip_bfloat16> h_emb(T * D), h_up(T * hc_D), h_sub(T * D), h_inj(T * hc);
        for (auto& v : h_emb) v = h_f2bf(dist(rng));
        for (auto& v : h_up)  v = h_f2bf(dist(rng));
        for (auto& v : h_sub) v = h_f2bf(dist(rng));
        for (auto& v : h_inj) v = h_f2bf(dist(rng));

        std::vector<float> ref_mix(T * D, 0.0f), ref_inj(T * hc_D, 0.0f), ref_mean(T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int d = 0; d < D; ++d) {
                float acc = 0.0f;
                for (int s = 0; s < hc; ++s) {
                    float x = h_bf2f(h_emb[t * D + d]);
                    float u = h_bf2f(h_up[(t * hc + s) * D + d]);
                    acc += h_sig(u) * x;
                }
                ref_mix[t * D + d] = acc / (float)hc;
            }
            for (int s = 0; s < hc; ++s) {
                float w = 2.0f * h_sig(h_bf2f(h_inj[t * hc + s]) / (float)hc);
                for (int d = 0; d < D; ++d) {
                    ref_inj[(t * hc + s) * D + d] = h_bf2f(h_emb[t * D + d]) + w * h_bf2f(h_sub[t * D + d]);
                }
            }
            for (int d = 0; d < D; ++d) {
                float m = 0.0f;
                for (int s = 0; s < hc; ++s) m += ref_inj[(t * hc + s) * D + d];
                ref_mean[t * D + d] = m / (float)hc;
            }
        }

        __hip_bfloat16 *d_emb, *d_hyp, *d_up, *d_mix, *d_sub, *d_inj, *d_mean;
        CHECK_HIP(hipMalloc(&d_emb, h_emb.size() * 2));
        CHECK_HIP(hipMalloc(&d_hyp, T * hc_D * 2));
        CHECK_HIP(hipMalloc(&d_up, h_up.size() * 2));
        CHECK_HIP(hipMalloc(&d_mix, T * D * 2));
        CHECK_HIP(hipMalloc(&d_sub, h_sub.size() * 2));
        CHECK_HIP(hipMalloc(&d_inj, h_inj.size() * 2));
        CHECK_HIP(hipMalloc(&d_mean, T * D * 2));
        CHECK_HIP(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_up, h_up.data(), h_up.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sub, h_sub.data(), h_sub.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_repeat_hc(d_emb, d_hyp, T, hc, D, nullptr);
        ink::launch_qwen4_hc_mix(d_hyp, d_up, d_mix, T, hc, D, nullptr);
        ink::launch_qwen4_hc_inject(d_hyp, d_sub, d_inj, d_hyp, T, hc, D, nullptr);
        ink::launch_qwen4_hc_mean(d_hyp, d_mean, T, hc, D, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> hm(T * D), hi(T * hc_D), hmn(T * D);
        CHECK_HIP(hipMemcpy(hm.data(), d_mix, hm.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hi.data(), d_hyp, hi.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hmn.data(), d_mean, hmn.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> gm(hm.size()), gi(hi.size()), gmn(hmn.size());
        for (size_t i = 0; i < hm.size(); ++i) gm[i] = h_bf2f(hm[i]);
        for (size_t i = 0; i < hi.size(); ++i) gi[i] = h_bf2f(hi[i]);
        for (size_t i = 0; i < hmn.size(); ++i) gmn[i] = h_bf2f(hmn[i]);
        check_close("qwen4_hc_mix", gm, ref_mix, 2e-2f);
        check_close("qwen4_hc_inject", gi, ref_inj, 2e-2f);
        check_close("qwen4_hc_mean", gmn, ref_mean, 2e-2f);

        CHECK_HIP(hipFree(d_emb)); CHECK_HIP(hipFree(d_hyp)); CHECK_HIP(hipFree(d_up));
        CHECK_HIP(hipFree(d_mix)); CHECK_HIP(hipFree(d_sub)); CHECK_HIP(hipFree(d_inj));
        CHECK_HIP(hipFree(d_mean));
    }

    // 3. PLE FP8 n-gram lookup + PLE gate + dilated conv1d (k=4, d=3)
    {
        const int T = 4, eos = 999, num_shards = 4;
        const int64_t rows_per_shard = 64;
        const float w_scale = 0.25f;
        std::vector<int32_t> h_toks = {10, 20, eos, 30};
        std::vector<int64_t> h_hist = {eos, 5};
        std::vector<int64_t> h_mult = {1315423911LL, 2654435761LL, 97531LL};
        std::vector<int64_t> h_vs(16, 16);
        std::vector<int64_t> h_off(16);
        for (int h = 0; h < 16; ++h) h_off[h] = (int64_t)h * 16;

        std::vector<std::vector<uint8_t>> h_shards(num_shards, std::vector<uint8_t>(rows_per_shard * 128));
        std::vector<uint8_t*> d_shards(num_shards);
        for (int s = 0; s < num_shards; ++s) {
            for (auto& b : h_shards[s]) b = (uint8_t)scdist(rng);
            CHECK_HIP(hipMalloc(&d_shards[s], h_shards[s].size()));
            CHECK_HIP(hipMemcpy(d_shards[s], h_shards[s].data(), h_shards[s].size(), hipMemcpyHostToDevice));
        }

        std::vector<float> ref_ple(T * 2048);
        auto get_h = [&](int idx) -> int64_t { return idx < 2 ? h_hist[idx] : (int64_t)h_toks[idx - 2]; };
        for (int t = 0; t < T; ++t) {
            int ci = t + 2;
            int64_t s0 = get_h(ci), p1 = get_h(ci - 1), p2 = get_h(ci - 2);
            int64_t s1 = (p1 == eos) ? eos : p1;
            int64_t s2 = (p1 == eos || p2 == eos) ? eos : p2;
            for (int h = 0; h < 16; ++h) {
                int64_t mixed = (s0 * h_mult[0]) ^ (s1 * h_mult[1]);
                if (h >= 8) mixed ^= (s2 * h_mult[2]);
                int64_t r = mixed % h_vs[h];
                if (r < 0) r += h_vs[h];
                int64_t gr = r + h_off[h];
                int64_t sh = gr / rows_per_shard, lr = gr % rows_per_shard;
                for (int d = 0; d < 128; ++d) {
                    ref_ple[t * 2048 + h * 128 + d] = cpu_e4m3(h_shards[sh][lr * 128 + d]) * w_scale;
                }
            }
        }

        int32_t* d_toks;
        int64_t *d_hist, *d_mult, *d_vs, *d_off;
        uint8_t** d_sptr;
        __hip_bfloat16* d_ple_out;
        CHECK_HIP(hipMalloc(&d_toks, T * 4));
        CHECK_HIP(hipMalloc(&d_hist, 2 * 8));
        CHECK_HIP(hipMalloc(&d_mult, 3 * 8));
        CHECK_HIP(hipMalloc(&d_vs, 16 * 8));
        CHECK_HIP(hipMalloc(&d_off, 16 * 8));
        CHECK_HIP(hipMalloc(&d_sptr, num_shards * sizeof(uint8_t*)));
        CHECK_HIP(hipMalloc(&d_ple_out, T * 2048 * 2));
        CHECK_HIP(hipMemcpy(d_toks, h_toks.data(), T * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_hist, h_hist.data(), 2 * 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_mult, h_mult.data(), 3 * 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_vs, h_vs.data(), 16 * 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_off, h_off.data(), 16 * 8, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sptr, d_shards.data(), num_shards * sizeof(uint8_t*), hipMemcpyHostToDevice));

        ink::launch_qwen4_ple_ngram_lookup(d_toks, T, eos, d_hist, d_mult, d_vs, d_off, d_sptr,
                                           rows_per_shard, w_scale, d_ple_out, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<__hip_bfloat16> h_ple_out(T * 2048);
        CHECK_HIP(hipMemcpy(h_ple_out.data(), d_ple_out, h_ple_out.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got_ple(h_ple_out.size());
        for (size_t i = 0; i < h_ple_out.size(); ++i) got_ple[i] = h_bf2f(h_ple_out[i]);
        check_close("qwen4_ple_ngram_lookup", got_ple, ref_ple, 2e-2f);

        // PLE gate + dilated conv1d (K=4, dilation=3)
        const int hc = 4, D = 64, C = hc * D;
        std::vector<__hip_bfloat16> h_kn(T * C), h_qn(T * C), h_val(T * D), h_res(T * C), h_cw(C * 4), h_cs(9 * C);
        for (auto& v : h_kn) v = h_f2bf(dist(rng));
        for (auto& v : h_qn) v = h_f2bf(dist(rng));
        for (auto& v : h_val) v = h_f2bf(dist(rng));
        for (auto& v : h_res) v = h_f2bf(dist(rng));
        for (auto& v : h_cw) v = h_f2bf(dist(rng));
        for (auto& v : h_cs) v = h_f2bf(dist(rng));

        std::vector<float> ref_gv(T * C), ref_conv(T * C);
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < hc; ++s) {
                float dot = 0.0f;
                for (int d = 0; d < D; ++d) dot += h_bf2f(h_kn[(t * hc + s) * D + d]) * h_bf2f(h_qn[(t * hc + s) * D + d]);
                float g = dot / std::sqrt((float)D);
                float gs = std::copysign(std::sqrt(std::max(std::fabs(g), 1e-6f)), g);
                float gate = h_sig(gs);
                for (int d = 0; d < D; ++d) ref_gv[(t * hc + s) * D + d] = h_bf2f(h_f2bf(gate * h_bf2f(h_val[t * D + d])));
            }
        }
        std::vector<float> cs_f(9 * C);
        for (int i = 0; i < 9 * C; ++i) cs_f[i] = h_bf2f(h_cs[i]);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                float cur = ref_gv[t * C + c];
                float acc = h_bf2f(h_cw[c * 4 + 0]) * cs_f[0 * C + c]
                          + h_bf2f(h_cw[c * 4 + 1]) * cs_f[3 * C + c]
                          + h_bf2f(h_cw[c * 4 + 2]) * cs_f[6 * C + c]
                          + h_bf2f(h_cw[c * 4 + 3]) * cur;
                ref_conv[t * C + c] = h_bf2f(h_res[t * C + c]) + h_silu(acc);
                for (int i = 0; i < 8; ++i) cs_f[i * C + c] = cs_f[(i + 1) * C + c];
                cs_f[8 * C + c] = cur;
            }
        }

        __hip_bfloat16 *d_kn, *d_qn, *d_val, *d_gv, *d_res, *d_cw, *d_cs, *d_co;
        CHECK_HIP(hipMalloc(&d_kn, h_kn.size() * 2));
        CHECK_HIP(hipMalloc(&d_qn, h_qn.size() * 2));
        CHECK_HIP(hipMalloc(&d_val, h_val.size() * 2));
        CHECK_HIP(hipMalloc(&d_gv, T * C * 2));
        CHECK_HIP(hipMalloc(&d_res, h_res.size() * 2));
        CHECK_HIP(hipMalloc(&d_cw, h_cw.size() * 2));
        CHECK_HIP(hipMalloc(&d_cs, h_cs.size() * 2));
        CHECK_HIP(hipMalloc(&d_co, T * C * 2));
        CHECK_HIP(hipMemcpy(d_kn, h_kn.data(), h_kn.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qn, h_qn.data(), h_qn.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_val, h_val.data(), h_val.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_res, h_res.data(), h_res.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cs, h_cs.data(), h_cs.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_ple_gate(d_kn, d_qn, d_val, d_gv, T, hc, D, nullptr);
        ink::launch_qwen4_dilated_conv1d_silu_add(d_gv, d_res, d_cw, d_cs, d_co, T, C, 4, 3, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<__hip_bfloat16> h_co(T * C);
        CHECK_HIP(hipMemcpy(h_co.data(), d_co, h_co.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got_co(T * C);
        for (int i = 0; i < T * C; ++i) got_co[i] = h_bf2f(h_co[i]);
        check_close("qwen4_ple_gate_and_dilated_conv1d", got_co, ref_conv, 3e-2f);

        for (int s = 0; s < num_shards; ++s) CHECK_HIP(hipFree(d_shards[s]));
        CHECK_HIP(hipFree(d_toks)); CHECK_HIP(hipFree(d_hist)); CHECK_HIP(hipFree(d_mult));
        CHECK_HIP(hipFree(d_vs)); CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_sptr));
        CHECK_HIP(hipFree(d_ple_out)); CHECK_HIP(hipFree(d_kn)); CHECK_HIP(hipFree(d_qn));
        CHECK_HIP(hipFree(d_val)); CHECK_HIP(hipFree(d_gv)); CHECK_HIP(hipFree(d_res));
        CHECK_HIP(hipFree(d_cw)); CHECK_HIP(hipFree(d_cs)); CHECK_HIP(hipFree(d_co));
    }

    // 4. Gated DeltaNet (causal conv1d + FP32 recurrent state + gated RMSNorm)
    {
        const int T = 3, Hk = 2, Hv = 4, HD = 128;
        const int key_dim = Hk * HD, val_dim = Hv * HD, C = 2 * key_dim + val_dim;
        std::vector<__hip_bfloat16> h_qkv(T * C), h_cw(C * 4), h_cs(3 * C), h_a(T * Hv), h_b(T * Hv), h_A(Hv), h_dt(Hv);
        std::vector<__hip_bfloat16> h_z(T * val_dim), h_nw(HD);
        for (auto& v : h_qkv) v = h_f2bf(dist(rng));
        for (auto& v : h_cw)  v = h_f2bf(dist(rng));
        for (auto& v : h_cs)  v = h_f2bf(dist(rng));
        for (auto& v : h_a)   v = h_f2bf(dist(rng));
        for (auto& v : h_b)   v = h_f2bf(dist(rng));
        for (auto& v : h_A)   v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_dt)  v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_z)   v = h_f2bf(dist(rng));
        for (auto& v : h_nw)  v = h_f2bf(1.0f + 0.2f * dist(rng));

        // CPU reference
        std::vector<float> cs_f(3 * C);
        for (int i = 0; i < 3 * C; ++i) cs_f[i] = h_bf2f(h_cs[i]);
        std::vector<float> qkv_c(T * C);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                float cur = h_bf2f(h_qkv[t * C + c]);
                float acc = h_bf2f(h_cw[c * 4 + 0]) * cs_f[0 * C + c]
                          + h_bf2f(h_cw[c * 4 + 1]) * cs_f[1 * C + c]
                          + h_bf2f(h_cw[c * 4 + 2]) * cs_f[2 * C + c]
                          + h_bf2f(h_cw[c * 4 + 3]) * cur;
                qkv_c[t * C + c] = h_bf2f(h_f2bf(h_silu(acc)));
                cs_f[0 * C + c] = cs_f[1 * C + c];
                cs_f[1 * C + c] = cs_f[2 * C + c];
                cs_f[2 * C + c] = cur;
            }
        }
        std::vector<float> S(Hv * HD * HD, 0.0f);
        std::vector<float> ref_out(T * val_dim, 0.0f);
        for (int hv = 0; hv < Hv; ++hv) {
            int hk = hv / (Hv / Hk);
            float neg_exp_A = -std::exp(h_bf2f(h_A[hv]));
            float dtb = h_bf2f(h_dt[hv]);
            for (int t = 0; t < T; ++t) {
                float qss = 0.0f, kss = 0.0f;
                for (int d = 0; d < HD; ++d) {
                    float qv = qkv_c[t * C + hk * HD + d];
                    float kv = qkv_c[t * C + key_dim + hk * HD + d];
                    qss += qv * qv; kss += kv * kv;
                }
                std::vector<float> qn(HD), kn(HD);
                for (int d = 0; d < HD; ++d) {
                    qn[d] = qkv_c[t * C + hk * HD + d] / std::sqrt(qss + 1e-6f) / std::sqrt((float)HD);
                    kn[d] = qkv_c[t * C + key_dim + hk * HD + d] / std::sqrt(kss + 1e-6f);
                }
                float beta = h_sig(h_bf2f(h_b[t * Hv + hv]));
                float decay = std::exp(neg_exp_A * h_sp(h_bf2f(h_a[t * Hv + hv]) + dtb));
                for (int j = 0; j < HD; ++j) {
                    float kv_mem = 0.0f;
                    for (int i = 0; i < HD; ++i) {
                        S[(hv * HD + i) * HD + j] *= decay;
                        kv_mem += S[(hv * HD + i) * HD + j] * kn[i];
                    }
                    float delta = (qkv_c[t * C + 2 * key_dim + hv * HD + j] - kv_mem) * beta;
                    float oj = 0.0f;
                    for (int i = 0; i < HD; ++i) {
                        S[(hv * HD + i) * HD + j] += kn[i] * delta;
                        oj += S[(hv * HD + i) * HD + j] * qn[i];
                    }
                    ref_out[(t * Hv + hv) * HD + j] = h_bf2f(h_f2bf(oj));
                }
            }
        }
        // Apply gated RMSNorm to ref_out
        for (int row = 0; row < T * Hv; ++row) {
            float ss = 0.0f;
            for (int d = 0; d < HD; ++d) ss += ref_out[row * HD + d] * ref_out[row * HD + d];
            float inv = 1.0f / std::sqrt(ss / HD + 1e-6f);
            for (int d = 0; d < HD; ++d) {
                float vn = h_bf2f(h_f2bf(ref_out[row * HD + d] * inv)) * h_bf2f(h_nw[d]);
                ref_out[row * HD + d] = vn * h_sig(h_bf2f(h_z[row * HD + d]));
            }
        }

        __hip_bfloat16 *d_qkv, *d_cw, *d_cs, *d_qkv_c, *d_a, *d_b, *d_A, *d_dt, *d_out, *d_z, *d_nw;
        float* d_S;
        CHECK_HIP(hipMalloc(&d_qkv, h_qkv.size() * 2));
        CHECK_HIP(hipMalloc(&d_cw, h_cw.size() * 2));
        CHECK_HIP(hipMalloc(&d_cs, h_cs.size() * 2));
        CHECK_HIP(hipMalloc(&d_qkv_c, h_qkv.size() * 2));
        CHECK_HIP(hipMalloc(&d_a, h_a.size() * 2));
        CHECK_HIP(hipMalloc(&d_b, h_b.size() * 2));
        CHECK_HIP(hipMalloc(&d_A, h_A.size() * 2));
        CHECK_HIP(hipMalloc(&d_dt, h_dt.size() * 2));
        CHECK_HIP(hipMalloc(&d_S, Hv * HD * HD * 4));
        CHECK_HIP(hipMalloc(&d_out, T * val_dim * 2));
        CHECK_HIP(hipMalloc(&d_z, h_z.size() * 2));
        CHECK_HIP(hipMalloc(&d_nw, h_nw.size() * 2));
        CHECK_HIP(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cs, h_cs.data(), h_cs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_a, h_a.data(), h_a.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_b, h_b.data(), h_b.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_A, h_A.data(), h_A.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dt, h_dt.data(), h_dt.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(d_S, 0, Hv * HD * HD * 4));
        CHECK_HIP(hipMemcpy(d_z, h_z.data(), h_z.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_causal_conv1d_silu(d_qkv, d_cw, d_cs, d_qkv_c, T, C, 4, nullptr);
        ink::launch_qwen4_gated_delta_rule(d_qkv_c, d_a, d_b, d_A, d_dt, d_S, d_out, T, Hk, Hv, HD, nullptr);
        ink::launch_qwen4_rmsnorm_gated(d_out, d_z, d_nw, d_out, T * Hv, HD, 1e-6f, true, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_out(T * val_dim);
        CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got_out(T * val_dim);
        for (int i = 0; i < T * val_dim; ++i) got_out[i] = h_bf2f(h_out[i]);
        check_close("qwen4_deltanet_conv_ssm_gated_norm", got_out, ref_out, 3e-2f);

        CHECK_HIP(hipFree(d_qkv)); CHECK_HIP(hipFree(d_cw)); CHECK_HIP(hipFree(d_cs));
        CHECK_HIP(hipFree(d_qkv_c)); CHECK_HIP(hipFree(d_a)); CHECK_HIP(hipFree(d_b));
        CHECK_HIP(hipFree(d_A)); CHECK_HIP(hipFree(d_dt)); CHECK_HIP(hipFree(d_S));
        CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_z)); CHECK_HIP(hipFree(d_nw));
    }

    // 5. Full Attention QK prep + partial RoPE + QSA compression + sparse attention (dense & sparse regimes)
    {
        const int T = 100, Hq = 4, Hkv = 2, HD = 256, rdim = 64;
        const int idx_h = 4, idx_d = 128, cr = 4, budget = 88; // T=100 > budget=88 exercises QSA top-K + ballot!
        const float theta = 1e7f, eps = 1e-6f;
        std::vector<__hip_bfloat16> h_qp(T * Hq * 2 * HD), h_k(T * Hkv * HD), h_v(T * Hkv * HD);
        std::vector<__hip_bfloat16> h_qn(HD), h_kn(HD), h_iqk(T * (idx_h + 1) * idx_d), h_iqn(idx_d), h_ikn(idx_d);
        for (auto& v : h_qp)  v = h_f2bf(dist(rng));
        for (auto& v : h_k)   v = h_f2bf(dist(rng));
        for (auto& v : h_v)   v = h_f2bf(dist(rng));
        for (auto& v : h_qn)  v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_kn)  v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_iqk) v = h_f2bf(dist(rng));
        for (auto& v : h_iqn) v = h_f2bf(0.2f * dist(rng));
        for (auto& v : h_ikn) v = h_f2bf(0.2f * dist(rng));

        __hip_bfloat16 *d_qp, *d_k, *d_v, *d_qn, *d_kn, *d_q, *d_gate, *d_kc, *d_vc;
        __hip_bfloat16 *d_iqk, *d_iqn, *d_ikn, *d_iq, *d_ktail, *d_compk, *d_out;
        float* d_scores;
        int32_t* d_sel;
        int max_grp = T / cr + 2;
        CHECK_HIP(hipMalloc(&d_qp, h_qp.size() * 2));
        CHECK_HIP(hipMalloc(&d_k, h_k.size() * 2));
        CHECK_HIP(hipMalloc(&d_v, h_v.size() * 2));
        CHECK_HIP(hipMalloc(&d_qn, HD * 2));
        CHECK_HIP(hipMalloc(&d_kn, HD * 2));
        CHECK_HIP(hipMalloc(&d_q, T * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&d_gate, T * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&d_kc, T * Hkv * HD * 2));
        CHECK_HIP(hipMalloc(&d_vc, T * Hkv * HD * 2));
        CHECK_HIP(hipMalloc(&d_iqk, h_iqk.size() * 2));
        CHECK_HIP(hipMalloc(&d_iqn, idx_d * 2));
        CHECK_HIP(hipMalloc(&d_ikn, idx_d * 2));
        CHECK_HIP(hipMalloc(&d_iq, T * idx_h * idx_d * 2));
        CHECK_HIP(hipMalloc(&d_ktail, cr * idx_d * 2));
        CHECK_HIP(hipMalloc(&d_compk, max_grp * idx_d * 2));
        CHECK_HIP(hipMalloc(&d_scores, T * max_grp * 4));
        CHECK_HIP(hipMalloc(&d_sel, T * (budget / cr) * 4));
        CHECK_HIP(hipMalloc(&d_out, T * Hq * HD * 2));

        CHECK_HIP(hipMemcpy(d_qp, h_qp.data(), h_qp.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_qn, h_qn.data(), HD * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_kn, h_kn.data(), HD * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqk, h_iqk.data(), h_iqk.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_iqn, h_iqn.data(), idx_d * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ikn, h_ikn.data(), idx_d * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(d_ktail, 0, cr * idx_d * 2));

        ink::launch_qwen4_attn_qk_prep_and_cache(d_qp, d_k, d_v, d_qn, d_kn, d_q, d_gate, d_kc, d_vc,
                                                 T, 0, Hq, Hkv, HD, rdim, theta, eps, nullptr);
        ink::launch_qwen4_qsa_prep_and_compress(d_iqk, d_iqn, d_ikn, d_iq, d_ktail, d_compk,
                                                T, 0, idx_h, idx_d, rdim, cr, theta, eps, nullptr);
        ink::launch_qwen4_sparse_attn(d_q, d_gate, d_kc, d_vc, d_iq, d_compk, d_scores, d_sel, d_out,
                                      T, 0, Hq, Hkv, HD, idx_h, idx_d, cr, budget, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        // Verify dense token (t=10 <= budget) and sparse token (t=99 > budget) against CPU using selected groups
        std::vector<__hip_bfloat16> h_q_out(T * Hq * HD), h_g_out(T * Hq * HD), h_kc_out(T * Hkv * HD), h_vc_out(T * Hkv * HD), h_aout(T * Hq * HD);
        std::vector<int32_t> h_sel(T * (budget / cr));
        CHECK_HIP(hipMemcpy(h_q_out.data(), d_q, h_q_out.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_g_out.data(), d_gate, h_g_out.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_kc_out.data(), d_kc, h_kc_out.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_vc_out.data(), d_vc, h_vc_out.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_sel.data(), d_sel, h_sel.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_aout.data(), d_out, h_aout.size() * 2, hipMemcpyDeviceToHost));

        // Check selected groups for t=99 have valid unique group indices (sink 0..3 + recent + top middle = budget/cr=22)
        int gb = budget / cr;
        std::vector<int32_t> sel99(h_sel.begin() + 99 * gb, h_sel.begin() + 100 * gb);
        bool sel_valid = true;
        int valid_cnt = 0;
        for (int g : sel99) {
            if (g >= 0 && g < 25) ++valid_cnt;
            else sel_valid = false;
        }
        check_true("qwen4_qsa_topk_groups_valid", sel_valid && valid_cnt == gb);

        // CPU attention parity on t=99 (sparse)
        std::vector<float> ref_t99(Hq * HD), got_t99(Hq * HD);
        float inv_sd = 1.0f / std::sqrt((float)HD);
        for (int hq = 0; hq < Hq; ++hq) {
            int hkv = hq / (Hq / Hkv);
            float m = -FLT_MAX, l = 0.0f;
            std::vector<float> acc(HD, 0.0f);
            for (int gi = 0; gi < gb; ++gi) {
                int g = sel99[gi];
                for (int r = 0; r < cr; ++r) {
                    int kp = g * cr + r;
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) dot += h_bf2f(h_q_out[(99 * Hq + hq) * HD + d]) * h_bf2f(h_kc_out[(kp * Hkv + hkv) * HD + d]);
                    dot *= inv_sd;
                    float mn = std::max(m, dot);
                    float alpha = std::exp(m - mn), p = std::exp(dot - mn);
                    l = l * alpha + p;
                    for (int d = 0; d < HD; ++d) acc[d] = acc[d] * alpha + p * h_bf2f(h_vc_out[(kp * Hkv + hkv) * HD + d]);
                    m = mn;
                }
            }
            for (int d = 0; d < HD; ++d) {
                ref_t99[hq * HD + d] = (acc[d] / l) * h_sig(h_bf2f(h_g_out[(99 * Hq + hq) * HD + d]));
                got_t99[hq * HD + d] = h_bf2f(h_aout[(99 * Hq + hq) * HD + d]);
            }
        }
        check_close("qwen4_qsa_sparse_attn_t99", got_t99, ref_t99, 2e-2f);

        CHECK_HIP(hipFree(d_qp)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_qn)); CHECK_HIP(hipFree(d_kn)); CHECK_HIP(hipFree(d_q));
        CHECK_HIP(hipFree(d_gate)); CHECK_HIP(hipFree(d_kc)); CHECK_HIP(hipFree(d_vc));
        CHECK_HIP(hipFree(d_iqk)); CHECK_HIP(hipFree(d_iqn)); CHECK_HIP(hipFree(d_ikn));
        CHECK_HIP(hipFree(d_iq)); CHECK_HIP(hipFree(d_ktail)); CHECK_HIP(hipFree(d_compk));
        CHECK_HIP(hipFree(d_scores)); CHECK_HIP(hipFree(d_sel)); CHECK_HIP(hipFree(d_out));
    }

    // 6. MoE Router + NVFP4 MoE (decode & prefill parity) + SwiGLU + gated shared expert
    {
        const int T = 4, E = 16, K = 4, D = 128, inter = 64;
        std::vector<__hip_bfloat16> h_rlog(T * E), h_x(T * D), h_sh_out(T * D), h_sh_gl(T);
        for (auto& v : h_rlog) v = h_f2bf(dist(rng));
        for (auto& v : h_x)    v = h_f2bf(dist(rng));
        for (auto& v : h_sh_out) v = h_f2bf(dist(rng));
        for (auto& v : h_sh_gl)  v = h_f2bf(dist(rng));

        std::vector<uint8_t> h_wg(E * inter * (D / 2)), h_wg_sc(E * inter * (D / 16));
        std::vector<uint8_t> h_wu(E * inter * (D / 2)), h_wu_sc(E * inter * (D / 16));
        std::vector<uint8_t> h_wd(E * D * (inter / 2)), h_wd_sc(E * D * (inter / 16));
        std::vector<float> h_wg_gs(E, 0.5f), h_wu_gs(E, 0.5f), h_wd_gs(E, 0.5f);
        for (auto& b : h_wg) b = (uint8_t)u8dist(rng);
        for (auto& b : h_wu) b = (uint8_t)u8dist(rng);
        for (auto& b : h_wd) b = (uint8_t)u8dist(rng);
        for (auto& b : h_wg_sc) b = (uint8_t)scdist(rng);
        for (auto& b : h_wu_sc) b = (uint8_t)scdist(rng);
        for (auto& b : h_wd_sc) b = (uint8_t)scdist(rng);

        __hip_bfloat16 *d_rlog, *d_x, *d_act, *d_out_dec, *d_out_pre, *d_xs, *d_ds, *d_sh_out, *d_sh_gl;
        int32_t *d_ids, *d_cnt, *d_off, *d_cur, *d_stk, *d_t2s;
        float *d_w, *d_wg_gs, *d_wu_gs, *d_wd_gs;
        uint8_t *d_wg, *d_wg_sc, *d_wu, *d_wu_sc, *d_wd, *d_wd_sc;
        CHECK_HIP(hipMalloc(&d_rlog, h_rlog.size() * 2));
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * 2));
        CHECK_HIP(hipMalloc(&d_ids, T * K * 4));
        CHECK_HIP(hipMalloc(&d_w, T * K * 4));
        CHECK_HIP(hipMalloc(&d_act, T * K * inter * 2));
        CHECK_HIP(hipMalloc(&d_out_dec, T * D * 2));
        CHECK_HIP(hipMalloc(&d_out_pre, T * D * 2));
        CHECK_HIP(hipMalloc(&d_cnt, E * 4));
        CHECK_HIP(hipMalloc(&d_off, (E + 1) * 4));
        CHECK_HIP(hipMalloc(&d_cur, E * 4));
        CHECK_HIP(hipMalloc(&d_stk, T * K * 4));
        CHECK_HIP(hipMalloc(&d_t2s, T * K * 4));
        CHECK_HIP(hipMalloc(&d_xs, T * K * D * 2));
        CHECK_HIP(hipMalloc(&d_ds, T * K * D * 2));
        CHECK_HIP(hipMalloc(&d_wg, h_wg.size())); CHECK_HIP(hipMalloc(&d_wg_sc, h_wg_sc.size())); CHECK_HIP(hipMalloc(&d_wg_gs, E * 4));
        CHECK_HIP(hipMalloc(&d_wu, h_wu.size())); CHECK_HIP(hipMalloc(&d_wu_sc, h_wu_sc.size())); CHECK_HIP(hipMalloc(&d_wu_gs, E * 4));
        CHECK_HIP(hipMalloc(&d_wd, h_wd.size())); CHECK_HIP(hipMalloc(&d_wd_sc, h_wd_sc.size())); CHECK_HIP(hipMalloc(&d_wd_gs, E * 4));
        CHECK_HIP(hipMalloc(&d_sh_out, h_sh_out.size() * 2));
        CHECK_HIP(hipMalloc(&d_sh_gl, h_sh_gl.size() * 2));

        CHECK_HIP(hipMemcpy(d_rlog, h_rlog.data(), h_rlog.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wg, h_wg.data(), h_wg.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wg_sc, h_wg_sc.data(), h_wg_sc.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wg_gs, h_wg_gs.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu, h_wu.data(), h_wu.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu_sc, h_wu_sc.data(), h_wu_sc.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu_gs, h_wu_gs.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd, h_wd.data(), h_wd.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd_sc, h_wd_sc.data(), h_wd_sc.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd_gs, h_wd_gs.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sh_out, h_sh_out.data(), h_sh_out.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sh_gl, h_sh_gl.data(), h_sh_gl.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_moe_router(d_rlog, d_ids, d_w, T, E, K, true, nullptr);
        ink::launch_qwen4_moe_nvfp4(d_x, d_ids, d_w, d_wg, d_wg_sc, d_wg_gs, d_wu, d_wu_sc, d_wu_gs,
                                    d_wd, d_wd_sc, d_wd_gs, d_act, d_out_dec, T, D, inter, K, nullptr, 0, E);
        int32_t* d_tile_buf = nullptr;
        size_t max_tiles = ((size_t)T * K + 63) / 64 + E;
        CHECK_HIP(hipMalloc(&d_tile_buf, sizeof(int32_t) * (1 + 3 * max_tiles)));
        ink::launch_qwen4_moe_nvfp4_prefill(d_x, d_ids, d_w, d_wg, d_wg_sc, d_wg_gs, d_wu, d_wu_sc, d_wu_gs,
                                            d_wd, d_wd_sc, d_wd_gs, d_cnt, d_off, d_cur, d_stk, d_t2s,
                                            d_xs, d_act, d_ds, d_out_pre, T, E, D, inter, K, nullptr, 0, E, d_tile_buf);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipFree(d_tile_buf));
        ink::launch_qwen4_add_gated_shared(d_out_dec, d_sh_out, d_sh_gl, T, D, nullptr);
        ink::launch_qwen4_add_gated_shared(d_out_pre, d_sh_out, d_sh_gl, T, D, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<int32_t> h_ids(T * K);
        std::vector<float> h_w(T * K);
        std::vector<__hip_bfloat16> h_odec(T * D), h_opre(T * D);
        CHECK_HIP(hipMemcpy(h_ids.data(), d_ids, T * K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_w.data(), d_w, T * K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_odec.data(), d_out_dec, T * D * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_opre.data(), d_out_pre, T * D * 2, hipMemcpyDeviceToHost));

        // CPU reference for NVFP4 MoE + gated shared (decode accumulates FP32; prefill rounds down_sorted to BF16)
        std::vector<float> ref_moe(T * D, 0.0f);
        std::vector<float> ref_moe_pre(T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                int e = h_ids[t * K + k];
                float rw = h_w[t * K + k];
                std::vector<float> act(inter);
                for (int r = 0; r < inter; ++r) {
                    float ag = 0.0f, au = 0.0f;
                    for (int g = 0; g < D / 16; ++g) {
                        float sg = cpu_e4m3(h_wg_sc[(e * inter + r) * (D / 16) + g]);
                        float su = cpu_e4m3(h_wu_sc[(e * inter + r) * (D / 16) + g]);
                        float lg = 0.0f, lu = 0.0f;
                        for (int b = 0; b < 8; ++b) {
                            uint8_t bg = h_wg[(e * inter + r) * (D / 2) + g * 8 + b];
                            uint8_t bu = h_wu[(e * inter + r) * (D / 2) + g * 8 + b];
                            float x0 = h_bf2f(h_x[t * D + g * 16 + b * 2]);
                            float x1 = h_bf2f(h_x[t * D + g * 16 + b * 2 + 1]);
                            lg += cpu_e2m1(bg & 0xF) * x0 + cpu_e2m1(bg >> 4) * x1;
                            lu += cpu_e2m1(bu & 0xF) * x0 + cpu_e2m1(bu >> 4) * x1;
                        }
                        ag += lg * sg; au += lu * su;
                    }
                    act[r] = h_bf2f(h_f2bf(h_silu(ag * h_wg_gs[e]) * (au * h_wu_gs[e])));
                }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    for (int g = 0; g < inter / 16; ++g) {
                        float sd = cpu_e4m3(h_wd_sc[(e * D + d) * (inter / 16) + g]);
                        float ld = 0.0f;
                        for (int b = 0; b < 8; ++b) {
                            uint8_t bd = h_wd[(e * D + d) * (inter / 2) + g * 8 + b];
                            ld += cpu_e2m1(bd & 0xF) * act[g * 16 + b * 2] + cpu_e2m1(bd >> 4) * act[g * 16 + b * 2 + 1];
                        }
                        acc += ld * sd;
                    }
                    float ed = acc * h_wd_gs[e];
                    ref_moe[t * D + d] += ed * rw;
                    ref_moe_pre[t * D + d] += h_bf2f(h_f2bf(ed)) * rw;
                }
            }
            float sg_sh = h_sig(h_bf2f(h_sh_gl[t]));
            for (int d = 0; d < D; ++d) {
                ref_moe[t * D + d] = h_bf2f(h_f2bf(ref_moe[t * D + d])) + sg_sh * h_bf2f(h_sh_out[t * D + d]);
                ref_moe_pre[t * D + d] = h_bf2f(h_f2bf(ref_moe_pre[t * D + d])) + sg_sh * h_bf2f(h_sh_out[t * D + d]);
            }
        }

        std::vector<float> gdec(T * D), gpre(T * D);
        for (int i = 0; i < T * D; ++i) { gdec[i] = h_bf2f(h_odec[i]); gpre[i] = h_bf2f(h_opre[i]); }
        check_close("qwen4_moe_nvfp4_decode_plus_shared", gdec, ref_moe, 1e-1f);
        check_close("qwen4_moe_nvfp4_prefill_plus_shared", gpre, ref_moe_pre, 1e-1f);

        CHECK_HIP(hipFree(d_rlog)); CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_ids)); CHECK_HIP(hipFree(d_w));
        CHECK_HIP(hipFree(d_act)); CHECK_HIP(hipFree(d_out_dec)); CHECK_HIP(hipFree(d_out_pre));
        CHECK_HIP(hipFree(d_cnt)); CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_cur));
        CHECK_HIP(hipFree(d_stk)); CHECK_HIP(hipFree(d_t2s)); CHECK_HIP(hipFree(d_xs)); CHECK_HIP(hipFree(d_ds));
        CHECK_HIP(hipFree(d_wg)); CHECK_HIP(hipFree(d_wg_sc)); CHECK_HIP(hipFree(d_wg_gs));
        CHECK_HIP(hipFree(d_wu)); CHECK_HIP(hipFree(d_wu_sc)); CHECK_HIP(hipFree(d_wu_gs));
        CHECK_HIP(hipFree(d_wd)); CHECK_HIP(hipFree(d_wd_sc)); CHECK_HIP(hipFree(d_wd_gs));
        CHECK_HIP(hipFree(d_sh_out)); CHECK_HIP(hipFree(d_sh_gl));
    }

    // 7. BF16 GEMV + argmax batch + BF16->F32
    {
        const int N = 16, K = 256;
        std::vector<__hip_bfloat16> hx(K), hw(N * K), ho(N);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hw) v = h_f2bf(dist(rng));
        std::vector<float> ref(N, 0.0f);
        int32_t ref_argmax = 0;
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) ref[n] += h_bf2f(hx[k]) * h_bf2f(hw[n * K + k]);
            if (ref[n] > ref[ref_argmax]) ref_argmax = n;
        }
        __hip_bfloat16 *dx, *dw, *dout;
        float* df32;
        int32_t* darg;
        CHECK_HIP(hipMalloc(&dx, K * 2));
        CHECK_HIP(hipMalloc(&dw, N * K * 2));
        CHECK_HIP(hipMalloc(&dout, N * 2));
        CHECK_HIP(hipMalloc(&df32, N * 4));
        CHECK_HIP(hipMalloc(&darg, 4));
        CHECK_HIP(hipMemcpy(dx, hx.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), N * K * 2, hipMemcpyHostToDevice));
        ink::launch_qwen4_bf16_gemv(dx, dw, dout, N, K, nullptr);
        ink::launch_qwen4_bf16_to_f32(dout, df32, N, nullptr);
        ink::launch_qwen4_argmax(dout, N, darg, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> got(N);
        int32_t got_arg = -1;
        CHECK_HIP(hipMemcpy(got.data(), df32, N * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(&got_arg, darg, 4, hipMemcpyDeviceToHost));
        check_close("qwen4_bf16_gemv_and_f32", got, ref, 3e-2f);
        check_true("qwen4_argmax", got_arg == ref_argmax);
        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dout));
        CHECK_HIP(hipFree(df32)); CHECK_HIP(hipFree(darg));
    }
}

static void test_qwen4_rocm_wave5_fused_parity() {
    auto h_f2bf = [](float v) -> __hip_bfloat16 {
        uint32_t u; std::memcpy(&u, &v, 4);
        uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
        __hip_bfloat16 b; uint16_t b16 = (uint16_t)r; std::memcpy(&b, &b16, 2);
        return b;
    };
    auto h_bf2f = [](__hip_bfloat16 b) -> float {
        uint16_t b16; std::memcpy(&b16, &b, 2);
        uint32_t u = (uint32_t)b16 << 16;
        float f; std::memcpy(&f, &u, 4);
        return f;
    };
    auto rand_bf = [&](int n, float scale, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-scale, scale);
        std::vector<__hip_bfloat16> v(n);
        for (int i = 0; i < n; ++i) v[i] = h_f2bf(dist(rng));
        return v;
    };
    auto read_bf = [&](const __hip_bfloat16* d, int n) {
        std::vector<__hip_bfloat16> h(n);
        CHECK_HIP(hipMemcpy(h.data(), d, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> out(n);
        for (int i = 0; i < n; ++i) out[i] = h_bf2f(h[i]);
        return out;
    };

    // 1. Fused HC RMSNorm + Down*SiLU + Inj (BF16 & NVFP4) + NVFP4 HC Up+Mix
    {
        const int M = 2, hc = 4, D = 2048, hc_D = hc * D, lr = 256;
        const float eps = 1e-6f, inv_hc = 1.0f / (float)hc;
        auto h_hyp = rand_bf(M * hc_D, 1.0f, 101);
        auto h_sub = rand_bf(M * D, 0.5f, 102);
        auto h_pinj = rand_bf(M * hc, 0.5f, 103);
        auto h_nw = rand_bf(hc_D, 0.2f, 104);
        auto h_wd = rand_bf(lr * hc_D, 0.1f, 105);
        auto h_wu = rand_bf(hc_D * lr, 0.1f, 106);
        auto h_wi = rand_bf(hc * hc_D, 0.1f, 107);

        __hip_bfloat16 *d_hin, *d_hout, *d_href, *d_sub, *d_pinj, *d_nw, *d_wd, *d_wu, *d_wi;
        __hip_bfloat16 *d_hn_f, *d_hn_r, *d_dn_f, *d_dn_r, *d_inj_f, *d_inj_r, *d_mix_f, *d_mix_r;
        CHECK_HIP(hipMalloc(&d_hin, M * hc_D * 2)); CHECK_HIP(hipMalloc(&d_hout, M * hc_D * 2)); CHECK_HIP(hipMalloc(&d_href, M * hc_D * 2));
        CHECK_HIP(hipMalloc(&d_sub, M * D * 2)); CHECK_HIP(hipMalloc(&d_pinj, M * hc * 2));
        CHECK_HIP(hipMalloc(&d_nw, hc_D * 2)); CHECK_HIP(hipMalloc(&d_wd, lr * hc_D * 2));
        CHECK_HIP(hipMalloc(&d_wu, hc_D * lr * 2)); CHECK_HIP(hipMalloc(&d_wi, hc * hc_D * 2));
        CHECK_HIP(hipMalloc(&d_hn_f, M * hc_D * 2)); CHECK_HIP(hipMalloc(&d_hn_r, M * hc_D * 2));
        CHECK_HIP(hipMalloc(&d_dn_f, M * lr * 2)); CHECK_HIP(hipMalloc(&d_dn_r, M * lr * 2));
        CHECK_HIP(hipMalloc(&d_inj_f, M * hc * 2)); CHECK_HIP(hipMalloc(&d_inj_r, M * hc * 2));
        CHECK_HIP(hipMalloc(&d_mix_f, M * D * 2)); CHECK_HIP(hipMalloc(&d_mix_r, M * D * 2));

        CHECK_HIP(hipMemcpy(d_hin, h_hyp.data(), M * hc_D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_href, h_hyp.data(), M * hc_D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sub, h_sub.data(), M * D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pinj, h_pinj.data(), M * hc * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_nw, h_nw.data(), hc_D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd, h_wd.data(), lr * hc_D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu, h_wu.data(), hc_D * lr * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wi, h_wi.data(), hc * hc_D * 2, hipMemcpyHostToDevice));

        // Reference path
        ink::launch_qwen4_hc_rmsnorm_and_inj(d_href, d_nw, d_wi, d_hn_r, d_inj_r, M, hc, D, eps, nullptr, d_sub, d_pinj);
        ink::launch_qwen4_hc_down_silu(d_hn_r, d_wd, d_dn_r, M, lr, hc_D, inv_hc, nullptr);
        ink::launch_qwen4_hc_up_mix(d_dn_r, d_wu, d_hn_r, d_mix_r, M, hc, D, lr, nullptr);

        // Fused BF16 path
        ink::launch_qwen4_hc_rmsnorm_down_silu_inj(
            d_hin, d_hout, d_nw, d_wd, d_wi, d_hn_f, d_dn_f, d_inj_f,
            M, hc, D, lr, eps, inv_hc, nullptr, d_sub, d_pinj);
        CHECK_HIP(hipDeviceSynchronize());

        check_close("qwen4_hc_fused_hyper_out", read_bf(d_hout, M * hc_D), read_bf(d_href, M * hc_D), 1e-3f);
        check_close("qwen4_hc_fused_hyper_norm", read_bf(d_hn_f, M * hc_D), read_bf(d_hn_r, M * hc_D), 1e-3f);
        check_close("qwen4_hc_fused_down_silu", read_bf(d_dn_f, M * lr), read_bf(d_dn_r, M * lr), 3e-2f);
        check_close("qwen4_hc_fused_inj", read_bf(d_inj_f, M * hc), read_bf(d_inj_r, M * hc), 3e-2f);

        // Fused NVFP4 path
        uint8_t *d_wd_f4, *d_wd_sc, *d_wu_f4, *d_wu_sc;
        CHECK_HIP(hipMalloc(&d_wd_f4, (size_t)lr * hc_D / 2)); CHECK_HIP(hipMalloc(&d_wd_sc, (size_t)lr * hc_D / 16));
        CHECK_HIP(hipMalloc(&d_wu_f4, (size_t)hc_D * lr / 2)); CHECK_HIP(hipMalloc(&d_wu_sc, (size_t)hc_D * lr / 16));
        ink::launch_quantize_bf16_to_nvfp4(d_wd, d_wd_f4, d_wd_sc, lr, hc_D, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(d_wu, d_wu_f4, d_wu_sc, hc_D, lr, nullptr);
        ink::launch_qwen4_hc_rmsnorm_down_silu_inj_nvfp4(
            d_hin, d_hout, d_nw, d_wd_f4, d_wd_sc, d_wi, d_hn_f, d_dn_f, d_inj_f,
            M, hc, D, lr, eps, inv_hc, nullptr, d_sub, d_pinj);
        ink::launch_qwen4_hc_up_mix_nvfp4(d_dn_f, d_wu_f4, d_wu_sc, d_hn_f, d_mix_f, M, hc, D, lr, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("qwen4_hc_nvfp4_up_mix_vs_bf16", read_bf(d_mix_f, M * D), read_bf(d_mix_r, M * D), 2e-1f);

        CHECK_HIP(hipFree(d_hin)); CHECK_HIP(hipFree(d_hout)); CHECK_HIP(hipFree(d_href));
        CHECK_HIP(hipFree(d_sub)); CHECK_HIP(hipFree(d_pinj)); CHECK_HIP(hipFree(d_nw));
        CHECK_HIP(hipFree(d_wd)); CHECK_HIP(hipFree(d_wu)); CHECK_HIP(hipFree(d_wi));
        CHECK_HIP(hipFree(d_hn_f)); CHECK_HIP(hipFree(d_hn_r)); CHECK_HIP(hipFree(d_dn_f)); CHECK_HIP(hipFree(d_dn_r));
        CHECK_HIP(hipFree(d_inj_f)); CHECK_HIP(hipFree(d_inj_r)); CHECK_HIP(hipFree(d_mix_f)); CHECK_HIP(hipFree(d_mix_r));
        CHECK_HIP(hipFree(d_wd_f4)); CHECK_HIP(hipFree(d_wd_sc)); CHECK_HIP(hipFree(d_wu_f4)); CHECK_HIP(hipFree(d_wu_sc));
    }

    // 2. Fused 4-way NVFP4/BF16 GEMV parity
    {
        const int M = 2, K = 2048, N0 = 128, N1 = 64, N2 = 32, N3 = 32;
        auto hx = rand_bf(M * K, 0.5f, 201);
        auto hw0 = rand_bf(N0 * K, 0.2f, 202), hw1 = rand_bf(N1 * K, 0.2f, 203);
        auto hw2 = rand_bf(N2 * K, 0.2f, 204), hw3 = rand_bf(N3 * K, 0.2f, 205);
        __hip_bfloat16 *dx, *dw0, *dw1, *dw2, *dw3, *dy0, *dy1, *dy2, *dy3, *dr0, *dr1, *dr2, *dr3;
        uint8_t *dw0_f4, *dw0_sc, *dw1_f4, *dw1_sc;
        CHECK_HIP(hipMalloc(&dx, M * K * 2));
        CHECK_HIP(hipMalloc(&dw0, N0 * K * 2)); CHECK_HIP(hipMalloc(&dw1, N1 * K * 2));
        CHECK_HIP(hipMalloc(&dw2, N2 * K * 2)); CHECK_HIP(hipMalloc(&dw3, N3 * K * 2));
        CHECK_HIP(hipMalloc(&dy0, M * N0 * 2)); CHECK_HIP(hipMalloc(&dy1, M * N1 * 2));
        CHECK_HIP(hipMalloc(&dy2, M * N2 * 2)); CHECK_HIP(hipMalloc(&dy3, M * N3 * 2));
        CHECK_HIP(hipMalloc(&dr0, M * N0 * 2)); CHECK_HIP(hipMalloc(&dr1, M * N1 * 2));
        CHECK_HIP(hipMalloc(&dr2, M * N2 * 2)); CHECK_HIP(hipMalloc(&dr3, M * N3 * 2));
        CHECK_HIP(hipMalloc(&dw0_f4, N0 * K / 2)); CHECK_HIP(hipMalloc(&dw0_sc, N0 * K / 16));
        CHECK_HIP(hipMalloc(&dw1_f4, N1 * K / 2)); CHECK_HIP(hipMalloc(&dw1_sc, N1 * K / 16));
        CHECK_HIP(hipMemcpy(dx, hx.data(), M * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw0, hw0.data(), N0 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw1, hw1.data(), N1 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw2, hw2.data(), N2 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw3, hw3.data(), N3 * K * 2, hipMemcpyHostToDevice));
        ink::launch_quantize_bf16_to_nvfp4(dw0, dw0_f4, dw0_sc, N0, K, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(dw1, dw1_f4, dw1_sc, N1, K, nullptr);
        ink::launch_nvfp4_gemv(dx, dw0_f4, dw0_sc, dr0, M, N0, K, nullptr);
        ink::launch_nvfp4_gemv(dx, dw1_f4, dw1_sc, dr1, M, N1, K, nullptr);
        ink::launch_bf16_gemv(dx, dw2, dr2, M, N2, K, nullptr);
        ink::launch_bf16_gemv(dx, dw3, dr3, M, N3, K, nullptr);
        ink::launch_qwen4_nvfp4_gemv_4way(
            dx, dw0_f4, dw0_sc, N0, dy0, dw1_f4, dw1_sc, N1, dy1,
            nullptr, nullptr, dw2, N2, dy2, nullptr, nullptr, dw3, N3, dy3, M, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("qwen4_nvfp4_gemv_4way_y0", read_bf(dy0, M * N0), read_bf(dr0, M * N0), 2e-2f);
        check_close("qwen4_nvfp4_gemv_4way_y2", read_bf(dy2, M * N2), read_bf(dr2, M * N2), 2e-2f);
        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw0)); CHECK_HIP(hipFree(dw1)); CHECK_HIP(hipFree(dw2)); CHECK_HIP(hipFree(dw3));
        CHECK_HIP(hipFree(dy0)); CHECK_HIP(hipFree(dy1)); CHECK_HIP(hipFree(dy2)); CHECK_HIP(hipFree(dy3));
        CHECK_HIP(hipFree(dr0)); CHECK_HIP(hipFree(dr1)); CHECK_HIP(hipFree(dr2)); CHECK_HIP(hipFree(dr3));
        CHECK_HIP(hipFree(dw0_f4)); CHECK_HIP(hipFree(dw0_sc)); CHECK_HIP(hipFree(dw1_f4)); CHECK_HIP(hipFree(dw1_sc));
    }

    // 3. FlashDecoding split-16 GQA8 attention parity (dense & sparse)
    {
        const int T = 2, Hq = 16, Hkv = 2, HD = 256, idx_h = 4, idx_d = 128, cr = 4, pos = 260;
        const int max_seq = 512, max_grp = max_seq / cr + 2;
        auto hq = rand_bf(T * Hq * HD, 0.5f, 301);
        auto hg = rand_bf(T * Hq * HD, 0.5f, 302);
        auto hk = rand_bf(max_seq * Hkv * HD, 0.3f, 303);
        auto hv = rand_bf(max_seq * Hkv * HD, 0.3f, 304);
        auto hiq = rand_bf(T * idx_h * idx_d, 0.3f, 305);
        auto hck = rand_bf(max_grp * idx_d, 0.3f, 306);

        __hip_bfloat16 *dq, *dg, *dk, *dv, *diq, *dck, *dout_ref, *dout_sp;
        float *dsc, *dsplit;
        int32_t *dsel, *dpos;
        CHECK_HIP(hipMalloc(&dq, hq.size() * 2)); CHECK_HIP(hipMalloc(&dg, hg.size() * 2));
        CHECK_HIP(hipMalloc(&dk, hk.size() * 2)); CHECK_HIP(hipMalloc(&dv, hv.size() * 2));
        CHECK_HIP(hipMalloc(&diq, hiq.size() * 2)); CHECK_HIP(hipMalloc(&dck, hck.size() * 2));
        CHECK_HIP(hipMalloc(&dout_ref, T * Hq * HD * 2)); CHECK_HIP(hipMalloc(&dout_sp, T * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&dsc, T * max_grp * 4)); CHECK_HIP(hipMalloc(&dsel, T * 64 * 4));
        CHECK_HIP(hipMalloc(&dsplit, T * Hq * 16 * 258 * 4)); CHECK_HIP(hipMalloc(&dpos, 4));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dg, hg.data(), hg.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(diq, hiq.data(), hiq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dck, hck.data(), hck.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dpos, &pos, 4, hipMemcpyHostToDevice));

        // Dense mode (budget=512 >= pos+1)
        ink::launch_qwen4_sparse_attn_dpos(dq, dg, dk, dv, diq, dck, dsc, dsel, dout_ref, T, dpos, max_grp, Hq, Hkv, HD, idx_h, idx_d, cr, 512, nullptr, nullptr);
        ink::launch_qwen4_sparse_attn_dpos(dq, dg, dk, dv, diq, dck, dsc, dsel, dout_sp,  T, dpos, max_grp, Hq, Hkv, HD, idx_h, idx_d, cr, 512, nullptr, dsplit);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("qwen4_flashdecode_split16_dense", read_bf(dout_sp, T * Hq * HD), read_bf(dout_ref, T * Hq * HD), 5e-3f);

        // Sparse mode (budget=64 < pos+1)
        ink::launch_qwen4_sparse_attn_dpos(dq, dg, dk, dv, diq, dck, dsc, dsel, dout_ref, T, dpos, max_grp, Hq, Hkv, HD, idx_h, idx_d, cr, 64, nullptr, nullptr);
        ink::launch_qwen4_sparse_attn_dpos(dq, dg, dk, dv, diq, dck, dsc, dsel, dout_sp,  T, dpos, max_grp, Hq, Hkv, HD, idx_h, idx_d, cr, 64, nullptr, dsplit);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("qwen4_flashdecode_split16_sparse", read_bf(dout_sp, T * Hq * HD), read_bf(dout_ref, T * Hq * HD), 5e-3f);

        CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dg)); CHECK_HIP(hipFree(dk)); CHECK_HIP(hipFree(dv));
        CHECK_HIP(hipFree(diq)); CHECK_HIP(hipFree(dck)); CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_sp));
        CHECK_HIP(hipFree(dsc)); CHECK_HIP(hipFree(dsel)); CHECK_HIP(hipFree(dsplit)); CHECK_HIP(hipFree(dpos));
    }
}

static void test_inkling_mi350x_optimizations(bool is_wave64) {
    auto rand_bf = [](int n, float scale, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-scale, scale);
        std::vector<__hip_bfloat16> v(n);
        for (int i = 0; i < n; ++i) v[i] = h_f2bf(dist(rng));
        return v;
    };
    auto read_bf = [](const __hip_bfloat16* d_ptr, int n) {
        std::vector<__hip_bfloat16> h(n);
        CHECK_HIP(hipMemcpy(h.data(), d_ptr, n * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        std::vector<float> out(n);
        for (int i = 0; i < n; ++i) out[i] = h_bf2f(h[i]);
        return out;
    };

    // 1. launch_bf16_gemv_dual, launch_bf16_gemv_triple, and fused wo+sconv launch_bf16_gemv
    {
        const int M = 1, K = 2304, N1 = 512, N2 = 256, N3 = 256;
        auto hx1 = rand_bf(M * K, 0.5f, 401);
        auto hx2 = rand_bf(M * K, 0.5f, 402);
        auto hx3 = rand_bf(M * K, 0.5f, 403);
        auto hw1 = rand_bf(N1 * K, 0.2f, 404);
        auto hw2 = rand_bf(N2 * K, 0.2f, 405);
        auto hw3 = rand_bf(N3 * K, 0.2f, 406);
        auto hsw = rand_bf(N1 * 4, 0.4f, 407);
        auto hst = rand_bf(3 * N1, 0.5f, 408);

        __hip_bfloat16 *dx1, *dx2, *dx3, *dw1, *dw2, *dw3;
        __hip_bfloat16 *dy1, *dy2, *dy3, *dr1, *dr2, *dr3;
        __hip_bfloat16 *dsw, *dst_f, *dst_r, *dy_sconv_f, *dy_sconv_r;
        CHECK_HIP(hipMalloc(&dx1, M * K * 2)); CHECK_HIP(hipMalloc(&dx2, M * K * 2)); CHECK_HIP(hipMalloc(&dx3, M * K * 2));
        CHECK_HIP(hipMalloc(&dw1, N1 * K * 2)); CHECK_HIP(hipMalloc(&dw2, N2 * K * 2)); CHECK_HIP(hipMalloc(&dw3, N3 * K * 2));
        CHECK_HIP(hipMalloc(&dy1, M * N1 * 2)); CHECK_HIP(hipMalloc(&dy2, M * N2 * 2)); CHECK_HIP(hipMalloc(&dy3, M * N3 * 2));
        CHECK_HIP(hipMalloc(&dr1, M * N1 * 2)); CHECK_HIP(hipMalloc(&dr2, M * N2 * 2)); CHECK_HIP(hipMalloc(&dr3, M * N3 * 2));
        CHECK_HIP(hipMalloc(&dsw, N1 * 4 * 2)); CHECK_HIP(hipMalloc(&dst_f, 3 * N1 * 2)); CHECK_HIP(hipMalloc(&dst_r, 3 * N1 * 2));
        CHECK_HIP(hipMalloc(&dy_sconv_f, M * N1 * 2)); CHECK_HIP(hipMalloc(&dy_sconv_r, M * N1 * 2));

        CHECK_HIP(hipMemcpy(dx1, hx1.data(), M * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dx2, hx2.data(), M * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dx3, hx3.data(), M * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw1, hw1.data(), N1 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw2, hw2.data(), N2 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw3, hw3.data(), N3 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsw, hsw.data(), N1 * 4 * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dst_f, hst.data(), 3 * N1 * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dst_r, hst.data(), 3 * N1 * 2, hipMemcpyHostToDevice));

        ink::launch_bf16_gemv(dx1, dw1, dr1, M, N1, K, nullptr);
        ink::launch_bf16_gemv(dx1, dw2, dr2, M, N2, K, nullptr);
        ink::launch_bf16_gemv_dual(dx1, dw1, dy1, N1, dw2, dy2, N2, M, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_bf16_gemv_dual_y1", read_bf(dy1, M * N1), read_bf(dr1, M * N1), 1e-2f);
        check_close("inkling_bf16_gemv_dual_y2", read_bf(dy2, M * N2), read_bf(dr2, M * N2), 1e-2f);

        ink::launch_bf16_gemv(dx2, dw2, dr2, M, N2, K, nullptr);
        ink::launch_bf16_gemv(dx3, dw3, dr3, M, N3, K, nullptr);
        ink::launch_bf16_gemv_triple(dx1, dw1, dy1, N1, dx2, dw2, dy2, N2, dx3, dw3, dy3, N3, M, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_bf16_gemv_triple_y1", read_bf(dy1, M * N1), read_bf(dr1, M * N1), 1e-2f);
        check_close("inkling_bf16_gemv_triple_y2", read_bf(dy2, M * N2), read_bf(dr2, M * N2), 1e-2f);
        check_close("inkling_bf16_gemv_triple_y3", read_bf(dy3, M * N3), read_bf(dr3, M * N3), 1e-2f);

        ink::launch_sconv_static(dr1, dsw, dst_r, dy_sconv_r, 1, N1, nullptr);
        ink::launch_bf16_gemv(dx1, dw1, dy_sconv_f, M, N1, K, nullptr, dsw, dst_f);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_bf16_gemv_fused_sconv_out", read_bf(dy_sconv_f, N1), read_bf(dy_sconv_r, N1), 2e-2f);
        check_close("inkling_bf16_gemv_fused_sconv_state", read_bf(dst_f, 3 * N1), read_bf(dst_r, 3 * N1), 2e-2f);

        CHECK_HIP(hipFree(dx1)); CHECK_HIP(hipFree(dx2)); CHECK_HIP(hipFree(dx3));
        CHECK_HIP(hipFree(dw1)); CHECK_HIP(hipFree(dw2)); CHECK_HIP(hipFree(dw3));
        CHECK_HIP(hipFree(dy1)); CHECK_HIP(hipFree(dy2)); CHECK_HIP(hipFree(dy3));
        CHECK_HIP(hipFree(dr1)); CHECK_HIP(hipFree(dr2)); CHECK_HIP(hipFree(dr3));
        CHECK_HIP(hipFree(dsw)); CHECK_HIP(hipFree(dst_f)); CHECK_HIP(hipFree(dst_r));
        CHECK_HIP(hipFree(dy_sconv_f)); CHECK_HIP(hipFree(dy_sconv_r));
    }

    // 2. GQA=3 Sub-Warp-8 Split-K Attention (single & batched, local FP8 + global paged BF16)
    {
        const int Hq = 6, Hkv = 2, HD = 128, rel_ext = 256, swa = 256, cap = 512, B = 4, L = 1;
        const int kv_dim = Hkv * HD;
        auto hq = rand_bf(B * Hq * HD, 0.5f, 411);
        auto hrel = rand_bf(B * Hq * rel_ext, 0.2f, 412);
        auto hgate = rand_bf(B * Hq * HD, 0.5f, 413);
        auto hsink = rand_bf(B * Hq, 0.3f, 414);

        // Local FP8 KV pool [B, cap, Hkv, HD] + scales [B, cap, Hkv]
        const int pool_elems = B * cap * kv_dim;
        const int sc_elems = B * cap * Hkv;
        std::vector<uint8_t> hk_fp8(pool_elems), hv_fp8(pool_elems);
        std::vector<float> hk_sc(sc_elems), hv_sc(sc_elems);
        std::mt19937 rng(415);
        std::uniform_int_distribution<int> u8d(0, 120);
        std::uniform_real_distribution<float> scd(0.01f, 0.05f);
        for (int i = 0; i < pool_elems; ++i) {
            hk_fp8[i] = (uint8_t)(u8d(rng) | ((i & 1) << 7));
            hv_fp8[i] = (uint8_t)(u8d(rng) | (((i + 1) & 1) << 7));
        }
        for (int i = 0; i < sc_elems; ++i) {
            hk_sc[i] = scd(rng);
            hv_sc[i] = scd(rng);
        }

        // Global paged BF16 KV pool [num_blocks, 64, kv_dim]
        const int blocks_per_seq = 8;
        const int total_blocks = B * blocks_per_seq;
        auto hk_paged = rand_bf(total_blocks * 64 * kv_dim, 0.3f, 416);
        auto hv_paged = rand_bf(total_blocks * 64 * kv_dim, 0.3f, 417);
        std::vector<int32_t> hbt(total_blocks);
        for (int i = 0; i < total_blocks; ++i) hbt[i] = total_blocks - 1 - i;

        std::vector<int32_t> hslots = {0, 1, 2, 3};
        std::vector<int32_t> hpos = {310, 340, 290, 355};

        __hip_bfloat16 *dq, *drel, *dgate, *dsink, *dk_p, *dv_p, *dout_ref, *dout_sub8;
        uint8_t *dk_fp8, *dv_fp8;
        float *dk_sc, *dv_sc, *dsplit;
        int32_t *dslots, *dpos, *dbt;
        CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
        CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
        CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
        CHECK_HIP(hipMalloc(&dsink, hsink.size() * 2));
        CHECK_HIP(hipMalloc(&dk_fp8, pool_elems));
        CHECK_HIP(hipMalloc(&dv_fp8, pool_elems));
        CHECK_HIP(hipMalloc(&dk_sc, sc_elems * 4));
        CHECK_HIP(hipMalloc(&dv_sc, sc_elems * 4));
        CHECK_HIP(hipMalloc(&dk_p, hk_paged.size() * 2));
        CHECK_HIP(hipMalloc(&dv_p, hv_paged.size() * 2));
        CHECK_HIP(hipMalloc(&dout_ref, B * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&dout_sub8, B * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&dsplit, (size_t)B * Hq * 32 * (HD + 2) * 4));
        CHECK_HIP(hipMalloc(&dslots, B * 4));
        CHECK_HIP(hipMalloc(&dpos, B * 4));
        CHECK_HIP(hipMalloc(&dbt, total_blocks * 4));

        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsink, hsink.data(), hsink.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dk_fp8, hk_fp8.data(), pool_elems, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv_fp8, hv_fp8.data(), pool_elems, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dk_sc, hk_sc.data(), sc_elems * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv_sc, hv_sc.data(), sc_elems * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dk_p, hk_paged.data(), hk_paged.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv_p, hv_paged.data(), hv_paged.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dslots, hslots.data(), B * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dpos, hpos.data(), B * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dbt, hbt.data(), total_blocks * 4, hipMemcpyHostToDevice));

        // Single-sequence T=1 local FP8: split-K sub-warp-8 vs non-split-K
        ink::launch_attention(dq, nullptr, nullptr, drel, dgate, dsink, dout_ref, nullptr,
                              hpos[0], nullptr, 1, cap, true, swa, Hq, Hkv, HD, rel_ext, nullptr,
                              dk_fp8, dv_fp8, dk_sc, dv_sc, nullptr);
        ink::launch_attention(dq, nullptr, nullptr, drel, dgate, dsink, dout_sub8, dsplit,
                              hpos[0], nullptr, 1, cap, true, swa, Hq, Hkv, HD, rel_ext, nullptr,
                              dk_fp8, dv_fp8, dk_sc, dv_sc, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_attn_gqa3_sub8_local_fp8", read_bf(dout_sub8, Hq * HD), read_bf(dout_ref, Hq * HD), 1e-2f);

        // Single-sequence T=4 global paged BF16: split-K sub-warp-8 vs non-split-K
        ink::launch_attention(dq, dk_p, dv_p, drel, dgate, dsink, dout_ref, nullptr,
                              340, nullptr, 4, cap, false, swa, Hq, Hkv, HD, rel_ext, nullptr,
                              nullptr, nullptr, nullptr, nullptr, dbt);
        ink::launch_attention(dq, dk_p, dv_p, drel, dgate, dsink, dout_sub8, dsplit,
                              340, nullptr, 4, cap, false, swa, Hq, Hkv, HD, rel_ext, nullptr,
                              nullptr, nullptr, nullptr, nullptr, dbt);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_attn_gqa3_sub8_global_paged_t4", read_bf(dout_sub8, 4 * Hq * HD), read_bf(dout_ref, 4 * Hq * HD), 1e-2f);

        // Batched B=4 local FP8: split-K sub-warp-8 vs non-split-K
        ink::launch_attention_batched(dq, nullptr, nullptr, drel, dgate, dsink, dout_ref,
                                      dslots, dpos, B, L, cap, true, swa, Hq, Hkv, HD, rel_ext, nullptr,
                                      dk_fp8, dv_fp8, dk_sc, dv_sc, nullptr, 0, nullptr);
        ink::launch_attention_batched(dq, nullptr, nullptr, drel, dgate, dsink, dout_sub8,
                                      dslots, dpos, B, L, cap, true, swa, Hq, Hkv, HD, rel_ext, nullptr,
                                      dk_fp8, dv_fp8, dk_sc, dv_sc, nullptr, 0, dsplit);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_attn_batched_gqa3_sub8_local_fp8", read_bf(dout_sub8, B * Hq * HD), read_bf(dout_ref, B * Hq * HD), 1e-2f);

        // Batched B=4 global paged BF16: split-K sub-warp-8 vs non-split-K
        ink::launch_attention_batched(dq, dk_p, dv_p, drel, dgate, dsink, dout_ref,
                                      dslots, dpos, B, L, cap, false, swa, Hq, Hkv, HD, rel_ext, nullptr,
                                      nullptr, nullptr, nullptr, nullptr, dbt, blocks_per_seq, nullptr);
        ink::launch_attention_batched(dq, dk_p, dv_p, drel, dgate, dsink, dout_sub8,
                                      dslots, dpos, B, L, cap, false, swa, Hq, Hkv, HD, rel_ext, nullptr,
                                      nullptr, nullptr, nullptr, nullptr, dbt, blocks_per_seq, dsplit);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_attn_batched_gqa3_sub8_global_paged", read_bf(dout_sub8, B * Hq * HD), read_bf(dout_ref, B * Hq * HD), 1e-2f);

        CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(drel)); CHECK_HIP(hipFree(dgate)); CHECK_HIP(hipFree(dsink));
        CHECK_HIP(hipFree(dk_fp8)); CHECK_HIP(hipFree(dv_fp8)); CHECK_HIP(hipFree(dk_sc)); CHECK_HIP(hipFree(dv_sc));
        CHECK_HIP(hipFree(dk_p)); CHECK_HIP(hipFree(dv_p)); CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_sub8));
        CHECK_HIP(hipFree(dsplit)); CHECK_HIP(hipFree(dslots)); CHECK_HIP(hipFree(dpos)); CHECK_HIP(hipFree(dbt));
    }

    // 3. launch_qrgs_prep_rel_batched & launch_kv_sconv_prep_local_batched parity (wave64-only kernels)
    if (is_wave64) {
        const int B = 4, L = 1, Hq = 6, Hkv = 2, HD = 128, d_rel = 16, rel_ext = 64, cap = 64;
        const int q_dim = Hq * HD, r_dim = Hq * d_rel, kv_dim = Hkv * HD;
        const int qrgs_dim = 2 * q_dim + r_dim + Hq;
        auto hqrgs = rand_bf(B * qrgs_dim, 0.5f, 421);
        auto hqsc = rand_bf(q_dim, 0.5f, 422);
        auto hrsc = rand_bf(r_dim, 0.5f, 423);
        auto hrelp = rand_bf(d_rel * rel_ext, 0.3f, 424);
        auto hkv = rand_bf(B * 2 * kv_dim, 0.5f, 425);
        auto hwk = rand_bf(kv_dim * 4, 0.3f, 426);
        auto hwv = rand_bf(kv_dim * 4, 0.3f, 427);
        auto hsk = rand_bf(B * 3 * kv_dim, 0.4f, 428);
        auto hsv = rand_bf(B * 3 * kv_dim, 0.4f, 429);
        std::vector<int32_t> hslots = {0, 1, 2, 3};
        std::vector<int32_t> hpos = {5, 17, 33, 61};

        __hip_bfloat16 *dqrgs, *dqsc, *drsc, *drelp, *dq_f, *dg_f, *ds_f, *drel_f;
        __hip_bfloat16 *dq_r, *dr_r, *dg_r, *ds_r;
        __hip_bfloat16 *dkv, *dk_r, *dv_r, *dk_conv_r, *dv_conv_r, *dwk, *dwv;
        __hip_bfloat16 *dsk_f, *dsv_f, *dsk_r, *dsv_r;
        uint8_t *dkc_f, *dvc_f, *dkc_r, *dvc_r;
        float *dksc_f, *dvsc_f, *dksc_r, *dvsc_r;
        int32_t *dslots, *dpos;
        CHECK_HIP(hipMalloc(&dqrgs, hqrgs.size() * 2));
        CHECK_HIP(hipMalloc(&dqsc, q_dim * 2)); CHECK_HIP(hipMalloc(&drsc, r_dim * 2));
        CHECK_HIP(hipMalloc(&drelp, hrelp.size() * 2));
        CHECK_HIP(hipMalloc(&dq_f, B * q_dim * 2)); CHECK_HIP(hipMalloc(&dg_f, B * q_dim * 2));
        CHECK_HIP(hipMalloc(&ds_f, B * Hq * 2)); CHECK_HIP(hipMalloc(&drel_f, B * Hq * rel_ext * 2));
        CHECK_HIP(hipMalloc(&dq_r, B * q_dim * 2)); CHECK_HIP(hipMalloc(&dr_r, B * r_dim * 2));
        CHECK_HIP(hipMalloc(&dg_r, B * q_dim * 2)); CHECK_HIP(hipMalloc(&ds_r, B * Hq * 2));
        CHECK_HIP(hipMalloc(&dkv, hkv.size() * 2));
        CHECK_HIP(hipMalloc(&dk_r, B * kv_dim * 2)); CHECK_HIP(hipMalloc(&dv_r, B * kv_dim * 2));
        CHECK_HIP(hipMalloc(&dk_conv_r, B * kv_dim * 2)); CHECK_HIP(hipMalloc(&dv_conv_r, B * kv_dim * 2));
        CHECK_HIP(hipMalloc(&dwk, hwk.size() * 2)); CHECK_HIP(hipMalloc(&dwv, hwv.size() * 2));
        CHECK_HIP(hipMalloc(&dsk_f, hsk.size() * 2)); CHECK_HIP(hipMalloc(&dsv_f, hsv.size() * 2));
        CHECK_HIP(hipMalloc(&dsk_r, hsk.size() * 2)); CHECK_HIP(hipMalloc(&dsv_r, hsv.size() * 2));
        CHECK_HIP(hipMalloc(&dkc_f, B * cap * kv_dim)); CHECK_HIP(hipMalloc(&dvc_f, B * cap * kv_dim));
        CHECK_HIP(hipMalloc(&dkc_r, B * cap * kv_dim)); CHECK_HIP(hipMalloc(&dvc_r, B * cap * kv_dim));
        CHECK_HIP(hipMalloc(&dksc_f, B * cap * Hkv * 4)); CHECK_HIP(hipMalloc(&dvsc_f, B * cap * Hkv * 4));
        CHECK_HIP(hipMalloc(&dksc_r, B * cap * Hkv * 4)); CHECK_HIP(hipMalloc(&dvsc_r, B * cap * Hkv * 4));
        CHECK_HIP(hipMalloc(&dslots, B * 4)); CHECK_HIP(hipMalloc(&dpos, B * 4));

        CHECK_HIP(hipMemcpy(dqrgs, hqrgs.data(), hqrgs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dqsc, hqsc.data(), q_dim * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(drsc, hrsc.data(), r_dim * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(drelp, hrelp.data(), hrelp.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkv, hkv.data(), hkv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwk, hwk.data(), hwk.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwv, hwv.data(), hwv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsk_f, hsk.data(), hsk.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsv_f, hsv.data(), hsv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsk_r, hsk.data(), hsk.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsv_r, hsv.data(), hsv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(dkc_f, 0, B * cap * kv_dim)); CHECK_HIP(hipMemset(dvc_f, 0, B * cap * kv_dim));
        CHECK_HIP(hipMemset(dkc_r, 0, B * cap * kv_dim)); CHECK_HIP(hipMemset(dvc_r, 0, B * cap * kv_dim));
        CHECK_HIP(hipMemset(dksc_f, 0, B * cap * Hkv * 4)); CHECK_HIP(hipMemset(dvsc_f, 0, B * cap * Hkv * 4));
        CHECK_HIP(hipMemset(dksc_r, 0, B * cap * Hkv * 4)); CHECK_HIP(hipMemset(dvsc_r, 0, B * cap * Hkv * 4));
        CHECK_HIP(hipMemcpy(dslots, hslots.data(), B * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dpos, hpos.data(), B * 4, hipMemcpyHostToDevice));

        // Reference path
        ink::launch_split_qrgs(dqrgs, dq_r, dr_r, dg_r, ds_r, B, q_dim, r_dim, Hq, nullptr);
        ink::launch_split_kv(dkv, dk_r, dv_r, B, kv_dim, nullptr);
        ink::launch_sconv_static_batch_verify(dk_r, dwk, dsk_r, nullptr, dslots, dk_conv_r, B, L, kv_dim, nullptr);
        ink::launch_sconv_static_batch_verify(dv_r, dwv, dsv_r, nullptr, dslots, dv_conv_r, B, L, kv_dim, nullptr);
        ink::launch_attn_prep_batched(dq_r, dk_conv_r, dv_conv_r, dr_r, dqsc, drsc,
                                      nullptr, nullptr, dslots, dpos, B, L, cap, true,
                                      Hq, Hkv, HD, d_rel, 8.0f, 8.0f, 32.0f, 0.1f, 1e-6f, nullptr,
                                      dkc_r, dvc_r, dksc_r, dvsc_r);

        // Fused path
        ink::launch_qrgs_prep_rel_batched(dqrgs, dqsc, drsc, drelp, dq_f, dg_f, ds_f, drel_f,
                                          dpos, B, L, true, Hq, d_rel, rel_ext, 8.0f, 8.0f, 32.0f, 0.1f, nullptr);
        ink::launch_kv_sconv_prep_local_batched(dkv, nullptr, dwk, dsk_f, dwv, dsv_f,
                                                nullptr, nullptr, dslots, dpos, B, cap, Hkv, HD,
                                                8.0f, 1e-6f, nullptr, dkc_f, dvc_f, dksc_f, dvsc_f);
        CHECK_HIP(hipDeviceSynchronize());

        check_close("inkling_qrgs_prep_rel_batched_Q", read_bf(dq_f, B * q_dim), read_bf(dq_r, B * q_dim), 2e-2f);
        check_close("inkling_qrgs_prep_rel_batched_gate", read_bf(dg_f, B * q_dim), read_bf(dg_r, B * q_dim), 1e-3f);
        check_close("inkling_qrgs_prep_rel_batched_sinks", read_bf(ds_f, B * Hq), read_bf(ds_r, B * Hq), 1e-3f);

        // CPU reference for rel_logits = R_prepared @ rel_proj
        auto hr_prep = read_bf(dr_r, B * r_dim);
        std::vector<float> ref_rel(B * Hq * rel_ext, 0.0f);
        for (int th = 0; th < B * Hq; ++th) {
            for (int e = 0; e < rel_ext; ++e) {
                float acc = 0.0f;
                for (int d = 0; d < d_rel; ++d) {
                    acc += hr_prep[th * d_rel + d] * h_bf2f(hrelp[d * rel_ext + e]);
                }
                ref_rel[th * rel_ext + e] = acc;
            }
        }
        check_close("inkling_qrgs_prep_rel_batched_logits", read_bf(drel_f, B * Hq * rel_ext), ref_rel, 3e-2f);
        check_close("inkling_kv_sconv_prep_batched_kstate", read_bf(dsk_f, B * 3 * kv_dim), read_bf(dsk_r, B * 3 * kv_dim), 1e-3f);
        check_close("inkling_kv_sconv_prep_batched_vstate", read_bf(dsv_f, B * 3 * kv_dim), read_bf(dsv_r, B * 3 * kv_dim), 1e-3f);

        std::vector<float> hksc_fg(B * cap * Hkv), hksc_rg(B * cap * Hkv);
        std::vector<uint8_t> hkc_fg(B * cap * kv_dim), hkc_rg(B * cap * kv_dim);
        CHECK_HIP(hipMemcpy(hksc_fg.data(), dksc_f, B * cap * Hkv * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hksc_rg.data(), dksc_r, B * cap * Hkv * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hkc_fg.data(), dkc_f, B * cap * kv_dim, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hkc_rg.data(), dkc_r, B * cap * kv_dim, hipMemcpyDeviceToHost));
        check_close("inkling_kv_sconv_prep_batched_kscale", hksc_fg, hksc_rg, 1e-3f);
        int fp8_mismatch = 0;
        for (size_t i = 0; i < hkc_fg.size(); ++i) {
            if (std::abs((int)hkc_fg[i] - (int)hkc_rg[i]) > 1) ++fp8_mismatch;
        }
        check_true("inkling_kv_sconv_prep_batched_kcache_fp8", fp8_mismatch == 0);

        CHECK_HIP(hipFree(dqrgs)); CHECK_HIP(hipFree(dqsc)); CHECK_HIP(hipFree(drsc)); CHECK_HIP(hipFree(drelp));
        CHECK_HIP(hipFree(dq_f)); CHECK_HIP(hipFree(dg_f)); CHECK_HIP(hipFree(ds_f)); CHECK_HIP(hipFree(drel_f));
        CHECK_HIP(hipFree(dq_r)); CHECK_HIP(hipFree(dr_r)); CHECK_HIP(hipFree(dg_r)); CHECK_HIP(hipFree(ds_r));
        CHECK_HIP(hipFree(dkv)); CHECK_HIP(hipFree(dk_r)); CHECK_HIP(hipFree(dv_r));
        CHECK_HIP(hipFree(dk_conv_r)); CHECK_HIP(hipFree(dv_conv_r)); CHECK_HIP(hipFree(dwk)); CHECK_HIP(hipFree(dwv));
        CHECK_HIP(hipFree(dsk_f)); CHECK_HIP(hipFree(dsv_f)); CHECK_HIP(hipFree(dsk_r)); CHECK_HIP(hipFree(dsv_r));
        CHECK_HIP(hipFree(dkc_f)); CHECK_HIP(hipFree(dvc_f)); CHECK_HIP(hipFree(dkc_r)); CHECK_HIP(hipFree(dvc_r));
        CHECK_HIP(hipFree(dksc_f)); CHECK_HIP(hipFree(dvsc_f)); CHECK_HIP(hipFree(dksc_r)); CHECK_HIP(hipFree(dvsc_r));
        CHECK_HIP(hipFree(dslots)); CHECK_HIP(hipFree(dpos));
    }

    // 4. launch_moe_reduce_topk_bf16 fused sconv + residual add parity
    {
        const int B = 4, D = 512, K = 4;
        auto hy = rand_bf(B * K * D, 0.3f, 431);
        auto hsw = rand_bf(D * 4, 0.3f, 432);
        auto hst = rand_bf(B * 3 * D, 0.4f, 433);
        auto hadd_a = rand_bf(B * D, 0.5f, 434);
        auto hadd_b = rand_bf(B * D, 0.5f, 435);
        std::vector<float> hw(B * K);
        std::vector<int32_t> hinv(B * K);
        for (int i = 0; i < B * K; ++i) {
            hw[i] = 0.25f;
            hinv[i] = (B * K - 1) - i;
        }
        std::vector<int32_t> hslots = {2, 0, 3, 1};

        __hip_bfloat16 *dy, *dsw, *dst_f, *dst_r, *da, *db, *dmid, *dout_f, *dout_r;
        float *dw;
        int32_t *dinv, *dslots;
        CHECK_HIP(hipMalloc(&dy, hy.size() * 2));
        CHECK_HIP(hipMalloc(&dsw, hsw.size() * 2));
        CHECK_HIP(hipMalloc(&dst_f, hst.size() * 2)); CHECK_HIP(hipMalloc(&dst_r, hst.size() * 2));
        CHECK_HIP(hipMalloc(&da, hadd_a.size() * 2)); CHECK_HIP(hipMalloc(&db, hadd_b.size() * 2));
        CHECK_HIP(hipMalloc(&dmid, B * D * 2)); CHECK_HIP(hipMalloc(&dout_f, B * D * 2)); CHECK_HIP(hipMalloc(&dout_r, B * D * 2));
        CHECK_HIP(hipMalloc(&dw, B * K * 4)); CHECK_HIP(hipMalloc(&dinv, B * K * 4)); CHECK_HIP(hipMalloc(&dslots, B * 4));

        CHECK_HIP(hipMemcpy(dy, hy.data(), hy.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsw, hsw.data(), hsw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dst_f, hst.data(), hst.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dst_r, hst.data(), hst.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(da, hadd_a.data(), hadd_a.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(db, hadd_b.data(), hadd_b.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), B * K * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dinv, hinv.data(), B * K * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dslots, hslots.data(), B * 4, hipMemcpyHostToDevice));

        ink::launch_moe_reduce_topk_bf16(dy, dinv, dmid, B, D, K, nullptr);
        ink::launch_sconv_static_batch_verify(dmid, dsw, dst_r, nullptr, dslots, dout_r, B, 1, D, nullptr, da, db);
        ink::launch_moe_reduce_topk_bf16(dy, dinv, dout_f, B, D, K, nullptr, dsw, dst_f, dslots, da, db);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_moe_reduce_fused_sconv_out", read_bf(dout_f, B * D), read_bf(dout_r, B * D), 2e-2f);
        check_close("inkling_moe_reduce_fused_sconv_state", read_bf(dst_f, B * 3 * D), read_bf(dst_r, B * 3 * D), 1e-2f);

        CHECK_HIP(hipFree(dy)); CHECK_HIP(hipFree(dsw)); CHECK_HIP(hipFree(dst_f)); CHECK_HIP(hipFree(dst_r));
        CHECK_HIP(hipFree(da)); CHECK_HIP(hipFree(db)); CHECK_HIP(hipFree(dmid));
        CHECK_HIP(hipFree(dout_f)); CHECK_HIP(hipFree(dout_r));
        CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dinv)); CHECK_HIP(hipFree(dslots));
    }

    // 5. Sub-Warp-8 DFlash2 block attention parity (head_dim=128) vs CPU reference
    {
        const int L_blk = 8, Hq = 6, Hkv = 2, HD = 128, cap = 256, pos_start = 180, window = 128;
        const int kv_dim = Hkv * HD;
        auto hq = rand_bf(L_blk * Hq * HD, 0.5f, 441);
        auto hkb = rand_bf(L_blk * kv_dim, 0.4f, 442);
        auto hvb = rand_bf(L_blk * kv_dim, 0.4f, 443);
        auto hkc = rand_bf(cap * kv_dim, 0.4f, 444);
        auto hvc = rand_bf(cap * kv_dim, 0.4f, 445);

        std::vector<float> ref(L_blk * Hq * HD, 0.0f);
        const float scale = 1.0f / std::sqrt((float)HD);
        const int gqa = Hq / Hkv;
        for (int t = 0; t < L_blk; ++t) {
            const int q_pos = pos_start + t;
            const int ctx_start = std::max(0, q_pos + 1 - window);
            const int ctx_len = pos_start - ctx_start;
            const int total_kv = ctx_len + L_blk;
            for (int h = 0; h < Hq; ++h) {
                int kh = h / gqa;
                std::vector<float> scores(total_kv);
                float mx = -1e30f;
                for (int s = 0; s < total_kv; ++s) {
                    const __hip_bfloat16* kvec = (s < ctx_len)
                        ? &hkc[((ctx_start + s) % cap) * kv_dim + kh * HD]
                        : &hkb[(s - ctx_len) * kv_dim + kh * HD];
                    float dot = 0.0f;
                    for (int d = 0; d < HD; ++d) {
                        dot += h_bf2f(hq[(t * Hq + h) * HD + d]) * h_bf2f(kvec[d]);
                    }
                    scores[s] = dot * scale;
                    if (scores[s] > mx) mx = scores[s];
                }
                float denom = 0.0f;
                for (int s = 0; s < total_kv; ++s) {
                    scores[s] = std::exp(scores[s] - mx);
                    denom += scores[s];
                }
                for (int d = 0; d < HD; ++d) {
                    float acc = 0.0f;
                    for (int s = 0; s < total_kv; ++s) {
                        const __hip_bfloat16* vvec = (s < ctx_len)
                            ? &hvc[((ctx_start + s) % cap) * kv_dim + kh * HD]
                            : &hvb[(s - ctx_len) * kv_dim + kh * HD];
                        acc += scores[s] * h_bf2f(vvec[d]);
                    }
                    ref[(t * Hq + h) * HD + d] = acc / denom;
                }
            }
        }

        __hip_bfloat16 *dq, *dkb, *dvb, *dkc, *dvc, *dout;
        CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
        CHECK_HIP(hipMalloc(&dkb, hkb.size() * 2)); CHECK_HIP(hipMalloc(&dvb, hvb.size() * 2));
        CHECK_HIP(hipMalloc(&dkc, hkc.size() * 2)); CHECK_HIP(hipMalloc(&dvc, hvc.size() * 2));
        CHECK_HIP(hipMalloc(&dout, L_blk * Hq * HD * 2));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkb, hkb.data(), hkb.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dvb, hvb.data(), hvb.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkc, hkc.data(), hkc.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dvc, hvc.data(), hvc.size() * 2, hipMemcpyHostToDevice));

        ink::launch_dflash2_block_attn(dq, dkb, dvb, dkc, dvc, dout,
                                       pos_start, L_blk, cap, window, Hq, Hkv, HD, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_dflash2_block_attn_sub8", read_bf(dout, L_blk * Hq * HD), ref, 2e-2f);

        CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dkb)); CHECK_HIP(hipFree(dvb));
        CHECK_HIP(hipFree(dkc)); CHECK_HIP(hipFree(dvc)); CHECK_HIP(hipFree(dout));
    }
}

static void test_qwen4_rocm_batch_concurrency_parity(bool is_gfx950) {
    auto rand_bf = [](size_t n, float scale, uint32_t seed) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-scale, scale);
        std::vector<__hip_bfloat16> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = h_f2bf(dist(rng));
        return v;
    };
    auto read_bf = [](const __hip_bfloat16* d, size_t n) {
        std::vector<__hip_bfloat16> h(n);
        CHECK_HIP(hipMemcpy(h.data(), d, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> f(n);
        for (size_t i = 0; i < n; ++i) f[i] = h_bf2f(h[i]);
        return f;
    };

    // 1. Batched GQA8 adaptive split-K FlashDecoding (8-pos tile + exp2f) vs scalar reference
    {
        const int B = 8, L = 1, Hq = 16, Hkv = 2, HD = 256, max_seq = 384;
        auto hq = rand_bf(B * Hq * HD, 0.4f, 901);
        auto hg = rand_bf(B * Hq * HD, 0.4f, 902);
        std::vector<int32_t> hpos(B);
        for (int b = 0; b < B; ++b) hpos[b] = 120 + b * 19;

        std::vector<__hip_bfloat16*> hk_ptrs(B), hv_ptrs(B);
        for (int b = 0; b < B; ++b) {
            auto hk = rand_bf(max_seq * Hkv * HD, 0.25f, 910 + b);
            auto hv = rand_bf(max_seq * Hkv * HD, 0.25f, 920 + b);
            CHECK_HIP(hipMalloc(&hk_ptrs[b], hk.size() * 2));
            CHECK_HIP(hipMalloc(&hv_ptrs[b], hv.size() * 2));
            CHECK_HIP(hipMemcpy(hk_ptrs[b], hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(hv_ptrs[b], hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
        }
        __hip_bfloat16 **dk_ptrs, **dv_ptrs;
        __hip_bfloat16 *dq, *dg, *dout_ref, *dout_sp;
        int32_t* dpos;
        float* dsplit;
        CHECK_HIP(hipMalloc(&dk_ptrs, B * sizeof(__hip_bfloat16*)));
        CHECK_HIP(hipMalloc(&dv_ptrs, B * sizeof(__hip_bfloat16*)));
        CHECK_HIP(hipMemcpy(dk_ptrs, hk_ptrs.data(), B * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv_ptrs, hv_ptrs.data(), B * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
        CHECK_HIP(hipMalloc(&dg, hg.size() * 2));
        CHECK_HIP(hipMalloc(&dout_ref, B * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&dout_sp, B * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&dpos, B * 4));
        CHECK_HIP(hipMalloc(&dsplit, (size_t)B * 16 * Hq * 258 * 4));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dg, hg.data(), hg.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dpos, hpos.data(), B * 4, hipMemcpyHostToDevice));

        ink::launch_qwen4_dense_attn_batch(dq, dg, dk_ptrs, dv_ptrs, dout_ref, B, L, dpos, Hq, Hkv, HD, nullptr, nullptr, 0);
        ink::launch_qwen4_dense_attn_batch(dq, dg, dk_ptrs, dv_ptrs, dout_sp,  B, L, dpos, Hq, Hkv, HD, nullptr, dsplit, B * 16);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("qwen4_dense_attn_batch_gqa8_split", read_bf(dout_sp, B * Hq * HD), read_bf(dout_ref, B * Hq * HD), 8e-3f);

        for (int b = 0; b < B; ++b) { CHECK_HIP(hipFree(hk_ptrs[b])); CHECK_HIP(hipFree(hv_ptrs[b])); }
        CHECK_HIP(hipFree(dk_ptrs)); CHECK_HIP(hipFree(dv_ptrs)); CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dg));
        CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_sp)); CHECK_HIP(hipFree(dpos)); CHECK_HIP(hipFree(dsplit));
    }

    // 2. Batched L=1 vec4 Gated DeltaNet + strided ab_stride parity vs CPU reference
    {
        const int B = 4, Hk = 2, Hv = 4, HD = 128;
        const int key_dim = Hk * HD, val_dim = Hv * HD, qkv_dim = 2 * key_dim + val_dim;
        const int ab_stride = 64;
        auto hqkv = rand_bf(B * qkv_dim, 0.3f, 931);
        auto hab  = rand_bf(B * ab_stride, 0.3f, 932);
        auto hA   = rand_bf(Hv, 0.5f, 933);
        auto hdt  = rand_bf(Hv, 0.3f, 934);
        std::vector<std::vector<float>> hS_init(B, std::vector<float>(Hv * HD * HD));
        std::mt19937 rng(935);
        std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
        for (int b = 0; b < B; ++b) for (auto& v : hS_init[b]) v = dist(rng);

        // CPU reference
        std::vector<float> ref_out(B * val_dim, 0.0f);
        auto hS_ref = hS_init;
        for (int b = 0; b < B; ++b) {
            for (int hv = 0; hv < Hv; ++hv) {
                int hk = hv / (Hv / Hk);
                float q[128], k[128], qss = 0.0f, kss = 0.0f;
                for (int i = 0; i < 128; ++i) {
                    q[i] = h_bf2f(hqkv[b * qkv_dim + hk * 128 + i]);
                    k[i] = h_bf2f(hqkv[b * qkv_dim + key_dim + hk * 128 + i]);
                    qss += q[i] * q[i]; kss += k[i] * k[i];
                }
                float qn = 1.0f / std::sqrt(qss + 1e-6f) / std::sqrt(128.0f);
                float kn = 1.0f / std::sqrt(kss + 1e-6f);
                for (int i = 0; i < 128; ++i) { q[i] *= qn; k[i] *= kn; }
                float a_v = h_bf2f(hab[b * ab_stride + hv]);
                float b_v = h_bf2f(hab[b * ab_stride + Hv + hv]);
                float beta = 1.0f / (1.0f + std::exp(-b_v));
                float sp = (a_v + h_bf2f(hdt[hv]) > 20.0f) ? (a_v + h_bf2f(hdt[hv])) : std::log1p(std::exp(a_v + h_bf2f(hdt[hv])));
                float decay = std::exp(-std::exp(h_bf2f(hA[hv])) * sp);
                float* S = hS_ref[b].data() + hv * 128 * 128;
                for (int j = 0; j < 128; ++j) {
                    float kv = 0.0f;
                    for (int i = 0; i < 128; ++i) { S[i * 128 + j] *= decay; kv += S[i * 128 + j] * k[i]; }
                    float v_j = h_bf2f(hqkv[b * qkv_dim + 2 * key_dim + hv * 128 + j]);
                    float delta = (v_j - kv) * beta;
                    float oj = 0.0f;
                    for (int i = 0; i < 128; ++i) { S[i * 128 + j] += k[i] * delta; oj += S[i * 128 + j] * q[i]; }
                    ref_out[b * val_dim + hv * 128 + j] = h_bf2f(h_f2bf(oj));
                }
            }
        }

        __hip_bfloat16 *dqkv, *dab, *dA, *ddt, *dout;
        std::vector<float*> hs_ptrs(B);
        for (int b = 0; b < B; ++b) {
            CHECK_HIP(hipMalloc(&hs_ptrs[b], hS_init[b].size() * 4));
            CHECK_HIP(hipMemcpy(hs_ptrs[b], hS_init[b].data(), hS_init[b].size() * 4, hipMemcpyHostToDevice));
        }
        float** ds_ptrs;
        CHECK_HIP(hipMalloc(&ds_ptrs, B * sizeof(float*)));
        CHECK_HIP(hipMemcpy(ds_ptrs, hs_ptrs.data(), B * sizeof(float*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMalloc(&dqkv, hqkv.size() * 2));
        CHECK_HIP(hipMalloc(&dab, hab.size() * 2));
        CHECK_HIP(hipMalloc(&dA, hA.size() * 2));
        CHECK_HIP(hipMalloc(&ddt, hdt.size() * 2));
        CHECK_HIP(hipMalloc(&dout, B * val_dim * 2));
        CHECK_HIP(hipMemcpy(dqkv, hqkv.data(), hqkv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dab, hab.data(), hab.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dA, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddt, hdt.data(), hdt.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_gated_delta_rule_batch(
            dqkv, dab, dab + Hv, dA, ddt, ds_ptrs, dout, B, 1, Hk, Hv, HD, nullptr, nullptr, ab_stride);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("qwen4_gated_delta_rule_batch_l1_vec4", read_bf(dout, B * val_dim), ref_out, 1e-2f);

        for (int b = 0; b < B; ++b) CHECK_HIP(hipFree(hs_ptrs[b]));
        CHECK_HIP(hipFree(ds_ptrs)); CHECK_HIP(hipFree(dqkv)); CHECK_HIP(hipFree(dab));
        CHECK_HIP(hipFree(dA)); CHECK_HIP(hipFree(ddt)); CHECK_HIP(hipFree(dout));
    }

    // 3. Fused router_and_shared_swiglu (E=256 fast path) + split_4way parity
    {
        const int T = 8, E = 256, K = 8, sh_inter = 64, stride = (E + 2 * sh_inter + 1 + 15) & ~15;
        auto hst = rand_bf(T * stride, 2.0f, 941);
        __hip_bfloat16 *dst, *dact, *dgl, *drot;
        int32_t *dids, *dids_ref;
        float *dwts, *dwts_ref;
        CHECK_HIP(hipMalloc(&dst, hst.size() * 2));
        CHECK_HIP(hipMalloc(&dact, T * sh_inter * 2));
        CHECK_HIP(hipMalloc(&dgl, T * 2));
        CHECK_HIP(hipMalloc(&drot, T * E * 2));
        CHECK_HIP(hipMalloc(&dids, T * K * 4));
        CHECK_HIP(hipMalloc(&dids_ref, T * K * 4));
        CHECK_HIP(hipMalloc(&dwts, T * K * 4));
        CHECK_HIP(hipMalloc(&dwts_ref, T * K * 4));
        CHECK_HIP(hipMemcpy(dst, hst.data(), hst.size() * 2, hipMemcpyHostToDevice));
        std::vector<__hip_bfloat16> hrot(T * E);
        for (int t = 0; t < T; ++t) for (int e = 0; e < E; ++e) hrot[t * E + e] = hst[t * stride + e];
        CHECK_HIP(hipMemcpy(drot, hrot.data(), hrot.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_router_and_shared_swiglu(dst, dids, dwts, dact, dgl, T, E, K, true, sh_inter, stride, nullptr);
        ink::launch_qwen4_moe_router(drot, dids_ref, dwts_ref, T, E, K, true, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<int32_t> hids(T * K), hids_ref(T * K);
        std::vector<float> hwts(T * K), hwts_ref(T * K);
        CHECK_HIP(hipMemcpy(hids.data(), dids, T * K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hids_ref.data(), dids_ref, T * K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hwts.data(), dwts, T * K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hwts_ref.data(), dwts_ref, T * K * 4, hipMemcpyDeviceToHost));
        check_true("qwen4_router_shared_swiglu_e256_ids", hids == hids_ref);
        check_close("qwen4_router_shared_swiglu_e256_wts", hwts, hwts_ref, 1e-4f);

        CHECK_HIP(hipFree(dst)); CHECK_HIP(hipFree(dact)); CHECK_HIP(hipFree(dgl)); CHECK_HIP(hipFree(drot));
        CHECK_HIP(hipFree(dids)); CHECK_HIP(hipFree(dids_ref)); CHECK_HIP(hipFree(dwts)); CHECK_HIP(hipFree(dwts_ref));
    }

    if (!is_gfx950) return;

    // 4. gfx950 MFMA HC down_silu_inj (split_k=8) + HC up_mix parity vs CPU reference
    {
        const int T = 16, hc = 4, D = 256, hc_D = hc * D, lowrank = 64;
        const int n_pad = (lowrank + hc + 15) & ~15; // 80
        auto hhn = rand_bf(T * hc_D, 0.3f, 951);
        auto hwd = rand_bf(n_pad * hc_D, 0.1f, 952);
        auto hwu = rand_bf(hc_D * lowrank, 0.1f, 953);

        // CPU reference
        std::vector<float> ref_down(T * lowrank), ref_inj(T * hc), ref_mix(T * D);
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < lowrank + hc; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < hc_D; ++k) acc += h_bf2f(hhn[t * hc_D + k]) * h_bf2f(hwd[c * hc_D + k]);
                if (c < lowrank) {
                    float v = h_bf2f(h_f2bf(acc)) * (1.0f / hc);
                    ref_down[t * lowrank + c] = h_bf2f(h_f2bf(v / (1.0f + std::exp(-v))));
                } else {
                    ref_inj[t * hc + (c - lowrank)] = h_bf2f(h_f2bf(acc));
                }
            }
            for (int d = 0; d < D; ++d) {
                float sum = 0.0f;
                for (int s = 0; s < hc; ++s) {
                    float acc = 0.0f;
                    for (int k = 0; k < lowrank; ++k) acc += ref_down[t * lowrank + k] * h_bf2f(hwu[(s * D + d) * lowrank + k]);
                    sum += (1.0f / (1.0f + std::exp(-acc))) * h_bf2f(hhn[(t * hc + s) * D + d]);
                }
                ref_mix[t * D + d] = h_bf2f(h_f2bf(sum * 0.25f));
            }
        }

        __hip_bfloat16 *dhn, *dwd, *dwd_swz, *dwu, *dwu_swz, *dhc_down, *dhc_inj, *dmix;
        float* dpart;
        CHECK_HIP(hipMalloc(&dhn, hhn.size() * 2));
        CHECK_HIP(hipMalloc(&dwd, hwd.size() * 2));
        CHECK_HIP(hipMalloc(&dwd_swz, hwd.size() * 2));
        CHECK_HIP(hipMalloc(&dwu, hwu.size() * 2));
        CHECK_HIP(hipMalloc(&dwu_swz, hwu.size() * 2));
        CHECK_HIP(hipMalloc(&dhc_down, T * lowrank * 2));
        CHECK_HIP(hipMalloc(&dhc_inj, T * hc * 2));
        CHECK_HIP(hipMalloc(&dmix, T * D * 2));
        CHECK_HIP(hipMalloc(&dpart, (size_t)8 * T * n_pad * 4));
        CHECK_HIP(hipMemcpy(dhn, hhn.data(), hhn.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwd, hwd.data(), hwd.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwu, hwu.data(), hwu.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_swizzle_bf16_mfma(dwd, dwd_swz, n_pad, hc_D, nullptr);
        ink::launch_qwen4_swizzle_bf16_mfma(dwu, dwu_swz, hc_D, lowrank, nullptr);
        ink::launch_qwen4_hc_down_silu_inj_mfma(dhn, dwd_swz, dpart, dhc_down, dhc_inj, T, hc, D, lowrank, 1.0f / hc, nullptr);
        ink::launch_qwen4_hc_up_mix_mfma(dhc_down, dwu_swz, dhn, dmix, T, hc, D, lowrank, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        check_close("qwen4_hc_down_silu_inj_mfma_down", read_bf(dhc_down, T * lowrank), ref_down, 3e-2f);
        check_close("qwen4_hc_down_silu_inj_mfma_inj", read_bf(dhc_inj, T * hc), ref_inj, 3e-2f);
        check_close("qwen4_hc_up_mix_mfma", read_bf(dmix, T * D), ref_mix, 3e-2f);

        CHECK_HIP(hipFree(dhn)); CHECK_HIP(hipFree(dwd)); CHECK_HIP(hipFree(dwd_swz));
        CHECK_HIP(hipFree(dwu)); CHECK_HIP(hipFree(dwu_swz)); CHECK_HIP(hipFree(dhc_down));
        CHECK_HIP(hipFree(dhc_inj)); CHECK_HIP(hipFree(dmix)); CHECK_HIP(hipFree(dpart));
    }

    // 5. gfx950 Pre-Swizzled Direct-Register MFMA Grouped NVFP4 MoE + Fused Shared Down parity
    {
        const int T = 16, E = 16, D = 256, inter = 64, sh_inter = 64, K = 4, hc = 4;
        auto hx = rand_bf(T * D, 0.3f, 961);
        auto hsh_act = rand_bf(T * sh_inter, 0.3f, 962);
        auto hsh_w = rand_bf(D * sh_inter, 0.1f, 963);
        auto hsh_gl = rand_bf(T, 0.5f, 964);
        auto hhyper_init = rand_bf(T * hc * D, 0.3f, 965);
        auto hhc_inj = rand_bf(T * hc, 0.5f, 966);

        std::mt19937 rng(967);
        std::vector<int32_t> hids(T * K);
        std::vector<float> hwts(T * K);
        for (int t = 0; t < T; ++t) {
            float ws = 0.0f;
            for (int k = 0; k < K; ++k) {
                hids[t * K + k] = (t * 3 + k * 5) % E;
                hwts[t * K + k] = 0.1f * (k + 1);
                ws += hwts[t * K + k];
            }
            for (int k = 0; k < K; ++k) hwts[t * K + k] /= ws;
        }
        auto hwg_bf = rand_bf(E * inter * D, 0.2f, 968);
        auto hwu_bf = rand_bf(E * inter * D, 0.2f, 969);
        auto hwd_bf = rand_bf(E * D * inter, 0.2f, 970);
        std::vector<float> hgs(E, 1.0f);

        __hip_bfloat16 *dx, *dwg_bf, *dwu_bf, *dwd_bf, *dact, *ddown_s, *dout_ref, *dout_new;
        __hip_bfloat16 *dsh_act, *dsh_w, *dsh_w_swz, *dsh_gl, *dhyper, *dhc_inj;
        uint8_t *dwg, *dwg_sc, *dwu, *dwu_sc, *dwd, *dwd_sc, *dwgu_swz, *dwgu_sc_swz, *dwd_swz, *dwd_sc_swz;
        float *dgs, *dwts;
        int32_t *dids, *doff, *dsorted, *dtk2s, *dtiles;

        CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dwg_bf, hwg_bf.size() * 2));
        CHECK_HIP(hipMalloc(&dwu_bf, hwu_bf.size() * 2));
        CHECK_HIP(hipMalloc(&dwd_bf, hwd_bf.size() * 2));
        CHECK_HIP(hipMalloc(&dwg, (size_t)E * inter * D / 2));
        CHECK_HIP(hipMalloc(&dwg_sc, (size_t)E * inter * D / 16));
        CHECK_HIP(hipMalloc(&dwu, (size_t)E * inter * D / 2));
        CHECK_HIP(hipMalloc(&dwu_sc, (size_t)E * inter * D / 16));
        CHECK_HIP(hipMalloc(&dwd, (size_t)E * D * inter / 2));
        CHECK_HIP(hipMalloc(&dwd_sc, (size_t)E * D * inter / 16));
        CHECK_HIP(hipMalloc(&dwgu_swz, (size_t)E * inter * D));
        CHECK_HIP(hipMalloc(&dwgu_sc_swz, (size_t)E * inter * D / 8));
        CHECK_HIP(hipMalloc(&dwd_swz, (size_t)E * D * inter / 2));
        CHECK_HIP(hipMalloc(&dwd_sc_swz, (size_t)E * D * inter / 16));
        CHECK_HIP(hipMalloc(&dgs, E * 4));
        CHECK_HIP(hipMalloc(&dids, T * K * 4));
        CHECK_HIP(hipMalloc(&dwts, T * K * 4));
        CHECK_HIP(hipMalloc(&doff, (E + 1) * 4));
        CHECK_HIP(hipMalloc(&dsorted, T * K * 4));
        CHECK_HIP(hipMalloc(&dtk2s, T * K * 4));
        CHECK_HIP(hipMalloc(&dtiles, (1 + 3 * T * K) * 4));
        CHECK_HIP(hipMalloc(&dact, T * K * inter * 2));
        CHECK_HIP(hipMalloc(&ddown_s, T * K * D * 2));
        CHECK_HIP(hipMalloc(&dout_ref, T * D * 2));
        CHECK_HIP(hipMalloc(&dout_new, T * D * 2));
        CHECK_HIP(hipMalloc(&dsh_act, hsh_act.size() * 2));
        CHECK_HIP(hipMalloc(&dsh_w, hsh_w.size() * 2));
        CHECK_HIP(hipMalloc(&dsh_w_swz, hsh_w.size() * 2));
        CHECK_HIP(hipMalloc(&dsh_gl, hsh_gl.size() * 2));
        CHECK_HIP(hipMalloc(&dhyper, hhyper_init.size() * 2));
        CHECK_HIP(hipMalloc(&dhc_inj, hhc_inj.size() * 2));

        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwg_bf, hwg_bf.data(), hwg_bf.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwu_bf, hwu_bf.data(), hwu_bf.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwd_bf, hwd_bf.data(), hwd_bf.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dgs, hgs.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dids, hids.data(), T * K * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwts, hwts.data(), T * K * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsh_act, hsh_act.data(), hsh_act.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsh_w, hsh_w.data(), hsh_w.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsh_gl, hsh_gl.data(), hsh_gl.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dhyper, hhyper_init.data(), hhyper_init.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dhc_inj, hhc_inj.data(), hhc_inj.size() * 2, hipMemcpyHostToDevice));

        ink::launch_quantize_bf16_to_nvfp4(dwg_bf, dwg, dwg_sc, E * inter, D, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(dwu_bf, dwu, dwu_sc, E * inter, D, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(dwd_bf, dwd, dwd_sc, E * D, inter, nullptr);
        ink::launch_qwen4_swizzle_nvfp4_gu_mfma(dwg, dwg_sc, dwu, dwu_sc, dwgu_swz, dwgu_sc_swz, E, inter, D, nullptr);
        ink::launch_qwen4_swizzle_nvfp4_mfma(dwd, dwd_sc, dwd_swz, dwd_sc_swz, E, D, inter, nullptr);
        ink::launch_qwen4_swizzle_bf16_mfma(dsh_w, dsh_w_swz, D, sh_inter, nullptr);

        // Reference: launch_qwen4_moe_nvfp4 + CPU shared_down + sigmoid(glogit)
        ink::launch_qwen4_moe_nvfp4(
            dx, dids, dwts, dwg, dwg_sc, dgs, dwu, dwu_sc, dgs, dwd, dwd_sc, dgs,
            dact, dout_ref, T, D, inter, K, nullptr, 0, E);
        ink::launch_qwen4_moe_nvfp4_grouped_bm16(
            dx, dids, dwts, dwgu_swz, dwgu_sc_swz, dgs, dgs, dwd_swz, dwd_sc_swz, dgs,
            doff, dsorted, dtk2s, dtiles, dact, ddown_s, dout_new,
            nullptr, dsh_gl, dhyper, dhc_inj, hc,
            T, E, D, inter, K, nullptr, 0, E, dsh_act, dsh_w_swz, sh_inter);
        CHECK_HIP(hipDeviceSynchronize());

        auto ref_routed = read_bf(dout_ref, T * D);
        std::vector<float> ref_total(T * D);
        for (int t = 0; t < T; ++t) {
            float g = 1.0f / (1.0f + std::exp(-h_bf2f(hsh_gl[t])));
            for (int d = 0; d < D; ++d) {
                float sh = 0.0f;
                for (int k = 0; k < sh_inter; ++k) sh += h_bf2f(hsh_act[t * sh_inter + k]) * h_bf2f(hsh_w[d * sh_inter + k]);
                ref_total[t * D + d] = h_bf2f(h_f2bf(ref_routed[t * D + d] + g * h_bf2f(h_f2bf(sh))));
            }
        }
        check_close("qwen4_moe_nvfp4_grouped_bm16_fused_shared", read_bf(dout_new, T * D), ref_total, 5e-2f);

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dwg_bf)); CHECK_HIP(hipFree(dwu_bf)); CHECK_HIP(hipFree(dwd_bf));
        CHECK_HIP(hipFree(dwg)); CHECK_HIP(hipFree(dwg_sc)); CHECK_HIP(hipFree(dwu)); CHECK_HIP(hipFree(dwu_sc));
        CHECK_HIP(hipFree(dwd)); CHECK_HIP(hipFree(dwd_sc)); CHECK_HIP(hipFree(dwgu_swz)); CHECK_HIP(hipFree(dwgu_sc_swz));
        CHECK_HIP(hipFree(dwd_swz)); CHECK_HIP(hipFree(dwd_sc_swz)); CHECK_HIP(hipFree(dgs));
        CHECK_HIP(hipFree(dids)); CHECK_HIP(hipFree(dwts)); CHECK_HIP(hipFree(doff));
        CHECK_HIP(hipFree(dsorted)); CHECK_HIP(hipFree(dtk2s)); CHECK_HIP(hipFree(dtiles));
        CHECK_HIP(hipFree(dact)); CHECK_HIP(hipFree(ddown_s)); CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_new));
        CHECK_HIP(hipFree(dsh_act)); CHECK_HIP(hipFree(dsh_w)); CHECK_HIP(hipFree(dsh_w_swz));
        CHECK_HIP(hipFree(dsh_gl)); CHECK_HIP(hipFree(dhyper)); CHECK_HIP(hipFree(dhc_inj));
    }
}

static void test_qwen4_rocm_90pct_climb_parity(bool is_gfx950) {
    if (!is_gfx950) return;
    std::mt19937 rng(9090);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    auto read_bf = [](const __hip_bfloat16* d_ptr, size_t n) {
        std::vector<__hip_bfloat16> h(n);
        CHECK_HIP(hipMemcpy(h.data(), d_ptr, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> f(n);
        for (size_t i = 0; i < n; ++i) f[i] = h_bf2f(h[i]);
        return f;
    };

    // 1. Fused L=1 batched DeltaNet (B=4 2-kernel NT path AND B=18 1-kernel contiguous+NT path) + c=1 2-kernel NT path
    for (int B : {1, 4, 18}) {
        const int kh = 4, vh = 8, d = 128, ksize = 4;
        const int key_dim = kh * d, val_dim = vh * d, qkv_dim = 2 * key_dim + val_dim;
        const int in_stride = qkv_dim + val_dim + 2 * vh;
        const float eps = 1e-6f;
        std::vector<__hip_bfloat16> h_in(B * in_stride), h_cw(qkv_dim * 4), h_A(vh), h_dt(vh), h_nw(d);
        for (auto& v : h_in) v = h_f2bf(dist(rng));
        for (auto& v : h_cw) v = h_f2bf(dist(rng));
        for (auto& v : h_A)  v = h_f2bf(dist(rng));
        for (auto& v : h_dt) v = h_f2bf(dist(rng));
        for (auto& v : h_nw) v = h_f2bf(1.0f + dist(rng));

        std::vector<__hip_bfloat16> h_cs(B * 3 * qkv_dim);
        std::vector<float> h_ssm(B * vh * d * d);
        for (auto& v : h_cs)  v = h_f2bf(dist(rng));
        for (auto& v : h_ssm) v = dist(rng) * 0.25f;

        __hip_bfloat16 *d_in, *d_cw, *d_A, *d_dt, *d_nw, *d_conv_tmp, *d_out_ref, *d_out_new;
        __hip_bfloat16 *d_cs_ref, *d_cs_new;
        float *d_ssm_ref, *d_ssm_new, *d_qk_scr;
        CHECK_HIP(hipMalloc(&d_in, h_in.size() * 2));
        CHECK_HIP(hipMalloc(&d_cw, h_cw.size() * 2));
        CHECK_HIP(hipMalloc(&d_A, h_A.size() * 2));
        CHECK_HIP(hipMalloc(&d_dt, h_dt.size() * 2));
        CHECK_HIP(hipMalloc(&d_nw, h_nw.size() * 2));
        CHECK_HIP(hipMalloc(&d_conv_tmp, B * qkv_dim * 2));
        CHECK_HIP(hipMalloc(&d_out_ref, B * val_dim * 2));
        CHECK_HIP(hipMalloc(&d_out_new, B * val_dim * 2));
        CHECK_HIP(hipMalloc(&d_cs_ref, h_cs.size() * 2));
        CHECK_HIP(hipMalloc(&d_cs_new, h_cs.size() * 2));
        CHECK_HIP(hipMalloc(&d_ssm_ref, h_ssm.size() * 4));
        CHECK_HIP(hipMalloc(&d_ssm_new, h_ssm.size() * 4));
        CHECK_HIP(hipMalloc(&d_qk_scr, (size_t)B * 2 * key_dim * 4));
        CHECK_HIP(hipMemcpy(d_in, h_in.data(), h_in.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cw, h_cw.data(), h_cw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_A, h_A.data(), h_A.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_dt, h_dt.data(), h_dt.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cs_ref, h_cs.data(), h_cs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_cs_new, h_cs.data(), h_cs.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ssm_ref, h_ssm.data(), h_ssm.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ssm_new, h_ssm.data(), h_ssm.size() * 4, hipMemcpyHostToDevice));

        std::vector<__hip_bfloat16*> h_csp_ref(B), h_csp_new(B);
        std::vector<float*> h_ssmp_ref(B), h_ssmp_new(B);
        for (int b = 0; b < B; ++b) {
            h_csp_ref[b] = d_cs_ref + (size_t)b * 3 * qkv_dim;
            h_csp_new[b] = d_cs_new + (size_t)b * 3 * qkv_dim;
            h_ssmp_ref[b] = d_ssm_ref + (size_t)b * vh * d * d;
            h_ssmp_new[b] = d_ssm_new + (size_t)b * vh * d * d;
        }
        __hip_bfloat16 **d_csp_ref, **d_csp_new;
        float **d_ssmp_ref, **d_ssmp_new;
        CHECK_HIP(hipMalloc(&d_csp_ref, B * sizeof(__hip_bfloat16*)));
        CHECK_HIP(hipMalloc(&d_csp_new, B * sizeof(__hip_bfloat16*)));
        CHECK_HIP(hipMalloc(&d_ssmp_ref, B * sizeof(float*)));
        CHECK_HIP(hipMalloc(&d_ssmp_new, B * sizeof(float*)));
        CHECK_HIP(hipMemcpy(d_csp_ref, h_csp_ref.data(), B * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_csp_new, h_csp_new.data(), B * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ssmp_ref, h_ssmp_ref.data(), B * sizeof(float*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ssmp_new, h_ssmp_new.data(), B * sizeof(float*), hipMemcpyHostToDevice));

        // Reference 3-kernel path
        ink::launch_qwen4_causal_conv1d_silu_batch(d_in, d_cw, d_csp_ref, d_conv_tmp, B, 1, qkv_dim, ksize, nullptr, nullptr, in_stride);
        ink::launch_qwen4_gated_delta_rule_batch(d_conv_tmp, d_in + qkv_dim + val_dim, d_in + qkv_dim + val_dim + vh,
                                                 d_A, d_dt, d_ssmp_ref, d_out_ref, B, 1, kh, vh, d, nullptr, nullptr, in_stride);
        ink::launch_qwen4_rmsnorm_gated(d_out_ref, d_in + qkv_dim, d_nw, d_out_ref, B * vh, d, eps, false, nullptr, in_stride, vh);

        if (B == 1) {
            ink::launch_qwen4_deltanet_fused_c1(d_in, d_in + qkv_dim, d_in + qkv_dim + val_dim, d_in + qkv_dim + val_dim + vh,
                                                d_cw, d_cs_new, d_A, d_dt, d_ssm_new, d_nw, d_out_new,
                                                kh, vh, d, ksize, eps, false, nullptr, d_qk_scr);
        } else {
            ink::launch_qwen4_deltanet_fused_l1_batch(d_in, d_cw, d_csp_new, d_A, d_dt, d_ssmp_new, d_nw, d_out_new,
                                                      B, kh, vh, d, ksize, eps, false, in_stride, nullptr, nullptr, d_qk_scr);
        }
        CHECK_HIP(hipDeviceSynchronize());
        std::string label = (B == 1) ? "qwen4_deltanet_fused_c1_2kern_nt"
                          : (B <= 16 ? "qwen4_deltanet_fused_l1_batch_2kern_nt" : "qwen4_deltanet_fused_l1_batch_1kern_nt");
        check_close(label.c_str(), read_bf(d_out_new, B * val_dim), read_bf(d_out_ref, B * val_dim), 2e-2f);

        CHECK_HIP(hipFree(d_in)); CHECK_HIP(hipFree(d_cw)); CHECK_HIP(hipFree(d_A)); CHECK_HIP(hipFree(d_dt));
        CHECK_HIP(hipFree(d_nw)); CHECK_HIP(hipFree(d_conv_tmp)); CHECK_HIP(hipFree(d_out_ref)); CHECK_HIP(hipFree(d_out_new));
        CHECK_HIP(hipFree(d_cs_ref)); CHECK_HIP(hipFree(d_cs_new)); CHECK_HIP(hipFree(d_ssm_ref)); CHECK_HIP(hipFree(d_ssm_new));
        CHECK_HIP(hipFree(d_qk_scr)); CHECK_HIP(hipFree(d_csp_ref)); CHECK_HIP(hipFree(d_csp_new));
        CHECK_HIP(hipFree(d_ssmp_ref)); CHECK_HIP(hipFree(d_ssmp_new));
    }

    // 2. 4-wave64 MFMA GQA8 batched dense attention parity vs scalar dense attention
    {
        const int B = 4, Hq = 16, Hkv = 2, HD = 256, max_seq = 160;
        std::vector<int32_t> h_pos = {17, 63, 70, 129};
        std::vector<__hip_bfloat16> h_q(B * Hq * HD), h_g(B * Hq * HD);
        std::vector<__hip_bfloat16> h_k(B * max_seq * Hkv * HD), h_v(B * max_seq * Hkv * HD);
        for (auto& v : h_q) v = h_f2bf(dist(rng));
        for (auto& v : h_g) v = h_f2bf(dist(rng));
        for (auto& v : h_k) v = h_f2bf(dist(rng));
        for (auto& v : h_v) v = h_f2bf(dist(rng));

        __hip_bfloat16 *d_q, *d_g, *d_k, *d_v, *d_out_ref, *d_out_new;
        float* d_sb; int32_t* d_pos;
        CHECK_HIP(hipMalloc(&d_q, h_q.size() * 2));
        CHECK_HIP(hipMalloc(&d_g, h_g.size() * 2));
        CHECK_HIP(hipMalloc(&d_k, h_k.size() * 2));
        CHECK_HIP(hipMalloc(&d_v, h_v.size() * 2));
        CHECK_HIP(hipMalloc(&d_out_ref, B * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&d_out_new, B * Hq * HD * 2));
        CHECK_HIP(hipMalloc(&d_sb, (size_t)B * Hq * 32 * 258 * 4));
        CHECK_HIP(hipMalloc(&d_pos, B * 4));
        CHECK_HIP(hipMemcpy(d_q, h_q.data(), h_q.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_g, h_g.data(), h_g.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pos, h_pos.data(), B * 4, hipMemcpyHostToDevice));

        std::vector<__hip_bfloat16*> h_kp(B), h_vp(B);
        for (int b = 0; b < B; ++b) {
            h_kp[b] = d_k + (size_t)b * max_seq * Hkv * HD;
            h_vp[b] = d_v + (size_t)b * max_seq * Hkv * HD;
        }
        __hip_bfloat16 **d_kp, **d_vp;
        CHECK_HIP(hipMalloc(&d_kp, B * sizeof(__hip_bfloat16*)));
        CHECK_HIP(hipMalloc(&d_vp, B * sizeof(__hip_bfloat16*)));
        CHECK_HIP(hipMemcpy(d_kp, h_kp.data(), B * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_vp, h_vp.data(), B * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));

        ink::launch_qwen4_dense_attn_batch(d_q, d_g, d_kp, d_vp, d_out_ref, B, 1, d_pos, Hq, Hkv, HD, nullptr, nullptr, 0);
        ink::launch_qwen4_dense_attn_batch(d_q, d_g, d_kp, d_vp, d_out_new, B, 1, d_pos, Hq, Hkv, HD, nullptr, d_sb, B * 32);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("qwen4_dense_attn_batch_gqa8_4w_mfma", read_bf(d_out_new, B * Hq * HD), read_bf(d_out_ref, B * Hq * HD), 2e-2f);

        CHECK_HIP(hipFree(d_q)); CHECK_HIP(hipFree(d_g)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
        CHECK_HIP(hipFree(d_out_ref)); CHECK_HIP(hipFree(d_out_new)); CHECK_HIP(hipFree(d_sb));
        CHECK_HIP(hipFree(d_pos)); CHECK_HIP(hipFree(d_kp)); CHECK_HIP(hipFree(d_vp));
    }

    // 3. FP8 16x16x128 MFMA HC (down_inj + up_mix) parity vs BF16 MFMA HC
    {
        const int T = 16, hc = 4, D = 256, hc_D = hc * D, lowrank = 256, n_pad = (lowrank + hc + 15) & ~15;
        std::vector<__hip_bfloat16> h_hn(T * hc_D), h_wd(n_pad * hc_D, h_f2bf(0.0f)), h_wu(hc_D * lowrank);
        for (auto& v : h_hn) v = h_f2bf(dist(rng));
        for (int r = 0; r < lowrank + hc; ++r)
            for (int c = 0; c < hc_D; ++c) h_wd[r * hc_D + c] = h_f2bf(dist(rng) * 0.1f);
        for (auto& v : h_wu) v = h_f2bf(dist(rng) * 0.1f);

        __hip_bfloat16 *d_hn, *d_wd, *d_wd_swz, *d_wu, *d_wu_swz, *d_hd_ref, *d_hi_ref, *d_mix_ref, *d_hd_f8o, *d_hi_f8o, *d_mix_f8o;
        uint8_t *d_hn_f8, *d_wd_f8, *d_wd_f8_swz, *d_wu_f8, *d_wu_f8_swz, *d_hd_f8;
        float *d_part, *d_wd_sc, *d_wu_sc;
        CHECK_HIP(hipMalloc(&d_hn, h_hn.size() * 2));
        CHECK_HIP(hipMalloc(&d_wd, h_wd.size() * 2));
        CHECK_HIP(hipMalloc(&d_wd_swz, h_wd.size() * 2));
        CHECK_HIP(hipMalloc(&d_wu, h_wu.size() * 2));
        CHECK_HIP(hipMalloc(&d_wu_swz, h_wu.size() * 2));
        CHECK_HIP(hipMalloc(&d_hd_ref, T * lowrank * 2));
        CHECK_HIP(hipMalloc(&d_hi_ref, T * hc * 2));
        CHECK_HIP(hipMalloc(&d_mix_ref, T * D * 2));
        CHECK_HIP(hipMalloc(&d_hd_f8o, T * lowrank * 2));
        CHECK_HIP(hipMalloc(&d_hi_f8o, T * hc * 2));
        CHECK_HIP(hipMalloc(&d_mix_f8o, T * D * 2));
        CHECK_HIP(hipMalloc(&d_hn_f8, T * hc_D));
        CHECK_HIP(hipMalloc(&d_wd_f8, h_wd.size()));
        CHECK_HIP(hipMalloc(&d_wd_f8_swz, h_wd.size()));
        CHECK_HIP(hipMalloc(&d_wu_f8, h_wu.size()));
        CHECK_HIP(hipMalloc(&d_wu_f8_swz, h_wu.size()));
        CHECK_HIP(hipMalloc(&d_hd_f8, T * lowrank));
        CHECK_HIP(hipMalloc(&d_part, 8 * T * n_pad * 4));
        CHECK_HIP(hipMalloc(&d_wd_sc, 4));
        CHECK_HIP(hipMalloc(&d_wu_sc, 4));
        CHECK_HIP(hipMemcpy(d_hn, h_hn.data(), h_hn.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd, h_wd.data(), h_wd.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu, h_wu.data(), h_wu.size() * 2, hipMemcpyHostToDevice));

        ink::launch_qwen4_swizzle_bf16_mfma(d_wd, d_wd_swz, n_pad, hc_D, nullptr);
        ink::launch_qwen4_swizzle_bf16_mfma(d_wu, d_wu_swz, hc_D, lowrank, nullptr);
        ink::launch_qwen4_quantize_bf16_to_fp8_pertensor(d_wd, d_wd_f8, d_wd_sc, h_wd.size(), nullptr);
        ink::launch_qwen4_swizzle_fp8_mfma(d_wd_f8, d_wd_f8_swz, n_pad, hc_D, nullptr);
        ink::launch_qwen4_quantize_bf16_to_fp8_pertensor(d_wu, d_wu_f8, d_wu_sc, h_wu.size(), nullptr);
        ink::launch_qwen4_swizzle_fp8_mfma(d_wu_f8, d_wu_f8_swz, hc_D, lowrank, nullptr);

        // Reuse RMSNorm with zero weight to produce d_hn_f8 cleanly from unit-scale input
        std::vector<__hip_bfloat16> h_ones_w(hc_D, h_f2bf(0.0f));
        __hip_bfloat16* d_zw;
        CHECK_HIP(hipMalloc(&d_zw, hc_D * 2));
        CHECK_HIP(hipMemcpy(d_zw, h_ones_w.data(), hc_D * 2, hipMemcpyHostToDevice));
        ink::launch_qwen4_rmsnorm(d_hn, d_zw, d_hn, T, hc_D, D, 1e-6f, nullptr, d_hn_f8);

        ink::launch_qwen4_hc_down_silu_inj_mfma(d_hn, d_wd_swz, d_part, d_hd_ref, d_hi_ref, T, hc, D, lowrank, 0.25f, nullptr);
        ink::launch_qwen4_hc_up_mix_mfma(d_hd_ref, d_wu_swz, d_hn, d_mix_ref, T, hc, D, lowrank, nullptr);

        ink::launch_qwen4_hc_down_silu_inj_fp8_mfma(d_hn_f8, d_wd_f8_swz, d_wd_sc, d_part, d_hd_f8o, d_hd_f8, d_hi_f8o, T, hc, D, lowrank, 0.25f, nullptr);
        ink::launch_qwen4_hc_up_mix_fp8_mfma(d_hd_f8, d_wu_f8_swz, d_wu_sc, d_hn, d_mix_f8o, T, hc, D, lowrank, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        check_close("qwen4_hc_down_silu_inj_fp8_mfma", read_bf(d_hd_f8o, T * lowrank), read_bf(d_hd_ref, T * lowrank), 1.5e-1f);
        check_close("qwen4_hc_up_mix_fp8_mfma", read_bf(d_mix_f8o, T * D), read_bf(d_mix_ref, T * D), 8e-2f);

        CHECK_HIP(hipFree(d_hn)); CHECK_HIP(hipFree(d_wd)); CHECK_HIP(hipFree(d_wd_swz));
        CHECK_HIP(hipFree(d_wu)); CHECK_HIP(hipFree(d_wu_swz)); CHECK_HIP(hipFree(d_hd_ref));
        CHECK_HIP(hipFree(d_hi_ref)); CHECK_HIP(hipFree(d_mix_ref)); CHECK_HIP(hipFree(d_hd_f8o));
        CHECK_HIP(hipFree(d_hi_f8o)); CHECK_HIP(hipFree(d_mix_f8o)); CHECK_HIP(hipFree(d_hn_f8));
        CHECK_HIP(hipFree(d_wd_f8)); CHECK_HIP(hipFree(d_wd_f8_swz)); CHECK_HIP(hipFree(d_wu_f8));
        CHECK_HIP(hipFree(d_wu_f8_swz)); CHECK_HIP(hipFree(d_hd_f8)); CHECK_HIP(hipFree(d_part));
        CHECK_HIP(hipFree(d_wd_sc)); CHECK_HIP(hipFree(d_wu_sc)); CHECK_HIP(hipFree(d_zw));
    }

    // 4. K=128 FP8xNVFP4 Grouped MoE parity vs BF16 Grouped MoE
    {
        const int T = 16, E = 8, D = 256, inter = 256, K = 2, hc = 4;
        std::vector<__hip_bfloat16> hx(T * D), hwg(E * inter * D), hwu(E * inter * D), hwd(E * D * inter);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hwg) v = h_f2bf(dist(rng) * 0.2f);
        for (auto& v : hwu) v = h_f2bf(dist(rng) * 0.2f);
        for (auto& v : hwd) v = h_f2bf(dist(rng) * 0.2f);
        std::vector<int32_t> hids(T * K);
        std::vector<float> hwts(T * K), hgs(E, 1.0f);
        for (int t = 0; t < T; ++t) {
            hids[t * 2 + 0] = t % E;
            hids[t * 2 + 1] = (t + 3) % E;
            hwts[t * 2 + 0] = 0.6f;
            hwts[t * 2 + 1] = 0.4f;
        }
        __hip_bfloat16 *dx, *dwg_bf, *dwu_bf, *dwd_bf, *dact, *ddown_s, *dout_ref, *dout_f8;
        uint8_t *dwg, *dwg_sc, *dwu, *dwu_sc, *dwd, *dwd_sc;
        uint8_t *dwgu_64, *dsgu_64, *dwd_64, *dsd_64, *dwgu_128, *dsgu_128, *dwd_128, *dsd_128, *dx_f8;
        float *dgs, *dwts;
        int32_t *dids, *doff, *dsorted, *dtk2s, *dtiles;
        CHECK_HIP(hipMalloc(&dx, hx.size() * 2));
        CHECK_HIP(hipMalloc(&dwg_bf, hwg.size() * 2)); CHECK_HIP(hipMalloc(&dwu_bf, hwu.size() * 2)); CHECK_HIP(hipMalloc(&dwd_bf, hwd.size() * 2));
        CHECK_HIP(hipMalloc(&dwg, E * inter * (D / 2))); CHECK_HIP(hipMalloc(&dwg_sc, E * inter * (D / 16)));
        CHECK_HIP(hipMalloc(&dwu, E * inter * (D / 2))); CHECK_HIP(hipMalloc(&dwu_sc, E * inter * (D / 16)));
        CHECK_HIP(hipMalloc(&dwd, E * D * (inter / 2))); CHECK_HIP(hipMalloc(&dwd_sc, E * D * (inter / 16)));
        CHECK_HIP(hipMalloc(&dwgu_64, E * inter * D)); CHECK_HIP(hipMalloc(&dsgu_64, E * inter * (D / 8)));
        CHECK_HIP(hipMalloc(&dwd_64, E * D * (inter / 2))); CHECK_HIP(hipMalloc(&dsd_64, E * D * (inter / 16)));
        CHECK_HIP(hipMalloc(&dwgu_128, E * inter * D)); CHECK_HIP(hipMalloc(&dsgu_128, E * inter * (D / 8)));
        CHECK_HIP(hipMalloc(&dwd_128, E * D * (inter / 2))); CHECK_HIP(hipMalloc(&dsd_128, E * D * (inter / 16)));
        CHECK_HIP(hipMalloc(&dx_f8, T * D));
        CHECK_HIP(hipMalloc(&dgs, E * 4)); CHECK_HIP(hipMalloc(&dids, T * K * 4)); CHECK_HIP(hipMalloc(&dwts, T * K * 4));
        CHECK_HIP(hipMalloc(&doff, (E + 1) * 4)); CHECK_HIP(hipMalloc(&dsorted, T * K * 4));
        CHECK_HIP(hipMalloc(&dtk2s, T * K * 4)); CHECK_HIP(hipMalloc(&dtiles, (1 + 3 * (T * K + E)) * 4));
        CHECK_HIP(hipMalloc(&dact, T * K * inter * 2)); CHECK_HIP(hipMalloc(&ddown_s, T * K * D * 2));
        CHECK_HIP(hipMalloc(&dout_ref, T * D * 2)); CHECK_HIP(hipMalloc(&dout_f8, T * D * 2));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwg_bf, hwg.data(), hwg.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwu_bf, hwu.data(), hwu.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwd_bf, hwd.data(), hwd.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dgs, hgs.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dids, hids.data(), T * K * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dwts, hwts.data(), T * K * 4, hipMemcpyHostToDevice));

        ink::launch_quantize_bf16_to_nvfp4(dwg_bf, dwg, dwg_sc, E * inter, D, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(dwu_bf, dwu, dwu_sc, E * inter, D, nullptr);
        ink::launch_quantize_bf16_to_nvfp4(dwd_bf, dwd, dwd_sc, E * D, inter, nullptr);
        ink::launch_qwen4_swizzle_nvfp4_gu_mfma(dwg, dwg_sc, dwu, dwu_sc, dwgu_64, dsgu_64, E, inter, D, nullptr);
        ink::launch_qwen4_swizzle_nvfp4_mfma(dwd, dwd_sc, dwd_64, dsd_64, E, D, inter, nullptr);
        ink::launch_qwen4_swizzle_nvfp4_gu_k128_mfma(dwg, dwg_sc, dwu, dwu_sc, dwgu_128, dsgu_128, E, inter, D, nullptr);
        ink::launch_qwen4_swizzle_nvfp4_dn_k128_mfma(dwd, dwd_sc, dwd_128, dsd_128, E, D, inter, nullptr);

        ink::launch_qwen4_moe_nvfp4_grouped_bm16(
            dx, dids, dwts, dwgu_64, dsgu_64, dgs, dgs, dwd_64, dsd_64, dgs,
            doff, dsorted, dtk2s, dtiles, dact, ddown_s, dout_ref,
            nullptr, nullptr, nullptr, nullptr, hc, T, E, D, inter, K, nullptr, 0, E);
        ink::launch_qwen4_moe_nvfp4_grouped_bm16_fp8(
            dx, nullptr, dx_f8, dids, dwts, dwgu_128, dsgu_128, dgs, dgs, dwd_128, dsd_128, dgs,
            doff, dsorted, dtk2s, dtiles, reinterpret_cast<uint8_t*>(dact), ddown_s, dout_f8,
            nullptr, nullptr, nullptr, nullptr, hc, T, E, D, inter, K, nullptr, 0, E);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("qwen4_moe_nvfp4_grouped_bm16_fp8_k128", read_bf(dout_f8, T * D), read_bf(dout_ref, T * D), 8e-2f);

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dwg_bf)); CHECK_HIP(hipFree(dwu_bf)); CHECK_HIP(hipFree(dwd_bf));
        CHECK_HIP(hipFree(dwg)); CHECK_HIP(hipFree(dwg_sc)); CHECK_HIP(hipFree(dwu)); CHECK_HIP(hipFree(dwu_sc));
        CHECK_HIP(hipFree(dwd)); CHECK_HIP(hipFree(dwd_sc)); CHECK_HIP(hipFree(dwgu_64)); CHECK_HIP(hipFree(dsgu_64));
        CHECK_HIP(hipFree(dwd_64)); CHECK_HIP(hipFree(dsd_64)); CHECK_HIP(hipFree(dwgu_128)); CHECK_HIP(hipFree(dsgu_128));
        CHECK_HIP(hipFree(dwd_128)); CHECK_HIP(hipFree(dsd_128)); CHECK_HIP(hipFree(dx_f8));
        CHECK_HIP(hipFree(dgs)); CHECK_HIP(hipFree(dids)); CHECK_HIP(hipFree(dwts)); CHECK_HIP(hipFree(doff));
        CHECK_HIP(hipFree(dsorted)); CHECK_HIP(hipFree(dtk2s)); CHECK_HIP(hipFree(dtiles));
        CHECK_HIP(hipFree(dact)); CHECK_HIP(hipFree(ddown_s)); CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_f8));
    }
}

static void test_inkling_moe_direct_mfma_parity(bool is_gfx950) {
    if (!is_gfx950) return;
    std::mt19937 rng(20261205);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> e4m3_dist(1, 100);
    std::uniform_int_distribution<int> ue8_dist(118, 121);

    auto h_bf2f = [](__hip_bfloat16 b) -> float { return __bfloat162float(b); };
    auto h_f2bf = [](float f) -> __hip_bfloat16 { return __float2bfloat16(f); };
    auto read_bf = [&](const __hip_bfloat16* d, size_t n) {
        std::vector<__hip_bfloat16> hb(n);
        CHECK_HIP(hipMemcpy(hb.data(), d, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = h_bf2f(hb[i]);
        return out;
    };

    const int E = 128, D = 256, inter = 128, K = 8, T = 32;
    const float route_scale = 2.5f, gate_cap = 16.0f, up_cap = 16.0f;

    std::vector<__hip_bfloat16> hx(T * D), hgate(E * D), hsconv_w(D * 4), hsconv_st(T * 3 * D), hadd_a(T * D), hadd_b(T * D);
    std::vector<float> hbias(E), hamax13(E), hdenom13 = {6.0f * 448.0f}, hamax2(E), hdenom2 = {6.0f * 448.0f};
    for (auto& v : hx) v = h_f2bf(dist(rng));
    for (auto& v : hgate) v = h_f2bf(dist(rng));
    for (auto& v : hsconv_w) v = h_f2bf(dist(rng));
    for (auto& v : hsconv_st) v = h_f2bf(dist(rng));
    for (auto& v : hadd_a) v = h_f2bf(dist(rng));
    for (auto& v : hadd_b) v = h_f2bf(dist(rng));
    for (int e = 0; e < E; ++e) {
        hbias[e] = 0.05f * dist(rng);
        hamax13[e] = 12.0f + std::fabs(dist(rng)) * 8.0f;
        hamax2[e] = 10.0f + std::fabs(dist(rng)) * 6.0f;
    }

    std::vector<uint8_t> hw13_fp4(E * (2 * inter) * (D / 2)), hsc13_fp4(E * (2 * inter) * (D / 16));
    std::vector<uint8_t> hw2_fp4(E * D * (inter / 2)), hsc2_fp4(E * D * (inter / 16));
    for (auto& b : hw13_fp4) b = (uint8_t)byte_dist(rng);
    for (auto& b : hsc13_fp4) b = (uint8_t)e4m3_dist(rng);
    for (auto& b : hw2_fp4) b = (uint8_t)byte_dist(rng);
    for (auto& b : hsc2_fp4) b = (uint8_t)e4m3_dist(rng);

    std::vector<uint8_t> hw13_mx(E * (2 * inter) * D), hsc13_mx(E * (2 * inter) * (D / 32));
    std::vector<uint8_t> hw2_mx(E * D * inter), hsc2_mx(E * D * (inter / 32));
    for (auto& b : hw13_mx) b = (uint8_t)(e4m3_dist(rng) | ((byte_dist(rng) & 1) ? 0x80 : 0));
    for (auto& b : hsc13_mx) b = (uint8_t)ue8_dist(rng);
    for (auto& b : hw2_mx) b = (uint8_t)(e4m3_dist(rng) | ((byte_dist(rng) & 1) ? 0x80 : 0));
    for (auto& b : hsc2_mx) b = (uint8_t)ue8_dist(rng);

    std::vector<int32_t> hslots(T);
    for (int t = 0; t < T; ++t) hslots[t] = t;

    __hip_bfloat16 *dx, *dgate, *dgate_swz, *dact_bf16, *dy_exp, *dout_ref, *dout_new, *dsconv_w, *dsconv_st_ref, *dsconv_st_new, *dadd_a, *dadd_b;
    float *dbias, *dlogits_ref, *dlogits_new, *dwts_ref, *dwts_new, *dgammas, *dact_f32, *damax13, *ddenom13, *damax2, *ddenom2;
    int32_t *dids_ref, *dids_new, *didx, *dinv, *dtexp, *dtoff, *dtlen, *dnt, *dslots;
    uint8_t *dw13_fp4, *dsc13_fp4, *dw2_fp4, *dsc2_fp4, *dw13_swz4, *dsc13_swz4, *dw2_swz4, *dsc2_swz4;
    uint8_t *dw13_mx, *dsc13_mx, *dw2_mx, *dsc2_mx, *dw13_swz8, *dsc13_swz8, *dw2_swz8, *dsc2_swz8;

    int max_tiles = T * K / 16 + E + 16;
    CHECK_HIP(hipMalloc(&dx, T * D * 2));
    CHECK_HIP(hipMalloc(&dgate, E * D * 2));
    CHECK_HIP(hipMalloc(&dgate_swz, E * D * 2));
    CHECK_HIP(hipMalloc(&dbias, E * 4));
    CHECK_HIP(hipMalloc(&dlogits_ref, T * E * 4));
    CHECK_HIP(hipMalloc(&dlogits_new, T * E * 4));
    CHECK_HIP(hipMalloc(&dids_ref, T * K * 4));
    CHECK_HIP(hipMalloc(&dids_new, T * K * 4));
    CHECK_HIP(hipMalloc(&dwts_ref, T * K * 4));
    CHECK_HIP(hipMalloc(&dwts_new, T * K * 4));
    CHECK_HIP(hipMalloc(&didx, T * K * 4));
    CHECK_HIP(hipMalloc(&dinv, T * K * 4));
    CHECK_HIP(hipMalloc(&dgammas, T * K * 4));
    CHECK_HIP(hipMalloc(&dtexp, max_tiles * 4));
    CHECK_HIP(hipMalloc(&dtoff, max_tiles * 4));
    CHECK_HIP(hipMalloc(&dtlen, max_tiles * 4));
    CHECK_HIP(hipMalloc(&dnt, 4));
    CHECK_HIP(hipMalloc(&dslots, T * 4));
    CHECK_HIP(hipMalloc(&dact_f32, T * K * inter * 4));
    CHECK_HIP(hipMalloc(&dact_bf16, T * K * inter * 2));
    CHECK_HIP(hipMalloc(&dy_exp, T * K * D * 2));
    CHECK_HIP(hipMalloc(&dout_ref, T * D * 2));
    CHECK_HIP(hipMalloc(&dout_new, T * D * 2));
    CHECK_HIP(hipMalloc(&dsconv_w, D * 4 * 2));
    CHECK_HIP(hipMalloc(&dsconv_st_ref, T * 3 * D * 2));
    CHECK_HIP(hipMalloc(&dsconv_st_new, T * 3 * D * 2));
    CHECK_HIP(hipMalloc(&dadd_a, T * D * 2));
    CHECK_HIP(hipMalloc(&dadd_b, T * D * 2));
    CHECK_HIP(hipMalloc(&damax13, E * 4)); CHECK_HIP(hipMalloc(&ddenom13, 4));
    CHECK_HIP(hipMalloc(&damax2, E * 4));  CHECK_HIP(hipMalloc(&ddenom2, 4));

    CHECK_HIP(hipMalloc(&dw13_fp4, hw13_fp4.size())); CHECK_HIP(hipMalloc(&dsc13_fp4, hsc13_fp4.size()));
    CHECK_HIP(hipMalloc(&dw2_fp4, hw2_fp4.size()));   CHECK_HIP(hipMalloc(&dsc2_fp4, hsc2_fp4.size()));
    CHECK_HIP(hipMalloc(&dw13_swz4, (size_t)E * (inter / 16) * (D / 32) * 64 * sizeof(uint2)));
    CHECK_HIP(hipMalloc(&dsc13_swz4, (size_t)E * (inter / 16) * (D / 16) * 16 * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&dw2_swz4, (size_t)E * (D / 32) * (inter / 32) * 64 * sizeof(uint2)));
    CHECK_HIP(hipMalloc(&dsc2_swz4, (size_t)E * (D / 32) * (inter / 16) * 16 * sizeof(uint16_t)));

    CHECK_HIP(hipMalloc(&dw13_mx, hw13_mx.size())); CHECK_HIP(hipMalloc(&dsc13_mx, hsc13_mx.size()));
    CHECK_HIP(hipMalloc(&dw2_mx, hw2_mx.size()));   CHECK_HIP(hipMalloc(&dsc2_mx, hsc2_mx.size()));
    CHECK_HIP(hipMalloc(&dw13_swz8, (size_t)E * (inter / 16) * (D / 32) * 64 * sizeof(uint4)));
    CHECK_HIP(hipMalloc(&dsc13_swz8, (size_t)E * (inter / 16) * (D / 32) * 16 * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&dw2_swz8, (size_t)E * (D / 32) * (inter / 32) * 64 * sizeof(uint4)));
    CHECK_HIP(hipMalloc(&dsc2_swz8, (size_t)E * (D / 32) * (inter / 32) * 16 * sizeof(uint16_t)));

    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbias, hbias.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dslots, hslots.data(), T * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsconv_w, hsconv_w.data(), hsconv_w.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dadd_a, hadd_a.data(), hadd_a.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dadd_b, hadd_b.data(), hadd_b.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(damax13, hamax13.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddenom13, hdenom13.data(), 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(damax2, hamax2.data(), E * 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(ddenom2, hdenom2.data(), 4, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw13_fp4, hw13_fp4.data(), hw13_fp4.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsc13_fp4, hsc13_fp4.data(), hsc13_fp4.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw2_fp4, hw2_fp4.data(), hw2_fp4.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsc2_fp4, hsc2_fp4.data(), hsc2_fp4.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw13_mx, hw13_mx.data(), hw13_mx.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsc13_mx, hsc13_mx.data(), hsc13_mx.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw2_mx, hw2_mx.data(), hw2_mx.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsc2_mx, hsc2_mx.data(), hsc2_mx.size(), hipMemcpyHostToDevice));

    ink::launch_inkling_swizzle_bf16_mfma(dgate, dgate_swz, E, D, nullptr);
    ink::launch_inkling_swizzle_nvfp4_w13_mfma(dw13_fp4, dsc13_fp4, dw13_swz4, dsc13_swz4, E, inter, D, nullptr);
    ink::launch_inkling_swizzle_nvfp4_w2_mfma(dw2_fp4, dsc2_fp4, dw2_swz4, dsc2_swz4, E, D, inter, nullptr);
    ink::launch_inkling_swizzle_mxfp8_w13_mfma(dw13_mx, dsc13_mx, dw13_swz8, dsc13_swz8, E, inter, D, nullptr);
    ink::launch_inkling_swizzle_mxfp8_w2_mfma(dw2_mx, dsc2_mx, dw2_swz8, dsc2_swz8, E, D, inter, nullptr);

    // 1. B=1 Router + NVFP4 & MXFP8 b1_swz (with fused sconv + add)
    CHECK_HIP(hipMemcpy(dsconv_st_ref, hsconv_st.data(), hsconv_st.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsconv_st_new, hsconv_st.data(), hsconv_st.size() * 2, hipMemcpyHostToDevice));
    ink::launch_moe_router(dx, dgate, dbias, dlogits_ref, dids_ref, dwts_ref, 1, D, E, K, route_scale, nullptr);
    ink::launch_inkling_router_b1(dx, dgate, dbias, dlogits_new, dids_new, dwts_new, D, E, K, route_scale, nullptr);
    ink::launch_moe_nvfp4(dx, dids_ref, dwts_ref, dw13_fp4, dsc13_fp4, damax13, ddenom13, dw2_fp4, dsc2_fp4, damax2, ddenom2,
                          dact_f32, dout_ref, 1, D, inter, K, gate_cap, up_cap, nullptr, dsconv_w, dsconv_st_ref, dadd_a, dadd_b);
    ink::launch_inkling_moe_nvfp4_b1_swz(dx, dids_new, dwts_new, dw13_swz4, dsc13_swz4, damax13, ddenom13, dw2_swz4, dsc2_swz4, damax2, ddenom2,
                                         dact_bf16, dout_new, D, inter, K, gate_cap, up_cap, nullptr, dsconv_w, dsconv_st_new, dadd_a, dadd_b);
    CHECK_HIP(hipDeviceSynchronize());
    check_close("inkling_moe_nvfp4_b1_swz_sconv", read_bf(dout_new, D), read_bf(dout_ref, D), 2e-2f);
    check_close("inkling_moe_nvfp4_b1_swz_state", read_bf(dsconv_st_new, 3 * D), read_bf(dsconv_st_ref, 3 * D), 2e-2f);

    CHECK_HIP(hipMemcpy(dsconv_st_ref, hsconv_st.data(), hsconv_st.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsconv_st_new, hsconv_st.data(), hsconv_st.size() * 2, hipMemcpyHostToDevice));
    ink::launch_moe_mxfp8(dx, dids_ref, dwts_ref, dw13_mx, dsc13_mx, dw2_mx, dsc2_mx, dact_f32, dout_ref, 1, D, inter, K, gate_cap, up_cap, nullptr);
    ink::launch_sconv_static(dout_ref, dsconv_w, dsconv_st_ref, dout_ref, 1, D, nullptr, nullptr, dadd_a, dadd_b);
    ink::launch_inkling_moe_mxfp8_b1_swz(dx, dids_new, dwts_new, dw13_swz8, dsc13_swz8, dw2_swz8, dsc2_swz8,
                                         dact_bf16, dout_new, D, inter, K, gate_cap, up_cap, nullptr, dsconv_w, dsconv_st_new, dadd_a, dadd_b);
    CHECK_HIP(hipDeviceSynchronize());
    check_close("inkling_moe_mxfp8_b1_swz_sconv", read_bf(dout_new, D), read_bf(dout_ref, D), 2e-2f);

    int mt_max = std::min(T * K, (T * K) / 16 + E);
    ink::launch_inkling_router_mfma_topk_tiles(
        dx, dgate_swz, dbias, dlogits_new, dids_new, dwts_new,
        didx, dgammas, dtexp, dtoff, dtlen, dnt, dinv,
        T, D, E, K, 16, route_scale, nullptr);

    // 2. T=32 Fused MFMA Router + Tiles + Direct-Register 16x16x32 BF16 MFMA NVFP4 & MXFP8 + Vec8 Reduce Sconv
    CHECK_HIP(hipMemcpy(dsconv_st_ref, hsconv_st.data(), hsconv_st.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsconv_st_new, hsconv_st.data(), hsconv_st.size() * 2, hipMemcpyHostToDevice));
    ink::launch_moe_router(dx, dgate, dbias, dlogits_ref, dids_ref, dwts_ref, T, D, E, K, route_scale, nullptr);
    {
        std::vector<float> lr(T * E), ln(T * E);
        CHECK_HIP(hipMemcpy(lr.data(), dlogits_ref, T * E * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(ln.data(), dlogits_new, T * E * 4, hipMemcpyDeviceToHost));
        check_close("inkling_router_mfma_t32_logits", ln, lr, 1e-3f);
    }
    ink::launch_moe_nvfp4(dx, dids_new, dwts_new, dw13_fp4, dsc13_fp4, damax13, ddenom13, dw2_fp4, dsc2_fp4, damax2, ddenom2,
                          dact_f32, dout_ref, T, D, inter, K, gate_cap, up_cap, nullptr);
    ink::launch_sconv_static_batch_verify(dout_ref, dsconv_w, dsconv_st_ref, nullptr, dslots, dout_ref, T, 1, D, nullptr, dadd_a, dadd_b);

    ink::launch_inkling_moe_nvfp4_direct_mfma(
        dx, didx, dgammas, dtexp, dtoff, dtlen, dnt, mt_max,
        dw13_swz4, dsc13_swz4, damax13, ddenom13,
        dw2_swz4, dsc2_swz4, damax2, ddenom2,
        dact_bf16, dy_exp, D, inter, gate_cap, up_cap, nullptr);
    ink::launch_moe_reduce_topk_bf16(dy_exp, dinv, dout_new, T, D, K, nullptr, dsconv_w, dsconv_st_new, dslots, dadd_a, dadd_b);
    CHECK_HIP(hipDeviceSynchronize());
    check_close("inkling_moe_nvfp4_direct_mfma_t32", read_bf(dout_new, T * D), read_bf(dout_ref, T * D), 5e-2f);
    check_close("inkling_moe_nvfp4_direct_mfma_state", read_bf(dsconv_st_new, T * 3 * D), read_bf(dsconv_st_ref, T * 3 * D), 5e-2f);

    CHECK_HIP(hipMemcpy(dsconv_st_ref, hsconv_st.data(), hsconv_st.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dsconv_st_new, hsconv_st.data(), hsconv_st.size() * 2, hipMemcpyHostToDevice));
    ink::launch_moe_mxfp8(dx, dids_new, dwts_new, dw13_mx, dsc13_mx, dw2_mx, dsc2_mx, dact_f32, dout_ref, T, D, inter, K, gate_cap, up_cap, nullptr);
    ink::launch_sconv_static_batch_verify(dout_ref, dsconv_w, dsconv_st_ref, nullptr, dslots, dout_ref, T, 1, D, nullptr, dadd_a, dadd_b);
    ink::launch_inkling_moe_mxfp8_direct_mfma(
        dx, didx, dgammas, dtexp, dtoff, dtlen, dnt, mt_max,
        dw13_swz8, dsc13_swz8, dw2_swz8, dsc2_swz8,
        dact_bf16, dy_exp, D, inter, gate_cap, up_cap, nullptr);
    ink::launch_moe_reduce_topk_bf16(dy_exp, dinv, dout_new, T, D, K, nullptr, dsconv_w, dsconv_st_new, dslots, dadd_a, dadd_b);
    CHECK_HIP(hipDeviceSynchronize());
    check_close("inkling_moe_mxfp8_direct_mfma_t32", read_bf(dout_new, T * D), read_bf(dout_ref, T * D), 5e-2f, 2e-2f);

    // 3. B=32 DirectOut=true GQA-3 4-wave FP8 FlashDecoding parity vs split_scratch=nullptr BF16/FP8 reference
    {
        const int B_att = 32, n_h = 24, n_kv = 8, hd = 128, cap = 128, rext = 64;
        std::vector<__hip_bfloat16> hQ(B_att * n_h * hd), hrel(B_att * n_h * rext), hgate(B_att * n_h * hd), hsinks(B_att * n_h);
        std::vector<uint8_t> hk_fp8(B_att * cap * n_kv * hd), hv_fp8(B_att * cap * n_kv * hd);
        std::vector<float> hks(B_att * cap * n_kv, 0.05f), hvs(B_att * cap * n_kv, 0.05f);
        std::vector<int32_t> hsl(B_att), hpos(B_att);
        for (auto& v : hQ) v = h_f2bf(dist(rng));
        for (auto& v : hrel) v = h_f2bf(0.2f * dist(rng));
        for (auto& v : hgate) v = h_f2bf(dist(rng));
        for (auto& v : hsinks) v = h_f2bf(0.1f * dist(rng));
        for (auto& b : hk_fp8) b = (uint8_t)e4m3_dist(rng);
        for (auto& b : hv_fp8) b = (uint8_t)e4m3_dist(rng);
        for (int b = 0; b < B_att; ++b) { hsl[b] = b; hpos[b] = 40 + (b % 70); }

        __hip_bfloat16 *dQ, *drel, *dgate_a, *dsinks_a, *do_direct, *do_split;
        uint8_t *dk8, *dv8;
        float *dks, *dvs, *dsplit;
        int32_t *dsl, *dpos;
        CHECK_HIP(hipMalloc(&dQ, hQ.size() * 2));
        CHECK_HIP(hipMalloc(&drel, hrel.size() * 2));
        CHECK_HIP(hipMalloc(&dgate_a, hgate.size() * 2));
        CHECK_HIP(hipMalloc(&dsinks_a, hsinks.size() * 2));
        CHECK_HIP(hipMalloc(&do_direct, B_att * n_h * hd * 2));
        CHECK_HIP(hipMalloc(&do_split, B_att * n_h * hd * 2));
        CHECK_HIP(hipMalloc(&dk8, hk_fp8.size()));
        CHECK_HIP(hipMalloc(&dv8, hv_fp8.size()));
        CHECK_HIP(hipMalloc(&dks, hks.size() * 4));
        CHECK_HIP(hipMalloc(&dvs, hvs.size() * 4));
        CHECK_HIP(hipMalloc(&dsplit, B_att * n_h * 16 * 130 * 4));
        CHECK_HIP(hipMalloc(&dsl, B_att * 4));
        CHECK_HIP(hipMalloc(&dpos, B_att * 4));
        CHECK_HIP(hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(drel, hrel.data(), hrel.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dgate_a, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsinks_a, hsinks.data(), hsinks.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dk8, hk_fp8.data(), hk_fp8.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv8, hv_fp8.data(), hv_fp8.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dks, hks.data(), hks.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dvs, hvs.data(), hvs.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsl, hsl.data(), B_att * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dpos, hpos.data(), B_att * 4, hipMemcpyHostToDevice));

        ink::launch_attention_batched(dQ, nullptr, nullptr, drel, dgate_a, dsinks_a, do_direct,
                                      dsl, dpos, B_att, 1, cap, true, 64, n_h, n_kv, hd, rext, nullptr,
                                      dk8, dv8, dks, dvs, nullptr, 0, dsplit);
        // Compare each slot b against B=1 split-K path!
        for (int b = 0; b < B_att; b += 8) {
            ink::launch_attention_batched(dQ + b * n_h * hd, nullptr, nullptr, drel + b * n_h * rext,
                                          dgate_a + b * n_h * hd, dsinks_a + b * n_h, do_split + b * n_h * hd,
                                          dsl + b, dpos + b, 8, 1, cap, true, 64, n_h, n_kv, hd, rext, nullptr,
                                          dk8, dv8, dks, dvs, nullptr, 0, dsplit);
        }
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_attn_gqa3_4wave_d8_b32_direct", read_bf(do_direct, B_att * n_h * hd), read_bf(do_split, B_att * n_h * hd), 1e-2f);

        // 4. Head-major FP8 KV layout parity vs interleaved FP8 KV layout
        std::vector<uint8_t> hk_hm(hk_fp8.size()), hv_hm(hv_fp8.size());
        std::vector<float> hks_hm(hks.size()), hvs_hm(hvs.size());
        for (int s = 0; s < B_att; ++s) {
            for (int p = 0; p < cap; ++p) {
                for (int kv_h = 0; kv_h < n_kv; ++kv_h) {
                    size_t src_i = ((size_t)s * cap + p) * n_kv + kv_h;
                    size_t dst_i = ((size_t)s * n_kv + kv_h) * cap + p;
                    hks_hm[dst_i] = hks[src_i];
                    hvs_hm[dst_i] = hvs[src_i];
                    std::memcpy(hk_hm.data() + dst_i * hd, hk_fp8.data() + src_i * hd, hd);
                    std::memcpy(hv_hm.data() + dst_i * hd, hv_fp8.data() + src_i * hd, hd);
                }
            }
        }
        CHECK_HIP(hipMemcpy(dk8, hk_hm.data(), hk_hm.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv8, hv_hm.data(), hv_hm.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dks, hks_hm.data(), hks_hm.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dvs, hvs_hm.data(), hvs_hm.size() * 4, hipMemcpyHostToDevice));
        ink::launch_attention_batched(dQ, nullptr, nullptr, drel, dgate_a, dsinks_a, do_direct,
                                      dsl, dpos, B_att, 1, cap, true, 64, n_h, n_kv, hd, rext, nullptr,
                                      dk8, dv8, dks, dvs, nullptr, 0, dsplit, true);
        CHECK_HIP(hipDeviceSynchronize());
        check_close("inkling_attn_gqa3_kv_head_major_b32", read_bf(do_direct, B_att * n_h * hd), read_bf(do_split, B_att * n_h * hd), 1e-2f);

        CHECK_HIP(hipFree(dQ)); CHECK_HIP(hipFree(drel)); CHECK_HIP(hipFree(dgate_a)); CHECK_HIP(hipFree(dsinks_a));
        CHECK_HIP(hipFree(do_direct)); CHECK_HIP(hipFree(do_split)); CHECK_HIP(hipFree(dk8)); CHECK_HIP(hipFree(dv8));
        CHECK_HIP(hipFree(dks)); CHECK_HIP(hipFree(dvs)); CHECK_HIP(hipFree(dsplit)); CHECK_HIP(hipFree(dsl)); CHECK_HIP(hipFree(dpos));
    }

    // 5. NVFP4 Dense MFMA & LM Head MFMA parity (M = 8, 32, 64, non-multiple-of-32 N)
    {
        const int M_max = 64, N_d = 250, N_h = 506, K_d = 256;
        std::vector<__hip_bfloat16> hx_d(M_max * K_d);
        std::vector<uint8_t> hw_d(N_d * (K_d >> 1)), hsc_d(N_d * (K_d >> 4));
        std::vector<uint8_t> hw_h(N_h * (K_d >> 1)), hsc_h(N_h * (K_d >> 4));
        for (auto& v : hx_d) v = h_f2bf(dist(rng));
        for (auto& b : hw_d) b = (uint8_t)byte_dist(rng);
        for (auto& b : hsc_d) b = (uint8_t)e4m3_dist(rng);
        for (auto& b : hw_h) b = (uint8_t)byte_dist(rng);
        for (auto& b : hsc_h) b = (uint8_t)e4m3_dist(rng);

        size_t n_d_pad = (size_t)((N_d + 31) & ~31);
        size_t n_h_pad = (size_t)((N_h + 31) & ~31);
        __hip_bfloat16 *dx_d, *dy_ref_d, *dy_new_d;
        float *dy_ref_h, *dy_new_h;
        uint8_t *dw_d, *dsc_d, *dw_d_swz, *dsc_d_swz;
        uint8_t *dw_h, *dsc_h, *dw_h_swz, *dsc_h_swz;
        CHECK_HIP(hipMalloc(&dx_d, hx_d.size() * 2));
        CHECK_HIP(hipMalloc(&dy_ref_d, M_max * N_d * 2));
        CHECK_HIP(hipMalloc(&dy_new_d, M_max * N_d * 2));
        CHECK_HIP(hipMalloc(&dy_ref_h, M_max * N_h * 4));
        CHECK_HIP(hipMalloc(&dy_new_h, M_max * N_h * 4));
        CHECK_HIP(hipMalloc(&dw_d, hw_d.size()));
        CHECK_HIP(hipMalloc(&dsc_d, hsc_d.size()));
        CHECK_HIP(hipMalloc(&dw_d_swz, n_d_pad * (K_d >> 1)));
        CHECK_HIP(hipMalloc(&dsc_d_swz, n_d_pad * (K_d >> 4)));
        CHECK_HIP(hipMalloc(&dw_h, hw_h.size()));
        CHECK_HIP(hipMalloc(&dsc_h, hsc_h.size()));
        CHECK_HIP(hipMalloc(&dw_h_swz, n_h_pad * (K_d >> 1)));
        CHECK_HIP(hipMalloc(&dsc_h_swz, n_h_pad * (K_d >> 4)));
        CHECK_HIP(hipMemcpy(dx_d, hx_d.data(), hx_d.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw_d, hw_d.data(), hw_d.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsc_d, hsc_d.data(), hsc_d.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw_h, hw_h.data(), hw_h.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsc_h, hsc_h.data(), hsc_h.size(), hipMemcpyHostToDevice));

        ink::launch_inkling_swizzle_nvfp4_dense_mfma(dw_d, dsc_d, dw_d_swz, dsc_d_swz, N_d, K_d, nullptr);
        ink::launch_inkling_swizzle_nvfp4_dense_mfma(dw_h, dsc_h, dw_h_swz, dsc_h_swz, N_h, K_d, nullptr);

        int ms[3] = {8, 32, 64};
        for (int mi = 0; mi < 3; ++mi) {
            int M = ms[mi];
            for (int r = 0; r < M; ++r) {
                ink::launch_nvfp4_gemv(dx_d + r * K_d, dw_d, dsc_d, dy_ref_d + r * N_d, 1, N_d, K_d, nullptr);
                ink::launch_nvfp4_gemv_fp32(dx_d + r * K_d, dw_h, dsc_h, dy_ref_h + r * N_h, 1, N_h, K_d, nullptr);
            }
            ink::launch_inkling_nvfp4_dense_mfma(dx_d, dw_d_swz, dsc_d_swz, dy_new_d, M, N_d, K_d, nullptr);
            ink::launch_inkling_nvfp4_head_mfma_fp32(dx_d, dw_h_swz, dsc_h_swz, dy_new_h, M, N_h, K_d, nullptr);
            CHECK_HIP(hipDeviceSynchronize());
            char lbl_d[64], lbl_h[64];
            snprintf(lbl_d, sizeof(lbl_d), "inkling_nvfp4_dense_mfma_m%d", M);
            snprintf(lbl_h, sizeof(lbl_h), "inkling_nvfp4_head_mfma_m%d", M);
            check_close(lbl_d, read_bf(dy_new_d, M * N_d), read_bf(dy_ref_d, M * N_d), 5e-2f, 2e-2f);
            std::vector<float> yh_ref(M * N_h), yh_new(M * N_h);
            CHECK_HIP(hipMemcpy(yh_ref.data(), dy_ref_h, M * N_h * 4, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(yh_new.data(), dy_new_h, M * N_h * 4, hipMemcpyDeviceToHost));
            check_close(lbl_h, yh_new, yh_ref, 5e-2f, 2e-2f);
        }

        CHECK_HIP(hipFree(dx_d)); CHECK_HIP(hipFree(dy_ref_d)); CHECK_HIP(hipFree(dy_new_d));
        CHECK_HIP(hipFree(dy_ref_h)); CHECK_HIP(hipFree(dy_new_h));
        CHECK_HIP(hipFree(dw_d)); CHECK_HIP(hipFree(dsc_d)); CHECK_HIP(hipFree(dw_d_swz)); CHECK_HIP(hipFree(dsc_d_swz));
        CHECK_HIP(hipFree(dw_h)); CHECK_HIP(hipFree(dsc_h)); CHECK_HIP(hipFree(dw_h_swz)); CHECK_HIP(hipFree(dsc_h_swz));
    }

    CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dgate)); CHECK_HIP(hipFree(dgate_swz)); CHECK_HIP(hipFree(dbias));
    CHECK_HIP(hipFree(dlogits_ref)); CHECK_HIP(hipFree(dlogits_new)); CHECK_HIP(hipFree(dids_ref)); CHECK_HIP(hipFree(dids_new));
    CHECK_HIP(hipFree(dwts_ref)); CHECK_HIP(hipFree(dwts_new)); CHECK_HIP(hipFree(didx)); CHECK_HIP(hipFree(dinv));
    CHECK_HIP(hipFree(dgammas)); CHECK_HIP(hipFree(dtexp)); CHECK_HIP(hipFree(dtoff)); CHECK_HIP(hipFree(dtlen));
    CHECK_HIP(hipFree(dnt)); CHECK_HIP(hipFree(dslots)); CHECK_HIP(hipFree(dact_f32)); CHECK_HIP(hipFree(dact_bf16));
    CHECK_HIP(hipFree(dy_exp)); CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_new));
    CHECK_HIP(hipFree(dsconv_w)); CHECK_HIP(hipFree(dsconv_st_ref)); CHECK_HIP(hipFree(dsconv_st_new));
    CHECK_HIP(hipFree(dadd_a)); CHECK_HIP(hipFree(dadd_b));
    CHECK_HIP(hipFree(damax13)); CHECK_HIP(hipFree(ddenom13)); CHECK_HIP(hipFree(damax2)); CHECK_HIP(hipFree(ddenom2));
    CHECK_HIP(hipFree(dw13_fp4)); CHECK_HIP(hipFree(dsc13_fp4)); CHECK_HIP(hipFree(dw2_fp4)); CHECK_HIP(hipFree(dsc2_fp4));
    CHECK_HIP(hipFree(dw13_swz4)); CHECK_HIP(hipFree(dsc13_swz4)); CHECK_HIP(hipFree(dw2_swz4)); CHECK_HIP(hipFree(dsc2_swz4));
    CHECK_HIP(hipFree(dw13_mx)); CHECK_HIP(hipFree(dsc13_mx)); CHECK_HIP(hipFree(dw2_mx)); CHECK_HIP(hipFree(dsc2_mx));
    CHECK_HIP(hipFree(dw13_swz8)); CHECK_HIP(hipFree(dsc13_swz8)); CHECK_HIP(hipFree(dw2_swz8)); CHECK_HIP(hipFree(dsc2_swz8));
}

static void test_inkling_bf16_gemm_triple_mfma_parity(bool is_gfx950) {
    if (!is_gfx950) return;
    std::mt19937 rng(20261206);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    const int M = 8, K = 2304, N0 = 136, N1 = 64, N2 = 64;
    auto mk = [&](int n) {
        std::vector<__hip_bfloat16> v(n);
        for (int i = 0; i < n; ++i) v[i] = h_f2bf(dist(rng));
        return v;
    };
    auto hx0 = mk(M * K), hx1 = mk(M * K), hx2 = mk(M * K);
    auto hw0 = mk(N0 * K), hw1 = mk(N1 * K), hw2 = mk(N2 * K);
    auto cpu_gemm = [&](const std::vector<__hip_bfloat16>& x, const std::vector<__hip_bfloat16>& w, int N) {
        std::vector<float> y(M * N, 0.f);
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                float s = 0.f;
                for (int k = 0; k < K; ++k) s += h_bf2f(x[m * K + k]) * h_bf2f(w[n * K + k]);
                y[m * N + n] = h_bf2f(h_f2bf(s));
            }
        return y;
    };
    auto ref0 = cpu_gemm(hx0, hw0, N0), ref1 = cpu_gemm(hx1, hw1, N1), ref2 = cpu_gemm(hx2, hw2, N2);

    __hip_bfloat16 *dx0, *dx1, *dx2, *dw0, *dw1, *dw2, *dy0, *dy1, *dy2;
    CHECK_HIP(hipMalloc(&dx0, M * K * 2)); CHECK_HIP(hipMalloc(&dx1, M * K * 2)); CHECK_HIP(hipMalloc(&dx2, M * K * 2));
    CHECK_HIP(hipMalloc(&dw0, N0 * K * 2)); CHECK_HIP(hipMalloc(&dw1, N1 * K * 2)); CHECK_HIP(hipMalloc(&dw2, N2 * K * 2));
    CHECK_HIP(hipMalloc(&dy0, M * N0 * 2)); CHECK_HIP(hipMalloc(&dy1, M * N1 * 2)); CHECK_HIP(hipMalloc(&dy2, M * N2 * 2));
    CHECK_HIP(hipMemcpy(dx0, hx0.data(), M * K * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dx1, hx1.data(), M * K * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dx2, hx2.data(), M * K * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw0, hw0.data(), N0 * K * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw1, hw1.data(), N1 * K * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw2, hw2.data(), N2 * K * 2, hipMemcpyHostToDevice));

    ink::launch_bf16_gemm_triple_mfma_gfx950(dx0, dw0, dy0, N0, dx1, dw1, dy1, N1, dx2, dw2, dy2, N2, M, K, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    auto rd = [](const __hip_bfloat16* p, int n) {
        std::vector<__hip_bfloat16> h(n);
        CHECK_HIP(hipMemcpy(h.data(), p, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> f(n);
        for (int i = 0; i < n; ++i) f[i] = h_bf2f(h[i]);
        return f;
    };
    check_close("inkling_bf16_gemm_triple_mfma_y0", rd(dy0, M * N0), ref0, 3e-2f);
    check_close("inkling_bf16_gemm_triple_mfma_y1", rd(dy1, M * N1), ref1, 3e-2f);
    check_close("inkling_bf16_gemm_triple_mfma_y2", rd(dy2, M * N2), ref2, 3e-2f);

    CHECK_HIP(hipFree(dx0)); CHECK_HIP(hipFree(dx1)); CHECK_HIP(hipFree(dx2));
    CHECK_HIP(hipFree(dw0)); CHECK_HIP(hipFree(dw1)); CHECK_HIP(hipFree(dw2));
    CHECK_HIP(hipFree(dy0)); CHECK_HIP(hipFree(dy1)); CHECK_HIP(hipFree(dy2));
}

static void test_inkling_wave2_rocm_parity(bool is_gfx950) {
    if (!is_gfx950) return;

    auto decode_fp8_e4m3_host = [](uint8_t b) -> float {
        int s = (b >> 7) & 1;
        int e = (b >> 3) & 15;
        int m = b & 7;
        if (e == 15 && m == 7) return 0.0f;
        float val = (e == 0) ? (std::ldexp((float)m, -9)) : std::ldexp(1.0f + (float)m / 8.0f, e - 7);
        return s ? -val : val;
    };

    // 1. Per-tensor BF16->FP8 quantization & unit BF16->FP8 cast
    {
        std::mt19937 rng(9201);
        std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
        const int N = 48, N_pad = 64, K = 256;
        std::vector<__hip_bfloat16> h_src((size_t)N * K);
        for (auto& v : h_src) v = h_f2bf(dist(rng));
        __hip_bfloat16* d_src = nullptr;
        uint8_t *d_fp8 = nullptr, *d_unit = nullptr;
        float* d_sc = nullptr;
        CHECK_HIP(hipMalloc(&d_src, h_src.size() * 2));
        CHECK_HIP(hipMalloc(&d_fp8, (size_t)N_pad * K));
        CHECK_HIP(hipMalloc(&d_unit, h_src.size()));
        CHECK_HIP(hipMalloc(&d_sc, sizeof(float)));
        CHECK_HIP(hipMemcpy(d_src, h_src.data(), h_src.size() * 2, hipMemcpyHostToDevice));

        ink::launch_inkling_quantize_bf16_to_fp8_pertensor(d_src, d_fp8, d_sc, N, N_pad, K, nullptr);
        ink::launch_inkling_cast_bf16_to_fp8_unit(d_src, d_unit, h_src.size(), nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        float h_sc = 0.0f;
        std::vector<uint8_t> h_fp8((size_t)N_pad * K), h_unit(h_src.size());
        CHECK_HIP(hipMemcpy(&h_sc, d_sc, sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_fp8.data(), d_fp8, h_fp8.size(), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_unit.data(), d_unit, h_unit.size(), hipMemcpyDeviceToHost));

        std::vector<float> ref(h_src.size()), got_pt(h_src.size()), got_unit(h_src.size());
        for (size_t i = 0; i < h_src.size(); ++i) {
            ref[i] = h_bf2f(h_src[i]);
            got_pt[i] = decode_fp8_e4m3_host(h_fp8[i]) * h_sc;
            got_unit[i] = decode_fp8_e4m3_host(h_unit[i]);
        }
        bool pad_zero = true;
        for (size_t i = (size_t)N * K; i < (size_t)N_pad * K; ++i) {
            if (h_fp8[i] != 0) { pad_zero = false; break; }
        }
        check_close("inkling_w2_quantize_bf16_to_fp8_pertensor", got_pt, ref, 0.25f);
        check_true("inkling_w2_quantize_bf16_to_fp8_pad_zero", pad_zero);
        check_close("inkling_w2_cast_bf16_to_fp8_unit", got_unit, ref, 0.25f);
        CHECK_HIP(hipFree(d_src)); CHECK_HIP(hipFree(d_fp8));
        CHECK_HIP(hipFree(d_unit)); CHECK_HIP(hipFree(d_sc));
    }

    // 2. Cooperative B=1 Router (d_router_done) exact parity across 2 consecutive calls
    {
        std::mt19937 rng(9202);
        std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
        const int D = 256, E = 128, K = 8;
        const float route_scale = 2.5f;
        std::vector<__hip_bfloat16> hx(D), hw((size_t)E * D);
        std::vector<float> hbias(E);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hw) v = h_f2bf(dist(rng));
        for (auto& v : hbias) v = dist(rng) * 0.1f;

        __hip_bfloat16 *dx = nullptr, *dw = nullptr;
        float *dbias = nullptr, *dlogits = nullptr, *dw_ref = nullptr, *dw_coop = nullptr;
        int32_t *dids_ref = nullptr, *dids_coop = nullptr, *ddone = nullptr;
        CHECK_HIP(hipMalloc(&dx, D * 2));
        CHECK_HIP(hipMalloc(&dw, (size_t)E * D * 2));
        CHECK_HIP(hipMalloc(&dbias, E * 4));
        CHECK_HIP(hipMalloc(&dlogits, E * 4));
        CHECK_HIP(hipMalloc(&dids_ref, K * 4));
        CHECK_HIP(hipMalloc(&dw_ref, K * 4));
        CHECK_HIP(hipMalloc(&dids_coop, K * 4));
        CHECK_HIP(hipMalloc(&dw_coop, K * 4));
        CHECK_HIP(hipMalloc(&ddone, sizeof(int32_t)));
        CHECK_HIP(hipMemset(ddone, 0, sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(dx, hx.data(), D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), (size_t)E * D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dbias, hbias.data(), E * 4, hipMemcpyHostToDevice));

        ink::launch_inkling_router_b1(dx, dw, dbias, dlogits, dids_ref, dw_ref, D, E, K, route_scale, nullptr, nullptr);
        // Run cooperative router twice to verify d_router_done self-reset!
        ink::launch_inkling_router_b1(dx, dw, dbias, dlogits, dids_coop, dw_coop, D, E, K, route_scale, nullptr, ddone);
        ink::launch_inkling_router_b1(dx, dw, dbias, dlogits, dids_coop, dw_coop, D, E, K, route_scale, nullptr, ddone);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<int32_t> hids_ref(K), hids_coop(K);
        std::vector<float> hw_ref(K), hw_coop(K);
        int32_t hdone = -1;
        CHECK_HIP(hipMemcpy(hids_ref.data(), dids_ref, K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hids_coop.data(), dids_coop, K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hw_ref.data(), dw_ref, K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hw_coop.data(), dw_coop, K * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(&hdone, ddone, sizeof(int32_t), hipMemcpyDeviceToHost));

        check_true("inkling_w2_router_b1_coop_ids_exact", hids_ref == hids_coop);
        check_close("inkling_w2_router_b1_coop_weights", hw_coop, hw_ref, 1e-5f);
        check_true("inkling_w2_router_b1_coop_counter_reset", hdone == 0);
        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dbias));
        CHECK_HIP(hipFree(dlogits)); CHECK_HIP(hipFree(dids_ref)); CHECK_HIP(hipFree(dw_ref));
        CHECK_HIP(hipFree(dids_coop)); CHECK_HIP(hipFree(dw_coop)); CHECK_HIP(hipFree(ddone));
    }

    // 3. ctrl_qkv_3x SK4 MFMA + fused out_fp8 parity (T=32, rank=64, D=128)
    {
        std::mt19937 rng(9203);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        const int T = 32, D = 128, rank = 64;
        const float eps = 1e-6f;
        std::vector<float> hd0(T * D), hd1(T * D), hd2(T * D), hmsg(3 * T * D);
        std::vector<__hip_bfloat16> hdown[3], hgain[3], hforg[3], hnw[3];
        for (auto& v : hd0) v = dist(rng);
        for (auto& v : hd1) v = dist(rng);
        for (auto& v : hd2) v = dist(rng);
        for (auto& v : hmsg) v = dist(rng);
        for (int s = 0; s < 3; ++s) {
            hdown[s].resize(rank * 2 * D);
            hgain[s].resize(D * rank);
            hforg[s].resize(D * rank);
            hnw[s].resize(D);
            for (auto& v : hdown[s]) v = h_f2bf(dist(rng) * 0.25f);
            for (auto& v : hgain[s]) v = h_f2bf(dist(rng) * 0.25f);
            for (auto& v : hforg[s]) v = h_f2bf(dist(rng) * 0.25f);
            for (auto& v : hnw[s]) v = h_f2bf(0.8f + dist(rng) * 0.2f);
        }

        // CPU reference
        std::vector<float> ref_out(3 * T * D, 0.0f);
        for (int s = 0; s < 3; ++s) {
            const float* dp = (s == 0) ? hd0.data() : (s == 1 ? hd1.data() : hd2.data());
            for (int t = 0; t < T; ++t) {
                float ss_d = 0.0f, ss_m = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float vd = dp[t * D + d];
                    float vm = hmsg[(s * T + t) * D + d];
                    ss_d += vd * vd; ss_m += vm * vm;
                }
                float inv_d = 1.0f / std::sqrt(ss_d / D + 1e-6f);
                float inv_m = 1.0f / std::sqrt(ss_m / D + 1e-6f);
                std::vector<float> pair(2 * D);
                for (int d = 0; d < D; ++d) {
                    pair[d] = h_bf2f(h_f2bf(dp[t * D + d] * inv_d));
                    pair[D + d] = h_bf2f(h_f2bf(hmsg[(s * T + t) * D + d] * inv_m));
                }
                std::vector<float> ch(rank, 0.0f);
                for (int r = 0; r < rank; ++r) {
                    float a = 0.0f;
                    for (int k = 0; k < 2 * D; ++k) a += pair[k] * h_bf2f(hdown[s][r * 2 * D + k]);
                    ch[r] = h_bf2f(h_f2bf(a));
                }
                std::vector<float> tmp(D);
                float ss_t = 0.0f;
                for (int d = 0; d < D; ++d) {
                    float g = 0.0f, f = 0.0f;
                    for (int r = 0; r < rank; ++r) {
                        g += ch[r] * h_bf2f(hgain[s][d * rank + r]);
                        f += ch[r] * h_bf2f(hforg[s][d * rank + r]);
                    }
                    tmp[d] = (1.0f - std::tanh(f)) * dp[t * D + d] + std::tanh(g) * hmsg[(s * T + t) * D + d];
                    ss_t += tmp[d] * tmp[d];
                }
                float inv_t = 1.0f / std::sqrt(ss_t / D + eps);
                for (int d = 0; d < D; ++d) {
                    ref_out[(s * T + t) * D + d] = h_bf2f(h_f2bf(tmp[d] * inv_t * h_bf2f(hnw[s][d])));
                }
            }
        }

        float *dd0, *dd1, *dd2, *dmsg, *dctmp;
        __hip_bfloat16 *ddown[3], *dgain[3], *dforg[3], *dnw[3], *dpair, *dch, *dout;
        uint8_t* dout_fp8 = nullptr;
        CHECK_HIP(hipMalloc(&dd0, T * D * 4)); CHECK_HIP(hipMalloc(&dd1, T * D * 4));
        CHECK_HIP(hipMalloc(&dd2, T * D * 4)); CHECK_HIP(hipMalloc(&dmsg, 3 * T * D * 4));
        CHECK_HIP(hipMalloc(&dctmp, 3 * T * D * 4));
        CHECK_HIP(hipMalloc(&dpair, 3 * T * 2 * D * 2));
        CHECK_HIP(hipMalloc(&dch, 24 * T * rank * 2));
        CHECK_HIP(hipMalloc(&dout, 3 * T * D * 2));
        CHECK_HIP(hipMalloc(&dout_fp8, 3 * T * D));
        CHECK_HIP(hipMemcpy(dd0, hd0.data(), T * D * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dd1, hd1.data(), T * D * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dd2, hd2.data(), T * D * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dmsg, hmsg.data(), 3 * T * D * 4, hipMemcpyHostToDevice));
        for (int s = 0; s < 3; ++s) {
            CHECK_HIP(hipMalloc(&ddown[s], hdown[s].size() * 2));
            CHECK_HIP(hipMalloc(&dgain[s], hgain[s].size() * 2));
            CHECK_HIP(hipMalloc(&dforg[s], hforg[s].size() * 2));
            CHECK_HIP(hipMalloc(&dnw[s], hnw[s].size() * 2));
            CHECK_HIP(hipMemcpy(ddown[s], hdown[s].data(), hdown[s].size() * 2, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dgain[s], hgain[s].data(), hgain[s].size() * 2, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dforg[s], hforg[s].data(), hforg[s].size() * 2, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dnw[s], hnw[s].data(), hnw[s].size() * 2, hipMemcpyHostToDevice));
        }

        ink::launch_ctrl_qkv_3x(
            dd0, dd1, dd2, dmsg,
            ddown[0], ddown[1], ddown[2],
            dgain[0], dgain[1], dgain[2],
            dforg[0], dforg[1], dforg[2],
            dnw[0], dnw[1], dnw[2],
            dpair, dch, dctmp, dout, T, D, rank, eps, nullptr, false, false, dout_fp8);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> hout(3 * T * D);
        std::vector<uint8_t> hout_fp8(3 * T * D);
        CHECK_HIP(hipMemcpy(hout.data(), dout, hout.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hout_fp8.data(), dout_fp8, hout_fp8.size(), hipMemcpyDeviceToHost));
        std::vector<float> got(3 * T * D), got_fp8(3 * T * D);
        for (size_t i = 0; i < got.size(); ++i) {
            got[i] = h_bf2f(hout[i]);
            got_fp8[i] = decode_fp8_e4m3_host(hout_fp8[i]);
        }
        check_close("inkling_w2_ctrl_qkv_3x_sk4_mfma_bf16", got, ref_out, 5e-2f);
        check_close("inkling_w2_ctrl_qkv_3x_sk4_mfma_fp8", got_fp8, ref_out, 0.25f);
        CHECK_HIP(hipFree(dd0)); CHECK_HIP(hipFree(dd1)); CHECK_HIP(hipFree(dd2));
        CHECK_HIP(hipFree(dmsg)); CHECK_HIP(hipFree(dctmp)); CHECK_HIP(hipFree(dpair));
        CHECK_HIP(hipFree(dch)); CHECK_HIP(hipFree(dout)); CHECK_HIP(hipFree(dout_fp8));
        for (int s = 0; s < 3; ++s) {
            CHECK_HIP(hipFree(ddown[s])); CHECK_HIP(hipFree(dgain[s]));
            CHECK_HIP(hipFree(dforg[s])); CHECK_HIP(hipFree(dnw[s]));
        }
    }

    // 4. Hardware MXFP4 (blgp=4) K128 MoE batched (T=16) and B=1 fused w2 parity
    {
        std::mt19937 rng(9204);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
        const int T = 16, D = 256, inter = 256, E = 4, K = 2;
        const float gate_cap = 30.0f, up_cap = 30.0f;
        std::vector<__hip_bfloat16> hx(T * D);
        for (auto& v : hx) v = h_f2bf(dist(rng));

        // Build exact NVFP4 weights (power-of-2 E4M3 scales = 1.0 -> 0x38 so MXFP4 re-quant is exact!)
        static const uint8_t kNibs[8] = {0, 1, 2, 3, 4, 8 | 1, 8 | 2, 8 | 3};
        static const float kLut[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
                                       -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
        std::vector<uint8_t> hw13((size_t)E * 2 * inter * (D / 2));
        std::vector<uint8_t> hsc13((size_t)E * 2 * inter * (D / 16), 0x38); // 1.0
        std::vector<uint8_t> hw2((size_t)E * D * (inter / 2));
        std::vector<uint8_t> hsc2((size_t)E * D * (inter / 16), 0x38);
        for (auto& b : hw13) b = (uint8_t)(kNibs[rng() % 8] | (kNibs[rng() % 8] << 4));
        for (auto& b : hw2)  b = (uint8_t)(kNibs[rng() % 8] | (kNibs[rng() % 8] << 4));
        std::vector<float> hamax(E, 0.1f);
        float hdenom = 1.0f;

        // Deterministic routing: token t picks experts (t % E) and ((t + 1) % E)
        std::vector<int32_t> hids(T * K);
        std::vector<float> hweights(T * K);
        for (int t = 0; t < T; ++t) {
            hids[t * K + 0] = t % E;
            hids[t * K + 1] = (t + 1) % E;
            hweights[t * K + 0] = 0.6f;
            hweights[t * K + 1] = 0.4f;
        }

        // CPU reference for all T tokens
        std::vector<float> ref_y(T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int kk = 0; kk < K; ++kk) {
                int e = hids[t * K + kk];
                float gam = hweights[t * K + kk];
                float gscale = hamax[e] / hdenom;
                std::vector<float> act(inter, 0.0f);
                for (int j = 0; j < inter; ++j) {
                    float g = 0.0f, u = 0.0f;
                    size_t rg = (size_t)e * 2 * inter + 2 * j;
                    size_t ru = rg + 1;
                    for (int k = 0; k < D; ++k) {
                        float xv = h_bf2f(hx[t * D + k]);
                        uint8_t bg = hw13[rg * (D / 2) + (k / 2)];
                        uint8_t bu = hw13[ru * (D / 2) + (k / 2)];
                        float wg = kLut[(k & 1) ? (bg >> 4) : (bg & 15)];
                        float wu = kLut[(k & 1) ? (bu >> 4) : (bu & 15)];
                        g += xv * wg;
                        u += xv * wu;
                    }
                    g *= gscale; u *= gscale;
                    float sig = 1.0f / (1.0f + std::exp(-g));
                    float gc = std::tanh(g / gate_cap) * gate_cap;
                    float uc = std::tanh(u / up_cap) * up_cap;
                    act[j] = (gc * sig * uc) * gam;
                }
                for (int d = 0; d < D; ++d) {
                    float acc = 0.0f;
                    size_t r2 = (size_t)e * D + d;
                    for (int j = 0; j < inter; ++j) {
                        uint8_t b2 = hw2[r2 * (inter / 2) + (j / 2)];
                        float w2v = kLut[(j & 1) ? (b2 >> 4) : (b2 & 15)];
                        acc += act[j] * w2v;
                    }
                    ref_y[t * D + d] += acc * gscale;
                }
            }
        }

        __hip_bfloat16 *dx, *dy_exp, *dout, *dout_b1;
        uint8_t *dx_fp8, *dact_fp8, *dw13, *dsc13, *dw2, *dsc2, *dw13_k, *ds13_k, *dw2_k, *ds2_k;
        float *damax, *ddenom, *dweights, *dgammas;
        int32_t *dids, *didx, *dinv, *dte, *dtmo, *dtml, *dnt;
        int TK = T * K, mt_max = TK / 16 + E;
        CHECK_HIP(hipMalloc(&dx, T * D * 2));
        CHECK_HIP(hipMalloc(&dx_fp8, T * D));
        CHECK_HIP(hipMalloc(&dact_fp8, TK * inter));
        CHECK_HIP(hipMalloc(&dy_exp, TK * D * 2));
        CHECK_HIP(hipMalloc(&dout, T * D * 2));
        CHECK_HIP(hipMalloc(&dout_b1, D * 2));
        CHECK_HIP(hipMalloc(&dw13, hw13.size())); CHECK_HIP(hipMalloc(&dsc13, hsc13.size()));
        CHECK_HIP(hipMalloc(&dw2, hw2.size()));   CHECK_HIP(hipMalloc(&dsc2, hsc2.size()));
        CHECK_HIP(hipMalloc(&dw13_k, (size_t)E * (inter >> 4) * (D >> 7) * 128 * sizeof(uint4)));
        CHECK_HIP(hipMalloc(&ds13_k, (size_t)E * (inter >> 4) * (D >> 7) * 64 * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&dw2_k,  (size_t)E * (D >> 5) * (inter >> 7) * 128 * sizeof(uint4)));
        CHECK_HIP(hipMalloc(&ds2_k,  (size_t)E * (D >> 5) * (inter >> 7) * 64 * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&damax, E * 4)); CHECK_HIP(hipMalloc(&ddenom, 4));
        CHECK_HIP(hipMalloc(&dids, TK * 4)); CHECK_HIP(hipMalloc(&dweights, TK * 4));
        CHECK_HIP(hipMalloc(&didx, TK * 4)); CHECK_HIP(hipMalloc(&dinv, TK * 4));
        CHECK_HIP(hipMalloc(&dgammas, TK * 4));
        CHECK_HIP(hipMalloc(&dte, mt_max * 4)); CHECK_HIP(hipMalloc(&dtmo, mt_max * 4));
        CHECK_HIP(hipMalloc(&dtml, mt_max * 4)); CHECK_HIP(hipMalloc(&dnt, 4));

        CHECK_HIP(hipMemcpy(dx, hx.data(), T * D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw13, hw13.data(), hw13.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsc13, hsc13.data(), hsc13.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw2, hw2.data(), hw2.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsc2, hsc2.data(), hsc2.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(damax, hamax.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddenom, &hdenom, 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dids, hids.data(), TK * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dweights, hweights.data(), TK * 4, hipMemcpyHostToDevice));

        ink::launch_inkling_swizzle_nvfp4_w13_fp8_k128(dw13, dsc13, dw13_k, ds13_k, E, inter, D, nullptr);
        ink::launch_inkling_swizzle_nvfp4_w2_fp8_k128(dw2, dsc2, dw2_k, ds2_k, E, D, inter, nullptr);
        ink::launch_inkling_cast_bf16_to_fp8_unit(dx, dx_fp8, (size_t)T * D, nullptr);
        ink::launch_moe_build_tiles_gpu(dids, dweights, didx, dgammas, dte, dtmo, dtml, dnt, T, K, E, 16, nullptr, dinv);
        ink::launch_inkling_moe_nvfp4_fp8_k128_mfma(
            dx_fp8, didx, dgammas, dte, dtmo, dtml, dnt, mt_max,
            dw13_k, ds13_k, damax, ddenom, dw2_k, ds2_k, damax, ddenom,
            dact_fp8, dy_exp, D, inter, gate_cap, up_cap, nullptr);
        ink::launch_moe_reduce_topk_bf16(dy_exp, dinv, dout, T, D, K, nullptr);
        // Also test B=1 fused w2 path on token 0!
        ink::launch_inkling_moe_mxfp4_b1_k128(
            dx_fp8, dids, dweights,
            dw13_k, ds13_k, damax, ddenom, dw2_k, ds2_k, damax, ddenom,
            dact_fp8, dy_exp, dout_b1, D, inter, K, gate_cap, up_cap, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> hout(T * D), hout_b1(D);
        CHECK_HIP(hipMemcpy(hout.data(), dout, T * D * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(hout_b1.data(), dout_b1, D * 2, hipMemcpyDeviceToHost));
        std::vector<float> got(T * D), got_b1(D), ref_b1(ref_y.begin(), ref_y.begin() + D);
        for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(hout[i]);
        for (int i = 0; i < D; ++i) got_b1[i] = h_bf2f(hout_b1[i]);
        check_close("inkling_w2_moe_mxfp4_k128_batched", got, ref_y, 0.25f);
        check_close("inkling_w2_moe_mxfp4_k128_b1_fused", got_b1, ref_b1, 0.25f);

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dx_fp8)); CHECK_HIP(hipFree(dact_fp8));
        CHECK_HIP(hipFree(dy_exp)); CHECK_HIP(hipFree(dout)); CHECK_HIP(hipFree(dout_b1));
        CHECK_HIP(hipFree(dw13)); CHECK_HIP(hipFree(dsc13)); CHECK_HIP(hipFree(dw2)); CHECK_HIP(hipFree(dsc2));
        CHECK_HIP(hipFree(dw13_k)); CHECK_HIP(hipFree(ds13_k)); CHECK_HIP(hipFree(dw2_k)); CHECK_HIP(hipFree(ds2_k));
        CHECK_HIP(hipFree(damax)); CHECK_HIP(hipFree(ddenom));
        CHECK_HIP(hipFree(dids)); CHECK_HIP(hipFree(dweights));
        CHECK_HIP(hipFree(didx)); CHECK_HIP(hipFree(dinv)); CHECK_HIP(hipFree(dgammas));
        CHECK_HIP(hipFree(dte)); CHECK_HIP(hipFree(dtmo)); CHECK_HIP(hipFree(dtml)); CHECK_HIP(hipFree(dnt));
    }
}

// Run the two implementations on identical inputs, in the same process.
// Poison the scratch between runs so missing stores cannot pass by accident.
struct PrefillBuffers {
    std::vector<void*> ptrs;

    template<class T> T* alloc(size_t n) {
        T* p;
        CHECK_HIP(hipMalloc(&p, n * sizeof(T)));
        ptrs.push_back(p);
        return p;
    }
    template<class T> T* upload(const std::vector<T>& data) {
        T* p = alloc<T>(data.size());
        CHECK_HIP(hipMemcpy(p, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice));
        return p;
    }
    template<class T> std::vector<T> read(const T* p, size_t n) {
        std::vector<T> data(n);
        CHECK_HIP(hipMemcpy(data.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return data;
    }
    ~PrefillBuffers() {
        for (auto* p : ptrs) CHECK_HIP(hipFree(p));
    }
};

template<class Run>
static void check_prefill_variants(const char* option, const char* name, Run run, const char* candidate = "1") {
    const char* old = std::getenv(option);
    const bool had_value = old != nullptr;
    const std::string saved = old ? old : "";
    setenv(option, "0", 1);
    const auto ref = run(0x5a);
    if (candidate) setenv(option, candidate, 1);
    else unsetenv(option);
    const auto got = run(0xa5);
    if (had_value) setenv(option, saved.c_str(), 1);
    else unsetenv(option);
    check_true(name, !ref.empty() && got == ref);
}

template<int D, int I, int E, int T = 65>
static void test_gfx1100_moe_prefill(const char* name, int active_experts,
                                     const char* option = "WARPGRID_Q4_WMMA_FAST", int default_bm = 0) {
    // Holes in the pool, expert loads of 1, 15, 17, T-33 and T, including the last slot.
    constexpr int K = 2, TK = T * K;
    PrefillBuffers b;
    std::mt19937 rng(145);
    std::vector<int32_t> ids(TK);
    std::vector<__hip_bfloat16> x(T * D);
    for (int t = 0; t < T; ++t) {
        ids[2*t] = E - 2;
        ids[2*t+1] = t < 17 ? 2 : t == 17 ? E/2 : t < 33 ? E/2 + 1 : E - 1;
    }
    for (auto& value : x) value = h_f2bf((int(rng() % 257) - 128) / 256.f);
    auto bytes = [&](int n, int range) {
        std::vector<uint8_t> data(n);
        for (auto& value : data) value = rng() % range;
        return b.upload(data);
    };
    auto* dx = b.upload(x);
    auto* dids = b.upload(ids);
    auto* weights = b.upload(std::vector<float>(TK, 0.5f));
    auto* gs = b.upload(std::vector<float>(E, 0.125f));
    auto *wg = bytes(E*I*D/2, 256), *wu = bytes(E*I*D/2, 256), *wd = bytes(E*I*D/2, 256);
    auto *sg = bytes(E*I*D/16, 48), *su = bytes(E*I*D/16, 48), *sd = bytes(E*I*D/16, 48);
    auto *counts = b.alloc<int>(E), *off = b.alloc<int>(E+1), *cur = b.alloc<int>(E);
    auto *sorted = b.alloc<int>(TK), *inv = b.alloc<int>(TK);
    auto* tiles = b.alloc<int>(1 + 3 * ((TK+15)/16 + E));
    auto *xs = b.alloc<__hip_bfloat16>(TK*D), *act = b.alloc<__hip_bfloat16>(TK*I);
    auto *down = b.alloc<__hip_bfloat16>(TK*D), *out = b.alloc<__hip_bfloat16>(T*D);
    check_prefill_variants(option, name, [&](int fill) {
        CHECK_HIP(hipMemset(act, fill, TK*I*2));
        CHECK_HIP(hipMemset(down, fill, TK*D*2));
        ink::launch_qwen4_moe_nvfp4_prefill(dx, dids, weights, wg, sg, gs, wu, su, gs, wd, sd, gs,
            counts, off, cur, sorted, inv, xs, act, down, out, T, E, D, I, K, nullptr, 0, E, tiles, active_experts);
        CHECK_HIP(hipDeviceSynchronize());
        const auto offsets = b.read(off, E + 1);
        const auto ends = b.read(cur, E);
        std::vector<int> expected(E + 1);
        for (int e : ids) ++expected[e + 1];
        // Check the actual plan as well as the output so a silent fallback fails.
        if (default_bm && !std::getenv(option)) {
            int blocks = 0;
            for (int count : expected) blocks += (count + default_bm - 1) / default_bm;
            if (b.read(tiles, 1)[0] != blocks) return std::vector<uint16_t>{};
        }
        for (int e = 0; e < E; ++e) {
            expected[e + 1] += expected[e];
            if (ends[e] != expected[e + 1]) return std::vector<uint16_t>{};
        }
        if (offsets != expected) return std::vector<uint16_t>{};
        // The scatter uses atomics. Compare in original token/expert order.
        const auto index = b.read(inv, TK);
        auto result = b.read(reinterpret_cast<uint16_t*>(out), T*D);
        for (auto [buf, width] : {std::pair{act, I}, std::pair{down, D}}) {
            const auto rows = b.read(reinterpret_cast<uint16_t*>(buf), TK*width);
            for (int i : index) {
                if (i < 0 || i >= TK) return std::vector<uint16_t>{};
                result.insert(result.end(), rows.begin() + i*width, rows.begin() + (i+1)*width);
            }
        }
        return result;
    }, default_bm ? nullptr : "1");
}

static void test_gfx1100_moe_decode() {
    // Non-contiguous slots, all FP4 nibbles and all E4M3 scale codes.
    constexpr int D = 2048, I = 512, K = 8, E = 11, HC = 4;
    using B = __hip_bfloat16;
    PrefillBuffers b;
    std::mt19937 rng(317);
    auto bf = [&](int n) {
        std::vector<B> v(n);
        for (auto& x : v) x = h_f2bf((int(rng() % 257) - 128) / 1024.f);
        return b.upload(v);
    };
    auto bytes = [&](int n) {
        std::vector<uint8_t> v(n);
        for (auto& x : v) x = uint8_t(rng());
        return b.upload(v);
    };
    // Mix exponents so an accidental scalar reduction cannot pass just
    // because all inputs are exact multiples of the same power of two.
    std::vector<B> input(D);
    for (B& v : input)
        v = h_f2bf(std::ldexp(float(int(rng() % 257) - 128), -9 - int(rng() % 18)));
    auto* x = b.upload(input);
    auto* ids = b.upload(std::vector<int32_t>{10, 2, 8, 0, 3, 6, 9, 5});
    auto* weights = b.upload(std::vector<float>{.21f, .19f, .16f, .15f, .12f, .08f, .06f, .03f});
    auto* gs = b.upload(std::vector<float>(E, 0.001f));
    auto *wg = bytes(E*I*D/2), *wu = bytes(E*I*D/2), *wd = bytes(E*I*D/2);
    auto *sg = bytes(E*I*D/16), *su = bytes(E*I*D/16), *sd = bytes(E*I*D/16);
    auto *shg = bf(I*D), *shu = bf(I*D), *shd = bf(I*D), *gl = bf(D);
    auto *act = b.alloc<B>(K*I), *sh_act = b.alloc<B>(I), *logit = b.alloc<B>(1);
    auto *out = b.alloc<B>(D), *hyper = b.alloc<B>(HC*D), *base = bf(HC*D), *inj = bf(HC);
    check_prefill_variants("WARPGRID_Q4_MOE_DECODE_PACKED", "gfx1100_nvfp4_moe_decode_exact", [&](int fill) {
        CHECK_HIP(hipMemset(act, fill, K*I*sizeof(B)));
        CHECK_HIP(hipMemset(sh_act, fill, I*sizeof(B)));
        CHECK_HIP(hipMemset(logit, fill, sizeof(B)));
        CHECK_HIP(hipMemset(out, fill, D*sizeof(B)));
        CHECK_HIP(hipMemcpy(hyper, base, HC*D*sizeof(B), hipMemcpyDeviceToDevice));
        ink::launch_qwen4_moe_shared_nvfp4(x, ids, weights, wg, sg, gs, wu, su, gs, wd, sd, gs,
            shg, shu, shd, gl, act, sh_act, logit, out, hyper, inj, HC, 1, D, I, I, K, nullptr, 0, E);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<uint16_t> result;
        for (auto [buf, size] : {std::pair{act, K*I}, {sh_act, I}, {logit, 1}, {out, D}, {hyper, HC*D}}) {
            const auto bits = b.read(reinterpret_cast<uint16_t*>(buf), size);
            for (auto v : bits) if ((v & 0x7f80) == 0x7f80) return std::vector<uint16_t>{};
            result.insert(result.end(), bits.begin(), bits.end());
        }
        return result;
    });
}

static void test_gfx1100_decode_experts() {
    constexpr size_t weights = 256 * 16, scales = 9 * 16, span = weights + scales;
    constexpr size_t stride = 3 * span + 16;
    constexpr int slots = 11, count = ink::Qwen4ExpertBatch::capacity;
    PrefillBuffers b;
    ink::Qwen4ExpertBatch batch{};
    ink::Qwen4ExpertPool pool{};
    uint8_t* host = nullptr;
    void* device = nullptr;
    CHECK_HIP(hipHostMalloc(&host, count * stride, hipHostMallocMapped));
    CHECK_HIP(hipHostGetDevicePointer(&device, host, 0));
    for (int p = 0; p < 3; ++p) {
        pool.weights[p] = b.alloc<uint8_t>(slots * weights);
        pool.scales[p] = b.alloc<uint8_t>(slots * scales);
        pool.globals[p] = b.alloc<float>(slots);
        CHECK_HIP(hipMemset(pool.weights[p], 0, slots * weights));
    }
    std::mt19937 rng(402);
    for (int i = 0; i < count; ++i) {
        auto* src = host + i * stride;
        for (size_t j = 0; j < 3 * span; ++j) src[j] = uint8_t(rng());
        for (int p = 0; p < 3; ++p) reinterpret_cast<float*>(src + 3 * span)[p] = 1.f + i * 3 + p;
        batch.entries[i] = {static_cast<const uint8_t*>(device) + i * stride, (i * 7 + 1) % slots};
    }
    bool ok = true;
    for (int n : {1, 3, count}) {
        ink::launch_qwen4_expert_gather(batch, n, pool, weights, scales, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        for (int p = 0; p < 3; ++p) {
            const auto w = b.read(pool.weights[p], slots * weights);
            const auto sc = b.read(pool.scales[p], slots * scales);
            const auto gs = b.read(pool.globals[p], slots);
            for (int i = 0; i < count; ++i) {
                const auto* src = host + i * stride;
                const int slot = batch.entries[i].slot;
                if (i >= n) {
                    ok &= w[slot * weights] == 0;
                    continue;
                }
                ok &= !std::memcmp(w.data() + slot * weights, src + p * span, weights);
                ok &= !std::memcmp(sc.data() + slot * scales, src + p * span + weights, scales);
                ok &= gs[slot] == 1.f + i * 3 + p;
            }
        }
    }
    CHECK_HIP(hipHostFree(host));
    check_true("gfx1100_decode_expert_gather_exact", ok);
}

static void test_gfx1100_projected_conv() {
    constexpr int T = 65, C = 8192, Z = 4096, H = 32;
    PrefillBuffers b;
    std::mt19937 rng(82);
    auto input = [&](int n) {
        std::vector<__hip_bfloat16> data(n);
        for (auto& v : data) v = h_f2bf((int(rng() % 257) - 128) / 256.f);
        return b.upload(data);
    };
    auto *packed = input(T*(C+Z+2*H)), *w = input(C*4), *initial = input(3*C);
    auto *state = b.alloc<__hip_bfloat16>(3*C), *qkv = b.alloc<__hip_bfloat16>(T*C);
    auto *dst = b.alloc<__hip_bfloat16>(T*(C+Z+2*H));
    auto *z = dst+T*C, *a = z+T*Z, *beta = a+T*H;
    check_prefill_variants("WARPGRID_Q4_PROJECTED_CONV", "gfx1100_projected_conv_state_exact", [&](int fill) {
        CHECK_HIP(hipMemcpy(state, initial, 3*C*2, hipMemcpyDeviceToDevice));
        CHECK_HIP(hipMemset(dst, fill, T*(C+Z+2*H)*2));
        if (!ink::try_qwen4_projected_conv_gfx1100(packed, w, state, dst, z, a, beta, T, nullptr)) {
            ink::launch_qwen4_split_4way(packed, qkv, C, z, Z, a, H, beta, H, T, nullptr);
            ink::launch_qwen4_causal_conv1d_silu(qkv, w, state, dst, T, C, 4, nullptr);
        }
        auto result = b.read(reinterpret_cast<uint16_t*>(dst), T*(C+Z+2*H));
        const auto memory = b.read(reinterpret_cast<uint16_t*>(state), 3*C);
        result.insert(result.end(), memory.begin(), memory.end());
        return result;
    });
}

static void test_gfx1100_delta_prefill() {
    constexpr int N = 2049, S = 32 * 128 * 128;
    PrefillBuffers b;
    std::mt19937 rng(391);
    auto input = [&](int n) {
        std::vector<__hip_bfloat16> data(n);
        for (auto& v : data) v = h_f2bf((int(rng() % 257) - 128) / 256.f);
        return b.upload(data);
    };
    auto *qkv = input(N*8192), *a = input(N*32), *beta = input(N*32), *al = input(32), *dt = input(32);
    auto *out = b.alloc<__hip_bfloat16>(N*4096), *scratch = b.alloc<__hip_bfloat16>(N*12352);
    std::vector<float> initial(S);
    for (auto& v : initial) v = (int(rng() % 257) - 128) / 256.f;
    auto *state = b.alloc<float>(S);
    std::vector<__hip_bfloat16> full_tiles;
    for (int t : {15, 16, 17, 2047, 2048, 2049}) {
        auto run = [&](std::span<__hip_bfloat16> workspace) {
            CHECK_HIP(hipMemset(out, workspace.empty() ? 0 : 0xff, t*4096*2));
            CHECK_HIP(hipMemcpy(state, initial.data(), S*sizeof(float), hipMemcpyHostToDevice));
            ink::launch_qwen4_gated_delta_rule(qkv, a, beta, al, dt, state, out, t, 16, 32, 128,
                                                nullptr, nullptr, workspace);
        };
        run({});
        const auto ref = b.read(out, t*4096);
        const auto memory = b.read(state, S);
        CHECK_HIP(hipMemset(scratch, 0xff, t*12352*2));
        run({scratch, size_t(t)*12352});
        const auto got = b.read(out, t*4096);
        const auto updated = b.read(state, S);
        // Appending one token selects the guarded scan for the same prefix.
        if (t == 2048) full_tiles = got;
        if (t == 2049)
            check_true("gfx1100_delta_full_tiles_exact",
                       !std::memcmp(full_tiles.data(), got.data(), 2048*4096*2));
        // 15 tokens cannot fill a tile. At 17 tokens the second tile cannot fit.
        if (t == 15 || t == 17) {
            check_true("gfx1100_delta_fallback_exact", memory == updated &&
                       !std::memcmp(ref.data(), got.data(), t*4096*2));
            continue;
        }
        auto close = [](const auto& x, const auto& y) {
            double err = 0, energy = 0;
            for (size_t i = 0; i < x.size(); ++i) {
                double a = float(x[i]), diff = a - float(y[i]);
                err += diff * diff;
                energy += a * a;
            }
            return energy > 0 && err > 0 && err < 1e-4 * energy;
        };
        check_true("gfx1100_delta_wmma_relative_error_below_1pct",
                   close(ref, got) && close(memory, updated));
    }
}

static void test_gfx1100_qsa_wmma() {
    // Adjacent queries straddle complete groups. The last query has no partner.
    constexpr int T = 257, start = 4096, groups = (start + T) / 4;
    PrefillBuffers b;
    std::mt19937 rng(251);
    auto input = [&](int n) {
        std::vector<__hip_bfloat16> data(n);
        for (auto& v : data) v = h_f2bf((int(rng() % 257) - 128) / 256.f);
        return b.upload(data);
    };
    auto *q = input(T*4096), *gate = input(T*4096), *k = input((start+T)*512), *v = input((start+T)*512);
    auto *iq = input(T*512), *ck = input(groups*128);
    auto *out = b.alloc<__hip_bfloat16>(T*4096);
    auto *scores = b.alloc<float>(T*groups);
    auto *sel = b.alloc<int>(T*512);
    // Splitting the same causal rows into short batches selects the scalar
    // reference. A smaller budget exercises full-group DPP on the long batch.
    auto run = [&](bool split, int budget = 2048) {
        CHECK_HIP(hipMemset(out, split ? 0 : 0xff, T*4096*2));
        const int step = split ? 129 : T;
        for (int i = 0; i < T; i += step) {
            ink::launch_qwen4_sparse_attn(q + i*4096, gate + i*4096, k, v, iq + i*512, ck, scores,
                                          sel, out + i*4096, std::min(step, T-i), start+i,
                                          16, 2, 256, 4, 128, 4, budget, nullptr);
        }
        return b.read(out, T*4096);
    };
    const auto short_ref = run(true, 1024);
    const auto full_tiles = run(false, 1024);
    check_true("gfx1100_qsa_full_tiles_exact",
               !std::memcmp(short_ref.data(), full_tiles.data(), T*4096*2));
    for (bool ties : {false, true}) {
        if (ties) CHECK_HIP(hipMemset(iq, 0, T*512*2));
        const auto ref = run(true);
        const auto got = run(false);
        bool ok = std::memcmp(ref.data(), got.data(), T*4096*2) != 0;
        for (int t = 0; t < T; ++t) {
            double err = 0, norm = 0;
            for (int i = t*4096; i < (t+1)*4096; ++i) {
                double a = h_bf2f(ref[i]), d = h_bf2f(got[i]) - a;
                err += d*d;
                norm += a*a;
            }
            ok &= std::isfinite(err) && err < 0.003 * 0.003 * norm;
        }
        check_true(ties ? "gfx1100_qsa_wmma_ties" : "gfx1100_qsa_wmma_odd", ok);
    }
    // Changing K or V at the second query must affect only that query.
    // Probe the second 32 features of K, which both half-waves must load.
    const auto before = run(false);
    std::vector<__hip_bfloat16> row(512, h_f2bf(16.f));
    auto* key = k + (start+1)*512 + 32;
    const auto saved = b.read(key, 32);
    CHECK_HIP(hipMemcpy(key, row.data(), 32*2, hipMemcpyHostToDevice));
    const auto changed_key = run(false);
    check_true("gfx1100_qsa_wmma_key_causal",
               !std::memcmp(before.data(), changed_key.data(), 4096*2) &&
               std::memcmp(before.data()+4096, changed_key.data()+4096, 4096*2));
    CHECK_HIP(hipMemcpy(key, saved.data(), 32*2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(v + (start+1)*512, row.data(), 512*2, hipMemcpyHostToDevice));
    const auto after = run(false);
    check_true("gfx1100_qsa_wmma_causal",
               !std::memcmp(before.data(), after.data(), 4096*2) &&
               std::memcmp(before.data()+4096, after.data()+4096, 4096*2));
}

static void test_gfx1100_long_qsa() {
    // A ragged final tile near 384 Ki tokens, including causal masking.
    constexpr int T = 19, end = 393213, groups = end/4, budget = 2048;
    PrefillBuffers b;
    std::mt19937 rng(197);
    auto bf = [&](int n) {
        std::vector<__hip_bfloat16> data(n);
        for (auto& v : data) v = h_f2bf((int(rng() % 257) - 128) / 256.f);
        return b.upload(data);
    };
    auto *iq = bf(T*4*128), *ck = bf(groups*128);
    // The score kernel uses the full 4x128 indexer. A small attention head
    // keeps the test's independent K/V caches below 50 MiB.
    auto *q = bf(T*32), *gate = bf(T*32), *kc = bf(end*32), *vc = bf(end*32);
    auto* out = b.alloc<__hip_bfloat16>(T*32);
    auto* scores = b.alloc<float>(T*groups);
    auto* sel = b.alloc<int>(T*(budget/4));
    auto run = [&](int fill) {
        CHECK_HIP(hipMemset(scores, fill, T*groups*4));
        CHECK_HIP(hipMemset(sel, fill, T*(budget/4)*4));
        ink::launch_qwen4_sparse_attn(q, gate, kc, vc, iq, ck, scores, sel, out,
                                      T, end-T, 1, 1, 32, 4, 128, 4, budget, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        auto result = b.read(reinterpret_cast<uint32_t*>(scores), T*groups);
        const auto ids = b.read(sel, T*(budget/4));
        result.insert(result.end(), ids.begin(), ids.end());
        return result;
    };
    check_prefill_variants("WARPGRID_Q4_QSA_TILED", "gfx1100_long_qsa_scores_and_ids_exact", run);
    auto decode = [&](int fill) {
        CHECK_HIP(hipMemset(sel, fill, (budget/4) * sizeof(int)));
        ink::launch_qwen4_sparse_attn(q, gate, kc, vc, iq, ck, scores, sel, out,
                                      1, end-1, 1, 1, 32, 4, 128, 4, budget, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        auto result = b.read(sel, budget/4);
        const auto attention = b.read(reinterpret_cast<uint16_t*>(out), 32);
        result.insert(result.end(), attention.begin(), attention.end());
        return result;
    };
    check_prefill_variants("WARPGRID_Q4_QSA_DECODE_RADIX", "gfx1100_decode_qsa_radix_exact", decode);
    // A tied cutoff must still keep sink and recent groups, then resolve
    // ties in the original order. All positive values land in one bin.
    CHECK_HIP(hipMemset(iq, 0x3f, T*4*128*2));
    CHECK_HIP(hipMemset(ck, 0x3f, groups*128*2));
    check_prefill_variants("WARPGRID_Q4_QSA_TILED", "gfx1100_long_qsa_ties_exact", run);
    check_prefill_variants("WARPGRID_Q4_QSA_DECODE_RADIX", "gfx1100_decode_qsa_ties_exact", decode);
}

static void test_gfx1100_decode_attention() {
    constexpr int rows = 8196, dim = 16 * 256, kv = 2 * 256;
    constexpr size_t capacity = 256 * 16 * 258;  // single-slot split workspace
    PrefillBuffers b;
    std::mt19937 rng(638);
    auto bf = [&](int n, float scale) {
        std::vector<__hip_bfloat16> data(n);
        for (auto& v : data) v = h_f2bf((int(rng() % 8193) - 4096) * scale / 4096.0f);
        return b.upload(data);
    };
    auto *q = bf(dim, 3), *gate = bf(dim, 2), *k = bf(rows * kv, 3), *v = bf(rows * kv, 1);
    auto *iq = bf(4 * 128, 1), *ck = bf(rows / 4 * 128, 1);
    auto *scores = b.alloc<float>(rows / 4), *scratch = b.alloc<float>(capacity);
    auto* sel = b.alloc<int32_t>(512);
    auto* out = b.alloc<__hip_bfloat16>(dim);
    bool used = false, ok = true;
    check_prefill_variants("WARPGRID_Q4_ATTN_DECODE", "gfx1100_decode_attention_exact", [&](int fill) {
        std::vector<uint16_t> result;
        for (int n : {1, 31, 127, 128, 511, 512, 1023, 2047, 2048, 2049, 2050, 2051, 2052, 8195}) {
            auto run = [&](size_t available) {
                CHECK_HIP(hipMemset(out, fill, dim * 2));
                CHECK_HIP(hipMemset(scratch, 0xff, capacity * sizeof(float)));
                ink::launch_qwen4_sparse_attn(q, gate, k, v, iq, ck, scores, sel, out,
                    1, n - 1, 16, 2, 256, 4, 128, 4, 2048, nullptr, nullptr, {scratch, available});
                CHECK_HIP(hipDeviceSynchronize());
                return b.read(reinterpret_cast<uint16_t*>(out), dim);
            };
            const auto actual = run(capacity);
            for (uint16_t bits : actual) ok &= (bits & 0x7f80) != 0x7f80;
            result.insert(result.end(), actual.begin(), actual.end());
            if (n == 8195) {
                // Ensure we really exercised both kernels, including the fallback.
                const bool touched = std::isfinite(b.read(scratch, 1)[0]);
                if (fill == 0xa5) used = touched;
                else ok &= !touched;
                ok &= run(1) == actual;
                ok &= !std::isfinite(b.read(scratch, 1)[0]);
            }
        }
        return result;
    });
    check_true("gfx1100_decode_attention_workspace", used && ok);
}

// Poison the stage except for the token written by QK prep. The host copy
// of that token deliberately differs, so accidentally fetching it will fail.
static void test_gfx1100_decode_kv() {
    constexpr int rows = 16388, kv = 2*256, dim = 16*256, budget = 2048;
    constexpr size_t bytes = rows * kv * sizeof(__hip_bfloat16);
    PrefillBuffers b;
    std::mt19937 rng(401);
    auto random_bf = [&]() { return h_f2bf((int(rng() % 257) - 128) / 256.f); };
    auto bf = [&](int n) {
        std::vector<__hip_bfloat16> data(n);
        for (auto& v : data) v = random_bf();
        return b.upload(data);
    };
    __hip_bfloat16* host = nullptr;
    void* mapped = nullptr;
    CHECK_HIP(hipHostMalloc(&host, 2 * bytes, hipHostMallocMapped));
    CHECK_HIP(hipHostGetDevicePointer(&mapped, host, 0));
    const auto* device = static_cast<const __hip_bfloat16*>(mapped);
    ink::Qwen4MappedKV history{device, device + rows * kv};
    for (int i = 0; i < 2 * rows * kv; ++i) host[i] = random_bf();
    auto *q = bf(dim), *gate = bf(dim), *iq = bf(4*128), *ck = bf(rows/4*128);
    auto *kc = b.alloc<__hip_bfloat16>(rows*kv), *vc = b.alloc<__hip_bfloat16>(rows*kv);
    auto* out = b.alloc<__hip_bfloat16>(dim);
    auto* scores = b.alloc<float>(rows/4);
    auto* sel = b.alloc<int>(budget/4);
    bool ok = true;
    for (int pos : {2048, 2049, 2050, 2051, 2052, 8192, 16382, 16383, 16384, 16385, 16386, 16387}) {
        if (pos == 16386) CHECK_HIP(hipMemset(iq, 0, 4*128*2)); // tied cutoff
        auto run = [&](bool gather) {
            if (gather) {
                CHECK_HIP(hipMemset(kc, 0xff, bytes));
                CHECK_HIP(hipMemset(vc, 0xff, bytes));
            } else {
                CHECK_HIP(hipMemcpy(kc, host, bytes, hipMemcpyHostToDevice));
                CHECK_HIP(hipMemcpy(vc, host + rows * kv, bytes, hipMemcpyHostToDevice));
            }
            CHECK_HIP(hipMemset(kc + pos * kv, 0, kv * 2));
            CHECK_HIP(hipMemset(vc + pos * kv, 0, kv * 2));
            ink::launch_qwen4_sparse_attn(q, gate, kc, vc, iq, ck, scores, sel, out,
                1, pos, 16, 2, 256, 4, 128, 4, budget, nullptr, gather ? &history : nullptr);
            CHECK_HIP(hipDeviceSynchronize());
            return std::pair{b.read(sel, budget/4), b.read(reinterpret_cast<uint16_t*>(out), dim)};
        };
        const auto ref = run(false);
        const auto got = run(true);
        ok &= got == ref;
        for (uint16_t v : got.second) ok &= (v & 0x7f80) != 0x7f80;
        if (pos > budget + 4) {
            // No writes to unselected rows or to the current token.
            const auto stage = b.read(reinterpret_cast<uint16_t*>(kc), (pos + 1) * kv);
            for (int row = 0; row < pos; row += 4) {
                if (row / 4 >= (pos + 1) / 4) continue;
                if (std::find(got.first.begin(), got.first.end(), row / 4) == got.first.end())
                    ok &= stage[row * kv] == 0xffff;
            }
            ok &= stage[pos * kv] == 0;
        }
    }
    CHECK_HIP(hipHostFree(host));
    check_true("gfx1100_decode_selected_kv_exact", ok);
}

static void test_rocm_exl3_bits_x2_all_rates() {
    const uint32_t rates[] = {2u, 3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 16u};
    std::mt19937 rng(7771u);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);
    std::uniform_real_distribution<float> fdist(-0.4f, 0.4f);

    {
        const uint32_t M = 4u, K = 256u;
        std::vector<float> hx((size_t)M * K), h_ref((size_t)M * K);
        std::vector<uint16_t> h_suh(K);
        for (auto& v : hx) v = fdist(rng);
        for (auto& s : h_suh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t k = 0; k < K; ++k) {
                h_ref[(size_t)m * K + k] = hx[(size_t)m * K + k] * ink::exl3_f16_bits_to_f32(h_suh[k]);
            }
            ink::exl3_fwht128_cpu(h_ref.data() + (size_t)m * K, K);
        }
        float *dx = nullptr, *dxh = nullptr;
        uint16_t* dsuh = nullptr;
        CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&dxh, hx.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&dsuh, h_suh.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsuh, h_suh.data(), h_suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        ink::rocm_exl3::launch_hadamard128_pre(dx, dsuh, dxh, M, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> hgot(hx.size());
        CHECK_HIP(hipMemcpy(hgot.data(), dxh, hgot.size() * sizeof(float), hipMemcpyDeviceToHost));
        check_close("rocm_exl3_hadamard128_pre", hgot, h_ref, 2e-5f, 1e-4f);
        CHECK_HIP(hipFree(dx));
        CHECK_HIP(hipFree(dxh));
        CHECK_HIP(hipFree(dsuh));
    }

    for (uint32_t bx2 : rates) {
        const uint32_t K = 128u, N = 128u;
        size_t nwords = (size_t)(K / 16u) * (N / 16u) * ink::exl3_tile_words(bx2);
        std::vector<uint32_t> h_trellis(nwords);
        for (auto& w : h_trellis) w = u32dist(rng);

        std::vector<float> ref_w((size_t)N * K, 0.0f);
        size_t tile_w = ink::exl3_tile_words(bx2);
        for (uint32_t tk = 0; tk < K / 16u; ++tk) {
            for (uint32_t tn = 0; tn < N / 16u; ++tn) {
                float tile[16][16];
                ink::exl3_decode_tile_cpu(h_trellis.data() + ((size_t)tk * (N / 16u) + tn) * tile_w, (int)bx2, tile);
                for (int r = 0; r < 16; ++r) {
                    for (int c = 0; c < 16; ++c) {
                        ref_w[(size_t)(tn * 16u + (uint32_t)c) * K + (tk * 16u + (uint32_t)r)] = tile[r][c];
                    }
                }
            }
        }
        uint32_t* d_t = nullptr;
        uint16_t* d_w = nullptr;
        CHECK_HIP(hipMalloc(&d_t, h_trellis.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMalloc(&d_w, (size_t)N * K * sizeof(uint16_t)));
        CHECK_HIP(hipMemcpy(d_t, h_trellis.data(), h_trellis.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        ink::rocm_exl3::launch_exl3_dequant_f16(reinterpret_cast<const uint8_t*>(d_t), d_w, N, K, bx2, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<uint16_t> h_w((size_t)N * K);
        CHECK_HIP(hipMemcpy(h_w.data(), d_w, h_w.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
        bool exact = true;
        for (size_t i = 0; i < h_w.size(); ++i) {
            if (h_w[i] != ink::exl3_f32_to_f16_bits(ref_w[i])) {
                exact = false;
                break;
            }
        }
        char label[96];
        std::snprintf(label, sizeof(label), "rocm_exl3_mul1_unpack_bit_exact_bx2_%u", bx2);
        check_true(label, exact);

        for (uint32_t M : {1u, 4u, 32u}) {
            std::vector<float> hx((size_t)M * K), h_ref((size_t)M * N, 0.0f);
            std::vector<uint16_t> h_suh(K), h_svh(N);
            for (auto& v : hx) v = fdist(rng);
            for (auto& s : h_suh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);
            for (auto& s : h_svh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);
            ink::exl3_gemv_cpu(hx.data(), h_trellis.data(), h_suh.data(), h_svh.data(), h_ref.data(), M, N, K, (int)bx2);

            float *dx = nullptr, *dxh = nullptr, *dy = nullptr;
            uint16_t *dsu = nullptr, *dsv = nullptr;
            CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&dxh, hx.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&dy, h_ref.size() * sizeof(float)));
            CHECK_HIP(hipMalloc(&dsu, h_suh.size() * sizeof(uint16_t)));
            CHECK_HIP(hipMalloc(&dsv, h_svh.size() * sizeof(uint16_t)));
            CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dsu, h_suh.data(), h_suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dsv, h_svh.data(), h_svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

            ink::rocm_exl3::launch_exl3_gemv(dx, reinterpret_cast<const uint8_t*>(d_t), dsu, dsv, dxh, dy, M, N, K, bx2, nullptr);
            CHECK_HIP(hipDeviceSynchronize());
            std::vector<float> hgot(h_ref.size());
            CHECK_HIP(hipMemcpy(hgot.data(), dy, hgot.size() * sizeof(float), hipMemcpyDeviceToHost));
            std::snprintf(label, sizeof(label), "rocm_exl3_gemv_bx2_%u_M_%u", bx2, M);
            check_close(label, hgot, h_ref, (M > 1u) ? 2.5e-2f : 2e-3f, 2e-2f);

            CHECK_HIP(hipFree(dx));
            CHECK_HIP(hipFree(dxh));
            CHECK_HIP(hipFree(dy));
            CHECK_HIP(hipFree(dsu));
            CHECK_HIP(hipFree(dsv));
        }

        CHECK_HIP(hipFree(d_t));
        CHECK_HIP(hipFree(d_w));
    }
}

static void test_rocm_exl3_mixed_bit_moe_parity() {
    std::mt19937 rng(9123u);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);
    std::uniform_real_distribution<float> fdist(-0.15f, 0.15f);

    const uint32_t E = 4u;
    const uint32_t top_k = 2u;
    const uint32_t D_lat = 128u;
    const uint32_t I = 128u;
    const float clamp_scale = 8.0f;
    const std::vector<uint8_t> h_w1_bx2 = {2u, 3u, 4u, 5u};
    const std::vector<uint8_t> h_w2_bx2 = {5u, 2u, 4u, 3u};

    std::vector<uint64_t> h_w1_off(E, 0ull), h_w2_off(E, 0ull);
    std::vector<std::vector<uint32_t>> w1_words(E), w2_words(E);
    std::vector<uint8_t> h_w1_buf, h_w2_buf;
    for (uint32_t e = 0; e < E; ++e) {
        h_w1_off[e] = h_w1_buf.size();
        size_t nw1 = (size_t)(D_lat / 16u) * (I / 16u) * ink::exl3_tile_words(h_w1_bx2[e]);
        w1_words[e].resize(nw1);
        for (auto& w : w1_words[e]) w = u32dist(rng);
        size_t b1 = nw1 * sizeof(uint32_t);
        size_t p1 = h_w1_buf.size();
        h_w1_buf.resize(p1 + b1);
        std::memcpy(h_w1_buf.data() + p1, w1_words[e].data(), b1);

        h_w2_off[e] = h_w2_buf.size();
        size_t nw2 = (size_t)(I / 16u) * (D_lat / 16u) * ink::exl3_tile_words(h_w2_bx2[e]);
        w2_words[e].resize(nw2);
        for (auto& w : w2_words[e]) w = u32dist(rng);
        size_t b2 = nw2 * sizeof(uint32_t);
        size_t p2 = h_w2_buf.size();
        h_w2_buf.resize(p2 + b2);
        std::memcpy(h_w2_buf.data() + p2, w2_words[e].data(), b2);
    }

    std::vector<uint16_t> h_w1_suh((size_t)E * D_lat), h_w1_svh((size_t)E * I);
    std::vector<uint16_t> h_w2_suh((size_t)E * I), h_w2_svh((size_t)E * D_lat);
    for (auto& s : h_w1_suh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);
    for (auto& s : h_w1_svh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);
    for (auto& s : h_w2_suh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);
    for (auto& s : h_w2_svh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);

    uint8_t *d_w1_tr = nullptr, *d_w2_tr = nullptr, *d_w1_bx2 = nullptr, *d_w2_bx2 = nullptr;
    uint64_t *d_w1_off = nullptr, *d_w2_off = nullptr;
    uint16_t *d_w1_suh = nullptr, *d_w1_svh = nullptr, *d_w2_suh = nullptr, *d_w2_svh = nullptr;
    CHECK_HIP(hipMalloc(&d_w1_tr, h_w1_buf.size()));
    CHECK_HIP(hipMalloc(&d_w2_tr, h_w2_buf.size()));
    CHECK_HIP(hipMalloc(&d_w1_bx2, E));
    CHECK_HIP(hipMalloc(&d_w2_bx2, E));
    CHECK_HIP(hipMalloc(&d_w1_off, E * sizeof(uint64_t)));
    CHECK_HIP(hipMalloc(&d_w2_off, E * sizeof(uint64_t)));
    CHECK_HIP(hipMalloc(&d_w1_suh, h_w1_suh.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_w1_svh, h_w1_svh.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_w2_suh, h_w2_suh.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_w2_svh, h_w2_svh.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMemcpy(d_w1_tr, h_w1_buf.data(), h_w1_buf.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_tr, h_w2_buf.data(), h_w2_buf.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_bx2, h_w1_bx2.data(), E, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_bx2, h_w2_bx2.data(), E, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_off, h_w1_off.data(), E * sizeof(uint64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_off, h_w2_off.data(), E * sizeof(uint64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_suh, h_w1_suh.data(), h_w1_suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_svh, h_w1_svh.data(), h_w1_svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_suh, h_w2_suh.data(), h_w2_suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_svh, h_w2_svh.data(), h_w2_svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    for (uint32_t T : {2u, 20u, 64u}) {
        std::vector<uint16_t> h_x_bf16((size_t)T * D_lat);
        std::vector<float> h_x_f32((size_t)T * D_lat);
        for (size_t i = 0; i < h_x_f32.size(); ++i) {
            uint16_t b = ink::exl3_f32_to_bf16_rn_bits(fdist(rng));
            h_x_bf16[i] = b;
            uint32_t u = (uint32_t)b << 16;
            float fv = 0.0f;
            std::memcpy(&fv, &u, sizeof(fv));
            h_x_f32[i] = fv;
        }
        std::vector<int32_t> h_ids((size_t)T * top_k);
        std::vector<float> h_wts((size_t)T * top_k);
        for (uint32_t t = 0; t < T; ++t) {
            h_ids[(size_t)t * top_k + 0u] = (int32_t)((t * 2u) % E);
            h_ids[(size_t)t * top_k + 1u] = (int32_t)((t * 2u + 1u) % E);
            h_wts[(size_t)t * top_k + 0u] = 0.6f;
            h_wts[(size_t)t * top_k + 1u] = 0.4f;
        }

        std::vector<float> ref_out((size_t)T * D_lat, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t e = (uint32_t)h_ids[(size_t)t * top_k + k];
                float w = h_wts[(size_t)t * top_k + k];
                std::vector<float> inter(I, 0.0f);
                ink::exl3_gemv_cpu(
                    h_x_f32.data() + (size_t)t * D_lat,
                    w1_words[e].data(),
                    h_w1_suh.data() + (size_t)e * D_lat,
                    h_w1_svh.data() + (size_t)e * I,
                    inter.data(), 1u, I, D_lat, (int)h_w1_bx2[e]);
                for (uint32_t i = 0; i < I; ++i) {
                    float v = inter[i];
                    if (v <= 0.0f) {
                        inter[i] = 0.0f;
                    } else {
                        float c = clamp_scale * std::tanh(std::min(v / clamp_scale, 20.0f));
                        uint16_t cb_bits = ink::exl3_f32_to_bf16_rn_bits(c);
                        uint32_t cu = (uint32_t)cb_bits << 16;
                        float cb = 0.0f;
                        std::memcpy(&cb, &cu, sizeof(cb));
                        inter[i] = cb * cb;
                    }
                }
                std::vector<float> y2(D_lat, 0.0f);
                ink::exl3_gemv_cpu(
                    inter.data(),
                    w2_words[e].data(),
                    h_w2_suh.data() + (size_t)e * I,
                    h_w2_svh.data() + (size_t)e * D_lat,
                    y2.data(), 1u, D_lat, I, (int)h_w2_bx2[e]);
                for (uint32_t d = 0; d < D_lat; ++d) {
                    ref_out[(size_t)t * D_lat + d] += w * y2[d];
                }
            }
        }

        uint16_t* d_x = nullptr;
        int32_t* d_ids = nullptr;
        float *d_wts = nullptr, *d_inter = nullptr, *d_out = nullptr;
        CHECK_HIP(hipMalloc(&d_x, h_x_bf16.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_wts, h_wts.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_inter, (size_t)T * top_k * I * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out, (size_t)T * D_lat * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), hipMemcpyHostToDevice));

        ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            d_x, d_w1_tr, d_w1_suh, d_w1_svh, 0u, 0u, d_ids, nullptr, d_inter,
            T, top_k, I, D_lat, 0u, E, clamp_scale, nullptr, false,
            d_w1_bx2, d_w1_off, h_w1_bx2.data(), h_w1_off.data());
        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter, d_w2_tr, d_w2_suh, d_w2_svh, 0u, 0u, d_ids, d_wts, nullptr, d_out,
            T, top_k, D_lat, I, 0u, E, nullptr, false, true,
            d_w2_bx2, d_w2_off, h_w2_bx2.data(), h_w2_off.data());
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> got_out((size_t)T * D_lat);
        CHECK_HIP(hipMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), hipMemcpyDeviceToHost));
        char label[96];
        std::snprintf(label, sizeof(label), "rocm_exl3_mixed_bit_moe_parity_T%u", T);
        check_close(label, got_out, ref_out, 0.15f, 5e-2f);

        CHECK_HIP(hipFree(d_x));
        CHECK_HIP(hipFree(d_ids));
        CHECK_HIP(hipFree(d_wts));
        CHECK_HIP(hipFree(d_inter));
        CHECK_HIP(hipFree(d_out));
    }

    CHECK_HIP(hipFree(d_w1_tr)); CHECK_HIP(hipFree(d_w2_tr));
    CHECK_HIP(hipFree(d_w1_bx2)); CHECK_HIP(hipFree(d_w2_bx2));
    CHECK_HIP(hipFree(d_w1_off)); CHECK_HIP(hipFree(d_w2_off));
    CHECK_HIP(hipFree(d_w1_suh)); CHECK_HIP(hipFree(d_w1_svh));
    CHECK_HIP(hipFree(d_w2_suh)); CHECK_HIP(hipFree(d_w2_svh));
}

static void test_rocm_exl3_var_inter_moe_parity() {
    std::mt19937 rng(9129u);
    std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);
    std::uniform_real_distribution<float> fdist(-0.15f, 0.15f);

    const uint32_t E = 4u;
    const uint32_t top_k = 2u;
    const uint32_t D_lat = 128u;
    const float clamp_scale = 8.0f;
    const std::vector<uint32_t> h_inter = {128u, 256u, 384u, 512u};
    const std::vector<uint8_t> h_w1_bx2 = {2u, 4u, 6u, 8u};
    const std::vector<uint8_t> h_w2_bx2 = {6u, 2u, 8u, 4u};

    const auto w1_layout = ink::exl3_build_variable_expert_layout(D_lat, true, h_w1_bx2, h_inter);
    const auto w2_layout = ink::exl3_build_variable_expert_layout(D_lat, false, h_w2_bx2, h_inter);
    const uint32_t max_I = w1_layout.max_inter;

    std::vector<uint8_t> h_w1_buf((size_t)w1_layout.total_bytes);
    std::vector<uint8_t> h_w2_buf((size_t)w2_layout.total_bytes);
    for (size_t j = 0; j < h_w1_buf.size(); j += 4u) {
        uint32_t v = u32dist(rng);
        std::memcpy(h_w1_buf.data() + j, &v, 4u);
    }
    for (size_t j = 0; j < h_w2_buf.size(); j += 4u) {
        uint32_t v = u32dist(rng);
        std::memcpy(h_w2_buf.data() + j, &v, 4u);
    }

    std::vector<uint16_t> h_w1_suh((size_t)E * D_lat);
    std::vector<uint16_t> h_w1_svh((size_t)w1_layout.total_inter_elems);
    std::vector<uint16_t> h_w2_suh((size_t)w2_layout.total_inter_elems);
    std::vector<uint16_t> h_w2_svh((size_t)E * D_lat);
    for (auto& s : h_w1_suh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);
    for (auto& s : h_w1_svh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);
    for (auto& s : h_w2_suh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);
    for (auto& s : h_w2_svh) s = ink::exl3_f32_to_f16_bits(fdist(rng) + 1.0f);

    uint8_t *d_w1_tr = nullptr, *d_w2_tr = nullptr, *d_w1_bx2 = nullptr, *d_w2_bx2 = nullptr;
    uint64_t *d_w1_off = nullptr, *d_w2_off = nullptr, *d_inter_off = nullptr;
    uint32_t *d_inter = nullptr;
    uint16_t *d_w1_suh = nullptr, *d_w1_svh = nullptr, *d_w2_suh = nullptr, *d_w2_svh = nullptr;
    CHECK_HIP(hipMalloc(&d_w1_tr, h_w1_buf.size()));
    CHECK_HIP(hipMalloc(&d_w2_tr, h_w2_buf.size()));
    CHECK_HIP(hipMalloc(&d_w1_bx2, E));
    CHECK_HIP(hipMalloc(&d_w2_bx2, E));
    CHECK_HIP(hipMalloc(&d_w1_off, E * sizeof(uint64_t)));
    CHECK_HIP(hipMalloc(&d_w2_off, E * sizeof(uint64_t)));
    CHECK_HIP(hipMalloc(&d_inter, E * sizeof(uint32_t)));
    CHECK_HIP(hipMalloc(&d_inter_off, E * sizeof(uint64_t)));
    CHECK_HIP(hipMalloc(&d_w1_suh, h_w1_suh.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_w1_svh, h_w1_svh.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_w2_suh, h_w2_suh.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_w2_svh, h_w2_svh.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMemcpy(d_w1_tr, h_w1_buf.data(), h_w1_buf.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_tr, h_w2_buf.data(), h_w2_buf.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_bx2, h_w1_bx2.data(), E, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_bx2, h_w2_bx2.data(), E, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_off, w1_layout.offsets.data(), E * sizeof(uint64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_off, w2_layout.offsets.data(), E * sizeof(uint64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_inter, h_inter.data(), E * sizeof(uint32_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_inter_off, w1_layout.inter_offsets.data(), E * sizeof(uint64_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_suh, h_w1_suh.data(), h_w1_suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_svh, h_w1_svh.data(), h_w1_svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_suh, h_w2_suh.data(), h_w2_suh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_svh, h_w2_svh.data(), h_w2_svh.size() * sizeof(uint16_t), hipMemcpyHostToDevice));

    for (uint32_t T : {1u, 4u, 20u, 64u}) {
        std::vector<uint16_t> h_x_bf16((size_t)T * D_lat);
        std::vector<float> h_x_f32((size_t)T * D_lat);
        for (size_t i = 0; i < h_x_f32.size(); ++i) {
            uint16_t b = ink::exl3_f32_to_bf16_rn_bits(fdist(rng));
            h_x_bf16[i] = b;
            uint32_t u = (uint32_t)b << 16;
            float fv = 0.0f;
            std::memcpy(&fv, &u, sizeof(fv));
            h_x_f32[i] = fv;
        }
        std::vector<int32_t> h_ids((size_t)T * top_k);
        std::vector<float> h_wts((size_t)T * top_k);
        for (uint32_t t = 0; t < T; ++t) {
            h_ids[(size_t)t * top_k + 0u] = (int32_t)((t * 2u) % E);
            h_ids[(size_t)t * top_k + 1u] = (int32_t)((t * 2u + 1u) % E);
            h_wts[(size_t)t * top_k + 0u] = 0.6f;
            h_wts[(size_t)t * top_k + 1u] = 0.4f;
        }

        std::vector<float> ref_out((size_t)T * D_lat, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t e = (uint32_t)h_ids[(size_t)t * top_k + k];
                uint32_t Ie = h_inter[e];
                uint64_t ioff = w1_layout.inter_offsets[e];
                float w = h_wts[(size_t)t * top_k + k];
                std::vector<float> inter(Ie, 0.0f);
                ink::exl3_gemv_cpu(
                    h_x_f32.data() + (size_t)t * D_lat,
                    reinterpret_cast<const uint32_t*>(h_w1_buf.data() + w1_layout.offsets[e]),
                    h_w1_suh.data() + (size_t)e * D_lat,
                    h_w1_svh.data() + ioff,
                    inter.data(), 1u, Ie, D_lat, (int)h_w1_bx2[e]);
                for (uint32_t i = 0; i < Ie; ++i) {
                    float v = inter[i];
                    if (v <= 0.0f) {
                        inter[i] = 0.0f;
                    } else {
                        float c = clamp_scale * std::tanh(std::min(v / clamp_scale, 20.0f));
                        uint16_t cb = ink::exl3_f32_to_bf16_rn_bits(c);
                        uint32_t cu = (uint32_t)cb << 16;
                        float cf = 0.0f;
                        std::memcpy(&cf, &cu, sizeof(cf));
                        inter[i] = cf * cf;
                    }
                }
                std::vector<float> y2(D_lat, 0.0f);
                ink::exl3_gemv_cpu(
                    inter.data(),
                    reinterpret_cast<const uint32_t*>(h_w2_buf.data() + w2_layout.offsets[e]),
                    h_w2_suh.data() + ioff,
                    h_w2_svh.data() + (size_t)e * D_lat,
                    y2.data(), 1u, D_lat, Ie, (int)h_w2_bx2[e]);
                for (uint32_t d = 0; d < D_lat; ++d) {
                    ref_out[(size_t)t * D_lat + d] += w * y2[d];
                }
            }
        }

        uint16_t* d_x = nullptr;
        int32_t* d_ids = nullptr;
        float *d_wts = nullptr, *d_inter_buf = nullptr, *d_out = nullptr;
        CHECK_HIP(hipMalloc(&d_x, h_x_bf16.size() * sizeof(uint16_t)));
        CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_wts, h_wts.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_inter_buf, (size_t)T * top_k * max_I * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_out, (size_t)T * D_lat * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), hipMemcpyHostToDevice));

        ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            d_x, d_w1_tr, d_w1_suh, d_w1_svh, 0u, 0u, d_ids, nullptr, d_inter_buf,
            T, top_k, max_I, D_lat, 0u, E, clamp_scale, nullptr, false,
            d_w1_bx2, d_w1_off, h_w1_bx2.data(), w1_layout.offsets.data(),
            d_inter, d_inter_off, h_inter.data(), w1_layout.inter_offsets.data());
        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter_buf, d_w2_tr, d_w2_suh, d_w2_svh, 0u, 0u, d_ids, d_wts, nullptr, d_out,
            T, top_k, D_lat, max_I, 0u, E, nullptr, false, true,
            d_w2_bx2, d_w2_off, h_w2_bx2.data(), w2_layout.offsets.data(),
            d_inter, d_inter_off, h_inter.data(), w2_layout.inter_offsets.data());
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> got_out((size_t)T * D_lat);
        CHECK_HIP(hipMemcpy(got_out.data(), d_out, got_out.size() * sizeof(float), hipMemcpyDeviceToHost));
        char label[96];
        std::snprintf(label, sizeof(label), "rocm_exl3_var_inter_moe_parity_T%u", T);
        check_close(label, got_out, ref_out, 0.25f, 5e-2f);

        CHECK_HIP(hipFree(d_x));
        CHECK_HIP(hipFree(d_ids));
        CHECK_HIP(hipFree(d_wts));
        CHECK_HIP(hipFree(d_inter_buf));
        CHECK_HIP(hipFree(d_out));
    }

    CHECK_HIP(hipFree(d_w1_tr)); CHECK_HIP(hipFree(d_w2_tr));
    CHECK_HIP(hipFree(d_w1_bx2)); CHECK_HIP(hipFree(d_w2_bx2));
    CHECK_HIP(hipFree(d_w1_off)); CHECK_HIP(hipFree(d_w2_off));
    CHECK_HIP(hipFree(d_inter)); CHECK_HIP(hipFree(d_inter_off));
    CHECK_HIP(hipFree(d_w1_suh)); CHECK_HIP(hipFree(d_w1_svh));
    CHECK_HIP(hipFree(d_w2_suh)); CHECK_HIP(hipFree(d_w2_svh));
}

static void test_deepseek_v41_rocm_kernels_parity() {
    std::mt19937 rng(8882u);
    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);

    const uint32_t T = 3u, D = 256u;
    std::vector<float> hx(T * D), hw(D), href(T * D);
    for (auto& v : hx) v = fdist(rng);
    for (auto& v : hw) v = 0.5f + 0.5f * fdist(rng);
    for (uint32_t t = 0; t < T; ++t) {
        float ss = 0.0f;
        for (uint32_t d = 0; d < D; ++d) ss += hx[t * D + d] * hx[t * D + d];
        float inv = 1.0f / std::sqrt(ss / (float)D + 1e-6f);
        for (uint32_t d = 0; d < D; ++d) href[t * D + d] = hx[t * D + d] * inv * hw[d];
    }
    float *dx = nullptr, *dw = nullptr, *dy = nullptr;
    CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dw, hw.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dy, href.size() * sizeof(float)));
    CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * sizeof(float), hipMemcpyHostToDevice));
    ink::rocm_ds41::launch_rmsnorm(dx, dw, dy, T, D, 1e-6f, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<float> hgot(href.size());
    CHECK_HIP(hipMemcpy(hgot.data(), dy, hgot.size() * sizeof(float), hipMemcpyDeviceToHost));
    check_close("ds41_rocm_rmsnorm", hgot, href, 1e-4f, 1e-4f);
    CHECK_HIP(hipFree(dx));
    CHECK_HIP(hipFree(dw));
    CHECK_HIP(hipFree(dy));

    const uint32_t E = 128u, top_k = 6u;
    std::vector<float> hlogits(T * E), hbias(E);
    for (auto& v : hlogits) v = fdist(rng);
    for (auto& v : hbias) v = 0.1f * fdist(rng);
    float *dlogits = nullptr, *dbias = nullptr, *dw_out = nullptr;
    int32_t* dids = nullptr;
    CHECK_HIP(hipMalloc(&dlogits, hlogits.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dbias, hbias.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&dids, T * top_k * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&dw_out, T * top_k * sizeof(float)));
    CHECK_HIP(hipMemcpy(dlogits, hlogits.data(), hlogits.size() * sizeof(float), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dbias, hbias.data(), hbias.size() * sizeof(float), hipMemcpyHostToDevice));
    ink::rocm_ds41::launch_router_sqrtsoftplus_topk(dlogits, dbias, dids, dw_out, T, E, top_k, 1u, 1.0f, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    std::vector<int32_t> gids(T * top_k);
    std::vector<float> gw(T * top_k);
    CHECK_HIP(hipMemcpy(gids.data(), dids, gids.size() * sizeof(int32_t), hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(gw.data(), dw_out, gw.size() * sizeof(float), hipMemcpyDeviceToHost));
    bool router_ok = true;
    for (uint32_t t = 0; t < T; ++t) {
        float wsum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            int32_t id = gids[t * top_k + k];
            if (id < 0 || id >= (int32_t)E) router_ok = false;
            wsum += gw[t * top_k + k];
        }
        if (std::fabs(wsum - 1.0f) > 1e-3f) router_ok = false;
    }
    check_true("ds41_rocm_router_sqrtsoftplus_topk", router_ok);
    CHECK_HIP(hipFree(dlogits));
    CHECK_HIP(hipFree(dbias));
    CHECK_HIP(hipFree(dids));
    CHECK_HIP(hipFree(dw_out));

    {
        const uint32_t M = 8u, N = 256u, K = 256u, bx2 = 8u;
        size_t t_bytes = ink::exl3_trellis_bytes(K, N, bx2);
        std::vector<uint8_t> ht(t_bytes);
        std::vector<uint16_t> hsu(K), hsv(N);
        std::vector<float> hx_m(M * K);
        for (size_t i = 0; i < t_bytes; ++i) ht[i] = (uint8_t)(rng() & 0xFFu);
        for (uint32_t i = 0; i < K; ++i) hsu[i] = (i & 1u) ? 0xBC00u : 0x3C00u;
        for (uint32_t i = 0; i < N; ++i) hsv[i] = (i & 1u) ? 0x3C00u : 0xBC00u;
        for (auto& v : hx_m) v = fdist(rng);

        uint8_t* dt = nullptr;
        uint16_t *dsu = nullptr, *dsv = nullptr;
        float *dx_m = nullptr, *dy_batch = nullptr, *dy_ref = nullptr;
        CHECK_HIP(hipMalloc(&dt, t_bytes));
        CHECK_HIP(hipMalloc(&dsu, K * 2u));
        CHECK_HIP(hipMalloc(&dsv, N * 2u));
        CHECK_HIP(hipMalloc(&dx_m, M * K * sizeof(float)));
        CHECK_HIP(hipMalloc(&dy_batch, M * N * sizeof(float)));
        CHECK_HIP(hipMalloc(&dy_ref, M * N * sizeof(float)));
        CHECK_HIP(hipMemcpy(dt, ht.data(), t_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsu, hsu.data(), K * 2u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsv, hsv.data(), N * 2u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dx_m, hx_m.data(), M * K * sizeof(float), hipMemcpyHostToDevice));

        ink::rocm_exl3::launch_exl3_gemv(dx_m, dt, dsu, dsv, nullptr, dy_batch, M, N, K, bx2, nullptr, false);
        for (uint32_t m = 0; m < M; ++m) {
            ink::rocm_exl3::launch_exl3_gemv(dx_m + (size_t)m * K, dt, dsu, dsv, nullptr,
                                             dy_ref + (size_t)m * N, 1u, N, K, bx2, nullptr, false);
        }
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> gb(M * N), gr(M * N);
        CHECK_HIP(hipMemcpy(gb.data(), dy_batch, M * N * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(gr.data(), dy_ref, M * N * sizeof(float), hipMemcpyDeviceToHost));
        check_close("ds41_rocm_exl3_gemv_m8_parity", gb, gr, 2e-3f, 2e-3f);

        CHECK_HIP(hipFree(dt));
        CHECK_HIP(hipFree(dsu));
        CHECK_HIP(hipFree(dsv));
        CHECK_HIP(hipFree(dx_m));
        CHECK_HIP(hipFree(dy_batch));
        CHECK_HIP(hipFree(dy_ref));
    }

    {
        const uint32_t N_tot = 4u, H = 4u, HD = 512u, n_rot = 64u, n_nope = HD - n_rot, ring_cap = 32u, swa = 16u;
        const float scale = 1.0f / std::sqrt((float)HD);
        std::vector<int32_t> hslots = {0, 1, 0, 1};
        std::vector<int32_t> hpos = {2, 3, 3, 4};
        std::vector<float> hq(N_tot * H * HD), hkv(N_tot * HD), hsinks(H);
        std::vector<uint16_t> hkv_init(ring_cap * HD, 0u);
        for (auto& v : hq) v = 0.2f * fdist(rng);
        for (auto& v : hkv) v = 0.2f * fdist(rng);
        for (auto& v : hsinks) v = 0.1f * fdist(rng);
        for (size_t i = 0; i < hkv_init.size(); ++i) hkv_init[i] = 0x3400u;

        float *dq_b = nullptr, *dkv_b = nullptr, *dout_b = nullptr, *dsinks = nullptr;
        float *dq_r = nullptr, *dkv_r = nullptr, *dout_r = nullptr;
        uint16_t *dkv0_b = nullptr, *dkv1_b = nullptr, *dkv0_r = nullptr, *dkv1_r = nullptr;
        uint16_t** dkv_ptrs = nullptr;
        int32_t *dslots = nullptr, *dpos = nullptr;
        CHECK_HIP(hipMalloc(&dq_b, hq.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&dkv_b, hkv.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&dout_b, hq.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&dq_r, hq.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&dkv_r, hkv.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&dout_r, hq.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&dsinks, H * sizeof(float)));
        CHECK_HIP(hipMalloc(&dkv0_b, hkv_init.size() * 2u));
        CHECK_HIP(hipMalloc(&dkv1_b, hkv_init.size() * 2u));
        CHECK_HIP(hipMalloc(&dkv0_r, hkv_init.size() * 2u));
        CHECK_HIP(hipMalloc(&dkv1_r, hkv_init.size() * 2u));
        CHECK_HIP(hipMalloc(&dkv_ptrs, 2u * sizeof(uint16_t*)));
        CHECK_HIP(hipMalloc(&dslots, N_tot * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&dpos, N_tot * sizeof(int32_t)));

        CHECK_HIP(hipMemcpy(dq_b, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkv_b, hkv.data(), hkv.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dq_r, hq.data(), hq.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkv_r, hkv.data(), hkv.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsinks, hsinks.data(), H * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkv0_b, hkv_init.data(), hkv_init.size() * 2u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkv1_b, hkv_init.data(), hkv_init.size() * 2u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkv0_r, hkv_init.data(), hkv_init.size() * 2u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkv1_r, hkv_init.data(), hkv_init.size() * 2u, hipMemcpyHostToDevice));
        uint16_t* hptrs[2] = {dkv0_b, dkv1_b};
        CHECK_HIP(hipMemcpy(dkv_ptrs, hptrs, 2u * sizeof(uint16_t*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dslots, hslots.data(), N_tot * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dpos, hpos.data(), N_tot * sizeof(int32_t), hipMemcpyHostToDevice));

        ink::rocm_ds41::launch_rope_partial_batched(dq_b, dpos, N_tot, H, HD, n_nope, n_rot, 0u, 10000.0f, nullptr);
        ink::rocm_ds41::launch_rope_partial_batched(dkv_b, dpos, N_tot, 1u, HD, n_nope, n_rot, 0u, 10000.0f, nullptr);
        ink::rocm_ds41::launch_kv_write_f16_batched(dkv_b, dkv_ptrs, dslots, dpos, N_tot, HD, ring_cap, nullptr);
        ink::rocm_ds41::launch_mqa_sink_attn_batched(dq_b, dkv_ptrs, nullptr, nullptr, dsinks, dout_b,
                                                    dslots, dpos, N_tot, H, HD, swa, 0u, scale, ring_cap, nullptr);

        for (uint32_t t = 0; t < N_tot; ++t) {
            uint16_t* kv_slot = (hslots[t] == 0) ? dkv0_r : dkv1_r;
            ink::rocm_ds41::launch_rope_partial(dq_r + (size_t)t * H * HD, 1u, (uint32_t)hpos[t], 1u, H, HD, n_nope, n_rot, 0u, 10000.0f, nullptr);
            ink::rocm_ds41::launch_rope_partial(dkv_r + (size_t)t * HD, 1u, (uint32_t)hpos[t], 1u, 1u, HD, n_nope, n_rot, 0u, 10000.0f, nullptr);
            ink::rocm_ds41::launch_kv_write_f16(dkv_r + (size_t)t * HD, kv_slot, 1u, (uint32_t)hpos[t], HD, nullptr, ring_cap);
            ink::rocm_ds41::launch_mqa_sink_attn(dq_r + (size_t)t * H * HD, kv_slot, dsinks,
                                                 dout_r + (size_t)t * H * HD, 1u, (uint32_t)hpos[t], H, HD, swa, scale, nullptr, ring_cap, 0u);
        }
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<float> ob(hq.size()), orf(hq.size());
        CHECK_HIP(hipMemcpy(ob.data(), dout_b, ob.size() * sizeof(float), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(orf.data(), dout_r, orf.size() * sizeof(float), hipMemcpyDeviceToHost));
        check_close("ds41_rocm_batched_multislot_attn_parity", ob, orf, 1e-4f, 1e-4f);

        CHECK_HIP(hipFree(dq_b));
        CHECK_HIP(hipFree(dkv_b));
        CHECK_HIP(hipFree(dout_b));
        CHECK_HIP(hipFree(dq_r));
        CHECK_HIP(hipFree(dkv_r));
        CHECK_HIP(hipFree(dout_r));
        CHECK_HIP(hipFree(dsinks));
        CHECK_HIP(hipFree(dkv0_b));
        CHECK_HIP(hipFree(dkv1_b));
        CHECK_HIP(hipFree(dkv0_r));
        CHECK_HIP(hipFree(dkv1_r));
        CHECK_HIP(hipFree(dkv_ptrs));
        CHECK_HIP(hipFree(dslots));
        CHECK_HIP(hipFree(dpos));
    }
}

static void test_muse_glimmer_rocm_kernels_parity() {
    std::mt19937 rng(1530);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_int_distribution<int> u8dist(0, 255);
    hipStream_t stream = nullptr;
    CHECK_HIP(hipStreamCreate(&stream));

    {
        const int V = 8, D = 256, T = 3;
        const float gs = 0.0125f, eps = 1e-5f;
        std::vector<uint8_t> hw(V * (D / 2)), hsc(V * (D / 16));
        for (auto& b : hw) b = (uint8_t)u8dist(rng);
        for (auto& b : hsc) b = (uint8_t)(0x38 + (u8dist(rng) & 0x0F));
        std::vector<int32_t> htoks = {2, 5, 0};

        std::vector<float> ref(T * D);
        for (int t = 0; t < T; ++t) {
            std::vector<float> raw(D);
            int tok = htoks[t];
            for (int b = 0; b < D / 16; ++b) {
                float sc = cpu_e4m3(hsc[tok * (D / 16) + b]) * gs;
                for (int i = 0; i < 8; ++i) {
                    uint8_t byte = hw[tok * (D / 2) + b * 8 + i];
                    raw[b * 16 + 2 * i] = cpu_e2m1(byte & 0xF) * sc;
                    raw[b * 16 + 2 * i + 1] = cpu_e2m1((byte >> 4) & 0xF) * sc;
                }
            }
            ink::muse_glimmer_normed_embedding_cpu(raw.data(), ref.data() + t * D, D, eps);
        }

        int32_t* dtok = nullptr;
        uint8_t *dw = nullptr, *dsc = nullptr;
        __hip_bfloat16* dout = nullptr;
        CHECK_HIP(hipMalloc(&dtok, T * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&dw, hw.size()));
        CHECK_HIP(hipMalloc(&dsc, hsc.size()));
        CHECK_HIP(hipMalloc(&dout, T * D * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMemcpy(dtok, htoks.data(), T * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsc, hsc.data(), hsc.size(), hipMemcpyHostToDevice));
        ink::launch_mg_embed_norm_nvfp4(dtok, dw, dsc, gs, dout, T, D, V, eps, stream);
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<__hip_bfloat16> ho(T * D);
        CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        std::vector<float> got(T * D);
        for (int i = 0; i < T * D; ++i) got[i] = h_bf2f(ho[i]);
        check_close("mg_embed_norm_nvfp4", got, ref, 3e-2f, 2e-2f);
        CHECK_HIP(hipFree(dtok));
        CHECK_HIP(hipFree(dw));
        CHECK_HIP(hipFree(dsc));
        CHECK_HIP(hipFree(dout));
    }

    {
        const int rows = 4, D = 512;
        const float eps = 1e-8f;
        std::vector<__hip_bfloat16> hx(rows * D), hw(D), hres(rows * D);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hw) v = h_f2bf(0.25f * dist(rng));
        for (auto& v : hres) v = h_f2bf(dist(rng));

        std::vector<float> ref_norm(rows * D), ref_res(rows * D);
        for (int r = 0; r < rows; ++r) {
            std::vector<float> fx(D), fw(D);
            for (int d = 0; d < D; ++d) {
                fx[d] = h_bf2f(hx[r * D + d]);
                fw[d] = h_bf2f(hw[d]);
            }
            ink::muse_glimmer_centered_rmsnorm_cpu(fx.data(), fw.data(), ref_norm.data() + r * D, D, eps);
            for (int d = 0; d < D; ++d) {
                ref_res[r * D + d] = h_bf2f(hres[r * D + d]) + ref_norm[r * D + d];
            }
        }

        __hip_bfloat16 *dx = nullptr, *dw = nullptr, *do1 = nullptr, *dres = nullptr;
        CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dw, hw.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&do1, hx.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dres, hres.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dres, hres.data(), hres.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        ink::launch_mg_rmsnorm(dx, dw, do1, rows, D, eps, true, stream);
        ink::launch_mg_centered_rmsnorm_residual_add(dx, dw, dres, rows, D, eps, stream);
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<__hip_bfloat16> ho1(rows * D), ho2(rows * D);
        CHECK_HIP(hipMemcpy(ho1.data(), do1, ho1.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(ho2.data(), dres, ho2.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        std::vector<float> got1(rows * D), got2(rows * D);
        for (int i = 0; i < rows * D; ++i) {
            got1[i] = h_bf2f(ho1[i]);
            got2[i] = h_bf2f(ho2[i]);
        }
        check_close("mg_centered_rmsnorm", got1, ref_norm, 2e-2f, 2e-2f);
        check_close("mg_centered_rmsnorm_residual_add", got2, ref_res, 3e-2f, 2e-2f);
        CHECK_HIP(hipFree(dx));
        CHECK_HIP(hipFree(dw));
        CHECK_HIP(hipFree(do1));
        CHECK_HIP(hipFree(dres));
    }

    {
        const int M = 2, N = 64, K = 256;
        const float gs = 0.005f, mult = 0.19611613513818404f, cap = 20.0f;
        std::vector<__hip_bfloat16> hx(M * K);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        std::vector<uint8_t> hw(N * (K / 2)), hsc(N * (K / 16));
        for (auto& b : hw) b = (uint8_t)u8dist(rng);
        for (auto& b : hsc) b = (uint8_t)(0x38 + (u8dist(rng) & 0x0F));

        std::vector<float> ref_y(M * N), ref_logits(M * N);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int b = 0; b < K / 16; ++b) {
                    float sc = cpu_e4m3(hsc[n * (K / 16) + b]);
                    float bsum = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        uint8_t byte = hw[n * (K / 2) + b * 8 + i];
                        bsum += h_bf2f(hx[m * K + b * 16 + 2 * i]) * cpu_e2m1(byte & 0xF);
                        bsum += h_bf2f(hx[m * K + b * 16 + 2 * i + 1]) * cpu_e2m1((byte >> 4) & 0xF);
                    }
                    acc += bsum * sc;
                }
                ref_y[m * N + n] = acc * gs;
                ref_logits[m * N + n] = cap * std::tanh(ref_y[m * N + n] * mult / cap);
            }
        }

        __hip_bfloat16 *dx = nullptr, *dy = nullptr;
        uint8_t *dw = nullptr, *dsc = nullptr;
        float* dlog = nullptr;
        CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dy, M * N * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dw, hw.size()));
        CHECK_HIP(hipMalloc(&dsc, hsc.size()));
        CHECK_HIP(hipMalloc(&dlog, M * N * sizeof(float)));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dsc, hsc.data(), hsc.size(), hipMemcpyHostToDevice));
        ink::launch_mg_nvfp4_gemv(dx, dw, dsc, gs, dy, M, N, K, stream);
        ink::launch_mg_nvfp4_lm_head_softcap(dx, dw, dsc, gs, mult, cap, dlog, M, N, K, stream);
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<__hip_bfloat16> hy(M * N);
        std::vector<float> got_y(M * N), got_log(M * N);
        CHECK_HIP(hipMemcpy(hy.data(), dy, hy.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_log.data(), dlog, got_log.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (int i = 0; i < M * N; ++i) got_y[i] = h_bf2f(hy[i]);
        check_close("mg_nvfp4_gemv", got_y, ref_y, 2e-2f, 2e-2f);
        check_close("mg_nvfp4_lm_head_softcap", got_log, ref_logits, 1e-3f, 1e-3f);
        CHECK_HIP(hipFree(dx));
        CHECK_HIP(hipFree(dy));
        CHECK_HIP(hipFree(dw));
        CHECK_HIP(hipFree(dsc));
        CHECK_HIP(hipFree(dlog));
    }

    {
        const int M = 1, K = 6656, Nq = 128, Nk = 64, Nv = 64, Ng = 128, inter = 128;
        const float gs = 0.0005f;
        std::vector<__hip_bfloat16> hx(M * K);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        auto make_w = [&](int N, std::vector<uint8_t>& w, std::vector<uint8_t>& sc) {
            w.resize((size_t)N * (K / 2));
            sc.resize((size_t)N * (K / 16));
            for (auto& b : w) b = (uint8_t)u8dist(rng);
            for (auto& b : sc) b = (uint8_t)(0x38 + (u8dist(rng) & 0x0F));
        };
        auto ref_gemv = [&](const std::vector<uint8_t>& w, const std::vector<uint8_t>& sc, int N) {
            std::vector<float> out(N, 0.0f);
            for (int n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (int b = 0; b < K / 16; ++b) {
                    float s = cpu_e4m3(sc[(size_t)n * (K / 16) + b]);
                    float bs = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        uint8_t byte = w[(size_t)n * (K / 2) + b * 8 + i];
                        bs += h_bf2f(hx[b * 16 + 2 * i]) * cpu_e2m1(byte & 0xF);
                        bs += h_bf2f(hx[b * 16 + 2 * i + 1]) * cpu_e2m1((byte >> 4) & 0xF);
                    }
                    acc += bs * s;
                }
                out[n] = acc * gs;
            }
            return out;
        };
        std::vector<uint8_t> wq, sq, wk, sk, wv, sv, wg, sg, wmg, smg, wmu, smu;
        make_w(Nq, wq, sq); make_w(Nk, wk, sk); make_w(Nv, wv, sv); make_w(Ng, wg, sg);
        make_w(inter, wmg, smg); make_w(inter, wmu, smu);
        auto rq = ref_gemv(wq, sq, Nq);
        auto rk = ref_gemv(wk, sk, Nk);
        auto rv = ref_gemv(wv, sv, Nv);
        auto rg = ref_gemv(wg, sg, Ng);
        auto rmg = ref_gemv(wmg, smg, inter);
        auto rmu = ref_gemv(wmu, smu, inter);
        std::vector<float> rswiglu(inter);
        for (int i = 0; i < inter; ++i) {
            rswiglu[i] = (rmg[i] / (1.0f + std::exp(-rmg[i]))) * rmu[i];
        }

        __hip_bfloat16 *dx = nullptr, *dyq = nullptr, *dyk = nullptr, *dyv = nullptr, *dyg = nullptr, *dys = nullptr;
        uint8_t *dwq = nullptr, *dsq = nullptr, *dwk = nullptr, *dsk = nullptr, *dwv = nullptr, *dsv = nullptr;
        uint8_t *dwg = nullptr, *dsg = nullptr, *dwmg = nullptr, *dsmg = nullptr, *dwmu = nullptr, *dsmu = nullptr;
        CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        auto up = [&](const std::vector<uint8_t>& h, uint8_t*& d) {
            CHECK_HIP(hipMalloc(&d, h.size()));
            CHECK_HIP(hipMemcpy(d, h.data(), h.size(), hipMemcpyHostToDevice));
        };
        up(wq, dwq); up(sq, dsq); up(wk, dwk); up(sk, dsk); up(wv, dwv); up(sv, dsv);
        up(wg, dwg); up(sg, dsg); up(wmg, dwmg); up(smg, dsmg); up(wmu, dwmu); up(smu, dsmu);
        CHECK_HIP(hipMalloc(&dyq, Nq * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dyk, Nk * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dyv, Nv * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dyg, Ng * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dys, inter * sizeof(__hip_bfloat16)));

        ink::launch_mg_nvfp4_gemv_qkvg(
            dx, dwq, dsq, gs, Nq, dyq, dwk, dsk, gs, Nk, dyk,
            dwv, dsv, gs, Nv, dyv, dwg, dsg, gs, Ng, dyg, M, K, stream);
        ink::launch_mg_nvfp4_gate_up_swiglu(
            dx, dwmg, dsmg, gs, dwmu, dsmu, gs, dys, M, inter, K, stream);
        CHECK_HIP(hipStreamSynchronize(stream));

        auto read_f = [&](__hip_bfloat16* d, int n) {
            std::vector<__hip_bfloat16> hb(n);
            CHECK_HIP(hipMemcpy(hb.data(), d, n * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            std::vector<float> out(n);
            for (int i = 0; i < n; ++i) out[i] = h_bf2f(hb[i]);
            return out;
        };
        check_close("mg_nvfp4_gemv_qkvg_q_k6656", read_f(dyq, Nq), rq, 2e-2f, 2e-2f);
        check_close("mg_nvfp4_gemv_qkvg_k_k6656", read_f(dyk, Nk), rk, 2e-2f, 2e-2f);
        check_close("mg_nvfp4_gemv_qkvg_v_k6656", read_f(dyv, Nv), rv, 2e-2f, 2e-2f);
        check_close("mg_nvfp4_gemv_qkvg_g_k6656", read_f(dyg, Ng), rg, 2e-2f, 2e-2f);
        check_close("mg_nvfp4_gate_up_swiglu_k6656", read_f(dys, inter), rswiglu, 3e-2f, 2e-2f);

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dyq)); CHECK_HIP(hipFree(dyk));
        CHECK_HIP(hipFree(dyv)); CHECK_HIP(hipFree(dyg)); CHECK_HIP(hipFree(dys));
        CHECK_HIP(hipFree(dwq)); CHECK_HIP(hipFree(dsq)); CHECK_HIP(hipFree(dwk));
        CHECK_HIP(hipFree(dsk)); CHECK_HIP(hipFree(dwv)); CHECK_HIP(hipFree(dsv));
        CHECK_HIP(hipFree(dwg)); CHECK_HIP(hipFree(dsg)); CHECK_HIP(hipFree(dwmg));
        CHECK_HIP(hipFree(dsmg)); CHECK_HIP(hipFree(dwmu)); CHECK_HIP(hipFree(dsmu));
    }

    {
        const int K = 1024, Nq = 96, Nk = 64, Nv = 64, Ng = 96, inter = 96;
        const float gs = 0.002f;
        const int test_ms[3] = {1, 9, 16};
        for (int mi = 0; mi < 3; ++mi) {
            const int M = test_ms[mi];
            std::vector<__hip_bfloat16> hx((size_t)M * K);
            for (auto& v : hx) v = h_f2bf(dist(rng));
            auto make_w = [&](int N, std::vector<uint8_t>& w, std::vector<uint8_t>& sc) {
                w.resize((size_t)N * (K / 2));
                sc.resize((size_t)N * (K / 16));
                for (auto& b : w) b = (uint8_t)u8dist(rng);
                for (auto& b : sc) b = (uint8_t)(0x38 + (u8dist(rng) & 0x0F));
            };
            auto ref_gemv = [&](const std::vector<uint8_t>& w, const std::vector<uint8_t>& sc, int N) {
                std::vector<float> out((size_t)M * N, 0.0f);
                for (int m = 0; m < M; ++m) {
                    for (int n = 0; n < N; ++n) {
                        float acc = 0.0f;
                        for (int b = 0; b < K / 16; ++b) {
                            float s = cpu_e4m3(sc[(size_t)n * (K / 16) + b]);
                            float bs = 0.0f;
                            for (int i = 0; i < 8; ++i) {
                                uint8_t byte = w[(size_t)n * (K / 2) + b * 8 + i];
                                bs += h_bf2f(hx[(size_t)m * K + b * 16 + 2 * i]) * cpu_e2m1(byte & 0xF);
                                bs += h_bf2f(hx[(size_t)m * K + b * 16 + 2 * i + 1]) * cpu_e2m1((byte >> 4) & 0xF);
                            }
                            acc += bs * s;
                        }
                        out[(size_t)m * N + n] = acc * gs;
                    }
                }
                return out;
            };
            std::vector<uint8_t> wq, sq, wk, sk, wv, sv, wg, sg, wmg, smg, wmu, smu;
            make_w(Nq, wq, sq); make_w(Nk, wk, sk); make_w(Nv, wv, sv); make_w(Ng, wg, sg);
            make_w(inter, wmg, smg); make_w(inter, wmu, smu);
            auto rq = ref_gemv(wq, sq, Nq);
            auto rk = ref_gemv(wk, sk, Nk);
            auto rv = ref_gemv(wv, sv, Nv);
            auto rg = ref_gemv(wg, sg, Ng);
            auto rmg = ref_gemv(wmg, smg, inter);
            auto rmu = ref_gemv(wmu, smu, inter);
            std::vector<float> rswiglu((size_t)M * inter);
            for (size_t i = 0; i < rswiglu.size(); ++i) {
                rswiglu[i] = (rmg[i] / (1.0f + std::exp(-rmg[i]))) * rmu[i];
            }

            __hip_bfloat16 *dx = nullptr, *dyq = nullptr, *dyk = nullptr, *dyv = nullptr, *dyg = nullptr, *dys = nullptr, *dy_sk = nullptr;
            uint8_t *dwq = nullptr, *dsq = nullptr, *dwk = nullptr, *dsk = nullptr, *dwv = nullptr, *dsv = nullptr;
            uint8_t *dwg = nullptr, *dsg = nullptr, *dwmg = nullptr, *dsmg = nullptr, *dwmu = nullptr, *dsmu = nullptr;
            float* d_sk_scratch = nullptr;
            CHECK_HIP(hipMalloc(&dx, hx.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            auto up = [&](const std::vector<uint8_t>& h, uint8_t*& d) {
                CHECK_HIP(hipMalloc(&d, h.size()));
                CHECK_HIP(hipMemcpy(d, h.data(), h.size(), hipMemcpyHostToDevice));
            };
            up(wq, dwq); up(sq, dsq); up(wk, dwk); up(sk, dsk); up(wv, dwv); up(sv, dsv);
            up(wg, dwg); up(sg, dsg); up(wmg, dwmg); up(smg, dsmg); up(wmu, dwmu); up(smu, dsmu);
            CHECK_HIP(hipMalloc(&dyq, (size_t)M * Nq * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&dyk, (size_t)M * Nk * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&dyv, (size_t)M * Nv * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&dyg, (size_t)M * Ng * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&dys, (size_t)M * inter * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&dy_sk, (size_t)M * Nk * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_sk_scratch, (size_t)16 * Nk * sizeof(float)));

            ink::launch_mg_nvfp4_gemv(dx, dwk, dsk, gs, dy_sk, M, Nk, K, stream, d_sk_scratch, (size_t)16 * Nk);
            ink::launch_mg_nvfp4_gemv_qkvg(
                dx, dwq, dsq, gs, Nq, dyq, dwk, dsk, gs, Nk, dyk,
                dwv, dsv, gs, Nv, dyv, dwg, dsg, gs, Ng, dyg, M, K, stream);
            ink::launch_mg_nvfp4_gate_up_swiglu(
                dx, dwmg, dsmg, gs, dwmu, dsmu, gs, dys, M, inter, K, stream);
            CHECK_HIP(hipStreamSynchronize(stream));

            auto read_f = [&](__hip_bfloat16* d, int n) {
                std::vector<__hip_bfloat16> hb(n);
                CHECK_HIP(hipMemcpy(hb.data(), d, (size_t)n * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
                std::vector<float> out(n);
                for (int i = 0; i < n; ++i) out[i] = h_bf2f(hb[i]);
                return out;
            };
            check_close("mg_nvfp4_gemv_multi_m_splitk", read_f(dy_sk, M * Nk), rk, 2e-2f, 2e-2f);
            check_close("mg_nvfp4_qkvg_q_multi_m", read_f(dyq, M * Nq), rq, 2e-2f, 2e-2f);
            check_close("mg_nvfp4_qkvg_k_multi_m", read_f(dyk, M * Nk), rk, 2e-2f, 2e-2f);
            check_close("mg_nvfp4_qkvg_v_multi_m", read_f(dyv, M * Nv), rv, 2e-2f, 2e-2f);
            check_close("mg_nvfp4_qkvg_g_multi_m", read_f(dyg, M * Ng), rg, 2e-2f, 2e-2f);
            check_close("mg_nvfp4_gate_up_swiglu_multi_m", read_f(dys, M * inter), rswiglu, 3e-2f, 2e-2f);

            ink::launch_mg_nvfp4_gemv_qkvg(
                dx, dwq, dsq, gs, Nq, dyq, dwk, dsk, gs, Nk, dyk,
                dwv, dsv, gs, Nv, dyv, nullptr, nullptr, 0.0f, 0, nullptr, M, K, stream);
            CHECK_HIP(hipStreamSynchronize(stream));
            check_close("mg_nvfp4_qkv_only_q", read_f(dyq, M * Nq), rq, 2e-2f, 2e-2f);
            check_close("mg_nvfp4_qkv_only_k", read_f(dyk, M * Nk), rk, 2e-2f, 2e-2f);
            check_close("mg_nvfp4_qkv_only_v", read_f(dyv, M * Nv), rv, 2e-2f, 2e-2f);

            CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dyq)); CHECK_HIP(hipFree(dyk));
            CHECK_HIP(hipFree(dyv)); CHECK_HIP(hipFree(dyg)); CHECK_HIP(hipFree(dys));
            CHECK_HIP(hipFree(dy_sk)); CHECK_HIP(hipFree(d_sk_scratch));
            CHECK_HIP(hipFree(dwq)); CHECK_HIP(hipFree(dsq)); CHECK_HIP(hipFree(dwk));
            CHECK_HIP(hipFree(dsk)); CHECK_HIP(hipFree(dwv)); CHECK_HIP(hipFree(dsv));
            CHECK_HIP(hipFree(dwg)); CHECK_HIP(hipFree(dsg)); CHECK_HIP(hipFree(dwmg));
            CHECK_HIP(hipFree(dsmg)); CHECK_HIP(hipFree(dwmu)); CHECK_HIP(hipFree(dsmu));
        }
    }

    {
        const int Hq = 8, Hkv = 2, HD = 128, kv_cap = 2560, start_pos = 2048;
        const int test_ts[3] = {1, 4, 16};
        std::vector<__hip_bfloat16> hk((size_t)kv_cap * Hkv * HD), hv((size_t)kv_cap * Hkv * HD);
        for (auto& v : hk) v = h_f2bf(dist(rng) * 0.5f);
        for (auto& v : hv) v = h_f2bf(dist(rng) * 0.5f);
        __hip_bfloat16 *dkc = nullptr, *dvc = nullptr;
        CHECK_HIP(hipMalloc(&dkc, hk.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dvc, hv.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMemcpy(dkc, hk.data(), hk.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dvc, hv.data(), hv.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

        ink::MuseGlimmerAttnSplitkScratch sk{};
        sk.max_T = 16;
        sk.max_Hq = Hq;
        sk.max_splits = ink::kMgAttnMaxSplits;
        CHECK_HIP(hipMalloc(&sk.m, (size_t)sk.max_T * sk.max_Hq * sk.max_splits * sizeof(float)));
        CHECK_HIP(hipMalloc(&sk.l, (size_t)sk.max_T * sk.max_Hq * sk.max_splits * sizeof(float)));
        CHECK_HIP(hipMalloc(&sk.o, (size_t)sk.max_T * sk.max_Hq * sk.max_splits * HD * sizeof(float)));
        int32_t* d_sp = nullptr;
        CHECK_HIP(hipMalloc(&d_sp, sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_sp, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice));

        for (int ti = 0; ti < 3; ++ti) {
            const int T = test_ts[ti];
            std::vector<__hip_bfloat16> hq((size_t)T * Hq * HD), hgate((size_t)T * Hq * HD);
            for (auto& v : hq) v = h_f2bf(dist(rng) * 0.5f);
            for (auto& v : hgate) v = h_f2bf(dist(rng));
            __hip_bfloat16 *dq = nullptr, *dg = nullptr, *dout_ref = nullptr, *dout_sk = nullptr, *dout_g = nullptr;
            const size_t qbytes = hq.size() * sizeof(__hip_bfloat16);
            CHECK_HIP(hipMalloc(&dq, qbytes));
            CHECK_HIP(hipMalloc(&dg, qbytes));
            CHECK_HIP(hipMalloc(&dout_ref, qbytes));
            CHECK_HIP(hipMalloc(&dout_sk, qbytes));
            CHECK_HIP(hipMalloc(&dout_g, qbytes));
            CHECK_HIP(hipMemcpy(dq, hq.data(), qbytes, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dg, hgate.data(), qbytes, hipMemcpyHostToDevice));

            ink::launch_mg_attn_gated(dq, dg, dkc, dvc, dout_ref, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, 0, stream, nullptr);
            ink::launch_mg_attn_gated(dq, dg, dkc, dvc, dout_sk, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, 0, stream, &sk);
            ink::launch_mg_attn_gated(dq, dg, dkc, dvc, dout_g, d_sp, 0, T, Hq, Hkv, HD, kv_cap, 0, stream, &sk);
            CHECK_HIP(hipStreamSynchronize(stream));

            auto read_f = [&](__hip_bfloat16* d) {
                std::vector<__hip_bfloat16> hb(hq.size());
                CHECK_HIP(hipMemcpy(hb.data(), d, qbytes, hipMemcpyDeviceToHost));
                std::vector<float> out(hq.size());
                for (size_t i = 0; i < hq.size(); ++i) out[i] = h_bf2f(hb[i]);
                return out;
            };
            auto ref_v = read_f(dout_ref);
            check_close("mg_attn_gated_splitk_host_pos", read_f(dout_sk), ref_v, 1.5e-2f, 1.5e-2f);
            check_close("mg_attn_gated_splitk_dev_pos", read_f(dout_g), ref_v, 1.5e-2f, 1.5e-2f);

            CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dg));
            CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_sk)); CHECK_HIP(hipFree(dout_g));
        }
        CHECK_HIP(hipFree(d_sp)); CHECK_HIP(hipFree(sk.m)); CHECK_HIP(hipFree(sk.l)); CHECK_HIP(hipFree(sk.o));
        CHECK_HIP(hipFree(dkc)); CHECK_HIP(hipFree(dvc));
    }

    {
        const int N = 4096;
        std::vector<__hip_bfloat16> ha(N), hb(N);
        std::vector<float> ref(N);
        for (int i = 0; i < N; ++i) {
            ha[i] = h_f2bf(dist(rng));
            hb[i] = h_f2bf(dist(rng));
            ref[i] = h_bf2f(ha[i]) + h_bf2f(hb[i]);
        }
        __hip_bfloat16 *da = nullptr, *db = nullptr;
        CHECK_HIP(hipMalloc(&da, N * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&db, N * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMemcpy(da, ha.data(), N * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(db, hb.data(), N * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        ink::launch_mg_add_inplace(da, db, N, stream);
        CHECK_HIP(hipStreamSynchronize(stream));
        std::vector<__hip_bfloat16> hc(N);
        CHECK_HIP(hipMemcpy(hc.data(), da, N * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        std::vector<float> got(N);
        for (int i = 0; i < N; ++i) got[i] = h_bf2f(hc[i]);
        check_close("mg_add_inplace", got, ref, 2e-2f, 2e-2f);
        CHECK_HIP(hipFree(da));
        CHECK_HIP(hipFree(db));
    }

    {
        const int T = 64, start_pos = 16, Hq = 8, Hkv = 2, HD = 128, kv_cap = 128;
        const int total_k = start_pos + T;
        std::vector<__hip_bfloat16> hq((size_t)T * Hq * HD), hg((size_t)T * Hq * HD);
        std::vector<__hip_bfloat16> hkc((size_t)kv_cap * Hkv * HD), hvc((size_t)kv_cap * Hkv * HD);
        for (auto& v : hq) v = h_f2bf(dist(rng) * 0.5f);
        for (auto& v : hg) v = h_f2bf(dist(rng));
        for (auto& v : hkc) v = h_f2bf(dist(rng) * 0.5f);
        for (auto& v : hvc) v = h_f2bf(dist(rng) * 0.5f);

        __hip_bfloat16 *dq = nullptr, *dg = nullptr, *dkc = nullptr, *dvc = nullptr, *dout = nullptr;
        CHECK_HIP(hipMalloc(&dq, hq.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dg, hg.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dkc, hkc.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dvc, hvc.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dout, hq.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dg, hg.data(), hg.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dkc, hkc.data(), hkc.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dvc, hvc.data(), hvc.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

        const float scale = 1.0f / std::sqrt((float)HD);
        for (int sw : {0, 24}) {
            ink::launch_mg_attn_gated(
                dq, dg, dkc, dvc, dout, nullptr, start_pos, T, Hq, Hkv, HD, kv_cap, sw, stream);
            CHECK_HIP(hipStreamSynchronize(stream));
            std::vector<__hip_bfloat16> ho(hq.size());
            CHECK_HIP(hipMemcpy(ho.data(), dout, ho.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            std::vector<float> got(hq.size()), ref(hq.size(), 0.0f);
            for (size_t i = 0; i < hq.size(); ++i) got[i] = h_bf2f(ho[i]);
            for (int t = 0; t < T; ++t) {
                const int pos = start_pos + t;
                const int k0 = (sw > 0 && pos >= sw) ? (pos - sw + 1) : 0;
                for (int h = 0; h < Hq; ++h) {
                    const int kvh = h / (Hq / Hkv);
                    std::vector<float> sc(pos - k0 + 1);
                    float mx = -1e30f;
                    for (int kp = k0; kp <= pos; ++kp) {
                        const int slot = kp % kv_cap;
                        float dot = 0.0f;
                        for (int d = 0; d < HD; ++d) {
                            dot += h_bf2f(hq[((size_t)t * Hq + h) * HD + d]) *
                                   h_bf2f(hkc[((size_t)slot * Hkv + kvh) * HD + d]);
                        }
                        sc[kp - k0] = dot * scale;
                        if (sc[kp - k0] > mx) mx = sc[kp - k0];
                    }
                    float denom = 0.0f;
                    for (float& s : sc) { s = std::exp(s - mx); denom += s; }
                    for (int d = 0; d < HD; ++d) {
                        float acc = 0.0f;
                        for (int kp = k0; kp <= pos; ++kp) {
                            const int slot = kp % kv_cap;
                            acc += sc[kp - k0] * h_bf2f(hvc[((size_t)slot * Hkv + kvh) * HD + d]);
                        }
                        const size_t idx = ((size_t)t * Hq + h) * HD + d;
                        const float gv = h_bf2f(hg[idx]);
                        ref[idx] = (acc / denom) * (1.0f / (1.0f + std::exp(-gv)));
                    }
                }
            }
            check_close(sw == 0 ? "mg_attn_gated_prefill_full" : "mg_attn_gated_prefill_sliding",
                        got, ref, 3e-2f, 3e-2f);
        }
        (void)total_k;
        CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dg)); CHECK_HIP(hipFree(dkc));
        CHECK_HIP(hipFree(dvc)); CHECK_HIP(hipFree(dout));
    }

    CHECK_HIP(hipStreamDestroy(stream));
}

static void test_qwen4_chunked_deltanet_gfx11_parity() {
    if (!ink::qwen4_rocm_supports_chunked_deltanet_prefill()) return;
    constexpr int C = 64, nc = 2, T = C * nc, KH = 2, VH = 4, HD = 128;
    const int qkv_dim = KH * HD * 2 + VH * HD;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
    std::vector<__hip_bfloat16> h_qkv((size_t)T * qkv_dim), h_a(T * VH), h_b(T * VH);
    std::vector<__hip_bfloat16> h_z((size_t)T * VH * HD), h_Alog(VH), h_dt(VH), h_nw(HD);
    for (auto& v : h_qkv) v = h_f2bf(dist(rng));
    for (auto& v : h_a) v = h_f2bf(dist(rng));
    for (auto& v : h_b) v = h_f2bf(dist(rng));
    for (auto& v : h_z) v = h_f2bf(dist(rng));
    for (auto& v : h_Alog) v = h_f2bf(-1.0f + dist(rng));
    for (auto& v : h_dt) v = h_f2bf(-0.5f + dist(rng));
    for (auto& v : h_nw) v = h_f2bf(1.0f + dist(rng) * 0.2f);

    __hip_bfloat16 *d_qkv, *d_a, *d_b, *d_z, *d_Alog, *d_dt, *d_nw, *d_out_ref, *d_out_chk;
    __hip_bfloat16 *d_Q, *d_K, *d_Qs, *d_Ks, *d_Kbg, *d_Vb, *d_Twy, *d_Mbf;
    float *d_S_ref, *d_S_chk, *d_G, *d_Glast, *d_beta, *d_A, *d_M;
    const int HB = VH * nc;
    CHECK_HIP(hipMalloc(&d_qkv, h_qkv.size() * 2));
    CHECK_HIP(hipMalloc(&d_a, h_a.size() * 2));
    CHECK_HIP(hipMalloc(&d_b, h_b.size() * 2));
    CHECK_HIP(hipMalloc(&d_z, h_z.size() * 2));
    CHECK_HIP(hipMalloc(&d_Alog, h_Alog.size() * 2));
    CHECK_HIP(hipMalloc(&d_dt, h_dt.size() * 2));
    CHECK_HIP(hipMalloc(&d_nw, h_nw.size() * 2));
    CHECK_HIP(hipMalloc(&d_out_ref, (size_t)T * VH * HD * 2));
    CHECK_HIP(hipMalloc(&d_out_chk, (size_t)T * VH * HD * 2));
    CHECK_HIP(hipMalloc(&d_S_ref, (size_t)VH * HD * HD * 4));
    CHECK_HIP(hipMalloc(&d_S_chk, (size_t)VH * HD * HD * 4));
    CHECK_HIP(hipMalloc(&d_Q, (size_t)HB * C * HD * 2));
    CHECK_HIP(hipMalloc(&d_K, (size_t)HB * C * HD * 2));
    CHECK_HIP(hipMalloc(&d_Qs, (size_t)HB * C * HD * 2));
    CHECK_HIP(hipMalloc(&d_Ks, (size_t)HB * C * HD * 2));
    CHECK_HIP(hipMalloc(&d_Kbg, (size_t)HB * C * HD * 2));
    CHECK_HIP(hipMalloc(&d_Vb, (size_t)HB * C * HD * 2));
    CHECK_HIP(hipMalloc(&d_Twy, (size_t)HB * C * C * 2));
    CHECK_HIP(hipMalloc(&d_Mbf, (size_t)HB * C * C * 2));
    CHECK_HIP(hipMalloc(&d_G, (size_t)HB * C * 4));
    CHECK_HIP(hipMalloc(&d_Glast, (size_t)HB * 4));
    CHECK_HIP(hipMalloc(&d_beta, (size_t)HB * C * 4));
    CHECK_HIP(hipMalloc(&d_A, (size_t)HB * C * C * 4));
    CHECK_HIP(hipMalloc(&d_M, (size_t)HB * C * C * 4));

    CHECK_HIP(hipMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_a, h_a.data(), h_a.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_b, h_b.data(), h_b.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_z, h_z.data(), h_z.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_Alog, h_Alog.data(), h_Alog.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_dt, h_dt.data(), h_dt.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_nw, h_nw.data(), h_nw.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(d_S_ref, 0, (size_t)VH * HD * HD * 4));
    CHECK_HIP(hipMemset(d_S_chk, 0, (size_t)VH * HD * HD * 4));

    ink::launch_qwen4_gated_delta_rule(d_qkv, d_a, d_b, d_Alog, d_dt, d_S_ref, d_out_ref, T, KH, VH, HD, nullptr, nullptr);
    ink::launch_qwen4_rmsnorm_gated(d_out_ref, d_z, d_nw, d_out_ref, T * VH, HD, 1e-6f, false, nullptr);

    hipblasHandle_t blas = nullptr;
    hipblasCreate(&blas);
    const float one = 1.0f, zero = 0.0f;
    const long long s_CD = (long long)C * HD;
    const long long s_CC = (long long)C * C;
    ink::launch_qwen4_deltanet_chunk_prep(
        d_qkv, d_a, d_b, d_Alog, d_dt,
        d_Q, d_K, d_Qs, d_Ks, d_Kbg, d_Vb, d_G, d_Glast, d_beta,
        T, KH, VH, HD, C, nullptr);
    hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, C, C, HD,
        &one, d_K, HIP_R_16BF, HD, s_CD, d_K, HIP_R_16BF, HD, s_CD,
        &zero, d_A, HIP_R_32F, C, s_CC, HB, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, C, C, HD,
        &one, d_K, HIP_R_16BF, HD, s_CD, d_Q, HIP_R_16BF, HD, s_CD,
        &zero, d_M, HIP_R_32F, C, s_CC, HB, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    ink::launch_qwen4_deltanet_chunk_wy_solve(d_A, d_M, d_Twy, d_Mbf, d_G, d_beta, VH, nc, C, nullptr);
    __hip_bfloat16* d_W = d_Q;
    __hip_bfloat16* d_U = d_K;
    __hip_bfloat16* d_O = d_Vb;
    hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, HD, C, C,
        &one, d_Kbg, HIP_R_16BF, HD, s_CD, d_Twy, HIP_R_16BF, C, s_CC,
        &zero, d_W, HIP_R_16BF, HD, s_CD, HB, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, HD, C, C,
        &one, d_Vb, HIP_R_16BF, HD, s_CD, d_Twy, HIP_R_16BF, C, s_CC,
        &zero, d_U, HIP_R_16BF, HD, s_CD, HB, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    ink::launch_qwen4_deltanet_recurrence_gfx950(d_S_chk, d_U, d_O, d_W, d_Qs, d_Ks, d_Glast, VH, nc, nullptr);
    hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, HD, C, C,
        &one, d_U, HIP_R_16BF, HD, s_CD, d_Mbf, HIP_R_16BF, C, s_CC,
        &one, d_O, HIP_R_16BF, HD, s_CD, HB, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
    ink::launch_qwen4_deltanet_chunk_out_rmsnorm_gated(d_O, d_z, d_nw, d_out_chk, T, VH, HD, 1e-6f, false, nullptr);
    CHECK_HIP(hipDeviceSynchronize());
    hipblasDestroy(blas);

    auto read_bf_vec = [](const __hip_bfloat16* dp, size_t n) {
        std::vector<__hip_bfloat16> hb(n);
        CHECK_HIP(hipMemcpy(hb.data(), dp, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> hf(n);
        for (size_t i = 0; i < n; ++i) hf[i] = h_bf2f(hb[i]);
        return hf;
    };
    check_close("qwen4_chunked_deltanet_out_parity", read_bf_vec(d_out_chk, (size_t)T * VH * HD), read_bf_vec(d_out_ref, (size_t)T * VH * HD), 2e-2f);
    std::vector<float> h_S_ref((size_t)VH * HD * HD), h_S_chk((size_t)VH * HD * HD);
    CHECK_HIP(hipMemcpy(h_S_ref.data(), d_S_ref, h_S_ref.size() * 4, hipMemcpyDeviceToHost));
    CHECK_HIP(hipMemcpy(h_S_chk.data(), d_S_chk, h_S_chk.size() * 4, hipMemcpyDeviceToHost));
    check_close("qwen4_chunked_deltanet_state_parity", h_S_chk, h_S_ref, 3e-2f);

    CHECK_HIP(hipFree(d_qkv)); CHECK_HIP(hipFree(d_a)); CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipFree(d_z)); CHECK_HIP(hipFree(d_Alog)); CHECK_HIP(hipFree(d_dt));
    CHECK_HIP(hipFree(d_nw)); CHECK_HIP(hipFree(d_out_ref)); CHECK_HIP(hipFree(d_out_chk));
    CHECK_HIP(hipFree(d_S_ref)); CHECK_HIP(hipFree(d_S_chk));
    CHECK_HIP(hipFree(d_Q)); CHECK_HIP(hipFree(d_K)); CHECK_HIP(hipFree(d_Qs));
    CHECK_HIP(hipFree(d_Ks)); CHECK_HIP(hipFree(d_Kbg)); CHECK_HIP(hipFree(d_Vb));
    CHECK_HIP(hipFree(d_Twy)); CHECK_HIP(hipFree(d_Mbf));
    CHECK_HIP(hipFree(d_G)); CHECK_HIP(hipFree(d_Glast)); CHECK_HIP(hipFree(d_beta));
    CHECK_HIP(hipFree(d_A)); CHECK_HIP(hipFree(d_M));
}

static void test_qwen4_fp8_kv_attention_parity() {
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    const int Hq = 16, Hkv = 2, HD = 256, rotary = 64, seq_pre = 12, T_dec = 4;
    const int max_seq = 64, idx_h = 4, idx_d = 128, comp = 4, budget = 64;
    const float theta = 1e7f, eps = 1e-6f;

    auto rand_bf16 = [&](size_t n) {
        std::vector<__hip_bfloat16> v(n);
        for (auto& x : v) x = h_f2bf(dist(rng));
        return v;
    };

    auto h_qproj = rand_bf16((size_t)(seq_pre + T_dec) * Hq * 2 * HD);
    auto h_k     = rand_bf16((size_t)(seq_pre + T_dec) * Hkv * HD);
    auto h_v     = rand_bf16((size_t)(seq_pre + T_dec) * Hkv * HD);
    auto h_qn    = rand_bf16(HD);
    auto h_kn    = rand_bf16(HD);

    __hip_bfloat16 *d_qproj, *d_k, *d_v, *d_qn, *d_kn;
    __hip_bfloat16 *d_q, *d_gate, *d_kc_bf16, *d_vc_bf16, *d_out_bf16, *d_out_fp8;
    uint8_t *d_kc_fp8, *d_vc_fp8;
    float *d_ks, *d_vs, *d_split, *d_scores;
    int32_t *d_pos, *d_sel;

    CHECK_HIP(hipMalloc(&d_qproj, h_qproj.size() * 2));
    CHECK_HIP(hipMalloc(&d_k, h_k.size() * 2));
    CHECK_HIP(hipMalloc(&d_v, h_v.size() * 2));
    CHECK_HIP(hipMalloc(&d_qn, HD * 2));
    CHECK_HIP(hipMalloc(&d_kn, HD * 2));
    CHECK_HIP(hipMalloc(&d_q, (size_t)seq_pre * Hq * HD * 2));
    CHECK_HIP(hipMalloc(&d_gate, (size_t)seq_pre * Hq * HD * 2));
    CHECK_HIP(hipMalloc(&d_kc_bf16, (size_t)max_seq * Hkv * HD * 2));
    CHECK_HIP(hipMalloc(&d_vc_bf16, (size_t)max_seq * Hkv * HD * 2));
    CHECK_HIP(hipMalloc(&d_kc_fp8, (size_t)max_seq * Hkv * HD));
    CHECK_HIP(hipMalloc(&d_vc_fp8, (size_t)max_seq * Hkv * HD));
    CHECK_HIP(hipMalloc(&d_ks, (size_t)max_seq * Hkv * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_vs, (size_t)max_seq * Hkv * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_out_bf16, (size_t)seq_pre * Hq * HD * 2));
    CHECK_HIP(hipMalloc(&d_out_fp8, (size_t)seq_pre * Hq * HD * 2));
    CHECK_HIP(hipMalloc(&d_split, (size_t)8 * 32 * Hq * 258 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_scores, (size_t)seq_pre * 32 * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_sel, (size_t)seq_pre * 32 * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_pos, sizeof(int32_t) * 2));

    CHECK_HIP(hipMemcpy(d_qproj, h_qproj.data(), h_qproj.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_k, h_k.data(), h_k.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_v, h_v.data(), h_v.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_qn, h_qn.data(), HD * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kn, h_kn.data(), HD * 2, hipMemcpyHostToDevice));

    ink::launch_qwen4_attn_qk_prep_and_cache(
        d_qproj, d_k, d_v, d_qn, d_kn, d_q, d_gate, d_kc_bf16, d_vc_bf16,
        seq_pre, 0, Hq, Hkv, HD, rotary, theta, eps, nullptr);
    ink::launch_qwen4_sparse_attn(
        d_q, d_gate, d_kc_bf16, d_vc_bf16, nullptr, nullptr, d_scores, d_sel, d_out_bf16,
        seq_pre, 0, Hq, Hkv, HD, idx_h, idx_d, comp, budget, nullptr);

    ink::launch_qwen4_attn_qk_prep_and_cache_fp8(
        d_qproj, d_k, d_v, d_qn, d_kn, d_q, d_gate, d_kc_fp8, d_vc_fp8, d_ks, d_vs,
        seq_pre, 0, Hq, Hkv, HD, rotary, theta, eps, nullptr);
    ink::launch_qwen4_sparse_attn_fp8(
        d_q, d_gate, d_kc_fp8, d_vc_fp8, d_ks, d_vs, nullptr, nullptr, d_scores, d_sel, d_out_fp8,
        seq_pre, 0, Hq, Hkv, HD, idx_h, idx_d, comp, budget, nullptr);
    CHECK_HIP(hipDeviceSynchronize());

    auto read_bf = [](const __hip_bfloat16* p, size_t n) {
        std::vector<__hip_bfloat16> hb(n);
        CHECK_HIP(hipMemcpy(hb.data(), p, n * 2, hipMemcpyDeviceToHost));
        std::vector<float> hf(n);
        for (size_t i = 0; i < n; ++i) hf[i] = h_bf2f(hb[i]);
        return hf;
    };
    check_close("qwen4_fp8_kv_prefill_parity",
                read_bf(d_out_fp8, (size_t)seq_pre * Hq * HD),
                read_bf(d_out_bf16, (size_t)seq_pre * Hq * HD), 5e-2f);

    int32_t h_pos[2] = {seq_pre, seq_pre};
    CHECK_HIP(hipMemcpy(d_pos, h_pos, sizeof(h_pos), hipMemcpyHostToDevice));
    size_t q_off = (size_t)seq_pre * Hq * 2 * HD;
    size_t kv_off = (size_t)seq_pre * Hkv * HD;

    ink::launch_qwen4_attn_qk_prep_dpos(
        d_qproj + q_off, d_k + kv_off, d_v + kv_off, d_qn, d_kn, d_q, d_gate, d_kc_bf16, d_vc_bf16,
        T_dec, d_pos, Hq, Hkv, HD, rotary, theta, eps, nullptr);
    ink::launch_qwen4_sparse_attn_dpos(
        d_q, d_gate, d_kc_bf16, d_vc_bf16, nullptr, nullptr, d_scores, d_sel, d_out_bf16,
        T_dec, d_pos, 32, Hq, Hkv, HD, idx_h, idx_d, comp, budget, nullptr, d_split);

    ink::launch_qwen4_attn_qk_prep_dpos_fp8(
        d_qproj + q_off, d_k + kv_off, d_v + kv_off, d_qn, d_kn, d_q, d_gate, d_kc_fp8, d_vc_fp8, d_ks, d_vs,
        T_dec, d_pos, Hq, Hkv, HD, rotary, theta, eps, nullptr);
    ink::launch_qwen4_sparse_attn_dpos_fp8(
        d_q, d_gate, d_kc_fp8, d_vc_fp8, d_ks, d_vs, nullptr, nullptr, d_scores, d_sel, d_out_fp8,
        T_dec, d_pos, 32, Hq, Hkv, HD, idx_h, idx_d, comp, budget, nullptr, d_split);
    CHECK_HIP(hipDeviceSynchronize());

    check_close("qwen4_fp8_kv_dpos_split_parity",
                read_bf(d_out_fp8, (size_t)T_dec * Hq * HD),
                read_bf(d_out_bf16, (size_t)T_dec * Hq * HD), 5e-2f);

    uint8_t *h_kfp8_ptrs[2] = {d_kc_fp8, d_kc_fp8}, *h_vfp8_ptrs[2] = {d_vc_fp8, d_vc_fp8};
    float *h_ks_ptrs[2] = {d_ks, d_ks}, *h_vs_ptrs[2] = {d_vs, d_vs};
    __hip_bfloat16 *h_kbf_ptrs[2] = {d_kc_bf16, d_kc_bf16}, *h_vbf_ptrs[2] = {d_vc_bf16, d_vc_bf16};
    uint8_t **d_kfp8_p, **d_vfp8_p;
    float **d_ks_p, **d_vs_p;
    __hip_bfloat16 **d_kbf_p, **d_vbf_p;
    CHECK_HIP(hipMalloc(&d_kfp8_p, sizeof(uint8_t*) * 2));
    CHECK_HIP(hipMalloc(&d_vfp8_p, sizeof(uint8_t*) * 2));
    CHECK_HIP(hipMalloc(&d_ks_p, sizeof(float*) * 2));
    CHECK_HIP(hipMalloc(&d_vs_p, sizeof(float*) * 2));
    CHECK_HIP(hipMalloc(&d_kbf_p, sizeof(__hip_bfloat16*) * 2));
    CHECK_HIP(hipMalloc(&d_vbf_p, sizeof(__hip_bfloat16*) * 2));
    CHECK_HIP(hipMemcpy(d_kfp8_p, h_kfp8_ptrs, sizeof(h_kfp8_ptrs), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_vfp8_p, h_vfp8_ptrs, sizeof(h_vfp8_ptrs), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ks_p, h_ks_ptrs, sizeof(h_ks_ptrs), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_vs_p, h_vs_ptrs, sizeof(h_vs_ptrs), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_kbf_p, h_kbf_ptrs, sizeof(h_kbf_ptrs), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_vbf_p, h_vbf_ptrs, sizeof(h_vbf_ptrs), hipMemcpyHostToDevice));

    ink::launch_qwen4_dense_attn_batch(
        d_q, d_gate, d_kbf_p, d_vbf_p, d_out_bf16, 2, 1, d_pos, Hq, Hkv, HD, nullptr, d_split, 8 * 32);
    ink::launch_qwen4_dense_attn_batch_fp8(
        d_q, d_gate, d_kfp8_p, d_vfp8_p, d_ks_p, d_vs_p, d_out_fp8, 2, 1, d_pos, Hq, Hkv, HD, nullptr, d_split, 8 * 32);
    CHECK_HIP(hipDeviceSynchronize());

    check_close("qwen4_fp8_kv_batch_split_parity",
                read_bf(d_out_fp8, (size_t)2 * Hq * HD),
                read_bf(d_out_bf16, (size_t)2 * Hq * HD), 5e-2f);

    CHECK_HIP(hipFree(d_kfp8_p)); CHECK_HIP(hipFree(d_vfp8_p));
    CHECK_HIP(hipFree(d_ks_p)); CHECK_HIP(hipFree(d_vs_p));
    CHECK_HIP(hipFree(d_kbf_p)); CHECK_HIP(hipFree(d_vbf_p));
    CHECK_HIP(hipFree(d_qproj)); CHECK_HIP(hipFree(d_k)); CHECK_HIP(hipFree(d_v));
    CHECK_HIP(hipFree(d_qn)); CHECK_HIP(hipFree(d_kn));
    CHECK_HIP(hipFree(d_q)); CHECK_HIP(hipFree(d_gate));
    CHECK_HIP(hipFree(d_kc_bf16)); CHECK_HIP(hipFree(d_vc_bf16));
    CHECK_HIP(hipFree(d_kc_fp8)); CHECK_HIP(hipFree(d_vc_fp8));
    CHECK_HIP(hipFree(d_ks)); CHECK_HIP(hipFree(d_vs));
    CHECK_HIP(hipFree(d_out_bf16)); CHECK_HIP(hipFree(d_out_fp8));
    CHECK_HIP(hipFree(d_split)); CHECK_HIP(hipFree(d_scores)); CHECK_HIP(hipFree(d_sel)); CHECK_HIP(hipFree(d_pos));
}

static void test_nemochonk_rocm_kernels_parity() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    auto sig = [](float x) { return 1.0f / (1.0f + std::exp(-x)); };
    auto silu = [](float x) { return x / (1.0f + std::exp(-x)); };

    {
        const int T = 2, D = 64, R = 3;
        std::vector<int32_t> h_ids = {1, 3};
        std::vector<__hip_bfloat16> h_emb(4 * D), h_nw(D), h_upd(T * D), h_ext(T * D);
        for (auto& v : h_emb) v = h_f2bf(dist(rng));
        for (auto& v : h_nw) v = h_f2bf(0.5f + 0.5f * dist(rng));
        for (int i = 0; i < T * D; ++i) {
            h_upd[i] = h_f2bf(dist(rng));
            h_ext[i] = h_f2bf(dist(rng));
        }
        std::vector<float> h_rl = {-0.5f, 0.25f, 1.0f};
        std::vector<float> h_wl = {-1.0f, 0.0f, 0.5f};
        std::vector<float> h_ret = {-2.0f, 0.0f, 2.0f};

        int32_t* d_ids; __hip_bfloat16 *d_emb, *d_st, *d_nw, *d_out, *d_upd, *d_ext;
        float *d_rl, *d_wl, *d_ret;
        CHECK_HIP(hipMalloc(&d_ids, T * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_emb, h_emb.size() * 2));
        CHECK_HIP(hipMalloc(&d_st, T * R * D * 2));
        CHECK_HIP(hipMalloc(&d_nw, D * 2));
        CHECK_HIP(hipMalloc(&d_out, T * D * 2));
        CHECK_HIP(hipMalloc(&d_upd, T * D * 2));
        CHECK_HIP(hipMalloc(&d_ext, T * D * 2));
        CHECK_HIP(hipMalloc(&d_rl, R * 4));
        CHECK_HIP(hipMalloc(&d_wl, R * 4));
        CHECK_HIP(hipMalloc(&d_ret, R * 4));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), T * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_emb, h_emb.data(), h_emb.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_nw, h_nw.data(), D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_upd, h_upd.data(), T * D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ext, h_ext.data(), T * D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_rl, h_rl.data(), R * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wl, h_wl.data(), R * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ret, h_ret.data(), R * 4, hipMemcpyHostToDevice));

        ink::launch_nemochonk_embed_broadcast(d_ids, d_emb, d_st, T, D, R, 0);
        ink::launch_nemochonk_wide_residual_write(d_st, d_upd, d_ext, d_wl, d_ret, T, D, R, 0.1f, 0);
        ink::launch_nemochonk_wide_residual_read_rmsnorm(d_st, d_rl, d_nw, d_out, T, D, R, 1e-5f, 0);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> got_bf(T * D);
        CHECK_HIP(hipMemcpy(got_bf.data(), d_out, T * D * 2, hipMemcpyDeviceToHost));
        std::vector<float> got(T * D), ref(T * D);
        for (int t = 0; t < T; ++t) {
            std::vector<float> st(R * D);
            for (int s = 0; s < R; ++s) {
                float wf = 2.0f * sig(h_wl[s]);
                float rf = 1.0f - 0.1f * sig(-h_ret[s]);
                for (int d = 0; d < D; ++d) {
                    float x0 = h_bf2f(h_emb[h_ids[t] * D + d]);
                    float u = h_bf2f(h_upd[t * D + d]) + h_bf2f(h_ext[t * D + d]);
                    st[s * D + d] = ink::nemochonk_round_bf16_f32(rf * x0 + wf * u);
                }
            }
            std::vector<float> mix(D, 0.0f);
            float sq = 0.0f;
            for (int d = 0; d < D; ++d) {
                float m = 0.0f;
                for (int s = 0; s < R; ++s) {
                    float f = ink::nemochonk_round_bf16_f32(sig(h_rl[s]));
                    m += f * st[s * D + d];
                }
                mix[d] = ink::nemochonk_round_bf16_f32(m);
                sq += mix[d] * mix[d];
            }
            float inv_rms = 1.0f / std::sqrt(sq / D + 1e-5f);
            for (int d = 0; d < D; ++d) {
                got[t * D + d] = h_bf2f(got_bf[t * D + d]);
                ref[t * D + d] = mix[d] * inv_rms * h_bf2f(h_nw[d]);
            }
        }
        check_close("nemochonk_wide_residual", got, ref, 2e-2f);
        CHECK_HIP(hipFree(d_ids)); CHECK_HIP(hipFree(d_emb)); CHECK_HIP(hipFree(d_st));
        CHECK_HIP(hipFree(d_nw)); CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_upd));
        CHECK_HIP(hipFree(d_ext)); CHECK_HIP(hipFree(d_rl)); CHECK_HIP(hipFree(d_wl)); CHECK_HIP(hipFree(d_ret));
    }

    {
        const int T = 4, N = 96, K = 256;
        std::vector<__hip_bfloat16> hx(T * K), hw(N * K);
        for (auto& v : hx) v = h_f2bf(dist(rng));
        for (auto& v : hw) v = h_f2bf(dist(rng));
        std::vector<uint16_t> hw_u16(N * K);
        std::memcpy(hw_u16.data(), hw.data(), N * K * 2);
        std::vector<uint8_t> h_fp8(N * K), h_sc(N * (K / 32));
        ink::nemochonk_quantize_bf16_to_mxfp8_block32(hw_u16.data(), h_fp8.data(), h_sc.data(), N, K);

        __hip_bfloat16 *dx, *dw, *dy_bf, *dy_fp8, *d_deq;
        float *dy_f32, *dy_fp8_f32;
        uint8_t *dw_fp8, *dw_sc;
        CHECK_HIP(hipMalloc(&dx, T * K * 2));
        CHECK_HIP(hipMalloc(&dw, N * K * 2));
        CHECK_HIP(hipMalloc(&dy_bf, T * N * 2));
        CHECK_HIP(hipMalloc(&dy_fp8, T * N * 2));
        CHECK_HIP(hipMalloc(&d_deq, N * K * 2));
        CHECK_HIP(hipMalloc(&dy_f32, T * N * 4));
        CHECK_HIP(hipMalloc(&dy_fp8_f32, T * N * 4));
        CHECK_HIP(hipMalloc(&dw_fp8, N * K));
        CHECK_HIP(hipMalloc(&dw_sc, N * (K / 32)));
        CHECK_HIP(hipMemcpy(dx, hx.data(), T * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), N * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw_fp8, h_fp8.data(), N * K, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw_sc, h_sc.data(), N * (K / 32), hipMemcpyHostToDevice));

        ink::launch_nemochonk_bf16_gemv(dx, dw, dy_bf, N, K, 0);
        ink::launch_nemochonk_bf16_linear(dx, dw, dy_bf, T, N, K, 0);
        ink::launch_nemochonk_bf16_linear_f32(dx, dw, dy_f32, T, N, K, 0);
        ink::launch_nemochonk_mxfp8_linear(dx, dw_fp8, nullptr, dw_sc, dy_fp8, T, N, K, 0);
        ink::launch_nemochonk_mxfp8_linear_f32(dx, dw_fp8, nullptr, dw_sc, dy_fp8_f32, T, N, K, 0);
        ink::launch_nemochonk_mxfp8_dequant_bf16(dw_fp8, nullptr, dw_sc, d_deq, N, K, 0);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> got_bf(T * N), got_fp8(T * N), got_deq(N * K);
        std::vector<float> got_f32(T * N), got_fp8_f32(T * N);
        CHECK_HIP(hipMemcpy(got_bf.data(), dy_bf, T * N * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_f32.data(), dy_f32, T * N * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_fp8.data(), dy_fp8, T * N * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_fp8_f32.data(), dy_fp8_f32, T * N * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_deq.data(), d_deq, N * K * 2, hipMemcpyDeviceToHost));

        std::vector<float> ref_bf(T * N), ref_fp8(T * N), g_bf(T * N), g_fp8(T * N), g_deq(N * K), ref_deq(N * K);
        for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
                float sc = cpu_ue8m0(h_sc[n * (K / 32) + (k / 32)]);
                ref_deq[n * K + k] = cpu_e4m3(h_fp8[n * K + k]) * sc;
                g_deq[n * K + k] = h_bf2f(got_deq[n * K + k]);
            }
        }
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                float s1 = 0.0f, s2 = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float xv = h_bf2f(hx[t * K + k]);
                    s1 += xv * h_bf2f(hw[n * K + k]);
                    s2 += xv * ref_deq[n * K + k];
                }
                ref_bf[t * N + n] = s1;
                ref_fp8[t * N + n] = s2;
                g_bf[t * N + n] = h_bf2f(got_bf[t * N + n]);
                g_fp8[t * N + n] = h_bf2f(got_fp8[t * N + n]);
            }
        }
        check_close("nemochonk_bf16_linear_t4", g_bf, ref_bf, 8e-2f, 2e-2f);
        check_close("nemochonk_bf16_linear_f32_t4", got_f32, ref_bf, 2e-2f, 1e-2f);
        check_close("nemochonk_mxfp8_dequant_bf16", g_deq, ref_deq, 2e-2f, 2e-2f);
        check_close("nemochonk_mxfp8_linear_t4", g_fp8, ref_fp8, 8e-2f, 2e-2f);
        check_close("nemochonk_mxfp8_linear_f32_t4", got_fp8_f32, ref_fp8, 2e-2f, 1e-2f);

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dy_bf));
        CHECK_HIP(hipFree(dy_fp8)); CHECK_HIP(hipFree(d_deq)); CHECK_HIP(hipFree(dy_f32));
        CHECK_HIP(hipFree(dy_fp8_f32)); CHECK_HIP(hipFree(dw_fp8)); CHECK_HIP(hipFree(dw_sc));
    }

    for (int T : {1, 2, 4, 8}) {
        const int N = 512, K = 3072;
        std::vector<__hip_bfloat16> hx(T * K), hw(N * K);
        for (auto& v : hx) v = h_f2bf(0.25f * dist(rng));
        for (auto& v : hw) v = h_f2bf(0.25f * dist(rng));
        std::vector<uint16_t> hw_u16(N * K);
        std::memcpy(hw_u16.data(), hw.data(), (size_t)N * K * 2);
        std::vector<uint8_t> h_fp8(N * K), h_sc(N * (K / 32));
        ink::nemochonk_quantize_bf16_to_mxfp8_block32(hw_u16.data(), h_fp8.data(), h_sc.data(), N, K);

        __hip_bfloat16 *dx, *dw, *dy_bf, *dy_fp8, *dy_fp8_relu;
        float *dy_f32, *dy_fp8_f32;
        uint8_t *dw_fp8, *dw_sc;
        CHECK_HIP(hipMalloc(&dx, (size_t)T * K * 2));
        CHECK_HIP(hipMalloc(&dw, (size_t)N * K * 2));
        CHECK_HIP(hipMalloc(&dy_bf, (size_t)T * N * 2));
        CHECK_HIP(hipMalloc(&dy_fp8, (size_t)T * N * 2));
        CHECK_HIP(hipMalloc(&dy_fp8_relu, (size_t)T * N * 2));
        CHECK_HIP(hipMalloc(&dy_f32, (size_t)T * N * 4));
        CHECK_HIP(hipMalloc(&dy_fp8_f32, (size_t)T * N * 4));
        CHECK_HIP(hipMalloc(&dw_fp8, (size_t)N * K));
        CHECK_HIP(hipMalloc(&dw_sc, (size_t)N * (K / 32)));
        CHECK_HIP(hipMemcpy(dx, hx.data(), (size_t)T * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw, hw.data(), (size_t)N * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw_fp8, h_fp8.data(), (size_t)N * K, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw_sc, h_sc.data(), (size_t)N * (K / 32), hipMemcpyHostToDevice));

        ink::launch_nemochonk_bf16_linear(dx, dw, dy_bf, T, N, K, 0);
        ink::launch_nemochonk_bf16_linear_f32(dx, dw, dy_f32, T, N, K, 0);
        ink::launch_nemochonk_mxfp8_linear(dx, dw_fp8, nullptr, dw_sc, dy_fp8, T, N, K, 0, false, 16.0f);
        ink::launch_nemochonk_mxfp8_linear(dx, dw_fp8, nullptr, dw_sc, dy_fp8_relu, T, N, K, 0, true, 16.0f);
        ink::launch_nemochonk_mxfp8_linear_f32(dx, dw_fp8, nullptr, dw_sc, dy_fp8_f32, T, N, K, 0);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> got_bf(T * N), got_fp8(T * N), got_fp8_relu(T * N);
        std::vector<float> got_f32(T * N), got_fp8_f32(T * N);
        CHECK_HIP(hipMemcpy(got_bf.data(), dy_bf, (size_t)T * N * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_f32.data(), dy_f32, (size_t)T * N * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_fp8.data(), dy_fp8, (size_t)T * N * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_fp8_relu.data(), dy_fp8_relu, (size_t)T * N * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_fp8_f32.data(), dy_fp8_f32, (size_t)T * N * 4, hipMemcpyDeviceToHost));

        std::vector<float> ref_bf(T * N), ref_fp8(T * N), ref_fp8_relu(T * N);
        std::vector<float> g_bf(T * N), g_fp8(T * N), g_fp8_relu(T * N);
        for (int t = 0; t < T; ++t) {
            for (int n = 0; n < N; ++n) {
                float s1 = 0.0f, s2 = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float xv = h_bf2f(hx[t * K + k]);
                    s1 += xv * h_bf2f(hw[n * K + k]);
                    float sc = cpu_ue8m0(h_sc[n * (K / 32) + (k / 32)]);
                    s2 += xv * cpu_e4m3(h_fp8[n * K + k]) * sc;
                }
                ref_bf[t * N + n] = s1;
                ref_fp8[t * N + n] = s2;
                float s2b = ink::nemochonk_round_bf16_f32(s2);
                float c = 16.0f * std::tanh(s2b / 16.0f);
                float cb = ink::nemochonk_round_bf16_f32(c);
                float rr = cb > 0.0f ? cb : 0.0f;
                ref_fp8_relu[t * N + n] = ink::nemochonk_round_bf16_f32(rr * rr);
                g_bf[t * N + n] = h_bf2f(got_bf[t * N + n]);
                g_fp8[t * N + n] = h_bf2f(got_fp8[t * N + n]);
                g_fp8_relu[t * N + n] = h_bf2f(got_fp8_relu[t * N + n]);
            }
        }
        std::string sfx = "_rpb_t" + std::to_string(T);
        check_close(("nemochonk_bf16_linear" + sfx).c_str(), g_bf, ref_bf, 0.15f, 2e-2f);
        check_close(("nemochonk_bf16_linear_f32" + sfx).c_str(), got_f32, ref_bf, 5e-2f, 1e-2f);
        check_close(("nemochonk_mxfp8_linear" + sfx).c_str(), g_fp8, ref_fp8, 0.15f, 2e-2f);
        check_close(("nemochonk_mxfp8_linear_relu2" + sfx).c_str(), g_fp8_relu, ref_fp8_relu, 0.5f, 3e-2f);
        check_close(("nemochonk_mxfp8_linear_f32" + sfx).c_str(), got_fp8_f32, ref_fp8, 5e-2f, 1e-2f);

        CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dy_bf));
        CHECK_HIP(hipFree(dy_fp8)); CHECK_HIP(hipFree(dy_fp8_relu)); CHECK_HIP(hipFree(dy_f32));
        CHECK_HIP(hipFree(dy_fp8_f32)); CHECK_HIP(hipFree(dw_fp8)); CHECK_HIP(hipFree(dw_sc));
    }

    {
        const int T = 3, H = 2, dk = 128, dv = 64, N_h = 3;
        std::vector<__hip_bfloat16> hq(T * H * dk), hk(T * H * N_h * dk), hv(T * H * N_h * dv);
        std::vector<__hip_bfloat16> hdec(T * H), hbeta(T * H * N_h), hgate(T * H * dv), honorm(H * dv);
        std::vector<float> hA(H), hdt(H);
        for (auto& x : hq) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hk) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hv) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hdec) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hbeta) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hgate) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : honorm) x = h_f2bf(0.5f + 0.5f * dist(rng));
        for (auto& x : hA) x = 0.5f * dist(rng);
        for (auto& x : hdt) x = 0.5f * dist(rng);

        __hip_bfloat16 *dq, *dk_p, *dv_p, *ddec, *dbeta, *dy, *dgate, *donorm, *dyn;
        float *dA, *ddt, *dssm;
        CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
        CHECK_HIP(hipMalloc(&dk_p, hk.size() * 2));
        CHECK_HIP(hipMalloc(&dv_p, hv.size() * 2));
        CHECK_HIP(hipMalloc(&ddec, hdec.size() * 2));
        CHECK_HIP(hipMalloc(&dbeta, hbeta.size() * 2));
        CHECK_HIP(hipMalloc(&dy, T * H * dv * 2));
        CHECK_HIP(hipMalloc(&dgate, hgate.size() * 2));
        CHECK_HIP(hipMalloc(&donorm, honorm.size() * 2));
        CHECK_HIP(hipMalloc(&dyn, T * H * dv * 2));
        CHECK_HIP(hipMalloc(&dA, H * 4));
        CHECK_HIP(hipMalloc(&ddt, H * 4));
        CHECK_HIP(hipMalloc(&dssm, H * dv * dk * 4));
        CHECK_HIP(hipMemset(dssm, 0, H * dv * dk * 4));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dk_p, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv_p, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddec, hdec.data(), hdec.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dbeta, hbeta.data(), hbeta.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dgate, hgate.data(), hgate.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(donorm, honorm.data(), honorm.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dA, hA.data(), H * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddt, hdt.data(), H * 4, hipMemcpyHostToDevice));

        ink::launch_nemochonk_gdp_recurrence(dq, dk_p, dv_p, ddec, dbeta, dA, ddt, dssm, dy, T, H, dk, dv, N_h, false, 0.0f, 0);
        ink::launch_nemochonk_gdp_gated_rmsnorm(dy, dgate, donorm, dyn, T, H, dv, 1e-5f, 0);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> got_bf(T * H * dv);
        CHECK_HIP(hipMemcpy(got_bf.data(), dyn, got_bf.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got(T * H * dv), ref(T * H * dv), S(H * dv * dk, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float dec = h_bf2f(hdec[t * H + h]);
                float xsp = dec + hdt[h];
                float sp = xsp > 20.0f ? xsp : std::log1p(std::exp(xsp));
                float dm = std::exp(-std::exp(hA[h]) * sp);
                for (int i = 0; i < dv * dk; ++i) S[(h * dv * dk) + i] *= dm;
                for (int j = 0; j < N_h; ++j) {
                    float b = sig(h_bf2f(hbeta[(t * H + h) * N_h + j]));
                    std::vector<float> kh(dk);
                    float kn = 0.0f;
                    for (int c = 0; c < dk; ++c) {
                        kh[c] = h_bf2f(hk[((t * H + h) * N_h + j) * dk + c]);
                        kn += kh[c] * kh[c];
                    }
                    kn = std::sqrt(kn) + 1e-6f;
                    for (int c = 0; c < dk; ++c) kh[c] /= kn;
                    for (int r = 0; r < dv; ++r) {
                        float pred = 0.0f;
                        for (int c = 0; c < dk; ++c) pred += S[(h * dv + r) * dk + c] * kh[c];
                        float err = b * (h_bf2f(hv[((t * H + h) * N_h + j) * dv + r]) - pred);
                        for (int c = 0; c < dk; ++c) S[(h * dv + r) * dk + c] += err * kh[c];
                    }
                }
                std::vector<float> qh(dk), z(dv);
                float qn = 0.0f;
                for (int c = 0; c < dk; ++c) {
                    qh[c] = h_bf2f(hq[(t * H + h) * dk + c]);
                    qn += qh[c] * qh[c];
                }
                qn = std::sqrt(qn) + 1e-6f;
                for (int c = 0; c < dk; ++c) qh[c] /= qn;
                float sq = 0.0f;
                for (int r = 0; r < dv; ++r) {
                    float dot = 0.0f;
                    for (int c = 0; c < dk; ++c) dot += S[(h * dv + r) * dk + c] * qh[c];
                    float yv = ink::nemochonk_round_bf16_f32(dot / std::sqrt((float)dk));
                    z[r] = yv * silu(h_bf2f(hgate[(t * H + h) * dv + r]));
                    sq += z[r] * z[r];
                }
                float inv_rms = 1.0f / std::sqrt(sq / dv + 1e-5f);
                for (int r = 0; r < dv; ++r) {
                    int idx = (t * H + h) * dv + r;
                    got[idx] = h_bf2f(got_bf[idx]);
                    ref[idx] = z[r] * inv_rms * h_bf2f(honorm[h * dv + r]);
                }
            }
        }
        check_close("nemochonk_gdp_recurrence_and_gated_norm", got, ref, 3e-2f, 2e-2f);
        CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dk_p)); CHECK_HIP(hipFree(dv_p));
        CHECK_HIP(hipFree(ddec)); CHECK_HIP(hipFree(dbeta)); CHECK_HIP(hipFree(dy));
        CHECK_HIP(hipFree(dgate)); CHECK_HIP(hipFree(donorm)); CHECK_HIP(hipFree(dyn));
        CHECK_HIP(hipFree(dA)); CHECK_HIP(hipFree(ddt)); CHECK_HIP(hipFree(dssm));
    }

    {
        const int T = 2, E = 16, topk = 4, D_lat = 64, I = 128;
        std::vector<float> h_logits(T * E), h_bias(E);
        for (auto& v : h_logits) v = dist(rng);
        for (auto& v : h_bias) v = 0.1f * dist(rng);
        std::vector<__hip_bfloat16> h_lat(T * D_lat);
        for (auto& v : h_lat) v = h_f2bf(0.5f * dist(rng));
        std::vector<uint8_t> h_w1(E * I * (D_lat / 2)), h_w1s(E * I * (D_lat / 32), 127);
        std::vector<uint8_t> h_w2(E * D_lat * (I / 2)), h_w2s(E * D_lat * (I / 32), 127);
        for (auto& v : h_w1) v = (uint8_t)(rng() & 0xFFu);
        for (auto& v : h_w2) v = (uint8_t)(rng() & 0xFFu);

        float *d_log, *d_bias, *d_wts, *d_yf32;
        int32_t *d_ids, *d_sids;
        __hip_bfloat16 *d_hlat, *d_inter, *d_ylat;
        uint8_t *dw1, *dw1s, *dw2, *dw2s;
        CHECK_HIP(hipMalloc(&d_log, T * E * 4));
        CHECK_HIP(hipMalloc(&d_bias, E * 4));
        CHECK_HIP(hipMalloc(&d_ids, T * topk * 4));
        CHECK_HIP(hipMalloc(&d_sids, T * topk * 4));
        CHECK_HIP(hipMalloc(&d_wts, T * topk * 4));
        CHECK_HIP(hipMalloc(&d_hlat, T * D_lat * 2));
        CHECK_HIP(hipMalloc(&d_inter, T * topk * I * 2));
        CHECK_HIP(hipMalloc(&d_yf32, T * D_lat * 4));
        CHECK_HIP(hipMalloc(&d_ylat, T * D_lat * 2));
        CHECK_HIP(hipMalloc(&dw1, h_w1.size()));
        CHECK_HIP(hipMalloc(&dw1s, h_w1s.size()));
        CHECK_HIP(hipMalloc(&dw2, h_w2.size()));
        CHECK_HIP(hipMalloc(&dw2s, h_w2s.size()));
        CHECK_HIP(hipMemcpy(d_log, h_logits.data(), T * E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_bias, h_bias.data(), E * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_hlat, h_lat.data(), T * D_lat * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw1, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw1s, h_w1s.data(), h_w1s.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw2, h_w2.data(), h_w2.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw2s, h_w2s.data(), h_w2s.size(), hipMemcpyHostToDevice));

        ink::launch_nemochonk_moe_router_topk(d_log, d_bias, d_ids, d_wts, T, E, topk, 3.16f, false, 0, d_sids, 0, E);
        ink::launch_nemochonk_mxfp4_expert_w1_clamped_relu2(d_hlat, d_sids, dw1, dw1s, d_inter, T, topk, I, D_lat, 16.0f, 0);
        ink::launch_nemochonk_mxfp4_expert_w2_accum(d_inter, d_sids, d_wts, dw2, dw2s, d_ylat, T, topk, D_lat, I, 0, d_yf32);
        CHECK_HIP(hipDeviceSynchronize());

        int32_t *d_off, *d_sp;
        __hip_bfloat16 *d_inter_g, *d_ylat_g;
        CHECK_HIP(hipMalloc(&d_off, (E + 1) * 4));
        CHECK_HIP(hipMalloc(&d_sp, T * topk * 4));
        CHECK_HIP(hipMalloc(&d_inter_g, T * topk * I * 2));
        CHECK_HIP(hipMalloc(&d_ylat_g, T * D_lat * 2));
        ink::launch_nemochonk_moe_group_tokens(d_sids, d_off, d_sp, T, topk, E, 0);
        ink::launch_nemochonk_mxfp4_expert_w1_grouped(d_hlat, d_off, d_sp, dw1, dw1s, d_inter_g, E, topk, I, D_lat, 16.0f, 0);
        ink::launch_nemochonk_mxfp4_expert_w2_grouped(d_inter_g, d_off, d_sp, d_wts, dw2, dw2s, d_yf32, d_ylat_g, T, E, topk, D_lat, I, 0);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> got_ybf_g(T * D_lat);
        CHECK_HIP(hipMemcpy(got_ybf_g.data(), d_ylat_g, T * D_lat * 2, hipMemcpyDeviceToHost));
        std::vector<float> got_g(T * D_lat);
        for (int i = 0; i < T * D_lat; ++i) got_g[i] = h_bf2f(got_ybf_g[i]);

        std::vector<int32_t> h_sids_all(T * topk);
        CHECK_HIP(hipMemcpy(h_sids_all.data(), d_sids, T * topk * 4, hipMemcpyDeviceToHost));
        std::vector<int32_t> h_sids_p0(T * topk, -1), h_sids_p1(T * topk, -1);
        for (int i = 0; i < T * topk; ++i) {
            if (h_sids_all[i] < E / 2) h_sids_p0[i] = h_sids_all[i];
            else h_sids_p1[i] = h_sids_all[i];
        }
        int32_t *d_sids_p0, *d_sids_p1;
        CHECK_HIP(hipMalloc(&d_sids_p0, T * topk * 4));
        CHECK_HIP(hipMalloc(&d_sids_p1, T * topk * 4));
        CHECK_HIP(hipMemcpy(d_sids_p0, h_sids_p0.data(), T * topk * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sids_p1, h_sids_p1.data(), T * topk * 4, hipMemcpyHostToDevice));
        ink::launch_nemochonk_moe_group_tokens(d_sids_p0, d_off, d_sp, T, topk, E, 0);
        ink::launch_nemochonk_mxfp4_expert_w1_grouped(d_hlat, d_off, d_sp, dw1, dw1s, d_inter_g, E, topk, I, D_lat, 16.0f, 0);
        ink::launch_nemochonk_mxfp4_expert_w2_grouped(d_inter_g, d_off, d_sp, d_wts, dw2, dw2s, d_yf32, d_ylat_g, T, E, topk, D_lat, I, 0, false);
        ink::launch_nemochonk_moe_group_tokens(d_sids_p1, d_off, d_sp, T, topk, E, 0);
        ink::launch_nemochonk_mxfp4_expert_w1_grouped(d_hlat, d_off, d_sp, dw1, dw1s, d_inter_g, E, topk, I, D_lat, 16.0f, 0);
        ink::launch_nemochonk_mxfp4_expert_w2_grouped(d_inter_g, d_off, d_sp, d_wts, dw2, dw2s, d_yf32, d_ylat_g, T, E, topk, D_lat, I, 0, true);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<__hip_bfloat16> got_ybf_g2(T * D_lat);
        CHECK_HIP(hipMemcpy(got_ybf_g2.data(), d_ylat_g, T * D_lat * 2, hipMemcpyDeviceToHost));
        std::vector<float> got_g2(T * D_lat);
        for (int i = 0; i < T * D_lat; ++i) got_g2[i] = h_bf2f(got_ybf_g2[i]);
        CHECK_HIP(hipFree(d_sids_p0)); CHECK_HIP(hipFree(d_sids_p1));
        CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_sp));
        CHECK_HIP(hipFree(d_inter_g)); CHECK_HIP(hipFree(d_ylat_g));

        std::vector<int32_t> got_ids(T * topk);
        std::vector<float> got_wts(T * topk);
        std::vector<__hip_bfloat16> got_ybf(T * D_lat);
        CHECK_HIP(hipMemcpy(got_ids.data(), d_ids, T * topk * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_wts.data(), d_wts, T * topk * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_ybf.data(), d_ylat, T * D_lat * 2, hipMemcpyDeviceToHost));

        std::vector<float> got(T * D_lat), ref(T * D_lat, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < topk; ++k) {
                int eid = got_ids[t * topk + k];
                float wt = got_wts[t * topk + k];
                std::vector<float> inter(I, 0.0f);
                for (int r = 0; r < I; ++r) {
                    float acc = 0.0f;
                    for (int d = 0; d < D_lat; ++d) {
                        uint8_t byte = h_w1[(eid * I + r) * (D_lat / 2) + (d / 2)];
                        uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0x0Fu);
                        float sc = cpu_ue8m0(h_w1s[(eid * I + r) * (D_lat / 32) + (d / 32)]);
                        acc += h_bf2f(h_lat[t * D_lat + d]) * cpu_e2m1(nib) * sc;
                    }
                    float c = 16.0f * std::tanh(acc / 16.0f);
                    float cb = ink::nemochonk_round_bf16_f32(c);
                    float rr = cb > 0.0f ? cb : 0.0f;
                    inter[r] = ink::nemochonk_round_bf16_f32(rr * rr);
                }
                for (int d = 0; d < D_lat; ++d) {
                    float acc = 0.0f;
                    for (int r = 0; r < I; ++r) {
                        uint8_t byte = h_w2[(eid * D_lat + d) * (I / 2) + (r / 2)];
                        uint8_t nib = (r & 1) ? (byte >> 4) : (byte & 0x0Fu);
                        float sc = cpu_ue8m0(h_w2s[(eid * D_lat + d) * (I / 32) + (r / 32)]);
                        acc += inter[r] * cpu_e2m1(nib) * sc;
                    }
                    ref[t * D_lat + d] += acc * wt;
                }
            }
            for (int d = 0; d < D_lat; ++d) got[t * D_lat + d] = h_bf2f(got_ybf[t * D_lat + d]);
        }
        check_close("nemochonk_mxfp4_moe_w1_w2", got, ref, 0.5f, 3e-2f);
        check_close("nemochonk_mxfp4_moe_grouped_w1_w2", got_g, got, 1e-2f, 1e-2f);
        check_close("nemochonk_mxfp4_moe_grouped_two_pass_accum", got_g2, got_g, 1e-2f, 1e-2f);

        {
            int max_active = std::min(T * topk, E);
            int32_t *d_act_e, *d_act_off, *d_act_sp, *d_nact;
            __hip_bfloat16 *d_inter_c, *d_ylat_c;
            CHECK_HIP(hipMalloc(&d_act_e, (size_t)max_active * 4));
            CHECK_HIP(hipMalloc(&d_act_off, (size_t)(max_active + 1) * 4));
            CHECK_HIP(hipMalloc(&d_act_sp, (size_t)T * topk * 4));
            CHECK_HIP(hipMalloc(&d_nact, 4));
            CHECK_HIP(hipMalloc(&d_inter_c, (size_t)T * topk * I * 2));
            CHECK_HIP(hipMalloc(&d_ylat_c, (size_t)T * D_lat * 2));

            ink::launch_nemochonk_moe_group_tokens_compact(
                d_sids, d_act_e, d_act_off, d_act_sp, d_nact, T, topk, E, 0);
            ink::launch_nemochonk_mxfp4_expert_w1_grouped_small(
                d_hlat, d_act_e, d_act_off, d_act_sp, d_nact, dw1, dw1s, d_inter_c,
                max_active, topk, I, D_lat, 16.0f, 0);
            ink::launch_nemochonk_mxfp4_expert_w2_grouped_small(
                d_inter_c, d_act_e, d_act_off, d_act_sp, d_nact, d_wts, dw2, dw2s,
                d_yf32, d_ylat_c, T, max_active, topk, D_lat, I, 0, false);
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<__hip_bfloat16> got_ybf_c(T * D_lat);
            CHECK_HIP(hipMemcpy(got_ybf_c.data(), d_ylat_c, (size_t)T * D_lat * 2, hipMemcpyDeviceToHost));
            std::vector<float> got_c(T * D_lat);
            for (int i = 0; i < T * D_lat; ++i) got_c[i] = h_bf2f(got_ybf_c[i]);
            check_close("nemochonk_mxfp4_moe_grouped_compact_w1_w2", got_c, got, 1e-2f, 1e-2f);

            CHECK_HIP(hipFree(d_act_e)); CHECK_HIP(hipFree(d_act_off));
            CHECK_HIP(hipFree(d_act_sp)); CHECK_HIP(hipFree(d_nact));
            CHECK_HIP(hipFree(d_inter_c)); CHECK_HIP(hipFree(d_ylat_c));
        }

        CHECK_HIP(hipFree(d_log)); CHECK_HIP(hipFree(d_bias)); CHECK_HIP(hipFree(d_ids));
        CHECK_HIP(hipFree(d_sids)); CHECK_HIP(hipFree(d_wts)); CHECK_HIP(hipFree(d_hlat));
        CHECK_HIP(hipFree(d_inter)); CHECK_HIP(hipFree(d_yf32)); CHECK_HIP(hipFree(d_ylat));
        CHECK_HIP(hipFree(dw1)); CHECK_HIP(hipFree(dw1s)); CHECK_HIP(hipFree(dw2)); CHECK_HIP(hipFree(dw2s));
    }

    {
        const int T = 3, H = 4, HD = 256, idx_H = 4, idx_D = 128, topk = 8, max_seq = 16;
        std::vector<__hip_bfloat16> hq(T * H * HD), hk(T * HD), hv(T * HD);
        std::vector<__hip_bfloat16> hiq(T * idx_H * idx_D), hik(T * idx_D), hiw(T * idx_H), hknw(idx_D), hknb(idx_D);
        for (auto& x : hq) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hk) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hv) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hiq) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hik) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hiw) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hknw) x = h_f2bf(0.5f + 0.25f * dist(rng));
        for (auto& x : hknb) x = h_f2bf(0.1f * dist(rng));

        __hip_bfloat16 *dq, *dk_p, *dv_p, *dout, *diq, *dik, *diw, *dknw, *dknb;
        uint8_t *dq_fp8, *dk_cache, *dkv_cache;
        float *dw_sc, *dscores;
        int32_t *dtopk;
        CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
        CHECK_HIP(hipMalloc(&dk_p, hk.size() * 2));
        CHECK_HIP(hipMalloc(&dv_p, hv.size() * 2));
        CHECK_HIP(hipMalloc(&dout, T * H * HD * 2));
        CHECK_HIP(hipMalloc(&diq, hiq.size() * 2));
        CHECK_HIP(hipMalloc(&dik, hik.size() * 2));
        CHECK_HIP(hipMalloc(&diw, hiw.size() * 2));
        CHECK_HIP(hipMalloc(&dknw, idx_D * 2));
        CHECK_HIP(hipMalloc(&dknb, idx_D * 2));
        CHECK_HIP(hipMalloc(&dq_fp8, T * idx_H * idx_D));
        CHECK_HIP(hipMalloc(&dw_sc, T * idx_H * 4));
        CHECK_HIP(hipMalloc(&dk_cache, max_seq * ink::kNemoChonkIndexerRowBytes));
        CHECK_HIP(hipMalloc(&dkv_cache, max_seq * ink::kNemoChonkKvRowBytes));
        CHECK_HIP(hipMalloc(&dscores, T * max_seq * 4));
        CHECK_HIP(hipMalloc(&dtopk, T * topk * 4));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dk_p, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv_p, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(diq, hiq.data(), hiq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dik, hik.data(), hik.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(diw, hiw.data(), hiw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dknw, hknw.data(), idx_D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dknb, hknb.data(), idx_D * 2, hipMemcpyHostToDevice));

        ink::launch_nemochonk_indexer_q_quant_scale(diq, diw, dq_fp8, dw_sc, T, idx_H, idx_D, 1.0f / std::sqrt((float)idx_D * idx_H), 1e-10f, 0);
        ink::launch_nemochonk_indexer_k_norm_cache_write(dik, dknw, dknb, dk_cache, T, 0, nullptr, idx_D, 1e-6f, 1e-10f, 0);
        ink::launch_nemochonk_indexer_score_topk(dq_fp8, dw_sc, dk_cache, dscores, dtopk, T, 0, nullptr, idx_H, idx_D, topk, max_seq, 0);
        ink::launch_nemochonk_kv_fp8_cache_write(dk_p, dv_p, dkv_cache, T, 0, nullptr, HD, 0.0f, 0);
        ink::launch_nemochonk_sparse_mqa_attn(dq, dkv_cache, dtopk, dout, T, H, HD, topk, 1.0f / std::sqrt((float)HD), 0);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> got_bf(T * H * HD);
        CHECK_HIP(hipMemcpy(got_bf.data(), dout, got_bf.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> got(T * H * HD), ref(T * H * HD);
        float scale = 1.0f / std::sqrt((float)HD);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                std::vector<float> scs(t + 1);
                float mx = -1e30f;
                for (int j = 0; j <= t; ++j) {
                    float dot = 0.0f;
                    for (int c = 0; c < HD; ++c) dot += h_bf2f(hq[(t * H + h) * HD + c]) * h_bf2f(hk[j * HD + c]);
                    scs[j] = dot * scale;
                    if (scs[j] > mx) mx = scs[j];
                }
                float sum = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    scs[j] = std::exp(scs[j] - mx);
                    sum += scs[j];
                }
                for (int c = 0; c < HD; ++c) {
                    float acc = 0.0f;
                    for (int j = 0; j <= t; ++j) acc += (scs[j] / sum) * h_bf2f(hv[j * HD + c]);
                    int idx = (t * H + h) * HD + c;
                    got[idx] = h_bf2f(got_bf[idx]);
                    ref[idx] = acc;
                }
            }
        }
        check_close("nemochonk_dsa_indexer_and_sparse_mqa", got, ref, 4e-2f, 3e-2f);
        CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dk_p)); CHECK_HIP(hipFree(dv_p)); CHECK_HIP(hipFree(dout));
        CHECK_HIP(hipFree(diq)); CHECK_HIP(hipFree(dik)); CHECK_HIP(hipFree(diw));
        CHECK_HIP(hipFree(dknw)); CHECK_HIP(hipFree(dknb)); CHECK_HIP(hipFree(dq_fp8));
        CHECK_HIP(hipFree(dw_sc)); CHECK_HIP(hipFree(dk_cache)); CHECK_HIP(hipFree(dkv_cache));
        CHECK_HIP(hipFree(dscores)); CHECK_HIP(hipFree(dtopk));
    }

    {
        const int T = 3, V = 4096;
        std::vector<float> hl(T * V);
        for (auto& v : hl) v = dist(rng);
        hl[0 * V + 1234] = 9.5f;
        hl[1 * V + 7] = 8.2f;
        hl[2 * V + 4095] = 7.7f;
        float* dl;
        int32_t *d1, *db;
        CHECK_HIP(hipMalloc(&dl, T * V * 4));
        CHECK_HIP(hipMalloc(&d1, 4));
        CHECK_HIP(hipMalloc(&db, T * 4));
        CHECK_HIP(hipMemcpy(dl, hl.data(), T * V * 4, hipMemcpyHostToDevice));
        ink::launch_nemochonk_argmax_f32(dl, d1, V, 0);
        ink::launch_nemochonk_argmax_f32_batch(dl, db, T, V, 0);
        CHECK_HIP(hipDeviceSynchronize());
        int32_t g1 = -1;
        std::vector<int32_t> gb(T, -1);
        CHECK_HIP(hipMemcpy(&g1, d1, 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(gb.data(), db, T * 4, hipMemcpyDeviceToHost));
        check_true("nemochonk_argmax_single_and_batch", g1 == 1234 && gb[0] == 1234 && gb[1] == 7 && gb[2] == 4095);
        CHECK_HIP(hipFree(dl)); CHECK_HIP(hipFree(d1)); CHECK_HIP(hipFree(db));
    }
}

static float host_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t ab = b & 0x7Fu;
    if (ab == 0x7Fu) return 0.0f;
    float s = (b & 0x80u) ? -1.0f : 1.0f;
    if (ab < 8u) return s * static_cast<float>(ab) * 0.001953125f;
    int exp = static_cast<int>(ab >> 3) - 7;
    float mant = 1.0f + static_cast<float>(ab & 7u) * 0.125f;
    return s * std::ldexp(mant, exp);
}

static void test_qwen4_fp8_moe_kernels_parity() {
    auto run_case = [](const char* label, int T, int E, int D, int inter, int sh_inter, int K,
                       bool test_shared, bool test_prefill) {
        std::mt19937 rng(4242 + T * 31 + D * 7 + inter);
        std::uniform_real_distribution<float> u_x(-0.6f, 0.6f);
        std::uniform_real_distribution<float> u_sc(0.0002f, 0.0008f);
        std::uniform_int_distribution<int> u_byte(0, 255);
        auto rand_fp8 = [&]() -> uint8_t {
            uint8_t b = static_cast<uint8_t>(u_byte(rng));
            if ((b & 0x7Fu) == 0x7Fu) b = 0x7Eu;
            return b;
        };

        const int nb_d = (D + 127) / 128;
        const int nb_i = (inter + 127) / 128;
        std::vector<__hip_bfloat16> h_x((size_t)T * D);
        for (auto& v : h_x) v = __float2bfloat16(u_x(rng));

        std::vector<int32_t> h_topk((size_t)T * K);
        std::vector<float> h_tw((size_t)T * K);
        for (int t = 0; t < T; ++t) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                h_topk[t * K + k] = (t * 3 + k * 2) % E;
                float w = 0.1f + 0.05f * static_cast<float>((t + k) % 5);
                h_tw[t * K + k] = w;
                sum += w;
            }
            for (int k = 0; k < K; ++k) h_tw[t * K + k] /= sum;
        }

        std::vector<uint8_t> h_wg((size_t)E * inter * D), h_wu((size_t)E * inter * D), h_wd((size_t)E * D * inter);
        for (auto& b : h_wg) b = rand_fp8();
        for (auto& b : h_wu) b = rand_fp8();
        for (auto& b : h_wd) b = rand_fp8();
        std::vector<float> h_wgs((size_t)E * nb_i * nb_d), h_wus((size_t)E * nb_i * nb_d), h_wds((size_t)E * nb_d * nb_i);
        for (auto& s : h_wgs) s = u_sc(rng);
        for (auto& s : h_wus) s = u_sc(rng);
        for (auto& s : h_wds) s = u_sc(rng);

        std::vector<float> ref_out((size_t)T * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                int e = h_topk[t * K + k];
                float rw = h_tw[t * K + k];
                std::vector<float> act(inter, 0.0f);
                for (int r = 0; r < inter; ++r) {
                    double ag = 0.0, au = 0.0;
                    int rb = r / 128;
                    for (int c = 0; c < D; ++c) {
                        int cb = c / 128;
                        double xv = static_cast<double>(__bfloat162float(h_x[(size_t)t * D + c]));
                        double sg = h_wgs[((size_t)e * nb_i + rb) * nb_d + cb];
                        double su = h_wus[((size_t)e * nb_i + rb) * nb_d + cb];
                        ag += xv * host_fp8_e4m3_to_f32(h_wg[((size_t)e * inter + r) * D + c]) * sg;
                        au += xv * host_fp8_e4m3_to_f32(h_wu[((size_t)e * inter + r) * D + c]) * su;
                    }
                    float g = static_cast<float>(ag);
                    float u = static_cast<float>(au);
                    float silu_g = g / (1.0f + std::exp(-g));
                    act[r] = __bfloat162float(__float2bfloat16(silu_g * u));
                }
                for (int d = 0; d < D; ++d) {
                    double ad = 0.0;
                    int db = d / 128;
                    for (int r = 0; r < inter; ++r) {
                        int rb = r / 128;
                        double sd = h_wds[((size_t)e * nb_d + db) * nb_i + rb];
                        ad += static_cast<double>(act[r]) * host_fp8_e4m3_to_f32(h_wd[((size_t)e * D + d) * inter + r]) * sd;
                    }
                    ref_out[(size_t)t * D + d] += rw * static_cast<float>(ad);
                }
            }
        }

        __hip_bfloat16 *d_x = nullptr, *d_act = nullptr, *d_out = nullptr;
        int32_t* d_topk = nullptr;
        float* d_tw = nullptr;
        uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
        float *d_wgs = nullptr, *d_wus = nullptr, *d_wds = nullptr;
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_topk, h_topk.size() * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_tw, h_tw.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_wg, h_wg.size()));
        CHECK_HIP(hipMalloc(&d_wu, h_wu.size()));
        CHECK_HIP(hipMalloc(&d_wd, h_wd.size()));
        CHECK_HIP(hipMalloc(&d_wgs, h_wgs.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_wus, h_wus.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_wds, h_wds.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_act, (size_t)T * K * inter * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_out, (size_t)T * D * sizeof(__hip_bfloat16)));

        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_topk, h_topk.data(), h_topk.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_tw, h_tw.data(), h_tw.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wg, h_wg.data(), h_wg.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wu, h_wu.data(), h_wu.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wd, h_wd.data(), h_wd.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wgs, h_wgs.data(), h_wgs.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wus, h_wus.data(), h_wus.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wds, h_wds.data(), h_wds.size() * sizeof(float), hipMemcpyHostToDevice));

        ink::launch_qwen4_moe_fp8(d_x, d_topk, d_tw, d_wg, d_wgs, d_wu, d_wus, d_wd, d_wds,
                                  d_act, d_out, T, D, inter, K, nullptr, 0, E);
        CHECK_HIP(hipDeviceSynchronize());
        std::vector<__hip_bfloat16> h_out((size_t)T * D);
        CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        std::vector<float> got_out(h_out.size());
        for (size_t i = 0; i < h_out.size(); ++i) got_out[i] = __bfloat162float(h_out[i]);
        check_close((std::string("qwen4_fp8_moe_standalone_") + label).c_str(), got_out, ref_out, 0.02f, 2e-2f);

        if (test_shared) {
            const int hc = 4;
            std::vector<__hip_bfloat16> h_sh_g((size_t)sh_inter * D), h_sh_u((size_t)sh_inter * D),
                h_sh_d((size_t)D * sh_inter), h_sh_gl(D), h_hyper((size_t)T * hc * D), h_inj((size_t)T * hc);
            for (auto& v : h_sh_g) v = __float2bfloat16(u_x(rng) * 0.2f);
            for (auto& v : h_sh_u) v = __float2bfloat16(u_x(rng) * 0.2f);
            for (auto& v : h_sh_d) v = __float2bfloat16(u_x(rng) * 0.2f);
            for (auto& v : h_sh_gl) v = __float2bfloat16(u_x(rng) * 0.2f);
            for (auto& v : h_hyper) v = __float2bfloat16(u_x(rng));
            for (auto& v : h_inj) v = __float2bfloat16(u_x(rng));

            std::vector<float> ref_tot = ref_out;
            std::vector<float> ref_hyper(h_hyper.size());
            for (size_t i = 0; i < h_hyper.size(); ++i) ref_hyper[i] = __bfloat162float(h_hyper[i]);
            for (int t = 0; t < T; ++t) {
                double gl = 0.0;
                for (int c = 0; c < D; ++c) {
                    gl += static_cast<double>(__bfloat162float(h_x[(size_t)t * D + c])) *
                          static_cast<double>(__bfloat162float(h_sh_gl[c]));
                }
                float g = 1.0f / (1.0f + std::exp(-__bfloat162float(__float2bfloat16(static_cast<float>(gl)))));
                std::vector<float> sh_act(sh_inter, 0.0f);
                for (int r = 0; r < sh_inter; ++r) {
                    double ag = 0.0, au = 0.0;
                    for (int c = 0; c < D; ++c) {
                        double xv = static_cast<double>(__bfloat162float(h_x[(size_t)t * D + c]));
                        ag += xv * static_cast<double>(__bfloat162float(h_sh_g[(size_t)r * D + c]));
                        au += xv * static_cast<double>(__bfloat162float(h_sh_u[(size_t)r * D + c]));
                    }
                    float sg = static_cast<float>(ag);
                    sh_act[r] = __bfloat162float(__float2bfloat16((sg / (1.0f + std::exp(-sg))) * static_cast<float>(au)));
                }
                for (int d = 0; d < D; ++d) {
                    double ad = 0.0;
                    for (int r = 0; r < sh_inter; ++r) {
                        ad += static_cast<double>(sh_act[r]) * static_cast<double>(__bfloat162float(h_sh_d[(size_t)d * sh_inter + r]));
                    }
                    float sub = __bfloat162float(__float2bfloat16(ref_tot[(size_t)t * D + d] + g * static_cast<float>(ad)));
                    ref_tot[(size_t)t * D + d] = sub;
                    for (int s = 0; s < hc; ++s) {
                        float w_inj = 2.0f / (1.0f + std::exp(-__bfloat162float(h_inj[(size_t)t * hc + s]) * 0.25f));
                        size_t idx = (size_t)(t * hc + s) * D + d;
                        ref_hyper[idx] = ref_hyper[idx] + w_inj * sub;
                    }
                }
            }

            __hip_bfloat16 *d_sh_g = nullptr, *d_sh_u = nullptr, *d_sh_d = nullptr, *d_sh_gl = nullptr;
            __hip_bfloat16 *d_sh_act = nullptr, *d_sh_gl_out = nullptr, *d_hyper = nullptr, *d_inj = nullptr;
            CHECK_HIP(hipMalloc(&d_sh_g, h_sh_g.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_sh_u, h_sh_u.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_sh_d, h_sh_d.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_sh_gl, h_sh_gl.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_sh_act, (size_t)T * sh_inter * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_sh_gl_out, (size_t)T * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_hyper, h_hyper.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_inj, h_inj.size() * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMemcpy(d_sh_g, h_sh_g.data(), h_sh_g.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_sh_u, h_sh_u.data(), h_sh_u.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_sh_d, h_sh_d.data(), h_sh_d.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_sh_gl, h_sh_gl.data(), h_sh_gl.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_hyper, h_hyper.data(), h_hyper.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

            ink::launch_qwen4_moe_shared_fp8(
                d_x, d_topk, d_tw, d_wg, d_wgs, d_wu, d_wus, d_wd, d_wds,
                d_sh_g, d_sh_u, d_sh_d, d_sh_gl, d_act, d_sh_act, d_sh_gl_out,
                d_out, d_hyper, d_inj, hc, T, D, inter, sh_inter, K, nullptr, 0, E);
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            std::vector<__hip_bfloat16> h_hyper_out(h_hyper.size());
            CHECK_HIP(hipMemcpy(h_hyper_out.data(), d_hyper, h_hyper_out.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));

            std::vector<float> got_sh(h_out.size()), got_hy(h_hyper_out.size());
            for (size_t i = 0; i < h_out.size(); ++i) got_sh[i] = __bfloat162float(h_out[i]);
            for (size_t i = 0; i < h_hyper_out.size(); ++i) got_hy[i] = __bfloat162float(h_hyper_out[i]);
            check_close((std::string("qwen4_fp8_moe_shared_out_") + label).c_str(), got_sh, ref_tot, 0.02f, 2e-2f);
            check_close((std::string("qwen4_fp8_moe_shared_hc_") + label).c_str(), got_hy, ref_hyper, 0.03f, 2e-2f);

            CHECK_HIP(hipFree(d_sh_g)); CHECK_HIP(hipFree(d_sh_u)); CHECK_HIP(hipFree(d_sh_d)); CHECK_HIP(hipFree(d_sh_gl));
            CHECK_HIP(hipFree(d_sh_act)); CHECK_HIP(hipFree(d_sh_gl_out)); CHECK_HIP(hipFree(d_hyper)); CHECK_HIP(hipFree(d_inj));
        }

        if (test_prefill) {
            const int TK = T * K;
            int32_t *d_cnt = nullptr, *d_off = nullptr, *d_cur = nullptr, *d_stk = nullptr, *d_t2s = nullptr, *d_tbuf = nullptr;
            __hip_bfloat16 *d_xs = nullptr, *d_ds = nullptr;
            const int max_tiles = (TK + 15) / 16 + E;
            CHECK_HIP(hipMalloc(&d_cnt, (size_t)E * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_off, (size_t)(E + 1) * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_cur, (size_t)E * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_stk, (size_t)TK * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_t2s, (size_t)TK * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_tbuf, (size_t)(1 + 3 * max_tiles) * sizeof(int32_t)));
            CHECK_HIP(hipMalloc(&d_xs, (size_t)TK * D * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_ds, (size_t)TK * D * sizeof(__hip_bfloat16)));

            ink::launch_qwen4_moe_fp8_prefill(
                d_x, d_topk, d_tw, d_wg, d_wgs, d_wu, d_wus, d_wd, d_wds,
                d_cnt, d_off, d_cur, d_stk, d_t2s, d_xs, d_act, d_ds,
                d_out, T, E, D, inter, K, nullptr, 0, E, d_tbuf);
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            std::vector<float> got_pf(h_out.size());
            for (size_t i = 0; i < h_out.size(); ++i) got_pf[i] = __bfloat162float(h_out[i]);
            check_close((std::string("qwen4_fp8_moe_prefill_") + label).c_str(), got_pf, ref_out, 0.02f, 2e-2f);

            CHECK_HIP(hipFree(d_cnt)); CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_cur));
            CHECK_HIP(hipFree(d_stk)); CHECK_HIP(hipFree(d_t2s)); CHECK_HIP(hipFree(d_tbuf));
            CHECK_HIP(hipFree(d_xs)); CHECK_HIP(hipFree(d_ds));
        }

        CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_topk)); CHECK_HIP(hipFree(d_tw));
        CHECK_HIP(hipFree(d_wg)); CHECK_HIP(hipFree(d_wu)); CHECK_HIP(hipFree(d_wd));
        CHECK_HIP(hipFree(d_wgs)); CHECK_HIP(hipFree(d_wus)); CHECK_HIP(hipFree(d_wds));
        CHECK_HIP(hipFree(d_act)); CHECK_HIP(hipFree(d_out));
    };

    run_case("t1_full", 1, 8, 2048, 512, 512, 4, true, false);
    run_case("t1_k8_rpb", 1, 16, 2048, 512, 512, 8, true, false);
    run_case("t4_full", 4, 8, 2048, 512, 512, 4, true, false);
    run_case("t64_packed", 64, 8, 2048, 512, 512, 4, false, true);
    run_case("t36_unaligned", 36, 8, 192, 144, 144, 4, true, true);

    {
        std::mt19937 rng(7777);
        std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
        auto check_gemv = [&](const char* lbl, int N, int K) {
            std::vector<__hip_bfloat16> hx(K), hw((size_t)N * K), hy(N);
            for (auto& v : hx) v = __float2bfloat16(dist(rng));
            for (auto& v : hw) v = __float2bfloat16(dist(rng));
            std::vector<float> ref(N, 0.0f);
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                for (int c = 0; c < K; ++c)
                    s += static_cast<double>(__bfloat162float(hx[c])) * static_cast<double>(__bfloat162float(hw[(size_t)r * K + c]));
                ref[r] = static_cast<float>(s);
            }
            __hip_bfloat16 *dx = nullptr, *dw = nullptr, *dy = nullptr;
            CHECK_HIP(hipMalloc(&dx, (size_t)K * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&dw, (size_t)N * K * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&dy, (size_t)N * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMemcpy(dx, hx.data(), (size_t)K * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dw, hw.data(), (size_t)N * K * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            ink::launch_bf16_gemv(dx, dw, dy, 1, N, K, nullptr);
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(hy.data(), dy, (size_t)N * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            std::vector<float> got(N);
            for (int r = 0; r < N; ++r) got[r] = __bfloat162float(hy[r]);
            check_close(lbl, got, ref, 0.02f, 2e-2f);
            CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dy));
        };
        check_gemv("qwen4_bf16_gemv_rpb_2048x4096", 2048, 4096);
        check_gemv("qwen4_bf16_gemv_rpb_4096x2048", 4096, 2048);

        {
            const int M = 4, N = 1024, K = 2048;
            std::vector<__hip_bfloat16> hx((size_t)M * K), hw((size_t)N * K), hy((size_t)M * N);
            for (auto& v : hx) v = __float2bfloat16(dist(rng));
            for (auto& v : hw) v = __float2bfloat16(dist(rng));
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m)
                for (int r = 0; r < N; ++r) {
                    double s = 0.0;
                    for (int c = 0; c < K; ++c)
                        s += static_cast<double>(__bfloat162float(hx[(size_t)m * K + c])) * static_cast<double>(__bfloat162float(hw[(size_t)r * K + c]));
                    ref[(size_t)m * N + r] = static_cast<float>(s);
                }
            __hip_bfloat16 *dx = nullptr, *dw = nullptr, *dy = nullptr;
            CHECK_HIP(hipMalloc(&dx, hx.size() * 2)); CHECK_HIP(hipMalloc(&dw, hw.size() * 2)); CHECK_HIP(hipMalloc(&dy, hy.size() * 2));
            CHECK_HIP(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(dw, hw.data(), hw.size() * 2, hipMemcpyHostToDevice));
            ink::launch_bf16_gemv(dx, dw, dy, M, N, K, nullptr);
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(hy.data(), dy, hy.size() * 2, hipMemcpyDeviceToHost));
            std::vector<float> got(hy.size());
            for (size_t i = 0; i < hy.size(); ++i) got[i] = __bfloat162float(hy[i]);
            check_close("qwen4_bf16_gemv_mb4_rpb", got, ref, 0.02f, 2e-2f);
            CHECK_HIP(hipFree(dx)); CHECK_HIP(hipFree(dw)); CHECK_HIP(hipFree(dy));
        }

        const int K = 2048, N0 = 1024, N1 = 512, N2 = 32, N3 = 32;
        std::vector<__hip_bfloat16> hx(K), hw0((size_t)N0 * K), hw1((size_t)N1 * K), hw2((size_t)N2 * K), hw3((size_t)N3 * K);
        for (auto& v : hx) v = __float2bfloat16(dist(rng));
        for (auto& v : hw0) v = __float2bfloat16(dist(rng));
        for (auto& v : hw1) v = __float2bfloat16(dist(rng));
        for (auto& v : hw2) v = __float2bfloat16(dist(rng));
        for (auto& v : hw3) v = __float2bfloat16(dist(rng));
        auto cpu_mv = [&](const std::vector<__hip_bfloat16>& w, int N) {
            std::vector<float> out(N, 0.0f);
            for (int r = 0; r < N; ++r) {
                double s = 0.0;
                for (int c = 0; c < K; ++c)
                    s += static_cast<double>(__bfloat162float(hx[c])) * static_cast<double>(__bfloat162float(w[(size_t)r * K + c]));
                out[r] = static_cast<float>(s);
            }
            return out;
        };
        auto ref0 = cpu_mv(hw0, N0), ref1 = cpu_mv(hw1, N1), ref2 = cpu_mv(hw2, N2), ref3 = cpu_mv(hw3, N3);
        __hip_bfloat16 *dx = nullptr, *dw0 = nullptr, *dw1 = nullptr, *dw2 = nullptr, *dw3 = nullptr;
        __hip_bfloat16 *dy0 = nullptr, *dy1 = nullptr, *dy2 = nullptr, *dy3 = nullptr;
        CHECK_HIP(hipMalloc(&dx, K * 2));
        CHECK_HIP(hipMalloc(&dw0, (size_t)N0 * K * 2)); CHECK_HIP(hipMalloc(&dw1, (size_t)N1 * K * 2));
        CHECK_HIP(hipMalloc(&dw2, (size_t)N2 * K * 2)); CHECK_HIP(hipMalloc(&dw3, (size_t)N3 * K * 2));
        CHECK_HIP(hipMalloc(&dy0, N0 * 2)); CHECK_HIP(hipMalloc(&dy1, N1 * 2));
        CHECK_HIP(hipMalloc(&dy2, N2 * 2)); CHECK_HIP(hipMalloc(&dy3, N3 * 2));
        CHECK_HIP(hipMemcpy(dx, hx.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw0, hw0.data(), (size_t)N0 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw1, hw1.data(), (size_t)N1 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw2, hw2.data(), (size_t)N2 * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dw3, hw3.data(), (size_t)N3 * K * 2, hipMemcpyHostToDevice));
        ink::launch_qwen4_bf16_gemv_4way(dx, dw0, N0, dy0, dw1, N1, dy1, dw2, N2, dy2, dw3, N3, dy3, 1, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        auto verify_y = [&](const char* lbl, __hip_bfloat16* dy, const std::vector<float>& ref) {
            std::vector<__hip_bfloat16> hy(ref.size());
            CHECK_HIP(hipMemcpy(hy.data(), dy, ref.size() * 2, hipMemcpyDeviceToHost));
            std::vector<float> got(ref.size());
            for (size_t i = 0; i < ref.size(); ++i) got[i] = __bfloat162float(hy[i]);
            check_close(lbl, got, ref, 0.02f, 2e-2f);
        };
        verify_y("qwen4_bf16_gemv_4way_rpb_y0", dy0, ref0);
        verify_y("qwen4_bf16_gemv_4way_rpb_y1", dy1, ref1);
        verify_y("qwen4_bf16_gemv_4way_rpb_y2", dy2, ref2);
        verify_y("qwen4_bf16_gemv_4way_rpb_y3", dy3, ref3);
        CHECK_HIP(hipFree(dx));
        CHECK_HIP(hipFree(dw0)); CHECK_HIP(hipFree(dw1)); CHECK_HIP(hipFree(dw2)); CHECK_HIP(hipFree(dw3));
        CHECK_HIP(hipFree(dy0)); CHECK_HIP(hipFree(dy1)); CHECK_HIP(hipFree(dy2)); CHECK_HIP(hipFree(dy3));
    }
}

static void test_nemochonk_rocm_exl3_parity() {
    auto clamped_relu2 = [](float x, float s) -> float {
        return ink::nemochonk_clamped_relu2(x, s);
    };
    uint32_t rng = 0x77119933u;
    auto next_u32 = [&]() { rng = rng * 1664525u + 1013904223u; return rng; };
    auto next_f = [&]() { return (float(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f; };

    const uint32_t bx2_list[] = {3u, 5u, 7u, 9u, 11u, 13u, 14u, 15u};
    for (uint32_t bx2 : bx2_list) {
        const uint32_t M = 2u, N = 256u, K = 256u;
        const size_t t_words = (size_t)(K / 16u) * (N / 16u) * (size_t)(bx2 * 4u);
        std::vector<uint32_t> h_t(t_words);
        for (auto& w : h_t) w = next_u32();
        std::vector<uint16_t> h_suh(K), h_svh(N), h_x_bf16(M * K);
        std::vector<float> h_x_f32(M * K), h_ref(M * N);
        for (uint32_t i = 0; i < K; ++i) h_suh[i] = ink::exl3_f32_to_f16_bits(next_f());
        for (uint32_t i = 0; i < N; ++i) h_svh[i] = ink::exl3_f32_to_f16_bits(next_f());
        for (uint32_t i = 0; i < M * K; ++i) {
            h_x_bf16[i] = ink::nemochonk_f32_to_bf16_bits(next_f());
            uint32_t u = (uint32_t)h_x_bf16[i] << 16;
            std::memcpy(&h_x_f32[i], &u, 4);
        }
        ink::exl3_gemv_cpu(h_x_f32.data(), h_t.data(), h_suh.data(), h_svh.data(), h_ref.data(), M, N, K, (int)bx2);

        uint16_t *d_x = nullptr, *d_suh = nullptr, *d_svh = nullptr, *d_xh = nullptr;
        uint8_t* d_t = nullptr;
        float* d_y = nullptr;
        CHECK_HIP(hipMalloc(&d_x, M * K * 2));
        CHECK_HIP(hipMalloc(&d_suh, K * 2));
        CHECK_HIP(hipMalloc(&d_svh, N * 2));
        CHECK_HIP(hipMalloc(&d_xh, M * K * 2));
        CHECK_HIP(hipMalloc(&d_t, h_t.size() * 4));
        CHECK_HIP(hipMalloc(&d_y, M * N * 4));
        CHECK_HIP(hipMemcpy(d_x, h_x_bf16.data(), M * K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_suh, h_suh.data(), K * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_svh, h_svh.data(), N * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_t, h_t.data(), h_t.size() * 4, hipMemcpyHostToDevice));

        ink::rocm_exl3::launch_hadamard128_pre_bf16_to_f16(d_x, d_suh, d_xh, M, K, 0);
        ink::rocm_exl3::launch_exl3_gemv_from_xh_f16(d_xh, d_t, d_svh, d_y, M, N, K, bx2, 0, false, false);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_got(M * N);
        CHECK_HIP(hipMemcpy(h_got.data(), d_y, M * N * 4, hipMemcpyDeviceToHost));
        check_close(("rocm_exl3_bx2_" + std::to_string(bx2)).c_str(), h_got, h_ref, 0.05f, 0.05f);

        CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_suh)); CHECK_HIP(hipFree(d_svh));
        CHECK_HIP(hipFree(d_xh)); CHECK_HIP(hipFree(d_t)); CHECK_HIP(hipFree(d_y));
    }

    for (uint32_t T : {1u, 20u}) {
        const uint32_t top_k = 2u, E = 4u, D_lat = 128u, I = 256u;
        const uint32_t w1_bx2 = 6u, w2_bx2 = 7u;
        const uint32_t w1_stride_b = (uint32_t)ink::exl3_trellis_bytes(D_lat, I, w1_bx2);
        const uint32_t w2_stride_b = (uint32_t)ink::exl3_trellis_bytes(I, D_lat, w2_bx2);
        std::vector<uint32_t> h_w1_t(E * (w1_stride_b / 4u)), h_w2_t(E * (w2_stride_b / 4u));
        for (auto& w : h_w1_t) w = next_u32();
        for (auto& w : h_w2_t) w = next_u32();
        std::vector<uint16_t> h_w1_suh(E * D_lat), h_w1_svh(E * I), h_w2_suh(E * I), h_w2_svh(E * D_lat);
        for (auto& v : h_w1_suh) v = ink::exl3_f32_to_f16_bits(next_f());
        for (auto& v : h_w1_svh) v = ink::exl3_f32_to_f16_bits(next_f());
        for (auto& v : h_w2_suh) v = ink::exl3_f32_to_f16_bits(next_f());
        for (auto& v : h_w2_svh) v = ink::exl3_f32_to_f16_bits(next_f());
        std::vector<uint16_t> h_in_bf16(T * D_lat);
        std::vector<float> h_in_f32(T * D_lat);
        for (uint32_t i = 0; i < T * D_lat; ++i) {
            h_in_bf16[i] = ink::nemochonk_f32_to_bf16_bits(next_f());
            uint32_t u = (uint32_t)h_in_bf16[i] << 16;
            std::memcpy(&h_in_f32[i], &u, 4);
        }
        std::vector<int32_t> h_ids(T * top_k);
        std::vector<float> h_wts(T * top_k);
        for (uint32_t t = 0; t < T; ++t) {
            h_ids[t * top_k + 0] = (int32_t)((t * 2u) % E);
            h_ids[t * top_k + 1] = (int32_t)((t * 2u + 1u) % E);
            h_wts[t * top_k + 0] = 0.65f;
            h_wts[t * top_k + 1] = 0.35f;
        }
        std::vector<float> h_ref_out(T * D_lat, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                int e = h_ids[t * top_k + k];
                float w = h_wts[t * top_k + k];
                std::vector<float> inter(I), down(D_lat);
                ink::exl3_gemv_cpu(h_in_f32.data() + t * D_lat,
                                   h_w1_t.data() + (size_t)e * (w1_stride_b / 4u),
                                   h_w1_suh.data() + (size_t)e * D_lat,
                                   h_w1_svh.data() + (size_t)e * I,
                                   inter.data(), 1u, I, D_lat, (int)w1_bx2);
                for (float& v : inter) v = clamped_relu2(v, 16.0f);
                ink::exl3_gemv_cpu(inter.data(),
                                   h_w2_t.data() + (size_t)e * (w2_stride_b / 4u),
                                   h_w2_suh.data() + (size_t)e * I,
                                   h_w2_svh.data() + (size_t)e * D_lat,
                                   down.data(), 1u, D_lat, I, (int)w2_bx2);
                for (uint32_t d = 0; d < D_lat; ++d) h_ref_out[t * D_lat + d] += w * down[d];
            }
        }

        uint16_t *d_in = nullptr, *d_w1_suh = nullptr, *d_w1_svh = nullptr, *d_w2_suh = nullptr, *d_w2_svh = nullptr;
        uint8_t *d_w1_t = nullptr, *d_w2_t = nullptr;
        int32_t* d_ids = nullptr;
        float *d_wts = nullptr, *d_xh = nullptr, *d_inter = nullptr, *d_out = nullptr;
        CHECK_HIP(hipMalloc(&d_in, T * D_lat * 2));
        CHECK_HIP(hipMalloc(&d_w1_t, h_w1_t.size() * 4));
        CHECK_HIP(hipMalloc(&d_w1_suh, h_w1_suh.size() * 2));
        CHECK_HIP(hipMalloc(&d_w1_svh, h_w1_svh.size() * 2));
        CHECK_HIP(hipMalloc(&d_w2_t, h_w2_t.size() * 4));
        CHECK_HIP(hipMalloc(&d_w2_suh, h_w2_suh.size() * 2));
        CHECK_HIP(hipMalloc(&d_w2_svh, h_w2_svh.size() * 2));
        CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * 4));
        CHECK_HIP(hipMalloc(&d_wts, h_wts.size() * 4));
        CHECK_HIP(hipMalloc(&d_xh, T * top_k * std::max(D_lat, I) * 4));
        CHECK_HIP(hipMalloc(&d_inter, T * top_k * I * 4));
        CHECK_HIP(hipMalloc(&d_out, T * D_lat * 4));
        CHECK_HIP(hipMemcpy(d_in, h_in_bf16.data(), T * D_lat * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w1_t, h_w1_t.data(), h_w1_t.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w1_suh, h_w1_suh.data(), h_w1_suh.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w1_svh, h_w1_svh.data(), h_w1_svh.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2_t, h_w2_t.data(), h_w2_t.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2_suh, h_w2_suh.data(), h_w2_suh.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2_svh, h_w2_svh.data(), h_w2_svh.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, hipMemcpyHostToDevice));

        ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            d_in, d_w1_t, d_w1_suh, d_w1_svh, w1_bx2, w1_stride_b,
            d_ids, d_xh, d_inter, T, top_k, I, D_lat, 0u, E, 16.0f, 0, false);
        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter, d_w2_t, d_w2_suh, d_w2_svh, w2_bx2, w2_stride_b,
            d_ids, d_wts, d_xh, d_out, T, top_k, D_lat, I, 0u, E, 0, false, true);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_got(T * D_lat);
        CHECK_HIP(hipMemcpy(h_got.data(), d_out, T * D_lat * 4, hipMemcpyDeviceToHost));
        check_close((T == 1u) ? "rocm_nemochonk_exl3_moe_decode" : "rocm_nemochonk_exl3_moe_prefill", h_got, h_ref_out, 0.05f, 0.05f);

        CHECK_HIP(hipFree(d_in)); CHECK_HIP(hipFree(d_w1_t)); CHECK_HIP(hipFree(d_w1_suh)); CHECK_HIP(hipFree(d_w1_svh));
        CHECK_HIP(hipFree(d_w2_t)); CHECK_HIP(hipFree(d_w2_suh)); CHECK_HIP(hipFree(d_w2_svh));
        CHECK_HIP(hipFree(d_ids)); CHECK_HIP(hipFree(d_wts)); CHECK_HIP(hipFree(d_xh));
        CHECK_HIP(hipFree(d_inter)); CHECK_HIP(hipFree(d_out));
    }
}

static void test_rocm_exl3_high_throughput_batched_and_grouped_moe() {
    uint64_t rng = 0x517cc1b727220a95ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    auto next_f = [&]() -> float {
        return ((float)(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.45f;
    };

    const uint32_t test_rates[] = {2u, 3u, 5u, 6u, 8u, 10u, 12u, 14u, 16u};
    const uint32_t test_ms[] = {1u, 4u, 8u};
    for (uint32_t bx2 : test_rates) {
        const uint32_t K = 512u;
        const uint32_t N = 256u;
        const size_t t_bytes = ink::exl3_trellis_bytes(K, N, bx2);
        std::vector<uint32_t> h_t(t_bytes / 4u);
        for (auto& v : h_t) v = next_u32();
        std::vector<uint16_t> h_suh(K), h_svh(N);
        for (auto& v : h_suh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);
        for (auto& v : h_svh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);

        uint8_t* d_t = nullptr;
        uint16_t *d_suh = nullptr, *d_svh = nullptr;
        CHECK_HIP(hipMalloc(&d_t, t_bytes));
        CHECK_HIP(hipMalloc(&d_suh, K * 2u));
        CHECK_HIP(hipMalloc(&d_svh, N * 2u));
        CHECK_HIP(hipMemcpy(d_t, h_t.data(), t_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_suh, h_suh.data(), K * 2u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_svh, h_svh.data(), N * 2u, hipMemcpyHostToDevice));

        for (uint32_t M : test_ms) {
            std::vector<uint16_t> h_x_bf16((size_t)M * K);
            std::vector<float> h_x_f32((size_t)M * K);
            for (size_t i = 0; i < h_x_bf16.size(); ++i) {
                uint16_t b = ink::exl3_f32_to_bf16_rn_bits(next_f());
                h_x_bf16[i] = b;
                uint32_t u = (uint32_t)b << 16;
                std::memcpy(&h_x_f32[i], &u, 4);
            }
            std::vector<float> h_ref((size_t)M * N, 0.0f);
            ink::exl3_gemv_cpu(h_x_f32.data(), h_t.data(), h_suh.data(), h_svh.data(), h_ref.data(), M, N, K, (int)bx2);

            uint16_t *d_x = nullptr, *d_xh = nullptr, *d_y_bf16 = nullptr;
            float* d_y = nullptr;
            CHECK_HIP(hipMalloc(&d_x, (size_t)M * K * 2u));
            CHECK_HIP(hipMalloc(&d_xh, (size_t)M * K * 2u));
            CHECK_HIP(hipMalloc(&d_y, (size_t)M * N * 4u));
            CHECK_HIP(hipMalloc(&d_y_bf16, (size_t)M * N * 2u));
            CHECK_HIP(hipMemcpy(d_x, h_x_bf16.data(), (size_t)M * K * 2u, hipMemcpyHostToDevice));

            ink::rocm_exl3::launch_hadamard128_pre_bf16_to_f16(d_x, d_suh, d_xh, M, K, 0);
            ink::rocm_exl3::launch_exl3_gemv_from_xh_f16(d_xh, d_t, d_svh, d_y, M, N, K, bx2, 0, false, false);
            ink::rocm_exl3::launch_exl3_gemv_from_xh_f16_to_bf16(d_xh, d_t, d_svh, d_y_bf16, M, N, K, bx2, 0.0f, 0, false);
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<float> h_got((size_t)M * N);
            std::vector<uint16_t> h_got_bf16((size_t)M * N);
            std::vector<float> h_got_bf16_f32((size_t)M * N);
            CHECK_HIP(hipMemcpy(h_got.data(), d_y, (size_t)M * N * 4u, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(h_got_bf16.data(), d_y_bf16, (size_t)M * N * 2u, hipMemcpyDeviceToHost));
            for (size_t i = 0; i < h_got_bf16.size(); ++i) {
                uint32_t u = (uint32_t)h_got_bf16[i] << 16;
                std::memcpy(&h_got_bf16_f32[i], &u, 4);
            }
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "rocm_exl3_ht_gemv_f32_bx2_%u_M%u", bx2, M);
            check_close(lbl, h_got, h_ref, 0.06f, 0.06f);
            std::snprintf(lbl, sizeof(lbl), "rocm_exl3_ht_gemv_bf16_bx2_%u_M%u", bx2, M);
            check_close(lbl, h_got_bf16_f32, h_ref, 0.08f, 0.08f);

            CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_xh));
            CHECK_HIP(hipFree(d_y)); CHECK_HIP(hipFree(d_y_bf16));
        }

        CHECK_HIP(hipFree(d_t)); CHECK_HIP(hipFree(d_suh)); CHECK_HIP(hipFree(d_svh));
    }

    const uint32_t E = 6u, top_k = 3u, D_lat = 256u, I = 256u;
    const uint8_t h_w1_bx2[6] = {6u, 10u, 12u, 14u, 8u, 16u};
    const uint8_t h_w2_bx2[6] = {10u, 6u, 14u, 12u, 3u, 5u};
    std::vector<uint64_t> h_w1_off(E), h_w2_off(E);
    std::vector<uint8_t> h_w1_blob, h_w2_blob;
    for (uint32_t e = 0; e < E; ++e) {
        h_w1_off[e] = h_w1_blob.size();
        size_t b1 = ink::exl3_trellis_bytes(D_lat, I, h_w1_bx2[e]);
        size_t old1 = h_w1_blob.size();
        h_w1_blob.resize(old1 + b1);
        for (size_t i = 0; i < b1; i += 4u) {
            uint32_t v = next_u32();
            std::memcpy(h_w1_blob.data() + old1 + i, &v, 4u);
        }
        h_w2_off[e] = h_w2_blob.size();
        size_t b2 = ink::exl3_trellis_bytes(I, D_lat, h_w2_bx2[e]);
        size_t old2 = h_w2_blob.size();
        h_w2_blob.resize(old2 + b2);
        for (size_t i = 0; i < b2; i += 4u) {
            uint32_t v = next_u32();
            std::memcpy(h_w2_blob.data() + old2 + i, &v, 4u);
        }
    }
    std::vector<uint16_t> h_w1_suh(E * D_lat), h_w1_svh(E * I), h_w2_suh(E * I), h_w2_svh(E * D_lat);
    for (auto& v : h_w1_suh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);
    for (auto& v : h_w1_svh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);
    for (auto& v : h_w2_suh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);
    for (auto& v : h_w2_svh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);

    uint8_t *d_w1_t = nullptr, *d_w2_t = nullptr, *d_w1_bx = nullptr, *d_w2_bx = nullptr;
    uint64_t *d_w1_o = nullptr, *d_w2_o = nullptr;
    uint16_t *d_w1_su = nullptr, *d_w1_sv = nullptr, *d_w2_su = nullptr, *d_w2_sv = nullptr;
    CHECK_HIP(hipMalloc(&d_w1_t, h_w1_blob.size()));
    CHECK_HIP(hipMalloc(&d_w2_t, h_w2_blob.size()));
    CHECK_HIP(hipMalloc(&d_w1_bx, E)); CHECK_HIP(hipMalloc(&d_w2_bx, E));
    CHECK_HIP(hipMalloc(&d_w1_o, E * 8u)); CHECK_HIP(hipMalloc(&d_w2_o, E * 8u));
    CHECK_HIP(hipMalloc(&d_w1_su, h_w1_suh.size() * 2u)); CHECK_HIP(hipMalloc(&d_w1_sv, h_w1_svh.size() * 2u));
    CHECK_HIP(hipMalloc(&d_w2_su, h_w2_suh.size() * 2u)); CHECK_HIP(hipMalloc(&d_w2_sv, h_w2_svh.size() * 2u));
    CHECK_HIP(hipMemcpy(d_w1_t, h_w1_blob.data(), h_w1_blob.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_t, h_w2_blob.data(), h_w2_blob.size(), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_bx, h_w1_bx2, E, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_bx, h_w2_bx2, E, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_o, h_w1_off.data(), E * 8u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_o, h_w2_off.data(), E * 8u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_su, h_w1_suh.data(), h_w1_suh.size() * 2u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_sv, h_w1_svh.data(), h_w1_svh.size() * 2u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_su, h_w2_suh.data(), h_w2_suh.size() * 2u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_sv, h_w2_svh.data(), h_w2_svh.size() * 2u, hipMemcpyHostToDevice));

    for (uint32_t T : {1u, 4u, 8u}) {
        std::vector<uint16_t> h_in(T * D_lat);
        std::vector<float> h_in_f32(T * D_lat);
        for (size_t i = 0; i < h_in.size(); ++i) {
            uint16_t b = ink::exl3_f32_to_bf16_rn_bits(next_f() * 0.5f);
            h_in[i] = b;
            uint32_t u = (uint32_t)b << 16;
            std::memcpy(&h_in_f32[i], &u, 4);
        }
        std::vector<int32_t> h_ids(T * top_k);
        std::vector<float> h_wts(T * top_k);
        for (uint32_t t = 0; t < T; ++t) {
            h_ids[t * top_k + 0u] = 0;
            h_ids[t * top_k + 1u] = (int32_t)((t % 2u) + 1u);
            h_ids[t * top_k + 2u] = (int32_t)((t % 3u) + 3u);
            h_wts[t * top_k + 0u] = 0.5f;
            h_wts[t * top_k + 1u] = 0.3f;
            h_wts[t * top_k + 2u] = 0.2f;
        }
        std::vector<float> h_ref(T * D_lat, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                uint32_t e = (uint32_t)h_ids[t * top_k + k];
                std::vector<float> inter(I, 0.0f), y_e(D_lat, 0.0f);
                ink::exl3_gemv_cpu(
                    h_in_f32.data() + t * D_lat,
                    reinterpret_cast<const uint32_t*>(h_w1_blob.data() + h_w1_off[e]),
                    h_w1_suh.data() + e * D_lat, h_w1_svh.data() + e * I,
                    inter.data(), 1u, I, D_lat, (int)h_w1_bx2[e]);
                for (uint32_t i = 0; i < I; ++i) {
                    if (inter[i] <= 0.0f) {
                        inter[i] = 0.0f;
                    } else {
                        float c = 16.0f * std::tanh(std::min(inter[i] / 16.0f, 20.0f));
                        uint16_t cb_bits = ink::exl3_f32_to_bf16_rn_bits(c);
                        uint32_t u = (uint32_t)cb_bits << 16;
                        float cb = 0.0f;
                        std::memcpy(&cb, &u, 4);
                        inter[i] = cb * cb;
                    }
                }
                ink::exl3_gemv_cpu(
                    inter.data(),
                    reinterpret_cast<const uint32_t*>(h_w2_blob.data() + h_w2_off[e]),
                    h_w2_suh.data() + e * I, h_w2_svh.data() + e * D_lat,
                    y_e.data(), 1u, D_lat, I, (int)h_w2_bx2[e]);
                for (uint32_t d = 0; d < D_lat; ++d) h_ref[t * D_lat + d] += h_wts[t * top_k + k] * y_e[d];
            }
        }
        uint16_t* d_in = nullptr;
        int32_t* d_ids = nullptr;
        float *d_wts = nullptr, *d_inter = nullptr, *d_out = nullptr, *d_out_t1 = nullptr;
        CHECK_HIP(hipMalloc(&d_in, T * D_lat * 2u));
        CHECK_HIP(hipMalloc(&d_ids, T * top_k * 4u));
        CHECK_HIP(hipMalloc(&d_wts, T * top_k * 4u));
        CHECK_HIP(hipMalloc(&d_inter, T * top_k * I * 4u));
        CHECK_HIP(hipMalloc(&d_out, T * D_lat * 4u));
        CHECK_HIP(hipMalloc(&d_out_t1, T * D_lat * 4u));
        CHECK_HIP(hipMemcpy(d_in, h_in.data(), T * D_lat * 2u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), T * top_k * 4u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wts, h_wts.data(), T * top_k * 4u, hipMemcpyHostToDevice));

        ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            d_in, d_w1_t, d_w1_su, d_w1_sv, 0u, 0u,
            d_ids, nullptr, d_inter, T, top_k, I, D_lat, 0u, E, 16.0f, 0, false,
            d_w1_bx, d_w1_o, h_w1_bx2, h_w1_off.data());
        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter, d_w2_t, d_w2_su, d_w2_sv, 0u, 0u,
            d_ids, d_wts, nullptr, d_out, T, top_k, D_lat, I, 0u, E, 0, false, true,
            d_w2_bx, d_w2_o, h_w2_bx2, h_w2_off.data());
        if (T > 1u) {
            for (uint32_t t = 0; t < T; ++t) {
                ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
                    d_in + (size_t)t * D_lat, d_w1_t, d_w1_su, d_w1_sv, 0u, 0u,
                    d_ids + (size_t)t * top_k, nullptr, d_inter, 1u, top_k, I, D_lat, 0u, E, 16.0f, 0, false,
                    d_w1_bx, d_w1_o, h_w1_bx2, h_w1_off.data());
                ink::rocm_exl3::launch_exl3_moe_down_accum(
                    d_inter, d_w2_t, d_w2_su, d_w2_sv, 0u, 0u,
                    d_ids + (size_t)t * top_k, d_wts + (size_t)t * top_k, nullptr, d_out_t1 + (size_t)t * D_lat,
                    1u, top_k, D_lat, I, 0u, E, 0, false, true,
                    d_w2_bx, d_w2_o, h_w2_bx2, h_w2_off.data());
            }
        }
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_got(T * D_lat);
        CHECK_HIP(hipMemcpy(h_got.data(), d_out, T * D_lat * 4u, hipMemcpyDeviceToHost));
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "rocm_exl3_grouped_mixed_moe_T%u", T);
        check_close(lbl, h_got, h_ref, 0.15f, 5e-2f);
        if (T > 1u) {
            std::vector<float> h_got_t1(T * D_lat);
            CHECK_HIP(hipMemcpy(h_got_t1.data(), d_out_t1, T * D_lat * 4u, hipMemcpyDeviceToHost));
            std::snprintf(lbl, sizeof(lbl), "rocm_exl3_grouped_vs_t1_mixed_moe_T%u", T);
            check_close(lbl, h_got, h_got_t1, 1e-3f, 1e-3f);
        }

        CHECK_HIP(hipFree(d_in)); CHECK_HIP(hipFree(d_ids)); CHECK_HIP(hipFree(d_wts));
        CHECK_HIP(hipFree(d_inter)); CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_out_t1));
    }

    CHECK_HIP(hipFree(d_w1_t)); CHECK_HIP(hipFree(d_w2_t));
    CHECK_HIP(hipFree(d_w1_bx)); CHECK_HIP(hipFree(d_w2_bx));
    CHECK_HIP(hipFree(d_w1_o)); CHECK_HIP(hipFree(d_w2_o));
    CHECK_HIP(hipFree(d_w1_su)); CHECK_HIP(hipFree(d_w1_sv));
    CHECK_HIP(hipFree(d_w2_su)); CHECK_HIP(hipFree(d_w2_sv));
}

static void test_rocm_exl3_moe_prefill_wmma_parity() {
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_u32 = [&]() -> uint32_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return (uint32_t)((rng * 0x2545F4914F6CDD1DULL) >> 32);
    };
    auto next_f = [&]() -> float {
        return ((float)(next_u32() & 0xFFFFu) / 32768.0f - 1.0f) * 0.4f;
    };

    const uint32_t T = 64u, E = 8u, top_k = 4u, D_lat = 256u, I = 512u;
    const uint32_t slots = T * top_k;
    const float clamp_scale = 16.0f;

    auto clamped_relu2_cpu = [&](float x) -> float {
        if (x <= 0.0f) return 0.0f;
        float c = clamp_scale * std::tanh(std::min(x / clamp_scale, 20.0f));
        uint16_t cb_bits = ink::exl3_f32_to_bf16_rn_bits(c);
        uint32_t u = (uint32_t)cb_bits << 16;
        float cb = 0.0f;
        std::memcpy(&cb, &u, 4);
        return cb * cb;
    };

    std::vector<uint16_t> h_in(T * D_lat);
    std::vector<float> h_in_f32(T * D_lat);
    for (size_t i = 0; i < h_in.size(); ++i) {
        uint16_t b = ink::exl3_f32_to_bf16_rn_bits(next_f() * 0.5f);
        h_in[i] = b;
        uint32_t u = (uint32_t)b << 16;
        std::memcpy(&h_in_f32[i], &u, 4);
    }

    std::vector<int32_t> h_ids(slots, -1);
    std::vector<float> h_wts(slots, 0.0f);
    for (uint32_t t = 0; t < T; ++t) {
        h_ids[t * top_k + 0u] = 0;
        h_ids[t * top_k + 1u] = (t < 37u) ? 1 : 4;
        h_ids[t * top_k + 2u] = (t < 10u) ? 2 : ((t < 50u) ? 5 : -1);
        h_ids[t * top_k + 3u] = (t % 2u == 0u) ? 6 : 7;
        h_wts[t * top_k + 0u] = 0.40f;
        h_wts[t * top_k + 1u] = 0.25f;
        h_wts[t * top_k + 2u] = 0.20f;
        h_wts[t * top_k + 3u] = 0.15f;
    }

    std::vector<uint16_t> h_w1_suh(E * D_lat), h_w1_svh(E * I), h_w2_suh(E * I), h_w2_svh(E * D_lat);
    for (auto& v : h_w1_suh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);
    for (auto& v : h_w1_svh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);
    for (auto& v : h_w2_suh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);
    for (auto& v : h_w2_svh) v = ink::exl3_f32_to_f16_bits(next_f() + 0.8f);

    uint16_t *d_in = nullptr, *d_w1_su = nullptr, *d_w1_sv = nullptr, *d_w2_su = nullptr, *d_w2_sv = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_inter = nullptr, *d_out = nullptr, *d_out_t1 = nullptr;
    CHECK_HIP(hipMalloc(&d_in, T * D_lat * 2u));
    CHECK_HIP(hipMalloc(&d_w1_su, h_w1_suh.size() * 2u));
    CHECK_HIP(hipMalloc(&d_w1_sv, h_w1_svh.size() * 2u));
    CHECK_HIP(hipMalloc(&d_w2_su, h_w2_suh.size() * 2u));
    CHECK_HIP(hipMalloc(&d_w2_sv, h_w2_svh.size() * 2u));
    CHECK_HIP(hipMalloc(&d_ids, slots * 4u));
    CHECK_HIP(hipMalloc(&d_wts, slots * 4u));
    CHECK_HIP(hipMalloc(&d_inter, slots * I * 4u));
    CHECK_HIP(hipMalloc(&d_out, T * D_lat * 4u));
    CHECK_HIP(hipMalloc(&d_out_t1, T * D_lat * 4u));
    CHECK_HIP(hipMemcpy(d_in, h_in.data(), T * D_lat * 2u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_su, h_w1_suh.data(), h_w1_suh.size() * 2u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w1_sv, h_w1_svh.data(), h_w1_svh.size() * 2u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_su, h_w2_suh.data(), h_w2_suh.size() * 2u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_w2_sv, h_w2_svh.data(), h_w2_svh.size() * 2u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), slots * 4u, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_wts, h_wts.data(), slots * 4u, hipMemcpyHostToDevice));

    {
        const uint32_t bx2 = 6u;
        const uint32_t w1_stride = (uint32_t)ink::exl3_trellis_bytes(D_lat, I, bx2);
        const uint32_t w2_stride = (uint32_t)ink::exl3_trellis_bytes(I, D_lat, bx2);
        std::vector<uint32_t> h_w1_t((size_t)E * w1_stride / 4u);
        std::vector<uint32_t> h_w2_t((size_t)E * w2_stride / 4u);
        for (auto& v : h_w1_t) v = next_u32();
        for (auto& v : h_w2_t) v = next_u32();

        std::vector<float> h_ref(T * D_lat, 0.0f);
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                int32_t e = h_ids[t * top_k + k];
                if (e < 0 || e >= (int32_t)E) continue;
                std::vector<float> inter(I, 0.0f), y_e(D_lat, 0.0f);
                ink::exl3_gemv_cpu(
                    h_in_f32.data() + t * D_lat,
                    h_w1_t.data() + (size_t)e * (w1_stride / 4u),
                    h_w1_suh.data() + (size_t)e * D_lat, h_w1_svh.data() + (size_t)e * I,
                    inter.data(), 1u, I, D_lat, (int)bx2);
                for (uint32_t i = 0; i < I; ++i) inter[i] = clamped_relu2_cpu(inter[i]);
                ink::exl3_gemv_cpu(
                    inter.data(),
                    h_w2_t.data() + (size_t)e * (w2_stride / 4u),
                    h_w2_suh.data() + (size_t)e * I, h_w2_svh.data() + (size_t)e * D_lat,
                    y_e.data(), 1u, D_lat, I, (int)bx2);
                for (uint32_t d = 0; d < D_lat; ++d) h_ref[t * D_lat + d] += h_wts[t * top_k + k] * y_e[d];
            }
        }

        uint8_t *d_w1_t = nullptr, *d_w2_t = nullptr;
        CHECK_HIP(hipMalloc(&d_w1_t, h_w1_t.size() * 4u));
        CHECK_HIP(hipMalloc(&d_w2_t, h_w2_t.size() * 4u));
        CHECK_HIP(hipMemcpy(d_w1_t, h_w1_t.data(), h_w1_t.size() * 4u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2_t, h_w2_t.data(), h_w2_t.size() * 4u, hipMemcpyHostToDevice));

        ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            d_in, d_w1_t, d_w1_su, d_w1_sv, bx2, w1_stride,
            d_ids, nullptr, d_inter, T, top_k, I, D_lat, 0u, E, clamp_scale, 0, false);
        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter, d_w2_t, d_w2_su, d_w2_sv, bx2, w2_stride,
            d_ids, d_wts, nullptr, d_out, T, top_k, D_lat, I, 0u, E, 0, false, true);
        for (uint32_t t = 0; t < T; ++t) {
            ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
                d_in + (size_t)t * D_lat, d_w1_t, d_w1_su, d_w1_sv, bx2, w1_stride,
                d_ids + (size_t)t * top_k, nullptr, d_inter, 1u, top_k, I, D_lat, 0u, E, clamp_scale, 0, false);
            ink::rocm_exl3::launch_exl3_moe_down_accum(
                d_inter, d_w2_t, d_w2_su, d_w2_sv, bx2, w2_stride,
                d_ids + (size_t)t * top_k, d_wts + (size_t)t * top_k, nullptr, d_out_t1 + (size_t)t * D_lat,
                1u, top_k, D_lat, I, 0u, E, 0, false, true);
        }
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_got(T * D_lat), h_got_t1(T * D_lat);
        CHECK_HIP(hipMemcpy(h_got.data(), d_out, T * D_lat * 4u, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_got_t1.data(), d_out_t1, T * D_lat * 4u, hipMemcpyDeviceToHost));
        check_close("rocm_exl3_moe_prefill_wmma_uniform_vs_cpu_T64", h_got, h_ref, 0.25f, 5e-2f);
        check_close("rocm_exl3_moe_prefill_wmma_uniform_vs_t1_T64", h_got, h_got_t1, 1e-2f, 1e-2f);

        CHECK_HIP(hipFree(d_w1_t));
        CHECK_HIP(hipFree(d_w2_t));
    }

    {
        const uint8_t h_w1_bx2[8] = {3u, 5u, 6u, 7u, 8u, 10u, 12u, 14u};
        const uint8_t h_w2_bx2[8] = {6u, 7u, 8u, 3u, 10u, 5u, 14u, 12u};
        std::vector<uint64_t> h_w1_off(E), h_w2_off(E);
        std::vector<uint8_t> h_w1_blob, h_w2_blob;
        for (uint32_t e = 0; e < E; ++e) {
            h_w1_off[e] = h_w1_blob.size();
            size_t b1 = ink::exl3_trellis_bytes(D_lat, I, h_w1_bx2[e]);
            size_t o1 = h_w1_blob.size();
            h_w1_blob.resize(o1 + b1);
            for (size_t i = 0; i < b1; i += 4u) {
                uint32_t v = next_u32();
                std::memcpy(h_w1_blob.data() + o1 + i, &v, 4u);
            }
            h_w2_off[e] = h_w2_blob.size();
            size_t b2 = ink::exl3_trellis_bytes(I, D_lat, h_w2_bx2[e]);
            size_t o2 = h_w2_blob.size();
            h_w2_blob.resize(o2 + b2);
            for (size_t i = 0; i < b2; i += 4u) {
                uint32_t v = next_u32();
                std::memcpy(h_w2_blob.data() + o2 + i, &v, 4u);
            }
        }

        std::vector<float> h_init(T * D_lat, 0.25f);
        std::vector<float> h_ref = h_init;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t k = 0; k < top_k; ++k) {
                int32_t e = h_ids[t * top_k + k];
                if (e < 0 || e >= (int32_t)E) continue;
                std::vector<float> inter(I, 0.0f), y_e(D_lat, 0.0f);
                ink::exl3_gemv_cpu(
                    h_in_f32.data() + t * D_lat,
                    reinterpret_cast<const uint32_t*>(h_w1_blob.data() + h_w1_off[(size_t)e]),
                    h_w1_suh.data() + (size_t)e * D_lat, h_w1_svh.data() + (size_t)e * I,
                    inter.data(), 1u, I, D_lat, (int)h_w1_bx2[e]);
                for (uint32_t i = 0; i < I; ++i) inter[i] = clamped_relu2_cpu(inter[i]);
                ink::exl3_gemv_cpu(
                    inter.data(),
                    reinterpret_cast<const uint32_t*>(h_w2_blob.data() + h_w2_off[(size_t)e]),
                    h_w2_suh.data() + (size_t)e * I, h_w2_svh.data() + (size_t)e * D_lat,
                    y_e.data(), 1u, D_lat, I, (int)h_w2_bx2[e]);
                for (uint32_t d = 0; d < D_lat; ++d) h_ref[t * D_lat + d] += h_wts[t * top_k + k] * y_e[d];
            }
        }

        uint8_t *d_w1_t = nullptr, *d_w2_t = nullptr, *d_w1_bx = nullptr, *d_w2_bx = nullptr;
        uint64_t *d_w1_o = nullptr, *d_w2_o = nullptr;
        CHECK_HIP(hipMalloc(&d_w1_t, h_w1_blob.size()));
        CHECK_HIP(hipMalloc(&d_w2_t, h_w2_blob.size()));
        CHECK_HIP(hipMalloc(&d_w1_bx, E)); CHECK_HIP(hipMalloc(&d_w2_bx, E));
        CHECK_HIP(hipMalloc(&d_w1_o, E * 8u)); CHECK_HIP(hipMalloc(&d_w2_o, E * 8u));
        CHECK_HIP(hipMemcpy(d_w1_t, h_w1_blob.data(), h_w1_blob.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2_t, h_w2_blob.data(), h_w2_blob.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w1_bx, h_w1_bx2, E, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2_bx, h_w2_bx2, E, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w1_o, h_w1_off.data(), E * 8u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2_o, h_w2_off.data(), E * 8u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_out, h_init.data(), T * D_lat * 4u, hipMemcpyHostToDevice));

        ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            d_in, d_w1_t, d_w1_su, d_w1_sv, 0u, 0u,
            d_ids, nullptr, d_inter, T, top_k, I, D_lat, 0u, E, clamp_scale, 0, false,
            d_w1_bx, d_w1_o, h_w1_bx2, h_w1_off.data());
        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter, d_w2_t, d_w2_su, d_w2_sv, 0u, 0u,
            d_ids, d_wts, nullptr, d_out, T, top_k, D_lat, I, 0u, E, 0, false, false,
            d_w2_bx, d_w2_o, h_w2_bx2, h_w2_off.data());
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_got(T * D_lat);
        CHECK_HIP(hipMemcpy(h_got.data(), d_out, T * D_lat * 4u, hipMemcpyDeviceToHost));
        check_close("rocm_exl3_moe_prefill_wmma_mixed_accum_vs_cpu_T64", h_got, h_ref, 0.15f, 5e-2f);

        std::vector<int32_t> h_empty_ids(slots, -1);
        CHECK_HIP(hipMemcpy(d_ids, h_empty_ids.data(), slots * 4u, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_out, h_init.data(), T * D_lat * 4u, hipMemcpyHostToDevice));
        ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            d_in, d_w1_t, d_w1_su, d_w1_sv, 0u, 0u,
            d_ids, nullptr, d_inter, T, top_k, I, D_lat, 0u, E, clamp_scale, 0, false,
            d_w1_bx, d_w1_o, h_w1_bx2, h_w1_off.data());
        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter, d_w2_t, d_w2_su, d_w2_sv, 0u, 0u,
            d_ids, d_wts, nullptr, d_out, T, top_k, D_lat, I, 0u, E, 0, false, false,
            d_w2_bx, d_w2_o, h_w2_bx2, h_w2_off.data());
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(h_got.data(), d_out, T * D_lat * 4u, hipMemcpyDeviceToHost));
        check_close("rocm_exl3_moe_prefill_wmma_empty_preserve_T64", h_got, h_init, 1e-6f, 1e-6f);

        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter, d_w2_t, d_w2_su, d_w2_sv, 0u, 0u,
            d_ids, d_wts, nullptr, d_out, T, top_k, D_lat, I, 0u, E, 0, false, true,
            d_w2_bx, d_w2_o, h_w2_bx2, h_w2_off.data());
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(h_got.data(), d_out, T * D_lat * 4u, hipMemcpyDeviceToHost));
        std::vector<float> h_zeros(T * D_lat, 0.0f);
        check_close("rocm_exl3_moe_prefill_wmma_empty_overwrite_T64", h_got, h_zeros, 1e-6f, 1e-6f);

        CHECK_HIP(hipFree(d_w1_t)); CHECK_HIP(hipFree(d_w2_t));
        CHECK_HIP(hipFree(d_w1_bx)); CHECK_HIP(hipFree(d_w2_bx));
        CHECK_HIP(hipFree(d_w1_o)); CHECK_HIP(hipFree(d_w2_o));
    }

    CHECK_HIP(hipFree(d_in));
    CHECK_HIP(hipFree(d_w1_su)); CHECK_HIP(hipFree(d_w1_sv));
    CHECK_HIP(hipFree(d_w2_su)); CHECK_HIP(hipFree(d_w2_sv));
    CHECK_HIP(hipFree(d_ids)); CHECK_HIP(hipFree(d_wts));
    CHECK_HIP(hipFree(d_inter)); CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_out_t1));
}

static void test_nemochonk_rocm_mtp_chain_and_gdp_rollback() {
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
    __hip_bfloat16 *d_verify_h = nullptr, *d_last_h = nullptr;
    CHECK_HIP(hipMalloc(&d_tok_ids, (size_t)T * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_verify_argmax, (size_t)T * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_verify_pos, sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_acc, sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_emitted, sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_next_anchor, sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_next_mtp_pos, (size_t)next_B * sizeof(int32_t)));
    CHECK_HIP(hipMalloc(&d_verify_h, (size_t)(T * D) * sizeof(__hip_bfloat16)));
    CHECK_HIP(hipMalloc(&d_last_h, (size_t)D * sizeof(__hip_bfloat16)));

    std::vector<__hip_bfloat16> h_vh((size_t)(T * D));
    for (int t = 0; t < T; ++t) {
        for (int d = 0; d < D; ++d) {
            h_vh[(size_t)(t * D + d)] = h_f2bf((float)(t + 1) * 10.0f + (float)d * 0.25f);
        }
    }
    CHECK_HIP(hipMemcpy(d_verify_h, h_vh.data(), h_vh.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

    std::vector<__hip_bfloat16*> gdp_q((size_t)num_gdp), gdp_k((size_t)num_gdp), gdp_v((size_t)num_gdp);
    std::vector<__hip_bfloat16*> ckpt_q((size_t)num_gdp), ckpt_k((size_t)num_gdp), ckpt_v((size_t)num_gdp);
    std::vector<float*> gdp_ssm((size_t)num_gdp), ckpt_ssm((size_t)num_gdp);
    for (int g = 0; g < num_gdp; ++g) {
        CHECK_HIP(hipMalloc(&gdp_q[(size_t)g], (size_t)q_elems * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&gdp_k[(size_t)g], (size_t)k_elems * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&gdp_v[(size_t)g], (size_t)v_elems * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&gdp_ssm[(size_t)g], (size_t)ssm_elems * sizeof(float)));
        CHECK_HIP(hipMalloc(&ckpt_q[(size_t)g], (size_t)(T * q_elems) * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&ckpt_k[(size_t)g], (size_t)(T * k_elems) * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&ckpt_v[(size_t)g], (size_t)(T * v_elems) * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&ckpt_ssm[(size_t)g], (size_t)(T * ssm_elems) * sizeof(float)));

        std::vector<__hip_bfloat16> hq((size_t)(T * q_elems)), hk((size_t)(T * k_elems)), hv((size_t)(T * v_elems));
        std::vector<float> hs((size_t)(T * ssm_elems));
        for (int t = 0; t < T; ++t) {
            for (int i = 0; i < q_elems; ++i) hq[(size_t)(t * q_elems + i)] = h_f2bf((float)(g * 100 + t * 10 + i));
            for (int i = 0; i < k_elems; ++i) hk[(size_t)(t * k_elems + i)] = h_f2bf((float)(g * 100 + t * 10 + i) + 0.5f);
            for (int i = 0; i < v_elems; ++i) hv[(size_t)(t * v_elems + i)] = h_f2bf((float)(g * 100 + t * 10 + i) - 0.5f);
            for (int i = 0; i < ssm_elems; ++i) hs[(size_t)(t * ssm_elems + i)] = (float)(g * 1000 + t * 100 + i) * 0.125f;
        }
        CHECK_HIP(hipMemcpy(ckpt_q[(size_t)g], hq.data(), hq.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ckpt_k[(size_t)g], hk.data(), hk.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ckpt_v[(size_t)g], hv.data(), hv.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ckpt_ssm[(size_t)g], hs.data(), hs.size() * sizeof(float), hipMemcpyHostToDevice));
    }

    __hip_bfloat16 **d_gq = nullptr, **d_gk = nullptr, **d_gv = nullptr;
    __hip_bfloat16 **d_cq = nullptr, **d_ck = nullptr, **d_cv = nullptr;
    float **d_gs = nullptr, **d_cs = nullptr;
    CHECK_HIP(hipMalloc(&d_gq, (size_t)num_gdp * sizeof(__hip_bfloat16*)));
    CHECK_HIP(hipMalloc(&d_gk, (size_t)num_gdp * sizeof(__hip_bfloat16*)));
    CHECK_HIP(hipMalloc(&d_gv, (size_t)num_gdp * sizeof(__hip_bfloat16*)));
    CHECK_HIP(hipMalloc(&d_gs, (size_t)num_gdp * sizeof(float*)));
    CHECK_HIP(hipMalloc(&d_cq, (size_t)num_gdp * sizeof(__hip_bfloat16*)));
    CHECK_HIP(hipMalloc(&d_ck, (size_t)num_gdp * sizeof(__hip_bfloat16*)));
    CHECK_HIP(hipMalloc(&d_cv, (size_t)num_gdp * sizeof(__hip_bfloat16*)));
    CHECK_HIP(hipMalloc(&d_cs, (size_t)num_gdp * sizeof(float*)));
    CHECK_HIP(hipMemcpy(d_gq, gdp_q.data(), (size_t)num_gdp * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_gk, gdp_k.data(), (size_t)num_gdp * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_gv, gdp_v.data(), (size_t)num_gdp * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_gs, gdp_ssm.data(), (size_t)num_gdp * sizeof(float*), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_cq, ckpt_q.data(), (size_t)num_gdp * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_ck, ckpt_k.data(), (size_t)num_gdp * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_cv, ckpt_v.data(), (size_t)num_gdp * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_cs, ckpt_ssm.data(), (size_t)num_gdp * sizeof(float*), hipMemcpyHostToDevice));

    hipStream_t st = nullptr;
    CHECK_HIP(hipStreamCreate(&st));
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    CHECK_HIP(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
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
    CHECK_HIP(hipStreamEndCapture(st, &graph));
    CHECK_HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    bool all_ok = true;
    const int32_t h_tok[T] = {10, 20, 30, 40};
    for (int want_acc = 0; want_acc < T; ++want_acc) {
        int32_t h_arg[T] = {20, 30, 40, 50};
        if (want_acc < T - 1) h_arg[want_acc] = 999 + want_acc;
        int32_t start_pos = (want_acc == 0) ? 0 : (100 + want_acc * 7);

        for (int g = 0; g < num_gdp; ++g) {
            std::vector<__hip_bfloat16> zq((size_t)q_elems, h_f2bf(-7.0f));
            std::vector<__hip_bfloat16> zk((size_t)k_elems, h_f2bf(-7.0f));
            std::vector<__hip_bfloat16> zv((size_t)v_elems, h_f2bf(-7.0f));
            std::vector<float> zs((size_t)ssm_elems, -11.0f);
            CHECK_HIP(hipMemcpy(gdp_q[(size_t)g], zq.data(), (size_t)q_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(gdp_k[(size_t)g], zk.data(), (size_t)k_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(gdp_v[(size_t)g], zv.data(), (size_t)v_elems * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(gdp_ssm[(size_t)g], zs.data(), (size_t)ssm_elems * sizeof(float), hipMemcpyHostToDevice));
        }

        CHECK_HIP(hipMemcpyAsync(d_tok_ids, h_tok, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, st));
        CHECK_HIP(hipMemcpyAsync(d_verify_argmax, h_arg, (size_t)T * sizeof(int32_t), hipMemcpyHostToDevice, st));
        CHECK_HIP(hipMemcpyAsync(d_verify_pos, &start_pos, sizeof(int32_t), hipMemcpyHostToDevice, st));
        CHECK_HIP(hipGraphLaunch(exec, st));
        CHECK_HIP(hipStreamSynchronize(st));

        int32_t got_acc = -1, got_em = -1, got_anc = -1;
        int32_t got_pos[next_B] = {};
        std::vector<__hip_bfloat16> got_lh((size_t)D);
        CHECK_HIP(hipMemcpy(&got_acc, d_acc, sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(&got_em, d_emitted, sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(&got_anc, d_next_anchor, sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_pos, d_next_mtp_pos, (size_t)next_B * sizeof(int32_t), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(got_lh.data(), d_last_h, (size_t)D * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));

        if (got_acc != want_acc || got_em != want_acc + 1 || got_anc != h_arg[want_acc]) all_ok = false;
        for (int i = 0; i < next_B; ++i) {
            int32_t exp_p = start_pos + want_acc + i;
            if (got_pos[i] != exp_p) all_ok = false;
        }
        for (int d = 0; d < D; ++d) {
            if (std::fabs(h_bf2f(got_lh[(size_t)d]) - h_bf2f(h_vh[(size_t)(want_acc * D + d)])) > 1e-4f) all_ok = false;
        }
        for (int g = 0; g < num_gdp; ++g) {
            std::vector<__hip_bfloat16> gq((size_t)q_elems), gk((size_t)k_elems), gv((size_t)v_elems);
            std::vector<float> gs((size_t)ssm_elems);
            CHECK_HIP(hipMemcpy(gq.data(), gdp_q[(size_t)g], (size_t)q_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(gk.data(), gdp_k[(size_t)g], (size_t)k_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(gv.data(), gdp_v[(size_t)g], (size_t)v_elems * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(gs.data(), gdp_ssm[(size_t)g], (size_t)ssm_elems * sizeof(float), hipMemcpyDeviceToHost));
            if (want_acc == T - 1) {
                if (std::fabs(h_bf2f(gq[0]) - (-7.0f)) > 1e-4f || std::fabs(gs[0] - (-11.0f)) > 1e-4f) all_ok = false;
            } else {
                if (std::fabs(h_bf2f(gq[3]) - h_bf2f(h_f2bf((float)(g * 100 + want_acc * 10 + 3)))) > 1e-4f) all_ok = false;
                if (std::fabs(h_bf2f(gk[5]) - h_bf2f(h_f2bf((float)(g * 100 + want_acc * 10 + 5) + 0.5f))) > 1e-4f) all_ok = false;
                if (std::fabs(h_bf2f(gv[7]) - h_bf2f(h_f2bf((float)(g * 100 + want_acc * 10 + 7) - 0.5f))) > 1e-4f) all_ok = false;
                if (std::fabs(gs[9] - (float)(g * 1000 + want_acc * 100 + 9) * 0.125f) > 1e-4f) all_ok = false;
            }
        }
    }
    check_true("nemochonk_rocm_mtp_chain_and_gdp_rollback", all_ok);

    CHECK_HIP(hipGraphExecDestroy(exec));
    CHECK_HIP(hipGraphDestroy(graph));
    CHECK_HIP(hipStreamDestroy(st));
    for (int g = 0; g < num_gdp; ++g) {
        CHECK_HIP(hipFree(gdp_q[(size_t)g])); CHECK_HIP(hipFree(gdp_k[(size_t)g]));
        CHECK_HIP(hipFree(gdp_v[(size_t)g])); CHECK_HIP(hipFree(gdp_ssm[(size_t)g]));
        CHECK_HIP(hipFree(ckpt_q[(size_t)g])); CHECK_HIP(hipFree(ckpt_k[(size_t)g]));
        CHECK_HIP(hipFree(ckpt_v[(size_t)g])); CHECK_HIP(hipFree(ckpt_ssm[(size_t)g]));
    }
    CHECK_HIP(hipFree(d_gq)); CHECK_HIP(hipFree(d_gk)); CHECK_HIP(hipFree(d_gv)); CHECK_HIP(hipFree(d_gs));
    CHECK_HIP(hipFree(d_cq)); CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_cv)); CHECK_HIP(hipFree(d_cs));
    CHECK_HIP(hipFree(d_tok_ids)); CHECK_HIP(hipFree(d_verify_argmax)); CHECK_HIP(hipFree(d_verify_pos));
    CHECK_HIP(hipFree(d_acc)); CHECK_HIP(hipFree(d_emitted)); CHECK_HIP(hipFree(d_next_anchor));
    CHECK_HIP(hipFree(d_next_mtp_pos)); CHECK_HIP(hipFree(d_verify_h)); CHECK_HIP(hipFree(d_last_h));
}

static void test_nemochonk_rocm_dsa_radix_topk_and_splitk_mqa() {
    std::mt19937 rng(20261222);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    {
        const int T = 4;
        const int idx_H = 4;
        const int idx_D = 128;
        const int topk = 2048;
        const int max_seq = 4096;
        const int start_pos = 3500;
        std::vector<__hip_bfloat16> hiq((size_t)T * idx_H * idx_D);
        std::vector<__hip_bfloat16> hiw((size_t)T * idx_H);
        std::vector<__hip_bfloat16> hik((size_t)(start_pos + T) * idx_D);
        std::vector<__hip_bfloat16> hknw((size_t)idx_D), hknb((size_t)idx_D);
        for (auto& x : hiq) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hiw) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hik) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hknw) x = h_f2bf(0.75f + 0.25f * dist(rng));
        for (auto& x : hknb) x = h_f2bf(0.1f * dist(rng));

        __hip_bfloat16 *diq, *diw, *dik, *dknw, *dknb;
        uint8_t *dq_fp8, *dk_cache;
        float *dw_sc, *dscores;
        int32_t *dtopk;
        CHECK_HIP(hipMalloc(&diq, hiq.size() * 2));
        CHECK_HIP(hipMalloc(&diw, hiw.size() * 2));
        CHECK_HIP(hipMalloc(&dik, hik.size() * 2));
        CHECK_HIP(hipMalloc(&dknw, idx_D * 2));
        CHECK_HIP(hipMalloc(&dknb, idx_D * 2));
        CHECK_HIP(hipMalloc(&dq_fp8, (size_t)T * idx_H * idx_D));
        CHECK_HIP(hipMalloc(&dw_sc, (size_t)T * idx_H * 4));
        CHECK_HIP(hipMalloc(&dk_cache, (size_t)max_seq * ink::kNemoChonkIndexerRowBytes));
        CHECK_HIP(hipMalloc(&dscores, (size_t)T * max_seq * 4));
        CHECK_HIP(hipMalloc(&dtopk, (size_t)T * topk * 4));
        CHECK_HIP(hipMemcpy(diq, hiq.data(), hiq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(diw, hiw.data(), hiw.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dik, hik.data(), hik.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dknw, hknw.data(), idx_D * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dknb, hknb.data(), idx_D * 2, hipMemcpyHostToDevice));

        ink::launch_nemochonk_indexer_k_norm_cache_write(
            dik, dknw, dknb, dk_cache, start_pos + T, 0, nullptr, idx_D, 1e-6f, 1e-10f, 0);
        ink::launch_nemochonk_indexer_q_quant_scale(
            diq, diw, dq_fp8, dw_sc, T, idx_H, idx_D, 1.0f / std::sqrt((float)idx_D * idx_H), 1e-10f, 0);
        ink::launch_nemochonk_indexer_score_topk(
            dq_fp8, dw_sc, dk_cache, dscores, dtopk, T, start_pos, nullptr, idx_H, idx_D, topk, max_seq, 0);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_scores((size_t)T * max_seq);
        std::vector<int32_t> h_topk((size_t)T * topk);
        CHECK_HIP(hipMemcpy(h_scores.data(), dscores, h_scores.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_topk.data(), dtopk, h_topk.size() * 4, hipMemcpyDeviceToHost));

        bool topk_ok = true;
        for (int t = 0; t < T && topk_ok; ++t) {
            int scan_len = start_pos + t + 1;
            std::vector<float> sorted_s(h_scores.begin() + (size_t)t * max_seq,
                                        h_scores.begin() + (size_t)t * max_seq + scan_len);
            std::sort(sorted_s.begin(), sorted_s.end(), std::greater<float>());
            float kth = sorted_s[(size_t)(topk - 1)];
            std::vector<uint8_t> seen((size_t)scan_len, 0u);
            for (int i = 0; i < topk; ++i) {
                int32_t idx = h_topk[(size_t)t * topk + i];
                if (idx < 0 || idx >= scan_len || seen[(size_t)idx]) {
                    topk_ok = false;
                    break;
                }
                seen[(size_t)idx] = 1u;
                if (h_scores[(size_t)t * max_seq + idx] < kth) {
                    topk_ok = false;
                    break;
                }
            }
            for (int j = 0; j < scan_len && topk_ok; ++j) {
                if (h_scores[(size_t)t * max_seq + j] > kth && !seen[(size_t)j]) {
                    topk_ok = false;
                }
            }
        }
        check_true("nemochonk_rocm_radix_topk_exact_4k", topk_ok);

        std::vector<uint32_t> h_mask = {0x1u, 0x3u, 0x5u, 0x9u};
        uint32_t* d_mask = nullptr;
        CHECK_HIP(hipMalloc(&d_mask, h_mask.size() * sizeof(uint32_t)));
        CHECK_HIP(hipMemcpy(d_mask, h_mask.data(), h_mask.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
        ink::launch_nemochonk_indexer_score_topk(
            dq_fp8, dw_sc, dk_cache, dscores, dtopk, T, start_pos, nullptr, idx_H, idx_D, topk, max_seq, 0,
            nullptr, nullptr, d_mask);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(h_topk.data(), dtopk, h_topk.size() * 4, hipMemcpyDeviceToHost));
        bool mask_ok = true;
        for (int t = 0; t < T && mask_ok; ++t) {
            uint32_t m = h_mask[(size_t)t];
            std::vector<uint8_t> seen((size_t)(start_pos + T), 0u);
            for (int i = 0; i < topk; ++i) {
                int32_t idx = h_topk[(size_t)t * topk + i];
                if (idx < 0 || idx >= start_pos + T || seen[(size_t)idx]) {
                    mask_ok = false;
                    break;
                }
                if (idx >= start_pos && (((m >> (idx - start_pos)) & 1u) == 0u)) {
                    mask_ok = false;
                    break;
                }
                seen[(size_t)idx] = 1u;
            }
        }
        check_true("nemochonk_rocm_radix_topk_tree_mask", mask_ok);

        CHECK_HIP(hipFree(d_mask));
        CHECK_HIP(hipFree(diq)); CHECK_HIP(hipFree(diw)); CHECK_HIP(hipFree(dik));
        CHECK_HIP(hipFree(dknw)); CHECK_HIP(hipFree(dknb)); CHECK_HIP(hipFree(dq_fp8));
        CHECK_HIP(hipFree(dw_sc)); CHECK_HIP(hipFree(dk_cache));
        CHECK_HIP(hipFree(dscores)); CHECK_HIP(hipFree(dtopk));
    }

    {
        const int H = 16;
        const int HD = 256;
        const int topk = 512;
        const int kv_len = 640;
        const int max_T = 8;
        const int max_splits = 16;
        const float scale = 1.0f / std::sqrt((float)HD);

        std::vector<__hip_bfloat16> hq((size_t)max_T * H * HD);
        std::vector<__hip_bfloat16> hk((size_t)kv_len * HD);
        std::vector<__hip_bfloat16> hv((size_t)kv_len * HD);
        for (auto& x : hq) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hk) x = h_f2bf(0.5f * dist(rng));
        for (auto& x : hv) x = h_f2bf(0.5f * dist(rng));

        std::vector<int32_t> h_idx((size_t)max_T * topk, -1);
        for (int t = 0; t < max_T; ++t) {
            int valid = (t == 1) ? 137 : topk;
            for (int i = 0; i < valid; ++i) {
                h_idx[(size_t)t * topk + i] = (i * 13 + t * 7) % kv_len;
            }
        }

        __hip_bfloat16 *dq, *dk, *dv, *dout_ref, *dout_sk;
        uint8_t* dkv_cache;
        int32_t* dtopk;
        float *d_sk_out, *d_sk_ml;
        CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
        CHECK_HIP(hipMalloc(&dk, hk.size() * 2));
        CHECK_HIP(hipMalloc(&dv, hv.size() * 2));
        CHECK_HIP(hipMalloc(&dout_ref, hq.size() * 2));
        CHECK_HIP(hipMalloc(&dout_sk, hq.size() * 2));
        CHECK_HIP(hipMalloc(&dkv_cache, (size_t)kv_len * ink::kNemoChonkKvRowBytes));
        CHECK_HIP(hipMalloc(&dtopk, h_idx.size() * 4));
        CHECK_HIP(hipMalloc(&d_sk_out, (size_t)max_T * H * max_splits * HD * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_sk_ml, (size_t)max_T * H * max_splits * 2u * sizeof(float)));
        CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dk, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dtopk, h_idx.data(), h_idx.size() * 4, hipMemcpyHostToDevice));

        ink::launch_nemochonk_kv_fp8_cache_write(dk, dv, dkv_cache, kv_len, 0, nullptr, HD, 0.0f, 0);

        for (int T : {1, 4, 8}) {
            ink::launch_nemochonk_sparse_mqa_attn(
                dq, dkv_cache, dtopk, dout_ref, T, H, HD, topk, scale, 0,
                nullptr, nullptr, nullptr, nullptr, 0, 1);
            ink::launch_nemochonk_sparse_mqa_attn(
                dq, dkv_cache, dtopk, dout_sk, T, H, HD, topk, scale, 0,
                nullptr, nullptr, d_sk_out, d_sk_ml, max_T, 8);
            CHECK_HIP(hipDeviceSynchronize());

            std::vector<__hip_bfloat16> ref_bf((size_t)T * H * HD), sk_bf((size_t)T * H * HD);
            CHECK_HIP(hipMemcpy(ref_bf.data(), dout_ref, ref_bf.size() * 2, hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(sk_bf.data(), dout_sk, sk_bf.size() * 2, hipMemcpyDeviceToHost));
            std::vector<float> ref_f(ref_bf.size()), sk_f(sk_bf.size());
            for (size_t i = 0; i < ref_bf.size(); ++i) {
                ref_f[i] = h_bf2f(ref_bf[i]);
                sk_f[i] = h_bf2f(sk_bf[i]);
            }
            std::string name = "nemochonk_rocm_sparse_mqa_splitk_T" + std::to_string(T);
            check_close(name.c_str(), sk_f, ref_f, 1e-2f, 1e-2f);
        }

        CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dk)); CHECK_HIP(hipFree(dv));
        CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_sk));
        CHECK_HIP(hipFree(dkv_cache)); CHECK_HIP(hipFree(dtopk));
        CHECK_HIP(hipFree(d_sk_out)); CHECK_HIP(hipFree(d_sk_ml));
    }
}

static void test_dflash2_rocm_block_attn_splitk() {
    std::mt19937 rng(20261223);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int blk = 4;
    const int n_heads = 16;
    const int n_kv_heads = 4;
    const int head_dim = 128;
    const int cap = 2048;
    const int max_splits = 16;

    std::vector<__hip_bfloat16> hq((size_t)blk * n_heads * head_dim);
    std::vector<__hip_bfloat16> hk_blk((size_t)blk * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hv_blk((size_t)blk * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hk_cache((size_t)cap * n_kv_heads * head_dim);
    std::vector<__hip_bfloat16> hv_cache((size_t)cap * n_kv_heads * head_dim);
    for (auto& x : hq) x = h_f2bf(0.5f * dist(rng));
    for (auto& x : hk_blk) x = h_f2bf(0.5f * dist(rng));
    for (auto& x : hv_blk) x = h_f2bf(0.5f * dist(rng));
    for (auto& x : hk_cache) x = h_f2bf(0.5f * dist(rng));
    for (auto& x : hv_cache) x = h_f2bf(0.5f * dist(rng));

    __hip_bfloat16 *dq, *dk_b, *dv_b, *dk_c, *dv_c, *dout_ref, *dout_sk;
    float *d_po, *d_pml;
    int32_t* d_apos;
    CHECK_HIP(hipMalloc(&dq, hq.size() * 2));
    CHECK_HIP(hipMalloc(&dk_b, hk_blk.size() * 2));
    CHECK_HIP(hipMalloc(&dv_b, hv_blk.size() * 2));
    CHECK_HIP(hipMalloc(&dk_c, hk_cache.size() * 2));
    CHECK_HIP(hipMalloc(&dv_c, hv_cache.size() * 2));
    CHECK_HIP(hipMalloc(&dout_ref, hq.size() * 2));
    CHECK_HIP(hipMalloc(&dout_sk, hq.size() * 2));
    CHECK_HIP(hipMalloc(&d_po, (size_t)max_splits * blk * n_heads * head_dim * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_pml, (size_t)max_splits * blk * n_heads * 2u * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_apos, sizeof(int32_t)));
    CHECK_HIP(hipMemcpy(dq, hq.data(), hq.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dk_b, hk_blk.data(), hk_blk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dv_b, hv_blk.data(), hv_blk.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dk_c, hk_cache.data(), hk_cache.size() * 2, hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(dv_c, hv_cache.data(), hv_cache.size() * 2, hipMemcpyHostToDevice));

    struct Case {
        const char* name;
        int apos;
        int win;
        int splits;
    };
    const Case cases[] = {
        {"dflash2_rocm_block_attn_splitk_full_1500", 1500, 0, 16},
        {"dflash2_rocm_block_attn_splitk_full_zero", 0, 0, 16},
        {"dflash2_rocm_block_attn_splitk_swa_wrap", 2300, 512, 8},
    };
    for (const auto& c : cases) {
        CHECK_HIP(hipMemcpy(d_apos, &c.apos, sizeof(int32_t), hipMemcpyHostToDevice));
        ink::dflash2_rocm::launch_block_attn(
            dq, dk_b, dv_b, dk_c, dv_c, dout_ref, d_apos,
            blk, cap, c.win, n_heads, n_kv_heads, head_dim, 0);
        ink::dflash2_rocm::launch_block_attn_splitk(
            dq, dk_b, dv_b, dk_c, dv_c, d_po, d_pml, dout_sk, d_apos,
            blk, cap, c.win, n_heads, n_kv_heads, head_dim, c.splits, 0);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> ref_bf(hq.size()), sk_bf(hq.size());
        CHECK_HIP(hipMemcpy(ref_bf.data(), dout_ref, ref_bf.size() * 2, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(sk_bf.data(), dout_sk, sk_bf.size() * 2, hipMemcpyDeviceToHost));
        std::vector<float> ref_f(hq.size()), sk_f(hq.size());
        for (size_t i = 0; i < hq.size(); ++i) {
            ref_f[i] = h_bf2f(ref_bf[i]);
            sk_f[i] = h_bf2f(sk_bf[i]);
        }
        check_close(c.name, sk_f, ref_f, 1e-2f, 1e-2f);
    }

    CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dk_b)); CHECK_HIP(hipFree(dv_b));
    CHECK_HIP(hipFree(dk_c)); CHECK_HIP(hipFree(dv_c));
    CHECK_HIP(hipFree(dout_ref)); CHECK_HIP(hipFree(dout_sk));
    CHECK_HIP(hipFree(d_po)); CHECK_HIP(hipFree(d_pml)); CHECK_HIP(hipFree(d_apos));
}

static void test_rocm_exl3_moe_reuse_compact_and_prealloc() {
    std::mt19937 rng(20261224);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    {
        const uint32_t M = 4;
        const uint32_t N = 512;
        const uint32_t K = 256;
        const uint32_t bx2 = 6u;
        const size_t tb = (size_t)(K / 16) * (size_t)(N / 16) * (size_t)(bx2 * 16u);
        std::vector<uint16_t> h_xh((size_t)M * K, 0x3C00u);
        std::vector<uint8_t> h_tr(tb, 0x55u);
        std::vector<uint16_t> h_svh(N, 0x3C00u);

        uint16_t *d_xh, *d_svh;
        uint8_t* d_tr;
        float* d_y;
        CHECK_HIP(hipMalloc(&d_xh, h_xh.size() * 2));
        CHECK_HIP(hipMalloc(&d_tr, h_tr.size()));
        CHECK_HIP(hipMalloc(&d_svh, h_svh.size() * 2));
        CHECK_HIP(hipMalloc(&d_y, (size_t)M * N * sizeof(float)));
        CHECK_HIP(hipMemcpy(d_xh, h_xh.data(), h_xh.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_tr, h_tr.data(), h_tr.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_svh, h_svh.data(), h_svh.size() * 2, hipMemcpyHostToDevice));

        ink::rocm_exl3::preallocate_exl3_gemv_scratch(M, N, K);
        uint64_t gen_before = ink::rocm_exl3::get_exl3_rocm_scratch_generation();
        ink::rocm_exl3::launch_exl3_gemv_from_xh_f16(d_xh, d_tr, d_svh, d_y, M, N, K, bx2, 0, false, false);
        CHECK_HIP(hipDeviceSynchronize());
        uint64_t gen_after = ink::rocm_exl3::get_exl3_rocm_scratch_generation();
        check_true("rocm_exl3_prealloc_gemv_scratch_stable_gen", gen_before == gen_after);

        CHECK_HIP(hipFree(d_xh)); CHECK_HIP(hipFree(d_tr));
        CHECK_HIP(hipFree(d_svh)); CHECK_HIP(hipFree(d_y));
    }

    {
        const uint32_t T = 4;
        const uint32_t top_k = 2;
        const uint32_t E = 8;
        const uint32_t D_lat = 128;
        const uint32_t I = 256;
        const uint32_t bx2 = 6u;
        const uint32_t w1_stride = (D_lat / 16u) * (I / 16u) * (bx2 * 16u);
        const uint32_t w2_stride = (I / 16u) * (D_lat / 16u) * (bx2 * 16u);

        std::vector<uint16_t> h_x((size_t)T * D_lat);
        for (auto& v : h_x) v = __bfloat16_as_ushort(h_f2bf(dist(rng)));
        std::vector<uint8_t> h_w1((size_t)E * w1_stride, 0x3Au);
        std::vector<uint8_t> h_w2((size_t)E * w2_stride, 0x65u);
        std::vector<uint16_t> h_w1_suh((size_t)E * D_lat, 0x3C00u);
        std::vector<uint16_t> h_w1_svh((size_t)E * I, 0x3C00u);
        std::vector<uint16_t> h_w2_suh((size_t)E * I, 0x3C00u);
        std::vector<uint16_t> h_w2_svh((size_t)E * D_lat, 0x3C00u);
        std::vector<int32_t> h_ids = {0, 3, 3, 5, 0, 5, 2, 3};
        std::vector<float> h_wts = {0.6f, 0.4f, 0.7f, 0.3f, 0.5f, 0.5f, 0.8f, 0.2f};

        uint16_t *d_x, *d_w1_suh, *d_w1_svh, *d_w2_suh, *d_w2_svh;
        uint8_t *d_w1, *d_w2;
        int32_t* d_ids;
        float *d_wts, *d_inter, *d_out_ref, *d_out_reuse;
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * 2));
        CHECK_HIP(hipMalloc(&d_w1, h_w1.size()));
        CHECK_HIP(hipMalloc(&d_w2, h_w2.size()));
        CHECK_HIP(hipMalloc(&d_w1_suh, h_w1_suh.size() * 2));
        CHECK_HIP(hipMalloc(&d_w1_svh, h_w1_svh.size() * 2));
        CHECK_HIP(hipMalloc(&d_w2_suh, h_w2_suh.size() * 2));
        CHECK_HIP(hipMalloc(&d_w2_svh, h_w2_svh.size() * 2));
        CHECK_HIP(hipMalloc(&d_ids, h_ids.size() * 4));
        CHECK_HIP(hipMalloc(&d_wts, h_wts.size() * 4));
        CHECK_HIP(hipMalloc(&d_inter, (size_t)T * top_k * I * 4));
        CHECK_HIP(hipMalloc(&d_out_ref, (size_t)T * D_lat * 4));
        CHECK_HIP(hipMalloc(&d_out_reuse, (size_t)T * D_lat * 4));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w1, h_w1.data(), h_w1.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2, h_w2.data(), h_w2.size(), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w1_suh, h_w1_suh.data(), h_w1_suh.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w1_svh, h_w1_svh.data(), h_w1_svh.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2_suh, h_w2_suh.data(), h_w2_suh.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w2_svh, h_w2_svh.data(), h_w2_svh.size() * 2, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_wts, h_wts.data(), h_wts.size() * 4, hipMemcpyHostToDevice));

        ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            d_x, d_w1, d_w1_suh, d_w1_svh, bx2, w1_stride, d_ids, nullptr, d_inter,
            T, top_k, I, D_lat, 0u, E, 0.0f, 0, false);
        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter, d_w2, d_w2_suh, d_w2_svh, bx2, w2_stride, d_ids, d_wts, nullptr, d_out_ref,
            T, top_k, D_lat, I, 0u, E, 0, false, true);

        ink::rocm_exl3::launch_exl3_moe_w1_clamped_relu2(
            d_x, d_w1, d_w1_suh, d_w1_svh, bx2, w1_stride, d_ids, nullptr, d_inter,
            T, top_k, I, D_lat, 0u, E, 0.0f, 0, false);
        ink::rocm_exl3::launch_exl3_moe_down_accum(
            d_inter, d_w2, d_w2_suh, d_w2_svh, bx2, w2_stride, d_ids, d_wts, nullptr, d_out_reuse,
            T, top_k, D_lat, I, 0u, E, 0, false, true,
            nullptr, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, true);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<float> h_ref((size_t)T * D_lat), h_reuse((size_t)T * D_lat);
        CHECK_HIP(hipMemcpy(h_ref.data(), d_out_ref, h_ref.size() * 4, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_reuse.data(), d_out_reuse, h_reuse.size() * 4, hipMemcpyDeviceToHost));
        check_close("rocm_exl3_moe_reuse_compact_T4", h_reuse, h_ref, 1e-6f, 1e-6f);

        CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_w1)); CHECK_HIP(hipFree(d_w2));
        CHECK_HIP(hipFree(d_w1_suh)); CHECK_HIP(hipFree(d_w1_svh));
        CHECK_HIP(hipFree(d_w2_suh)); CHECK_HIP(hipFree(d_w2_svh));
        CHECK_HIP(hipFree(d_ids)); CHECK_HIP(hipFree(d_wts)); CHECK_HIP(hipFree(d_inter));
        CHECK_HIP(hipFree(d_out_ref)); CHECK_HIP(hipFree(d_out_reuse));
    }
}

int main() {
    hipDeviceProp_t prop{};
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    printf("=== ROCm Kernel Tests on %s (%s, warpSize=%d) ===\n",
           prop.name, prop.gcnArchName, prop.warpSize);

    test_rmsnorm();
    test_sconv_static_and_dynamic();
    test_moe_nvfp4_and_mxfp8();
    test_attention_local_and_global_paged();
    test_attention_batched_splitk();
    test_dflash2_kernels();
    test_gpu_sparse_dry_sampled_verify();
    test_bf16_and_nvfp4_gemv();
    test_moe_router_fused();
    test_attention_fa2_mfma_prefill();
    test_dflash2_batched_conv_and_topk16();
    test_attn_res_parN();
    test_attn_res_general_inv_rms();
    test_qrgs_and_kv_sconv_prep_fused();
    test_rollback_conv_states_batch();
    test_dflash2_singlepass_topk16_and_indexed();
    bool is_gfx950 = std::strstr(prop.gcnArchName, "gfx950") != nullptr;
    test_moe_fp8_mfma_and_reduce(is_gfx950);
    test_nvfp4_gemv_dual();
    test_dflash2_topk16_part_merge_large_v();
    test_wave4_fused_kernels();
    test_qwen4_rocm_kernels_parity();
    if (prop.warpSize == 32 && std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0) {
        test_gfx1100_moe_prefill<2048, 512, 11>("gfx1100_nvfp4_prefill_bm32_exact", 0);
        test_gfx1100_moe_prefill<2048, 512, 11, 193>("gfx1100_nvfp4_prefill_bm64_exact", 5, "WARPGRID_Q4_MOE_BM64");
        test_gfx1100_moe_prefill<2048, 512, 11, 193>("gfx1100_nvfp4_prefill_bm96_exact", 5, "WARPGRID_Q4_MOE_BM64", 96);
        // Two routes per token, five active slots. Cross the 64-row average at T=160.
        test_gfx1100_moe_prefill<128, 128, 3329, 159>("gfx1100_moe_below_threshold", 5, "WARPGRID_Q4_MOE_BM64", 32);
        test_gfx1100_moe_prefill<128, 128, 3329, 160>("gfx1100_moe_at_threshold", 5, "WARPGRID_Q4_MOE_BM64", 96);
        test_gfx1100_moe_prefill<128, 128, 3329>("gfx1100_nvfp4_prefill_sparse_pool_exact", 5);
        test_gfx1100_decode_experts();
        test_gfx1100_long_qsa();
        test_gfx1100_qsa_wmma();
        test_gfx1100_delta_prefill();
        test_gfx1100_projected_conv();
        test_gfx1100_decode_kv();
        test_gfx1100_moe_decode();
        test_gfx1100_decode_attention();
    }
    test_qwen4_rocm_wave5_fused_parity();
    test_inkling_mi350x_optimizations(prop.warpSize == 64);
    test_qwen4_rocm_batch_concurrency_parity(is_gfx950);
    test_qwen4_rocm_90pct_climb_parity(is_gfx950);
    test_inkling_moe_direct_mfma_parity(is_gfx950);
    test_inkling_bf16_gemm_triple_mfma_parity(is_gfx950);
    test_inkling_wave2_rocm_parity(is_gfx950);
    test_rocm_exl3_bits_x2_all_rates();
    test_rocm_exl3_mixed_bit_moe_parity();
    test_rocm_exl3_var_inter_moe_parity();
    test_deepseek_v41_rocm_kernels_parity();
    test_muse_glimmer_rocm_kernels_parity();
    test_qwen4_chunked_deltanet_gfx11_parity();
    test_qwen4_fp8_kv_attention_parity();
    test_nemochonk_rocm_kernels_parity();
    test_nemochonk_rocm_dsa_radix_topk_and_splitk_mqa();
    test_dflash2_rocm_block_attn_splitk();
    test_rocm_exl3_moe_reuse_compact_and_prealloc();
    test_nemochonk_rocm_exl3_parity();
    test_nemochonk_rocm_mtp_chain_and_gdp_rollback();
    test_rocm_exl3_high_throughput_batched_and_grouped_moe();
    test_rocm_exl3_moe_prefill_wmma_parity();
    test_qwen4_fp8_moe_kernels_parity();

    {
        const int nd = 2;
        const int V = 16;
        const int K = 4;
        const int rank = 4;
        std::vector<float> h_logits((size_t)(nd * V), -5.0f);
        std::vector<int32_t> h_map((size_t)V);
        for (int i = 0; i < V; ++i) h_map[(size_t)i] = 100 + i;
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
        CHECK_HIP(hipMalloc(&d_lg, h_logits.size() * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_map, h_map.size() * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_tv, (size_t)(nd * K) * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_ti, (size_t)(nd * K) * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_anc, sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_out, (size_t)nd * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_q, (size_t)nd * sizeof(ink::DraftTokenDist)));
        CHECK_HIP(hipMemcpy(d_lg, h_logits.data(), h_logits.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_map, h_map.data(), h_map.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        int32_t h_anc = 0;
        CHECK_HIP(hipMemcpy(d_anc, &h_anc, sizeof(int32_t), hipMemcpyHostToDevice));

        ink::dflash2_rocm::launch_topk_f32(d_lg, d_tv, d_ti, d_map, nd, V, K, nullptr);
        ink::dflash2_rocm::launch_select_path(d_anc, d_tv, d_ti, nullptr, nullptr, nullptr, d_out, d_q, nd, 0, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<int32_t> h_out((size_t)nd, -1);
        CHECK_HIP(hipMemcpy(h_out.data(), d_out, (size_t)nd * sizeof(int32_t), hipMemcpyDeviceToHost));
        check_true("shared_dflash2_rocm_argmax_fallback", h_out[0] == 103 && h_out[1] == 109);

        const int vocab = 128;
        std::vector<__hip_bfloat16> h_hsel((size_t)(nd * rank), __float2bfloat16(1.0f));
        std::vector<__hip_bfloat16> h_pcb((size_t)(vocab * rank), __float2bfloat16(0.0f));
        std::vector<__hip_bfloat16> h_scb((size_t)(vocab * rank), __float2bfloat16(0.0f));
        for (int r = 0; r < rank; ++r) {
            h_pcb[(size_t)(0 * rank + r)] = __float2bfloat16(1.0f);
            h_scb[(size_t)(105 * rank + r)] = __float2bfloat16(1.0f);
            h_pcb[(size_t)(105 * rank + r)] = __float2bfloat16(1.0f);
            h_scb[(size_t)(107 * rank + r)] = __float2bfloat16(1.0f);
        }
        __hip_bfloat16 *d_hs = nullptr, *d_pc = nullptr, *d_sc = nullptr;
        CHECK_HIP(hipMalloc(&d_hs, h_hsel.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_pc, h_pcb.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_sc, h_scb.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMemcpy(d_hs, h_hsel.data(), h_hsel.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_pc, h_pcb.data(), h_pcb.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sc, h_scb.data(), h_scb.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

        ink::dflash2_rocm::launch_select_path(d_anc, d_tv, d_ti, d_hs, d_pc, d_sc, d_out, d_q, nd, rank, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());
        CHECK_HIP(hipMemcpy(h_out.data(), d_out, (size_t)nd * sizeof(int32_t), hipMemcpyDeviceToHost));
        check_true("shared_dflash2_rocm_selector_path", h_out[0] == 105 && h_out[1] == 107);

        CHECK_HIP(hipFree(d_hs)); CHECK_HIP(hipFree(d_pc)); CHECK_HIP(hipFree(d_sc));
        CHECK_HIP(hipFree(d_lg)); CHECK_HIP(hipFree(d_map)); CHECK_HIP(hipFree(d_tv));
        CHECK_HIP(hipFree(d_ti)); CHECK_HIP(hipFree(d_anc)); CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_q));
    }

    {
        const int D = 64;
        const int K = 16;
        int32_t h_anchor = 42;
        std::vector<float> h_top_vals(2 * K, -10.0f);
        std::vector<int32_t> h_top_ids(2 * K, 0);
        for (int i = 0; i < K; ++i) {
            h_top_vals[i] = 5.0f - 0.3f * static_cast<float>(i);
            h_top_ids[i] = 100 + i;
            h_top_vals[K + i] = 4.0f - 0.25f * static_cast<float>(i);
            h_top_ids[K + i] = 200 + i;
        }
        std::vector<__hip_bfloat16> h_h0(D, __float2bfloat16(1.5f));
        ink::DFlash2SelectParams h_sel{};
        h_sel.inv_temp = 0.0f;
        h_sel.top_p = 1.0f;
        h_sel.top_k = 0;
        h_sel.min_p = 0.0f;
        h_sel.keyed_seed = 777ULL;

        int32_t *d_anc = nullptr, *d_s1_toks = nullptr, *d_s2_tok = nullptr, *d_tids = nullptr, *d_samp_tok = nullptr;
        float* d_tvals = nullptr;
        __hip_bfloat16 *d_h0 = nullptr, *d_s1_h = nullptr;
        ink::DFlash2TreeResult* d_tree = nullptr;
        ink::DFlash2SelectParams* d_sel = nullptr;
        ink::DraftTokenDist* d_q = nullptr;
        CHECK_HIP(hipMalloc(&d_anc, sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_s1_toks, 2 * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_s2_tok, sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_tids, 2 * K * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_tvals, 2 * K * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_h0, D * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_s1_h, 2 * D * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_tree, sizeof(ink::DFlash2TreeResult)));
        CHECK_HIP(hipMalloc(&d_sel, sizeof(ink::DFlash2SelectParams)));
        CHECK_HIP(hipMalloc(&d_samp_tok, sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_q, sizeof(ink::DraftTokenDist)));
        CHECK_HIP(hipMemcpy(d_anc, &h_anchor, sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_tvals, h_top_vals.data(), h_top_vals.size() * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_tids, h_top_ids.data(), h_top_ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_h0, h_h0.data(), h_h0.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sel, &h_sel, sizeof(ink::DFlash2SelectParams), hipMemcpyHostToDevice));

        ink::launch_nemochonk_mtp_tree_select_step0(d_anc, d_tvals, d_tids, d_h0, d_s1_toks, d_s1_h, d_tree, d_sel, 6, K, D, nullptr);
        ink::launch_nemochonk_mtp_tree_select_step1(d_tvals, d_tids, d_s2_tok, d_tree, d_sel, 6, K, nullptr);
        ink::launch_nemochonk_mtp_tree_select_step2(d_tvals, d_tids, d_tree, d_sel, 6, K, nullptr);
        ink::launch_nemochonk_mtp_sample_step(d_tvals, d_tids, d_samp_tok, d_q, d_sel, 0, K, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        ink::DFlash2TreeResult h_tree{};
        int32_t h_samp_tok = -1;
        CHECK_HIP(hipMemcpy(&h_tree, d_tree, sizeof(ink::DFlash2TreeResult), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(&h_samp_tok, d_samp_tok, sizeof(int32_t), hipMemcpyDeviceToHost));
        check_true("nemochonk_rocm_mtp_tree_select_t6_greedy",
                   h_tree.num_nodes == 6 && h_tree.token_id[0] == 42 &&
                   h_tree.token_id[1] == 100 && h_tree.token_id[2] == 101 &&
                   h_tree.token_id[3] == 100 && h_tree.token_id[4] == 200 &&
                   h_tree.token_id[5] == 100 && h_tree.ancestor_mask[5] == 0b101011u &&
                   h_samp_tok == 100);

        CHECK_HIP(hipFree(d_anc)); CHECK_HIP(hipFree(d_s1_toks)); CHECK_HIP(hipFree(d_s2_tok));
        CHECK_HIP(hipFree(d_tids)); CHECK_HIP(hipFree(d_tvals)); CHECK_HIP(hipFree(d_h0));
        CHECK_HIP(hipFree(d_s1_h)); CHECK_HIP(hipFree(d_tree)); CHECK_HIP(hipFree(d_sel));
        CHECK_HIP(hipFree(d_samp_tok)); CHECK_HIP(hipFree(d_q));
    }

    {
        const int T = 4;
        const int C = 16;
        const int Ksz = 4;
        const int32_t h_par[T] = {-1, 0, 0, 1};
        std::vector<__hip_bfloat16> h_x(T * C), h_w(C * Ksz), h_st(C * (Ksz - 1), __float2bfloat16(0.0f));
        for (int t = 0; t < T; ++t) {
            for (int c = 0; c < C; ++c) {
                h_x[(size_t)t * C + c] = __float2bfloat16(0.1f * static_cast<float>(t + 1) + 0.01f * static_cast<float>(c));
            }
        }
        for (int c = 0; c < C; ++c) {
            for (int k = 0; k < Ksz; ++k) {
                h_w[(size_t)c * Ksz + k] = __float2bfloat16(0.25f * static_cast<float>(k + 1));
            }
        }
        __hip_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_st = nullptr, *d_out = nullptr, *d_ck = nullptr;
        int32_t* d_par = nullptr;
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_st, h_st.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_out, h_x.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_ck, (size_t)T * h_st.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_par, T * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_st, h_st.data(), h_st.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_par, h_par, T * sizeof(int32_t), hipMemcpyHostToDevice));

        ink::launch_nemochonk_gdp_conv1d_silu_tree(d_x, d_w, d_st, d_out, d_par, T, C, Ksz, nullptr, d_ck);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_out(T * C);
        CHECK_HIP(hipMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        bool tree_conv_ok = true;
        for (int c = 0; c < C; ++c) {
            float ref2 = __bfloat162float(h_x[0 * C + c]) * __bfloat162float(h_w[c * Ksz + 2]) +
                         __bfloat162float(h_x[2 * C + c]) * __bfloat162float(h_w[c * Ksz + 3]);
            float silu2 = ref2 / (1.0f + std::exp(-ref2));
            if (std::fabs(__bfloat162float(h_out[2 * C + c]) - silu2) > 0.02f) tree_conv_ok = false;
        }
        check_true("nemochonk_rocm_gdp_conv1d_silu_tree", tree_conv_ok);

        CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_w)); CHECK_HIP(hipFree(d_st));
        CHECK_HIP(hipFree(d_out)); CHECK_HIP(hipFree(d_ck)); CHECK_HIP(hipFree(d_par));
    }

    {
        const int M = 2;
        const int N = 32;
        const int K = 64;
        std::vector<__hip_bfloat16> h_x(M * K);
        std::vector<__hip_bfloat16> h_w(N * K);
        for (int i = 0; i < M * K; ++i) {
            h_x[i] = __float2bfloat16(0.05f * static_cast<float>((i % 13) - 6));
        }
        for (int i = 0; i < N * K; ++i) {
            h_w[i] = __float2bfloat16(0.1f * static_cast<float>((i % 17) - 8));
        }
        __hip_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
        uint8_t *d_q = nullptr, *d_sc = nullptr;
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_y, (size_t)M * N * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_q, (size_t)N * (K / 2)));
        CHECK_HIP(hipMalloc(&d_sc, (size_t)N * (K / 32)));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));

        ink::launch_nemochonk_quantize_bf16_to_mxfp4(d_w, d_q, d_sc, N, K, nullptr);
        ink::launch_nemochonk_mxfp4_linear(d_x, d_q, d_sc, d_y, M, N, K, nullptr, false, 0.0f);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_y(M * N);
        CHECK_HIP(hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        double sq_err = 0.0;
        double sq_ref = 0.0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                float ref = 0.0f;
                for (int k = 0; k < K; ++k) {
                    ref += __bfloat162float(h_x[m * K + k]) * __bfloat162float(h_w[n * K + k]);
                }
                double d = static_cast<double>(__bfloat162float(h_y[m * N + n])) - static_cast<double>(ref);
                sq_err += d * d;
                sq_ref += static_cast<double>(ref) * static_cast<double>(ref);
            }
        }
        check_true("nemochonk_rocm_mxfp4_quantize_and_linear", std::sqrt(sq_err / (sq_ref + 1e-12)) < 0.15);

        CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_w)); CHECK_HIP(hipFree(d_y));
        CHECK_HIP(hipFree(d_q)); CHECK_HIP(hipFree(d_sc));
    }

    {
        const size_t blk_idx_bytes = (size_t)ink::kKvBlockSize * ink::kNemoChonkIndexerRowBytes;
        const size_t blk_kv_bytes = (size_t)ink::kKvBlockSize * ink::kNemoChonkKvRowBytes;
        const int n_blocks = 2;
        const int pool_blocks = 4;
        const size_t slot_idx_bytes = (size_t)n_blocks * blk_idx_bytes;
        const size_t slot_kv_bytes = (size_t)n_blocks * blk_kv_bytes;
        const size_t gdp_ssm_bytes = 256u * sizeof(float);
        const size_t mtp_h_bytes = 128u * sizeof(__hip_bfloat16);

        ink::RadixPrefixCache pc;
        pc.init(pool_blocks, 2);
        std::vector<int64_t> prompt((size_t)(n_blocks * ink::kKvBlockSize + 8));
        for (size_t i = 0; i < prompt.size(); ++i) prompt[i] = 500 + (int64_t)i;

        std::vector<int32_t> slot0_blks;
        for (int b = 0; b < n_blocks; ++b) slot0_blks.push_back(pc.alloc_block());
        int32_t sid = pc.alloc_snapshot();

        std::vector<uint8_t> h_idx_src(slot_idx_bytes);
        std::vector<uint8_t> h_kv_src(slot_kv_bytes);
        std::vector<float> h_ssm_src(256u);
        std::vector<uint16_t> h_mtp_src(128u);
        for (size_t i = 0; i < h_idx_src.size(); ++i) h_idx_src[i] = (uint8_t)((i * 31u + 7u) & 0xffu);
        for (size_t i = 0; i < h_kv_src.size(); ++i) h_kv_src[i] = (uint8_t)((i * 17u + 3u) & 0xffu);
        for (size_t i = 0; i < h_ssm_src.size(); ++i) h_ssm_src[i] = 0.25f * (float)((int)i - 64);
        for (size_t i = 0; i < h_mtp_src.size(); ++i) h_mtp_src[i] = (uint16_t)(0x3c00u + (i & 0x3fu));

        uint8_t *d_s0_idx = nullptr, *d_s1_idx = nullptr, *d_pool_idx = nullptr;
        uint8_t *d_s0_kv = nullptr, *d_s1_kv = nullptr, *d_pool_kv = nullptr;
        float *d_s0_ssm = nullptr, *d_s1_ssm = nullptr, *d_snap_ssm = nullptr;
        uint16_t *d_s0_mtp = nullptr, *d_s1_mtp = nullptr, *d_snap_mtp = nullptr;
        CHECK_HIP(hipMalloc(&d_s0_idx, slot_idx_bytes));
        CHECK_HIP(hipMalloc(&d_s1_idx, slot_idx_bytes));
        CHECK_HIP(hipMalloc(&d_pool_idx, (size_t)pool_blocks * blk_idx_bytes));
        CHECK_HIP(hipMalloc(&d_s0_kv, slot_kv_bytes));
        CHECK_HIP(hipMalloc(&d_s1_kv, slot_kv_bytes));
        CHECK_HIP(hipMalloc(&d_pool_kv, (size_t)pool_blocks * blk_kv_bytes));
        CHECK_HIP(hipMalloc(&d_s0_ssm, gdp_ssm_bytes));
        CHECK_HIP(hipMalloc(&d_s1_ssm, gdp_ssm_bytes));
        CHECK_HIP(hipMalloc(&d_snap_ssm, gdp_ssm_bytes));
        CHECK_HIP(hipMalloc(&d_s0_mtp, mtp_h_bytes));
        CHECK_HIP(hipMalloc(&d_s1_mtp, mtp_h_bytes));
        CHECK_HIP(hipMalloc(&d_snap_mtp, mtp_h_bytes));

        CHECK_HIP(hipMemcpy(d_s0_idx, h_idx_src.data(), slot_idx_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_s0_kv, h_kv_src.data(), slot_kv_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_s0_ssm, h_ssm_src.data(), gdp_ssm_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_s0_mtp, h_mtp_src.data(), mtp_h_bytes, hipMemcpyHostToDevice));
        CHECK_HIP(hipMemset(d_s1_idx, 0, slot_idx_bytes));
        CHECK_HIP(hipMemset(d_s1_kv, 0, slot_kv_bytes));
        CHECK_HIP(hipMemset(d_s1_ssm, 0, gdp_ssm_bytes));
        CHECK_HIP(hipMemset(d_s1_mtp, 0, mtp_h_bytes));

        hipStream_t st = nullptr;
        CHECK_HIP(hipStreamCreate(&st));
        for (int b = 0; b < n_blocks; ++b) {
            int32_t phys = slot0_blks[(size_t)b];
            CHECK_HIP(hipMemcpyAsync(d_pool_idx + (size_t)phys * blk_idx_bytes,
                                     d_s0_idx + (size_t)b * blk_idx_bytes,
                                     blk_idx_bytes, hipMemcpyDeviceToDevice, st));
            CHECK_HIP(hipMemcpyAsync(d_pool_kv + (size_t)phys * blk_kv_bytes,
                                     d_s0_kv + (size_t)b * blk_kv_bytes,
                                     blk_kv_bytes, hipMemcpyDeviceToDevice, st));
        }
        CHECK_HIP(hipMemcpyAsync(d_snap_ssm, d_s0_ssm, gdp_ssm_bytes, hipMemcpyDeviceToDevice, st));
        CHECK_HIP(hipMemcpyAsync(d_snap_mtp, d_s0_mtp, mtp_h_bytes, hipMemcpyDeviceToDevice, st));
        CHECK_HIP(hipStreamSynchronize(st));

        int32_t pub_sid = pc.publish_prefix(prompt, n_blocks, slot0_blks, sid);
        ink::PrefixMatch m = pc.acquire_prefix(prompt);
        bool match_ok = (pub_sid == sid) && (m.hit_tokens == n_blocks * ink::kKvBlockSize) &&
                        (m.snap_id == sid) && ((int)m.phys_blocks.size() == n_blocks);
        if (match_ok) {
            for (int b = 0; b < n_blocks; ++b) {
                int32_t phys = m.phys_blocks[(size_t)b];
                CHECK_HIP(hipMemcpyAsync(d_s1_idx + (size_t)b * blk_idx_bytes,
                                         d_pool_idx + (size_t)phys * blk_idx_bytes,
                                         blk_idx_bytes, hipMemcpyDeviceToDevice, st));
                CHECK_HIP(hipMemcpyAsync(d_s1_kv + (size_t)b * blk_kv_bytes,
                                         d_pool_kv + (size_t)phys * blk_kv_bytes,
                                         blk_kv_bytes, hipMemcpyDeviceToDevice, st));
            }
            CHECK_HIP(hipMemcpyAsync(d_s1_ssm, d_snap_ssm, gdp_ssm_bytes, hipMemcpyDeviceToDevice, st));
            CHECK_HIP(hipMemcpyAsync(d_s1_mtp, d_snap_mtp, mtp_h_bytes, hipMemcpyDeviceToDevice, st));
            CHECK_HIP(hipStreamSynchronize(st));
        }
        pc.release_snapshot_pin(m.snap_id);

        std::vector<uint8_t> h_idx_dst(slot_idx_bytes);
        std::vector<uint8_t> h_kv_dst(slot_kv_bytes);
        std::vector<float> h_ssm_dst(256u);
        std::vector<uint16_t> h_mtp_dst(128u);
        CHECK_HIP(hipMemcpy(h_idx_dst.data(), d_s1_idx, slot_idx_bytes, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_kv_dst.data(), d_s1_kv, slot_kv_bytes, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_ssm_dst.data(), d_s1_ssm, gdp_ssm_bytes, hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_mtp_dst.data(), d_s1_mtp, mtp_h_bytes, hipMemcpyDeviceToHost));

        bool roundtrip_ok = match_ok &&
                            (h_idx_dst == h_idx_src) &&
                            (h_kv_dst == h_kv_src) &&
                            (h_ssm_dst == h_ssm_src) &&
                            (h_mtp_dst == h_mtp_src);
        check_true("nemochonk_rocm_radix_prefix_snapshot_roundtrip", roundtrip_ok);

        CHECK_HIP(hipStreamDestroy(st));
        CHECK_HIP(hipFree(d_s0_idx)); CHECK_HIP(hipFree(d_s1_idx)); CHECK_HIP(hipFree(d_pool_idx));
        CHECK_HIP(hipFree(d_s0_kv)); CHECK_HIP(hipFree(d_s1_kv)); CHECK_HIP(hipFree(d_pool_kv));
        CHECK_HIP(hipFree(d_s0_ssm)); CHECK_HIP(hipFree(d_s1_ssm)); CHECK_HIP(hipFree(d_snap_ssm));
        CHECK_HIP(hipFree(d_s0_mtp)); CHECK_HIP(hipFree(d_s1_mtp)); CHECK_HIP(hipFree(d_snap_mtp));
    }

    {
        const int B = 4;
        const int C = 64;
        const int Ksz = 4;
        const int state_len = Ksz - 1;
        const int32_t h_slots[B] = {2, 0, 3, 1};
        const int32_t h_lens[B] = {4, 1, 2, 1};
        int32_t h_offsets[B] = {0, 4, 5, 7};
        const int total_rows = 8;

        std::vector<__hip_bfloat16> h_x((size_t)total_rows * C);
        std::vector<__hip_bfloat16> h_w((size_t)C * Ksz);
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_x[i] = __float2bfloat16(0.07f * static_cast<float>((int)(i % 19) - 9));
        }
        for (int c = 0; c < C; ++c) {
            for (int k = 0; k < Ksz; ++k) {
                h_w[(size_t)c * Ksz + k] = __float2bfloat16(0.15f * static_cast<float>(k + 1) - 0.02f * (c % 5));
            }
        }

        std::vector<std::vector<__hip_bfloat16>> h_st_init(B, std::vector<__hip_bfloat16>((size_t)C * state_len));
        for (int s = 0; s < B; ++s) {
            for (size_t i = 0; i < h_st_init[(size_t)s].size(); ++i) {
                h_st_init[(size_t)s][i] = __float2bfloat16(0.05f * static_cast<float>(((int)i + s * 7) % 11 - 5));
            }
        }

        __hip_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_out_rag = nullptr, *d_out_ref = nullptr;
        int32_t *d_sl = nullptr, *d_off = nullptr, *d_len = nullptr;
        CHECK_HIP(hipMalloc(&d_x, h_x.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_w, h_w.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_out_rag, h_x.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_out_ref, h_x.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_sl, B * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_off, B * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_len, B * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sl, h_slots, B * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_off, h_offsets, B * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_len, h_lens, B * sizeof(int32_t), hipMemcpyHostToDevice));

        std::vector<__hip_bfloat16*> d_st_rag(B), d_ck_rag(B), d_st_ref(B), d_ck_ref(B);
        for (int s = 0; s < B; ++s) {
            CHECK_HIP(hipMalloc(&d_st_rag[(size_t)s], (size_t)C * state_len * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_ck_rag[(size_t)s], (size_t)4 * C * state_len * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_st_ref[(size_t)s], (size_t)C * state_len * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMalloc(&d_ck_ref[(size_t)s], (size_t)4 * C * state_len * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMemcpy(d_st_rag[(size_t)s], h_st_init[(size_t)s].data(), (size_t)C * state_len * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_st_ref[(size_t)s], h_st_init[(size_t)s].data(), (size_t)C * state_len * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemset(d_ck_rag[(size_t)s], 0, (size_t)4 * C * state_len * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMemset(d_ck_ref[(size_t)s], 0, (size_t)4 * C * state_len * sizeof(__hip_bfloat16)));
        }
        __hip_bfloat16 **d_st_ptrs = nullptr, **d_ck_ptrs = nullptr;
        CHECK_HIP(hipMalloc(&d_st_ptrs, B * sizeof(__hip_bfloat16*)));
        CHECK_HIP(hipMalloc(&d_ck_ptrs, B * sizeof(__hip_bfloat16*)));
        CHECK_HIP(hipMemcpy(d_st_ptrs, d_st_rag.data(), B * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ck_ptrs, d_ck_rag.data(), B * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));

        ink::launch_nemochonk_gdp_conv1d_silu_ragged_batch(
            d_x, d_w, d_st_ptrs, d_ck_ptrs, d_sl, d_off, d_len, d_out_rag, B, C, Ksz, nullptr);
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            ink::launch_nemochonk_gdp_conv1d_silu(
                d_x + (size_t)h_offsets[b] * C, d_w, d_st_ref[(size_t)sid],
                d_out_ref + (size_t)h_offsets[b] * C, h_lens[b], C, Ksz, nullptr,
                (h_lens[b] > 1) ? d_ck_ref[(size_t)sid] : nullptr);
        }
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_out_rag(h_x.size()), h_out_ref(h_x.size());
        CHECK_HIP(hipMemcpy(h_out_rag.data(), d_out_rag, h_x.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_out_ref.data(), d_out_ref, h_x.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        bool ok = true;
        auto close_f = [](float a, float b, float tol) {
            return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
        };
        for (size_t i = 0; i < h_out_rag.size(); ++i) {
            if (!close_f(__bfloat162float(h_out_rag[i]), __bfloat162float(h_out_ref[i]), 1e-4f)) ok = false;
        }
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            std::vector<__hip_bfloat16> sr((size_t)C * state_len), sf((size_t)C * state_len);
            CHECK_HIP(hipMemcpy(sr.data(), d_st_rag[(size_t)sid], sr.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(sf.data(), d_st_ref[(size_t)sid], sf.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < sr.size(); ++i) {
                if (!close_f(__bfloat162float(sr[i]), __bfloat162float(sf[i]), 1e-4f)) ok = false;
            }
            if (h_lens[b] > 1) {
                std::vector<__hip_bfloat16> cr((size_t)h_lens[b] * C * state_len), cf((size_t)h_lens[b] * C * state_len);
                CHECK_HIP(hipMemcpy(cr.data(), d_ck_rag[(size_t)sid], cr.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(cf.data(), d_ck_ref[(size_t)sid], cf.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
                for (size_t i = 0; i < cr.size(); ++i) {
                    if (!close_f(__bfloat162float(cr[i]), __bfloat162float(cf[i]), 1e-4f)) ok = false;
                }
            }
        }
        check_true("nemochonk_rocm_gdp_conv1d_silu_ragged_batch", ok);

        for (int s = 0; s < B; ++s) {
            CHECK_HIP(hipFree(d_st_rag[(size_t)s])); CHECK_HIP(hipFree(d_ck_rag[(size_t)s]));
            CHECK_HIP(hipFree(d_st_ref[(size_t)s])); CHECK_HIP(hipFree(d_ck_ref[(size_t)s]));
        }
        CHECK_HIP(hipFree(d_st_ptrs)); CHECK_HIP(hipFree(d_ck_ptrs));
        CHECK_HIP(hipFree(d_x)); CHECK_HIP(hipFree(d_w)); CHECK_HIP(hipFree(d_out_rag)); CHECK_HIP(hipFree(d_out_ref));
        CHECK_HIP(hipFree(d_sl)); CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_len));
    }

    {
        const int B = 3;
        const int H = 4;
        const int dk = 128;
        const int dv = 64;
        const int Nh = 2;
        const int32_t h_slots[B] = {1, 2, 0};
        const int32_t h_lens[B] = {3, 1, 2};
        const int32_t h_offsets[B] = {0, 3, 4};
        const int total_rows = 6;

        std::vector<__hip_bfloat16> h_q((size_t)total_rows * H * dk);
        std::vector<__hip_bfloat16> h_k((size_t)total_rows * H * Nh * dk);
        std::vector<__hip_bfloat16> h_v((size_t)total_rows * H * Nh * dv);
        std::vector<__hip_bfloat16> h_dec((size_t)total_rows * H);
        std::vector<__hip_bfloat16> h_beta((size_t)total_rows * H * Nh);
        std::vector<float> h_A(H, -0.3f), h_dt(H, 0.1f);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = __float2bfloat16(0.05f * static_cast<float>((int)(i % 13) - 6));
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = __float2bfloat16(0.04f * static_cast<float>((int)(i % 17) - 8));
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = __float2bfloat16(0.06f * static_cast<float>((int)(i % 11) - 5));
        for (size_t i = 0; i < h_dec.size(); ++i) h_dec[i] = __float2bfloat16(-0.5f + 0.1f * static_cast<float>(i % 7));
        for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = __float2bfloat16(-0.2f + 0.15f * static_cast<float>(i % 5));

        const size_t ssm_elems = (size_t)H * dv * dk;
        std::vector<std::vector<float>> h_ssm_init(B, std::vector<float>(ssm_elems));
        for (int s = 0; s < B; ++s) {
            for (size_t i = 0; i < ssm_elems; ++i) {
                h_ssm_init[(size_t)s][i] = 0.01f * static_cast<float>(((int)i + s * 13) % 9 - 4);
            }
        }

        __hip_bfloat16 *dq = nullptr, *dk_p = nullptr, *dv_p = nullptr, *ddec = nullptr, *dbeta = nullptr;
        __hip_bfloat16 *dout_rag = nullptr, *dout_ref = nullptr;
        float *dA = nullptr, *ddt = nullptr;
        int32_t *d_sl = nullptr, *d_off = nullptr, *d_len = nullptr;
        CHECK_HIP(hipMalloc(&dq, h_q.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dk_p, h_k.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dv_p, h_v.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&ddec, h_dec.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dbeta, h_beta.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dout_rag, (size_t)total_rows * H * dv * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dout_ref, (size_t)total_rows * H * dv * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&dA, H * sizeof(float)));
        CHECK_HIP(hipMalloc(&ddt, H * sizeof(float)));
        CHECK_HIP(hipMalloc(&d_sl, B * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_off, B * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_len, B * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(dq, h_q.data(), h_q.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dk_p, h_k.data(), h_k.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dv_p, h_v.data(), h_v.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddec, h_dec.data(), h_dec.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dbeta, h_beta.data(), h_beta.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(dA, h_A.data(), H * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(ddt, h_dt.data(), H * sizeof(float), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sl, h_slots, B * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_off, h_offsets, B * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_len, h_lens, B * sizeof(int32_t), hipMemcpyHostToDevice));

        std::vector<float*> d_ssm_rag(B), d_ck_rag(B), d_ssm_ref(B), d_ck_ref(B);
        for (int s = 0; s < B; ++s) {
            CHECK_HIP(hipMalloc(&d_ssm_rag[(size_t)s], ssm_elems * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_ck_rag[(size_t)s], (size_t)3 * ssm_elems * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_ssm_ref[(size_t)s], ssm_elems * sizeof(float)));
            CHECK_HIP(hipMalloc(&d_ck_ref[(size_t)s], (size_t)3 * ssm_elems * sizeof(float)));
            CHECK_HIP(hipMemcpy(d_ssm_rag[(size_t)s], h_ssm_init[(size_t)s].data(), ssm_elems * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemcpy(d_ssm_ref[(size_t)s], h_ssm_init[(size_t)s].data(), ssm_elems * sizeof(float), hipMemcpyHostToDevice));
            CHECK_HIP(hipMemset(d_ck_rag[(size_t)s], 0, (size_t)3 * ssm_elems * sizeof(float)));
            CHECK_HIP(hipMemset(d_ck_ref[(size_t)s], 0, (size_t)3 * ssm_elems * sizeof(float)));
        }
        float **d_ssm_ptrs = nullptr, **d_ck_ptrs = nullptr;
        CHECK_HIP(hipMalloc(&d_ssm_ptrs, B * sizeof(float*)));
        CHECK_HIP(hipMalloc(&d_ck_ptrs, B * sizeof(float*)));
        CHECK_HIP(hipMemcpy(d_ssm_ptrs, d_ssm_rag.data(), B * sizeof(float*), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_ck_ptrs, d_ck_rag.data(), B * sizeof(float*), hipMemcpyHostToDevice));

        ink::launch_nemochonk_gdp_recurrence_ragged_batch(
            dq, dk_p, dv_p, ddec, dbeta, dA, ddt, d_ssm_ptrs, d_ck_ptrs,
            d_sl, d_off, d_len, dout_rag, B, H, dk, dv, Nh, false, 0.0f, nullptr);
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            int off = h_offsets[b];
            ink::launch_nemochonk_gdp_recurrence(
                dq + (size_t)off * H * dk,
                dk_p + (size_t)off * H * Nh * dk,
                dv_p + (size_t)off * H * Nh * dv,
                ddec + (size_t)off * H,
                dbeta + (size_t)off * H * Nh,
                dA, ddt, d_ssm_ref[(size_t)sid],
                dout_ref + (size_t)off * H * dv,
                h_lens[b], H, dk, dv, Nh, false, 0.0f, nullptr,
                (h_lens[b] > 1) ? d_ck_ref[(size_t)sid] : nullptr);
        }
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_out_rag((size_t)total_rows * H * dv), h_out_ref((size_t)total_rows * H * dv);
        CHECK_HIP(hipMemcpy(h_out_rag.data(), dout_rag, h_out_rag.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_out_ref.data(), dout_ref, h_out_ref.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        bool ok = true;
        auto close_f = [](float a, float b, float tol) {
            return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
        };
        for (size_t i = 0; i < h_out_rag.size(); ++i) {
            if (!close_f(__bfloat162float(h_out_rag[i]), __bfloat162float(h_out_ref[i]), 1e-3f)) ok = false;
        }
        for (int b = 0; b < B; ++b) {
            int sid = h_slots[b];
            std::vector<float> sr(ssm_elems), sf(ssm_elems);
            CHECK_HIP(hipMemcpy(sr.data(), d_ssm_rag[(size_t)sid], ssm_elems * sizeof(float), hipMemcpyDeviceToHost));
            CHECK_HIP(hipMemcpy(sf.data(), d_ssm_ref[(size_t)sid], ssm_elems * sizeof(float), hipMemcpyDeviceToHost));
            for (size_t i = 0; i < ssm_elems; ++i) {
                if (!close_f(sr[i], sf[i], 1e-4f)) ok = false;
            }
            if (h_lens[b] > 1) {
                std::vector<float> cr((size_t)h_lens[b] * ssm_elems), cf((size_t)h_lens[b] * ssm_elems);
                CHECK_HIP(hipMemcpy(cr.data(), d_ck_rag[(size_t)sid], cr.size() * sizeof(float), hipMemcpyDeviceToHost));
                CHECK_HIP(hipMemcpy(cf.data(), d_ck_ref[(size_t)sid], cf.size() * sizeof(float), hipMemcpyDeviceToHost));
                for (size_t i = 0; i < cr.size(); ++i) {
                    if (!close_f(cr[i], cf[i], 1e-4f)) ok = false;
                }
            }
        }
        check_true("nemochonk_rocm_gdp_recurrence_ragged_batch", ok);

        for (int s = 0; s < B; ++s) {
            CHECK_HIP(hipFree(d_ssm_rag[(size_t)s])); CHECK_HIP(hipFree(d_ck_rag[(size_t)s]));
            CHECK_HIP(hipFree(d_ssm_ref[(size_t)s])); CHECK_HIP(hipFree(d_ck_ref[(size_t)s]));
        }
        CHECK_HIP(hipFree(d_ssm_ptrs)); CHECK_HIP(hipFree(d_ck_ptrs));
        CHECK_HIP(hipFree(dq)); CHECK_HIP(hipFree(dk_p)); CHECK_HIP(hipFree(dv_p));
        CHECK_HIP(hipFree(ddec)); CHECK_HIP(hipFree(dbeta));
        CHECK_HIP(hipFree(dout_rag)); CHECK_HIP(hipFree(dout_ref));
        CHECK_HIP(hipFree(dA)); CHECK_HIP(hipFree(ddt));
        CHECK_HIP(hipFree(d_sl)); CHECK_HIP(hipFree(d_off)); CHECK_HIP(hipFree(d_len));
    }

    {
        const int B = 3;
        const int D = 64;
        const int cap = 8;
        const int32_t h_slots[B] = {0, 1, 2};
        const int32_t h_widx[B] = {2, -1, 5};
        std::vector<__hip_bfloat16> h_taps((size_t)B * 3u * D);
        std::vector<__hip_bfloat16> h_final((size_t)B * D);
        for (int b = 0; b < B; ++b) {
            for (int d = 0; d < D; ++d) {
                h_taps[(size_t)b * 3u * D + d] = __float2bfloat16(1.0f + b * 10.0f + 0.01f * d);
                h_taps[(size_t)b * 3u * D + D + d] = __float2bfloat16(2.0f + b * 10.0f + 0.01f * d);
                h_final[(size_t)b * D + d] = __float2bfloat16(3.0f + b * 10.0f + 0.01f * d);
            }
        }
        __hip_bfloat16 *d_taps = nullptr, *d_final = nullptr, *d_ext = nullptr;
        int32_t *d_sl = nullptr, *d_widx = nullptr;
        CHECK_HIP(hipMalloc(&d_taps, h_taps.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_final, h_final.size() * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_ext, (size_t)2 * D * sizeof(__hip_bfloat16)));
        CHECK_HIP(hipMalloc(&d_sl, B * sizeof(int32_t)));
        CHECK_HIP(hipMalloc(&d_widx, B * sizeof(int32_t)));
        CHECK_HIP(hipMemcpy(d_taps, h_taps.data(), h_taps.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_final, h_final.data(), h_final.size() * sizeof(__hip_bfloat16), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_sl, h_slots, B * sizeof(int32_t), hipMemcpyHostToDevice));
        CHECK_HIP(hipMemcpy(d_widx, h_widx, B * sizeof(int32_t), hipMemcpyHostToDevice));

        std::vector<__hip_bfloat16*> d_rings(B);
        for (int s = 0; s < B; ++s) {
            CHECK_HIP(hipMalloc(&d_rings[(size_t)s], (size_t)cap * 3u * D * sizeof(__hip_bfloat16)));
            CHECK_HIP(hipMemset(d_rings[(size_t)s], 0, (size_t)cap * 3u * D * sizeof(__hip_bfloat16)));
        }
        __hip_bfloat16** d_ring_ptrs = nullptr;
        CHECK_HIP(hipMalloc(&d_ring_ptrs, B * sizeof(__hip_bfloat16*)));
        CHECK_HIP(hipMemcpy(d_ring_ptrs, d_rings.data(), B * sizeof(__hip_bfloat16*), hipMemcpyHostToDevice));

        ink::launch_nemochonk_mtp_tap_ring_push_batch(
            d_taps, d_final, d_ring_ptrs, d_sl, d_widx, B, D, true, nullptr);
        ink::launch_nemochonk_mtp_tap_ring_extract_h(d_rings[0], d_ext, 2, 1, D, true, nullptr);
        ink::launch_nemochonk_mtp_tap_ring_extract_h(d_rings[2], d_ext + D, 5, 1, D, true, nullptr);
        CHECK_HIP(hipDeviceSynchronize());

        std::vector<__hip_bfloat16> h_ext((size_t)2 * D);
        std::vector<__hip_bfloat16> h_r0((size_t)cap * 3u * D), h_r1((size_t)cap * 3u * D);
        CHECK_HIP(hipMemcpy(h_ext.data(), d_ext, h_ext.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_r0.data(), d_rings[0], h_r0.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        CHECK_HIP(hipMemcpy(h_r1.data(), d_rings[1], h_r1.size() * sizeof(__hip_bfloat16), hipMemcpyDeviceToHost));
        bool ok = true;
        auto close_f = [](float a, float b, float tol) {
            return std::isfinite(a) && std::isfinite(b) && std::fabs(a - b) <= tol;
        };
        for (int d = 0; d < D; ++d) {
            if (!close_f(__bfloat162float(h_r0[(size_t)2 * 3u * D + d]), __bfloat162float(h_taps[d]), 1e-4f)) ok = false;
            if (!close_f(__bfloat162float(h_r0[(size_t)2 * 3u * D + D + d]), __bfloat162float(h_taps[D + d]), 1e-4f)) ok = false;
            if (!close_f(__bfloat162float(h_ext[d]), __bfloat162float(h_final[d]), 1e-4f)) ok = false;
            if (!close_f(__bfloat162float(h_ext[D + d]), __bfloat162float(h_final[2 * D + d]), 1e-4f)) ok = false;
        }
        for (size_t i = 0; i < h_r1.size(); ++i) {
            if (__bfloat162float(h_r1[i]) != 0.0f) ok = false;
        }
        check_true("nemochonk_rocm_mtp_tap_ring_push_and_extract", ok);

        for (int s = 0; s < B; ++s) CHECK_HIP(hipFree(d_rings[(size_t)s]));
        CHECK_HIP(hipFree(d_ring_ptrs));
        CHECK_HIP(hipFree(d_taps)); CHECK_HIP(hipFree(d_final)); CHECK_HIP(hipFree(d_ext));
        CHECK_HIP(hipFree(d_sl)); CHECK_HIP(hipFree(d_widx));
    }

    printf("=== Summary: %d PASS, %d FAIL ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
