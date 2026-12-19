#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

constant float kQ4E2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Symmetric 2-bit Lloyd-Max Gaussian optimal reconstruction levels (group_size=32, FP8 E4M3 scale)
constant float kQ4Q2LmLut[4] = {
    -1.5104f, -0.4528f, 0.4528f, 1.5104f
};

// Symmetric 3-bit Lloyd-Max Gaussian optimal reconstruction levels (Max 1960, group_size=32, FP8 E4M3 scale)
constant float kQ4Q3LmLut[8] = {
    -2.151946f, -1.343909f, -0.756005f, -0.245094f,
     0.245094f,  0.756005f,  1.343909f,  2.151946f
};

constant float kQ4E4M3Lut[256] = {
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
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

inline float q4_fp8_e4m3_to_f32(uchar b) {
    return kQ4E4M3Lut[b];
}

inline float4 q4_fp8_lut4(uchar4 w, float sc) {
    return float4(kQ4E4M3Lut[w.x], kQ4E4M3Lut[w.y], kQ4E4M3Lut[w.z], kQ4E4M3Lut[w.w]) * sc;
}

inline float q4_fp8_dot4(uchar4 w, float4 x) {
    return fma(kQ4E4M3Lut[w.x], x.x,
           fma(kQ4E4M3Lut[w.y], x.y,
           fma(kQ4E4M3Lut[w.z], x.z,
               kQ4E4M3Lut[w.w] * x.w)));
}

inline float q4_fp8_dot16(uint4 w16, float4 x0, float4 x1, float4 x2, float4 x3) {
    return q4_fp8_dot4(as_type<uchar4>(w16.x), x0)
         + q4_fp8_dot4(as_type<uchar4>(w16.y), x1)
         + q4_fp8_dot4(as_type<uchar4>(w16.z), x2)
         + q4_fp8_dot4(as_type<uchar4>(w16.w), x3);
}

inline void q4_fp8_dequant16_half(device const uchar4* wp, float sc, threadgroup half4* bdst) {
    uint4 raw = *reinterpret_cast<device const uint4*>(wp);
    bdst[0] = half4(q4_fp8_lut4(as_type<uchar4>(raw.x), sc));
    bdst[1] = half4(q4_fp8_lut4(as_type<uchar4>(raw.y), sc));
    bdst[2] = half4(q4_fp8_lut4(as_type<uchar4>(raw.z), sc));
    bdst[3] = half4(q4_fp8_lut4(as_type<uchar4>(raw.w), sc));
}

inline float q4_e2m1_to_f32(uint nib) {
    return kQ4E2M1Lut[nib & 0xFu];
}

inline float q4_q2_to_f32(uint code) {
    return kQ4Q2LmLut[code & 3u];
}

inline float q4_q2_dot16(uint w32, float4 v0, float4 v1, float4 v2, float4 v3) {
    float4 f0 = float4(kQ4Q2LmLut[w32 & 3u],         kQ4Q2LmLut[(w32 >> 2) & 3u],
                       kQ4Q2LmLut[(w32 >> 4) & 3u],  kQ4Q2LmLut[(w32 >> 6) & 3u]);
    float4 f1 = float4(kQ4Q2LmLut[(w32 >> 8) & 3u],  kQ4Q2LmLut[(w32 >> 10) & 3u],
                       kQ4Q2LmLut[(w32 >> 12) & 3u], kQ4Q2LmLut[(w32 >> 14) & 3u]);
    float4 f2 = float4(kQ4Q2LmLut[(w32 >> 16) & 3u], kQ4Q2LmLut[(w32 >> 18) & 3u],
                       kQ4Q2LmLut[(w32 >> 20) & 3u], kQ4Q2LmLut[(w32 >> 22) & 3u]);
    float4 f3 = float4(kQ4Q2LmLut[(w32 >> 24) & 3u], kQ4Q2LmLut[(w32 >> 26) & 3u],
                       kQ4Q2LmLut[(w32 >> 28) & 3u], kQ4Q2LmLut[(w32 >> 30) & 3u]);
    return dot(f0, v0) + dot(f1, v1) + dot(f2, v2) + dot(f3, v3);
}

// Dot product of 16 x 3-bit codes (packed little-endian in 48 bits: lo=bits 0..31, hi=bits 32..47)
// against 16 floats (v0..v3).
inline float q4_q3_dot16(uint lo, uint hi, float4 v0, float4 v1, float4 v2, float4 v3) {
    float4 f0 = float4(kQ4Q3LmLut[lo & 7u],         kQ4Q3LmLut[(lo >> 3) & 7u],
                       kQ4Q3LmLut[(lo >> 6) & 7u],  kQ4Q3LmLut[(lo >> 9) & 7u]);
    float4 f1 = float4(kQ4Q3LmLut[(lo >> 12) & 7u], kQ4Q3LmLut[(lo >> 15) & 7u],
                       kQ4Q3LmLut[(lo >> 18) & 7u], kQ4Q3LmLut[(lo >> 21) & 7u]);
    uint c10 = ((lo >> 30) & 3u) | ((hi & 1u) << 2);
    float4 f2 = float4(kQ4Q3LmLut[(lo >> 24) & 7u], kQ4Q3LmLut[(lo >> 27) & 7u],
                       kQ4Q3LmLut[c10],             kQ4Q3LmLut[(hi >> 1) & 7u]);
    float4 f3 = float4(kQ4Q3LmLut[(hi >> 4) & 7u],  kQ4Q3LmLut[(hi >> 7) & 7u],
                       kQ4Q3LmLut[(hi >> 10) & 7u], kQ4Q3LmLut[(hi >> 13) & 7u]);
    return dot(f0, v0) + dot(f1, v1) + dot(f2, v2) + dot(f3, v3);
}

inline float q4_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float q4_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float q4_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float q4_tg_reduce_sum(float v, uint tid, uint tg_size, threadgroup float* sm) {
    uint lane = tid & 31u;
    uint wid = tid >> 5;
    v = simd_sum(v);
    if (lane == 0u) sm[wid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = (tg_size + 31u) >> 5;
    float acc = (tid < nw) ? sm[lane] : 0.0f;
    if (wid == 0u) acc = simd_sum(acc);
    if (tid == 0u) sm[0] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = sm[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline void q4_apply_rope_pair(thread float& x0, thread float& x1, uint pair_idx, uint pos, uint rotary_dim, float rope_theta) {
    float freq = pow(rope_theta, -2.0f * float(pair_idx) / float(rotary_dim));
    float ang = float(pos) * freq;
    float c = cos(ang);
    float s = sin(ang);
    float r0 = x0 * c - x1 * s;
    float r1 = x1 * c + x0 * s;
    x0 = r0;
    x1 = r1;
}

// ---------------------------------------------------------------------------
// 0. Embedding & Utility Kernels
// ---------------------------------------------------------------------------
struct Q4EmbedParams {
    uint T;
    uint D;
};

kernel void qwen4_embed_kernel(
    device const bfloat* embed_w [[buffer(0)]],
    device const int* tokens     [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant Q4EmbedParams& p    [[buffer(3)]],
    uint gid                     [[thread_position_in_grid]])
{
    uint total = p.T * p.D;
    if (gid >= total) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    int tok = tokens[t];
    out[gid] = embed_w[long(tok) * long(p.D) + long(d)];
}

struct Q4EmbedNvfp4Params {
    uint T;
    uint D;
    float gscale;
};

kernel void qwen4_embed_nvfp4_kernel(
    device const uchar* embed_w  [[buffer(0)]],
    device const uchar* embed_sc [[buffer(1)]],
    device const int* tokens     [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant Q4EmbedNvfp4Params& p [[buffer(4)]],
    uint gid                     [[thread_position_in_grid]])
{
    uint total = p.T * p.D;
    if (gid >= total) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    int tok = tokens[t];
    long row_w = long(tok) * long(p.D >> 1);
    long row_sc = long(tok) * long(p.D >> 4);
    uchar packed = embed_w[row_w + long(d >> 1)];
    uint nib = ((d & 1u) == 0u) ? (uint(packed) & 0xFu) : ((uint(packed) >> 4) & 0xFu);
    float sc = q4_fp8_e4m3_to_f32(embed_sc[row_sc + long(d >> 4)]) * p.gscale;
    out[gid] = bfloat(q4_e2m1_to_f32(nib) * sc);
}

struct Q4LinearNvfp4Params {
    uint M;
    uint N;
    uint K;
    uint out_fp32;
    float gscale;
};

// Grid: ((N + 3) / 4, M), TG: 128 (4 simdgroups, 1 simdgroup per output row)
kernel void qwen4_linear_nvfp4_kernel(
    device const bfloat* X       [[buffer(0)]],
    device const uchar* W        [[buffer(1)]],
    device const uchar* W_sc     [[buffer(2)]],
    device bfloat* Y_bf          [[buffer(3)]],
    device float* Y_f32          [[buffer(4)]],
    constant Q4LinearNvfp4Params& p [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + sg_id;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;

    long w_stride_row = long(p.K >> 1);
    long sc_stride_row = long(p.K >> 4);
    device const uint2* w2 = reinterpret_cast<device const uint2*>(W + long(n) * w_stride_row);
    device const uchar* wsc = W_sc + long(n) * sc_stride_row;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X + long(m) * long(p.K));

    uint num_groups = p.K >> 4;
    float acc = 0.0f;
    for (uint g = lane; g < num_groups; g += 32u) {
        float sc = q4_fp8_e4m3_to_f32(wsc[g]);
        uint2 bw = w2[g];
        float4 xv0 = float4(x4[g * 4u + 0u]);
        float4 xv1 = float4(x4[g * 4u + 1u]);
        float4 xv2 = float4(x4[g * 4u + 2u]);
        float4 xv3 = float4(x4[g * 4u + 3u]);

        uint w0 = bw.x;
        float ld = xv0.x * q4_e2m1_to_f32(w0 & 0xFu)        + xv0.y * q4_e2m1_to_f32((w0 >> 4) & 0xFu)
                 + xv0.z * q4_e2m1_to_f32((w0 >> 8) & 0xFu)  + xv0.w * q4_e2m1_to_f32((w0 >> 12) & 0xFu)
                 + xv1.x * q4_e2m1_to_f32((w0 >> 16) & 0xFu) + xv1.y * q4_e2m1_to_f32((w0 >> 20) & 0xFu)
                 + xv1.z * q4_e2m1_to_f32((w0 >> 24) & 0xFu) + xv1.w * q4_e2m1_to_f32((w0 >> 28) & 0xFu);
        uint w1 = bw.y;
        ld += xv2.x * q4_e2m1_to_f32(w1 & 0xFu)        + xv2.y * q4_e2m1_to_f32((w1 >> 4) & 0xFu)
            + xv2.z * q4_e2m1_to_f32((w1 >> 8) & 0xFu)  + xv2.w * q4_e2m1_to_f32((w1 >> 12) & 0xFu)
            + xv3.x * q4_e2m1_to_f32((w1 >> 16) & 0xFu) + xv3.y * q4_e2m1_to_f32((w1 >> 20) & 0xFu)
            + xv3.z * q4_e2m1_to_f32((w1 >> 24) & 0xFu) + xv3.w * q4_e2m1_to_f32((w1 >> 28) & 0xFu);
        acc = fma(ld, sc, acc);
    }
    acc = simd_sum(acc) * p.gscale;
    if (lane == 0u) {
        long idx = long(m) * long(p.N) + long(n);
        if (p.out_fp32 != 0u) {
            Y_f32[idx] = acc;
        } else {
            Y_bf[idx] = bfloat(acc);
        }
    }
}

inline float q4_lin_nvfp4_dot16(uint2 bw, float4 xv0, float4 xv1, float4 xv2, float4 xv3) {
    uint w0 = bw.x;
    uint w1 = bw.y;
    float4 f0 = float4(kQ4E2M1Lut[w0 & 0xFu],         kQ4E2M1Lut[(w0 >> 4u) & 0xFu],
                       kQ4E2M1Lut[(w0 >> 8u) & 0xFu],  kQ4E2M1Lut[(w0 >> 12u) & 0xFu]);
    float4 f1 = float4(kQ4E2M1Lut[(w0 >> 16u) & 0xFu], kQ4E2M1Lut[(w0 >> 20u) & 0xFu],
                       kQ4E2M1Lut[(w0 >> 24u) & 0xFu], kQ4E2M1Lut[(w0 >> 28u) & 0xFu]);
    float4 f2 = float4(kQ4E2M1Lut[w1 & 0xFu],         kQ4E2M1Lut[(w1 >> 4u) & 0xFu],
                       kQ4E2M1Lut[(w1 >> 8u) & 0xFu],  kQ4E2M1Lut[(w1 >> 12u) & 0xFu]);
    float4 f3 = float4(kQ4E2M1Lut[(w1 >> 16u) & 0xFu], kQ4E2M1Lut[(w1 >> 20u) & 0xFu],
                       kQ4E2M1Lut[(w1 >> 24u) & 0xFu], kQ4E2M1Lut[(w1 >> 28u) & 0xFu]);
    return dot(f0, xv0) + dot(f1, xv1) + dot(f2, xv2) + dot(f3, xv3);
}

kernel void qwen4_linear_nvfp4_gemv4_kernel(
    device const bfloat* X          [[buffer(0)]],
    device const uchar* W           [[buffer(1)]],
    device const uchar* W_sc        [[buffer(2)]],
    device bfloat* Y_bf             [[buffer(3)]],
    device float* Y_f32             [[buffer(4)]],
    constant Q4LinearNvfp4Params& p [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 16u + sg_id * 4u;
    uint m = tgid.y;
    if (n0 >= p.N || m >= p.M) return;

    long w_stride = long(p.K >> 1u);
    long sc_stride = long(p.K >> 4u);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X + long(m) * long(p.K));

    bool ok1 = (n0 + 1u) < p.N;
    bool ok2 = (n0 + 2u) < p.N;
    bool ok3 = (n0 + 3u) < p.N;

    device const uint2* w2_0 = reinterpret_cast<device const uint2*>(W + long(n0) * w_stride);
    device const uint2* w2_1 = ok1 ? reinterpret_cast<device const uint2*>(W + long(n0 + 1u) * w_stride) : w2_0;
    device const uint2* w2_2 = ok2 ? reinterpret_cast<device const uint2*>(W + long(n0 + 2u) * w_stride) : w2_0;
    device const uint2* w2_3 = ok3 ? reinterpret_cast<device const uint2*>(W + long(n0 + 3u) * w_stride) : w2_0;

    device const uchar* sc_0 = W_sc + long(n0) * sc_stride;
    device const uchar* sc_1 = ok1 ? (W_sc + long(n0 + 1u) * sc_stride) : sc_0;
    device const uchar* sc_2 = ok2 ? (W_sc + long(n0 + 2u) * sc_stride) : sc_0;
    device const uchar* sc_3 = ok3 ? (W_sc + long(n0 + 3u) * sc_stride) : sc_0;

    uint num_groups = p.K >> 4u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint g = lane; g < num_groups; g += 32u) {
        float4 xv0 = float4(x4[g * 4u + 0u]);
        float4 xv1 = float4(x4[g * 4u + 1u]);
        float4 xv2 = float4(x4[g * 4u + 2u]);
        float4 xv3 = float4(x4[g * 4u + 3u]);

        acc0 = fma(q4_lin_nvfp4_dot16(w2_0[g], xv0, xv1, xv2, xv3), q4_fp8_e4m3_to_f32(sc_0[g]), acc0);
        if (ok1) acc1 = fma(q4_lin_nvfp4_dot16(w2_1[g], xv0, xv1, xv2, xv3), q4_fp8_e4m3_to_f32(sc_1[g]), acc1);
        if (ok2) acc2 = fma(q4_lin_nvfp4_dot16(w2_2[g], xv0, xv1, xv2, xv3), q4_fp8_e4m3_to_f32(sc_2[g]), acc2);
        if (ok3) acc3 = fma(q4_lin_nvfp4_dot16(w2_3[g], xv0, xv1, xv2, xv3), q4_fp8_e4m3_to_f32(sc_3[g]), acc3);
    }

    acc0 = simd_sum(acc0) * p.gscale;
    acc1 = simd_sum(acc1) * p.gscale;
    acc2 = simd_sum(acc2) * p.gscale;
    acc3 = simd_sum(acc3) * p.gscale;

    if (lane == 0u) {
        long base = long(m) * long(p.N) + long(n0);
        if (p.out_fp32 != 0u) {
            Y_f32[base] = acc0;
            if (ok1) Y_f32[base + 1] = acc1;
            if (ok2) Y_f32[base + 2] = acc2;
            if (ok3) Y_f32[base + 3] = acc3;
        } else {
            Y_bf[base] = bfloat(acc0);
            if (ok1) Y_bf[base + 1] = bfloat(acc1);
            if (ok2) Y_bf[base + 2] = bfloat(acc2);
            if (ok3) Y_bf[base + 3] = bfloat(acc3);
        }
    }
}

#if __METAL_VERSION__ >= 400
kernel void qwen4_linear_nvfp4_mpp64_kernel(
    device const bfloat* X          [[buffer(0)]],
    device const uchar* W           [[buffer(1)]],
    device const uchar* W_sc        [[buffer(2)]],
    device bfloat* Y_bf             [[buffer(3)]],
    device float* Y_f32             [[buffer(4)]],
    constant Q4LinearNvfp4Params& p [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

    uint a_r = tid >> 2u;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;

    long w_stride = long(p.K >> 1u);
    long sc_stride = long(p.K >> 4u);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gm = m0 + a_r;
        uint gk = k0 + a_c;
        threadgroup half4* dst_a = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
        if (gm < p.M && gk < p.K) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(X + long(gm) * long(p.K) + long(gk));
            dst_a[0] = half4(xp[0]);
            dst_a[1] = half4(xp[1]);
            dst_a[2] = half4(xp[2]);
            dst_a[3] = half4(xp[3]);
        } else {
            dst_a[0] = half4(0.0h);
            dst_a[1] = half4(0.0h);
            dst_a[2] = half4(0.0h);
            dst_a[3] = half4(0.0h);
        }

        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup half4* dst_b = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
            if (gn < p.N && b_gk < p.K) {
                uint g = b_gk >> 4u;
                half sc = half(q4_fp8_e4m3_to_f32(W_sc[long(gn) * sc_stride + long(g)]) * p.gscale);
                uint2 bw = reinterpret_cast<device const uint2*>(W + long(gn) * w_stride)[g];
                uint w0 = bw.x;
                uint w1 = bw.y;
                dst_b[0] = half4(half(kQ4E2M1Lut[w0 & 0xFu]),         half(kQ4E2M1Lut[(w0 >> 4u) & 0xFu]),
                                 half(kQ4E2M1Lut[(w0 >> 8u) & 0xFu]),  half(kQ4E2M1Lut[(w0 >> 12u) & 0xFu])) * sc;
                dst_b[1] = half4(half(kQ4E2M1Lut[(w0 >> 16u) & 0xFu]), half(kQ4E2M1Lut[(w0 >> 20u) & 0xFu]),
                                 half(kQ4E2M1Lut[(w0 >> 24u) & 0xFu]), half(kQ4E2M1Lut[(w0 >> 28u) & 0xFu])) * sc;
                dst_b[2] = half4(half(kQ4E2M1Lut[w1 & 0xFu]),         half(kQ4E2M1Lut[(w1 >> 4u) & 0xFu]),
                                 half(kQ4E2M1Lut[(w1 >> 8u) & 0xFu]),  half(kQ4E2M1Lut[(w1 >> 12u) & 0xFu])) * sc;
                dst_b[3] = half4(half(kQ4E2M1Lut[(w1 >> 16u) & 0xFu]), half(kQ4E2M1Lut[(w1 >> 20u) & 0xFu]),
                                 half(kQ4E2M1Lut[(w1 >> 24u) & 0xFu]), half(kQ4E2M1Lut[(w1 >> 28u) & 0xFu])) * sc;
            } else {
                dst_b[0] = half4(0.0h);
                dst_b[1] = half4(0.0h);
                dst_b[2] = half4(0.0h);
                dst_b[3] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gn = n0 + uint(idx[0]);
            uint gm = m0 + uint(idx[1]);
            if (gm < p.M && gn < p.N) {
                float val = cOut[i];
                long off = long(gm) * long(p.N) + long(gn);
                if (p.out_fp32 != 0u) {
                    Y_f32[off] = val;
                } else {
                    Y_bf[off] = bfloat(val);
                }
            }
        }
    }
}
#endif

struct Q4QuantNvfp4Params {
    uint N;
    uint K;
    float gscale;
};

inline uchar q4_f32_to_fp8_e4m3_pos(float v) {
    if (v <= 0.0f) return uchar(0);
    if (v >= 448.0f) return uchar(126);
    uint lo = 0u;
    uint hi = 126u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (kQ4E4M3Lut[mid] < v) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo > 0u && (v - kQ4E4M3Lut[lo - 1u]) < (kQ4E4M3Lut[lo] - v)) {
        return uchar(lo - 1u);
    }
    return uchar(lo);
}

inline uint q4_f32_to_e2m1_nib(float v) {
    uint sign = (v < 0.0f) ? 8u : 0u;
    float a = fabs(v);
    uint mag = (a < 0.25f) ? 0u :
               (a < 0.75f) ? 1u :
               (a < 1.25f) ? 2u :
               (a < 1.75f) ? 3u :
               (a < 2.5f)  ? 4u :
               (a < 3.5f)  ? 5u :
               (a < 5.0f)  ? 6u : 7u;
    return sign | mag;
}

kernel void qwen4_quant_bf16_to_nvfp4_kernel(
    device const bfloat* W_bf     [[buffer(0)]],
    device uchar* W_q             [[buffer(1)]],
    device uchar* W_sc            [[buffer(2)]],
    constant Q4QuantNvfp4Params& p [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint g = gid.x;
    uint n = gid.y;
    uint num_groups = p.K >> 4u;
    if (g >= num_groups || n >= p.N) return;

    device const bfloat* row = W_bf + long(n) * long(p.K) + long(g << 4u);
    float vals[16];
    float amax = 0.0f;
    for (uint i = 0u; i < 16u; ++i) {
        float v = float(row[i]);
        vals[i] = v;
        amax = max(amax, fabs(v));
    }

    float target_sc = (p.gscale > 0.0f) ? ((amax / 6.0f) / p.gscale) : 0.0f;
    uchar sc_code = q4_f32_to_fp8_e4m3_pos(target_sc);
    W_sc[long(n) * long(num_groups) + long(g)] = sc_code;

    float actual_sc = kQ4E4M3Lut[sc_code] * p.gscale;
    float inv_sc = (actual_sc > 0.0f) ? (1.0f / actual_sc) : 0.0f;

    device uchar* out_b = W_q + long(n) * long(p.K >> 1u) + long(g << 3u);
    for (uint i = 0u; i < 8u; ++i) {
        uint n0 = q4_f32_to_e2m1_nib(vals[i * 2u + 0u] * inv_sc);
        uint n1 = q4_f32_to_e2m1_nib(vals[i * 2u + 1u] * inv_sc);
        out_b[i] = uchar((n1 << 4u) | n0);
    }
}

struct Q4GatherRowsParams {
    uint B;
    uint D;
};

kernel void qwen4_gather_rows_bf16_kernel(
    device const bfloat* X        [[buffer(0)]],
    device const uint* row_idx    [[buffer(1)]],
    device bfloat* Y              [[buffer(2)]],
    constant Q4GatherRowsParams& p [[buffer(3)]],
    uint2 gid                     [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint b = gid.y;
    if (d >= p.D || b >= p.B) return;
    uint src_row = row_idx[b];
    Y[long(b) * long(p.D) + long(d)] = X[long(src_row) * long(p.D) + long(d)];
}

struct Q4ElemParams {
    uint n;
};

kernel void qwen4_bf16_add_inplace_kernel(
    device bfloat* dst        [[buffer(0)]],
    device const bfloat* src  [[buffer(1)]],
    constant Q4ElemParams& p  [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid < p.n) {
        dst[gid] = bfloat(float(dst[gid]) + float(src[gid]));
    }
}

kernel void qwen4_bf16_to_f32_kernel(
    device const bfloat* src  [[buffer(0)]],
    device float* dst         [[buffer(1)]],
    constant Q4ElemParams& p  [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid < p.n) {
        dst[gid] = float(src[gid]);
    }
}

// ---------------------------------------------------------------------------
// 1. Gemma-style (1 + w) Grouped RMSNorm & 1-centered Gated RMSNorm
// ---------------------------------------------------------------------------
struct Q4RmsNormParams {
    uint total_dim;
    uint group_size;
    float eps;
};

kernel void qwen4_rmsnorm_kernel(
    device const bfloat* x      [[buffer(0)]],
    device const bfloat* w      [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    constant Q4RmsNormParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]])
{
    uint num_groups = p.total_dim / p.group_size;
    uint row = tgid / num_groups;
    uint g = tgid % num_groups;
    long base = long(row) * long(p.total_dim) + long(g) * long(p.group_size);
    long wbase = long(g) * long(p.group_size);

    threadgroup float smem[32];
    if ((p.group_size & 3u) == 0u) {
        uint g4 = p.group_size >> 2;
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + base);
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w + wbase);
        device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + base);
        float ss = 0.0f;
        for (uint i = tid; i < g4; i += tg_size) {
            float4 v = float4(x4[i]);
            ss += dot(v, v);
        }
        ss = q4_tg_reduce_sum(ss, tid, tg_size, smem);
        float inv = rsqrt(ss / float(p.group_size) + p.eps);
        for (uint i = tid; i < g4; i += tg_size) {
            float4 v = float4(x4[i]);
            float4 wi = float4(1.0f) + float4(w4[i]);
            o4[i] = bfloat4(v * inv * wi);
        }
        return;
    }
    float ss = 0.0f;
    for (uint i = tid; i < p.group_size; i += tg_size) {
        float v = float(x[base + i]);
        ss += v * v;
    }
    ss = q4_tg_reduce_sum(ss, tid, tg_size, smem);
    float inv = rsqrt(ss / float(p.group_size) + p.eps);
    for (uint i = tid; i < p.group_size; i += tg_size) {
        float v = float(x[base + i]);
        float wi = 1.0f + float(w[wbase + i]);
        out[base + i] = bfloat(v * inv * wi);
    }
}

struct Q4RmsNormGatedParams {
    uint head_dim;
    float eps;
    uint use_sigmoid;
};

kernel void qwen4_rmsnorm_gated_kernel(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* z           [[buffer(1)]],
    device const bfloat* w           [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant Q4RmsNormGatedParams& p [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]])
{
    long base = long(tgid) * long(p.head_dim);
    threadgroup float smem[32];
    float ss = 0.0f;
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float v = float(x[base + i]);
        ss += v * v;
    }
    ss = q4_tg_reduce_sum(ss, tid, tg_size, smem);
    float inv = rsqrt(ss / float(p.head_dim) + p.eps);
    for (uint i = tid; i < p.head_dim; i += tg_size) {
        float v = float(x[base + i]) * inv;
        // 1-centered weight (NO 1+w)
        float vn = float(bfloat(v)) * float(w[i]);
        float gv = float(z[base + i]);
        float g = (p.use_sigmoid != 0u) ? q4_sigmoid(gv) : q4_silu(gv);
        out[base + i] = bfloat(vn * g);
    }
}

// ---------------------------------------------------------------------------
// 2. Hyper-Connections Helpers
// ---------------------------------------------------------------------------
struct Q4HcSiluScaleParams {
    uint n;
    float inv_hc;
};

kernel void qwen4_hc_silu_scale_kernel(
    device bfloat* x                [[buffer(0)]],
    constant Q4HcSiluScaleParams& p [[buffer(1)]],
    uint gid                        [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float v = float(x[gid]) * p.inv_hc;
        x[gid] = bfloat(q4_silu(v));
    }
}

struct Q4HcParams {
    uint T;
    uint hc_count;
    uint D;
};

kernel void qwen4_hc_mix_kernel(
    device const bfloat* x_norm    [[buffer(0)]],
    device const bfloat* up_logits [[buffer(1)]],
    device bfloat* mixed_out       [[buffer(2)]],
    constant Q4HcParams& p         [[buffer(3)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid >= p.T * p.D) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc_count; ++s) {
        long off = long(t * p.hc_count + s) * long(p.D) + long(d);
        float w = q4_sigmoid(float(up_logits[off]));
        acc += w * float(x_norm[off]);
    }
    mixed_out[gid] = bfloat(acc / float(p.hc_count));
}

kernel void qwen4_hc_inject_kernel(
    device const bfloat* hyper_in   [[buffer(0)]],
    device const bfloat* sub_out    [[buffer(1)]],
    device const bfloat* inj_logits [[buffer(2)]],
    device bfloat* hyper_out        [[buffer(3)]],
    constant Q4HcParams& p          [[buffer(4)]],
    uint gid                        [[thread_position_in_grid]])
{
    uint total = p.T * p.hc_count * p.D;
    if (gid >= total) return;
    uint d = gid % p.D;
    uint ts = gid / p.D;
    uint t = ts / p.hc_count;
    uint s = ts % p.hc_count;
    float w = 2.0f * q4_sigmoid(float(inj_logits[t * p.hc_count + s]) / float(p.hc_count));
    float val = float(hyper_in[gid]) + w * float(sub_out[long(t) * long(p.D) + long(d)]);
    hyper_out[gid] = bfloat(val);
}

kernel void qwen4_repeat_hc_kernel(
    device const bfloat* embed [[buffer(0)]],
    device bfloat* hyper_out   [[buffer(1)]],
    constant Q4HcParams& p     [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]])
{
    if (gid >= p.T * p.hc_count * p.D) return;
    uint d = gid % p.D;
    uint t = (gid / p.D) / p.hc_count;
    hyper_out[gid] = embed[long(t) * long(p.D) + long(d)];
}

kernel void qwen4_hc_mean_kernel(
    device const bfloat* hyper [[buffer(0)]],
    device bfloat* out         [[buffer(1)]],
    constant Q4HcParams& p     [[buffer(2)]],
    uint gid                   [[thread_position_in_grid]])
{
    if (gid >= p.T * p.D) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc_count; ++s) {
        acc += float(hyper[long(t * p.hc_count + s) * long(p.D) + long(d)]);
    }
    out[gid] = bfloat(acc / float(p.hc_count));
}

kernel void qwen4_bf16_copy_kernel(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst       [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= n) return;
    dst[gid] = src[gid];
}

kernel void qwen4_u32_copy_kernel(
    device const uint* src   [[buffer(0)]],
    device uint* dst         [[buffer(1)]],
    constant uint& n         [[buffer(2)]],
    uint gid                 [[thread_position_in_grid]])
{
    if (gid >= n) return;
    dst[gid] = src[gid];
}

// ---------------------------------------------------------------------------
// 3. PLE N-gram Embedding Lookup (128-shard FP8) + Gate + Dilated Conv1d
// ---------------------------------------------------------------------------
struct Q4PleLookupParams {
    uint T;
    int eos_token_id;
    long rows_per_shard;
    float weight_scale;
};

struct Q4ShardPtr {
    device const uchar* ptr;
};

kernel void qwen4_ple_ngram_lookup_kernel(
    device const int* tokens                 [[buffer(0)]],
    device const long* slot_tok_hist         [[buffer(1)]],
    device const long* mult                  [[buffer(2)]],
    device const long* head_vs               [[buffer(3)]],
    device const long* head_off              [[buffer(4)]],
    device const Q4ShardPtr* shard_ptrs      [[buffer(5)]],
    device bfloat* out                       [[buffer(6)]],
    constant Q4PleLookupParams& p            [[buffer(7)]],
    uint2 tgid                               [[threadgroup_position_in_grid]],
    uint d                                   [[thread_index_in_threadgroup]])
{
    // Grid: (T, 16), TG: 128 threads
    uint t = tgid.x;
    uint h = tgid.y;
    if (t >= p.T || h >= 16u || d >= 128u) return;

    int cur_idx = int(t) + 2;
    long s0 = (cur_idx < 2) ? slot_tok_hist[cur_idx] : long(tokens[cur_idx - 2]);
    long prev1 = (cur_idx - 1 < 2) ? slot_tok_hist[cur_idx - 1] : long(tokens[cur_idx - 3]);
    long prev2 = (cur_idx - 2 < 2) ? slot_tok_hist[cur_idx - 2] : long(tokens[cur_idx - 4]);

    long eos = long(p.eos_token_id);
    long s1 = (prev1 == eos) ? eos : prev1;
    long s2 = (prev1 == eos || prev2 == eos) ? eos : prev2;

    long mixed = long(ulong(s0) * ulong(mult[0])) ^ long(ulong(s1) * ulong(mult[1]));
    if (h >= 8u) {
        mixed ^= long(ulong(s2) * ulong(mult[2]));
    }
    long vs = head_vs[h];
    long r = mixed % vs;
    if (r < 0L) r += vs;
    long global_row = r + head_off[h];
    long shard = global_row / p.rows_per_shard;
    long local_row = global_row % p.rows_per_shard;

    uchar q8 = shard_ptrs[shard].ptr[local_row * 128L + long(d)];
    float val = q4_fp8_e4m3_to_f32(q8) * p.weight_scale;
    out[long(t) * 2048L + long(h) * 128L + long(d)] = bfloat(val);
}

struct Q4PleDequantParams {
    uint n;
    float weight_scale;
};

kernel void qwen4_ple_dequant_staged_kernel(
    device const uchar* staged_fp8 [[buffer(0)]],
    device bfloat* out             [[buffer(1)]],
    constant Q4PleDequantParams& p [[buffer(2)]],
    uint gid                       [[thread_position_in_grid]])
{
    if (gid < p.n) {
        float val = q4_fp8_e4m3_to_f32(staged_fp8[gid]) * p.weight_scale;
        out[gid] = bfloat(val);
    }
}

struct Q4PleUpdateHistParams {
    uint T;
};

kernel void qwen4_ple_update_hist_kernel(
    device const int* tokens          [[buffer(0)]],
    device long* slot_tok_hist        [[buffer(1)]],
    constant Q4PleUpdateHistParams& p [[buffer(2)]],
    uint gid                          [[thread_position_in_grid]])
{
    if (gid != 0u) return;
    if (p.T >= 2u) {
        slot_tok_hist[0] = long(tokens[p.T - 2u]);
        slot_tok_hist[1] = long(tokens[p.T - 1u]);
    } else if (p.T == 1u) {
        slot_tok_hist[0] = slot_tok_hist[1];
        slot_tok_hist[1] = long(tokens[0]);
    }
}

kernel void qwen4_ple_gate_kernel(
    device const bfloat* key_norm   [[buffer(0)]],
    device const bfloat* query_norm [[buffer(1)]],
    device const bfloat* value      [[buffer(2)]],
    device bfloat* gated_out        [[buffer(3)]],
    constant Q4HcParams& p          [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]])
{
    uint ts = tgid;
    uint t = ts / p.hc_count;
    long base = long(ts) * long(p.D);

    threadgroup float smem[32];
    float dot = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        dot += float(key_norm[base + d]) * float(query_norm[base + d]);
    }
    dot = q4_tg_reduce_sum(dot, tid, tg_size, smem);
    float g = dot * rsqrt(float(p.D));
    float gs = copysign(sqrt(max(fabs(g), 1e-6f)), g);
    float gate = q4_sigmoid(gs);
    long vbase = long(t) * long(p.D);
    for (uint d = tid; d < p.D; d += tg_size) {
        gated_out[base + d] = bfloat(gate * float(value[vbase + d]));
    }
}

struct Q4DilatedConvParams {
    uint T;
    uint C;
    uint K;
    uint dilation;
};

kernel void qwen4_dilated_conv1d_silu_add_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* residual  [[buffer(1)]],
    device const bfloat* conv_w    [[buffer(2)]],
    device bfloat* conv_state      [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant Q4DilatedConvParams& p [[buffer(5)]],
    uint c                         [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    uint state_len = (p.K - 1u) * p.dilation;
    float w0 = float(conv_w[long(c) * long(p.K) + 0L]);
    float w1 = float(conv_w[long(c) * long(p.K) + 1L]);
    float w2 = float(conv_w[long(c) * long(p.K) + 2L]);
    float w3 = float(conv_w[long(c) * long(p.K) + 3L]);

    float hist[12];
    for (uint i = 0u; i < state_len; ++i) {
        hist[i] = float(conv_state[long(i) * long(p.C) + long(c)]);
    }
    for (uint t = 0u; t < p.T; ++t) {
        long off = long(t) * long(p.C) + long(c);
        float cur = float(x[off]);
        float acc = w0 * hist[0] + w1 * hist[p.dilation] + w2 * hist[2u * p.dilation] + w3 * cur;
        float res = float(residual[off]);
        out[off] = bfloat(res + q4_silu(acc));
        for (uint i = 0u; i < state_len - 1u; ++i) hist[i] = hist[i + 1u];
        hist[state_len - 1u] = cur;
    }
    for (uint i = 0u; i < state_len; ++i) {
        conv_state[long(i) * long(p.C) + long(c)] = bfloat(hist[i]);
    }
}

// ---------------------------------------------------------------------------
// 4. Linear Attention (Gated DeltaNet)
// ---------------------------------------------------------------------------
struct Q4CausalConvParams {
    uint T;
    uint C;
    uint K;
};

kernel void qwen4_causal_conv1d_silu_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* conv_w    [[buffer(1)]],
    device bfloat* conv_state      [[buffer(2)]],
    device bfloat* out             [[buffer(3)]],
    constant Q4CausalConvParams& p [[buffer(4)]],
    uint c                         [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    float w0 = float(conv_w[long(c) * long(p.K) + 0L]);
    float w1 = float(conv_w[long(c) * long(p.K) + 1L]);
    float w2 = float(conv_w[long(c) * long(p.K) + 2L]);
    float w3 = float(conv_w[long(c) * long(p.K) + 3L]);
    float s0 = float(conv_state[0L * long(p.C) + long(c)]);
    float s1 = float(conv_state[1L * long(p.C) + long(c)]);
    float s2 = float(conv_state[2L * long(p.C) + long(c)]);
    for (uint t = 0u; t < p.T; ++t) {
        long off = long(t) * long(p.C) + long(c);
        float cur = float(x[off]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[off] = bfloat(q4_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
    conv_state[0L * long(p.C) + long(c)] = bfloat(s0);
    conv_state[1L * long(p.C) + long(c)] = bfloat(s1);
    conv_state[2L * long(p.C) + long(c)] = bfloat(s2);
}

struct Q4DeltaRuleParams {
    uint T;
    uint num_k_heads;
    uint num_v_heads;
    uint head_dim;
};

// Grid: (num_v_heads, 4), TG: 128 threads
// 32 columns per threadgroup, 4 threads per column (32 floats/thread)
kernel void qwen4_gated_delta_rule_kernel(
    device const bfloat* qkv_conv  [[buffer(0)]],
    device const bfloat* a_in      [[buffer(1)]],
    device const bfloat* b_in      [[buffer(2)]],
    device const bfloat* A_log     [[buffer(3)]],
    device const bfloat* dt_bias   [[buffer(4)]],
    device float* state            [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant Q4DeltaRuleParams& p  [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint hv = tgid.x;
    uint col_blk = tgid.y; // 0..3
    uint hk = hv / (p.num_v_heads / p.num_k_heads);
    uint sub = tid >> 5;        // 0..3 (simdgroup index -> i_base)
    uint col_local = tid & 31u; // 0..31 (lane index -> coalesced j)
    uint j = col_blk * 32u + col_local;
    uint i_base = sub * 32u;

    uint key_dim = p.num_k_heads * p.head_dim;
    uint val_dim = p.num_v_heads * p.head_dim;
    uint qkv_stride = key_dim * 2u + val_dim;

    device float* S_head = state + long(hv) * long(p.head_dim) * long(p.head_dim);
    float s_reg[32];
    for (uint r = 0u; r < 32u; ++r) {
        s_reg[r] = S_head[(i_base + r) * 128u + j];
    }

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red[4][32];
    threadgroup float smem[32];

    float neg_exp_A = -exp(float(A_log[hv]));
    float dt_b = float(dt_bias[hv]);
    float q_scale = rsqrt(float(p.head_dim));

    for (uint t = 0u; t < p.T; ++t) {
        device const bfloat* row = qkv_conv + long(t) * long(qkv_stride);
        float q_val = float(row[hk * 128u + tid]);
        float k_val = float(row[key_dim + hk * 128u + tid]);
        float v_val = float(row[2u * key_dim + hv * 128u + j]);

        float q_ss = q4_tg_reduce_sum(q_val * q_val, tid, 128u, smem);
        s_q[tid] = q_val * rsqrt(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_tg_reduce_sum(k_val * k_val, tid, 128u, smem);
        s_k[tid] = k_val * rsqrt(k_ss + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float a_val = float(a_in[long(t) * long(p.num_v_heads) + long(hv)]);
        float b_val = float(b_in[long(t) * long(p.num_v_heads) + long(hv)]);
        float beta = q4_sigmoid(b_val);
        float decay = exp(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv_mem = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s_ij = s_reg[r] * decay;
            s_reg[r] = s_ij;
            kv_mem = fma(s_ij, s_k[i_base + r], kv_mem);
        }
        s_red[sub][col_local] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kv_mem = (s_red[0][col_local] + s_red[1][col_local]) + (s_red[2][col_local] + s_red[3][col_local]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s_ij = fma(s_k[i_base + r], delta, s_reg[r]);
            s_reg[r] = s_ij;
            o_j = fma(s_ij, s_q[i_base + r], o_j);
        }
        s_red[sub][col_local] = o_j;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sub == 0u) {
            float o_tot = (s_red[0][col_local] + s_red[1][col_local]) + (s_red[2][col_local] + s_red[3][col_local]);
            out[long(t) * long(val_dim) + long(hv) * 128L + long(j)] = bfloat(o_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 32u; ++r) {
        S_head[(i_base + r) * 128u + j] = s_reg[r];
    }
}

// ---------------------------------------------------------------------------
// 4b. Chunked WY-Form Gated DeltaNet Prefill (C=64, head_dim=128, simdgroup_float8x8)
// 100% lossless, runs on both M4 and M5 Apple Silicon GPUs.
// ---------------------------------------------------------------------------
struct Q4DeltaChunkParams {
    uint T_chunks;    // multiple of 64
    uint num_chunks;  // T_chunks / 64
    uint num_k_heads;
    uint num_v_heads;
};

// Stage 1: Prepare Q, K, Q_scaled, K_scaled, K_beta_g, V_beta, G_buf, G_last, beta_buf
// Grid: (num_v_heads, num_chunks), TG: 128
kernel void qwen4_deltanet_chunk_prep_kernel(
    device const bfloat* qkv_conv  [[buffer(0)]],
    device const bfloat* a_in      [[buffer(1)]],
    device const bfloat* b_in      [[buffer(2)]],
    device const bfloat* A_log     [[buffer(3)]],
    device const bfloat* dt_bias   [[buffer(4)]],
    device bfloat* Q_buf           [[buffer(5)]],
    device bfloat* K_buf           [[buffer(6)]],
    device bfloat* Q_scaled        [[buffer(7)]],
    device bfloat* K_scaled        [[buffer(8)]],
    device bfloat* K_beta_g        [[buffer(9)]],
    device bfloat* V_beta          [[buffer(10)]],
    device float* G_buf            [[buffer(11)]],
    device float* G_last           [[buffer(12)]],
    device float* beta_buf         [[buffer(13)]],
    constant Q4DeltaChunkParams& p [[buffer(14)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    constexpr uint D = 128u;
    uint hv = tgid.x;
    uint c  = tgid.y;
    uint hk = hv / (p.num_v_heads / p.num_k_heads);

    uint key_dim = p.num_k_heads * D;
    uint val_dim = p.num_v_heads * D;
    uint qkv_stride = key_dim * 2u + val_dim;
    uint t0 = c * C;

    threadgroup float s_g[C];
    threadgroup float s_beta[C];
    threadgroup float smem[32];

    float neg_exp_A = -exp(float(A_log[hv]));
    float dt_b = float(dt_bias[hv]);
    float q_scale = rsqrt(float(D));

    if (tid < C) {
        uint t = t0 + tid;
        float a_val = float(a_in[long(t) * long(p.num_v_heads) + long(hv)]);
        float b_val = float(b_in[long(t) * long(p.num_v_heads) + long(hv)]);
        s_g[tid] = neg_exp_A * q4_softplus(a_val + dt_b);
        s_beta[tid] = q4_sigmoid(b_val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint i = 0u; i < C; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
        }
        G_last[long(hv) * long(p.num_chunks) + long(c)] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long hc_idx = long(hv) * long(p.num_chunks) + long(c);
    if (tid < C) {
        G_buf[hc_idx * long(C) + long(tid)] = s_g[tid];
        beta_buf[hc_idx * long(C) + long(tid)] = s_beta[tid];
    }

    float G_end = s_g[C - 1u];
    long base_hc = hc_idx * long(C * D);
    for (uint i = 0u; i < C; ++i) {
        device const bfloat* row = qkv_conv + long(t0 + i) * long(qkv_stride);
        float q_val = float(row[hk * D + tid]);
        float k_val = float(row[key_dim + hk * D + tid]);
        float v_val = float(row[2u * key_dim + hv * D + tid]);

        float q_ss = q4_tg_reduce_sum(q_val * q_val, tid, 128u, smem);
        float k_ss = q4_tg_reduce_sum(k_val * k_val, tid, 128u, smem);

        float qn = q_val * rsqrt(q_ss + 1e-6f) * q_scale;
        float kn = k_val * rsqrt(k_ss + 1e-6f);

        float Gt = s_g[i];
        float bt = s_beta[i];
        float exp_Gt = exp(Gt);
        float exp_end_m_Gt = exp(G_end - Gt);

        long off = base_hc + long(i) * long(D) + long(tid);
        Q_buf[off]    = bfloat(qn);
        K_buf[off]    = bfloat(kn);
        Q_scaled[off] = bfloat(qn * exp_Gt);
        K_scaled[off] = bfloat(kn * exp_end_m_Gt);
        K_beta_g[off] = bfloat(kn * (bt * exp_Gt));
        V_beta[off]   = bfloat(v_val * bt);
    }
}

// Stage 2: A_raw = K @ K^T (tgid.z == 0) and M_raw = Q @ K^T (tgid.z == 1) in FP32 via simdgroup_float8x8
// Grid: (num_v_heads, num_chunks, 2), TG: 128 (4 simdgroups)
kernel void qwen4_deltanet_chunk_ak_mq_kernel(
    device const bfloat* Q_buf     [[buffer(0)]],
    device const bfloat* K_buf     [[buffer(1)]],
    device float* A_raw            [[buffer(2)]],
    device float* M_raw            [[buffer(3)]],
    constant Q4DeltaChunkParams& p [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    constexpr uint D = 128u;
    uint hv = tgid.x;
    uint c  = tgid.y;
    bool is_M = (tgid.z != 0u);
    long hc_idx = long(hv) * long(p.num_chunks) + long(c);
    device const bfloat* lhs_ptr = (is_M ? Q_buf : K_buf) + hc_idx * long(C * D);
    device const bfloat* rhs_ptr = K_buf + hc_idx * long(C * D);
    device float* out_ptr = (is_M ? M_raw : A_raw) + hc_idx * long(C * C);

    threadgroup float s_L[64][32]; // 8 KiB
    threadgroup float s_R[64][32]; // 8 KiB

    simdgroup_float8x8 acc[2][8];
    for (uint ri = 0u; ri < 2u; ++ri) {
        for (uint ci = 0u; ci < 8u; ++ci) {
            acc[ri][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint r0 = sg_id * 16u;
    for (uint k0 = 0u; k0 < D; k0 += 32u) {
        for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
            uint r = idx >> 5;
            uint k = idx & 31u;
            s_L[r][k] = float(lhs_ptr[long(r) * long(D) + long(k0 + k)]);
            s_R[r][k] = float(rhs_ptr[long(r) * long(D) + long(k0 + k)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a_m[2];
            simdgroup_load(a_m[0], &s_L[r0 + 0u][kk], 32);
            simdgroup_load(a_m[1], &s_L[r0 + 8u][kk], 32);
            for (uint ci = 0u; ci < 8u; ++ci) {
                simdgroup_float8x8 b_m;
                simdgroup_load(b_m, &s_R[ci * 8u][kk], 32, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][ci], a_m[0], b_m, acc[0][ci]);
                simdgroup_multiply_accumulate(acc[1][ci], a_m[1], b_m, acc[1][ci]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint ri = 0u; ri < 2u; ++ri) {
        for (uint ci = 0u; ci < 8u; ++ci) {
            simdgroup_store(acc[ri][ci], out_ptr + long(r0 + ri * 8u) * 64L + long(ci * 8u), 64);
        }
    }
}

// Stage 3: Mask M_raw -> M_out (BF16) and solve T_wy = (I + A_masked)^{-1} in FP32 -> T_wy_out (BF16)
// Grid: (num_v_heads, num_chunks), TG: 64 (17.15 KiB TG mem)
kernel void qwen4_deltanet_chunk_wy_solve_kernel(
    device const float* A_raw      [[buffer(0)]],
    device const float* M_raw      [[buffer(1)]],
    device bfloat* T_wy_out        [[buffer(2)]],
    device bfloat* M_out           [[buffer(3)]],
    device const float* G_buf      [[buffer(4)]],
    device const float* beta_buf   [[buffer(5)]],
    constant Q4DeltaChunkParams& p [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint j                         [[thread_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    uint hv = tgid.x;
    uint c  = tgid.y;
    long hc_idx = long(hv) * long(p.num_chunks) + long(c);

    threadgroup float s_G[C];
    threadgroup float s_beta[C];
    threadgroup float s_A_row[C];
    threadgroup float s_T[C][C]; // 16 KiB

    s_G[j] = G_buf[hc_idx * long(C) + long(j)];
    s_beta[j] = beta_buf[hc_idx * long(C) + long(j)];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long base = hc_idx * long(C * C);
    float Gj = s_G[j];
    for (uint i = 0u; i < C; ++i) {
        float g_diff = s_G[i] - Gj;
        float m_val = (i >= j) ? (M_raw[base + long(i * C + j)] * exp(g_diff)) : 0.0f;
        M_out[base + long(i * C + j)] = bfloat(m_val);
        s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 1u; i < C; ++i) {
        s_A_row[j] = (j < i) ? (A_raw[base + long(i * C + j)] * s_beta[i] * exp(s_G[i] - Gj)) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j < i) {
            float sum = -s_A_row[j];
            for (uint k = j + 1u; k < i; ++k) {
                sum -= s_A_row[k] * s_T[k][j];
            }
            s_T[i][j] = sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < C; ++i) {
        T_wy_out[base + long(i * C + j)] = bfloat(s_T[i][j]);
    }
}

// Stage 4: W = T_wy @ K_beta_g (tgid.z == 0) and U = T_wy @ V_beta (tgid.z == 1)
// Grid: (num_v_heads, num_chunks, 2), TG: 128 (4 simdgroups, 20 KiB TG mem)
kernel void qwen4_deltanet_chunk_wu_kernel(
    device const bfloat* T_wy      [[buffer(0)]],
    device const bfloat* K_beta_g  [[buffer(1)]],
    device const bfloat* V_beta    [[buffer(2)]],
    device bfloat* W_out           [[buffer(3)]],
    device bfloat* U_out           [[buffer(4)]],
    constant Q4DeltaChunkParams& p [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    constexpr uint D = 128u;
    uint hv = tgid.x;
    uint c  = tgid.y;
    bool is_U = (tgid.z != 0u);
    long hc_idx = long(hv) * long(p.num_chunks) + long(c);
    device const bfloat* T_ptr   = T_wy + hc_idx * long(C * C);
    device const bfloat* rhs_ptr = (is_U ? V_beta : K_beta_g) + hc_idx * long(C * D);
    device bfloat* out_ptr       = (is_U ? U_out : W_out) + hc_idx * long(C * D);

    threadgroup float s_A[32][32];  // 4 KiB
    threadgroup float s_B[32][128]; // 16 KiB

    uint c0 = sg_id * 32u;
    for (uint m0 = 0u; m0 < C; m0 += 32u) {
        simdgroup_float8x8 acc[4][4];
        for (uint ri = 0u; ri < 4u; ++ri)
            for (uint ci = 0u; ci < 4u; ++ci)
                acc[ri][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < C; k0 += 32u) {
            for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint k = idx & 31u;
                s_A[r][k] = float(T_ptr[long(m0 + r) * 64L + long(k0 + k)]);
            }
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                uint r = idx >> 7;
                uint d = idx & 127u;
                s_B[r][d] = float(rhs_ptr[long(k0 + r) * 128L + long(d)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a_m[4];
                for (uint ri = 0u; ri < 4u; ++ri)
                    simdgroup_load(a_m[ri], &s_A[ri * 8u][kk], 32);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_float8x8 b_m;
                    simdgroup_load(b_m, &s_B[kk][c0 + ci * 8u], 128);
                    for (uint ri = 0u; ri < 4u; ++ri)
                        simdgroup_multiply_accumulate(acc[ri][ci], a_m[ri], b_m, acc[ri][ci]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint ri = 0u; ri < 4u; ++ri)
            for (uint ci = 0u; ci < 4u; ++ci)
                simdgroup_store(acc[ri][ci], &s_B[ri * 8u][c0 + ci * 8u], 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
            uint r = idx >> 7;
            uint d = idx & 127u;
            out_ptr[long(m0 + r) * 128L + long(d)] = bfloat(s_B[r][d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Stage 5: Inter-chunk recurrence across ALL nc chunks in ONE kernel (S stays in TG memory!)
// Grid: (num_v_heads, 4), TG: 128 (4 simdgroups, 28 KiB TG mem)
kernel void qwen4_deltanet_chunk_recurrence_kernel(
    device const bfloat* W_buf     [[buffer(0)]],
    device bfloat* U_buf           [[buffer(1)]],
    device const bfloat* Q_scaled  [[buffer(2)]],
    device const bfloat* K_scaled  [[buffer(3)]],
    device const float* G_last     [[buffer(4)]],
    device float* state            [[buffer(5)]],
    device bfloat* O_buf           [[buffer(6)]],
    constant Q4DeltaChunkParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    constexpr uint D = 128u;
    uint hv = tgid.x;
    uint col_blk = tgid.y;
    uint c0 = col_blk * 32u;

    device float* S_head = state + long(hv) * long(D * D);
    threadgroup float S_blk[128][32]; // 16 KiB
    threadgroup float s_tmp[64][32];  // 8 KiB
    threadgroup float s_kt[8][128];   // 4 KiB (total = 28 KiB <= 32 KiB)

    for (uint idx = tid; idx < 128u * 32u; idx += 128u) {
        uint r = idx >> 5;
        uint col = idx & 31u;
        S_blk[r][col] = S_head[long(r) * 128L + long(c0 + col)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint r16 = sg_id * 16u;
    uint r32 = sg_id * 32u;

    for (uint c = 0u; c < p.num_chunks; ++c) {
        long hc_idx = long(hv) * long(p.num_chunks) + long(c);
        long base_cd = hc_idx * long(C * D);
        device const bfloat* W_c  = W_buf + base_cd;
        device bfloat*       U_c  = U_buf + base_cd;
        device const bfloat* Qs_c = Q_scaled + base_cd;
        device const bfloat* Ks_c = K_scaled + base_cd;
        device bfloat*       O_c  = O_buf + base_cd;

        // 5a. U_blk = U_c[:, c0..+32] - W_c @ S_blk
        {
            simdgroup_float8x8 acc[2][4];
            for (uint ri = 0u; ri < 2u; ++ri)
                for (uint ci = 0u; ci < 4u; ++ci)
                    acc[ri][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint k0 = 0u; k0 < D; k0 += 32u) {
                for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                    uint r = idx >> 5;
                    uint k = idx & 31u;
                    s_tmp[r][k] = float(W_c[long(r) * 128L + long(k0 + k)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 a0, a1;
                    simdgroup_load(a0, &s_tmp[r16 + 0u][kk], 32);
                    simdgroup_load(a1, &s_tmp[r16 + 8u][kk], 32);
                    for (uint ci = 0u; ci < 4u; ++ci) {
                        simdgroup_float8x8 bm;
                        simdgroup_load(bm, &S_blk[k0 + kk][ci * 8u], 32);
                        simdgroup_multiply_accumulate(acc[0][ci], a0, bm, acc[0][ci]);
                        simdgroup_multiply_accumulate(acc[1][ci], a1, bm, acc[1][ci]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint ri = 0u; ri < 2u; ++ri)
                for (uint ci = 0u; ci < 4u; ++ci)
                    simdgroup_store(acc[ri][ci], &s_tmp[r16 + ri * 8u][ci * 8u], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint col = idx & 31u;
                float u_new = float(U_c[long(r) * 128L + long(c0 + col)]) - s_tmp[r][col];
                U_c[long(r) * 128L + long(c0 + col)] = bfloat(u_new);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5b. O_blk = Qs_c @ S_blk
        {
            simdgroup_float8x8 acc[2][4];
            for (uint ri = 0u; ri < 2u; ++ri)
                for (uint ci = 0u; ci < 4u; ++ci)
                    acc[ri][ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

            for (uint k0 = 0u; k0 < D; k0 += 32u) {
                for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                    uint r = idx >> 5;
                    uint k = idx & 31u;
                    s_tmp[r][k] = float(Qs_c[long(r) * 128L + long(k0 + k)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 a0, a1;
                    simdgroup_load(a0, &s_tmp[r16 + 0u][kk], 32);
                    simdgroup_load(a1, &s_tmp[r16 + 8u][kk], 32);
                    for (uint ci = 0u; ci < 4u; ++ci) {
                        simdgroup_float8x8 bm;
                        simdgroup_load(bm, &S_blk[k0 + kk][ci * 8u], 32);
                        simdgroup_multiply_accumulate(acc[0][ci], a0, bm, acc[0][ci]);
                        simdgroup_multiply_accumulate(acc[1][ci], a1, bm, acc[1][ci]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint ri = 0u; ri < 2u; ++ri)
                for (uint ci = 0u; ci < 4u; ++ci)
                    simdgroup_store(acc[ri][ci], &s_tmp[r16 + ri * 8u][ci * 8u], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint col = idx & 31u;
                O_c[long(r) * 128L + long(c0 + col)] = bfloat(s_tmp[r][col]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 5c. S_blk = exp(G_last[hv, c]) * S_blk + Ks_c^T @ U_blk
        {
            float scale = exp(G_last[hc_idx]);
            for (uint idx = tid; idx < 128u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint col = idx & 31u;
                S_blk[r][col] *= scale;
            }
            for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint col = idx & 31u;
                s_tmp[r][col] = float(U_c[long(r) * 128L + long(c0 + col)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 acc[4][4];
            for (uint ri = 0u; ri < 4u; ++ri)
                for (uint ci = 0u; ci < 4u; ++ci)
                    simdgroup_load(acc[ri][ci], &S_blk[r32 + ri * 8u][ci * 8u], 32);

            for (uint k0 = 0u; k0 < C; k0 += 8u) {
                for (uint idx = tid; idx < 8u * 128u; idx += 128u) {
                    uint r = idx >> 7;
                    uint d = idx & 127u;
                    s_kt[r][d] = float(Ks_c[long(k0 + r) * 128L + long(d)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                simdgroup_float8x8 a_m[4];
                for (uint ri = 0u; ri < 4u; ++ri)
                    simdgroup_load(a_m[ri], &s_kt[0][r32 + ri * 8u], 128, ulong2(0, 0), true);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_float8x8 bm;
                    simdgroup_load(bm, &s_tmp[k0][ci * 8u], 32);
                    for (uint ri = 0u; ri < 4u; ++ri)
                        simdgroup_multiply_accumulate(acc[ri][ci], a_m[ri], bm, acc[ri][ci]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            for (uint ri = 0u; ri < 4u; ++ri)
                for (uint ci = 0u; ci < 4u; ++ci)
                    simdgroup_store(acc[ri][ci], &S_blk[r32 + ri * 8u][ci * 8u], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint idx = tid; idx < 128u * 32u; idx += 128u) {
        uint r = idx >> 5;
        uint col = idx & 31u;
        S_head[long(r) * 128L + long(c0 + col)] = S_blk[r][col];
    }
}

// Stage 6: Fused hoisted O_final = O_buf + M_out @ U_buf + scatter to out[t, hv, d]
// Grid: (num_v_heads, num_chunks), TG: 128 (4 simdgroups, 20 KiB TG mem)
kernel void qwen4_deltanet_chunk_out_kernel(
    device const bfloat* O_buf     [[buffer(0)]],
    device const bfloat* M_out     [[buffer(1)]],
    device const bfloat* U_buf     [[buffer(2)]],
    device bfloat* out             [[buffer(3)]],
    constant Q4DeltaChunkParams& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    constexpr uint D = 128u;
    uint hv = tgid.x;
    uint c  = tgid.y;
    long hc_idx = long(hv) * long(p.num_chunks) + long(c);
    device const bfloat* O_ptr = O_buf + hc_idx * long(C * D);
    device const bfloat* M_ptr = M_out + hc_idx * long(C * C);
    device const bfloat* U_ptr = U_buf + hc_idx * long(C * D);
    uint val_dim = p.num_v_heads * D;

    threadgroup float s_A[32][32];  // 4 KiB
    threadgroup float s_B[32][128]; // 16 KiB

    uint c0 = sg_id * 32u;
    for (uint m0 = 0u; m0 < C; m0 += 32u) {
        for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
            uint r = idx >> 7;
            uint d = idx & 127u;
            s_B[r][d] = float(O_ptr[long(m0 + r) * 128L + long(d)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc[4][4];
        for (uint ri = 0u; ri < 4u; ++ri)
            for (uint ci = 0u; ci < 4u; ++ci)
                simdgroup_load(acc[ri][ci], &s_B[ri * 8u][c0 + ci * 8u], 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k0 = 0u; k0 < C; k0 += 32u) {
            for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint k = idx & 31u;
                s_A[r][k] = float(M_ptr[long(m0 + r) * 64L + long(k0 + k)]);
            }
            for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
                uint r = idx >> 7;
                uint d = idx & 127u;
                s_B[r][d] = float(U_ptr[long(k0 + r) * 128L + long(d)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a_m[4];
                for (uint ri = 0u; ri < 4u; ++ri)
                    simdgroup_load(a_m[ri], &s_A[ri * 8u][kk], 32);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_float8x8 bm;
                    simdgroup_load(bm, &s_B[kk][c0 + ci * 8u], 128);
                    for (uint ri = 0u; ri < 4u; ++ri)
                        simdgroup_multiply_accumulate(acc[ri][ci], a_m[ri], bm, acc[ri][ci]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint ri = 0u; ri < 4u; ++ri)
            for (uint ci = 0u; ci < 4u; ++ci)
                simdgroup_store(acc[ri][ci], &s_B[ri * 8u][c0 + ci * 8u], 128);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
            uint r = idx >> 7;
            uint d = idx & 127u;
            uint t = c * C + m0 + r;
            out[long(t) * long(val_dim) + long(hv * D + d)] = bfloat(s_B[r][d]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// 5. Full Attention Q/K Prep + Partial RoPE + KV Cache + QSA Indexer
// ---------------------------------------------------------------------------
struct Q4AttnQkPrepParams {
    uint T;
    uint start_pos;
    uint Hq;
    uint Hkv;
    uint head_dim;
    uint rotary_dim;
    float rope_theta;
    float eps;
};

// Grid: (T, Hq + Hkv), TG: head_dim (256)
kernel void qwen4_attn_qk_prep_kernel(
    device const bfloat* q_proj_out [[buffer(0)]],
    device const bfloat* k_in       [[buffer(1)]],
    device const bfloat* v_in       [[buffer(2)]],
    device const bfloat* q_norm_w   [[buffer(3)]],
    device const bfloat* k_norm_w   [[buffer(4)]],
    device bfloat* q_out            [[buffer(5)]],
    device bfloat* gate_out         [[buffer(6)]],
    device bfloat* k_cache          [[buffer(7)]],
    device bfloat* v_cache          [[buffer(8)]],
    constant Q4AttnQkPrepParams& p  [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint d                          [[thread_index_in_threadgroup]],
    uint2 tg_size2                  [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.x;
    uint h = tgid.y;
    uint pos = p.start_pos + t;
    threadgroup float smem[32];
    threadgroup float s_buf[256];

    if (h < p.Hq) {
        long in_base = (long(t) * long(p.Hq) + long(h)) * long(2u * p.head_dim);
        long out_base = (long(t) * long(p.Hq) + long(h)) * long(p.head_dim);
        float qv = float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + p.head_dim + d];
        float ss = q4_tg_reduce_sum(qv * qv, d, tg_size, smem);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        s_buf[d] = qv * inv * (1.0f + float(q_norm_w[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r = p.rotary_dim >> 1;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, p.rotary_dim, p.rope_theta);
            q_out[out_base + d] = bfloat(x0);
            q_out[out_base + d + half_r] = bfloat(x1);
        } else if (d >= p.rotary_dim) {
            q_out[out_base + d] = bfloat(s_buf[d]);
        }
    } else {
        uint kh = h - p.Hq;
        long in_base = (long(t) * long(p.Hkv) + long(kh)) * long(p.head_dim);
        long cache_base = (long(pos) * long(p.Hkv) + long(kh)) * long(p.head_dim);
        v_cache[cache_base + d] = v_in[in_base + d];
        float kv = float(k_in[in_base + d]);
        float ss = q4_tg_reduce_sum(kv * kv, d, tg_size, smem);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        s_buf[d] = kv * inv * (1.0f + float(k_norm_w[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r = p.rotary_dim >> 1;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, p.rotary_dim, p.rope_theta);
            k_cache[cache_base + d] = bfloat(x0);
            k_cache[cache_base + d + half_r] = bfloat(x1);
        } else if (d >= p.rotary_dim) {
            k_cache[cache_base + d] = bfloat(s_buf[d]);
        }
    }
}

kernel void qwen4_attn_qk_prep_staged_kernel(
    device const bfloat* q_proj_out [[buffer(0)]],
    device const bfloat* k_in       [[buffer(1)]],
    device const bfloat* v_in       [[buffer(2)]],
    device const bfloat* q_norm_w   [[buffer(3)]],
    device const bfloat* k_norm_w   [[buffer(4)]],
    device bfloat* q_out            [[buffer(5)]],
    device bfloat* gate_out         [[buffer(6)]],
    device bfloat* k_stage          [[buffer(7)]],
    device bfloat* v_stage          [[buffer(8)]],
    constant Q4AttnQkPrepParams& p  [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint d                          [[thread_index_in_threadgroup]],
    uint2 tg_size2                  [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.x;
    uint h = tgid.y;
    uint pos = p.start_pos + t;
    threadgroup float smem[32];
    threadgroup float s_buf[256];

    if (h < p.Hq) {
        long in_base = (long(t) * long(p.Hq) + long(h)) * long(2u * p.head_dim);
        long out_base = (long(t) * long(p.Hq) + long(h)) * long(p.head_dim);
        float qv = float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + p.head_dim + d];
        float ss = q4_tg_reduce_sum(qv * qv, d, tg_size, smem);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        s_buf[d] = qv * inv * (1.0f + float(q_norm_w[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r = p.rotary_dim >> 1;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, p.rotary_dim, p.rope_theta);
            q_out[out_base + d] = bfloat(x0);
            q_out[out_base + d + half_r] = bfloat(x1);
        } else if (d >= p.rotary_dim) {
            q_out[out_base + d] = bfloat(s_buf[d]);
        }
    } else {
        uint kh = h - p.Hq;
        long in_base = (long(t) * long(p.Hkv) + long(kh)) * long(p.head_dim);
        v_stage[in_base + d] = v_in[in_base + d];
        float kv = float(k_in[in_base + d]);
        float ss = q4_tg_reduce_sum(kv * kv, d, tg_size, smem);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        s_buf[d] = kv * inv * (1.0f + float(k_norm_w[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r = p.rotary_dim >> 1;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, p.rotary_dim, p.rope_theta);
            k_stage[in_base + d] = bfloat(x0);
            k_stage[in_base + d + half_r] = bfloat(x1);
        } else if (d >= p.rotary_dim) {
            k_stage[in_base + d] = bfloat(s_buf[d]);
        }
    }
}

struct Q4QsaPrepParams {
    uint T;
    uint start_pos;
    uint n_heads;
    uint head_dim;
    uint rotary_dim;
    uint compress_ratio;
    float rope_theta;
    float eps;
};

// Grid: (T, n_heads), TG: head_dim (128)
kernel void qwen4_qsa_q_prep_kernel(
    device const bfloat* idx_qk   [[buffer(0)]],
    device const bfloat* q_norm_w [[buffer(1)]],
    device bfloat* idx_q_out      [[buffer(2)]],
    constant Q4QsaPrepParams& p   [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]],
    uint2 tg_size2                [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.x;
    uint h = tgid.y;
    uint pos = p.start_pos + t;
    threadgroup float smem[32];
    threadgroup float s_buf[128];

    long in_base = long(t) * long((p.n_heads + 1u) * p.head_dim) + long(h) * long(p.head_dim);
    long out_base = (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    float qv = float(idx_qk[in_base + d]);
    float ss = q4_tg_reduce_sum(qv * qv, d, tg_size, smem);
    float inv = rsqrt(ss / float(p.head_dim) + p.eps);
    s_buf[d] = qv * inv * (1.0f + float(q_norm_w[d]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint half_r = p.rotary_dim >> 1;
    if (d < half_r) {
        float x0 = s_buf[d];
        float x1 = s_buf[d + half_r];
        q4_apply_rope_pair(x0, x1, d, pos, p.rotary_dim, p.rope_theta);
        idx_q_out[out_base + d] = bfloat(x0);
        idx_q_out[out_base + d + half_r] = bfloat(x1);
    } else if (d >= p.rotary_dim) {
        idx_q_out[out_base + d] = bfloat(s_buf[d]);
    }
}

// Grid: (1, 1), TG: head_dim (128)
kernel void qwen4_qsa_k_compress_kernel(
    device const bfloat* idx_qk   [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device bfloat* k_tail         [[buffer(2)]],
    device bfloat* comp_k_cache   [[buffer(3)]],
    constant Q4QsaPrepParams& p   [[buffer(4)]],
    uint d                        [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]])
{
    threadgroup float smem[32];
    threadgroup float s_buf[128];

    uint k_offset = p.n_heads * p.head_dim;
    uint stride = (p.n_heads + 1u) * p.head_dim;

    for (uint t = 0u; t < p.T; ++t) {
        uint pos = p.start_pos + t;
        uint slot_in_grp = pos % p.compress_ratio;
        k_tail[slot_in_grp * p.head_dim + d] = idx_qk[long(t) * long(stride) + long(k_offset) + long(d)];
        threadgroup_barrier(mem_flags::mem_device);
        if (slot_in_grp == p.compress_ratio - 1u) {
            float sum = 0.0f;
            for (uint r = 0u; r < p.compress_ratio; ++r) {
                sum += float(k_tail[r * p.head_dim + d]);
            }
            float mean_v = float(bfloat(sum / float(p.compress_ratio)));
            float ss = q4_tg_reduce_sum(mean_v * mean_v, d, tg_size, smem);
            float inv = rsqrt(ss / float(p.head_dim) + p.eps);
            s_buf[d] = mean_v * inv * (1.0f + float(k_norm_w[d]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint grp_idx = pos / p.compress_ratio;
            uint grp_start_pos = grp_idx * p.compress_ratio;
            uint half_r = p.rotary_dim >> 1;
            if (d < half_r) {
                float x0 = s_buf[d];
                float x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, p.rotary_dim, p.rope_theta);
                comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d)] = bfloat(x0);
                comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d + half_r)] = bfloat(x1);
            } else if (d >= p.rotary_dim) {
                comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d)] = bfloat(s_buf[d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Parallel QSA K-compression when start_pos % compress_ratio == 0 and T >= compress_ratio.
// Grid: ((T / compress_ratio) + 1, 1), TG: head_dim (128)
kernel void qwen4_qsa_k_compress_parallel_kernel(
    device const bfloat* idx_qk   [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device bfloat* k_tail         [[buffer(2)]],
    device bfloat* comp_k_cache   [[buffer(3)]],
    constant Q4QsaPrepParams& p   [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint d                        [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]])
{
    uint k_offset = p.n_heads * p.head_dim;
    uint stride = (p.n_heads + 1u) * p.head_dim;
    uint num_complete = p.T / p.compress_ratio;

    if (tgid < num_complete) {
        threadgroup float smem[32];
        threadgroup float s_buf[128];
        uint t_base = tgid * p.compress_ratio;
        float sum = 0.0f;
        for (uint r = 0u; r < p.compress_ratio; ++r) {
            sum += float(idx_qk[long(t_base + r) * long(stride) + long(k_offset) + long(d)]);
        }
        float mean_v = float(bfloat(sum / float(p.compress_ratio)));
        float ss = q4_tg_reduce_sum(mean_v * mean_v, d, tg_size, smem);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        s_buf[d] = mean_v * inv * (1.0f + float(k_norm_w[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint grp_idx = (p.start_pos + t_base) / p.compress_ratio;
        uint grp_start_pos = grp_idx * p.compress_ratio;
        uint half_r = p.rotary_dim >> 1;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, grp_start_pos, p.rotary_dim, p.rope_theta);
            comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d)] = bfloat(x0);
            comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d + half_r)] = bfloat(x1);
        } else if (d >= p.rotary_dim) {
            comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d)] = bfloat(s_buf[d]);
        }
    } else if (tgid == num_complete) {
        uint rem_start = num_complete * p.compress_ratio;
        uint rem = p.T - rem_start;
        for (uint r = 0u; r < rem; ++r) {
            k_tail[r * p.head_dim + d] = idx_qk[long(rem_start + r) * long(stride) + long(k_offset) + long(d)];
        }
    }
}

struct Q4QsaScoreParams {
    uint T;
    uint start_pos;
    uint num_groups_stride;
    uint idx_heads;
    uint idx_dim;
    uint compress_ratio;
};

// Grid: ((num_groups_stride + 127) / 128, T), TG: 128
kernel void qwen4_qsa_score_groups_kernel(
    device const bfloat* idx_q        [[buffer(0)]],
    device const bfloat* comp_k_cache [[buffer(1)]],
    device float* scores              [[buffer(2)]],
    constant Q4QsaScoreParams& p      [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    uint g = gid.x;
    uint t = gid.y;
    if (t >= p.T || g >= p.num_groups_stride) return;
    uint pos = p.start_pos + t;
    uint complete_groups = (pos + 1u) / p.compress_ratio;
    if (g >= complete_groups) {
        scores[long(t) * long(p.num_groups_stride) + long(g)] = -FLT_MAX;
        return;
    }
    device const bfloat4* ck4 = reinterpret_cast<device const bfloat4*>(comp_k_cache + long(g) * long(p.idx_dim));
    uint d4 = p.idx_dim >> 2;
    float total = 0.0f;
    for (uint h = 0u; h < p.idx_heads; ++h) {
        device const bfloat4* iq4 = reinterpret_cast<device const bfloat4*>(
            idx_q + (long(t) * long(p.idx_heads) + long(h)) * long(p.idx_dim));
        float dot = 0.0f;
        for (uint i = 0u; i < d4; ++i) {
            float4 qv = float4(iq4[i]);
            float4 kv = float4(ck4[i]);
            dot = fma(qv.x, kv.x, fma(qv.y, kv.y, fma(qv.z, kv.z, fma(qv.w, kv.w, dot))));
        }
        if (dot > 0.0f) total += dot;
    }
    scores[long(t) * long(p.num_groups_stride) + long(g)] = total * rsqrt(float(p.idx_dim));
}

struct Q4QsaTopkParams {
    uint T;
    uint start_pos;
    uint num_groups_stride;
    uint compress_ratio;
    uint group_budget;
};

// Grid: (T, 1), TG: 256
kernel void qwen4_qsa_topk_groups_kernel(
    device const float* scores      [[buffer(0)]],
    device int* selected_groups     [[buffer(1)]],
    constant Q4QsaTopkParams& p     [[buffer(2)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]])
{
    uint t = tgid;
    uint pos = p.start_pos + t;
    uint complete_groups = (pos + 1u) / p.compress_ratio;
    device int* out = selected_groups + long(t) * long(p.group_budget);

    if (complete_groups <= p.group_budget) {
        for (uint i = tid; i < p.group_budget; i += tg_size) {
            out[i] = (i < complete_groups) ? int(i) : -1;
        }
        return;
    }

    device const float* row = scores + long(t) * long(p.num_groups_stride);
    threadgroup float s_val[256];
    threadgroup int s_idx[256];

    uint sink_groups = min(4u, complete_groups);
    uint local_start = max(sink_groups, (complete_groups > 16u) ? (complete_groups - 16u) : 0u);
    uint reserved = sink_groups + (complete_groups - local_start);
    int rem_budget = (p.group_budget > reserved) ? int(p.group_budget - reserved) : 0;

    float local_min = FLT_MAX;
    float local_max = -FLT_MAX;
    for (uint g = sink_groups + tid; g < local_start; g += tg_size) {
        float v = row[g];
        if (v < local_min) local_min = v;
        if (v > local_max) local_max = v;
    }
    s_val[tid] = local_min;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && s_val[tid + s] < s_val[tid]) s_val[tid] = s_val[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float lo = s_val[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s_val[tid] = local_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && s_val[tid + s] > s_val[tid]) s_val[tid] = s_val[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float hi = s_val[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint it = 0u; it < 24u; ++it) {
        float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (uint g = sink_groups + tid; g < local_start; g += tg_size) {
            if (row[g] >= mid) ++cnt;
        }
        s_idx[tid] = cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1) {
            if (tid < s) s_idx[tid] += s_idx[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (s_idx[0] >= rem_budget) lo = mid;
        else hi = mid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float thresh = lo;

    if (tid == 0u) {
        uint wp = 0u;
        for (uint g = 0u; g < sink_groups && wp < p.group_budget; ++g) out[wp++] = int(g);
        for (uint g = local_start; g < complete_groups && wp < p.group_budget; ++g) out[wp++] = int(g);
        for (int g = int(local_start) - 1; g >= int(sink_groups) && wp < p.group_budget; --g) {
            if (row[g] > thresh) out[wp++] = g;
        }
        for (int g = int(local_start) - 1; g >= int(sink_groups) && wp < p.group_budget; --g) {
            if (row[g] == thresh) out[wp++] = g;
        }
        while (wp < p.group_budget) out[wp++] = -1;
    }
}

struct Q4SparseAttnParams {
    uint T;
    uint start_pos;
    uint Hq;
    uint Hkv;
    uint head_dim;
    uint compress_ratio;
    uint group_budget;
    uint use_sparse;
};

// Grid: (T, Hq), TG: head_dim (256)
kernel void qwen4_sparse_attn_kernel(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device const int* selected_groups [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant Q4SparseAttnParams& p   [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint d                           [[thread_index_in_threadgroup]],
    uint2 tg_size2                   [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.x;
    uint hq = tgid.y;
    uint hkv = hq / (p.Hq / p.Hkv);
    uint pos = p.start_pos + t;
    float scale = rsqrt(float(p.head_dim));

    long q_base = (long(t) * long(p.Hq) + long(hq)) * long(p.head_dim);
    float q_val = float(q[q_base + d]) * scale;

    threadgroup float smem[32];
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc = 0.0f;

    if (p.use_sparse == 0u || (pos + 1u) <= p.group_budget * p.compress_ratio) {
        for (uint kv_pos = 0u; kv_pos <= pos; ++kv_pos) {
            long kv_base = (long(kv_pos) * long(p.Hkv) + long(hkv)) * long(p.head_dim);
            float k_val = float(k_cache[kv_base + d]);
            float score = q4_tg_reduce_sum(q_val * k_val, d, tg_size, smem);
            float m_new = max(m_i, score);
            float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
            float pr = exp(score - m_new);
            l_i = l_i * alpha + pr;
            acc = acc * alpha + pr * float(v_cache[kv_base + d]);
            m_i = m_new;
        }
    } else {
        device const int* grps = selected_groups + long(t) * long(p.group_budget);
        for (uint gi = 0u; gi < p.group_budget; ++gi) {
            int g = grps[gi];
            if (g < 0) continue;
            uint base_p = uint(g) * p.compress_ratio;
            for (uint r = 0u; r < p.compress_ratio; ++r) {
                uint kv_pos = base_p + r;
                if (kv_pos <= pos) {
                    long kv_base = (long(kv_pos) * long(p.Hkv) + long(hkv)) * long(p.head_dim);
                    float k_val = float(k_cache[kv_base + d]);
                    float score = q4_tg_reduce_sum(q_val * k_val, d, tg_size, smem);
                    float m_new = max(m_i, score);
                    float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
                    float pr = exp(score - m_new);
                    l_i = l_i * alpha + pr;
                    acc = acc * alpha + pr * float(v_cache[kv_base + d]);
                    m_i = m_new;
                }
            }
        }
        uint complete_groups = (pos + 1u) / p.compress_ratio;
        uint tail_start = complete_groups * p.compress_ratio;
        for (uint kv_pos = tail_start; kv_pos <= pos; ++kv_pos) {
            long kv_base = (long(kv_pos) * long(p.Hkv) + long(hkv)) * long(p.head_dim);
            float k_val = float(k_cache[kv_base + d]);
            float score = q4_tg_reduce_sum(q_val * k_val, d, tg_size, smem);
            float m_new = max(m_i, score);
            float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
            float pr = exp(score - m_new);
            l_i = l_i * alpha + pr;
            acc = acc * alpha + pr * float(v_cache[kv_base + d]);
            m_i = m_new;
        }
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(float(gate[q_base + d]));
    out[q_base + d] = bfloat(o_val * g_val);
}

// GQA-8 Warp-Vectorized Sparse Attention for Prefill (head_dim=256, compress_ratio=4, Hq == Hkv * 8)
// Grid: (T, Hkv), TG: 256 (8 simdgroups = 8 Q heads per KV head, 32 lanes * 8 elems = 256)
kernel void qwen4_sparse_attn_prefill_gqa8_kernel(
    device const bfloat* q            [[buffer(0)]],
    device const bfloat* gate         [[buffer(1)]],
    device const bfloat* k_cache      [[buffer(2)]],
    device const bfloat* v_cache      [[buffer(3)]],
    device const int* selected_groups [[buffer(4)]],
    device bfloat* out                [[buffer(5)]],
    constant Q4SparseAttnParams& p    [[buffer(6)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint hkv = tgid.y;
    if (t >= p.T || hkv >= p.Hkv) return;
    uint hq = hkv * 8u + sg_id;
    uint pos = p.start_pos + t;
    const float scale = 0.0625f; // rsqrt(256.0f)

    long q_base = (long(t) * long(p.Hq) + long(hq)) * 256L + long(lane * 8u);
    device const bfloat4* q4 = reinterpret_cast<device const bfloat4*>(q + q_base);
    float4 q0 = float4(q4[0]) * scale;
    float4 q1 = float4(q4[1]) * scale;

    threadgroup bfloat4 s_K[4][64];
    threadgroup bfloat4 s_V[4][64];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    if (p.use_sparse == 0u || (pos + 1u) <= p.group_budget * p.compress_ratio) {
        uint n_blks = (pos + 4u) >> 2;
        for (uint b = 0u; b < n_blks; ++b) {
            uint base_p = b << 2;
            uint valid_cnt = min(4u, pos + 1u - base_p);
            if (sg_id < 4u) {
                if (sg_id < valid_cnt) {
                    long kv_base = (long(base_p + sg_id) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* k4 = reinterpret_cast<device const bfloat4*>(k_cache + kv_base);
                    s_K[sg_id][lane * 2u + 0u] = k4[0];
                    s_K[sg_id][lane * 2u + 1u] = k4[1];
                }
            } else {
                uint r = sg_id - 4u;
                if (r < valid_cnt) {
                    long kv_base = (long(base_p + r) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* v4 = reinterpret_cast<device const bfloat4*>(v_cache + kv_base);
                    s_V[r][lane * 2u + 0u] = v4[0];
                    s_V[r][lane * 2u + 1u] = v4[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0u; r < valid_cnt; ++r) {
                float4 k0 = float4(s_K[r][lane * 2u + 0u]);
                float4 k1 = float4(s_K[r][lane * 2u + 1u]);
                float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
                float m_new = max(m_i, sc);
                float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
                float pr = exp(sc - m_new);
                l_i = l_i * alpha + pr;
                m_i = m_new;
                float4 v0 = float4(s_V[r][lane * 2u + 0u]);
                float4 v1 = float4(s_V[r][lane * 2u + 1u]);
                acc0 = fma(v0, float4(pr), acc0 * alpha);
                acc1 = fma(v1, float4(pr), acc1 * alpha);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const int* grps = selected_groups + long(t) * long(p.group_budget);
        for (uint gi = 0u; gi < p.group_budget; ++gi) {
            int g = grps[gi];
            if (g < 0) continue;
            uint base_p = uint(g) * p.compress_ratio;
            uint valid_cnt = (base_p <= pos) ? min(4u, pos + 1u - base_p) : 0u;
            if (valid_cnt == 0u) continue;
            if (sg_id < 4u) {
                if (sg_id < valid_cnt) {
                    long kv_base = (long(base_p + sg_id) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* k4 = reinterpret_cast<device const bfloat4*>(k_cache + kv_base);
                    s_K[sg_id][lane * 2u + 0u] = k4[0];
                    s_K[sg_id][lane * 2u + 1u] = k4[1];
                }
            } else {
                uint r = sg_id - 4u;
                if (r < valid_cnt) {
                    long kv_base = (long(base_p + r) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* v4 = reinterpret_cast<device const bfloat4*>(v_cache + kv_base);
                    s_V[r][lane * 2u + 0u] = v4[0];
                    s_V[r][lane * 2u + 1u] = v4[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0u; r < valid_cnt; ++r) {
                float4 k0 = float4(s_K[r][lane * 2u + 0u]);
                float4 k1 = float4(s_K[r][lane * 2u + 1u]);
                float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
                float m_new = max(m_i, sc);
                float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
                float pr = exp(sc - m_new);
                l_i = l_i * alpha + pr;
                m_i = m_new;
                float4 v0 = float4(s_V[r][lane * 2u + 0u]);
                float4 v1 = float4(s_V[r][lane * 2u + 1u]);
                acc0 = fma(v0, float4(pr), acc0 * alpha);
                acc1 = fma(v1, float4(pr), acc1 * alpha);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        uint complete_groups = (pos + 1u) / p.compress_ratio;
        uint tail_start = complete_groups * p.compress_ratio;
        uint tail_cnt = (tail_start <= pos) ? (pos + 1u - tail_start) : 0u;
        if (tail_cnt > 0u) {
            if (sg_id < 4u) {
                if (sg_id < tail_cnt) {
                    long kv_base = (long(tail_start + sg_id) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* k4 = reinterpret_cast<device const bfloat4*>(k_cache + kv_base);
                    s_K[sg_id][lane * 2u + 0u] = k4[0];
                    s_K[sg_id][lane * 2u + 1u] = k4[1];
                }
            } else {
                uint r = sg_id - 4u;
                if (r < tail_cnt) {
                    long kv_base = (long(tail_start + r) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* v4 = reinterpret_cast<device const bfloat4*>(v_cache + kv_base);
                    s_V[r][lane * 2u + 0u] = v4[0];
                    s_V[r][lane * 2u + 1u] = v4[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0u; r < tail_cnt; ++r) {
                float4 k0 = float4(s_K[r][lane * 2u + 0u]);
                float4 k1 = float4(s_K[r][lane * 2u + 1u]);
                float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
                float m_new = max(m_i, sc);
                float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
                float pr = exp(sc - m_new);
                l_i = l_i * alpha + pr;
                m_i = m_new;
                float4 v0 = float4(s_V[r][lane * 2u + 0u]);
                float4 v1 = float4(s_V[r][lane * 2u + 1u]);
                acc0 = fma(v0, float4(pr), acc0 * alpha);
                acc1 = fma(v1, float4(pr), acc1 * alpha);
            }
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device const bfloat4* g4 = reinterpret_cast<device const bfloat4*>(gate + q_base);
    float4 g0 = float4(g4[0]);
    float4 g1 = float4(g4[1]);
    float4 o0 = (acc0 * inv_l) * float4(q4_sigmoid(g0.x), q4_sigmoid(g0.y), q4_sigmoid(g0.z), q4_sigmoid(g0.w));
    float4 o1 = (acc1 * inv_l) * float4(q4_sigmoid(g1.x), q4_sigmoid(g1.y), q4_sigmoid(g1.z), q4_sigmoid(g1.w));
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out + q_base);
    out4[0] = bfloat4(o0);
    out4[1] = bfloat4(o1);
}

kernel void qwen4_sparse_attn_gathered_gqa8_kernel(
    device const bfloat* q             [[buffer(0)]],
    device const bfloat* gate          [[buffer(1)]],
    device const bfloat* k_gather      [[buffer(2)]],
    device const bfloat* v_gather      [[buffer(3)]],
    device const int* selected_local   [[buffer(4)]],
    device const uint* tail_local      [[buffer(5)]],
    device bfloat* out                 [[buffer(6)]],
    constant Q4SparseAttnParams& p     [[buffer(7)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint hkv = tgid.y;
    if (t >= p.T || hkv >= p.Hkv) return;
    uint hq = hkv * 8u + sg_id;
    uint pos = p.start_pos + t;
    const float scale = 0.0625f;

    long q_base = (long(t) * long(p.Hq) + long(hq)) * 256L + long(lane * 8u);
    device const bfloat4* q4 = reinterpret_cast<device const bfloat4*>(q + q_base);
    float4 q0 = float4(q4[0]) * scale;
    float4 q1 = float4(q4[1]) * scale;

    threadgroup bfloat4 s_K[4][64];
    threadgroup bfloat4 s_V[4][64];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    device const int* grps = selected_local + long(t) * long(p.group_budget);
    for (uint gi = 0u; gi < p.group_budget; ++gi) {
        int loc = grps[gi];
        if (loc < 0) continue;
        uint base_p = uint(loc) * p.compress_ratio;
        if (sg_id < 4u) {
            long kv_base = (long(base_p + sg_id) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
            device const bfloat4* k4 = reinterpret_cast<device const bfloat4*>(k_gather + kv_base);
            s_K[sg_id][lane * 2u + 0u] = k4[0];
            s_K[sg_id][lane * 2u + 1u] = k4[1];
        } else {
            uint r = sg_id - 4u;
            long kv_base = (long(base_p + r) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
            device const bfloat4* v4 = reinterpret_cast<device const bfloat4*>(v_gather + kv_base);
            s_V[r][lane * 2u + 0u] = v4[0];
            s_V[r][lane * 2u + 1u] = v4[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 4u; ++r) {
            float4 k0 = float4(s_K[r][lane * 2u + 0u]);
            float4 k1 = float4(s_K[r][lane * 2u + 1u]);
            float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
            float m_new = max(m_i, sc);
            float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
            float pr = exp(sc - m_new);
            l_i = l_i * alpha + pr;
            m_i = m_new;
            float4 v0 = float4(s_V[r][lane * 2u + 0u]);
            float4 v1 = float4(s_V[r][lane * 2u + 1u]);
            acc0 = fma(v0, float4(pr), acc0 * alpha);
            acc1 = fma(v1, float4(pr), acc1 * alpha);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint complete_groups = (pos + 1u) / p.compress_ratio;
    uint tail_start = complete_groups * p.compress_ratio;
    uint tail_cnt = (tail_start <= pos) ? (pos + 1u - tail_start) : 0u;
    if (tail_cnt > 0u) {
        uint tbase = tail_local[t] * p.compress_ratio;
        if (sg_id < 4u) {
            if (sg_id < tail_cnt) {
                long kv_base = (long(tbase + sg_id) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                device const bfloat4* k4 = reinterpret_cast<device const bfloat4*>(k_gather + kv_base);
                s_K[sg_id][lane * 2u + 0u] = k4[0];
                s_K[sg_id][lane * 2u + 1u] = k4[1];
            }
        } else {
            uint r = sg_id - 4u;
            if (r < tail_cnt) {
                long kv_base = (long(tbase + r) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                device const bfloat4* v4 = reinterpret_cast<device const bfloat4*>(v_gather + kv_base);
                s_V[r][lane * 2u + 0u] = v4[0];
                s_V[r][lane * 2u + 1u] = v4[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < tail_cnt; ++r) {
            float4 k0 = float4(s_K[r][lane * 2u + 0u]);
            float4 k1 = float4(s_K[r][lane * 2u + 1u]);
            float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
            float m_new = max(m_i, sc);
            float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
            float pr = exp(sc - m_new);
            l_i = l_i * alpha + pr;
            m_i = m_new;
            float4 v0 = float4(s_V[r][lane * 2u + 0u]);
            float4 v1 = float4(s_V[r][lane * 2u + 1u]);
            acc0 = fma(v0, float4(pr), acc0 * alpha);
            acc1 = fma(v1, float4(pr), acc1 * alpha);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device const bfloat4* g4 = reinterpret_cast<device const bfloat4*>(gate + q_base);
    float4 g0 = float4(g4[0]);
    float4 g1 = float4(g4[1]);
    float4 o0 = (acc0 * inv_l) * float4(q4_sigmoid(g0.x), q4_sigmoid(g0.y), q4_sigmoid(g0.z), q4_sigmoid(g0.w));
    float4 o1 = (acc1 * inv_l) * float4(q4_sigmoid(g1.x), q4_sigmoid(g1.y), q4_sigmoid(g1.z), q4_sigmoid(g1.w));
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out + q_base);
    out4[0] = bfloat4(o0);
    out4[1] = bfloat4(o1);
}

// Tiled FlashAttention for Dense Causal QSA Prefill (HD=256, Bq=32, Bk=32, simdgroup_float8x8)
// Splits 256 output dims across 2 TGs (tgid.z = 0..1 -> 128 dims each) so s_O fits in 16 KiB!
// Grid: ((T + 31) / 32, Hq, 2), TG: 128 (4 simdgroups, 28 KiB TG mem)
kernel void qwen4_flash_attn_dense_tiled_kernel(
    device const bfloat* q          [[buffer(0)]],
    device const bfloat* gate       [[buffer(1)]],
    device const bfloat* k_cache    [[buffer(2)]],
    device const bfloat* v_cache    [[buffer(3)]],
    device bfloat* out              [[buffer(4)]],
    constant Q4SparseAttnParams& p  [[buffer(5)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint HD = 256u;
    uint q_base_t = tgid.x * BQ;
    uint hq = tgid.y;
    uint d_half = tgid.z;
    if (q_base_t >= p.T || hq >= p.Hq) return;

    uint gqa = p.Hq / p.Hkv;
    uint hkv = hq / gqa;
    uint d_out_base = d_half * 128u;
    const float scale = 0.0625f;

    uint q_valid = min(BQ, p.T - q_base_t);
    uint max_q_pos = p.start_pos + q_base_t + q_valid - 1u;

    threadgroup float s_O[32][128]; // 16 KiB
    threadgroup float s_Q[32][32];  // 4 KiB
    threadgroup float s_K[32][32];  // 4 KiB
    threadgroup float s_S[32][32];  // 4 KiB (total = 28 KiB)
    threadgroup float s_alpha[32];

    for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
        s_O[idx >> 7][idx & 127u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_row[8];
    float l_row[8];
    for (uint r = 0u; r < 8u; ++r) {
        m_row[r] = -FLT_MAX;
        l_row[r] = 0.0f;
    }

    uint r0 = sg_id * 8u;
    for (uint k_base = 0u; k_base <= max_q_pos; k_base += BK) {
        uint k_valid = min(BK, max_q_pos + 1u - k_base);

        simdgroup_float8x8 s_acc[4];
        for (uint ci = 0u; ci < 4u; ++ci)
            s_acc[ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d0 = 0u; d0 < HD; d0 += 32u) {
            for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint d = idx & 31u;
                float qv = (r < q_valid)
                    ? float(q[(long(q_base_t + r) * long(p.Hq) + long(hq)) * 256L + long(d0 + d)])
                    : 0.0f;
                float kv = (r < k_valid)
                    ? float(k_cache[(long(k_base + r) * long(p.Hkv) + long(hkv)) * 256L + long(d0 + d)])
                    : 0.0f;
                s_Q[r][d] = qv;
                s_K[r][d] = kv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 qm;
                simdgroup_load(qm, &s_Q[r0][kk], 32);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_float8x8 km;
                    simdgroup_load(km, &s_K[ci * 8u][kk], 32, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_acc[ci], qm, km, s_acc[ci]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint ci = 0u; ci < 4u; ++ci)
            simdgroup_store(s_acc[ci], &s_S[r0][ci * 8u], 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 8u; ++r) {
            uint q_r = r0 + r;
            uint q_pos = p.start_pos + q_base_t + q_r;
            uint k_pos = k_base + lane;
            float sc = (q_r < q_valid && lane < k_valid && k_pos <= q_pos)
                ? (s_S[q_r][lane] * scale) : -FLT_MAX;
            float row_max = simd_max(sc);
            float m_new = max(m_row[r], row_max);
            float alpha = (m_row[r] > -1e30f && m_new > -1e30f) ? exp(m_row[r] - m_new) : 0.0f;
            float pr = (sc > -1e30f && m_new > -1e30f) ? exp(sc - m_new) : 0.0f;
            float p_sum = simd_sum(pr);
            l_row[r] = l_row[r] * alpha + p_sum;
            m_row[r] = m_new;
            s_S[q_r][lane] = pr;
            if (lane == 0u) s_alpha[q_r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint dv = 0u; dv < 128u; dv += 32u) {
            for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint d = idx & 31u;
                s_K[r][d] = (r < k_valid)
                    ? float(v_cache[(long(k_base + r) * long(p.Hkv) + long(hkv)) * 256L + long(d_out_base + dv + d)])
                    : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 pv[4];
            for (uint ci = 0u; ci < 4u; ++ci)
                pv[ci] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_float8x8 pm;
                simdgroup_load(pm, &s_S[r0][kk], 32);
                for (uint ci = 0u; ci < 4u; ++ci) {
                    simdgroup_float8x8 vm;
                    simdgroup_load(vm, &s_K[kk][ci * 8u], 32);
                    simdgroup_multiply_accumulate(pv[ci], pm, vm, pv[ci]);
                }
            }
            for (uint ci = 0u; ci < 4u; ++ci)
                simdgroup_store(pv[ci], &s_Q[r0][ci * 8u], 32);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
                uint r = idx >> 5;
                uint d = idx & 31u;
                s_O[r][dv + d] = s_O[r][dv + d] * s_alpha[r] + s_Q[r][d];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lane == 0u) {
        for (uint r = 0u; r < 8u; ++r) {
            s_alpha[r0 + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
        uint r = idx >> 7;
        uint d = idx & 127u;
        if (r < q_valid) {
            long o_idx = (long(q_base_t + r) * long(p.Hq) + long(hq)) * 256L + long(d_out_base + d);
            float g = float(gate[o_idx]);
            out[o_idx] = bfloat((s_O[r][d] * s_alpha[r]) * q4_sigmoid(g));
        }
    }
}

struct Q4SparseAttnSplitKParams {
    uint T;
    uint start_pos;
    uint Hq;
    uint Hkv;
    uint head_dim;
    uint compress_ratio;
    uint group_budget;
    uint use_sparse;
    uint split_k;
};

// GQA-8 Split-K FlashDecoding (head_dim=256, compress_ratio=4, Hq == Hkv * 8)
// Grid: (T, Hkv, split_k), TG: 256 (8 simdgroups = 8 Q heads per KV head)
kernel void qwen4_sparse_attn_splitk_kernel(
    device const bfloat* q             [[buffer(0)]],
    device const bfloat* k_cache       [[buffer(1)]],
    device const bfloat* v_cache       [[buffer(2)]],
    device const int* selected_groups  [[buffer(3)]],
    device float* part_o               [[buffer(4)]], // [T, Hq, split_k, 256]
    device float* part_ml              [[buffer(5)]], // [T, Hq, split_k, 2]
    constant Q4SparseAttnSplitKParams& p [[buffer(6)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sg_id                         [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint hkv = tgid.y;
    uint s = tgid.z;
    if (t >= p.T || hkv >= p.Hkv || s >= p.split_k) return;
    uint hq = hkv * 8u + sg_id;
    uint pos = p.start_pos + t;
    const float scale = 0.0625f;

    long q_base = (long(t) * long(p.Hq) + long(hq)) * 256L + long(lane * 8u);
    device const bfloat4* q4 = reinterpret_cast<device const bfloat4*>(q + q_base);
    float4 q0 = float4(q4[0]) * scale;
    float4 q1 = float4(q4[1]) * scale;

    threadgroup bfloat4 s_K[4][64];
    threadgroup bfloat4 s_V[4][64];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    if (p.use_sparse == 0u || (pos + 1u) <= p.group_budget * p.compress_ratio) {
        uint n_blks = (pos + 4u) >> 2;
        uint b_start = (n_blks * s) / p.split_k;
        uint b_end   = (n_blks * (s + 1u)) / p.split_k;
        for (uint b = b_start; b < b_end; ++b) {
            uint base_p = b << 2;
            uint valid_cnt = min(4u, pos + 1u - base_p);
            if (sg_id < 4u) {
                if (sg_id < valid_cnt) {
                    long kv_base = (long(base_p + sg_id) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* k4 = reinterpret_cast<device const bfloat4*>(k_cache + kv_base);
                    s_K[sg_id][lane * 2u + 0u] = k4[0];
                    s_K[sg_id][lane * 2u + 1u] = k4[1];
                }
            } else {
                uint r = sg_id - 4u;
                if (r < valid_cnt) {
                    long kv_base = (long(base_p + r) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* v4 = reinterpret_cast<device const bfloat4*>(v_cache + kv_base);
                    s_V[r][lane * 2u + 0u] = v4[0];
                    s_V[r][lane * 2u + 1u] = v4[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0u; r < valid_cnt; ++r) {
                float4 k0 = float4(s_K[r][lane * 2u + 0u]);
                float4 k1 = float4(s_K[r][lane * 2u + 1u]);
                float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
                float m_new = max(m_i, sc);
                float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
                float pr = exp(sc - m_new);
                l_i = l_i * alpha + pr;
                m_i = m_new;
                float4 v0 = float4(s_V[r][lane * 2u + 0u]);
                float4 v1 = float4(s_V[r][lane * 2u + 1u]);
                acc0 = fma(v0, float4(pr), acc0 * alpha);
                acc1 = fma(v1, float4(pr), acc1 * alpha);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        device const int* grps = selected_groups + long(t) * long(p.group_budget);
        uint gi_start = (p.group_budget * s) / p.split_k;
        uint gi_end   = (p.group_budget * (s + 1u)) / p.split_k;
        for (uint gi = gi_start; gi < gi_end; ++gi) {
            int g = grps[gi];
            if (g < 0) continue;
            uint base_p = uint(g) * p.compress_ratio;
            uint valid_cnt = (base_p <= pos) ? min(4u, pos + 1u - base_p) : 0u;
            if (valid_cnt == 0u) continue;
            if (sg_id < 4u) {
                if (sg_id < valid_cnt) {
                    long kv_base = (long(base_p + sg_id) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* k4 = reinterpret_cast<device const bfloat4*>(k_cache + kv_base);
                    s_K[sg_id][lane * 2u + 0u] = k4[0];
                    s_K[sg_id][lane * 2u + 1u] = k4[1];
                }
            } else {
                uint r = sg_id - 4u;
                if (r < valid_cnt) {
                    long kv_base = (long(base_p + r) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                    device const bfloat4* v4 = reinterpret_cast<device const bfloat4*>(v_cache + kv_base);
                    s_V[r][lane * 2u + 0u] = v4[0];
                    s_V[r][lane * 2u + 1u] = v4[1];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint r = 0u; r < valid_cnt; ++r) {
                float4 k0 = float4(s_K[r][lane * 2u + 0u]);
                float4 k1 = float4(s_K[r][lane * 2u + 1u]);
                float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
                float m_new = max(m_i, sc);
                float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
                float pr = exp(sc - m_new);
                l_i = l_i * alpha + pr;
                m_i = m_new;
                float4 v0 = float4(s_V[r][lane * 2u + 0u]);
                float4 v1 = float4(s_V[r][lane * 2u + 1u]);
                acc0 = fma(v0, float4(pr), acc0 * alpha);
                acc1 = fma(v1, float4(pr), acc1 * alpha);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (s == p.split_k - 1u) {
            uint complete_groups = (pos + 1u) / p.compress_ratio;
            uint tail_start = complete_groups * p.compress_ratio;
            uint tail_cnt = (tail_start <= pos) ? (pos + 1u - tail_start) : 0u;
            if (tail_cnt > 0u) {
                if (sg_id < 4u) {
                    if (sg_id < tail_cnt) {
                        long kv_base = (long(tail_start + sg_id) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                        device const bfloat4* k4 = reinterpret_cast<device const bfloat4*>(k_cache + kv_base);
                        s_K[sg_id][lane * 2u + 0u] = k4[0];
                        s_K[sg_id][lane * 2u + 1u] = k4[1];
                    }
                } else {
                    uint r = sg_id - 4u;
                    if (r < tail_cnt) {
                        long kv_base = (long(tail_start + r) * long(p.Hkv) + long(hkv)) * 256L + long(lane * 8u);
                        device const bfloat4* v4 = reinterpret_cast<device const bfloat4*>(v_cache + kv_base);
                        s_V[r][lane * 2u + 0u] = v4[0];
                        s_V[r][lane * 2u + 1u] = v4[1];
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint r = 0u; r < tail_cnt; ++r) {
                    float4 k0 = float4(s_K[r][lane * 2u + 0u]);
                    float4 k1 = float4(s_K[r][lane * 2u + 1u]);
                    float sc = simd_sum(dot(q0, k0) + dot(q1, k1));
                    float m_new = max(m_i, sc);
                    float alpha = (m_i > -1e30f) ? exp(m_i - m_new) : 0.0f;
                    float pr = exp(sc - m_new);
                    l_i = l_i * alpha + pr;
                    m_i = m_new;
                    float4 v0 = float4(s_V[r][lane * 2u + 0u]);
                    float4 v1 = float4(s_V[r][lane * 2u + 1u]);
                    acc0 = fma(v0, float4(pr), acc0 * alpha);
                    acc1 = fma(v1, float4(pr), acc1 * alpha);
                }
            }
        }
    }

    long ml_idx = ((long(t) * long(p.Hq) + long(hq)) * long(p.split_k) + long(s)) * 2L;
    if (lane == 0u) {
        part_ml[ml_idx]     = m_i;
        part_ml[ml_idx + 1] = l_i;
    }
    long o_base = ((long(t) * long(p.Hq) + long(hq)) * long(p.split_k) + long(s)) * 256L + long(lane * 8u);
    device float4* po4 = reinterpret_cast<device float4*>(part_o + o_base);
    po4[0] = acc0;
    po4[1] = acc1;
}

// Grid: (T, Hq), TG: 256
kernel void qwen4_sparse_attn_splitk_reduce_kernel(
    device const float* part_o         [[buffer(0)]],
    device const float* part_ml        [[buffer(1)]],
    device const bfloat* gate          [[buffer(2)]],
    device bfloat* out                 [[buffer(3)]],
    constant Q4SparseAttnSplitKParams& p [[buffer(4)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint d                             [[thread_index_in_threadgroup]])
{
    uint t = tgid.x;
    uint hq = tgid.y;
    if (t >= p.T || hq >= p.Hq || d >= 256u) return;

    float m_max = -FLT_MAX;
    long ml_base = (long(t) * long(p.Hq) + long(hq)) * long(p.split_k) * 2L;
    for (uint s = 0u; s < p.split_k; ++s) {
        float m_s = part_ml[ml_base + long(s) * 2L];
        float l_s = part_ml[ml_base + long(s) * 2L + 1L];
        if (l_s > 0.0f && m_s > m_max) m_max = m_s;
    }
    float l_tot = 0.0f;
    float o_acc = 0.0f;
    long o_base = (long(t) * long(p.Hq) + long(hq)) * long(p.split_k) * 256L + long(d);
    for (uint s = 0u; s < p.split_k; ++s) {
        float l_s = part_ml[ml_base + long(s) * 2L + 1L];
        if (l_s > 0.0f) {
            float m_s = part_ml[ml_base + long(s) * 2L];
            float w = exp(m_s - m_max);
            l_tot += w * l_s;
            o_acc += w * part_o[o_base + long(s) * 256L];
        }
    }
    float o_val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    long q_base = (long(t) * long(p.Hq) + long(hq)) * 256L + long(d);
    float g_val = q4_sigmoid(float(gate[q_base]));
    out[q_base] = bfloat(o_val * g_val);
}

// ---------------------------------------------------------------------------
// 6. MoE Router (E=256, top-8, softmax + norm_topk_prob)
// ---------------------------------------------------------------------------
struct Q4MoeRouterParams {
    uint E;
    uint K;
    uint norm_topk_prob;
};

// Grid: (T, 1), TG: 256
kernel void qwen4_moe_router_kernel(
    device const bfloat* logits    [[buffer(0)]],
    device int* topk_ids           [[buffer(1)]],
    device float* topk_weights     [[buffer(2)]],
    constant Q4MoeRouterParams& p  [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint tg_size                   [[threads_per_threadgroup]])
{
    uint t = tgid;
    threadgroup float s_prob[256];
    threadgroup float smem[32];

    float val = (tid < p.E) ? float(logits[long(t) * long(p.E) + long(tid)]) : -FLT_MAX;
    s_prob[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && s_prob[tid + s] > s_prob[tid]) s_prob[tid] = s_prob[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_v = s_prob[0];
    float ex = (tid < p.E) ? exp(val - max_v) : 0.0f;
    float sum_ex = q4_tg_reduce_sum(ex, tid, tg_size, smem);
    s_prob[tid] = ex / sum_ex;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel top-K selection across all 256 threads (K iterations of 2-stage simd_max)
    threadgroup float s_max_v[8];
    threadgroup int   s_max_i[8];
    threadgroup float s_wsum;

    float my_v = (tid < p.E) ? s_prob[tid] : -2.0f;
    int   my_i = int(tid);
    uint  sg_id = tid >> 5;
    uint  lane  = tid & 31u;

    if (tid == 0u) s_wsum = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.K; ++k) {
        // Reduce within simdgroup: find max value, breaking ties by smallest index
        float best_v = my_v;
        int   best_i = my_i;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int   oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_max_v[sg_id] = best_v;
            s_max_i[sg_id] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float gv = (lane < 8u) ? s_max_v[lane] : -2.0f;
            int   gi = (lane < 8u) ? s_max_i[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(gv, off);
                int   oi = simd_shuffle_down(gi, off);
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0u) {
                s_max_v[0] = gv;
                s_max_i[0] = gi;
                topk_ids[t * p.K + k] = gi;
                topk_weights[t * p.K + k] = gv;
                s_wsum += gv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my_i == s_max_i[0]) {
            my_v = -2.0f;
        }
    }

    if (p.norm_topk_prob != 0u && tid < p.K && s_wsum > 0.0f) {
        topk_weights[t * p.K + tid] /= s_wsum;
    }
}

struct Q4MoeRouterPruneParams {
    uint E;
    uint K;
    uint norm_topk_prob;
    uint prune_k;
    uint prune_limit;
};

// Dynamic top-K prefill router: for tokens t < prune_limit, selects top-prune_k experts with
// norm-preserving weight renormalization and marks pruned slots (k >= prune_k) as id=-1, weight=0.
// Tokens t >= prune_limit keep exact full top-K routing.
// Grid: (T, 1), TG: 256
kernel void qwen4_moe_router_prefill_prune_kernel(
    device const bfloat* logits         [[buffer(0)]],
    device int* topk_ids                [[buffer(1)]],
    device float* topk_weights          [[buffer(2)]],
    constant Q4MoeRouterPruneParams& p  [[buffer(3)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]],
    uint tg_size                        [[threads_per_threadgroup]])
{
    uint t = tgid;
    threadgroup float s_prob[256];
    threadgroup float smem[32];

    float val = (tid < p.E) ? float(logits[long(t) * long(p.E) + long(tid)]) : -FLT_MAX;
    s_prob[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s && s_prob[tid + s] > s_prob[tid]) s_prob[tid] = s_prob[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float max_v = s_prob[0];
    float ex = (tid < p.E) ? exp(val - max_v) : 0.0f;
    float sum_ex = q4_tg_reduce_sum(ex, tid, tg_size, smem);
    s_prob[tid] = ex / sum_ex;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float s_max_v[8];
    threadgroup int   s_max_i[8];
    threadgroup float s_wsum;

    float my_v = (tid < p.E) ? s_prob[tid] : -2.0f;
    int   my_i = int(tid);
    uint  sg_id = tid >> 5;
    uint  lane  = tid & 31u;

    const bool do_prune = (t < p.prune_limit && p.prune_k > 0u && p.prune_k < p.K);
    const uint k_active = do_prune ? p.prune_k : p.K;

    if (tid == 0u) s_wsum = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < k_active; ++k) {
        float best_v = my_v;
        int   best_i = my_i;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(best_v, off);
            int   oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            s_max_v[sg_id] = best_v;
            s_max_i[sg_id] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0u) {
            float gv = (lane < 8u) ? s_max_v[lane] : -2.0f;
            int   gi = (lane < 8u) ? s_max_i[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(gv, off);
                int   oi = simd_shuffle_down(gi, off);
                if (ov > gv || (ov == gv && oi < gi)) {
                    gv = ov;
                    gi = oi;
                }
            }
            if (lane == 0u) {
                s_max_v[0] = gv;
                s_max_i[0] = gi;
                topk_ids[t * p.K + k] = gi;
                topk_weights[t * p.K + k] = gv;
                s_wsum += gv;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my_i == s_max_i[0]) {
            my_v = -2.0f;
        }
    }

    if (tid >= k_active && tid < p.K) {
        topk_ids[t * p.K + tid] = -1;
        topk_weights[t * p.K + tid] = 0.0f;
    }

    if ((p.norm_topk_prob != 0u || do_prune) && tid < k_active && s_wsum > 0.0f) {
        topk_weights[t * p.K + tid] /= s_wsum;
    }
}

// ---------------------------------------------------------------------------
// 7. ModelOpt NVFP4 MoE (group_size=16) + SwiGLU + Gated Shared Expert
// ---------------------------------------------------------------------------
struct Q4MoeNvfp4Params {
    uint D;
    uint inter;
    uint K;
    uint e_count;
};

inline float q4_nvfp4_dot16(uint2 b2, float4 x0, float4 x1, float4 x2, float4 x3) {
    uint w0 = b2.x;
    uint w1 = b2.y;
    float s = fma(x0.x, kQ4E2M1Lut[w0 & 0xFu],
              fma(x0.y, kQ4E2M1Lut[(w0 >> 4) & 0xFu],
              fma(x0.z, kQ4E2M1Lut[(w0 >> 8) & 0xFu],
                  x0.w * kQ4E2M1Lut[(w0 >> 12) & 0xFu])));
    s = fma(x1.x, kQ4E2M1Lut[(w0 >> 16) & 0xFu],
        fma(x1.y, kQ4E2M1Lut[(w0 >> 20) & 0xFu],
        fma(x1.z, kQ4E2M1Lut[(w0 >> 24) & 0xFu],
        fma(x1.w, kQ4E2M1Lut[(w0 >> 28) & 0xFu], s))));
    s = fma(x2.x, kQ4E2M1Lut[w1 & 0xFu],
        fma(x2.y, kQ4E2M1Lut[(w1 >> 4) & 0xFu],
        fma(x2.z, kQ4E2M1Lut[(w1 >> 8) & 0xFu],
        fma(x2.w, kQ4E2M1Lut[(w1 >> 12) & 0xFu], s))));
    s = fma(x3.x, kQ4E2M1Lut[(w1 >> 16) & 0xFu],
        fma(x3.y, kQ4E2M1Lut[(w1 >> 20) & 0xFu],
        fma(x3.z, kQ4E2M1Lut[(w1 >> 24) & 0xFu],
        fma(x3.w, kQ4E2M1Lut[(w1 >> 28) & 0xFu], s))));
    return s;
}

// Pass 1 (2-row reuse): gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, (inter + 7) / 8), TG: 128 (4 simdgroups, 2 output rows per simdgroup)
kernel void qwen4_moe_nvfp4_gate_up_2row_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const uchar* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const uchar* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint tk = tgid.x;
    uint t = tk / p.K;
    int e = topk_ids[tk];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row0 = tgid.y * 8u + sg_id * 2u;
    if (row0 >= p.inter) return;
    uint row1 = row0 + 1u;
    bool has1 = (row1 < p.inter);

    long w_stride_row = long(p.D) / 2L;
    long sc_stride_row = long(p.D) / 16L;
    long base_w0 = (long(e) * long(p.inter) + long(row0)) * w_stride_row;
    long base_sc0 = (long(e) * long(p.inter) + long(row0)) * sc_stride_row;

    device const uint2* wg0 = reinterpret_cast<device const uint2*>(w_gate + base_w0);
    device const uchar* wg_sc0 = w_gate_sc + base_sc0;
    device const uint2* wu0 = reinterpret_cast<device const uint2*>(w_up + base_w0);
    device const uchar* wu_sc0 = w_up_sc + base_sc0;

    device const uint2* wg1 = has1 ? reinterpret_cast<device const uint2*>(w_gate + base_w0 + w_stride_row) : wg0;
    device const uchar* wg_sc1 = has1 ? (w_gate_sc + base_sc0 + sc_stride_row) : wg_sc0;
    device const uint2* wu1 = has1 ? reinterpret_cast<device const uint2*>(w_up + base_w0 + w_stride_row) : wu0;
    device const uchar* wu_sc1 = has1 ? (w_up_sc + base_sc0 + sc_stride_row) : wu_sc0;

    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g0 = 0.0f, acc_u0 = 0.0f;
    float acc_g1 = 0.0f, acc_u1 = 0.0f;
    uint num_groups = p.D >> 4;
    for (uint g = lane; g < num_groups; g += 32u) {
        float4 xv0 = float4(x4[g * 4u + 0u]);
        float4 xv1 = float4(x4[g * 4u + 1u]);
        float4 xv2 = float4(x4[g * 4u + 2u]);
        float4 xv3 = float4(x4[g * 4u + 3u]);

        acc_g0 = fma(q4_nvfp4_dot16(wg0[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wg_sc0[g]], acc_g0);
        acc_u0 = fma(q4_nvfp4_dot16(wu0[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wu_sc0[g]], acc_u0);
        if (has1) {
            acc_g1 = fma(q4_nvfp4_dot16(wg1[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wg_sc1[g]], acc_g1);
            acc_u1 = fma(q4_nvfp4_dot16(wu1[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wu_sc1[g]], acc_u1);
        }
    }
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    acc_g0 = simd_sum(acc_g0) * gs_g;
    acc_u0 = simd_sum(acc_u0) * gs_u;
    if (has1) {
        acc_g1 = simd_sum(acc_g1) * gs_g;
        acc_u1 = simd_sum(acc_u1) * gs_u;
    }
    if (lane == 0u) {
        long out_base = long(tk) * long(p.inter);
        act_buf[out_base + long(row0)] = bfloat(q4_silu(acc_g0) * acc_u0);
        if (has1) act_buf[out_base + long(row1)] = bfloat(q4_silu(acc_g1) * acc_u1);
    }
}

// Pass 2 (2-row reuse): down_proj weighted sum across K experts -> out[t, D]
// Grid: (T, (D + 7) / 8), TG: 128 (4 simdgroups, 2 output dims per simdgroup)
kernel void qwen4_moe_nvfp4_down_2row_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const uchar* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint d0 = tgid.y * 8u + sg_id * 2u;
    if (d0 >= p.D) return;
    uint d1 = d0 + 1u;
    bool has1 = (d1 < p.D);

    long w_stride_row = long(p.inter) / 2L;
    long sc_stride_row = long(p.inter) / 16L;
    uint num_groups = p.inter >> 4;

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int e = topk_ids[tk];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float w_eff = w_down_gs[e] * topk_weights[tk];
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk) * long(p.inter));
        long base_w0 = (long(e) * long(p.D) + long(d0)) * w_stride_row;
        long base_sc0 = (long(e) * long(p.D) + long(d0)) * sc_stride_row;
        device const uint2* wd0 = reinterpret_cast<device const uint2*>(w_down + base_w0);
        device const uchar* wd_sc0 = w_down_sc + base_sc0;
        device const uint2* wd1 = has1 ? reinterpret_cast<device const uint2*>(w_down + base_w0 + w_stride_row) : wd0;
        device const uchar* wd_sc1 = has1 ? (w_down_sc + base_sc0 + sc_stride_row) : wd_sc0;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            float4 av0 = float4(a4[g * 4u + 0u]);
            float4 av1 = float4(a4[g * 4u + 1u]);
            float4 av2 = float4(a4[g * 4u + 2u]);
            float4 av3 = float4(a4[g * 4u + 3u]);
            acc0 = fma(q4_nvfp4_dot16(wd0[g], av0, av1, av2, av3), kQ4E4M3Lut[wd_sc0[g]], acc0);
            if (has1) {
                acc1 = fma(q4_nvfp4_dot16(wd1[g], av0, av1, av2, av3), kQ4E4M3Lut[wd_sc1[g]], acc1);
            }
        }
        tot0 = fma(simd_sum(acc0), w_eff, tot0);
        if (has1) tot1 = fma(simd_sum(acc1), w_eff, tot1);
    }
    if (lane == 0u) {
        long out_base = long(t) * long(p.D);
        out[out_base + long(d0)] = bfloat(tot0);
        if (has1) out[out_base + long(d1)] = bfloat(tot1);
    }
}

// Pass 1: gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, (inter + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output row)
kernel void qwen4_moe_nvfp4_gate_up_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const uchar* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const uchar* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint tk = tgid.x;
    uint t = tk / p.K;
    int e = topk_ids[tk];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    long w_stride_row = long(p.D) / 2L;
    long sc_stride_row = long(p.D) / 16L;
    long e_w_off = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long e_sc_off = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w_gate + e_w_off);
    device const uchar* wg_sc = w_gate_sc + e_sc_off;
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w_up + e_w_off);
    device const uchar* wu_sc = w_up_sc + e_sc_off;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint num_groups = p.D >> 4;
    for (uint g = lane; g < num_groups; g += 32u) {
        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
        uint2 bg2 = wg2[g];
        uint2 bu2 = wu2[g];

        float4 xv0 = float4(x4[g * 4u + 0u]);
        float4 xv1 = float4(x4[g * 4u + 1u]);
        float4 xv2 = float4(x4[g * 4u + 2u]);
        float4 xv3 = float4(x4[g * 4u + 3u]);

        uint gw = bg2.x;
        uint uw = bu2.x;
        float lg = xv0.x * q4_e2m1_to_f32(gw & 0xFu)        + xv0.y * q4_e2m1_to_f32((gw >> 4) & 0xFu)
                 + xv0.z * q4_e2m1_to_f32((gw >> 8) & 0xFu)  + xv0.w * q4_e2m1_to_f32((gw >> 12) & 0xFu)
                 + xv1.x * q4_e2m1_to_f32((gw >> 16) & 0xFu) + xv1.y * q4_e2m1_to_f32((gw >> 20) & 0xFu)
                 + xv1.z * q4_e2m1_to_f32((gw >> 24) & 0xFu) + xv1.w * q4_e2m1_to_f32((gw >> 28) & 0xFu);
        float lu = xv0.x * q4_e2m1_to_f32(uw & 0xFu)        + xv0.y * q4_e2m1_to_f32((uw >> 4) & 0xFu)
                 + xv0.z * q4_e2m1_to_f32((uw >> 8) & 0xFu)  + xv0.w * q4_e2m1_to_f32((uw >> 12) & 0xFu)
                 + xv1.x * q4_e2m1_to_f32((uw >> 16) & 0xFu) + xv1.y * q4_e2m1_to_f32((uw >> 20) & 0xFu)
                 + xv1.z * q4_e2m1_to_f32((uw >> 24) & 0xFu) + xv1.w * q4_e2m1_to_f32((uw >> 28) & 0xFu);

        gw = bg2.y;
        uw = bu2.y;
        lg += xv2.x * q4_e2m1_to_f32(gw & 0xFu)        + xv2.y * q4_e2m1_to_f32((gw >> 4) & 0xFu)
            + xv2.z * q4_e2m1_to_f32((gw >> 8) & 0xFu)  + xv2.w * q4_e2m1_to_f32((gw >> 12) & 0xFu)
            + xv3.x * q4_e2m1_to_f32((gw >> 16) & 0xFu) + xv3.y * q4_e2m1_to_f32((gw >> 20) & 0xFu)
            + xv3.z * q4_e2m1_to_f32((gw >> 24) & 0xFu) + xv3.w * q4_e2m1_to_f32((gw >> 28) & 0xFu);
        lu += xv2.x * q4_e2m1_to_f32(uw & 0xFu)        + xv2.y * q4_e2m1_to_f32((uw >> 4) & 0xFu)
            + xv2.z * q4_e2m1_to_f32((uw >> 8) & 0xFu)  + xv2.w * q4_e2m1_to_f32((uw >> 12) & 0xFu)
            + xv3.x * q4_e2m1_to_f32((uw >> 16) & 0xFu) + xv3.y * q4_e2m1_to_f32((uw >> 20) & 0xFu)
            + xv3.z * q4_e2m1_to_f32((uw >> 24) & 0xFu) + xv3.w * q4_e2m1_to_f32((uw >> 28) & 0xFu);

        acc_g = fma(lg, sg, acc_g);
        acc_u = fma(lu, su, acc_u);
    }
    acc_g = simd_sum(acc_g) * w_gate_gs[e];
    acc_u = simd_sum(acc_u) * w_up_gs[e];
    if (lane == 0u) {
        act_buf[long(tk) * long(p.inter) + long(row)] = bfloat(q4_silu(acc_g) * acc_u);
    }
}

// Pass 2: down_proj weighted sum across K experts -> out[t, D]
// Grid: (T, (D + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output dim d)
kernel void qwen4_moe_nvfp4_down_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const uchar* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    long w_stride_row = long(p.inter) / 2L;
    long sc_stride_row = long(p.inter) / 16L;
    uint num_groups = p.inter >> 4;

    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int e = topk_ids[tk];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float rw = topk_weights[tk];
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk) * long(p.inter));
        long e_w_off = (long(e) * long(p.D) + long(d)) * w_stride_row;
        long e_sc_off = (long(e) * long(p.D) + long(d)) * sc_stride_row;
        device const uint2* wd2 = reinterpret_cast<device const uint2*>(w_down + e_w_off);
        device const uchar* wd_sc = w_down_sc + e_sc_off;

        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = wd2[g];
            float4 av0 = float4(a4[g * 4u + 0u]);
            float4 av1 = float4(a4[g * 4u + 1u]);
            float4 av2 = float4(a4[g * 4u + 2u]);
            float4 av3 = float4(a4[g * 4u + 3u]);

            uint dw = bd2.x;
            float ld = av0.x * q4_e2m1_to_f32(dw & 0xFu)        + av0.y * q4_e2m1_to_f32((dw >> 4) & 0xFu)
                     + av0.z * q4_e2m1_to_f32((dw >> 8) & 0xFu)  + av0.w * q4_e2m1_to_f32((dw >> 12) & 0xFu)
                     + av1.x * q4_e2m1_to_f32((dw >> 16) & 0xFu) + av1.y * q4_e2m1_to_f32((dw >> 20) & 0xFu)
                     + av1.z * q4_e2m1_to_f32((dw >> 24) & 0xFu) + av1.w * q4_e2m1_to_f32((dw >> 28) & 0xFu);
            dw = bd2.y;
            ld += av2.x * q4_e2m1_to_f32(dw & 0xFu)        + av2.y * q4_e2m1_to_f32((dw >> 4) & 0xFu)
                + av2.z * q4_e2m1_to_f32((dw >> 8) & 0xFu)  + av2.w * q4_e2m1_to_f32((dw >> 12) & 0xFu)
                + av3.x * q4_e2m1_to_f32((dw >> 16) & 0xFu) + av3.y * q4_e2m1_to_f32((dw >> 20) & 0xFu)
                + av3.z * q4_e2m1_to_f32((dw >> 24) & 0xFu) + av3.w * q4_e2m1_to_f32((dw >> 28) & 0xFu);
            acc = fma(ld, sd, acc);
        }
        acc = simd_sum(acc) * w_down_gs[e];
        total = fma(acc, rw, total);
    }
    if (lane == 0u) {
        out[long(t) * long(p.D) + long(d)] = bfloat(total);
    }
}

// ---------------------------------------------------------------------------
// 7b. Q2_G32_SYM_FP8 MoE (group_size=32, 2.25 bpw, Lloyd-Max 4-level LUT)
// ---------------------------------------------------------------------------
// Pass 1: gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, (inter + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output row)
kernel void qwen4_moe_q2_gate_up_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const uchar* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const uchar* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint tk = tgid.x;
    uint t = tk / p.K;
    int e = topk_ids[tk];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    long w_stride_row = long(p.D >> 2);
    long sc_stride_row = long(p.D >> 5);
    long e_w_off = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long e_sc_off = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w_gate + e_w_off);
    device const uchar* wg_sc = w_gate_sc + e_sc_off;
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w_up + e_w_off);
    device const uchar* wu_sc = w_up_sc + e_sc_off;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint num_groups = p.D >> 5;
    for (uint g = lane; g < num_groups; g += 32u) {
        float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
        float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
        uint2 bg2 = wg2[g];
        uint2 bu2 = wu2[g];

        float4 xv0 = float4(x4[g * 8u + 0u]);
        float4 xv1 = float4(x4[g * 8u + 1u]);
        float4 xv2 = float4(x4[g * 8u + 2u]);
        float4 xv3 = float4(x4[g * 8u + 3u]);
        float4 xv4 = float4(x4[g * 8u + 4u]);
        float4 xv5 = float4(x4[g * 8u + 5u]);
        float4 xv6 = float4(x4[g * 8u + 6u]);
        float4 xv7 = float4(x4[g * 8u + 7u]);

        float lg = q4_q2_dot16(bg2.x, xv0, xv1, xv2, xv3)
                 + q4_q2_dot16(bg2.y, xv4, xv5, xv6, xv7);
        float lu = q4_q2_dot16(bu2.x, xv0, xv1, xv2, xv3)
                 + q4_q2_dot16(bu2.y, xv4, xv5, xv6, xv7);

        acc_g = fma(lg, sg, acc_g);
        acc_u = fma(lu, su, acc_u);
    }
    acc_g = simd_sum(acc_g) * w_gate_gs[e];
    acc_u = simd_sum(acc_u) * w_up_gs[e];
    if (lane == 0u) {
        act_buf[long(tk) * long(p.inter) + long(row)] = bfloat(q4_silu(acc_g) * acc_u);
    }
}

// Pass 2: down_proj weighted sum across K experts -> out[t, D]
// Grid: (T, (D + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output dim d)
kernel void qwen4_moe_q2_down_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const uchar* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    long w_stride_row = long(p.inter >> 2);
    long sc_stride_row = long(p.inter >> 5);
    uint num_groups = p.inter >> 5;

    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int e = topk_ids[tk];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float rw = topk_weights[tk];
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk) * long(p.inter));
        long e_w_off = (long(e) * long(p.D) + long(d)) * w_stride_row;
        long e_sc_off = (long(e) * long(p.D) + long(d)) * sc_stride_row;
        device const uint2* wd2 = reinterpret_cast<device const uint2*>(w_down + e_w_off);
        device const uchar* wd_sc = w_down_sc + e_sc_off;

        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = wd2[g];
            float4 av0 = float4(a4[g * 8u + 0u]);
            float4 av1 = float4(a4[g * 8u + 1u]);
            float4 av2 = float4(a4[g * 8u + 2u]);
            float4 av3 = float4(a4[g * 8u + 3u]);
            float4 av4 = float4(a4[g * 8u + 4u]);
            float4 av5 = float4(a4[g * 8u + 5u]);
            float4 av6 = float4(a4[g * 8u + 6u]);
            float4 av7 = float4(a4[g * 8u + 7u]);

            float ld = q4_q2_dot16(bd2.x, av0, av1, av2, av3)
                     + q4_q2_dot16(bd2.y, av4, av5, av6, av7);
            acc = fma(ld, sd, acc);
        }
        acc = simd_sum(acc) * w_down_gs[e];
        total = fma(acc, rw, total);
    }
    if (lane == 0u) {
        out[long(t) * long(p.D) + long(d)] = bfloat(total);
    }
}

// ---------------------------------------------------------------------------
// 7b2. Q3_G32_SYM_FP8 MoE (group_size=32, 3.25 bpw, Lloyd-Max 8-level LUT)
// ---------------------------------------------------------------------------
// Pass 1: gate & up + SiLU -> act_buf[t * K + k, inter]
// Grid: (T * K, (inter + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output row)
kernel void qwen4_moe_q3_gate_up_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const uchar* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const uchar* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint tk = tgid.x;
    uint t = tk / p.K;
    int e = topk_ids[tk];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    long w_stride_row = long((p.D >> 3) * 3u);
    long sc_stride_row = long(p.D >> 5);
    long e_w_off = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long e_sc_off = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint* wg3 = reinterpret_cast<device const uint*>(w_gate + e_w_off);
    device const uchar* wg_sc = w_gate_sc + e_sc_off;
    device const uint* wu3 = reinterpret_cast<device const uint*>(w_up + e_w_off);
    device const uchar* wu_sc = w_up_sc + e_sc_off;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint num_groups = p.D >> 5;
    for (uint g = lane; g < num_groups; g += 32u) {
        float sg = kQ4E4M3Lut[wg_sc[g]];
        float su = kQ4E4M3Lut[wu_sc[g]];
        uint g3 = g * 3u;
        uint gw0 = wg3[g3 + 0u], gw1 = wg3[g3 + 1u], gw2 = wg3[g3 + 2u];
        uint uw0 = wu3[g3 + 0u], uw1 = wu3[g3 + 1u], uw2 = wu3[g3 + 2u];

        float4 xv0 = float4(x4[g * 8u + 0u]);
        float4 xv1 = float4(x4[g * 8u + 1u]);
        float4 xv2 = float4(x4[g * 8u + 2u]);
        float4 xv3 = float4(x4[g * 8u + 3u]);
        float4 xv4 = float4(x4[g * 8u + 4u]);
        float4 xv5 = float4(x4[g * 8u + 5u]);
        float4 xv6 = float4(x4[g * 8u + 6u]);
        float4 xv7 = float4(x4[g * 8u + 7u]);

        float lg = q4_q3_dot16(gw0, gw1 & 0xFFFFu, xv0, xv1, xv2, xv3)
                 + q4_q3_dot16((gw1 >> 16) | (gw2 << 16), gw2 >> 16, xv4, xv5, xv6, xv7);
        float lu = q4_q3_dot16(uw0, uw1 & 0xFFFFu, xv0, xv1, xv2, xv3)
                 + q4_q3_dot16((uw1 >> 16) | (uw2 << 16), uw2 >> 16, xv4, xv5, xv6, xv7);

        acc_g = fma(lg, sg, acc_g);
        acc_u = fma(lu, su, acc_u);
    }
    acc_g = simd_sum(acc_g) * w_gate_gs[e];
    acc_u = simd_sum(acc_u) * w_up_gs[e];
    if (lane == 0u) {
        act_buf[long(tk) * long(p.inter) + long(row)] = bfloat(q4_silu(acc_g) * acc_u);
    }
}

// Pass 2: down_proj weighted sum across K experts -> out[t, D]
// Grid: (T, (D + 3) / 4), TG: 128 (4 simdgroups, 1 simdgroup per output dim d)
kernel void qwen4_moe_q3_down_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const uchar* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    long w_stride_row = long((p.inter >> 3) * 3u);
    long sc_stride_row = long(p.inter >> 5);
    uint num_half_groups = p.inter >> 4;

    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int e = topk_ids[tk];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float rw = topk_weights[tk];
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk) * long(p.inter));
        long e_w_off = (long(e) * long(p.D) + long(d)) * w_stride_row;
        long e_sc_off = (long(e) * long(p.D) + long(d)) * sc_stride_row;
        device const ushort* wd16 = reinterpret_cast<device const ushort*>(w_down + e_w_off);
        device const uchar* wd_sc = w_down_sc + e_sc_off;

        float acc = 0.0f;
        for (uint h = lane; h < num_half_groups; h += 32u) {
            uint g = h >> 1;
            float sd = kQ4E4M3Lut[wd_sc[g]];
            uint h3 = h * 3u;
            uint lo = uint(wd16[h3 + 0u]) | (uint(wd16[h3 + 1u]) << 16);
            uint hi = uint(wd16[h3 + 2u]);
            uint h4 = h * 4u;
            float ld = q4_q3_dot16(lo, hi, float4(a4[h4 + 0u]), float4(a4[h4 + 1u]),
                                           float4(a4[h4 + 2u]), float4(a4[h4 + 3u]));
            acc = fma(ld, sd, acc);
        }
        acc = simd_sum(acc) * w_down_gs[e];
        total = fma(acc, rw, total);
    }
    if (lane == 0u) {
        out[long(t) * long(p.D) + long(d)] = bfloat(total);
    }
}

// ---------------------------------------------------------------------------
// 7c. Grouped-by-Expert Multi-Token MoE Prefill (NVFP4, Q2 & Q3_G32_SYM_FP8)
// ---------------------------------------------------------------------------
struct Q4MoeGroupSortParams {
    uint T;
    uint K;
    uint E;
};

// Grid: (1, 1), TG: 256 (supports E <= 256)
kernel void qwen4_moe_group_sort_kernel(
    device const int* topk_ids      [[buffer(0)]],
    device uint* expert_off         [[buffer(1)]],
    device uint* expert_cnt         [[buffer(2)]],
    device int* sorted_tk           [[buffer(3)]],
    constant Q4MoeGroupSortParams& p [[buffer(4)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint s_cnt[256];
    threadgroup uint s_sg_tot[8];
    threadgroup atomic_uint s_cur[256];

    atomic_store_explicit(&s_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.T * p.K;
    for (uint i = tid; i < total; i += 256u) {
        int e = topk_ids[i];
        if (e >= 0 && uint(e) < p.E) {
            atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = (tid < p.E) ? atomic_load_explicit(&s_cnt[tid], memory_order_relaxed) : 0u;
    uint sg_pref = simd_prefix_exclusive_sum(c);
    uint sg_sum = simd_sum(c);
    if (lane == 0u) s_sg_tot[sg_id] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
        uint p_v = simd_prefix_exclusive_sum(v);
        if (lane < 8u) s_sg_tot[lane] = p_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off = s_sg_tot[sg_id] + sg_pref;
    if (tid < p.E) {
        expert_cnt[tid] = c;
        expert_off[tid] = off;
        atomic_store_explicit(&s_cur[tid], off, memory_order_relaxed);
    }
    if (tid == p.E - 1u) {
        expert_off[p.E] = off + c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        int e = topk_ids[i];
        if (e >= 0 && uint(e) < p.E) {
            uint pos = atomic_fetch_add_explicit(&s_cur[e], 1u, memory_order_relaxed);
            sorted_tk[pos] = int(i);
        }
    }
}

inline void q4_nvfp4_dequant16_raw(uint2 b2,
                                   thread float4& f0, thread float4& f1,
                                   thread float4& f2, thread float4& f3) {
    uint w0 = b2.x;
    uint w1 = b2.y;
    f0 = float4(kQ4E2M1Lut[w0 & 0xFu],         kQ4E2M1Lut[(w0 >> 4) & 0xFu],
                kQ4E2M1Lut[(w0 >> 8) & 0xFu],  kQ4E2M1Lut[(w0 >> 12) & 0xFu]);
    f1 = float4(kQ4E2M1Lut[(w0 >> 16) & 0xFu], kQ4E2M1Lut[(w0 >> 20) & 0xFu],
                kQ4E2M1Lut[(w0 >> 24) & 0xFu], kQ4E2M1Lut[(w0 >> 28) & 0xFu]);
    f2 = float4(kQ4E2M1Lut[w1 & 0xFu],         kQ4E2M1Lut[(w1 >> 4) & 0xFu],
                kQ4E2M1Lut[(w1 >> 8) & 0xFu],  kQ4E2M1Lut[(w1 >> 12) & 0xFu]);
    f3 = float4(kQ4E2M1Lut[(w1 >> 16) & 0xFu], kQ4E2M1Lut[(w1 >> 20) & 0xFu],
                kQ4E2M1Lut[(w1 >> 24) & 0xFu], kQ4E2M1Lut[(w1 >> 28) & 0xFu]);
}

inline void q4_nvfp4_dequant16(uint2 b2, float sc,
                               thread float4& f0, thread float4& f1,
                               thread float4& f2, thread float4& f3) {
    uint w0 = b2.x;
    uint w1 = b2.y;
    f0 = float4(kQ4E2M1Lut[w0 & 0xFu],         kQ4E2M1Lut[(w0 >> 4) & 0xFu],
                kQ4E2M1Lut[(w0 >> 8) & 0xFu],  kQ4E2M1Lut[(w0 >> 12) & 0xFu]) * sc;
    f1 = float4(kQ4E2M1Lut[(w0 >> 16) & 0xFu], kQ4E2M1Lut[(w0 >> 20) & 0xFu],
                kQ4E2M1Lut[(w0 >> 24) & 0xFu], kQ4E2M1Lut[(w0 >> 28) & 0xFu]) * sc;
    f2 = float4(kQ4E2M1Lut[w1 & 0xFu],         kQ4E2M1Lut[(w1 >> 4) & 0xFu],
                kQ4E2M1Lut[(w1 >> 8) & 0xFu],  kQ4E2M1Lut[(w1 >> 12) & 0xFu]) * sc;
    f3 = float4(kQ4E2M1Lut[(w1 >> 16) & 0xFu], kQ4E2M1Lut[(w1 >> 20) & 0xFu],
                kQ4E2M1Lut[(w1 >> 24) & 0xFu], kQ4E2M1Lut[(w1 >> 28) & 0xFu]) * sc;
}

// Grouped-by-Expert NVFP4 Gate+Up+SiLU Prefill (BM=8 tokens per tile, BK=512)
// Grid: (E, (inter + 7) / 8), TG: 128 (4 simdgroups, 2 output rows per simdgroup)
kernel void qwen4_moe_nvfp4_gate_up_grouped_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const uint* expert_off   [[buffer(1)]],
    device const uint* expert_cnt   [[buffer(2)]],
    device const int* sorted_tk     [[buffer(3)]],
    device const uchar* w_gate      [[buffer(4)]],
    device const uchar* w_gate_sc   [[buffer(5)]],
    device const float* w_gate_gs   [[buffer(6)]],
    device const uchar* w_up        [[buffer(7)]],
    device const uchar* w_up_sc     [[buffer(8)]],
    device const float* w_up_gs     [[buffer(9)]],
    device bfloat* act_buf          [[buffer(10)]],
    constant Q4MoeNvfp4Params& p    [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint row0 = tgid.y * 8u + sg_id * 2u;
    if (row0 >= p.inter) return;
    uint row1 = row0 + 1u;
    bool has1 = (row1 < p.inter);

    long w_stride_row = long(p.D >> 1);
    long sc_stride_row = long(p.D >> 4);
    long base_w0 = (long(e) * long(p.inter) + long(row0)) * w_stride_row;
    long base_sc0 = (long(e) * long(p.inter) + long(row0)) * sc_stride_row;

    device const uint2* wg0 = reinterpret_cast<device const uint2*>(w_gate + base_w0);
    device const uchar* wg_sc0 = w_gate_sc + base_sc0;
    device const uint2* wu0 = reinterpret_cast<device const uint2*>(w_up + base_w0);
    device const uchar* wu_sc0 = w_up_sc + base_sc0;

    device const uint2* wg1 = has1 ? reinterpret_cast<device const uint2*>(w_gate + base_w0 + w_stride_row) : wg0;
    device const uchar* wg_sc1 = has1 ? (w_gate_sc + base_sc0 + sc_stride_row) : wg_sc0;
    device const uint2* wu1 = has1 ? reinterpret_cast<device const uint2*>(w_up + base_w0 + w_stride_row) : wu0;
    device const uchar* wu_sc1 = has1 ? (w_up_sc + base_sc0 + sc_stride_row) : wu_sc0;

    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];

    threadgroup bfloat4 s_X[8][128]; // [BM=8, 512 bfloats = 128 bfloat4] = 8 KiB
    uint num_k_tiles = p.D >> 9; // D / 512

    for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
        uint m_cnt = min(8u, cnt - m0);
        uint t_ids[8];
        uint tk_ids[8];
        for (uint m = 0u; m < m_cnt; ++m) {
            uint tk = uint(sorted_tk[off + m0 + m]);
            tk_ids[m] = tk;
            t_ids[m] = tk / p.K;
        }

        float acc_g0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc_u0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc_g1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc_u1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (uint kt = 0u; kt < num_k_tiles; ++kt) {
            // Cooperative load of s_X[0..m_cnt-1][0..127] (128 threads = 128 bfloat4 = 512 bfloats per row)
            uint k4_off = kt * 128u + tid;
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(x + long(t_ids[m]) * long(p.D));
                s_X[m][tid] = xr4[k4_off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint g = kt * 32u + lane;
            uint l4 = lane * 4u;
            float4 f0, f1, f2, f3;

            q4_nvfp4_dequant16(wg0[g], kQ4E4M3Lut[wg_sc0[g]], f0, f1, f2, f3);
            for (uint m = 0u; m < m_cnt; ++m) {
                acc_g0[m] += dot(f0, float4(s_X[m][l4 + 0u])) + dot(f1, float4(s_X[m][l4 + 1u]))
                           + dot(f2, float4(s_X[m][l4 + 2u])) + dot(f3, float4(s_X[m][l4 + 3u]));
            }
            q4_nvfp4_dequant16(wu0[g], kQ4E4M3Lut[wu_sc0[g]], f0, f1, f2, f3);
            for (uint m = 0u; m < m_cnt; ++m) {
                acc_u0[m] += dot(f0, float4(s_X[m][l4 + 0u])) + dot(f1, float4(s_X[m][l4 + 1u]))
                           + dot(f2, float4(s_X[m][l4 + 2u])) + dot(f3, float4(s_X[m][l4 + 3u]));
            }
            if (has1) {
                q4_nvfp4_dequant16(wg1[g], kQ4E4M3Lut[wg_sc1[g]], f0, f1, f2, f3);
                for (uint m = 0u; m < m_cnt; ++m) {
                    acc_g1[m] += dot(f0, float4(s_X[m][l4 + 0u])) + dot(f1, float4(s_X[m][l4 + 1u]))
                               + dot(f2, float4(s_X[m][l4 + 2u])) + dot(f3, float4(s_X[m][l4 + 3u]));
                }
                q4_nvfp4_dequant16(wu1[g], kQ4E4M3Lut[wu_sc1[g]], f0, f1, f2, f3);
                for (uint m = 0u; m < m_cnt; ++m) {
                    acc_u1[m] += dot(f0, float4(s_X[m][l4 + 0u])) + dot(f1, float4(s_X[m][l4 + 1u]))
                               + dot(f2, float4(s_X[m][l4 + 2u])) + dot(f3, float4(s_X[m][l4 + 3u]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint m = 0u; m < m_cnt; ++m) {
            float g0 = simd_sum(acc_g0[m]) * gs_g;
            float u0 = simd_sum(acc_u0[m]) * gs_u;
            float g1 = has1 ? (simd_sum(acc_g1[m]) * gs_g) : 0.0f;
            float u1 = has1 ? (simd_sum(acc_u1[m]) * gs_u) : 0.0f;
            if (lane == 0u) {
                long out_base = long(tk_ids[m]) * long(p.inter);
                act_buf[out_base + long(row0)] = bfloat(q4_silu(g0) * u0);
                if (has1) act_buf[out_base + long(row1)] = bfloat(q4_silu(g1) * u1);
            }
        }
    }
}

// Grouped-by-Expert NVFP4 Down Proj Prefill (BM=8 tokens per tile, BK=512)
// Writes weighted expert outputs to down_tmp[tk, D] (no atomics; reduced by qwen4_moe_down_reduce_kernel)
// Grid: (E, (D + 7) / 8), TG: 128 (4 simdgroups, 2 output dims per simdgroup)
kernel void qwen4_moe_nvfp4_down_grouped_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* expert_off     [[buffer(1)]],
    device const uint* expert_cnt     [[buffer(2)]],
    device const int* sorted_tk       [[buffer(3)]],
    device const float* topk_weights  [[buffer(4)]],
    device const uchar* w_down        [[buffer(5)]],
    device const uchar* w_down_sc     [[buffer(6)]],
    device const float* w_down_gs     [[buffer(7)]],
    device bfloat* down_tmp           [[buffer(8)]],
    constant Q4MoeNvfp4Params& p      [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint d0 = tgid.y * 8u + sg_id * 2u;
    if (d0 >= p.D) return;
    uint d1 = d0 + 1u;
    bool has1 = (d1 < p.D);

    long w_stride_row = long(p.inter >> 1);
    long sc_stride_row = long(p.inter >> 4);
    long base_w0 = (long(e) * long(p.D) + long(d0)) * w_stride_row;
    long base_sc0 = (long(e) * long(p.D) + long(d0)) * sc_stride_row;

    device const uint2* wd0 = reinterpret_cast<device const uint2*>(w_down + base_w0);
    device const uchar* wd_sc0 = w_down_sc + base_sc0;
    device const uint2* wd1 = has1 ? reinterpret_cast<device const uint2*>(w_down + base_w0 + w_stride_row) : wd0;
    device const uchar* wd_sc1 = has1 ? (w_down_sc + base_sc0 + sc_stride_row) : wd_sc0;

    float gs_d = w_down_gs[e];
    threadgroup bfloat4 s_A[8][128]; // [BM=8, 512 bfloats] = 8 KiB
    uint num_k_tiles = p.inter >> 9;

    for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
        uint m_cnt = min(8u, cnt - m0);
        uint tk_ids[8];
        for (uint m = 0u; m < m_cnt; ++m) {
            tk_ids[m] = uint(sorted_tk[off + m0 + m]);
        }

        float acc0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc1[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (uint kt = 0u; kt < num_k_tiles; ++kt) {
            uint k4_off = kt * 128u + tid;
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat4* ar4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk_ids[m]) * long(p.inter));
                s_A[m][tid] = ar4[k4_off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint g = kt * 32u + lane;
            uint l4 = lane * 4u;
            float4 f0, f1, f2, f3;

            q4_nvfp4_dequant16(wd0[g], kQ4E4M3Lut[wd_sc0[g]], f0, f1, f2, f3);
            for (uint m = 0u; m < m_cnt; ++m) {
                acc0[m] += dot(f0, float4(s_A[m][l4 + 0u])) + dot(f1, float4(s_A[m][l4 + 1u]))
                         + dot(f2, float4(s_A[m][l4 + 2u])) + dot(f3, float4(s_A[m][l4 + 3u]));
            }
            if (has1) {
                q4_nvfp4_dequant16(wd1[g], kQ4E4M3Lut[wd_sc1[g]], f0, f1, f2, f3);
                for (uint m = 0u; m < m_cnt; ++m) {
                    acc1[m] += dot(f0, float4(s_A[m][l4 + 0u])) + dot(f1, float4(s_A[m][l4 + 1u]))
                             + dot(f2, float4(s_A[m][l4 + 2u])) + dot(f3, float4(s_A[m][l4 + 3u]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint m = 0u; m < m_cnt; ++m) {
            float w_eff = gs_d * topk_weights[tk_ids[m]];
            float v0 = simd_sum(acc0[m]) * w_eff;
            float v1 = has1 ? (simd_sum(acc1[m]) * w_eff) : 0.0f;
            if (lane == 0u) {
                long out_base = long(tk_ids[m]) * long(p.D);
                down_tmp[out_base + long(d0)] = bfloat(v0);
                if (has1) down_tmp[out_base + long(d1)] = bfloat(v1);
            }
        }
    }
}

struct Q4MoeDownReduceParams {
    uint T;
    uint D;
    uint K;
};

// Reduces down_tmp[t * K + k, d] across k=0..K-1 -> out[t, d]
// Grid: ((T * D + 255) / 256), TG: 256
kernel void qwen4_moe_down_reduce_kernel(
    device const bfloat* down_tmp        [[buffer(0)]],
    device bfloat* out                   [[buffer(1)]],
    constant Q4MoeDownReduceParams& p    [[buffer(2)]],
    uint gid                             [[thread_position_in_grid]])
{
    uint total = p.T * p.D;
    if (gid >= total) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    float sum = 0.0f;
    long base = long(t) * long(p.K) * long(p.D) + long(d);
    for (uint k = 0u; k < p.K; ++k) {
        sum += float(down_tmp[base + long(k) * long(p.D)]);
    }
    out[gid] = bfloat(sum);
}

// Masked version of down_reduce that skips pruned slots where topk_ids[t * K + k] < 0.
// Grid: ((T * D + 255) / 256), TG: 256
kernel void qwen4_moe_down_reduce_masked_kernel(
    device const bfloat* down_tmp        [[buffer(0)]],
    device const int* topk_ids           [[buffer(1)]],
    device bfloat* out                   [[buffer(2)]],
    constant Q4MoeDownReduceParams& p    [[buffer(3)]],
    uint gid                             [[thread_position_in_grid]])
{
    uint total = p.T * p.D;
    if (gid >= total) return;
    uint t = gid / p.D;
    uint d = gid % p.D;
    float sum = 0.0f;
    long tk_base = long(t) * long(p.K);
    long base = tk_base * long(p.D) + long(d);
    for (uint k = 0u; k < p.K; ++k) {
        if (topk_ids[tk_base + long(k)] >= 0) {
            sum += float(down_tmp[base + long(k) * long(p.D)]);
        }
    }
    out[gid] = bfloat(sum);
}

// Grouped-by-Expert Q2_G32_SYM_FP8 Gate+Up+SiLU Prefill (BM=8, BK=512 -> 16 groups of 32 per tile)
// Grid: (E, (inter + 3) / 4), TG: 128 (4 simdgroups, 1 output row per simdgroup, 16 active lanes per half-tile or 32 lanes over 1024)
// Here we use BK=1024 (32 groups of 32 = 1 group per lane!) with s_X[8][1024] = 16 KiB!
kernel void qwen4_moe_q2_gate_up_grouped_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const uint* expert_off   [[buffer(1)]],
    device const uint* expert_cnt   [[buffer(2)]],
    device const int* sorted_tk     [[buffer(3)]],
    device const uchar* w_gate      [[buffer(4)]],
    device const uchar* w_gate_sc   [[buffer(5)]],
    device const float* w_gate_gs   [[buffer(6)]],
    device const uchar* w_up        [[buffer(7)]],
    device const uchar* w_up_sc     [[buffer(8)]],
    device const float* w_up_gs     [[buffer(9)]],
    device bfloat* act_buf          [[buffer(10)]],
    constant Q4MoeNvfp4Params& p    [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    long w_stride_row = long(p.D >> 2);
    long sc_stride_row = long(p.D >> 5);
    long base_w = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long base_sc = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint2* wg2 = reinterpret_cast<device const uint2*>(w_gate + base_w);
    device const uchar* wg_sc = w_gate_sc + base_sc;
    device const uint2* wu2 = reinterpret_cast<device const uint2*>(w_up + base_w);
    device const uchar* wu_sc = w_up_sc + base_sc;

    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];

    threadgroup bfloat4 s_X[8][256]; // [BM=8, 1024 bfloats = 256 bfloat4] = 16 KiB
    uint num_k_tiles = p.D >> 10; // D / 1024

    for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
        uint m_cnt = min(8u, cnt - m0);
        uint t_ids[8];
        uint tk_ids[8];
        for (uint m = 0u; m < m_cnt; ++m) {
            uint tk = uint(sorted_tk[off + m0 + m]);
            tk_ids[m] = tk;
            t_ids[m] = tk / p.K;
        }

        float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (uint kt = 0u; kt < num_k_tiles; ++kt) {
            uint k4_base = kt * 256u;
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(x + long(t_ids[m]) * long(p.D));
                s_X[m][tid]        = xr4[k4_base + tid];
                s_X[m][tid + 128u] = xr4[k4_base + tid + 128u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint g = kt * 32u + lane;
            uint l8 = lane * 8u;
            uint2 bg = wg2[g];
            float sg = kQ4E4M3Lut[wg_sc[g]];
            uint2 bu = wu2[g];
            float su = kQ4E4M3Lut[wu_sc[g]];

            for (uint m = 0u; m < m_cnt; ++m) {
                float4 xv0 = float4(s_X[m][l8 + 0u]);
                float4 xv1 = float4(s_X[m][l8 + 1u]);
                float4 xv2 = float4(s_X[m][l8 + 2u]);
                float4 xv3 = float4(s_X[m][l8 + 3u]);
                float4 xv4 = float4(s_X[m][l8 + 4u]);
                float4 xv5 = float4(s_X[m][l8 + 5u]);
                float4 xv6 = float4(s_X[m][l8 + 6u]);
                float4 xv7 = float4(s_X[m][l8 + 7u]);
                float lg = q4_q2_dot16(bg.x, xv0, xv1, xv2, xv3) + q4_q2_dot16(bg.y, xv4, xv5, xv6, xv7);
                float lu = q4_q2_dot16(bu.x, xv0, xv1, xv2, xv3) + q4_q2_dot16(bu.y, xv4, xv5, xv6, xv7);
                acc_g[m] = fma(lg, sg, acc_g[m]);
                acc_u[m] = fma(lu, su, acc_u[m]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint m = 0u; m < m_cnt; ++m) {
            float gv = simd_sum(acc_g[m]) * gs_g;
            float uv = simd_sum(acc_u[m]) * gs_u;
            if (lane == 0u) {
                act_buf[long(tk_ids[m]) * long(p.inter) + long(row)] = bfloat(q4_silu(gv) * uv);
            }
        }
    }
}

// Grouped-by-Expert Q2_G32_SYM_FP8 Down Proj Prefill (BM=8, inter=512 -> 16 groups of 32)
// Grid: (E, (D + 3) / 4), TG: 128 (4 simdgroups, 1 output dim per simdgroup)
kernel void qwen4_moe_q2_down_grouped_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* expert_off     [[buffer(1)]],
    device const uint* expert_cnt     [[buffer(2)]],
    device const int* sorted_tk       [[buffer(3)]],
    device const float* topk_weights  [[buffer(4)]],
    device const uchar* w_down        [[buffer(5)]],
    device const uchar* w_down_sc     [[buffer(6)]],
    device const float* w_down_gs     [[buffer(7)]],
    device bfloat* down_tmp           [[buffer(8)]],
    constant Q4MoeNvfp4Params& p      [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    long w_stride_row = long(p.inter >> 2);
    long sc_stride_row = long(p.inter >> 5);
    long base_w = (long(e) * long(p.D) + long(d)) * w_stride_row;
    long base_sc = (long(e) * long(p.D) + long(d)) * sc_stride_row;

    device const uint2* wd2 = reinterpret_cast<device const uint2*>(w_down + base_w);
    device const uchar* wd_sc = w_down_sc + base_sc;
    float gs_d = w_down_gs[e];

    threadgroup bfloat4 s_A[8][128]; // [BM=8, 512 bfloats] = 8 KiB
    uint num_groups = p.inter >> 5;  // 16 for inter=512

    for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
        uint m_cnt = min(8u, cnt - m0);
        uint tk_ids[8];
        for (uint m = 0u; m < m_cnt; ++m) {
            tk_ids[m] = uint(sorted_tk[off + m0 + m]);
        }

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (uint k_off = 0u; k_off < p.inter; k_off += 512u) {
            uint k4_off = (k_off >> 2) + tid;
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat4* ar4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk_ids[m]) * long(p.inter));
                s_A[m][tid] = ar4[k4_off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 16 groups of 32 in 512 elements -> lanes 0..15 do half-group0 (16 elems), lanes 16..31 do half-group1 (16 elems)!
            uint g_local = lane >> 1;      // 0..15
            uint half_sel = lane & 1u;     // 0 or 1
            uint g = (k_off >> 5) + g_local;
            if (g < num_groups) {
                uint2 bd = wd2[g];
                uint w32 = (half_sel == 0u) ? bd.x : bd.y;
                float sd = kQ4E4M3Lut[wd_sc[g]];
                uint l4 = lane * 4u;
                for (uint m = 0u; m < m_cnt; ++m) {
                    float ld = q4_q2_dot16(w32, float4(s_A[m][l4 + 0u]), float4(s_A[m][l4 + 1u]),
                                                float4(s_A[m][l4 + 2u]), float4(s_A[m][l4 + 3u]));
                    acc[m] = fma(ld, sd, acc[m]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint m = 0u; m < m_cnt; ++m) {
            float v = simd_sum(acc[m]) * gs_d * topk_weights[tk_ids[m]];
            if (lane == 0u) {
                down_tmp[long(tk_ids[m]) * long(p.D) + long(d)] = bfloat(v);
            }
        }
    }
}

// Grouped-by-Expert Q3_G32_SYM_FP8 Gate+Up+SiLU Prefill (BM=8, BK=1024 -> 32 groups of 32 = 1 group/lane)
kernel void qwen4_moe_q3_gate_up_grouped_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const uint* expert_off   [[buffer(1)]],
    device const uint* expert_cnt   [[buffer(2)]],
    device const int* sorted_tk     [[buffer(3)]],
    device const uchar* w_gate      [[buffer(4)]],
    device const uchar* w_gate_sc   [[buffer(5)]],
    device const float* w_gate_gs   [[buffer(6)]],
    device const uchar* w_up        [[buffer(7)]],
    device const uchar* w_up_sc     [[buffer(8)]],
    device const float* w_up_gs     [[buffer(9)]],
    device bfloat* act_buf          [[buffer(10)]],
    constant Q4MoeNvfp4Params& p    [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    long w_stride_row = long((p.D >> 3) * 3u);
    long sc_stride_row = long(p.D >> 5);
    long base_w = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long base_sc = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint* wg3 = reinterpret_cast<device const uint*>(w_gate + base_w);
    device const uchar* wg_sc = w_gate_sc + base_sc;
    device const uint* wu3 = reinterpret_cast<device const uint*>(w_up + base_w);
    device const uchar* wu_sc = w_up_sc + base_sc;

    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];

    threadgroup bfloat4 s_X[8][256]; // [BM=8, 1024 bfloats = 256 bfloat4] = 16 KiB
    uint num_k_tiles = p.D >> 10;

    for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
        uint m_cnt = min(8u, cnt - m0);
        uint t_ids[8];
        uint tk_ids[8];
        for (uint m = 0u; m < m_cnt; ++m) {
            uint tk = uint(sorted_tk[off + m0 + m]);
            tk_ids[m] = tk;
            t_ids[m] = tk / p.K;
        }

        float acc_g[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float acc_u[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (uint kt = 0u; kt < num_k_tiles; ++kt) {
            uint k4_base = kt * 256u;
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(x + long(t_ids[m]) * long(p.D));
                s_X[m][tid]        = xr4[k4_base + tid];
                s_X[m][tid + 128u] = xr4[k4_base + tid + 128u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint g = kt * 32u + lane;
            uint g3 = g * 3u;
            uint l8 = lane * 8u;
            uint gw0 = wg3[g3 + 0u], gw1 = wg3[g3 + 1u], gw2 = wg3[g3 + 2u];
            float sg = kQ4E4M3Lut[wg_sc[g]];
            uint uw0 = wu3[g3 + 0u], uw1 = wu3[g3 + 1u], uw2 = wu3[g3 + 2u];
            float su = kQ4E4M3Lut[wu_sc[g]];

            for (uint m = 0u; m < m_cnt; ++m) {
                float4 xv0 = float4(s_X[m][l8 + 0u]);
                float4 xv1 = float4(s_X[m][l8 + 1u]);
                float4 xv2 = float4(s_X[m][l8 + 2u]);
                float4 xv3 = float4(s_X[m][l8 + 3u]);
                float4 xv4 = float4(s_X[m][l8 + 4u]);
                float4 xv5 = float4(s_X[m][l8 + 5u]);
                float4 xv6 = float4(s_X[m][l8 + 6u]);
                float4 xv7 = float4(s_X[m][l8 + 7u]);
                float lg = q4_q3_dot16(gw0, gw1 & 0xFFFFu, xv0, xv1, xv2, xv3)
                         + q4_q3_dot16((gw1 >> 16) | (gw2 << 16), gw2 >> 16, xv4, xv5, xv6, xv7);
                float lu = q4_q3_dot16(uw0, uw1 & 0xFFFFu, xv0, xv1, xv2, xv3)
                         + q4_q3_dot16((uw1 >> 16) | (uw2 << 16), uw2 >> 16, xv4, xv5, xv6, xv7);
                acc_g[m] = fma(lg, sg, acc_g[m]);
                acc_u[m] = fma(lu, su, acc_u[m]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint m = 0u; m < m_cnt; ++m) {
            float gv = simd_sum(acc_g[m]) * gs_g;
            float uv = simd_sum(acc_u[m]) * gs_u;
            if (lane == 0u) {
                act_buf[long(tk_ids[m]) * long(p.inter) + long(row)] = bfloat(q4_silu(gv) * uv);
            }
        }
    }
}

// Grouped-by-Expert Q3_G32_SYM_FP8 Down Proj Prefill (BM=8, inter=512 -> 32 half-groups of 16)
kernel void qwen4_moe_q3_down_grouped_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* expert_off     [[buffer(1)]],
    device const uint* expert_cnt     [[buffer(2)]],
    device const int* sorted_tk       [[buffer(3)]],
    device const float* topk_weights  [[buffer(4)]],
    device const uchar* w_down        [[buffer(5)]],
    device const uchar* w_down_sc     [[buffer(6)]],
    device const float* w_down_gs     [[buffer(7)]],
    device bfloat* down_tmp           [[buffer(8)]],
    constant Q4MoeNvfp4Params& p      [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    long w_stride_row = long((p.inter >> 3) * 3u);
    long sc_stride_row = long(p.inter >> 5);
    long base_w = (long(e) * long(p.D) + long(d)) * w_stride_row;
    long base_sc = (long(e) * long(p.D) + long(d)) * sc_stride_row;

    device const ushort* wd16 = reinterpret_cast<device const ushort*>(w_down + base_w);
    device const uchar* wd_sc = w_down_sc + base_sc;
    float gs_d = w_down_gs[e];

    threadgroup bfloat4 s_A[8][128]; // [BM=8, 512 bfloats] = 8 KiB
    uint num_groups = p.inter >> 5;

    for (uint m0 = 0u; m0 < cnt; m0 += 8u) {
        uint m_cnt = min(8u, cnt - m0);
        uint tk_ids[8];
        for (uint m = 0u; m < m_cnt; ++m) {
            tk_ids[m] = uint(sorted_tk[off + m0 + m]);
        }

        float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        for (uint k_off = 0u; k_off < p.inter; k_off += 512u) {
            uint k4_off = (k_off >> 2) + tid;
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat4* ar4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk_ids[m]) * long(p.inter));
                s_A[m][tid] = ar4[k4_off];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint h_idx = (k_off >> 4) + lane;
            uint g = h_idx >> 1;
            if (g < num_groups) {
                uint h3 = h_idx * 3u;
                uint lo = uint(wd16[h3 + 0u]) | (uint(wd16[h3 + 1u]) << 16);
                uint hi = uint(wd16[h3 + 2u]);
                float sd = kQ4E4M3Lut[wd_sc[g]];
                uint l4 = lane * 4u;
                for (uint m = 0u; m < m_cnt; ++m) {
                    float ld = q4_q3_dot16(lo, hi, float4(s_A[m][l4 + 0u]), float4(s_A[m][l4 + 1u]),
                                                   float4(s_A[m][l4 + 2u]), float4(s_A[m][l4 + 3u]));
                    acc[m] = fma(ld, sd, acc[m]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint m = 0u; m < m_cnt; ++m) {
            float v = simd_sum(acc[m]) * gs_d * topk_weights[tk_ids[m]];
            if (lane == 0u) {
                down_tmp[long(tk_ids[m]) * long(p.D) + long(d)] = bfloat(v);
            }
        }
    }
}

// Active-expert deduplicated Q3_G32_SYM_FP8 Gate+Up+SiLU for small T (T=2..15, D % 1024 == 0).
// BM=4 (8 KiB shared memory) keeps register pressure low and occupancy high while eliminating
// duplicate expert weight reads across verify tokens and empty-expert threadgroups.
// Indirect Grid: (n_active, (inter + 3) / 4), TG: 128 (4 simdgroups, 1 row/sg)
kernel void qwen4_moe_q3_gate_up_dedup_kernel(
    device const bfloat* x            [[buffer(0)]],
    device const uint* active_experts [[buffer(1)]],
    device const uint* expert_off     [[buffer(2)]],
    device const uint* expert_cnt     [[buffer(3)]],
    device const int* sorted_tk       [[buffer(4)]],
    device const uchar* w_gate        [[buffer(5)]],
    device const uchar* w_gate_sc     [[buffer(6)]],
    device const float* w_gate_gs     [[buffer(7)]],
    device const uchar* w_up          [[buffer(8)]],
    device const uchar* w_up_sc       [[buffer(9)]],
    device const float* w_up_gs       [[buffer(10)]],
    device bfloat* act_buf            [[buffer(11)]],
    constant Q4MoeNvfp4Params& p      [[buffer(12)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint e = active_experts[tgid.x];
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint row = tgid.y * 4u + sg_id;
    bool row_valid = (row < p.inter);

    long w_stride_row = long((p.D >> 3) * 3u);
    long sc_stride_row = long(p.D >> 5);
    long base_w = row_valid ? (long(e) * long(p.inter) + long(row)) * w_stride_row : 0L;
    long base_sc = row_valid ? (long(e) * long(p.inter) + long(row)) * sc_stride_row : 0L;

    device const uint* wg3 = reinterpret_cast<device const uint*>(w_gate + base_w);
    device const uchar* wg_sc = w_gate_sc + base_sc;
    device const uint* wu3 = reinterpret_cast<device const uint*>(w_up + base_w);
    device const uchar* wu_sc = w_up_sc + base_sc;

    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];

    threadgroup bfloat4 s_X[4][256]; // [BM=4, 1024 bfloats = 256 bfloat4] = 8 KiB
    uint num_k_tiles = p.D >> 10;

    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        uint m_cnt = min(4u, cnt - m0);
        uint t_ids[4];
        uint tk_ids[4];
        for (uint m = 0u; m < m_cnt; ++m) {
            uint tk = uint(sorted_tk[off + m0 + m]);
            tk_ids[m] = tk;
            t_ids[m] = tk / p.K;
        }

        float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (uint kt = 0u; kt < num_k_tiles; ++kt) {
            uint k4_base = kt * 256u;
            for (uint m = 0u; m < m_cnt; ++m) {
                device const bfloat4* xr4 = reinterpret_cast<device const bfloat4*>(x + long(t_ids[m]) * long(p.D));
                s_X[m][tid]        = xr4[k4_base + tid];
                s_X[m][tid + 128u] = xr4[k4_base + tid + 128u];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (row_valid) {
                uint g = kt * 32u + lane;
                uint g3 = g * 3u;
                uint l8 = lane * 8u;
                uint gw0 = wg3[g3 + 0u], gw1 = wg3[g3 + 1u], gw2 = wg3[g3 + 2u];
                float sg = kQ4E4M3Lut[wg_sc[g]];
                uint uw0 = wu3[g3 + 0u], uw1 = wu3[g3 + 1u], uw2 = wu3[g3 + 2u];
                float su = kQ4E4M3Lut[wu_sc[g]];

                for (uint m = 0u; m < m_cnt; ++m) {
                    float4 xv0 = float4(s_X[m][l8 + 0u]);
                    float4 xv1 = float4(s_X[m][l8 + 1u]);
                    float4 xv2 = float4(s_X[m][l8 + 2u]);
                    float4 xv3 = float4(s_X[m][l8 + 3u]);
                    float4 xv4 = float4(s_X[m][l8 + 4u]);
                    float4 xv5 = float4(s_X[m][l8 + 5u]);
                    float4 xv6 = float4(s_X[m][l8 + 6u]);
                    float4 xv7 = float4(s_X[m][l8 + 7u]);
                    float lg = q4_q3_dot16(gw0, gw1 & 0xFFFFu, xv0, xv1, xv2, xv3)
                             + q4_q3_dot16((gw1 >> 16) | (gw2 << 16), gw2 >> 16, xv4, xv5, xv6, xv7);
                    float lu = q4_q3_dot16(uw0, uw1 & 0xFFFFu, xv0, xv1, xv2, xv3)
                             + q4_q3_dot16((uw1 >> 16) | (uw2 << 16), uw2 >> 16, xv4, xv5, xv6, xv7);
                    acc_g[m] = fma(lg, sg, acc_g[m]);
                    acc_u[m] = fma(lu, su, acc_u[m]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (row_valid) {
            for (uint m = 0u; m < m_cnt; ++m) {
                float gv = simd_sum(acc_g[m]) * gs_g;
                float uv = simd_sum(acc_u[m]) * gs_u;
                if (lane == 0u) {
                    act_buf[long(tk_ids[m]) * long(p.inter) + long(row)] = bfloat(q4_silu(gv) * uv);
                }
            }
        }
    }
}

// Active-expert deduplicated Q3_G32_SYM_FP8 Down Proj for small T (T=2..15, inter == 512).
// 16 dims per TG (4 dims/sg) + shared s_A[4][128] (4 KiB) + 32 active half-group lanes:
// cuts TG count 4x, reuses s_A across 16 dims, and deduplicates repeated experts.
// Indirect Grid: (n_active, (D + 15) / 16), TG: 128 (4 simdgroups, 4 dims/sg)
kernel void qwen4_moe_q3_down_dedup_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* active_experts [[buffer(1)]],
    device const uint* expert_off     [[buffer(2)]],
    device const uint* expert_cnt     [[buffer(3)]],
    device const int* sorted_tk       [[buffer(4)]],
    device const float* topk_weights  [[buffer(5)]],
    device const uchar* w_down        [[buffer(6)]],
    device const uchar* w_down_sc     [[buffer(7)]],
    device const float* w_down_gs     [[buffer(8)]],
    device bfloat* down_tmp           [[buffer(9)]],
    constant Q4MoeNvfp4Params& p      [[buffer(10)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint e = active_experts[tgid.x];
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint d_base = tgid.y * 16u + sg_id * 4u;

    long w_stride_row = long((p.inter >> 3) * 3u);
    long sc_stride_row = long(p.inter >> 5);
    float gs_d = w_down_gs[e];

    threadgroup bfloat4 s_A[4][128]; // [BM=4, 512 bfloats = 128 bfloat4] = 4 KiB
    uint h3 = lane * 3u;
    uint g = lane >> 1;
    uint l4 = lane * 4u;

    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        uint m_cnt = min(4u, cnt - m0);
        uint tk_ids[4];
        for (uint m = 0u; m < m_cnt; ++m) {
            uint tk = uint(sorted_tk[off + m0 + m]);
            tk_ids[m] = tk;
            device const bfloat4* ar4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk) * long(p.inter));
            s_A[m][tid] = ar4[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < 4u; ++r) {
            uint d = d_base + r;
            if (d >= p.D) break;
            long base_w = (long(e) * long(p.D) + long(d)) * w_stride_row;
            long base_sc = (long(e) * long(p.D) + long(d)) * sc_stride_row;
            device const ushort* wd16 = reinterpret_cast<device const ushort*>(w_down + base_w);
            uint lo = uint(wd16[h3 + 0u]) | (uint(wd16[h3 + 1u]) << 16);
            uint hi = uint(wd16[h3 + 2u]);
            float sd = kQ4E4M3Lut[w_down_sc[base_sc + long(g)]];

            for (uint m = 0u; m < m_cnt; ++m) {
                float ld = q4_q3_dot16(lo, hi, float4(s_A[m][l4 + 0u]), float4(s_A[m][l4 + 1u]),
                                               float4(s_A[m][l4 + 2u]), float4(s_A[m][l4 + 3u]));
                float v = simd_sum(ld * sd) * gs_d * topk_weights[tk_ids[m]];
                if (lane == 0u) {
                    down_tmp[long(tk_ids[m]) * long(p.D) + long(d)] = bfloat(v);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#if __METAL_VERSION__ >= 400
// Metal 4 MPP matmul2d(32, 64, 64) Grouped-by-Expert NVFP4 Gate+Up+SiLU Prefill
// Grid: (E, (inter + 63) / 64), TG: 128 (4 simdgroups)
kernel void qwen4_moe_nvfp4_gate_up_mpp64_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const uint* expert_off   [[buffer(1)]],
    device const uint* expert_cnt   [[buffer(2)]],
    device const int* sorted_tk     [[buffer(3)]],
    device const uchar* w_gate      [[buffer(4)]],
    device const uchar* w_gate_sc   [[buffer(5)]],
    device const float* w_gate_gs   [[buffer(6)]],
    device const uchar* w_up        [[buffer(7)]],
    device const uchar* w_up_sc     [[buffer(8)]],
    device const float* w_up_gs     [[buffer(9)]],
    device bfloat* act_buf          [[buffer(10)]],
    constant Q4MoeNvfp4Params& p    [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint n0 = tgid.y * 64u;
    if (n0 >= p.inter) return;

    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    long w_stride_row = long(p.D >> 1);
    long sc_stride_row = long(p.D >> 4);
    long e_w_base = long(e) * long(p.inter) * w_stride_row;
    long e_sc_base = long(e) * long(p.inter) * sc_stride_row;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2;          // 0..31
    uint a_c = (tid & 3u) * 16u;  // 0, 16, 32, 48
    uint b_r0 = tid >> 2;         // 0..31
    uint b_g_in_tile = tid & 3u;  // 0..3 (each is 1 NVFP4 group of 16)
    uint b_c = b_g_in_tile * 16u;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        uint m_cnt = min(32u, cnt - m0);
        if (tid < m_cnt) {
            s_tk[tid] = uint(sorted_tk[off + m0 + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cGate = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        auto cUp   = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                cGate[i] = 0.0f;
                cUp[i] = 0.0f;
            }
        }

        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            // Load sA[a_r, a_c..a_c+15]
            if (a_r < m_cnt) {
                uint t_id = s_tk[a_r] / p.K;
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(x + long(t_id) * long(p.D) + long(k0 + a_c));
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(xp[0]);
                dst[1] = half4(xp[1]);
                dst[2] = half4(xp[2]);
                dst[3] = half4(xp[3]);
            } else {
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }

            // Dequantize w_gate into sB
            uint g = (k0 >> 4) + b_g_in_tile;
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.inter) {
                    float sc = kQ4E4M3Lut[w_gate_sc[e_sc_base + long(gn) * sc_stride_row + long(g)]];
                    uint2 bw = reinterpret_cast<device const uint2*>(w_gate + e_w_base + long(gn) * w_stride_row)[g];
                    float4 f0, f1, f2, f3;
                    q4_nvfp4_dequant16(bw, sc, f0, f1, f2, f3);
                    bdst[0] = half4(f0); bdst[1] = half4(f1); bdst[2] = half4(f2); bdst[3] = half4(f3);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cGate);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Dequantize w_up into sB
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.inter) {
                    float sc = kQ4E4M3Lut[w_up_sc[e_sc_base + long(gn) * sc_stride_row + long(g)]];
                    uint2 bw = reinterpret_cast<device const uint2*>(w_up + e_w_base + long(gn) * w_stride_row)[g];
                    float4 f0, f1, f2, f3;
                    q4_nvfp4_dequant16(bw, sc, f0, f1, f2, f3);
                    bdst[0] = half4(f0); bdst[1] = half4(f1); bdst[2] = half4(f2); bdst[3] = half4(f3);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cUp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                auto idx = cGate.get_multidimensional_index(i);
                uint gn = n0 + uint(idx[0]);
                uint lm = uint(idx[1]);
                if (lm < m_cnt && gn < p.inter) {
                    float gv = cGate[i] * gs_g;
                    float uv = cUp[i] * gs_u;
                    act_buf[long(s_tk[lm]) * long(p.inter) + long(gn)] = bfloat(q4_silu(gv) * uv);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Metal 4 MPP matmul2d(32, 64, 64) Grouped-by-Expert NVFP4 Down Proj Prefill
// Grid: (E, (D + 63) / 64), TG: 128 (4 simdgroups)
kernel void qwen4_moe_nvfp4_down_mpp64_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* expert_off     [[buffer(1)]],
    device const uint* expert_cnt     [[buffer(2)]],
    device const int* sorted_tk       [[buffer(3)]],
    device const float* topk_weights  [[buffer(4)]],
    device const uchar* w_down        [[buffer(5)]],
    device const uchar* w_down_sc     [[buffer(6)]],
    device const float* w_down_gs     [[buffer(7)]],
    device bfloat* down_tmp           [[buffer(8)]],
    constant Q4MoeNvfp4Params& p      [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint n0 = tgid.y * 64u;
    if (n0 >= p.D) return;

    float gs_d = w_down_gs[e];
    long w_stride_row = long(p.inter >> 1);
    long sc_stride_row = long(p.inter >> 4);
    long e_w_base = long(e) * long(p.D) * w_stride_row;
    long e_sc_base = long(e) * long(p.D) * sc_stride_row;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];
    threadgroup float s_rw[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2;
    uint b_g_in_tile = tid & 3u;
    uint b_c = b_g_in_tile * 16u;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        uint m_cnt = min(32u, cnt - m0);
        if (tid < m_cnt) {
            uint tk = uint(sorted_tk[off + m0 + tid]);
            s_tk[tid] = tk;
            s_rw[tid] = gs_d * topk_weights[tk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
            if (a_r < m_cnt) {
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(act_buf + long(s_tk[a_r]) * long(p.inter) + long(k0 + a_c));
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(xp[0]);
                dst[1] = half4(xp[1]);
                dst[2] = half4(xp[2]);
                dst[3] = half4(xp[3]);
            } else {
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }

            uint g = (k0 >> 4) + b_g_in_tile;
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.D) {
                    float sc = kQ4E4M3Lut[w_down_sc[e_sc_base + long(gn) * sc_stride_row + long(g)]];
                    uint2 bw = reinterpret_cast<device const uint2*>(w_down + e_w_base + long(gn) * w_stride_row)[g];
                    float4 f0, f1, f2, f3;
                    q4_nvfp4_dequant16(bw, sc, f0, f1, f2, f3);
                    bdst[0] = half4(f0); bdst[1] = half4(f1); bdst[2] = half4(f2); bdst[3] = half4(f3);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cOut);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                auto idx = cOut.get_multidimensional_index(i);
                uint gn = n0 + uint(idx[0]);
                uint lm = uint(idx[1]);
                if (lm < m_cnt && gn < p.D) {
                    down_tmp[long(s_tk[lm]) * long(p.D) + long(gn)] = bfloat(cOut[i] * s_rw[lm]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void q4_q2_dequant16(uint w32, float sc,
                            thread float4& f0, thread float4& f1,
                            thread float4& f2, thread float4& f3) {
    f0 = float4(kQ4Q2LmLut[w32 & 3u],         kQ4Q2LmLut[(w32 >> 2) & 3u],
                kQ4Q2LmLut[(w32 >> 4) & 3u],  kQ4Q2LmLut[(w32 >> 6) & 3u]) * sc;
    f1 = float4(kQ4Q2LmLut[(w32 >> 8) & 3u],  kQ4Q2LmLut[(w32 >> 10) & 3u],
                kQ4Q2LmLut[(w32 >> 12) & 3u], kQ4Q2LmLut[(w32 >> 14) & 3u]) * sc;
    f2 = float4(kQ4Q2LmLut[(w32 >> 16) & 3u], kQ4Q2LmLut[(w32 >> 18) & 3u],
                kQ4Q2LmLut[(w32 >> 20) & 3u], kQ4Q2LmLut[(w32 >> 22) & 3u]) * sc;
    f3 = float4(kQ4Q2LmLut[(w32 >> 24) & 3u], kQ4Q2LmLut[(w32 >> 26) & 3u],
                kQ4Q2LmLut[(w32 >> 28) & 3u], kQ4Q2LmLut[(w32 >> 30) & 3u]) * sc;
}

// Metal 4 MPP matmul2d(32, 64, 64) Grouped-by-Expert Q2_G32_SYM_FP8 Gate+Up+SiLU Prefill
kernel void qwen4_moe_q2_gate_up_mpp64_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const uint* expert_off   [[buffer(1)]],
    device const uint* expert_cnt   [[buffer(2)]],
    device const int* sorted_tk     [[buffer(3)]],
    device const uchar* w_gate      [[buffer(4)]],
    device const uchar* w_gate_sc   [[buffer(5)]],
    device const float* w_gate_gs   [[buffer(6)]],
    device const uchar* w_up        [[buffer(7)]],
    device const uchar* w_up_sc     [[buffer(8)]],
    device const float* w_up_gs     [[buffer(9)]],
    device bfloat* act_buf          [[buffer(10)]],
    constant Q4MoeNvfp4Params& p    [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint n0 = tgid.y * 64u;
    if (n0 >= p.inter) return;

    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    long w_stride_row = long(p.D >> 2);
    long sc_stride_row = long(p.D >> 5);
    long e_w_base = long(e) * long(p.inter) * w_stride_row;
    long e_sc_base = long(e) * long(p.inter) * sc_stride_row;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2;
    uint b_h16 = tid & 3u;     // 0..3 -> 16-elem half-groups in 64
    uint b_c = b_h16 * 16u;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        uint m_cnt = min(32u, cnt - m0);
        if (tid < m_cnt) s_tk[tid] = uint(sorted_tk[off + m0 + tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cGate = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        auto cUp   = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
        }

        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            if (a_r < m_cnt) {
                uint t_id = s_tk[a_r] / p.K;
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(x + long(t_id) * long(p.D) + long(k0 + a_c));
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(xp[0]); dst[1] = half4(xp[1]); dst[2] = half4(xp[2]); dst[3] = half4(xp[3]);
            } else {
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }

            uint g = (k0 >> 5) + (b_h16 >> 1);
            uint u32_idx = (k0 >> 4) + b_h16;
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.inter) {
                    float sc = kQ4E4M3Lut[w_gate_sc[e_sc_base + long(gn) * sc_stride_row + long(g)]];
                    uint w32 = reinterpret_cast<device const uint*>(w_gate + e_w_base + long(gn) * w_stride_row)[u32_idx];
                    float4 f0, f1, f2, f3;
                    q4_q2_dequant16(w32, sc, f0, f1, f2, f3);
                    bdst[0] = half4(f0); bdst[1] = half4(f1); bdst[2] = half4(f2); bdst[3] = half4(f3);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cGate);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.inter) {
                    float sc = kQ4E4M3Lut[w_up_sc[e_sc_base + long(gn) * sc_stride_row + long(g)]];
                    uint w32 = reinterpret_cast<device const uint*>(w_up + e_w_base + long(gn) * w_stride_row)[u32_idx];
                    float4 f0, f1, f2, f3;
                    q4_q2_dequant16(w32, sc, f0, f1, f2, f3);
                    bdst[0] = half4(f0); bdst[1] = half4(f1); bdst[2] = half4(f2); bdst[3] = half4(f3);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cUp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                auto idx = cGate.get_multidimensional_index(i);
                uint gn = n0 + uint(idx[0]);
                uint lm = uint(idx[1]);
                if (lm < m_cnt && gn < p.inter) {
                    act_buf[long(s_tk[lm]) * long(p.inter) + long(gn)] = bfloat(q4_silu(cGate[i] * gs_g) * (cUp[i] * gs_u));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Metal 4 MPP matmul2d(32, 64, 64) Grouped-by-Expert Q2_G32_SYM_FP8 Down Proj Prefill
kernel void qwen4_moe_q2_down_mpp64_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* expert_off     [[buffer(1)]],
    device const uint* expert_cnt     [[buffer(2)]],
    device const int* sorted_tk       [[buffer(3)]],
    device const float* topk_weights  [[buffer(4)]],
    device const uchar* w_down        [[buffer(5)]],
    device const uchar* w_down_sc     [[buffer(6)]],
    device const float* w_down_gs     [[buffer(7)]],
    device bfloat* down_tmp           [[buffer(8)]],
    constant Q4MoeNvfp4Params& p      [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint n0 = tgid.y * 64u;
    if (n0 >= p.D) return;

    float gs_d = w_down_gs[e];
    long w_stride_row = long(p.inter >> 2);
    long sc_stride_row = long(p.inter >> 5);
    long e_w_base = long(e) * long(p.D) * w_stride_row;
    long e_sc_base = long(e) * long(p.D) * sc_stride_row;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];
    threadgroup float s_rw[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2;
    uint b_h16 = tid & 3u;
    uint b_c = b_h16 * 16u;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        uint m_cnt = min(32u, cnt - m0);
        if (tid < m_cnt) {
            uint tk = uint(sorted_tk[off + m0 + tid]);
            s_tk[tid] = tk;
            s_rw[tid] = gs_d * topk_weights[tk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
            if (a_r < m_cnt) {
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(act_buf + long(s_tk[a_r]) * long(p.inter) + long(k0 + a_c));
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(xp[0]); dst[1] = half4(xp[1]); dst[2] = half4(xp[2]); dst[3] = half4(xp[3]);
            } else {
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }

            uint g = (k0 >> 5) + (b_h16 >> 1);
            uint u32_idx = (k0 >> 4) + b_h16;
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.D) {
                    float sc = kQ4E4M3Lut[w_down_sc[e_sc_base + long(gn) * sc_stride_row + long(g)]];
                    uint w32 = reinterpret_cast<device const uint*>(w_down + e_w_base + long(gn) * w_stride_row)[u32_idx];
                    float4 f0, f1, f2, f3;
                    q4_q2_dequant16(w32, sc, f0, f1, f2, f3);
                    bdst[0] = half4(f0); bdst[1] = half4(f1); bdst[2] = half4(f2); bdst[3] = half4(f3);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cOut);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                auto idx = cOut.get_multidimensional_index(i);
                uint gn = n0 + uint(idx[0]);
                uint lm = uint(idx[1]);
                if (lm < m_cnt && gn < p.D) {
                    down_tmp[long(s_tk[lm]) * long(p.D) + long(gn)] = bfloat(cOut[i] * s_rw[lm]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void q4_q3_dequant16(uint lo, uint hi, float sc,
                            thread float4& f0, thread float4& f1,
                            thread float4& f2, thread float4& f3) {
    f0 = float4(kQ4Q3LmLut[lo & 7u],         kQ4Q3LmLut[(lo >> 3) & 7u],
                kQ4Q3LmLut[(lo >> 6) & 7u],  kQ4Q3LmLut[(lo >> 9) & 7u]) * sc;
    f1 = float4(kQ4Q3LmLut[(lo >> 12) & 7u], kQ4Q3LmLut[(lo >> 15) & 7u],
                kQ4Q3LmLut[(lo >> 18) & 7u], kQ4Q3LmLut[(lo >> 21) & 7u]) * sc;
    uint c10 = ((lo >> 30) & 3u) | ((hi & 1u) << 2);
    f2 = float4(kQ4Q3LmLut[(lo >> 24) & 7u], kQ4Q3LmLut[(lo >> 27) & 7u],
                kQ4Q3LmLut[c10],             kQ4Q3LmLut[(hi >> 1) & 7u]) * sc;
    f3 = float4(kQ4Q3LmLut[(hi >> 4) & 7u],  kQ4Q3LmLut[(hi >> 7) & 7u],
                kQ4Q3LmLut[(hi >> 10) & 7u], kQ4Q3LmLut[(hi >> 13) & 7u]) * sc;
}

// Metal 4 MPP matmul2d(32, 64, 64) Grouped-by-Expert Q3_G32_SYM_FP8 Gate+Up+SiLU Prefill
kernel void qwen4_moe_q3_gate_up_mpp64_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const uint* expert_off   [[buffer(1)]],
    device const uint* expert_cnt   [[buffer(2)]],
    device const int* sorted_tk     [[buffer(3)]],
    device const uchar* w_gate      [[buffer(4)]],
    device const uchar* w_gate_sc   [[buffer(5)]],
    device const float* w_gate_gs   [[buffer(6)]],
    device const uchar* w_up        [[buffer(7)]],
    device const uchar* w_up_sc     [[buffer(8)]],
    device const float* w_up_gs     [[buffer(9)]],
    device bfloat* act_buf          [[buffer(10)]],
    constant Q4MoeNvfp4Params& p    [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint n0 = tgid.y * 64u;
    if (n0 >= p.inter) return;

    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    long w_stride_row = long((p.D >> 3) * 3u);
    long sc_stride_row = long(p.D >> 5);
    long e_w_base = long(e) * long(p.inter) * w_stride_row;
    long e_sc_base = long(e) * long(p.inter) * sc_stride_row;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2;
    uint b_h16 = tid & 3u;
    uint b_c = b_h16 * 16u;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        uint m_cnt = min(32u, cnt - m0);
        if (tid < m_cnt) s_tk[tid] = uint(sorted_tk[off + m0 + tid]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cGate = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        auto cUp   = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) { cGate[i] = 0.0f; cUp[i] = 0.0f; }
        }

        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            if (a_r < m_cnt) {
                uint t_id = s_tk[a_r] / p.K;
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(x + long(t_id) * long(p.D) + long(k0 + a_c));
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(xp[0]); dst[1] = half4(xp[1]); dst[2] = half4(xp[2]); dst[3] = half4(xp[3]);
            } else {
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }

            uint g = (k0 >> 5) + (b_h16 >> 1);
            uint h3 = ((k0 >> 4) + b_h16) * 3u;
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.inter) {
                    float sc = kQ4E4M3Lut[w_gate_sc[e_sc_base + long(gn) * sc_stride_row + long(g)]];
                    device const ushort* wp = reinterpret_cast<device const ushort*>(w_gate + e_w_base + long(gn) * w_stride_row);
                    uint lo = uint(wp[h3 + 0u]) | (uint(wp[h3 + 1u]) << 16);
                    uint hi = uint(wp[h3 + 2u]);
                    float4 f0, f1, f2, f3;
                    q4_q3_dequant16(lo, hi, sc, f0, f1, f2, f3);
                    bdst[0] = half4(f0); bdst[1] = half4(f1); bdst[2] = half4(f2); bdst[3] = half4(f3);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cGate);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.inter) {
                    float sc = kQ4E4M3Lut[w_up_sc[e_sc_base + long(gn) * sc_stride_row + long(g)]];
                    device const ushort* wp = reinterpret_cast<device const ushort*>(w_up + e_w_base + long(gn) * w_stride_row);
                    uint lo = uint(wp[h3 + 0u]) | (uint(wp[h3 + 1u]) << 16);
                    uint hi = uint(wp[h3 + 2u]);
                    float4 f0, f1, f2, f3;
                    q4_q3_dequant16(lo, hi, sc, f0, f1, f2, f3);
                    bdst[0] = half4(f0); bdst[1] = half4(f1); bdst[2] = half4(f2); bdst[3] = half4(f3);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cUp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                auto idx = cGate.get_multidimensional_index(i);
                uint gn = n0 + uint(idx[0]);
                uint lm = uint(idx[1]);
                if (lm < m_cnt && gn < p.inter) {
                    act_buf[long(s_tk[lm]) * long(p.inter) + long(gn)] = bfloat(q4_silu(cGate[i] * gs_g) * (cUp[i] * gs_u));
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Metal 4 MPP matmul2d(32, 64, 64) Grouped-by-Expert Q3_G32_SYM_FP8 Down Proj Prefill
kernel void qwen4_moe_q3_down_mpp64_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* expert_off     [[buffer(1)]],
    device const uint* expert_cnt     [[buffer(2)]],
    device const int* sorted_tk       [[buffer(3)]],
    device const float* topk_weights  [[buffer(4)]],
    device const uchar* w_down        [[buffer(5)]],
    device const uchar* w_down_sc     [[buffer(6)]],
    device const float* w_down_gs     [[buffer(7)]],
    device bfloat* down_tmp           [[buffer(8)]],
    constant Q4MoeNvfp4Params& p      [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint n0 = tgid.y * 64u;
    if (n0 >= p.D) return;

    float gs_d = w_down_gs[e];
    long w_stride_row = long((p.inter >> 3) * 3u);
    long sc_stride_row = long(p.inter >> 5);
    long e_w_base = long(e) * long(p.D) * w_stride_row;
    long e_sc_base = long(e) * long(p.D) * sc_stride_row;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];
    threadgroup float s_rw[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2;
    uint b_h16 = tid & 3u;
    uint b_c = b_h16 * 16u;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        uint m_cnt = min(32u, cnt - m0);
        if (tid < m_cnt) {
            uint tk = uint(sorted_tk[off + m0 + tid]);
            s_tk[tid] = tk;
            s_rw[tid] = gs_d * topk_weights[tk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
            if (a_r < m_cnt) {
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(act_buf + long(s_tk[a_r]) * long(p.inter) + long(k0 + a_c));
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(xp[0]); dst[1] = half4(xp[1]); dst[2] = half4(xp[2]); dst[3] = half4(xp[3]);
            } else {
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }

            uint g = (k0 >> 5) + (b_h16 >> 1);
            uint h3 = ((k0 >> 4) + b_h16) * 3u;
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.D) {
                    float sc = kQ4E4M3Lut[w_down_sc[e_sc_base + long(gn) * sc_stride_row + long(g)]];
                    device const ushort* wp = reinterpret_cast<device const ushort*>(w_down + e_w_base + long(gn) * w_stride_row);
                    uint lo = uint(wp[h3 + 0u]) | (uint(wp[h3 + 1u]) << 16);
                    uint hi = uint(wp[h3 + 2u]);
                    float4 f0, f1, f2, f3;
                    q4_q3_dequant16(lo, hi, sc, f0, f1, f2, f3);
                    bdst[0] = half4(f0); bdst[1] = half4(f1); bdst[2] = half4(f2); bdst[3] = half4(f3);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cOut);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                auto idx = cOut.get_multidimensional_index(i);
                uint gn = n0 + uint(idx[0]);
                uint lm = uint(idx[1]);
                if (lm < m_cnt && gn < p.D) {
                    down_tmp[long(s_tk[lm]) * long(p.D) + long(gn)] = bfloat(cOut[i] * s_rw[lm]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_moe_fp8_gate_up_mpp64_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const uint* expert_off   [[buffer(1)]],
    device const uint* expert_cnt   [[buffer(2)]],
    device const int* sorted_tk     [[buffer(3)]],
    device const uchar* w_gate      [[buffer(4)]],
    device const float* w_gate_sc   [[buffer(5)]],
    device const float* w_gate_gs   [[buffer(6)]],
    device const uchar* w_up        [[buffer(7)]],
    device const float* w_up_sc     [[buffer(8)]],
    device const float* w_up_gs     [[buffer(9)]],
    device bfloat* act_buf          [[buffer(10)]],
    constant Q4MoeNvfp4Params& p    [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]])
{
    (void)w_gate_gs;
    (void)w_up_gs;
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint n0 = tgid.y * 64u;
    if (n0 >= p.inter) return;

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    long e_w_base = long(e) * long(p.inter) * long(p.D);
    long e_sc_row = (long(e) * long(inter_blk) + long(n0 >> 7)) * long(d_blk);

    threadgroup half sA[32 * 64];
    threadgroup half sBg[64 * 64];
    threadgroup half sBu[64 * 64];
    threadgroup uint s_tk[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tBg = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sBg, extents<int32_t, 64, 64>());
    auto tBu = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sBu, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2;
    uint b_c = (tid & 3u) * 16u;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        uint m_cnt = min(32u, cnt - m0);
        if (tid < m_cnt) {
            s_tk[tid] = uint(sorted_tk[off + m0 + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cGate = op.get_destination_cooperative_tensor<decltype(tA), decltype(tBg), float>();
        auto cUp   = op.get_destination_cooperative_tensor<decltype(tA), decltype(tBu), float>();
        for (uint i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                cGate[i] = 0.0f;
                cUp[i] = 0.0f;
            }
        }

        for (uint k0 = 0u; k0 < p.D; k0 += 64u) {
            if (a_r < m_cnt) {
                uint t_id = s_tk[a_r] / p.K;
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(x + long(t_id) * long(p.D) + long(k0 + a_c));
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(xp[0]);
                dst[1] = half4(xp[1]);
                dst[2] = half4(xp[2]);
                dst[3] = half4(xp[3]);
            } else {
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }

            float sc_g = w_gate_sc[e_sc_row + long(k0 >> 7)];
            float sc_u = w_up_sc[e_sc_row + long(k0 >> 7)];
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst_g = reinterpret_cast<threadgroup half4*>(sBg + br * 64u + b_c);
                threadgroup half4* bdst_u = reinterpret_cast<threadgroup half4*>(sBu + br * 64u + b_c);
                if (gn < p.inter) {
                    long w_off = e_w_base + long(gn) * long(p.D) + long(k0 + b_c);
                    q4_fp8_dequant16_half(reinterpret_cast<device const uchar4*>(w_gate + w_off), sc_g, bdst_g);
                    q4_fp8_dequant16_half(reinterpret_cast<device const uchar4*>(w_up + w_off), sc_u, bdst_u);
                } else {
                    bdst_g[0] = half4(0.0h); bdst_g[1] = half4(0.0h); bdst_g[2] = half4(0.0h); bdst_g[3] = half4(0.0h);
                    bdst_u[0] = half4(0.0h); bdst_u[1] = half4(0.0h); bdst_u[2] = half4(0.0h); bdst_u[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tBg, cGate);
            op.run(tA, tBu, cUp);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cGate.get_capacity(); ++i) {
            if (cGate.is_valid_element(i)) {
                auto idx = cGate.get_multidimensional_index(i);
                uint gn = n0 + uint(idx[0]);
                uint lm = uint(idx[1]);
                if (lm < m_cnt && gn < p.inter) {
                    act_buf[long(s_tk[lm]) * long(p.inter) + long(gn)] = bfloat(q4_silu(cGate[i]) * cUp[i]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_moe_fp8_down_mpp64_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* expert_off     [[buffer(1)]],
    device const uint* expert_cnt     [[buffer(2)]],
    device const int* sorted_tk       [[buffer(3)]],
    device const float* topk_weights  [[buffer(4)]],
    device const uchar* w_down        [[buffer(5)]],
    device const float* w_down_sc     [[buffer(6)]],
    device const float* w_down_gs     [[buffer(7)]],
    device bfloat* down_tmp           [[buffer(8)]],
    constant Q4MoeNvfp4Params& p      [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]])
{
    (void)w_down_gs;
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint n0 = tgid.y * 64u;
    if (n0 >= p.D) return;

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    long e_w_base = long(e) * long(p.D) * long(p.inter);
    long e_sc_row = (long(e) * long(d_blk) + long(n0 >> 7)) * long(inter_blk);

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    threadgroup uint s_tk[32];
    threadgroup float s_rw[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2;
    uint b_c = (tid & 3u) * 16u;

    for (uint m0 = 0u; m0 < cnt; m0 += 32u) {
        uint m_cnt = min(32u, cnt - m0);
        if (tid < m_cnt) {
            uint tk = uint(sorted_tk[off + m0 + tid]);
            s_tk[tid] = tk;
            s_rw[tid] = topk_weights[tk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
        }

        for (uint k0 = 0u; k0 < p.inter; k0 += 64u) {
            if (a_r < m_cnt) {
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(act_buf + long(s_tk[a_r]) * long(p.inter) + long(k0 + a_c));
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(xp[0]);
                dst[1] = half4(xp[1]);
                dst[2] = half4(xp[2]);
                dst[3] = half4(xp[3]);
            } else {
                threadgroup half4* dst = reinterpret_cast<threadgroup half4*>(sA + a_r * 64u + a_c);
                dst[0] = half4(0.0h); dst[1] = half4(0.0h); dst[2] = half4(0.0h); dst[3] = half4(0.0h);
            }

            float sc_d = w_down_sc[e_sc_row + long(k0 >> 7)];
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup half4* bdst = reinterpret_cast<threadgroup half4*>(sB + br * 64u + b_c);
                if (gn < p.D) {
                    device const uchar4* wp = reinterpret_cast<device const uchar4*>(w_down + e_w_base + long(gn) * long(p.inter) + long(k0 + b_c));
                    q4_fp8_dequant16_half(wp, sc_d, bdst);
                } else {
                    bdst[0] = half4(0.0h); bdst[1] = half4(0.0h); bdst[2] = half4(0.0h); bdst[3] = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cOut);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                auto idx = cOut.get_multidimensional_index(i);
                uint gn = n0 + uint(idx[0]);
                uint lm = uint(idx[1]);
                if (lm < m_cnt && gn < p.D) {
                    down_tmp[long(s_tk[lm]) * long(p.D) + long(gn)] = bfloat(cOut[i] * s_rw[lm]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// Metal 4 MPP (Neural Accelerator) Chunked WY DeltaNet (C=64, HD=128)
// ---------------------------------------------------------------------------
kernel void qwen4_deltanet_chunk_ak_mq_mpp_kernel(
    device const bfloat* Q_buf     [[buffer(0)]],
    device const bfloat* K_buf     [[buffer(1)]],
    device float* A_raw            [[buffer(2)]],
    device float* M_raw            [[buffer(3)]],
    constant Q4DeltaChunkParams& p [[buffer(4)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    constexpr uint D = 128u;
    uint hv = tgid.x;
    uint c  = tgid.y;
    bool is_M = (tgid.z != 0u);
    long hc_idx = long(hv) * long(p.num_chunks) + long(c);
    device const bfloat* lhs_ptr = (is_M ? Q_buf : K_buf) + hc_idx * long(C * D);
    device const bfloat* rhs_ptr = K_buf + hc_idx * long(C * D);
    device float* out_ptr = (is_M ? M_raw : A_raw) + hc_idx * long(C * C);

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (uint m0 = 0u; m0 < C; m0 += 32u) {
        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cOut.get_capacity(); ++i)
            if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

        for (uint k0 = 0u; k0 < D; k0 += 64u) {
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint r = idx >> 6;
                uint k = idx & 63u;
                sA[idx] = half(lhs_ptr[long(m0 + r) * long(D) + long(k0 + k)]);
            }
            for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
                uint r = idx >> 6;
                uint k = idx & 63u;
                sB[idx] = half(rhs_ptr[long(r) * long(D) + long(k0 + k)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op.run(tA, tB, cOut);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cOut.get_capacity(); ++i) {
            if (cOut.is_valid_element(i)) {
                auto idx = cOut.get_multidimensional_index(i);
                out_ptr[long(m0 + uint(idx[1])) * 64L + long(uint(idx[0]))] = cOut[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qwen4_deltanet_chunk_wu_mpp_kernel(
    device const bfloat* T_wy      [[buffer(0)]],
    device const bfloat* K_beta_g  [[buffer(1)]],
    device const bfloat* V_beta    [[buffer(2)]],
    device bfloat* W_out           [[buffer(3)]],
    device bfloat* U_out           [[buffer(4)]],
    constant Q4DeltaChunkParams& p [[buffer(5)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    constexpr uint D = 128u;
    uint hv = tgid.x;
    uint c  = tgid.y;
    bool is_U = (tgid.z != 0u);
    long hc_idx = long(hv) * long(p.num_chunks) + long(c);
    device const bfloat* T_ptr   = T_wy + hc_idx * long(C * C);
    device const bfloat* rhs_ptr = (is_U ? V_beta : K_beta_g) + hc_idx * long(C * D);
    device bfloat* out_ptr       = (is_U ? U_out : W_out) + hc_idx * long(C * D);

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (uint m0 = 0u; m0 < C; m0 += 32u) {
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint r = idx >> 6;
            uint k = idx & 63u;
            sA[idx] = half(T_ptr[long(m0 + r) * 64L + long(k)]);
        }
        for (uint n0 = 0u; n0 < D; n0 += 64u) {
            for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
                uint k = idx >> 6;
                uint n = idx & 63u;
                sB[idx] = half(rhs_ptr[long(k) * 128L + long(n0 + n)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            for (uint i = 0u; i < cOut.get_capacity(); ++i)
                if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
            op.run(tA, tB, cOut);
            for (uint i = 0u; i < cOut.get_capacity(); ++i) {
                if (cOut.is_valid_element(i)) {
                    auto idx = cOut.get_multidimensional_index(i);
                    out_ptr[long(m0 + uint(idx[1])) * 128L + long(n0 + uint(idx[0]))] = bfloat(cOut[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qwen4_deltanet_chunk_recurrence_mpp_kernel(
    device const bfloat* W_buf     [[buffer(0)]],
    device bfloat* U_buf           [[buffer(1)]],
    device const bfloat* Q_scaled  [[buffer(2)]],
    device const bfloat* K_scaled  [[buffer(3)]],
    device const float* G_last     [[buffer(4)]],
    device float* state            [[buffer(5)]],
    device bfloat* O_buf           [[buffer(6)]],
    constant Q4DeltaChunkParams& p [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    constexpr uint D = 128u;
    uint hv = tgid.x;
    uint c0 = tgid.y * 64u; // 0 or 64 -> 64 columns of S
    device float* S_head = state + long(hv) * long(D * D);

    threadgroup half sA[32 * 64]; // 4 KiB
    threadgroup half sB[64 * 64]; // 8 KiB (total 12 KiB!)
    auto tA  = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tAt = tensor<threadgroup half, extents<int32_t, 32, 64>, tensor_inline>(sA, extents<int32_t, 32, 64>());
    auto tB  = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc_nn = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_tn = matmul2d_descriptor(32, 64, 64, true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nn, execution_simdgroups<4>> op_nn;
    matmul2d<desc_tn, execution_simdgroups<4>> op_tn;

    for (uint c = 0u; c < p.num_chunks; ++c) {
        long hc_idx = long(hv) * long(p.num_chunks) + long(c);
        long base_cd = hc_idx * long(C * D);
        device const bfloat* W_c  = W_buf + base_cd;
        device bfloat*       U_c  = U_buf + base_cd;
        device const bfloat* Qs_c = Q_scaled + base_cd;
        device const bfloat* Ks_c = K_scaled + base_cd;
        device bfloat*       O_c  = O_buf + base_cd;

        // 5a & 5b: U_c -= W_c @ S, O_c = Qs_c @ S
        for (uint m0 = 0u; m0 < C; m0 += 32u) {
            auto cU = op_nn.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            auto cO = op_nn.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            for (uint i = 0u; i < cU.get_capacity(); ++i) {
                if (cU.is_valid_element(i)) { cU[i] = 0.0f; cO[i] = 0.0f; }
            }
            for (uint k0 = 0u; k0 < D; k0 += 64u) {
                for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
                    uint k = idx >> 6;
                    uint n = idx & 63u;
                    sB[idx] = half(S_head[long(k0 + k) * 128L + long(c0 + n)]);
                }
                for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                    uint r = idx >> 6;
                    uint k = idx & 63u;
                    sA[idx] = half(W_c[long(m0 + r) * 128L + long(k0 + k)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op_nn.run(tA, tB, cU);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                    uint r = idx >> 6;
                    uint k = idx & 63u;
                    sA[idx] = half(Qs_c[long(m0 + r) * 128L + long(k0 + k)]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                op_nn.run(tA, tB, cO);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            for (uint i = 0u; i < cU.get_capacity(); ++i) {
                if (cU.is_valid_element(i)) {
                    auto idx = cU.get_multidimensional_index(i);
                    long off = long(m0 + uint(idx[1])) * 128L + long(c0 + uint(idx[0]));
                    U_c[off] = bfloat(float(U_c[off]) - cU[i]);
                    O_c[off] = bfloat(cO[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
        }

        // 5c: S = exp(G_last) * S + Ks_c^T @ U_c
        float scale = exp(G_last[hc_idx]);
        for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
            uint k = idx >> 6;
            uint n = idx & 63u;
            sB[idx] = half(U_c[long(k) * 128L + long(c0 + n)]);
        }
        for (uint r0 = 0u; r0 < D; r0 += 32u) {
            for (uint idx = tid; idx < 64u * 32u; idx += 128u) {
                uint k = idx >> 5;
                uint r = idx & 31u;
                sA[idx] = half(Ks_c[long(k) * 128L + long(r0 + r)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto cS = op_tn.get_destination_cooperative_tensor<decltype(tAt), decltype(tB), float>();
            for (uint i = 0u; i < cS.get_capacity(); ++i)
                if (cS.is_valid_element(i)) cS[i] = 0.0f;
            op_tn.run(tAt, tB, cS);
            for (uint i = 0u; i < cS.get_capacity(); ++i) {
                if (cS.is_valid_element(i)) {
                    auto idx = cS.get_multidimensional_index(i);
                    long off = long(r0 + uint(idx[1])) * 128L + long(c0 + uint(idx[0]));
                    S_head[off] = S_head[off] * scale + cS[i];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

kernel void qwen4_deltanet_chunk_out_mpp_kernel(
    device const bfloat* O_buf     [[buffer(0)]],
    device const bfloat* M_out     [[buffer(1)]],
    device const bfloat* U_buf     [[buffer(2)]],
    device bfloat* out             [[buffer(3)]],
    constant Q4DeltaChunkParams& p [[buffer(4)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    constexpr uint C = 64u;
    constexpr uint D = 128u;
    uint hv = tgid.x;
    uint c  = tgid.y;
    long hc_idx = long(hv) * long(p.num_chunks) + long(c);
    device const bfloat* O_ptr = O_buf + hc_idx * long(C * D);
    device const bfloat* M_ptr = M_out + hc_idx * long(C * C);
    device const bfloat* U_ptr = U_buf + hc_idx * long(C * D);
    uint val_dim = p.num_v_heads * D;

    threadgroup half sA[32 * 64];
    threadgroup half sB[64 * 64];
    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    for (uint m0 = 0u; m0 < C; m0 += 32u) {
        for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
            uint r = idx >> 6;
            uint k = idx & 63u;
            sA[idx] = half(M_ptr[long(m0 + r) * 64L + long(k)]);
        }
        for (uint n0 = 0u; n0 < D; n0 += 64u) {
            for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
                uint k = idx >> 6;
                uint n = idx & 63u;
                sB[idx] = half(U_ptr[long(k) * 128L + long(n0 + n)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            for (uint i = 0u; i < cOut.get_capacity(); ++i)
                if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
            op.run(tA, tB, cOut);
            for (uint i = 0u; i < cOut.get_capacity(); ++i) {
                if (cOut.is_valid_element(i)) {
                    auto idx = cOut.get_multidimensional_index(i);
                    uint lm = uint(idx[1]);
                    uint ln = uint(idx[0]);
                    float o0 = float(O_ptr[long(m0 + lm) * 128L + long(n0 + ln)]);
                    uint t = c * C + m0 + lm;
                    out[long(t) * long(val_dim) + long(hv * D + n0 + ln)] = bfloat(o0 + cOut[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ---------------------------------------------------------------------------
// Metal 4 MPP (Neural Accelerator) FlashAttention Dense Causal Prefill
// Bq=32, Bk=64, HD=256, 1 TG handles all 256 dims (cO[0..3] stay in registers!)
// Grid: ((T + 31) / 32, Hq), TG: 128 (20.4 KiB TG mem)
// ---------------------------------------------------------------------------
kernel void qwen4_flash_attn_dense_mpp_kernel(
    device const bfloat* q          [[buffer(0)]],
    device const bfloat* gate       [[buffer(1)]],
    device const bfloat* k_cache    [[buffer(2)]],
    device const bfloat* v_cache    [[buffer(3)]],
    device bfloat* out              [[buffer(4)]],
    constant Q4SparseAttnParams& p  [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    constexpr uint BQ = 32u;
    constexpr uint BK = 64u;
    constexpr uint HD = 256u;
    uint q_base_t = tgid.x * BQ;
    uint hq = tgid.y;
    if (q_base_t >= p.T || hq >= p.Hq) return;

    uint gqa = p.Hq / p.Hkv;
    uint hkv = hq / gqa;
    const float scale = 0.0625f;
    uint q_valid = min(BQ, p.T - q_base_t);
    uint max_q_pos = p.start_pos + q_base_t + q_valid - 1u;

    threadgroup half  sA[32 * 64]; // 4 KiB
    threadgroup half  sB[64 * 64]; // 8 KiB
    threadgroup float sS[32 * 64]; // 8 KiB (total = 20 KiB)
    threadgroup float s_alpha[32];
    threadgroup float s_invl[32];

    auto tA = tensor<threadgroup half, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup half, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    constexpr auto desc_nt = matmul2d_descriptor(32, 64, 64, false, true,  false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_nn = matmul2d_descriptor(32, 64, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_nt, execution_simdgroups<4>> op_nt;
    matmul2d<desc_nn, execution_simdgroups<4>> op_nn;

    auto cO0 = op_nn.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cO1 = op_nn.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cO2 = op_nn.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    auto cO3 = op_nn.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; cO2[i] = 0.0f; cO3[i] = 0.0f; }
    }

    float m_row[8];
    float l_row[8];
    for (uint r = 0u; r < 8u; ++r) { m_row[r] = -FLT_MAX; l_row[r] = 0.0f; }
    uint r0 = sg_id * 8u;

    for (uint k_base = 0u; k_base <= max_q_pos; k_base += BK) {
        uint k_valid = min(BK, max_q_pos + 1u - k_base);

        auto cS = op_nt.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cS.get_capacity(); ++i)
            if (cS.is_valid_element(i)) cS[i] = 0.0f;

        for (uint d0 = 0u; d0 < HD; d0 += 64u) {
            for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
                uint r = idx >> 6;
                uint d = idx & 63u;
                sA[idx] = (r < q_valid)
                    ? half(q[(long(q_base_t + r) * long(p.Hq) + long(hq)) * 256L + long(d0 + d)])
                    : 0.0h;
            }
            for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
                uint r = idx >> 6;
                uint d = idx & 63u;
                sB[idx] = (r < k_valid)
                    ? half(k_cache[(long(k_base + r) * long(p.Hkv) + long(hkv)) * 256L + long(d0 + d)])
                    : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            op_nt.run(tA, tB, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (uint i = 0u; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sS[uint(idx[1]) * 64u + uint(idx[0])] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax over 64 cols (2 cols per lane) -> writes P directly into sA (half)
        for (uint r = 0u; r < 8u; ++r) {
            uint q_r = r0 + r;
            uint q_pos = p.start_pos + q_base_t + q_r;
            uint c_a = lane;
            uint c_b = lane + 32u;
            float sc_a = (q_r < q_valid && c_a < k_valid && (k_base + c_a) <= q_pos)
                ? (sS[q_r * 64u + c_a] * scale) : -FLT_MAX;
            float sc_b = (q_r < q_valid && c_b < k_valid && (k_base + c_b) <= q_pos)
                ? (sS[q_r * 64u + c_b] * scale) : -FLT_MAX;
            float row_max = simd_max(max(sc_a, sc_b));
            float m_new = max(m_row[r], row_max);
            float alpha = (m_row[r] > -1e30f && m_new > -1e30f) ? exp(m_row[r] - m_new) : 0.0f;
            float pr_a = (sc_a > -1e30f && m_new > -1e30f) ? exp(sc_a - m_new) : 0.0f;
            float pr_b = (sc_b > -1e30f && m_new > -1e30f) ? exp(sc_b - m_new) : 0.0f;
            float p_sum = simd_sum(pr_a + pr_b);
            l_row[r] = l_row[r] * alpha + p_sum;
            m_row[r] = m_new;
            sA[q_r * 64u + c_a] = half(pr_a);
            sA[q_r * 64u + c_b] = half(pr_b);
            if (lane == 0u) s_alpha[q_r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Rescale cO[0..3] in registers and accumulate P @ V (4 x 64 dims = 256)
        for (uint i = 0u; i < cO0.get_capacity(); ++i) {
            if (cO0.is_valid_element(i)) {
                auto idx = cO0.get_multidimensional_index(i);
                float al = s_alpha[uint(idx[1])];
                cO0[i] *= al; cO1[i] *= al; cO2[i] *= al; cO3[i] *= al;
            }
        }
        for (uint d_blk = 0u; d_blk < 4u; ++d_blk) {
            uint d0 = d_blk * 64u;
            for (uint idx = tid; idx < 64u * 64u; idx += 128u) {
                uint r = idx >> 6;
                uint d = idx & 63u;
                sB[idx] = (r < k_valid)
                    ? half(v_cache[(long(k_base + r) * long(p.Hkv) + long(hkv)) * 256L + long(d0 + d)])
                    : 0.0h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (d_blk == 0u) op_nn.run(tA, tB, cO0);
            else if (d_blk == 1u) op_nn.run(tA, tB, cO1);
            else if (d_blk == 2u) op_nn.run(tA, tB, cO2);
            else op_nn.run(tA, tB, cO3);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (lane == 0u) {
        for (uint r = 0u; r < 8u; ++r)
            s_invl[r0 + r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = 0u; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint lm = uint(idx[1]);
            uint ln = uint(idx[0]);
            if (lm < q_valid) {
                float inv_l = s_invl[lm];
                long base = (long(q_base_t + lm) * long(p.Hq) + long(hq)) * 256L;
                long i0 = base + long(0u   + ln); out[i0] = bfloat((cO0[i] * inv_l) * q4_sigmoid(float(gate[i0])));
                long i1 = base + long(64u  + ln); out[i1] = bfloat((cO1[i] * inv_l) * q4_sigmoid(float(gate[i1])));
                long i2 = base + long(128u + ln); out[i2] = bfloat((cO2[i] * inv_l) * q4_sigmoid(float(gate[i2])));
                long i3 = base + long(192u + ln); out[i3] = bfloat((cO3[i] * inv_l) * q4_sigmoid(float(gate[i3])));
            }
        }
    }
}
#endif

kernel void qwen4_swiglu_kernel(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up   [[buffer(1)]],
    device bfloat* out        [[buffer(2)]],
    constant Q4ElemParams& p  [[buffer(3)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid < p.n) {
        out[gid] = bfloat(q4_silu(float(gate[gid])) * float(up[gid]));
    }
}

struct Q4AddGatedSharedParams {
    uint T;
    uint D;
};

kernel void qwen4_add_gated_shared_kernel(
    device bfloat* moe_out               [[buffer(0)]],
    device const bfloat* shared_out      [[buffer(1)]],
    device const bfloat* shared_glogit   [[buffer(2)]],
    constant Q4AddGatedSharedParams& p   [[buffer(3)]],
    uint gid                             [[thread_position_in_grid]])
{
    if (gid >= p.T * p.D) return;
    uint t = gid / p.D;
    float g = q4_sigmoid(float(shared_glogit[t]));
    moe_out[gid] = bfloat(float(moe_out[gid]) + g * float(shared_out[gid]));
}

// ---------------------------------------------------------------------------
// 8. Two-Stage Argmax over [V] BF16 Logits
// ---------------------------------------------------------------------------
struct Q4ArgmaxParams {
    uint V;
    uint num_blocks;
};

kernel void qwen4_argmax_stage1_kernel(
    device const bfloat* logits [[buffer(0)]],
    device float* partial_vals  [[buffer(1)]],
    device int* partial_idxs    [[buffer(2)]],
    constant Q4ArgmaxParams& p  [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]])
{
    threadgroup float s_v[256];
    threadgroup int s_i[256];

    float best_v = -FLT_MAX;
    int best_i = 0;
    uint stride = p.num_blocks * tg_size;
    for (uint idx = tgid * tg_size + tid; idx < p.V; idx += stride) {
        float v = float(logits[idx]);
        if (v > best_v || (v == best_v && int(idx) < best_i)) {
            best_v = v;
            best_i = int(idx);
        }
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = s_v[tid + s];
            int oi = s_i[tid + s];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial_vals[tgid] = s_v[0];
        partial_idxs[tgid] = s_i[0];
    }
}

kernel void qwen4_argmax_stage2_kernel(
    device const float* partial_vals [[buffer(0)]],
    device const int* partial_idxs   [[buffer(1)]],
    device int* out_id               [[buffer(2)]],
    constant Q4ArgmaxParams& p       [[buffer(3)]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]])
{
    threadgroup float s_v[256];
    threadgroup int s_i[256];

    if (tid < p.num_blocks) {
        s_v[tid] = partial_vals[tid];
        s_i[tid] = partial_idxs[tid];
    } else {
        s_v[tid] = -FLT_MAX;
        s_i[tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = s_v[tid + s];
            int oi = s_i[tid + s];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_id[0] = s_i[0];
    }
}

// ---------------------------------------------------------------------------
// 9. Lever 4 High-Occupancy Fused Decode Kernels (T == 1)
// ---------------------------------------------------------------------------
struct Q4HcDownParams {
    uint N;      // hc_lowrank (256)
    uint K;      // hc * D (8192)
    float inv_hc;
    uint T;      // 1..8
};

// Grid: (N, 1), TG: 128 (4 simdgroups splitting K), supports T=1..8 reading weights ONCE
// Explicit scalar accumulators (zero stack spill!) for T=1, 6, 8, and generic T<=8.
kernel void qwen4_hc_down_silu_fp8_kernel(
    device const bfloat* x       [[buffer(0)]],
    device const uchar* W8       [[buffer(1)]],
    device const float* Wsc      [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant Q4HcDownParams& p   [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint n = tgid;
    if (n >= p.N) return;
    device const uchar4* w4 = reinterpret_cast<device const uchar4*>(W8 + long(n) * long(p.K));
    uint k4 = p.K >> 2;
    uint T = p.T;
    threadgroup float sm[8][4];

    if (T == 1u) {
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
        float a0 = 0.0f;
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 wv = w4[i];
            float4 xv = float4(x0[i]);
            a0 = fma(kQ4E4M3Lut[wv.x], xv.x, fma(kQ4E4M3Lut[wv.y], xv.y, fma(kQ4E4M3Lut[wv.z], xv.z, fma(kQ4E4M3Lut[wv.w], xv.w, a0))));
        }
        float s0 = simd_sum(a0);
        if (lane == 0u) sm[0][sg_id] = s0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = ((sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3])) * Wsc[n];
            out[n] = bfloat(q4_silu(tot * p.inv_hc));
        }
        return;
    }

    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0L * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1L * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2L * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3L * long(p.K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4L * long(p.K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + 5L * long(p.K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + 6L * long(p.K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + 7L * long(p.K));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if (T == 6u) {
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 wv = w4[i];
            float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
            a0 += dot(wf, float4(x0[i]));
            a1 += dot(wf, float4(x1[i]));
            a2 += dot(wf, float4(x2[i]));
            a3 += dot(wf, float4(x3[i]));
            a4 += dot(wf, float4(x4[i]));
            a5 += dot(wf, float4(x5[i]));
        }
    } else if (T == 8u) {
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 wv = w4[i];
            float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
            a0 += dot(wf, float4(x0[i]));
            a1 += dot(wf, float4(x1[i]));
            a2 += dot(wf, float4(x2[i]));
            a3 += dot(wf, float4(x3[i]));
            a4 += dot(wf, float4(x4[i]));
            a5 += dot(wf, float4(x5[i]));
            a6 += dot(wf, float4(x6[i]));
            a7 += dot(wf, float4(x7[i]));
        }
    } else {
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 wv = w4[i];
            float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
            a0 += dot(wf, float4(x0[i]));
            if (T > 1u) a1 += dot(wf, float4(x1[i]));
            if (T > 2u) a2 += dot(wf, float4(x2[i]));
            if (T > 3u) a3 += dot(wf, float4(x3[i]));
            if (T > 4u) a4 += dot(wf, float4(x4[i]));
            if (T > 5u) a5 += dot(wf, float4(x5[i]));
            if (T > 6u) a6 += dot(wf, float4(x6[i]));
            if (T > 7u) a7 += dot(wf, float4(x7[i]));
        }
    }
    a0 = simd_sum(a0); if (lane == 0u) sm[0][sg_id] = a0;
    if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) sm[1][sg_id] = a1; }
    if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) sm[2][sg_id] = a2; }
    if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) sm[3][sg_id] = a3; }
    if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) sm[4][sg_id] = a4; }
    if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) sm[5][sg_id] = a5; }
    if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) sm[6][sg_id] = a6; }
    if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) sm[7][sg_id] = a7; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float tot = ((sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3])) * Wsc[n];
        out[long(tid) * long(p.N) + long(n)] = bfloat(q4_silu(tot * p.inv_hc));
    }
}

kernel void qwen4_hc_down_silu_bf16_kernel(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* W       [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant Q4HcDownParams& p   [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint n = tgid;
    if (n >= p.N) return;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W + long(n) * long(p.K));
    uint k4 = p.K >> 2;
    uint T = p.T;
    threadgroup float sm[8][4];

    if (T == 1u) {
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
        float a0 = 0.0f;
        for (uint i = tid; i < k4; i += 128u) {
            a0 += dot(float4(w4[i]), float4(x0[i]));
        }
        float s0 = simd_sum(a0);
        if (lane == 0u) sm[0][sg_id] = s0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = (sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3]);
            out[n] = bfloat(q4_silu(tot * p.inv_hc));
        }
        return;
    }

    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0L * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1L * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2L * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3L * long(p.K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4L * long(p.K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + 5L * long(p.K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + 6L * long(p.K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + 7L * long(p.K));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    if (T == 6u) {
        for (uint i = tid; i < k4; i += 128u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(x0[i]));
            a1 += dot(wf, float4(x1[i]));
            a2 += dot(wf, float4(x2[i]));
            a3 += dot(wf, float4(x3[i]));
            a4 += dot(wf, float4(x4[i]));
            a5 += dot(wf, float4(x5[i]));
        }
    } else if (T == 8u) {
        for (uint i = tid; i < k4; i += 128u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(x0[i]));
            a1 += dot(wf, float4(x1[i]));
            a2 += dot(wf, float4(x2[i]));
            a3 += dot(wf, float4(x3[i]));
            a4 += dot(wf, float4(x4[i]));
            a5 += dot(wf, float4(x5[i]));
            a6 += dot(wf, float4(x6[i]));
            a7 += dot(wf, float4(x7[i]));
        }
    } else {
        for (uint i = tid; i < k4; i += 128u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(x0[i]));
            if (T > 1u) a1 += dot(wf, float4(x1[i]));
            if (T > 2u) a2 += dot(wf, float4(x2[i]));
            if (T > 3u) a3 += dot(wf, float4(x3[i]));
            if (T > 4u) a4 += dot(wf, float4(x4[i]));
            if (T > 5u) a5 += dot(wf, float4(x5[i]));
            if (T > 6u) a6 += dot(wf, float4(x6[i]));
            if (T > 7u) a7 += dot(wf, float4(x7[i]));
        }
    }
    a0 = simd_sum(a0); if (lane == 0u) sm[0][sg_id] = a0;
    if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) sm[1][sg_id] = a1; }
    if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) sm[2][sg_id] = a2; }
    if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) sm[3][sg_id] = a3; }
    if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) sm[4][sg_id] = a4; }
    if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) sm[5][sg_id] = a5; }
    if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) sm[6][sg_id] = a6; }
    if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) sm[7][sg_id] = a7; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float tot = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
        out[long(tid) * long(p.N) + long(n)] = bfloat(q4_silu(tot * p.inv_hc));
    }
}

struct Q4HcUpMixParams {
    uint D;        // 2048
    uint hc;       // 4
    uint lowrank;  // 256
    uint T;        // 1..8
};

// Fused input_mix_weight_up + sigmoid + weighted sum across hc streams -> b_mixed[T, D]
// Grid: ((D + 3) / 4, 1), TG: 128 (4 simdgroups, 1 simdgroup = 1 output dim d)
// Uses bfloat4 shared memory (4 KiB vs 8 KiB) + explicit scalar registers (zero stack spill!).
kernel void qwen4_hc_up_mix_fp8_kernel(
    device const bfloat* hc_down   [[buffer(0)]],
    device const bfloat* x_norm    [[buffer(1)]],
    device const uchar* W8         [[buffer(2)]],
    device const float* Wsc        [[buffer(3)]],
    device bfloat* mixed_out       [[buffer(4)]],
    constant Q4HcUpMixParams& p    [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 s_down[8][64]; // [T<=8, 256 bfloats] = 4 KiB
    uint k4 = p.lowrank >> 2;
    uint T = p.T;
    if (tid < k4) {
        for (uint t = 0u; t < T; ++t) {
            device const bfloat4* d4 = reinterpret_cast<device const bfloat4*>(hc_down + long(t) * long(p.lowrank));
            s_down[t][tid] = d4[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tgid * 4u + sg_id;
    if (d >= p.D) return;

    uint hc_D = p.hc * p.D;
    float inv_hc = 1.0f / float(p.hc);

    if (T == 1u) {
        float m0 = 0.0f;
        for (uint s = 0u; s < p.hc; ++s) {
            uint row = s * p.D + d;
            device const uchar4* w4 = reinterpret_cast<device const uchar4*>(W8 + long(row) * long(p.lowrank));
            float a0 = 0.0f;
            for (uint i = lane; i < k4; i += 32u) {
                uchar4 wv = w4[i];
                float4 dv = float4(s_down[0][i]);
                a0 = fma(kQ4E4M3Lut[wv.x], dv.x, fma(kQ4E4M3Lut[wv.y], dv.y, fma(kQ4E4M3Lut[wv.z], dv.z, fma(kQ4E4M3Lut[wv.w], dv.w, a0))));
            }
            float v0 = simd_sum(a0) * Wsc[row];
            if (lane == 0u) m0 += q4_sigmoid(v0) * float(x_norm[row]);
        }
        if (lane == 0u) mixed_out[d] = bfloat(m0 * inv_hc);
        return;
    }

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
    for (uint s = 0u; s < p.hc; ++s) {
        uint row = s * p.D + d;
        device const uchar4* w4 = reinterpret_cast<device const uchar4*>(W8 + long(row) * long(p.lowrank));
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        if (T == 6u) {
            for (uint i = lane; i < k4; i += 32u) {
                uchar4 wv = w4[i];
                float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
                a0 += dot(wf, float4(s_down[0][i]));
                a1 += dot(wf, float4(s_down[1][i]));
                a2 += dot(wf, float4(s_down[2][i]));
                a3 += dot(wf, float4(s_down[3][i]));
                a4 += dot(wf, float4(s_down[4][i]));
                a5 += dot(wf, float4(s_down[5][i]));
            }
        } else if (T == 8u) {
            for (uint i = lane; i < k4; i += 32u) {
                uchar4 wv = w4[i];
                float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
                a0 += dot(wf, float4(s_down[0][i]));
                a1 += dot(wf, float4(s_down[1][i]));
                a2 += dot(wf, float4(s_down[2][i]));
                a3 += dot(wf, float4(s_down[3][i]));
                a4 += dot(wf, float4(s_down[4][i]));
                a5 += dot(wf, float4(s_down[5][i]));
                a6 += dot(wf, float4(s_down[6][i]));
                a7 += dot(wf, float4(s_down[7][i]));
            }
        } else {
            for (uint i = lane; i < k4; i += 32u) {
                uchar4 wv = w4[i];
                float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
                a0 += dot(wf, float4(s_down[0][i]));
                if (T > 1u) a1 += dot(wf, float4(s_down[1][i]));
                if (T > 2u) a2 += dot(wf, float4(s_down[2][i]));
                if (T > 3u) a3 += dot(wf, float4(s_down[3][i]));
                if (T > 4u) a4 += dot(wf, float4(s_down[4][i]));
                if (T > 5u) a5 += dot(wf, float4(s_down[5][i]));
                if (T > 6u) a6 += dot(wf, float4(s_down[6][i]));
                if (T > 7u) a7 += dot(wf, float4(s_down[7][i]));
            }
        }
        float sc = Wsc[row];
        a0 = simd_sum(a0) * sc; if (lane == 0u) m0 += q4_sigmoid(a0) * float(x_norm[0L * long(hc_D) + long(row)]);
        if (T > 1u) { a1 = simd_sum(a1) * sc; if (lane == 0u) m1 += q4_sigmoid(a1) * float(x_norm[1L * long(hc_D) + long(row)]); }
        if (T > 2u) { a2 = simd_sum(a2) * sc; if (lane == 0u) m2 += q4_sigmoid(a2) * float(x_norm[2L * long(hc_D) + long(row)]); }
        if (T > 3u) { a3 = simd_sum(a3) * sc; if (lane == 0u) m3 += q4_sigmoid(a3) * float(x_norm[3L * long(hc_D) + long(row)]); }
        if (T > 4u) { a4 = simd_sum(a4) * sc; if (lane == 0u) m4 += q4_sigmoid(a4) * float(x_norm[4L * long(hc_D) + long(row)]); }
        if (T > 5u) { a5 = simd_sum(a5) * sc; if (lane == 0u) m5 += q4_sigmoid(a5) * float(x_norm[5L * long(hc_D) + long(row)]); }
        if (T > 6u) { a6 = simd_sum(a6) * sc; if (lane == 0u) m6 += q4_sigmoid(a6) * float(x_norm[6L * long(hc_D) + long(row)]); }
        if (T > 7u) { a7 = simd_sum(a7) * sc; if (lane == 0u) m7 += q4_sigmoid(a7) * float(x_norm[7L * long(hc_D) + long(row)]); }
    }
    if (lane == 0u) {
        mixed_out[0L * long(p.D) + long(d)] = bfloat(m0 * inv_hc);
        if (T > 1u) mixed_out[1L * long(p.D) + long(d)] = bfloat(m1 * inv_hc);
        if (T > 2u) mixed_out[2L * long(p.D) + long(d)] = bfloat(m2 * inv_hc);
        if (T > 3u) mixed_out[3L * long(p.D) + long(d)] = bfloat(m3 * inv_hc);
        if (T > 4u) mixed_out[4L * long(p.D) + long(d)] = bfloat(m4 * inv_hc);
        if (T > 5u) mixed_out[5L * long(p.D) + long(d)] = bfloat(m5 * inv_hc);
        if (T > 6u) mixed_out[6L * long(p.D) + long(d)] = bfloat(m6 * inv_hc);
        if (T > 7u) mixed_out[7L * long(p.D) + long(d)] = bfloat(m7 * inv_hc);
    }
}

kernel void qwen4_hc_up_mix_bf16_kernel(
    device const bfloat* hc_down   [[buffer(0)]],
    device const bfloat* x_norm    [[buffer(1)]],
    device const bfloat* W         [[buffer(2)]],
    device bfloat* mixed_out       [[buffer(3)]],
    constant Q4HcUpMixParams& p    [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg_id                     [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 s_down[8][64];
    uint k4 = p.lowrank >> 2;
    uint T = p.T;
    if (tid < k4) {
        for (uint t = 0u; t < T; ++t) {
            device const bfloat4* d4 = reinterpret_cast<device const bfloat4*>(hc_down + long(t) * long(p.lowrank));
            s_down[t][tid] = d4[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tgid * 4u + sg_id;
    if (d >= p.D) return;

    uint hc_D = p.hc * p.D;
    float inv_hc = 1.0f / float(p.hc);

    if (T == 1u) {
        float m0 = 0.0f;
        for (uint s = 0u; s < p.hc; ++s) {
            uint row = s * p.D + d;
            device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W + long(row) * long(p.lowrank));
            float a0 = 0.0f;
            for (uint i = lane; i < k4; i += 32u) {
                a0 += dot(float4(w4[i]), float4(s_down[0][i]));
            }
            float v0 = simd_sum(a0);
            if (lane == 0u) m0 += q4_sigmoid(v0) * float(x_norm[row]);
        }
        if (lane == 0u) mixed_out[d] = bfloat(m0 * inv_hc);
        return;
    }

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
    for (uint s = 0u; s < p.hc; ++s) {
        uint row = s * p.D + d;
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W + long(row) * long(p.lowrank));
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        if (T == 6u) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wf = float4(w4[i]);
                a0 += dot(wf, float4(s_down[0][i]));
                a1 += dot(wf, float4(s_down[1][i]));
                a2 += dot(wf, float4(s_down[2][i]));
                a3 += dot(wf, float4(s_down[3][i]));
                a4 += dot(wf, float4(s_down[4][i]));
                a5 += dot(wf, float4(s_down[5][i]));
            }
        } else if (T == 8u) {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wf = float4(w4[i]);
                a0 += dot(wf, float4(s_down[0][i]));
                a1 += dot(wf, float4(s_down[1][i]));
                a2 += dot(wf, float4(s_down[2][i]));
                a3 += dot(wf, float4(s_down[3][i]));
                a4 += dot(wf, float4(s_down[4][i]));
                a5 += dot(wf, float4(s_down[5][i]));
                a6 += dot(wf, float4(s_down[6][i]));
                a7 += dot(wf, float4(s_down[7][i]));
            }
        } else {
            for (uint i = lane; i < k4; i += 32u) {
                float4 wf = float4(w4[i]);
                a0 += dot(wf, float4(s_down[0][i]));
                if (T > 1u) a1 += dot(wf, float4(s_down[1][i]));
                if (T > 2u) a2 += dot(wf, float4(s_down[2][i]));
                if (T > 3u) a3 += dot(wf, float4(s_down[3][i]));
                if (T > 4u) a4 += dot(wf, float4(s_down[4][i]));
                if (T > 5u) a5 += dot(wf, float4(s_down[5][i]));
                if (T > 6u) a6 += dot(wf, float4(s_down[6][i]));
                if (T > 7u) a7 += dot(wf, float4(s_down[7][i]));
            }
        }
        a0 = simd_sum(a0); if (lane == 0u) m0 += q4_sigmoid(a0) * float(x_norm[0L * long(hc_D) + long(row)]);
        if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) m1 += q4_sigmoid(a1) * float(x_norm[1L * long(hc_D) + long(row)]); }
        if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) m2 += q4_sigmoid(a2) * float(x_norm[2L * long(hc_D) + long(row)]); }
        if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) m3 += q4_sigmoid(a3) * float(x_norm[3L * long(hc_D) + long(row)]); }
        if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) m4 += q4_sigmoid(a4) * float(x_norm[4L * long(hc_D) + long(row)]); }
        if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) m5 += q4_sigmoid(a5) * float(x_norm[5L * long(hc_D) + long(row)]); }
        if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) m6 += q4_sigmoid(a6) * float(x_norm[6L * long(hc_D) + long(row)]); }
        if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) m7 += q4_sigmoid(a7) * float(x_norm[7L * long(hc_D) + long(row)]); }
    }
    if (lane == 0u) {
        mixed_out[0L * long(p.D) + long(d)] = bfloat(m0 * inv_hc);
        if (T > 1u) mixed_out[1L * long(p.D) + long(d)] = bfloat(m1 * inv_hc);
        if (T > 2u) mixed_out[2L * long(p.D) + long(d)] = bfloat(m2 * inv_hc);
        if (T > 3u) mixed_out[3L * long(p.D) + long(d)] = bfloat(m3 * inv_hc);
        if (T > 4u) mixed_out[4L * long(p.D) + long(d)] = bfloat(m4 * inv_hc);
        if (T > 5u) mixed_out[5L * long(p.D) + long(d)] = bfloat(m5 * inv_hc);
        if (T > 6u) mixed_out[6L * long(p.D) + long(d)] = bfloat(m6 * inv_hc);
        if (T > 7u) mixed_out[7L * long(p.D) + long(d)] = bfloat(m7 * inv_hc);
    }
}

struct Q4HcInjPartParams {
    uint hc;       // 4
    uint K;        // hc * D = 8192
    uint D;        // 2048
    uint split_k;  // 32
    uint T;        // 1..8
};

// High-occupancy Split-K=32 projection for block_inject_weight [4, 8192] BF16, T=1..8
// Grid: (32, 1), TG: 128 (4 simdgroups = 4 streams)
kernel void qwen4_hc_inj_part_kernel(
    device const bfloat* x_norm     [[buffer(0)]],
    device const bfloat* W_inj      [[buffer(1)]],
    device float* part_out          [[buffer(2)]], // [split_k, T, hc]
    constant Q4HcInjPartParams& p   [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint k4_tot = p.K >> 2;
    uint k4_per_tg = (k4_tot + p.split_k - 1u) / p.split_k;
    uint k4_start = tgid * k4_per_tg;
    uint k4_end = min(k4_tot, k4_start + k4_per_tg);
    uint k4_cnt = (k4_end > k4_start) ? (k4_end - k4_start) : 0u;
    uint T = p.T;

    if (T == 1u) {
        threadgroup float4 s_x[64];
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_norm);
        if (tid < k4_cnt) {
            s_x[tid] = float4(x4[k4_start + tid]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id >= p.hc) return;
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W_inj + long(sg_id) * long(p.K));
        float acc = 0.0f;
        for (uint i = lane; i < k4_cnt; i += 32u) {
            acc += dot(s_x[i], float4(w4[k4_start + i]));
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            part_out[tgid * p.hc + sg_id] = acc;
        }
        return;
    }

    if (sg_id >= p.hc) return;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W_inj + long(sg_id) * long(p.K));
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x_norm + 0L * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x_norm + 1L * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x_norm + 2L * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x_norm + 3L * long(p.K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x_norm + 4L * long(p.K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x_norm + 5L * long(p.K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x_norm + 6L * long(p.K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x_norm + 7L * long(p.K));
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    if (T == 6u) {
        for (uint i = lane; i < k4_cnt; i += 32u) {
            uint idx = k4_start + i;
            float4 wf = float4(w4[idx]);
            a0 += dot(wf, float4(x0[idx]));
            a1 += dot(wf, float4(x1[idx]));
            a2 += dot(wf, float4(x2[idx]));
            a3 += dot(wf, float4(x3[idx]));
            a4 += dot(wf, float4(x4[idx]));
            a5 += dot(wf, float4(x5[idx]));
        }
    } else if (T == 8u) {
        for (uint i = lane; i < k4_cnt; i += 32u) {
            uint idx = k4_start + i;
            float4 wf = float4(w4[idx]);
            a0 += dot(wf, float4(x0[idx]));
            a1 += dot(wf, float4(x1[idx]));
            a2 += dot(wf, float4(x2[idx]));
            a3 += dot(wf, float4(x3[idx]));
            a4 += dot(wf, float4(x4[idx]));
            a5 += dot(wf, float4(x5[idx]));
            a6 += dot(wf, float4(x6[idx]));
            a7 += dot(wf, float4(x7[idx]));
        }
    } else {
        for (uint i = lane; i < k4_cnt; i += 32u) {
            uint idx = k4_start + i;
            float4 wf = float4(w4[idx]);
            a0 += dot(wf, float4(x0[idx]));
            if (T > 1u) a1 += dot(wf, float4(x1[idx]));
            if (T > 2u) a2 += dot(wf, float4(x2[idx]));
            if (T > 3u) a3 += dot(wf, float4(x3[idx]));
            if (T > 4u) a4 += dot(wf, float4(x4[idx]));
            if (T > 5u) a5 += dot(wf, float4(x5[idx]));
            if (T > 6u) a6 += dot(wf, float4(x6[idx]));
            if (T > 7u) a7 += dot(wf, float4(x7[idx]));
        }
    }
    uint base_p = tgid * T * p.hc + sg_id;
    a0 = simd_sum(a0); if (lane == 0u) part_out[base_p + 0u * p.hc] = a0;
    if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) part_out[base_p + 1u * p.hc] = a1; }
    if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) part_out[base_p + 2u * p.hc] = a2; }
    if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) part_out[base_p + 3u * p.hc] = a3; }
    if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) part_out[base_p + 4u * p.hc] = a4; }
    if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) part_out[base_p + 5u * p.hc] = a5; }
    if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) part_out[base_p + 6u * p.hc] = a6; }
    if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) part_out[base_p + 7u * p.hc] = a7; }
}

// Fuses Split-K reduction of part_out[32, T, 4] + hc_inject into b_hyper (T=1..8)
// Grid: ((T * hc * D + 255) / 256, 1), TG: 256
kernel void qwen4_hc_inject_from_part_kernel(
    device bfloat* hyper            [[buffer(0)]],
    device const bfloat* sub_out    [[buffer(1)]],
    device const float* part_out    [[buffer(2)]],
    constant Q4HcInjPartParams& p   [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    threadgroup float s_w[32]; // [T * hc <= 32]
    uint thc = p.T * p.hc;
    for (uint idx = sg_id; idx < thc; idx += 8u) {
        float v = (lane < p.split_k) ? part_out[lane * thc + idx] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) {
            s_w[idx] = 2.0f * q4_sigmoid(tot / float(p.hc));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gid = tgid * 256u + tid;
    uint hc_D = p.hc * p.D;
    uint total = p.T * hc_D;
    if (gid >= total) return;
    uint t = gid / hc_D;
    uint rem = gid - t * hc_D;
    uint s = rem / p.D;
    uint d = rem - s * p.D;
    float val = float(hyper[gid]) + s_w[t * p.hc + s] * float(sub_out[long(t) * long(p.D) + long(d)]);
    hyper[gid] = bfloat(val);
}

// High-occupancy 1-row-per-TG BF16 GEMV for small-N projections (M=1..8, e.g. moe_gate [256, 2048], lin_a/b [32, 2048])
// Grid: (N, 1), TG: 128 (4 simdgroups splitting K), reads W ONCE across M tokens!
kernel void qwen4_bf16_gemv_1row_tg_kernel(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* W       [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant Q4HcDownParams& p   [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint n = tgid;
    if (n >= p.N) return;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W + long(n) * long(p.K));
    uint k4 = p.K >> 2;
    uint T = p.T;
    threadgroup float sm[8][4];
    if (T == 1u) {
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
        float acc = 0.0f;
        for (uint i = tid; i < k4; i += 128u) {
            acc += dot(float4(x4[i]), float4(w4[i]));
        }
        acc = simd_sum(acc);
        if (lane == 0u) sm[0][sg_id] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            out[n] = bfloat((sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3]));
        }
        return;
    }
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0L * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1L * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2L * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3L * long(p.K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4L * long(p.K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + 5L * long(p.K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + 6L * long(p.K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + 7L * long(p.K));
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    if (T == 6u) {
        for (uint i = tid; i < k4; i += 128u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(x0[i])); a1 += dot(wf, float4(x1[i])); a2 += dot(wf, float4(x2[i]));
            a3 += dot(wf, float4(x3[i])); a4 += dot(wf, float4(x4[i])); a5 += dot(wf, float4(x5[i]));
        }
    } else if (T == 8u) {
        for (uint i = tid; i < k4; i += 128u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(x0[i])); a1 += dot(wf, float4(x1[i])); a2 += dot(wf, float4(x2[i])); a3 += dot(wf, float4(x3[i]));
            a4 += dot(wf, float4(x4[i])); a5 += dot(wf, float4(x5[i])); a6 += dot(wf, float4(x6[i])); a7 += dot(wf, float4(x7[i]));
        }
    } else {
        for (uint i = tid; i < k4; i += 128u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(x0[i]));
            if (T > 1u) a1 += dot(wf, float4(x1[i]));
            if (T > 2u) a2 += dot(wf, float4(x2[i]));
            if (T > 3u) a3 += dot(wf, float4(x3[i]));
            if (T > 4u) a4 += dot(wf, float4(x4[i]));
            if (T > 5u) a5 += dot(wf, float4(x5[i]));
            if (T > 6u) a6 += dot(wf, float4(x6[i]));
            if (T > 7u) a7 += dot(wf, float4(x7[i]));
        }
    }
    a0 = simd_sum(a0); if (lane == 0u) sm[0][sg_id] = a0;
    if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) sm[1][sg_id] = a1; }
    if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) sm[2][sg_id] = a2; }
    if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) sm[3][sg_id] = a3; }
    if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) sm[4][sg_id] = a4; }
    if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) sm[5][sg_id] = a5; }
    if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) sm[6][sg_id] = a6; }
    if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) sm[7][sg_id] = a7; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        out[long(tid) * long(p.N) + long(n)] = bfloat((sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]));
    }
}

// Fused Shared Expert Gate+Up+SwiGLU + shared_expert_gate (T = 1..8, Grid: (sh_inter + 1, 1), TG: 128)
// tgid < sh_inter: gate+up+SwiGLU for row n = tgid across T tokens (reading weights ONCE!)
// tgid == sh_inter: computes shared_expert_gate [1, D] BF16 dot x[t] -> glogit[t] in parallel (zero extra dispatch!)
kernel void qwen4_shared_gate_up_swiglu_fp8_kernel(
    device const bfloat* x       [[buffer(0)]],
    device const uchar* Wg       [[buffer(1)]],
    device const float* Wg_sc    [[buffer(2)]],
    device const uchar* Wu       [[buffer(3)]],
    device const float* Wu_sc    [[buffer(4)]],
    device const bfloat* Wsg     [[buffer(5)]],
    device bfloat* out           [[buffer(6)]],
    device bfloat* glogit_out    [[buffer(7)]],
    constant Q4HcDownParams& p   [[buffer(8)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint n = tgid;
    uint k4 = p.K >> 2;
    uint T = p.T;
    if (n == p.N) {
        // Compute shared_expert_gate [1, K] BF16 * x[T, K] -> glogit_out[T]
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(Wsg);
        threadgroup float sm_l[8][4];
        for (uint t = 0u; t < T; ++t) {
            device const bfloat4* xt = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.K));
            float a = 0.0f;
            for (uint i = tid; i < k4; i += 128u) {
                a += dot(float4(w4[i]), float4(xt[i]));
            }
            float s = simd_sum(a);
            if (lane == 0u) sm_l[t][sg_id] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < T) {
            glogit_out[tid] = bfloat((sm_l[tid][0] + sm_l[tid][1]) + (sm_l[tid][2] + sm_l[tid][3]));
        }
        return;
    }
    if (n > p.N) return;

    device const uchar4* wg4 = reinterpret_cast<device const uchar4*>(Wg + long(n) * long(p.K));
    device const uchar4* wu4 = reinterpret_cast<device const uchar4*>(Wu + long(n) * long(p.K));
    threadgroup float sm_g[8][4];
    threadgroup float sm_u[8][4];

    if (T == 1u) {
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
        float ag = 0.0f, au = 0.0f;
        for (uint i = tid; i < k4; i += 128u) {
            float4 xv = float4(x0[i]);
            uchar4 gv = wg4[i];
            uchar4 uv = wu4[i];
            ag = fma(kQ4E4M3Lut[gv.x], xv.x, fma(kQ4E4M3Lut[gv.y], xv.y, fma(kQ4E4M3Lut[gv.z], xv.z, fma(kQ4E4M3Lut[gv.w], xv.w, ag))));
            au = fma(kQ4E4M3Lut[uv.x], xv.x, fma(kQ4E4M3Lut[uv.y], xv.y, fma(kQ4E4M3Lut[uv.z], xv.z, fma(kQ4E4M3Lut[uv.w], xv.w, au))));
        }
        ag = simd_sum(ag); au = simd_sum(au);
        if (lane == 0u) { sm_g[0][sg_id] = ag; sm_u[0][sg_id] = au; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float g = ((sm_g[0][0] + sm_g[0][1]) + (sm_g[0][2] + sm_g[0][3])) * Wg_sc[n];
            float u = ((sm_u[0][0] + sm_u[0][1]) + (sm_u[0][2] + sm_u[0][3])) * Wu_sc[n];
            out[n] = bfloat(q4_silu(g) * u);
        }
        return;
    }

    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0L * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1L * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2L * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3L * long(p.K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4L * long(p.K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + 5L * long(p.K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + 6L * long(p.K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + 7L * long(p.K));
    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0;
    float u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0, u6 = 0, u7 = 0;
    if (T == 6u) {
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 gv = wg4[i]; uchar4 uv = wu4[i];
            float4 fg = float4(kQ4E4M3Lut[gv.x], kQ4E4M3Lut[gv.y], kQ4E4M3Lut[gv.z], kQ4E4M3Lut[gv.w]);
            float4 fu = float4(kQ4E4M3Lut[uv.x], kQ4E4M3Lut[uv.y], kQ4E4M3Lut[uv.z], kQ4E4M3Lut[uv.w]);
            float4 v0 = float4(x0[i]); g0 += dot(fg, v0); u0 += dot(fu, v0);
            float4 v1 = float4(x1[i]); g1 += dot(fg, v1); u1 += dot(fu, v1);
            float4 v2 = float4(x2[i]); g2 += dot(fg, v2); u2 += dot(fu, v2);
            float4 v3 = float4(x3[i]); g3 += dot(fg, v3); u3 += dot(fu, v3);
            float4 v4 = float4(x4[i]); g4 += dot(fg, v4); u4 += dot(fu, v4);
            float4 v5 = float4(x5[i]); g5 += dot(fg, v5); u5 += dot(fu, v5);
        }
    } else if (T == 8u) {
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 gv = wg4[i]; uchar4 uv = wu4[i];
            float4 fg = float4(kQ4E4M3Lut[gv.x], kQ4E4M3Lut[gv.y], kQ4E4M3Lut[gv.z], kQ4E4M3Lut[gv.w]);
            float4 fu = float4(kQ4E4M3Lut[uv.x], kQ4E4M3Lut[uv.y], kQ4E4M3Lut[uv.z], kQ4E4M3Lut[uv.w]);
            float4 v0 = float4(x0[i]); g0 += dot(fg, v0); u0 += dot(fu, v0);
            float4 v1 = float4(x1[i]); g1 += dot(fg, v1); u1 += dot(fu, v1);
            float4 v2 = float4(x2[i]); g2 += dot(fg, v2); u2 += dot(fu, v2);
            float4 v3 = float4(x3[i]); g3 += dot(fg, v3); u3 += dot(fu, v3);
            float4 v4 = float4(x4[i]); g4 += dot(fg, v4); u4 += dot(fu, v4);
            float4 v5 = float4(x5[i]); g5 += dot(fg, v5); u5 += dot(fu, v5);
            float4 v6 = float4(x6[i]); g6 += dot(fg, v6); u6 += dot(fu, v6);
            float4 v7 = float4(x7[i]); g7 += dot(fg, v7); u7 += dot(fu, v7);
        }
    } else {
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 gv = wg4[i]; uchar4 uv = wu4[i];
            float4 fg = float4(kQ4E4M3Lut[gv.x], kQ4E4M3Lut[gv.y], kQ4E4M3Lut[gv.z], kQ4E4M3Lut[gv.w]);
            float4 fu = float4(kQ4E4M3Lut[uv.x], kQ4E4M3Lut[uv.y], kQ4E4M3Lut[uv.z], kQ4E4M3Lut[uv.w]);
            { float4 v0 = float4(x0[i]); g0 += dot(fg, v0); u0 += dot(fu, v0); }
            if (T > 1u) { float4 v1 = float4(x1[i]); g1 += dot(fg, v1); u1 += dot(fu, v1); }
            if (T > 2u) { float4 v2 = float4(x2[i]); g2 += dot(fg, v2); u2 += dot(fu, v2); }
            if (T > 3u) { float4 v3 = float4(x3[i]); g3 += dot(fg, v3); u3 += dot(fu, v3); }
            if (T > 4u) { float4 v4 = float4(x4[i]); g4 += dot(fg, v4); u4 += dot(fu, v4); }
            if (T > 5u) { float4 v5 = float4(x5[i]); g5 += dot(fg, v5); u5 += dot(fu, v5); }
            if (T > 6u) { float4 v6 = float4(x6[i]); g6 += dot(fg, v6); u6 += dot(fu, v6); }
            if (T > 7u) { float4 v7 = float4(x7[i]); g7 += dot(fg, v7); u7 += dot(fu, v7); }
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); if (lane == 0u) { sm_g[0][sg_id] = g0; sm_u[0][sg_id] = u0; }
    if (T > 1u) { g1 = simd_sum(g1); u1 = simd_sum(u1); if (lane == 0u) { sm_g[1][sg_id] = g1; sm_u[1][sg_id] = u1; } }
    if (T > 2u) { g2 = simd_sum(g2); u2 = simd_sum(u2); if (lane == 0u) { sm_g[2][sg_id] = g2; sm_u[2][sg_id] = u2; } }
    if (T > 3u) { g3 = simd_sum(g3); u3 = simd_sum(u3); if (lane == 0u) { sm_g[3][sg_id] = g3; sm_u[3][sg_id] = u3; } }
    if (T > 4u) { g4 = simd_sum(g4); u4 = simd_sum(u4); if (lane == 0u) { sm_g[4][sg_id] = g4; sm_u[4][sg_id] = u4; } }
    if (T > 5u) { g5 = simd_sum(g5); u5 = simd_sum(u5); if (lane == 0u) { sm_g[5][sg_id] = g5; sm_u[5][sg_id] = u5; } }
    if (T > 6u) { g6 = simd_sum(g6); u6 = simd_sum(u6); if (lane == 0u) { sm_g[6][sg_id] = g6; sm_u[6][sg_id] = u6; } }
    if (T > 7u) { g7 = simd_sum(g7); u7 = simd_sum(u7); if (lane == 0u) { sm_g[7][sg_id] = g7; sm_u[7][sg_id] = u7; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float g = ((sm_g[tid][0] + sm_g[tid][1]) + (sm_g[tid][2] + sm_g[tid][3])) * Wg_sc[n];
        float u = ((sm_u[tid][0] + sm_u[tid][1]) + (sm_u[tid][2] + sm_u[tid][3])) * Wu_sc[n];
        out[long(tid) * long(p.N) + long(n)] = bfloat(q4_silu(g) * u);
    }
}

kernel void qwen4_shared_gate_up_swiglu_bf16_kernel(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* Wg      [[buffer(1)]],
    device const bfloat* Wu      [[buffer(2)]],
    device const bfloat* Wsg     [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    device bfloat* glogit_out    [[buffer(5)]],
    constant Q4HcDownParams& p   [[buffer(6)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint n = tgid;
    uint k4 = p.K >> 2;
    uint T = p.T;
    if (n == p.N) {
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(Wsg);
        threadgroup float sm_l[8][4];
        for (uint t = 0u; t < T; ++t) {
            device const bfloat4* xt = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.K));
            float a = 0.0f;
            for (uint i = tid; i < k4; i += 128u) {
                a += dot(float4(w4[i]), float4(xt[i]));
            }
            float s = simd_sum(a);
            if (lane == 0u) sm_l[t][sg_id] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < T) {
            glogit_out[tid] = bfloat((sm_l[tid][0] + sm_l[tid][1]) + (sm_l[tid][2] + sm_l[tid][3]));
        }
        return;
    }
    if (n > p.N) return;

    device const bfloat4* wg4 = reinterpret_cast<device const bfloat4*>(Wg + long(n) * long(p.K));
    device const bfloat4* wu4 = reinterpret_cast<device const bfloat4*>(Wu + long(n) * long(p.K));
    threadgroup float sm_g[8][4];
    threadgroup float sm_u[8][4];

    if (T == 1u) {
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
        float ag = 0.0f, au = 0.0f;
        for (uint i = tid; i < k4; i += 128u) {
            float4 xv = float4(x0[i]);
            ag += dot(xv, float4(wg4[i]));
            au += dot(xv, float4(wu4[i]));
        }
        ag = simd_sum(ag); au = simd_sum(au);
        if (lane == 0u) { sm_g[0][sg_id] = ag; sm_u[0][sg_id] = au; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float g = (sm_g[0][0] + sm_g[0][1]) + (sm_g[0][2] + sm_g[0][3]);
            float u = (sm_u[0][0] + sm_u[0][1]) + (sm_u[0][2] + sm_u[0][3]);
            out[n] = bfloat(q4_silu(g) * u);
        }
        return;
    }

    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0L * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1L * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2L * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3L * long(p.K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4L * long(p.K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + 5L * long(p.K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + 6L * long(p.K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + 7L * long(p.K));
    float g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0;
    float u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0, u5 = 0, u6 = 0, u7 = 0;
    if (T == 6u) {
        for (uint i = tid; i < k4; i += 128u) {
            float4 fg = float4(wg4[i]); float4 fu = float4(wu4[i]);
            float4 v0 = float4(x0[i]); g0 += dot(fg, v0); u0 += dot(fu, v0);
            float4 v1 = float4(x1[i]); g1 += dot(fg, v1); u1 += dot(fu, v1);
            float4 v2 = float4(x2[i]); g2 += dot(fg, v2); u2 += dot(fu, v2);
            float4 v3 = float4(x3[i]); g3 += dot(fg, v3); u3 += dot(fu, v3);
            float4 v4 = float4(x4[i]); g4 += dot(fg, v4); u4 += dot(fu, v4);
            float4 v5 = float4(x5[i]); g5 += dot(fg, v5); u5 += dot(fu, v5);
        }
    } else if (T == 8u) {
        for (uint i = tid; i < k4; i += 128u) {
            float4 fg = float4(wg4[i]); float4 fu = float4(wu4[i]);
            float4 v0 = float4(x0[i]); g0 += dot(fg, v0); u0 += dot(fu, v0);
            float4 v1 = float4(x1[i]); g1 += dot(fg, v1); u1 += dot(fu, v1);
            float4 v2 = float4(x2[i]); g2 += dot(fg, v2); u2 += dot(fu, v2);
            float4 v3 = float4(x3[i]); g3 += dot(fg, v3); u3 += dot(fu, v3);
            float4 v4 = float4(x4[i]); g4 += dot(fg, v4); u4 += dot(fu, v4);
            float4 v5 = float4(x5[i]); g5 += dot(fg, v5); u5 += dot(fu, v5);
            float4 v6 = float4(x6[i]); g6 += dot(fg, v6); u6 += dot(fu, v6);
            float4 v7 = float4(x7[i]); g7 += dot(fg, v7); u7 += dot(fu, v7);
        }
    } else {
        for (uint i = tid; i < k4; i += 128u) {
            float4 fg = float4(wg4[i]); float4 fu = float4(wu4[i]);
            { float4 v0 = float4(x0[i]); g0 += dot(fg, v0); u0 += dot(fu, v0); }
            if (T > 1u) { float4 v1 = float4(x1[i]); g1 += dot(fg, v1); u1 += dot(fu, v1); }
            if (T > 2u) { float4 v2 = float4(x2[i]); g2 += dot(fg, v2); u2 += dot(fu, v2); }
            if (T > 3u) { float4 v3 = float4(x3[i]); g3 += dot(fg, v3); u3 += dot(fu, v3); }
            if (T > 4u) { float4 v4 = float4(x4[i]); g4 += dot(fg, v4); u4 += dot(fu, v4); }
            if (T > 5u) { float4 v5 = float4(x5[i]); g5 += dot(fg, v5); u5 += dot(fu, v5); }
            if (T > 6u) { float4 v6 = float4(x6[i]); g6 += dot(fg, v6); u6 += dot(fu, v6); }
            if (T > 7u) { float4 v7 = float4(x7[i]); g7 += dot(fg, v7); u7 += dot(fu, v7); }
        }
    }
    g0 = simd_sum(g0); u0 = simd_sum(u0); if (lane == 0u) { sm_g[0][sg_id] = g0; sm_u[0][sg_id] = u0; }
    if (T > 1u) { g1 = simd_sum(g1); u1 = simd_sum(u1); if (lane == 0u) { sm_g[1][sg_id] = g1; sm_u[1][sg_id] = u1; } }
    if (T > 2u) { g2 = simd_sum(g2); u2 = simd_sum(u2); if (lane == 0u) { sm_g[2][sg_id] = g2; sm_u[2][sg_id] = u2; } }
    if (T > 3u) { g3 = simd_sum(g3); u3 = simd_sum(u3); if (lane == 0u) { sm_g[3][sg_id] = g3; sm_u[3][sg_id] = u3; } }
    if (T > 4u) { g4 = simd_sum(g4); u4 = simd_sum(u4); if (lane == 0u) { sm_g[4][sg_id] = g4; sm_u[4][sg_id] = u4; } }
    if (T > 5u) { g5 = simd_sum(g5); u5 = simd_sum(u5); if (lane == 0u) { sm_g[5][sg_id] = g5; sm_u[5][sg_id] = u5; } }
    if (T > 6u) { g6 = simd_sum(g6); u6 = simd_sum(u6); if (lane == 0u) { sm_g[6][sg_id] = g6; sm_u[6][sg_id] = u6; } }
    if (T > 7u) { g7 = simd_sum(g7); u7 = simd_sum(u7); if (lane == 0u) { sm_g[7][sg_id] = g7; sm_u[7][sg_id] = u7; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float g = (sm_g[tid][0] + sm_g[tid][1]) + (sm_g[tid][2] + sm_g[tid][3]);
        float u = (sm_u[tid][0] + sm_u[tid][1]) + (sm_u[tid][2] + sm_u[tid][3]);
        out[long(tid) * long(p.N) + long(n)] = bfloat(q4_silu(g) * u);
    }
}

// Fused Shared Expert Down + Gated Add into moe_out (T = 1..8)
// Grid: ((D + 3) / 4, 1), TG: 128 (4 simdgroups, 1 simdgroup = 1 dim d)
kernel void qwen4_shared_down_add_fp8_kernel(
    device const bfloat* act     [[buffer(0)]],
    device const uchar* W8       [[buffer(1)]],
    device const float* Wsc      [[buffer(2)]],
    device const bfloat* glogit  [[buffer(3)]],
    device bfloat* moe_out       [[buffer(4)]],
    constant Q4HcDownParams& p   [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 s_act[8][128]; // [T<=8, 512 bfloats] = 8 KiB
    uint k4 = p.K >> 2;
    uint T = p.T;
    if (tid < k4) {
        for (uint t = 0u; t < T; ++t) {
            device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act + long(t) * long(p.K));
            s_act[t][tid] = a4[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tgid * 4u + sg_id;
    if (d >= p.N) return;
    device const uchar4* w4 = reinterpret_cast<device const uchar4*>(W8 + long(d) * long(p.K));
    float sc = Wsc[d];

    if (T == 1u) {
        float acc = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            float4 av = float4(s_act[0][i]);
            uchar4 wv = w4[i];
            acc = fma(kQ4E4M3Lut[wv.x], av.x, fma(kQ4E4M3Lut[wv.y], av.y, fma(kQ4E4M3Lut[wv.z], av.z, fma(kQ4E4M3Lut[wv.w], av.w, acc))));
        }
        acc = simd_sum(acc) * sc;
        if (lane == 0u) {
            float g = q4_sigmoid(float(glogit[0]));
            moe_out[d] = bfloat(float(moe_out[d]) + g * acc);
        }
        return;
    }

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    if (T == 6u) {
        for (uint i = lane; i < k4; i += 32u) {
            uchar4 wv = w4[i];
            float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
            a0 += dot(wf, float4(s_act[0][i]));
            a1 += dot(wf, float4(s_act[1][i]));
            a2 += dot(wf, float4(s_act[2][i]));
            a3 += dot(wf, float4(s_act[3][i]));
            a4 += dot(wf, float4(s_act[4][i]));
            a5 += dot(wf, float4(s_act[5][i]));
        }
    } else if (T == 8u) {
        for (uint i = lane; i < k4; i += 32u) {
            uchar4 wv = w4[i];
            float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
            a0 += dot(wf, float4(s_act[0][i]));
            a1 += dot(wf, float4(s_act[1][i]));
            a2 += dot(wf, float4(s_act[2][i]));
            a3 += dot(wf, float4(s_act[3][i]));
            a4 += dot(wf, float4(s_act[4][i]));
            a5 += dot(wf, float4(s_act[5][i]));
            a6 += dot(wf, float4(s_act[6][i]));
            a7 += dot(wf, float4(s_act[7][i]));
        }
    } else {
        for (uint i = lane; i < k4; i += 32u) {
            uchar4 wv = w4[i];
            float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
            a0 += dot(wf, float4(s_act[0][i]));
            if (T > 1u) a1 += dot(wf, float4(s_act[1][i]));
            if (T > 2u) a2 += dot(wf, float4(s_act[2][i]));
            if (T > 3u) a3 += dot(wf, float4(s_act[3][i]));
            if (T > 4u) a4 += dot(wf, float4(s_act[4][i]));
            if (T > 5u) a5 += dot(wf, float4(s_act[5][i]));
            if (T > 6u) a6 += dot(wf, float4(s_act[6][i]));
            if (T > 7u) a7 += dot(wf, float4(s_act[7][i]));
        }
    }
    a0 = simd_sum(a0) * sc; if (lane == 0u) moe_out[0L * long(p.N) + long(d)] = bfloat(float(moe_out[0L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[0])) * a0);
    if (T > 1u) { a1 = simd_sum(a1) * sc; if (lane == 0u) moe_out[1L * long(p.N) + long(d)] = bfloat(float(moe_out[1L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[1])) * a1); }
    if (T > 2u) { a2 = simd_sum(a2) * sc; if (lane == 0u) moe_out[2L * long(p.N) + long(d)] = bfloat(float(moe_out[2L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[2])) * a2); }
    if (T > 3u) { a3 = simd_sum(a3) * sc; if (lane == 0u) moe_out[3L * long(p.N) + long(d)] = bfloat(float(moe_out[3L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[3])) * a3); }
    if (T > 4u) { a4 = simd_sum(a4) * sc; if (lane == 0u) moe_out[4L * long(p.N) + long(d)] = bfloat(float(moe_out[4L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[4])) * a4); }
    if (T > 5u) { a5 = simd_sum(a5) * sc; if (lane == 0u) moe_out[5L * long(p.N) + long(d)] = bfloat(float(moe_out[5L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[5])) * a5); }
    if (T > 6u) { a6 = simd_sum(a6) * sc; if (lane == 0u) moe_out[6L * long(p.N) + long(d)] = bfloat(float(moe_out[6L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[6])) * a6); }
    if (T > 7u) { a7 = simd_sum(a7) * sc; if (lane == 0u) moe_out[7L * long(p.N) + long(d)] = bfloat(float(moe_out[7L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[7])) * a7); }
}

kernel void qwen4_shared_down_add_bf16_kernel(
    device const bfloat* act     [[buffer(0)]],
    device const bfloat* W       [[buffer(1)]],
    device const bfloat* glogit  [[buffer(2)]],
    device bfloat* moe_out       [[buffer(3)]],
    constant Q4HcDownParams& p   [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    threadgroup bfloat4 s_act[8][128];
    uint k4 = p.K >> 2;
    uint T = p.T;
    if (tid < k4) {
        for (uint t = 0u; t < T; ++t) {
            device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act + long(t) * long(p.K));
            s_act[t][tid] = a4[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint d = tgid * 4u + sg_id;
    if (d >= p.N) return;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W + long(d) * long(p.K));

    if (T == 1u) {
        float acc = 0.0f;
        for (uint i = lane; i < k4; i += 32u) {
            acc += dot(float4(s_act[0][i]), float4(w4[i]));
        }
        acc = simd_sum(acc);
        if (lane == 0u) {
            float g = q4_sigmoid(float(glogit[0]));
            moe_out[d] = bfloat(float(moe_out[d]) + g * acc);
        }
        return;
    }

    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    if (T == 6u) {
        for (uint i = lane; i < k4; i += 32u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(s_act[0][i]));
            a1 += dot(wf, float4(s_act[1][i]));
            a2 += dot(wf, float4(s_act[2][i]));
            a3 += dot(wf, float4(s_act[3][i]));
            a4 += dot(wf, float4(s_act[4][i]));
            a5 += dot(wf, float4(s_act[5][i]));
        }
    } else if (T == 8u) {
        for (uint i = lane; i < k4; i += 32u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(s_act[0][i]));
            a1 += dot(wf, float4(s_act[1][i]));
            a2 += dot(wf, float4(s_act[2][i]));
            a3 += dot(wf, float4(s_act[3][i]));
            a4 += dot(wf, float4(s_act[4][i]));
            a5 += dot(wf, float4(s_act[5][i]));
            a6 += dot(wf, float4(s_act[6][i]));
            a7 += dot(wf, float4(s_act[7][i]));
        }
    } else {
        for (uint i = lane; i < k4; i += 32u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(s_act[0][i]));
            if (T > 1u) a1 += dot(wf, float4(s_act[1][i]));
            if (T > 2u) a2 += dot(wf, float4(s_act[2][i]));
            if (T > 3u) a3 += dot(wf, float4(s_act[3][i]));
            if (T > 4u) a4 += dot(wf, float4(s_act[4][i]));
            if (T > 5u) a5 += dot(wf, float4(s_act[5][i]));
            if (T > 6u) a6 += dot(wf, float4(s_act[6][i]));
            if (T > 7u) a7 += dot(wf, float4(s_act[7][i]));
        }
    }
    a0 = simd_sum(a0); if (lane == 0u) moe_out[0L * long(p.N) + long(d)] = bfloat(float(moe_out[0L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[0])) * a0);
    if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) moe_out[1L * long(p.N) + long(d)] = bfloat(float(moe_out[1L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[1])) * a1); }
    if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) moe_out[2L * long(p.N) + long(d)] = bfloat(float(moe_out[2L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[2])) * a2); }
    if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) moe_out[3L * long(p.N) + long(d)] = bfloat(float(moe_out[3L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[3])) * a3); }
    if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) moe_out[4L * long(p.N) + long(d)] = bfloat(float(moe_out[4L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[4])) * a4); }
    if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) moe_out[5L * long(p.N) + long(d)] = bfloat(float(moe_out[5L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[5])) * a5); }
    if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) moe_out[6L * long(p.N) + long(d)] = bfloat(float(moe_out[6L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[6])) * a6); }
    if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) moe_out[7L * long(p.N) + long(d)] = bfloat(float(moe_out[7L * long(p.N) + long(d)]) + q4_sigmoid(float(glogit[7])) * a7); }
}

// High-occupancy T==1 NVFP4 MoE Gate+Up (caches x[2048] in threadgroup memory, 1 row per simdgroup)
// Grid: (K, (inter + 3) / 4), TG: 128
kernel void qwen4_moe_nvfp4_gate_up_t1_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const uchar* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const uchar* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint k = tgid.x;
    int e = topk_ids[k];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row = tgid.y * 4u + sg_id;

    threadgroup bfloat4 s_X[512]; // 2048 bfloats = 4 KiB
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    uint d4 = p.D >> 2;
    for (uint i = tid; i < d4; i += 128u) {
        s_X[i] = x4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row >= p.inter) return;

    long w_stride_row = long(p.D >> 1);
    long sc_stride_row = long(p.D >> 4);
    long base_w = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long base_sc = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint2* wg = reinterpret_cast<device const uint2*>(w_gate + base_w);
    device const uchar* wg_sc = w_gate_sc + base_sc;
    device const uint2* wu = reinterpret_cast<device const uint2*>(w_up + base_w);
    device const uchar* wu_sc = w_up_sc + base_sc;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint num_groups = p.D >> 4;
    for (uint g = lane; g < num_groups; g += 32u) {
        float4 xv0 = float4(s_X[g * 4u + 0u]);
        float4 xv1 = float4(s_X[g * 4u + 1u]);
        float4 xv2 = float4(s_X[g * 4u + 2u]);
        float4 xv3 = float4(s_X[g * 4u + 3u]);
        acc_g = fma(q4_nvfp4_dot16(wg[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wg_sc[g]], acc_g);
        acc_u = fma(q4_nvfp4_dot16(wu[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wu_sc[g]], acc_u);
    }
    acc_g = simd_sum(acc_g) * w_gate_gs[e];
    acc_u = simd_sum(acc_u) * w_up_gs[e];
    if (lane == 0u) {
        act_buf[long(k) * long(p.inter) + long(row)] = bfloat(q4_silu(acc_g) * acc_u);
    }
}

// High-occupancy T==1 NVFP4 MoE Down (caches act_buf[K=8, 512] in threadgroup memory, 1 dim per simdgroup)
// Grid: (1, (D + 3) / 4), TG: 128
kernel void qwen4_moe_nvfp4_down_t1_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const uchar* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    threadgroup bfloat4 s_A[8][128]; // 8 * 512 bfloats = 8 KiB
    uint inter4 = p.inter >> 2;
    device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf);
    for (uint k = 0u; k < p.K; ++k) {
        if (tid < inter4) {
            s_A[k][tid] = a4[k * inter4 + tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    long w_stride_row = long(p.inter >> 1);
    long sc_stride_row = long(p.inter >> 4);
    uint num_groups = p.inter >> 4;

    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        int e = topk_ids[k];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float w_eff = w_down_gs[e] * topk_weights[k];
        long base_w = (long(e) * long(p.D) + long(d)) * w_stride_row;
        long base_sc = (long(e) * long(p.D) + long(d)) * sc_stride_row;
        device const uint2* wd = reinterpret_cast<device const uint2*>(w_down + base_w);
        device const uchar* wd_sc = w_down_sc + base_sc;

        float acc = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            float4 av0 = float4(s_A[k][g * 4u + 0u]);
            float4 av1 = float4(s_A[k][g * 4u + 1u]);
            float4 av2 = float4(s_A[k][g * 4u + 2u]);
            float4 av3 = float4(s_A[k][g * 4u + 3u]);
            acc = fma(q4_nvfp4_dot16(wd[g], av0, av1, av2, av3), kQ4E4M3Lut[wd_sc[g]], acc);
        }
        total = fma(simd_sum(acc), w_eff, total);
    }
    if (lane == 0u) {
        out[d] = bfloat(total);
    }
}

kernel void qwen4_moe_fp8_gate_up_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const float* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const float* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    (void)w_gate_gs;
    (void)w_up_gs;
    uint tk = tgid.x;
    uint t = tk / p.K;
    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;
    int e = topk_ids[tk];
    if (e < 0 || uint(e) >= p.e_count) return;

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    long base_w = (long(e) * long(p.inter) + long(row)) * long(p.D);
    long base_sc = (long(e) * long(inter_blk) + long(row >> 7)) * long(d_blk);
    device const uchar4* wg4 = reinterpret_cast<device const uchar4*>(w_gate + base_w);
    device const uchar4* wu4 = reinterpret_cast<device const uchar4*>(w_up + base_w);
    device const float* wg_sc = w_gate_sc + base_sc;
    device const float* wu_sc = w_up_sc + base_sc;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + long(t) * long(p.D));

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint d4 = p.D >> 2;
    for (uint b = 0u; b < d_blk; ++b) {
        uint c4 = b * 32u + lane;
        if (c4 < d4) {
            float4 xv = float4(x4[c4]);
            acc_g = fma(q4_fp8_dot4(wg4[c4], xv), wg_sc[b], acc_g);
            acc_u = fma(q4_fp8_dot4(wu4[c4], xv), wu_sc[b], acc_u);
        }
    }
    acc_g = simd_sum(acc_g);
    acc_u = simd_sum(acc_u);
    if (lane == 0u) {
        act_buf[long(tk) * long(p.inter) + long(row)] = bfloat(q4_silu(acc_g) * acc_u);
    }
}

kernel void qwen4_moe_fp8_down_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const float* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    (void)w_down_gs;
    uint t = tgid.x;
    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    uint inter4 = p.inter >> 2;

    float total = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        uint tk = t * p.K + k;
        int e = topk_ids[tk];
        if (e < 0 || uint(e) >= p.e_count) continue;
        long base_w = (long(e) * long(p.D) + long(d)) * long(p.inter);
        long base_sc = (long(e) * long(d_blk) + long(d >> 7)) * long(inter_blk);
        device const uchar4* wd4 = reinterpret_cast<device const uchar4*>(w_down + base_w);
        device const float* wd_sc = w_down_sc + base_sc;
        device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk) * long(p.inter));

        float acc = 0.0f;
        for (uint b = 0u; b < inter_blk; ++b) {
            uint c4 = b * 32u + lane;
            if (c4 < inter4) {
                acc = fma(q4_fp8_dot4(wd4[c4], float4(a4[c4])), wd_sc[b], acc);
            }
        }
        total = fma(simd_sum(acc), topk_weights[tk], total);
    }
    if (lane == 0u) {
        out[long(t) * long(p.D) + long(d)] = bfloat(total);
    }
}

kernel void qwen4_moe_fp8_gate_up_grouped_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const uint* expert_off   [[buffer(1)]],
    device const uint* expert_cnt   [[buffer(2)]],
    device const int* sorted_tk     [[buffer(3)]],
    device const uchar* w_gate      [[buffer(4)]],
    device const float* w_gate_sc   [[buffer(5)]],
    device const float* w_gate_gs   [[buffer(6)]],
    device const uchar* w_up        [[buffer(7)]],
    device const float* w_up_sc     [[buffer(8)]],
    device const float* w_up_gs     [[buffer(9)]],
    device bfloat* act_buf          [[buffer(10)]],
    constant Q4MoeNvfp4Params& p    [[buffer(11)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    (void)w_gate_gs;
    (void)w_up_gs;
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    uint d4 = p.D >> 2;
    long base_w = (long(e) * long(p.inter) + long(row)) * long(p.D);
    long base_sc = (long(e) * long(inter_blk) + long(row >> 7)) * long(d_blk);
    device const uchar4* wg4 = reinterpret_cast<device const uchar4*>(w_gate + base_w);
    device const uchar4* wu4 = reinterpret_cast<device const uchar4*>(w_up + base_w);
    device const float* wg_sc = w_gate_sc + base_sc;
    device const float* wu_sc = w_up_sc + base_sc;

    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        uint mc = min(4u, cnt - m0);
        uint tk0 = uint(sorted_tk[off + m0 + 0u]);
        uint tk1 = (mc > 1u) ? uint(sorted_tk[off + m0 + 1u]) : tk0;
        uint tk2 = (mc > 2u) ? uint(sorted_tk[off + m0 + 2u]) : tk0;
        uint tk3 = (mc > 3u) ? uint(sorted_tk[off + m0 + 3u]) : tk0;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (uint b = 0u; b < d_blk; ++b) {
            uint c4 = b * 32u + lane;
            if (c4 < d4) {
                uchar4 wg = wg4[c4];
                float4 fg = float4(kQ4E4M3Lut[wg.x], kQ4E4M3Lut[wg.y], kQ4E4M3Lut[wg.z], kQ4E4M3Lut[wg.w]) * wg_sc[b];
                uchar4 wu = wu4[c4];
                float4 fu = float4(kQ4E4M3Lut[wu.x], kQ4E4M3Lut[wu.y], kQ4E4M3Lut[wu.z], kQ4E4M3Lut[wu.w]) * wu_sc[b];
                float4 xv0 = float4(x0[c4]);
                g0 += dot(fg, xv0);
                u0 += dot(fu, xv0);
                if (mc > 1u) { float4 xv1 = float4(x1[c4]); g1 += dot(fg, xv1); u1 += dot(fu, xv1); }
                if (mc > 2u) { float4 xv2 = float4(x2[c4]); g2 += dot(fg, xv2); u2 += dot(fu, xv2); }
                if (mc > 3u) { float4 xv3 = float4(x3[c4]); g3 += dot(fg, xv3); u3 += dot(fu, xv3); }
            }
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0);
        if (lane == 0u) act_buf[long(tk0) * long(p.inter) + long(row)] = bfloat(q4_silu(g0) * u0);
        if (mc > 1u) {
            g1 = simd_sum(g1); u1 = simd_sum(u1);
            if (lane == 0u) act_buf[long(tk1) * long(p.inter) + long(row)] = bfloat(q4_silu(g1) * u1);
        }
        if (mc > 2u) {
            g2 = simd_sum(g2); u2 = simd_sum(u2);
            if (lane == 0u) act_buf[long(tk2) * long(p.inter) + long(row)] = bfloat(q4_silu(g2) * u2);
        }
        if (mc > 3u) {
            g3 = simd_sum(g3); u3 = simd_sum(u3);
            if (lane == 0u) act_buf[long(tk3) * long(p.inter) + long(row)] = bfloat(q4_silu(g3) * u3);
        }
    }
}

kernel void qwen4_moe_fp8_down_grouped_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* expert_off     [[buffer(1)]],
    device const uint* expert_cnt     [[buffer(2)]],
    device const int* sorted_tk       [[buffer(3)]],
    device const float* topk_weights  [[buffer(4)]],
    device const uchar* w_down        [[buffer(5)]],
    device const float* w_down_sc     [[buffer(6)]],
    device const float* w_down_gs     [[buffer(7)]],
    device bfloat* down_tmp           [[buffer(8)]],
    constant Q4MoeNvfp4Params& p      [[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    (void)w_down_gs;
    uint e = tgid.x;
    if (e >= p.e_count) return;
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint d = tgid.y * 4u + sg_id;
    if (d >= p.D) return;

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    uint inter4 = p.inter >> 2;
    long base_w = (long(e) * long(p.D) + long(d)) * long(p.inter);
    long base_sc = (long(e) * long(d_blk) + long(d >> 7)) * long(inter_blk);
    device const uchar4* wd4 = reinterpret_cast<device const uchar4*>(w_down + base_w);
    device const float* wd_sc = w_down_sc + base_sc;

    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        uint mc = min(4u, cnt - m0);
        uint tk0 = uint(sorted_tk[off + m0 + 0u]);
        uint tk1 = (mc > 1u) ? uint(sorted_tk[off + m0 + 1u]) : tk0;
        uint tk2 = (mc > 2u) ? uint(sorted_tk[off + m0 + 2u]) : tk0;
        uint tk3 = (mc > 3u) ? uint(sorted_tk[off + m0 + 3u]) : tk0;
        device const bfloat4* a0 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk0) * long(p.inter));
        device const bfloat4* a1 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk1) * long(p.inter));
        device const bfloat4* a2 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk2) * long(p.inter));
        device const bfloat4* a3 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk3) * long(p.inter));

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        for (uint b = 0u; b < inter_blk; ++b) {
            uint c4 = b * 32u + lane;
            if (c4 < inter4) {
                uchar4 wd = wd4[c4];
                float4 fd = float4(kQ4E4M3Lut[wd.x], kQ4E4M3Lut[wd.y], kQ4E4M3Lut[wd.z], kQ4E4M3Lut[wd.w]) * wd_sc[b];
                r0 += dot(fd, float4(a0[c4]));
                if (mc > 1u) r1 += dot(fd, float4(a1[c4]));
                if (mc > 2u) r2 += dot(fd, float4(a2[c4]));
                if (mc > 3u) r3 += dot(fd, float4(a3[c4]));
            }
        }
        r0 = simd_sum(r0) * topk_weights[tk0];
        if (lane == 0u) down_tmp[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
        if (mc > 1u) {
            r1 = simd_sum(r1) * topk_weights[tk1];
            if (lane == 0u) down_tmp[long(tk1) * long(p.D) + long(d)] = bfloat(r1);
        }
        if (mc > 2u) {
            r2 = simd_sum(r2) * topk_weights[tk2];
            if (lane == 0u) down_tmp[long(tk2) * long(p.D) + long(d)] = bfloat(r2);
        }
        if (mc > 3u) {
            r3 = simd_sum(r3) * topk_weights[tk3];
            if (lane == 0u) down_tmp[long(tk3) * long(p.D) + long(d)] = bfloat(r3);
        }
    }
}

kernel void qwen4_moe_fp8_gate_up_dedup_kernel(
    device const bfloat* x            [[buffer(0)]],
    device const uint* active_experts [[buffer(1)]],
    device const uint* expert_off     [[buffer(2)]],
    device const uint* expert_cnt     [[buffer(3)]],
    device const int* sorted_tk       [[buffer(4)]],
    device const uchar* w_gate        [[buffer(5)]],
    device const float* w_gate_sc     [[buffer(6)]],
    device const float* w_gate_gs     [[buffer(7)]],
    device const uchar* w_up          [[buffer(8)]],
    device const float* w_up_sc       [[buffer(9)]],
    device const float* w_up_gs       [[buffer(10)]],
    device bfloat* act_buf            [[buffer(11)]],
    constant Q4MoeNvfp4Params& p      [[buffer(12)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    (void)w_gate_gs;
    (void)w_up_gs;
    uint e = active_experts[tgid.x];
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    uint d16 = p.D >> 4;
    long base_w = (long(e) * long(p.inter) + long(row)) * long(p.D);
    long base_sc = (long(e) * long(inter_blk) + long(row >> 7)) * long(d_blk);
    device const uint4* wg16 = reinterpret_cast<device const uint4*>(w_gate + base_w);
    device const uint4* wu16 = reinterpret_cast<device const uint4*>(w_up + base_w);
    device const float* wg_sc = w_gate_sc + base_sc;
    device const float* wu_sc = w_up_sc + base_sc;

    if (cnt == 1u) {
        uint tk0 = uint(sorted_tk[off]);
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        float g0 = 0.0f, u0 = 0.0f;
        for (uint i = lane; i < d16; i += 32u) {
            uint blk = i >> 3;
            uint i4 = i << 2;
            float4 xv0 = float4(x0[i4 + 0u]), xv1 = float4(x0[i4 + 1u]),
                   xv2 = float4(x0[i4 + 2u]), xv3 = float4(x0[i4 + 3u]);
            g0 = fma(q4_fp8_dot16(wg16[i], xv0, xv1, xv2, xv3), wg_sc[blk], g0);
            u0 = fma(q4_fp8_dot16(wu16[i], xv0, xv1, xv2, xv3), wu_sc[blk], u0);
        }
        g0 = simd_sum(g0);
        u0 = simd_sum(u0);
        if (lane == 0u) {
            act_buf[long(tk0) * long(p.inter) + long(row)] = bfloat(q4_silu(g0) * u0);
        }
        return;
    }

    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        uint mc = min(4u, cnt - m0);
        uint tk0 = uint(sorted_tk[off + m0 + 0u]);
        uint tk1 = (mc > 1u) ? uint(sorted_tk[off + m0 + 1u]) : tk0;
        uint tk2 = (mc > 2u) ? uint(sorted_tk[off + m0 + 2u]) : tk0;
        uint tk3 = (mc > 3u) ? uint(sorted_tk[off + m0 + 3u]) : tk0;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
        for (uint i = lane; i < d16; i += 32u) {
            uint blk = i >> 3;
            uint i4 = i << 2;
            uint4 wg = wg16[i];
            float sg = wg_sc[blk];
            float4 fg0 = q4_fp8_lut4(as_type<uchar4>(wg.x), sg);
            float4 fg1 = q4_fp8_lut4(as_type<uchar4>(wg.y), sg);
            float4 fg2 = q4_fp8_lut4(as_type<uchar4>(wg.z), sg);
            float4 fg3 = q4_fp8_lut4(as_type<uchar4>(wg.w), sg);
            g0 += dot(fg0, float4(x0[i4 + 0u])) + dot(fg1, float4(x0[i4 + 1u])) + dot(fg2, float4(x0[i4 + 2u])) + dot(fg3, float4(x0[i4 + 3u]));
            if (mc > 1u) g1 += dot(fg0, float4(x1[i4 + 0u])) + dot(fg1, float4(x1[i4 + 1u])) + dot(fg2, float4(x1[i4 + 2u])) + dot(fg3, float4(x1[i4 + 3u]));
            if (mc > 2u) g2 += dot(fg0, float4(x2[i4 + 0u])) + dot(fg1, float4(x2[i4 + 1u])) + dot(fg2, float4(x2[i4 + 2u])) + dot(fg3, float4(x2[i4 + 3u]));
            if (mc > 3u) g3 += dot(fg0, float4(x3[i4 + 0u])) + dot(fg1, float4(x3[i4 + 1u])) + dot(fg2, float4(x3[i4 + 2u])) + dot(fg3, float4(x3[i4 + 3u]));

            uint4 wu = wu16[i];
            float su = wu_sc[blk];
            float4 fu0 = q4_fp8_lut4(as_type<uchar4>(wu.x), su);
            float4 fu1 = q4_fp8_lut4(as_type<uchar4>(wu.y), su);
            float4 fu2 = q4_fp8_lut4(as_type<uchar4>(wu.z), su);
            float4 fu3 = q4_fp8_lut4(as_type<uchar4>(wu.w), su);
            u0 += dot(fu0, float4(x0[i4 + 0u])) + dot(fu1, float4(x0[i4 + 1u])) + dot(fu2, float4(x0[i4 + 2u])) + dot(fu3, float4(x0[i4 + 3u]));
            if (mc > 1u) u1 += dot(fu0, float4(x1[i4 + 0u])) + dot(fu1, float4(x1[i4 + 1u])) + dot(fu2, float4(x1[i4 + 2u])) + dot(fu3, float4(x1[i4 + 3u]));
            if (mc > 2u) u2 += dot(fu0, float4(x2[i4 + 0u])) + dot(fu1, float4(x2[i4 + 1u])) + dot(fu2, float4(x2[i4 + 2u])) + dot(fu3, float4(x2[i4 + 3u]));
            if (mc > 3u) u3 += dot(fu0, float4(x3[i4 + 0u])) + dot(fu1, float4(x3[i4 + 1u])) + dot(fu2, float4(x3[i4 + 2u])) + dot(fu3, float4(x3[i4 + 3u]));
        }
        g0 = simd_sum(g0); u0 = simd_sum(u0);
        if (lane == 0u) act_buf[long(tk0) * long(p.inter) + long(row)] = bfloat(q4_silu(g0) * u0);
        if (mc > 1u) {
            g1 = simd_sum(g1); u1 = simd_sum(u1);
            if (lane == 0u) act_buf[long(tk1) * long(p.inter) + long(row)] = bfloat(q4_silu(g1) * u1);
        }
        if (mc > 2u) {
            g2 = simd_sum(g2); u2 = simd_sum(u2);
            if (lane == 0u) act_buf[long(tk2) * long(p.inter) + long(row)] = bfloat(q4_silu(g2) * u2);
        }
        if (mc > 3u) {
            g3 = simd_sum(g3); u3 = simd_sum(u3);
            if (lane == 0u) act_buf[long(tk3) * long(p.inter) + long(row)] = bfloat(q4_silu(g3) * u3);
        }
    }
}

kernel void qwen4_moe_fp8_down_dedup_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* active_experts [[buffer(1)]],
    device const uint* expert_off     [[buffer(2)]],
    device const uint* expert_cnt     [[buffer(3)]],
    device const int* sorted_tk       [[buffer(4)]],
    device const float* topk_weights  [[buffer(5)]],
    device const uchar* w_down        [[buffer(6)]],
    device const float* w_down_sc     [[buffer(7)]],
    device const float* w_down_gs     [[buffer(8)]],
    device bfloat* down_tmp           [[buffer(9)]],
    constant Q4MoeNvfp4Params& p      [[buffer(10)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    (void)w_down_gs;
    uint e = active_experts[tgid.x];
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];
    uint d_base = tgid.y * 16u + sg_id * 4u;

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    uint inter4 = p.inter >> 2;
    uint inter16 = p.inter >> 4;
    threadgroup bfloat4 s_A[4][128];

    if (cnt == 1u) {
        uint tk0 = uint(sorted_tk[off]);
        float w_eff = topk_weights[tk0];
        if (inter4 <= 128u) {
            device const bfloat4* a0 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk0) * long(p.inter));
            if (tid < inter4) s_A[0][tid] = a0[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (d_base >= p.D) return;
            long base_sc = (long(e) * long(d_blk) + long(d_base >> 7)) * long(inter_blk);
            device const float* wd_sc = w_down_sc + base_sc;
            for (uint r = 0u; r < 4u; ++r) {
                uint d = d_base + r;
                if (d >= p.D) break;
                long base_w = (long(e) * long(p.D) + long(d)) * long(p.inter);
                device const uint4* wd16 = reinterpret_cast<device const uint4*>(w_down + base_w);
                float acc0 = 0.0f;
                for (uint i = lane; i < inter16; i += 32u) {
                    uint blk = i >> 3;
                    uint i4 = i << 2;
                    acc0 = fma(q4_fp8_dot16(wd16[i], float4(s_A[0][i4 + 0u]), float4(s_A[0][i4 + 1u]),
                                            float4(s_A[0][i4 + 2u]), float4(s_A[0][i4 + 3u])),
                               wd_sc[blk], acc0);
                }
                acc0 = simd_sum(acc0) * w_eff;
                if (lane == 0u) down_tmp[long(tk0) * long(p.D) + long(d)] = bfloat(acc0);
            }
            return;
        }
        if (d_base >= p.D) return;
        device const bfloat4* a0 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk0) * long(p.inter));
        long base_sc = (long(e) * long(d_blk) + long(d_base >> 7)) * long(inter_blk);
        device const float* wd_sc = w_down_sc + base_sc;
        for (uint r = 0u; r < 4u; ++r) {
            uint d = d_base + r;
            if (d >= p.D) break;
            long base_w = (long(e) * long(p.D) + long(d)) * long(p.inter);
            device const uint4* wd16 = reinterpret_cast<device const uint4*>(w_down + base_w);
            float acc0 = 0.0f;
            for (uint i = lane; i < inter16; i += 32u) {
                uint blk = i >> 3;
                uint i4 = i << 2;
                acc0 = fma(q4_fp8_dot16(wd16[i], float4(a0[i4 + 0u]), float4(a0[i4 + 1u]),
                                        float4(a0[i4 + 2u]), float4(a0[i4 + 3u])),
                           wd_sc[blk], acc0);
            }
            acc0 = simd_sum(acc0) * w_eff;
            if (lane == 0u) down_tmp[long(tk0) * long(p.D) + long(d)] = bfloat(acc0);
        }
        return;
    }

    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        uint mc = min(4u, cnt - m0);
        uint tk0 = uint(sorted_tk[off + m0 + 0u]);
        uint tk1 = (mc > 1u) ? uint(sorted_tk[off + m0 + 1u]) : tk0;
        uint tk2 = (mc > 2u) ? uint(sorted_tk[off + m0 + 2u]) : tk0;
        uint tk3 = (mc > 3u) ? uint(sorted_tk[off + m0 + 3u]) : tk0;
        device const bfloat4* a0 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk0) * long(p.inter));
        device const bfloat4* a1 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk1) * long(p.inter));
        device const bfloat4* a2 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk2) * long(p.inter));
        device const bfloat4* a3 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk3) * long(p.inter));

        if (inter4 <= 128u) {
            if (tid < inter4) {
                s_A[0][tid] = a0[tid];
                if (mc > 1u) s_A[1][tid] = a1[tid];
                if (mc > 2u) s_A[2][tid] = a2[tid];
                if (mc > 3u) s_A[3][tid] = a3[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (d_base < p.D) {
            long base_sc = (long(e) * long(d_blk) + long(d_base >> 7)) * long(inter_blk);
            device const float* wd_sc = w_down_sc + base_sc;
            for (uint r = 0u; r < 4u; ++r) {
                uint d = d_base + r;
                if (d >= p.D) break;
                long base_w = (long(e) * long(p.D) + long(d)) * long(p.inter);
                device const uint4* wd16 = reinterpret_cast<device const uint4*>(w_down + base_w);
                float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                for (uint i = lane; i < inter16; i += 32u) {
                    uint blk = i >> 3;
                    uint i4 = i << 2;
                    uint4 wd = wd16[i];
                    float sd = wd_sc[blk];
                    float4 fd0 = q4_fp8_lut4(as_type<uchar4>(wd.x), sd);
                    float4 fd1 = q4_fp8_lut4(as_type<uchar4>(wd.y), sd);
                    float4 fd2 = q4_fp8_lut4(as_type<uchar4>(wd.z), sd);
                    float4 fd3 = q4_fp8_lut4(as_type<uchar4>(wd.w), sd);
                    if (inter4 <= 128u) {
                        r0 += dot(fd0, float4(s_A[0][i4 + 0u])) + dot(fd1, float4(s_A[0][i4 + 1u])) + dot(fd2, float4(s_A[0][i4 + 2u])) + dot(fd3, float4(s_A[0][i4 + 3u]));
                        if (mc > 1u) r1 += dot(fd0, float4(s_A[1][i4 + 0u])) + dot(fd1, float4(s_A[1][i4 + 1u])) + dot(fd2, float4(s_A[1][i4 + 2u])) + dot(fd3, float4(s_A[1][i4 + 3u]));
                        if (mc > 2u) r2 += dot(fd0, float4(s_A[2][i4 + 0u])) + dot(fd1, float4(s_A[2][i4 + 1u])) + dot(fd2, float4(s_A[2][i4 + 2u])) + dot(fd3, float4(s_A[2][i4 + 3u]));
                        if (mc > 3u) r3 += dot(fd0, float4(s_A[3][i4 + 0u])) + dot(fd1, float4(s_A[3][i4 + 1u])) + dot(fd2, float4(s_A[3][i4 + 2u])) + dot(fd3, float4(s_A[3][i4 + 3u]));
                    } else {
                        r0 += dot(fd0, float4(a0[i4 + 0u])) + dot(fd1, float4(a0[i4 + 1u])) + dot(fd2, float4(a0[i4 + 2u])) + dot(fd3, float4(a0[i4 + 3u]));
                        if (mc > 1u) r1 += dot(fd0, float4(a1[i4 + 0u])) + dot(fd1, float4(a1[i4 + 1u])) + dot(fd2, float4(a1[i4 + 2u])) + dot(fd3, float4(a1[i4 + 3u]));
                        if (mc > 2u) r2 += dot(fd0, float4(a2[i4 + 0u])) + dot(fd1, float4(a2[i4 + 1u])) + dot(fd2, float4(a2[i4 + 2u])) + dot(fd3, float4(a2[i4 + 3u]));
                        if (mc > 3u) r3 += dot(fd0, float4(a3[i4 + 0u])) + dot(fd1, float4(a3[i4 + 1u])) + dot(fd2, float4(a3[i4 + 2u])) + dot(fd3, float4(a3[i4 + 3u]));
                    }
                }
                r0 = simd_sum(r0) * topk_weights[tk0];
                if (lane == 0u) down_tmp[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
                if (mc > 1u) {
                    r1 = simd_sum(r1) * topk_weights[tk1];
                    if (lane == 0u) down_tmp[long(tk1) * long(p.D) + long(d)] = bfloat(r1);
                }
                if (mc > 2u) {
                    r2 = simd_sum(r2) * topk_weights[tk2];
                    if (lane == 0u) down_tmp[long(tk2) * long(p.D) + long(d)] = bfloat(r2);
                }
                if (mc > 3u) {
                    r3 = simd_sum(r3) * topk_weights[tk3];
                    if (lane == 0u) down_tmp[long(tk3) * long(p.D) + long(d)] = bfloat(r3);
                }
            }
        }
        if (inter4 <= 128u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void qwen4_moe_fp8_gate_up_t1_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const float* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const float* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    (void)w_gate_gs;
    (void)w_up_gs;
    (void)tid;
    uint k = tgid.x;
    int e = topk_ids[k];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row0 = tgid.y * 8u + sg_id * 2u;
    if (row0 >= p.inter) return;
    uint row1 = row0 + 1u;
    bool has1 = (row1 < p.inter);

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    long base_w0 = (long(e) * long(p.inter) + long(row0)) * long(p.D);
    long base_w1 = has1 ? (base_w0 + long(p.D)) : base_w0;
    long base_sc = (long(e) * long(inter_blk) + long(row0 >> 7)) * long(d_blk);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    device const uchar4* wg0 = reinterpret_cast<device const uchar4*>(w_gate + base_w0);
    device const uchar4* wu0 = reinterpret_cast<device const uchar4*>(w_up + base_w0);
    device const uchar4* wg1 = reinterpret_cast<device const uchar4*>(w_gate + base_w1);
    device const uchar4* wu1 = reinterpret_cast<device const uchar4*>(w_up + base_w1);
    device const float* wg_sc = w_gate_sc + base_sc;
    device const float* wu_sc = w_up_sc + base_sc;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    uint d4 = p.D >> 2;
    for (uint i = lane; i < d4; i += 32u) {
        uint blk = i >> 5;
        float4 xv = float4(x4[i]);
        float sg = wg_sc[blk];
        float su = wu_sc[blk];
        g0 = fma(q4_fp8_dot4(wg0[i], xv), sg, g0);
        u0 = fma(q4_fp8_dot4(wu0[i], xv), su, u0);
        if (has1) {
            g1 = fma(q4_fp8_dot4(wg1[i], xv), sg, g1);
            u1 = fma(q4_fp8_dot4(wu1[i], xv), su, u1);
        }
    }
    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    if (has1) {
        g1 = simd_sum(g1);
        u1 = simd_sum(u1);
    }
    if (lane == 0u) {
        long out_base = long(k) * long(p.inter);
        act_buf[out_base + long(row0)] = bfloat(q4_silu(g0) * u0);
        if (has1) act_buf[out_base + long(row1)] = bfloat(q4_silu(g1) * u1);
    }
}

kernel void qwen4_moe_fp8_down_t1_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const float* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    (void)w_down_gs;
    (void)tid;
    uint d0 = tgid.y * 8u + sg_id * 2u;
    if (d0 >= p.D) return;
    uint d1 = d0 + 1u;
    bool has1 = (d1 < p.D);

    uint d_blk = (p.D + 127u) >> 7;
    uint inter_blk = (p.inter + 127u) >> 7;
    uint inter4 = p.inter >> 2;
    device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf);

    float tot0 = 0.0f;
    float tot1 = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        int e = topk_ids[k];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float w_eff = topk_weights[k];
        long base_sc = (long(e) * long(d_blk) + long(d0 >> 7)) * long(inter_blk);
        device const float* wd_sc = w_down_sc + base_sc;
        long base_w0 = (long(e) * long(p.D) + long(d0)) * long(p.inter);
        device const uchar4* wd0 = reinterpret_cast<device const uchar4*>(w_down + base_w0);
        device const uchar4* wd1 = has1 ? reinterpret_cast<device const uchar4*>(w_down + base_w0 + long(p.inter)) : wd0;
        device const bfloat4* ak = a4 + long(k) * long(inter4);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint i = lane; i < inter4; i += 32u) {
            uint blk = i >> 5;
            float4 av = float4(ak[i]);
            float sc = wd_sc[blk];
            acc0 = fma(q4_fp8_dot4(wd0[i], av), sc, acc0);
            if (has1) acc1 = fma(q4_fp8_dot4(wd1[i], av), sc, acc1);
        }
        tot0 = fma(simd_sum(acc0), w_eff, tot0);
        if (has1) tot1 = fma(simd_sum(acc1), w_eff, tot1);
    }
    if (lane == 0u) {
        out[d0] = bfloat(tot0);
        if (has1) out[d1] = bfloat(tot1);
    }
}

// High-occupancy T==1 Q3_G32_SYM_FP8 MoE Gate+Up+SiLU (caches x[D<=2048] in 4 KiB shared memory).
// Grid: (K, (inter + 3) / 4), TG: 128 (4 simdgroups, 1 row/sg)
kernel void qwen4_moe_q3_gate_up_t1_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const int* topk_ids      [[buffer(1)]],
    device const uchar* w_gate      [[buffer(2)]],
    device const uchar* w_gate_sc   [[buffer(3)]],
    device const float* w_gate_gs   [[buffer(4)]],
    device const uchar* w_up        [[buffer(5)]],
    device const uchar* w_up_sc     [[buffer(6)]],
    device const float* w_up_gs     [[buffer(7)]],
    device bfloat* act_buf          [[buffer(8)]],
    constant Q4MoeNvfp4Params& p    [[buffer(9)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint k = tgid.x;
    int e = topk_ids[k];
    if (e < 0 || uint(e) >= p.e_count) return;
    uint row = tgid.y * 4u + sg_id;

    threadgroup bfloat4 s_X[512]; // 2048 bfloats = 4 KiB
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);
    uint d4 = p.D >> 2;
    for (uint i = tid; i < d4; i += 128u) {
        s_X[i] = x4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row >= p.inter) return;

    long w_stride_row = long((p.D >> 3) * 3u);
    long sc_stride_row = long(p.D >> 5);
    long base_w = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long base_sc = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint* wg3 = reinterpret_cast<device const uint*>(w_gate + base_w);
    device const uchar* wg_sc = w_gate_sc + base_sc;
    device const uint* wu3 = reinterpret_cast<device const uint*>(w_up + base_w);
    device const uchar* wu_sc = w_up_sc + base_sc;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint num_groups = p.D >> 5;
    for (uint g = lane; g < num_groups; g += 32u) {
        float sg = kQ4E4M3Lut[wg_sc[g]];
        float su = kQ4E4M3Lut[wu_sc[g]];
        uint g3 = g * 3u;
        uint gw0 = wg3[g3 + 0u], gw1 = wg3[g3 + 1u], gw2 = wg3[g3 + 2u];
        uint uw0 = wu3[g3 + 0u], uw1 = wu3[g3 + 1u], uw2 = wu3[g3 + 2u];
        uint g8 = g * 8u;
        float4 xv0 = float4(s_X[g8 + 0u]);
        float4 xv1 = float4(s_X[g8 + 1u]);
        float4 xv2 = float4(s_X[g8 + 2u]);
        float4 xv3 = float4(s_X[g8 + 3u]);
        float4 xv4 = float4(s_X[g8 + 4u]);
        float4 xv5 = float4(s_X[g8 + 5u]);
        float4 xv6 = float4(s_X[g8 + 6u]);
        float4 xv7 = float4(s_X[g8 + 7u]);
        float lg = q4_q3_dot16(gw0, gw1 & 0xFFFFu, xv0, xv1, xv2, xv3)
                 + q4_q3_dot16((gw1 >> 16) | (gw2 << 16), gw2 >> 16, xv4, xv5, xv6, xv7);
        float lu = q4_q3_dot16(uw0, uw1 & 0xFFFFu, xv0, xv1, xv2, xv3)
                 + q4_q3_dot16((uw1 >> 16) | (uw2 << 16), uw2 >> 16, xv4, xv5, xv6, xv7);
        acc_g = fma(lg, sg, acc_g);
        acc_u = fma(lu, su, acc_u);
    }
    acc_g = simd_sum(acc_g) * w_gate_gs[e];
    acc_u = simd_sum(acc_u) * w_up_gs[e];
    if (lane == 0u) {
        act_buf[long(k) * long(p.inter) + long(row)] = bfloat(q4_silu(acc_g) * acc_u);
    }
}

// High-occupancy T==1 Q3_G32_SYM_FP8 MoE Down (caches act_buf[K<=8, 512] in 8 KiB shared memory,
// 16 dims/TG = 4 dims/sg, 32 active half-group lanes).
// Grid: (1, (D + 15) / 16), TG: 128
kernel void qwen4_moe_q3_down_t1_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const int* topk_ids        [[buffer(1)]],
    device const float* topk_weights  [[buffer(2)]],
    device const uchar* w_down        [[buffer(3)]],
    device const uchar* w_down_sc     [[buffer(4)]],
    device const float* w_down_gs     [[buffer(5)]],
    device bfloat* out                [[buffer(6)]],
    constant Q4MoeNvfp4Params& p      [[buffer(7)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint d_base = tgid.y * 16u + sg_id * 4u;

    threadgroup bfloat4 s_A[8][128]; // 8 * 512 bfloats = 8 KiB
    device const bfloat4* a4 = reinterpret_cast<device const bfloat4*>(act_buf);
    for (uint k = 0u; k < p.K; ++k) {
        s_A[k][tid] = a4[k * 128u + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d_base >= p.D) return;

    long w_stride_row = long((p.inter >> 3) * 3u);
    long sc_stride_row = long(p.inter >> 5);
    uint h3 = lane * 3u;
    uint g = lane >> 1;
    uint l4 = lane * 4u;

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0u; k < p.K; ++k) {
        int e = topk_ids[k];
        if (e < 0 || uint(e) >= p.e_count) continue;
        float w_eff = w_down_gs[e] * topk_weights[k];
        float4 av0 = float4(s_A[k][l4 + 0u]);
        float4 av1 = float4(s_A[k][l4 + 1u]);
        float4 av2 = float4(s_A[k][l4 + 2u]);
        float4 av3 = float4(s_A[k][l4 + 3u]);
        for (uint r = 0u; r < 4u; ++r) {
            uint d = d_base + r;
            if (d >= p.D) break;
            long base_w = (long(e) * long(p.D) + long(d)) * w_stride_row;
            long base_sc = (long(e) * long(p.D) + long(d)) * sc_stride_row;
            device const ushort* wd16 = reinterpret_cast<device const ushort*>(w_down + base_w);
            uint lo = uint(wd16[h3 + 0u]) | (uint(wd16[h3 + 1u]) << 16);
            uint hi = uint(wd16[h3 + 2u]);
            float sd = kQ4E4M3Lut[w_down_sc[base_sc + long(g)]];
            float ld = q4_q3_dot16(lo, hi, av0, av1, av2, av3);
            total[r] = fma(simd_sum(ld * sd), w_eff, total[r]);
        }
    }
    if (lane == 0u) {
        for (uint r = 0u; r < 4u; ++r) {
            uint d = d_base + r;
            if (d < p.D) out[d] = bfloat(total[r]);
        }
    }
}

// ---------------------------------------------------------------------------
// 10. Verify-Snapshot Stateful Kernels & DFlash2 Helpers
// ---------------------------------------------------------------------------
kernel void qwen4_dilated_conv1d_silu_add_snaps_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const bfloat* residual   [[buffer(1)]],
    device const bfloat* conv_w     [[buffer(2)]],
    device bfloat* conv_state       [[buffer(3)]],
    device bfloat* out              [[buffer(4)]],
    device bfloat* state_snaps      [[buffer(5)]], // [T, state_len, C]
    constant Q4DilatedConvParams& p [[buffer(6)]],
    uint c                          [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    uint state_len = (p.K - 1u) * p.dilation;
    float w0 = float(conv_w[long(c) * long(p.K) + 0L]);
    float w1 = float(conv_w[long(c) * long(p.K) + 1L]);
    float w2 = float(conv_w[long(c) * long(p.K) + 2L]);
    float w3 = float(conv_w[long(c) * long(p.K) + 3L]);

    float hist[12];
    for (uint i = 0u; i < state_len; ++i) {
        hist[i] = float(conv_state[long(i) * long(p.C) + long(c)]);
    }
    long snap_stride = long(state_len) * long(p.C);
    for (uint t = 0u; t < p.T; ++t) {
        long off = long(t) * long(p.C) + long(c);
        float cur = float(x[off]);
        float acc = w0 * hist[0] + w1 * hist[p.dilation] + w2 * hist[2u * p.dilation] + w3 * cur;
        float res = float(residual[off]);
        out[off] = bfloat(res + q4_silu(acc));
        for (uint i = 0u; i < state_len - 1u; ++i) hist[i] = hist[i + 1u];
        hist[state_len - 1u] = cur;
        for (uint i = 0u; i < state_len; ++i) {
            state_snaps[long(t) * snap_stride + long(i) * long(p.C) + long(c)] = bfloat(hist[i]);
        }
    }
    for (uint i = 0u; i < state_len; ++i) {
        conv_state[long(i) * long(p.C) + long(c)] = bfloat(hist[i]);
    }
}

kernel void qwen4_causal_conv1d_silu_snaps_kernel(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* conv_w    [[buffer(1)]],
    device bfloat* conv_state      [[buffer(2)]],
    device bfloat* out             [[buffer(3)]],
    device bfloat* state_snaps     [[buffer(4)]], // [T, 3, C]
    constant Q4CausalConvParams& p [[buffer(5)]],
    uint c                         [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    float w0 = float(conv_w[long(c) * long(p.K) + 0L]);
    float w1 = float(conv_w[long(c) * long(p.K) + 1L]);
    float w2 = float(conv_w[long(c) * long(p.K) + 2L]);
    float w3 = float(conv_w[long(c) * long(p.K) + 3L]);
    float s0 = float(conv_state[0L * long(p.C) + long(c)]);
    float s1 = float(conv_state[1L * long(p.C) + long(c)]);
    float s2 = float(conv_state[2L * long(p.C) + long(c)]);
    long snap_stride = 3L * long(p.C);
    for (uint t = 0u; t < p.T; ++t) {
        long off = long(t) * long(p.C) + long(c);
        float cur = float(x[off]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[off] = bfloat(q4_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        state_snaps[long(t) * snap_stride + 0L * long(p.C) + long(c)] = bfloat(s0);
        state_snaps[long(t) * snap_stride + 1L * long(p.C) + long(c)] = bfloat(s1);
        state_snaps[long(t) * snap_stride + 2L * long(p.C) + long(c)] = bfloat(s2);
    }
    conv_state[0L * long(p.C) + long(c)] = bfloat(s0);
    conv_state[1L * long(p.C) + long(c)] = bfloat(s1);
    conv_state[2L * long(p.C) + long(c)] = bfloat(s2);
}

kernel void qwen4_gated_delta_rule_snaps_kernel(
    device const bfloat* qkv_conv  [[buffer(0)]],
    device const bfloat* a_in      [[buffer(1)]],
    device const bfloat* b_in      [[buffer(2)]],
    device const bfloat* A_log     [[buffer(3)]],
    device const bfloat* dt_bias   [[buffer(4)]],
    device float* state            [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    device float* state_snaps      [[buffer(7)]], // [T, num_v_heads, 128, 128]
    constant Q4DeltaRuleParams& p  [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]])
{
    uint hv = tgid.x;
    uint col_blk = tgid.y;
    uint hk = hv / (p.num_v_heads / p.num_k_heads);
    uint sub = tid >> 5;
    uint col_local = tid & 31u;
    uint j = col_blk * 32u + col_local;
    uint i_base = sub * 32u;

    uint key_dim = p.num_k_heads * p.head_dim;
    uint val_dim = p.num_v_heads * p.head_dim;
    uint qkv_stride = key_dim * 2u + val_dim;

    long head_elems = long(p.head_dim) * long(p.head_dim);
    long ssm_elems = long(p.num_v_heads) * head_elems;
    device float* S_head = state + long(hv) * head_elems;
    float s_reg[32];
    for (uint r = 0u; r < 32u; ++r) {
        s_reg[r] = S_head[(i_base + r) * 128u + j];
    }

    threadgroup float s_q[128];
    threadgroup float s_k[128];
    threadgroup float s_red[4][32];
    threadgroup float smem[32];

    float neg_exp_A = -exp(float(A_log[hv]));
    float dt_b = float(dt_bias[hv]);
    float q_scale = rsqrt(float(p.head_dim));

    for (uint t = 0u; t < p.T; ++t) {
        device const bfloat* row = qkv_conv + long(t) * long(qkv_stride);
        float q_val = float(row[hk * 128u + tid]);
        float k_val = float(row[key_dim + hk * 128u + tid]);
        float v_val = float(row[2u * key_dim + hv * 128u + j]);

        float q_ss = q4_tg_reduce_sum(q_val * q_val, tid, 128u, smem);
        s_q[tid] = q_val * rsqrt(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_tg_reduce_sum(k_val * k_val, tid, 128u, smem);
        s_k[tid] = k_val * rsqrt(k_ss + 1e-6f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float a_val = float(a_in[long(t) * long(p.num_v_heads) + long(hv)]);
        float b_val = float(b_in[long(t) * long(p.num_v_heads) + long(hv)]);
        float beta = q4_sigmoid(b_val);
        float decay = exp(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv_mem = 0.0f;
        for (uint r = 0u; r < 32u; ++r) {
            float s_ij = s_reg[r] * decay;
            s_reg[r] = s_ij;
            kv_mem = fma(s_ij, s_k[i_base + r], kv_mem);
        }
        s_red[sub][col_local] = kv_mem;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        kv_mem = (s_red[0][col_local] + s_red[1][col_local]) + (s_red[2][col_local] + s_red[3][col_local]);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        device float* S_snap = state_snaps + long(t) * ssm_elems + long(hv) * head_elems;
        for (uint r = 0u; r < 32u; ++r) {
            float s_ij = fma(s_k[i_base + r], delta, s_reg[r]);
            s_reg[r] = s_ij;
            S_snap[(i_base + r) * 128u + j] = s_ij;
            o_j = fma(s_ij, s_q[i_base + r], o_j);
        }
        s_red[sub][col_local] = o_j;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sub == 0u) {
            float o_tot = (s_red[0][col_local] + s_red[1][col_local]) + (s_red[2][col_local] + s_red[3][col_local]);
            out[long(t) * long(val_dim) + long(hv) * 128L + long(j)] = bfloat(o_tot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0u; r < 32u; ++r) {
        S_head[(i_base + r) * 128u + j] = s_reg[r];
    }
}

kernel void qwen4_qsa_k_compress_snaps_kernel(
    device const bfloat* idx_qk   [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device bfloat* k_tail         [[buffer(2)]],
    device bfloat* comp_k_cache   [[buffer(3)]],
    device bfloat* tail_snaps     [[buffer(4)]], // [T, compress_ratio, head_dim]
    constant Q4QsaPrepParams& p   [[buffer(5)]],
    uint d                        [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]])
{
    threadgroup float smem[32];
    threadgroup float s_buf[128];

    uint k_offset = p.n_heads * p.head_dim;
    uint stride = (p.n_heads + 1u) * p.head_dim;
    long tail_elems = long(p.compress_ratio) * long(p.head_dim);

    for (uint t = 0u; t < p.T; ++t) {
        uint pos = p.start_pos + t;
        uint slot_in_grp = pos % p.compress_ratio;
        k_tail[slot_in_grp * p.head_dim + d] = idx_qk[long(t) * long(stride) + long(k_offset) + long(d)];
        threadgroup_barrier(mem_flags::mem_device);
        for (uint r = 0u; r < p.compress_ratio; ++r) {
            tail_snaps[long(t) * tail_elems + long(r * p.head_dim + d)] = k_tail[r * p.head_dim + d];
        }
        if (slot_in_grp == p.compress_ratio - 1u) {
            float sum = 0.0f;
            for (uint r = 0u; r < p.compress_ratio; ++r) {
                sum += float(k_tail[r * p.head_dim + d]);
            }
            float mean_v = float(bfloat(sum / float(p.compress_ratio)));
            float ss = q4_tg_reduce_sum(mean_v * mean_v, d, tg_size, smem);
            float inv = rsqrt(ss / float(p.head_dim) + p.eps);
            s_buf[d] = mean_v * inv * (1.0f + float(k_norm_w[d]));
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint grp_idx = pos / p.compress_ratio;
            uint grp_start_pos = grp_idx * p.compress_ratio;
            uint half_r = p.rotary_dim >> 1;
            if (d < half_r) {
                float x0 = s_buf[d];
                float x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, p.rotary_dim, p.rope_theta);
                comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d)] = bfloat(x0);
                comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d + half_r)] = bfloat(x1);
            } else if (d >= p.rotary_dim) {
                comp_k_cache[long(grp_idx) * long(p.head_dim) + long(d)] = bfloat(s_buf[d]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

struct Q4ArgmaxBatchParams {
    uint L;
    uint V;
};

// Grid: (L, 1), TG: 256
kernel void qwen4_argmax_batch_kernel(
    device const bfloat* logits      [[buffer(0)]],
    device int* out_ids              [[buffer(1)]],
    constant Q4ArgmaxBatchParams& p  [[buffer(2)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint tg_size                     [[threads_per_threadgroup]])
{
    uint row = tgid;
    if (row >= p.L) return;
    threadgroup float s_v[256];
    threadgroup int s_i[256];
    device const bfloat* lr = logits + long(row) * long(p.V);
    float best_v = -FLT_MAX;
    int best_i = 0;
    for (uint idx = tid; idx < p.V; idx += tg_size) {
        float v = float(lr[idx]);
        if (v > best_v || (v == best_v && int(idx) < best_i)) {
            best_v = v;
            best_i = int(idx);
        }
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = s_v[tid + s];
            int oi = s_i[tid + s];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_ids[row] = s_i[0];
    }
}

struct Q4Df2ConcatParams {
    uint T;
    uint D;
    uint stack_stride;
    uint n_taps;
};

kernel void qwen4_df2_concat_taps_kernel(
    device const bfloat* aux_states [[buffer(0)]],
    device bfloat* out              [[buffer(1)]],
    constant Q4Df2ConcatParams& p   [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]])
{
    uint col = gid.x;
    uint t = gid.y;
    uint total_cols = p.n_taps * p.D;
    if (t >= p.T || col >= total_cols) return;
    uint tap = col / p.D;
    uint d = col - tap * p.D;
    out[long(t) * long(total_cols) + long(col)] = aux_states[long(tap) * long(p.stack_stride) + long(t) * long(p.D) + long(d)];
}

struct Q4Df2RingKvParams {
    uint T;
    uint start_pos;
    uint cap;
    uint kv_dim;
};

kernel void qwen4_df2_store_ring_kv_kernel(
    device const bfloat* k_in   [[buffer(0)]],
    device const bfloat* v_in   [[buffer(1)]],
    device bfloat* k_cache      [[buffer(2)]],
    device bfloat* v_cache      [[buffer(3)]],
    constant Q4Df2RingKvParams& p [[buffer(4)]],
    uint gid                    [[thread_position_in_grid]])
{
    uint total = p.T * p.kv_dim;
    if (gid >= total) return;
    uint t = gid / p.kv_dim;
    uint d = gid % p.kv_dim;
    uint pos = (p.start_pos + t) % p.cap;
    k_cache[long(pos) * long(p.kv_dim) + long(d)] = k_in[gid];
    v_cache[long(pos) * long(p.kv_dim) + long(d)] = v_in[gid];
}

struct Q4Df2ConvBatchParams {
    uint B_seq;
    uint block_len;
    uint D;
    uint group_size;
    uint half_idx;
};

kernel void qwen4_df2_grouped_dyn_conv_batch_kernel(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* base_k      [[buffer(1)]],
    device const bfloat* dyn_k       [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant Q4Df2ConvBatchParams& p [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    uint total_T = p.B_seq * p.block_len;
    if (t >= total_T || d >= p.D) return;
    uint local_t = t % p.block_len;
    uint nG = p.D / p.group_size;
    uint g = d / p.group_size;
    long d_base = long(t) * long(4u * nG) + long(p.half_idx * 2u * nG) + long(g);
    float w0 = float(base_k[long(d)]) + float(dyn_k[d_base]);
    float w1 = float(base_k[long(p.D) + long(d)]) + float(dyn_k[d_base + long(nG)]);
    float x0 = float(x[long(t) * long(p.D) + long(d)]);
    float x1 = (local_t > 0u) ? float(x[long(t - 1u) * long(p.D) + long(d)]) : 0.0f;
    out[long(t) * long(p.D) + long(d)] = bfloat(fma(w0, x0, w1 * x1));
}

struct Q4Df2GatherRmsParams {
    uint B_seq;
    uint block_len;
    uint nd;
    uint D;
    float eps;
};

kernel void qwen4_df2_gather_draft_rows_rmsnorm_kernel(
    device const bfloat* x          [[buffer(0)]],
    device const bfloat* w          [[buffer(1)]],
    device bfloat* out              [[buffer(2)]],
    constant Q4Df2GatherRmsParams& p [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint tg_size                    [[threads_per_threadgroup]])
{
    uint total_nd = p.B_seq * p.nd;
    if (tgid >= total_nd) return;
    uint b = tgid / p.nd;
    uint pos = tgid - b * p.nd;
    uint src_row = b * p.block_len + 1u + pos;
    device const bfloat* xr = x + long(src_row) * long(p.D);
    device bfloat* yr = out + long(tgid) * long(p.D);

    threadgroup float sm[32];
    float sum_sq = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = float(xr[d]);
        sum_sq += v * v;
    }
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    float sg_sum = simd_sum(sum_sq);
    if (lane == 0u) sm[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5;
    float tot = (tid < n_sg) ? sm[tid] : 0.0f;
    tot = simd_sum(tot);
    if (tid == 0u) sm[0] = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rstd = sm[0];
    for (uint d = tid; d < p.D; d += tg_size) {
        yr[d] = bfloat(float(xr[d]) * rstd * float(w[d]));
    }
}

// ---------------------------------------------------------------------------
// 11. M5 Max Metal 4 Verify Active-Expert Dedup MoE + Parallel Batch Argmax
// ---------------------------------------------------------------------------
struct Q4MoeGroupSortActiveParams {
    uint T;
    uint K;
    uint E;
    uint gu_y;
    uint dn_y;
};

// Grid: (1, 1), TG: 256 (supports E <= 256)
// Builds expert_off, expert_cnt, sorted_tk, active_experts[0..n_active-1],
// and fills indirect dispatch args {n_active, gu_y, 1} and {n_active, dn_y, 1}.
kernel void qwen4_moe_group_sort_active_kernel(
    device const int* topk_ids             [[buffer(0)]],
    device uint* expert_off                [[buffer(1)]],
    device uint* expert_cnt                [[buffer(2)]],
    device int* sorted_tk                  [[buffer(3)]],
    device uint* active_experts            [[buffer(4)]],
    device uint* indirect_gu               [[buffer(5)]],
    device uint* indirect_dn               [[buffer(6)]],
    constant Q4MoeGroupSortActiveParams& p [[buffer(7)]],
    uint tid                               [[thread_index_in_threadgroup]],
    uint sg_id                             [[simdgroup_index_in_threadgroup]],
    uint lane                              [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint s_cnt[256];
    threadgroup uint s_sg_tot[8];
    threadgroup uint s_sg_act[8];
    threadgroup atomic_uint s_cur[256];

    atomic_store_explicit(&s_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.T * p.K;
    for (uint i = tid; i < total; i += 256u) {
        int e = topk_ids[i];
        if (e >= 0 && uint(e) < p.E) {
            atomic_fetch_add_explicit(&s_cnt[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint c = (tid < p.E) ? atomic_load_explicit(&s_cnt[tid], memory_order_relaxed) : 0u;
    uint is_act = (c > 0u) ? 1u : 0u;

    uint sg_pref = simd_prefix_exclusive_sum(c);
    uint sg_sum = simd_sum(c);
    uint act_pref = simd_prefix_exclusive_sum(is_act);
    uint act_sum = simd_sum(is_act);
    if (lane == 0u) {
        s_sg_tot[sg_id] = sg_sum;
        s_sg_act[sg_id] = act_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        uint v = (lane < 8u) ? s_sg_tot[lane] : 0u;
        uint pv = simd_prefix_exclusive_sum(v);
        if (lane < 8u) s_sg_tot[lane] = pv;

        uint a = (lane < 8u) ? s_sg_act[lane] : 0u;
        uint pa = simd_prefix_exclusive_sum(a);
        uint tot_a = simd_sum(a);
        if (lane < 8u) s_sg_act[lane] = pa;
        if (lane == 0u) {
            indirect_gu[0] = tot_a;
            indirect_gu[1] = p.gu_y;
            indirect_gu[2] = 1u;
            indirect_dn[0] = tot_a;
            indirect_dn[1] = p.dn_y;
            indirect_dn[2] = 1u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint off = s_sg_tot[sg_id] + sg_pref;
    if (tid < p.E) {
        expert_cnt[tid] = c;
        expert_off[tid] = off;
        atomic_store_explicit(&s_cur[tid], off, memory_order_relaxed);
        if (is_act != 0u) {
            uint aidx = s_sg_act[sg_id] + act_pref;
            active_experts[aidx] = tid;
        }
    }
    if (tid == p.E - 1u) {
        expert_off[p.E] = off + c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256u) {
        int e = topk_ids[i];
        if (e >= 0 && uint(e) < p.E) {
            uint pos = atomic_fetch_add_explicit(&s_cur[e], 1u, memory_order_relaxed);
            sorted_tk[pos] = int(i);
        }
    }
}

// Active-expert deduplicated NVFP4 Gate+Up+SwiGLU for small T (T=2..15)
// Low-register design (1 row per simdgroup, <=28 live floats -> max occupancy, zero spill!)
// Indirect Grid: (n_active, (inter + 3) / 4), TG: 128 (4 simdgroups, 1 row/sg)
kernel void qwen4_moe_nvfp4_gate_up_dedup_kernel(
    device const bfloat* x           [[buffer(0)]],
    device const uint* active_experts [[buffer(1)]],
    device const uint* expert_off    [[buffer(2)]],
    device const uint* expert_cnt    [[buffer(3)]],
    device const int* sorted_tk      [[buffer(4)]],
    device const uchar* w_gate       [[buffer(5)]],
    device const uchar* w_gate_sc    [[buffer(6)]],
    device const float* w_gate_gs    [[buffer(7)]],
    device const uchar* w_up         [[buffer(8)]],
    device const uchar* w_up_sc      [[buffer(9)]],
    device const float* w_up_gs      [[buffer(10)]],
    device bfloat* act_buf           [[buffer(11)]],
    constant Q4MoeNvfp4Params& p     [[buffer(12)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint e = active_experts[tgid.x];
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint row = tgid.y * 4u + sg_id;
    if (row >= p.inter) return;

    long w_stride_row = long(p.D >> 1);
    long sc_stride_row = long(p.D >> 4);
    long base_w = (long(e) * long(p.inter) + long(row)) * w_stride_row;
    long base_sc = (long(e) * long(p.inter) + long(row)) * sc_stride_row;

    device const uint2* wg = reinterpret_cast<device const uint2*>(w_gate + base_w);
    device const uchar* wg_sc = w_gate_sc + base_sc;
    device const uint2* wu = reinterpret_cast<device const uint2*>(w_up + base_w);
    device const uchar* wu_sc = w_up_sc + base_sc;

    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    uint num_groups = p.D >> 4;

    if (cnt == 1u) {
        uint tk0 = uint(sorted_tk[off]);
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        float g0 = 0.0f, u0 = 0.0f;
        for (uint g = lane; g < num_groups; g += 32u) {
            uint g4 = g * 4u;
            float4 xv0 = float4(x0[g4 + 0u]), xv1 = float4(x0[g4 + 1u]),
                   xv2 = float4(x0[g4 + 2u]), xv3 = float4(x0[g4 + 3u]);
            g0 = fma(q4_nvfp4_dot16(wg[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wg_sc[g]], g0);
            u0 = fma(q4_nvfp4_dot16(wu[g], xv0, xv1, xv2, xv3), kQ4E4M3Lut[wu_sc[g]], u0);
        }
        g0 = simd_sum(g0) * gs_g;
        u0 = simd_sum(u0) * gs_u;
        if (lane == 0u) {
            act_buf[long(tk0) * long(p.inter) + long(row)] = bfloat(q4_silu(g0) * u0);
        }
        return;
    }

    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        uint mc = min(4u, cnt - m0);
        uint tk0 = uint(sorted_tk[off + m0 + 0u]);
        uint tk1 = (mc > 1u) ? uint(sorted_tk[off + m0 + 1u]) : tk0;
        uint tk2 = (mc > 2u) ? uint(sorted_tk[off + m0 + 2u]) : tk0;
        uint tk3 = (mc > 3u) ? uint(sorted_tk[off + m0 + 3u]) : tk0;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + long(tk0 / p.K) * long(p.D));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + long(tk1 / p.K) * long(p.D));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + long(tk2 / p.K) * long(p.D));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + long(tk3 / p.K) * long(p.D));

        float g0 = 0, g1 = 0, g2 = 0, g3 = 0;
        float u0 = 0, u1 = 0, u2 = 0, u3 = 0;

        for (uint g = lane; g < num_groups; g += 32u) {
            uint g4 = g * 4u;
            float4 f0, f1, f2, f3;
            float scg = kQ4E4M3Lut[wg_sc[g]];
            q4_nvfp4_dequant16_raw(wg[g], f0, f1, f2, f3);
            g0 = fma(dot(f0, float4(x0[g4 + 0u])) + dot(f1, float4(x0[g4 + 1u])) + dot(f2, float4(x0[g4 + 2u])) + dot(f3, float4(x0[g4 + 3u])), scg, g0);
            if (mc > 1u) g1 = fma(dot(f0, float4(x1[g4 + 0u])) + dot(f1, float4(x1[g4 + 1u])) + dot(f2, float4(x1[g4 + 2u])) + dot(f3, float4(x1[g4 + 3u])), scg, g1);
            if (mc > 2u) g2 = fma(dot(f0, float4(x2[g4 + 0u])) + dot(f1, float4(x2[g4 + 1u])) + dot(f2, float4(x2[g4 + 2u])) + dot(f3, float4(x2[g4 + 3u])), scg, g2);
            if (mc > 3u) g3 = fma(dot(f0, float4(x3[g4 + 0u])) + dot(f1, float4(x3[g4 + 1u])) + dot(f2, float4(x3[g4 + 2u])) + dot(f3, float4(x3[g4 + 3u])), scg, g3);

            float scu = kQ4E4M3Lut[wu_sc[g]];
            q4_nvfp4_dequant16_raw(wu[g], f0, f1, f2, f3);
            u0 = fma(dot(f0, float4(x0[g4 + 0u])) + dot(f1, float4(x0[g4 + 1u])) + dot(f2, float4(x0[g4 + 2u])) + dot(f3, float4(x0[g4 + 3u])), scu, u0);
            if (mc > 1u) u1 = fma(dot(f0, float4(x1[g4 + 0u])) + dot(f1, float4(x1[g4 + 1u])) + dot(f2, float4(x1[g4 + 2u])) + dot(f3, float4(x1[g4 + 3u])), scu, u1);
            if (mc > 2u) u2 = fma(dot(f0, float4(x2[g4 + 0u])) + dot(f1, float4(x2[g4 + 1u])) + dot(f2, float4(x2[g4 + 2u])) + dot(f3, float4(x2[g4 + 3u])), scu, u2);
            if (mc > 3u) u3 = fma(dot(f0, float4(x3[g4 + 0u])) + dot(f1, float4(x3[g4 + 1u])) + dot(f2, float4(x3[g4 + 2u])) + dot(f3, float4(x3[g4 + 3u])), scu, u3);
        }

        g0 = simd_sum(g0) * gs_g; u0 = simd_sum(u0) * gs_u;
        if (lane == 0u) act_buf[long(tk0) * long(p.inter) + long(row)] = bfloat(q4_silu(g0) * u0);
        if (mc > 1u) {
            g1 = simd_sum(g1) * gs_g; u1 = simd_sum(u1) * gs_u;
            if (lane == 0u) act_buf[long(tk1) * long(p.inter) + long(row)] = bfloat(q4_silu(g1) * u1);
        }
        if (mc > 2u) {
            g2 = simd_sum(g2) * gs_g; u2 = simd_sum(u2) * gs_u;
            if (lane == 0u) act_buf[long(tk2) * long(p.inter) + long(row)] = bfloat(q4_silu(g2) * u2);
        }
        if (mc > 3u) {
            g3 = simd_sum(g3) * gs_g; u3 = simd_sum(u3) * gs_u;
            if (lane == 0u) act_buf[long(tk3) * long(p.inter) + long(row)] = bfloat(q4_silu(g3) * u3);
        }
    }
}

// Active-expert deduplicated NVFP4 Down Proj for small T (T=2..15)
// 16 dims per TG (4 dims per simdgroup) + shared-memory s_A[4][128] (4 KiB):
// cuts TG count 4x (16,896 -> 4,224/layer) & eliminates repeated L1 reads of act_buf!
// Indirect Grid: (n_active, (D + 15) / 16), TG: 128 (4 simdgroups, 4 dims/sg)
kernel void qwen4_moe_nvfp4_down_dedup_kernel(
    device const bfloat* act_buf      [[buffer(0)]],
    device const uint* active_experts [[buffer(1)]],
    device const uint* expert_off     [[buffer(2)]],
    device const uint* expert_cnt     [[buffer(3)]],
    device const int* sorted_tk       [[buffer(4)]],
    device const float* topk_weights  [[buffer(5)]],
    device const uchar* w_down        [[buffer(6)]],
    device const uchar* w_down_sc     [[buffer(7)]],
    device const float* w_down_gs     [[buffer(8)]],
    device bfloat* down_tmp           [[buffer(9)]],
    constant Q4MoeNvfp4Params& p      [[buffer(10)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]],
    uint sg_id                        [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    uint e = active_experts[tgid.x];
    uint cnt = expert_cnt[e];
    if (cnt == 0u) return;
    uint off = expert_off[e];

    uint d_base = tgid.y * 16u + sg_id * 4u;
    if (d_base >= p.D) return;

    long w_stride_row = long(p.inter >> 1);
    long sc_stride_row = long(p.inter >> 4);
    float gs_d = w_down_gs[e];
    uint num_groups = p.inter >> 4;
    uint inter4 = p.inter >> 2; // 128 for inter=512

    threadgroup bfloat4 s_A[4][128]; // 4 KiB (for inter <= 512)

    if (cnt == 1u) {
        uint tk0 = uint(sorted_tk[off]);
        float w_eff = gs_d * topk_weights[tk0];
        if (inter4 <= 128u) {
            device const bfloat4* a0 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk0) * long(p.inter));
            if (tid < inter4) s_A[0][tid] = a0[tid];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 4u; ++r) {
                uint d = d_base + r;
                if (d >= p.D) break;
                long base_w = (long(e) * long(p.D) + long(d)) * w_stride_row;
                long base_sc = (long(e) * long(p.D) + long(d)) * sc_stride_row;
                device const uint2* wd = reinterpret_cast<device const uint2*>(w_down + base_w);
                device const uchar* wd_sc = w_down_sc + base_sc;
                float acc0 = 0.0f;
                for (uint g = lane; g < num_groups; g += 32u) {
                    uint g4 = g * 4u;
                    float4 av0 = float4(s_A[0][g4 + 0u]), av1 = float4(s_A[0][g4 + 1u]),
                           av2 = float4(s_A[0][g4 + 2u]), av3 = float4(s_A[0][g4 + 3u]);
                    acc0 = fma(q4_nvfp4_dot16(wd[g], av0, av1, av2, av3), kQ4E4M3Lut[wd_sc[g]], acc0);
                }
                acc0 = simd_sum(acc0) * w_eff;
                if (lane == 0u) down_tmp[long(tk0) * long(p.D) + long(d)] = bfloat(acc0);
            }
            return;
        }
        device const bfloat4* a0 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk0) * long(p.inter));
        for (uint r = 0u; r < 4u; ++r) {
            uint d = d_base + r;
            if (d >= p.D) break;
            long base_w = (long(e) * long(p.D) + long(d)) * w_stride_row;
            long base_sc = (long(e) * long(p.D) + long(d)) * sc_stride_row;
            device const uint2* wd = reinterpret_cast<device const uint2*>(w_down + base_w);
            device const uchar* wd_sc = w_down_sc + base_sc;
            float acc0 = 0.0f;
            for (uint g = lane; g < num_groups; g += 32u) {
                uint g4 = g * 4u;
                float4 av0 = float4(a0[g4 + 0u]), av1 = float4(a0[g4 + 1u]),
                       av2 = float4(a0[g4 + 2u]), av3 = float4(a0[g4 + 3u]);
                acc0 = fma(q4_nvfp4_dot16(wd[g], av0, av1, av2, av3), kQ4E4M3Lut[wd_sc[g]], acc0);
            }
            acc0 = simd_sum(acc0) * w_eff;
            if (lane == 0u) down_tmp[long(tk0) * long(p.D) + long(d)] = bfloat(acc0);
        }
        return;
    }

    for (uint m0 = 0u; m0 < cnt; m0 += 4u) {
        uint mc = min(4u, cnt - m0);
        uint tk0 = uint(sorted_tk[off + m0 + 0u]);
        uint tk1 = (mc > 1u) ? uint(sorted_tk[off + m0 + 1u]) : tk0;
        uint tk2 = (mc > 2u) ? uint(sorted_tk[off + m0 + 2u]) : tk0;
        uint tk3 = (mc > 3u) ? uint(sorted_tk[off + m0 + 3u]) : tk0;
        float we0 = gs_d * topk_weights[tk0];
        float we1 = (mc > 1u) ? (gs_d * topk_weights[tk1]) : 0.0f;
        float we2 = (mc > 2u) ? (gs_d * topk_weights[tk2]) : 0.0f;
        float we3 = (mc > 3u) ? (gs_d * topk_weights[tk3]) : 0.0f;

        if (inter4 <= 128u) {
            if (tid < inter4) {
                s_A[0][tid] = reinterpret_cast<device const bfloat4*>(act_buf + long(tk0) * long(p.inter))[tid];
                if (mc > 1u) s_A[1][tid] = reinterpret_cast<device const bfloat4*>(act_buf + long(tk1) * long(p.inter))[tid];
                if (mc > 2u) s_A[2][tid] = reinterpret_cast<device const bfloat4*>(act_buf + long(tk2) * long(p.inter))[tid];
                if (mc > 3u) s_A[3][tid] = reinterpret_cast<device const bfloat4*>(act_buf + long(tk3) * long(p.inter))[tid];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 4u; ++r) {
                uint d = d_base + r;
                if (d >= p.D) break;
                long base_w = (long(e) * long(p.D) + long(d)) * w_stride_row;
                long base_sc = (long(e) * long(p.D) + long(d)) * sc_stride_row;
                device const uint2* wd = reinterpret_cast<device const uint2*>(w_down + base_w);
                device const uchar* wd_sc = w_down_sc + base_sc;
                float r0 = 0, r1 = 0, r2 = 0, r3 = 0;
                for (uint g = lane; g < num_groups; g += 32u) {
                    uint g4 = g * 4u;
                    float4 f0, f1, f2, f3;
                    float scd = kQ4E4M3Lut[wd_sc[g]];
                    q4_nvfp4_dequant16_raw(wd[g], f0, f1, f2, f3);
                    r0 = fma(dot(f0, float4(s_A[0][g4 + 0u])) + dot(f1, float4(s_A[0][g4 + 1u])) + dot(f2, float4(s_A[0][g4 + 2u])) + dot(f3, float4(s_A[0][g4 + 3u])), scd, r0);
                    if (mc > 1u) r1 = fma(dot(f0, float4(s_A[1][g4 + 0u])) + dot(f1, float4(s_A[1][g4 + 1u])) + dot(f2, float4(s_A[1][g4 + 2u])) + dot(f3, float4(s_A[1][g4 + 3u])), scd, r1);
                    if (mc > 2u) r2 = fma(dot(f0, float4(s_A[2][g4 + 0u])) + dot(f1, float4(s_A[2][g4 + 1u])) + dot(f2, float4(s_A[2][g4 + 2u])) + dot(f3, float4(s_A[2][g4 + 3u])), scd, r2);
                    if (mc > 3u) r3 = fma(dot(f0, float4(s_A[3][g4 + 0u])) + dot(f1, float4(s_A[3][g4 + 1u])) + dot(f2, float4(s_A[3][g4 + 2u])) + dot(f3, float4(s_A[3][g4 + 3u])), scd, r3);
                }
                r0 = simd_sum(r0) * we0; if (lane == 0u) down_tmp[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
                if (mc > 1u) { r1 = simd_sum(r1) * we1; if (lane == 0u) down_tmp[long(tk1) * long(p.D) + long(d)] = bfloat(r1); }
                if (mc > 2u) { r2 = simd_sum(r2) * we2; if (lane == 0u) down_tmp[long(tk2) * long(p.D) + long(d)] = bfloat(r2); }
                if (mc > 3u) { r3 = simd_sum(r3) * we3; if (lane == 0u) down_tmp[long(tk3) * long(p.D) + long(d)] = bfloat(r3); }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk0) * long(p.inter));
            device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk1) * long(p.inter));
            device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk2) * long(p.inter));
            device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(act_buf + long(tk3) * long(p.inter));
            for (uint r = 0u; r < 4u; ++r) {
                uint d = d_base + r;
                if (d >= p.D) break;
                long base_w = (long(e) * long(p.D) + long(d)) * w_stride_row;
                long base_sc = (long(e) * long(p.D) + long(d)) * sc_stride_row;
                device const uint2* wd = reinterpret_cast<device const uint2*>(w_down + base_w);
                device const uchar* wd_sc = w_down_sc + base_sc;
                float r0 = 0, r1 = 0, r2 = 0, r3 = 0;
                for (uint g = lane; g < num_groups; g += 32u) {
                    uint g4 = g * 4u;
                    float4 f0, f1, f2, f3;
                    q4_nvfp4_dequant16(wd[g], kQ4E4M3Lut[wd_sc[g]], f0, f1, f2, f3);
                    r0 += dot(f0, float4(x0[g4 + 0u])) + dot(f1, float4(x0[g4 + 1u])) + dot(f2, float4(x0[g4 + 2u])) + dot(f3, float4(x0[g4 + 3u]));
                    if (mc > 1u) r1 += dot(f0, float4(x1[g4 + 0u])) + dot(f1, float4(x1[g4 + 1u])) + dot(f2, float4(x1[g4 + 2u])) + dot(f3, float4(x1[g4 + 3u]));
                    if (mc > 2u) r2 += dot(f0, float4(x2[g4 + 0u])) + dot(f1, float4(x2[g4 + 1u])) + dot(f2, float4(x2[g4 + 2u])) + dot(f3, float4(x2[g4 + 3u]));
                    if (mc > 3u) r3 += dot(f0, float4(x3[g4 + 0u])) + dot(f1, float4(x3[g4 + 1u])) + dot(f2, float4(x3[g4 + 2u])) + dot(f3, float4(x3[g4 + 3u]));
                }
                r0 = simd_sum(r0) * we0; if (lane == 0u) down_tmp[long(tk0) * long(p.D) + long(d)] = bfloat(r0);
                if (mc > 1u) { r1 = simd_sum(r1) * we1; if (lane == 0u) down_tmp[long(tk1) * long(p.D) + long(d)] = bfloat(r1); }
                if (mc > 2u) { r2 = simd_sum(r2) * we2; if (lane == 0u) down_tmp[long(tk2) * long(p.D) + long(d)] = bfloat(r2); }
                if (mc > 3u) { r3 = simd_sum(r3) * we3; if (lane == 0u) down_tmp[long(tk3) * long(p.D) + long(d)] = bfloat(r3); }
            }
        }
    }
}

struct Q4ArgmaxBatchSplitParams {
    uint L;
    uint V;
    uint num_blocks;
};

// Stage 1: Grid: (num_blocks=64, L), TG: 256
kernel void qwen4_argmax_batch_stage1_kernel(
    device const bfloat* logits           [[buffer(0)]],
    device float* part_vals               [[buffer(1)]],
    device int* part_idxs                 [[buffer(2)]],
    constant Q4ArgmaxBatchSplitParams& p  [[buffer(3)]],
    uint2 tgid                            [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]])
{
    const uint tg_size = 256u;
    uint blk = tgid.x;
    uint row = tgid.y;
    if (row >= p.L || blk >= p.num_blocks) return;
    threadgroup float s_v[256];
    threadgroup int s_i[256];
    device const bfloat* lr = logits + long(row) * long(p.V);
    uint stride = p.num_blocks * tg_size;
    float best_v = -FLT_MAX;
    int best_i = 0;
    for (uint idx = blk * tg_size + tid; idx < p.V; idx += stride) {
        float v = float(lr[idx]);
        if (v > best_v || (v == best_v && int(idx) < best_i)) {
            best_v = v;
            best_i = int(idx);
        }
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = s_v[tid + s];
            int oi = s_i[tid + s];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        uint out_idx = row * p.num_blocks + blk;
        part_vals[out_idx] = s_v[0];
        part_idxs[out_idx] = s_i[0];
    }
}

// Stage 2: Grid: (L, 1), TG: 64
kernel void qwen4_argmax_batch_stage2_kernel(
    device const float* part_vals         [[buffer(0)]],
    device const int* part_idxs           [[buffer(1)]],
    device int* out_ids                   [[buffer(2)]],
    constant Q4ArgmaxBatchSplitParams& p  [[buffer(3)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint tg_size                          [[threads_per_threadgroup]])
{
    uint row = tgid;
    if (row >= p.L) return;
    threadgroup float s_v[64];
    threadgroup int s_i[64];
    float best_v = -FLT_MAX;
    int best_i = 0;
    if (tid < p.num_blocks) {
        uint idx = row * p.num_blocks + tid;
        best_v = part_vals[idx];
        best_i = part_idxs[idx];
    }
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) {
            float ov = s_v[tid + s];
            int oi = s_i[tid + s];
            if (ov > s_v[tid] || (ov == s_v[tid] && oi < s_i[tid])) {
                s_v[tid] = ov;
                s_i[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_ids[row] = s_i[0];
    }
}

struct Q4HcInjectRmsNormParams {
    uint hc;       // 4
    uint D;        // 2048
    uint split_k;  // 32
    uint T;        // 1..8
    float eps;
};

// Fused HC inject (from split-K part_out) + next HC RMSNorm (bit-exact!)
// Eliminates 79 rmsnorm dispatches + 79 round-trips of b_hyper per forward pass!
// Grid: (T * hc, 1), TG: 256
kernel void qwen4_hc_inject_rmsnorm_from_part_kernel(
    device bfloat* hyper                  [[buffer(0)]],
    device const bfloat* sub_out          [[buffer(1)]],
    device const float* part_out          [[buffer(2)]],
    device const bfloat* hc_norm_w        [[buffer(3)]],
    device bfloat* hyper_norm_out         [[buffer(4)]],
    constant Q4HcInjectRmsNormParams& p   [[buffer(5)]],
    uint tgid                             [[threadgroup_position_in_grid]],
    uint tid                              [[thread_index_in_threadgroup]],
    uint sg_id                            [[simdgroup_index_in_threadgroup]],
    uint lane                             [[thread_index_in_simdgroup]])
{
    uint thc = p.T * p.hc;
    if (tgid >= thc) return;
    uint t = tgid / p.hc;
    uint s = tgid - t * p.hc;

    threadgroup float s_winj[1];
    if (sg_id == 0u) {
        float v = (lane < p.split_k) ? part_out[lane * thc + tgid] : 0.0f;
        float tot = simd_sum(v);
        if (lane == 0u) {
            s_winj[0] = 2.0f * q4_sigmoid(tot / float(p.hc));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w_inj = s_winj[0];

    long h_base = (long(t) * long(p.hc) + long(s)) * long(p.D);
    long s_base = long(t) * long(p.D);
    long w_base = long(s) * long(p.D);
    uint d4 = p.D >> 2;

    device bfloat4* hyp4 = reinterpret_cast<device bfloat4*>(hyper + h_base);
    device const bfloat4* sub4 = reinterpret_cast<device const bfloat4*>(sub_out + s_base);
    device const bfloat4* nw4 = reinterpret_cast<device const bfloat4*>(hc_norm_w + w_base);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(hyper_norm_out + h_base);

    threadgroup float smem[32];
    if (d4 == 512u) {
        // Fast register-resident path for D == 2048 (exactly 2 bfloat4s per thread!)
        uint i0 = tid;
        uint i1 = tid + 256u;
        bfloat4 hb0 = bfloat4(float4(hyp4[i0]) + w_inj * float4(sub4[i0]));
        bfloat4 hb1 = bfloat4(float4(hyp4[i1]) + w_inj * float4(sub4[i1]));
        hyp4[i0] = hb0;
        hyp4[i1] = hb1;
        float4 hf0 = float4(hb0);
        float4 hf1 = float4(hb1);
        float ss = dot(hf0, hf0) + dot(hf1, hf1);
        ss = q4_tg_reduce_sum(ss, tid, 256u, smem);
        float inv = rsqrt(ss / float(p.D) + p.eps);
        out4[i0] = bfloat4(hf0 * inv * (float4(1.0f) + float4(nw4[i0])));
        out4[i1] = bfloat4(hf1 * inv * (float4(1.0f) + float4(nw4[i1])));
        return;
    }

    float ss = 0.0f;
    for (uint i = tid; i < d4; i += 256u) {
        bfloat4 hb = bfloat4(float4(hyp4[i]) + w_inj * float4(sub4[i]));
        hyp4[i] = hb;
        float4 hf = float4(hb);
        ss += dot(hf, hf);
    }
    ss = q4_tg_reduce_sum(ss, tid, 256u, smem);
    float inv = rsqrt(ss / float(p.D) + p.eps);
    for (uint i = tid; i < d4; i += 256u) {
        float4 hf = float4(hyp4[i]);
        out4[i] = bfloat4(hf * inv * (float4(1.0f) + float4(nw4[i])));
    }
}

// Fused HC down + SiLU + Split-K block_inject_weight projection (Grid: (N + 32, 1), TG: 128)
// tgid < N: HC down + SiLU; tgid >= N: Split-K=32 block_inject_weight in parallel (80 fewer dispatches!)
kernel void qwen4_hc_down_silu_inj_fp8_kernel(
    device const bfloat* x       [[buffer(0)]],
    device const uchar* W8       [[buffer(1)]],
    device const float* Wsc      [[buffer(2)]],
    device const bfloat* W_inj   [[buffer(3)]],
    device bfloat* out           [[buffer(4)]],
    device float* part_out       [[buffer(5)]],
    constant Q4HcDownParams& p   [[buffer(6)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint k4 = p.K >> 2;
    uint T = p.T;
    if (tgid >= p.N) {
        uint blk = tgid - p.N;
        const uint split_k = 32u;
        const uint hc = 4u;
        if (blk >= split_k || sg_id >= hc) return;
        uint k4_per_tg = (k4 + split_k - 1u) / split_k;
        uint k4_start = blk * k4_per_tg;
        uint k4_end = min(k4, k4_start + k4_per_tg);
        uint k4_cnt = (k4_end > k4_start) ? (k4_end - k4_start) : 0u;
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W_inj + long(sg_id) * long(p.K));
        if (T == 1u) {
            device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
            float a0 = 0.0f;
            for (uint i = lane; i < k4_cnt; i += 32u) {
                uint idx = k4_start + i;
                a0 += dot(float4(w4[idx]), float4(x0[idx]));
            }
            a0 = simd_sum(a0);
            if (lane == 0u) part_out[blk * hc + sg_id] = a0;
            return;
        }
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0L * long(p.K));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1L * long(p.K));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2L * long(p.K));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3L * long(p.K));
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4L * long(p.K));
        device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + 5L * long(p.K));
        device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + 6L * long(p.K));
        device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + 7L * long(p.K));
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        for (uint i = lane; i < k4_cnt; i += 32u) {
            uint idx = k4_start + i;
            float4 wf = float4(w4[idx]);
            a0 += dot(wf, float4(x0[idx]));
            if (T > 1u) a1 += dot(wf, float4(x1[idx]));
            if (T > 2u) a2 += dot(wf, float4(x2[idx]));
            if (T > 3u) a3 += dot(wf, float4(x3[idx]));
            if (T > 4u) a4 += dot(wf, float4(x4[idx]));
            if (T > 5u) a5 += dot(wf, float4(x5[idx]));
            if (T > 6u) a6 += dot(wf, float4(x6[idx]));
            if (T > 7u) a7 += dot(wf, float4(x7[idx]));
        }
        uint base_p = blk * T * hc + sg_id;
        a0 = simd_sum(a0); if (lane == 0u) part_out[base_p + 0u * hc] = a0;
        if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) part_out[base_p + 1u * hc] = a1; }
        if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) part_out[base_p + 2u * hc] = a2; }
        if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) part_out[base_p + 3u * hc] = a3; }
        if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) part_out[base_p + 4u * hc] = a4; }
        if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) part_out[base_p + 5u * hc] = a5; }
        if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) part_out[base_p + 6u * hc] = a6; }
        if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) part_out[base_p + 7u * hc] = a7; }
        return;
    }

    uint n = tgid;
    device const uchar4* w4 = reinterpret_cast<device const uchar4*>(W8 + long(n) * long(p.K));
    threadgroup float sm[8][4];
    if (T == 1u) {
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
        float a0 = 0.0f;
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 wv = w4[i];
            float4 xv = float4(x0[i]);
            a0 = fma(kQ4E4M3Lut[wv.x], xv.x, fma(kQ4E4M3Lut[wv.y], xv.y, fma(kQ4E4M3Lut[wv.z], xv.z, fma(kQ4E4M3Lut[wv.w], xv.w, a0))));
        }
        float s0 = simd_sum(a0);
        if (lane == 0u) sm[0][sg_id] = s0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = ((sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3])) * Wsc[n];
            out[n] = bfloat(q4_silu(tot * p.inv_hc));
        }
        return;
    }
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0L * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1L * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2L * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3L * long(p.K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4L * long(p.K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + 5L * long(p.K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + 6L * long(p.K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + 7L * long(p.K));
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    if (T == 6u) {
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 wv = w4[i];
            float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
            a0 += dot(wf, float4(x0[i])); a1 += dot(wf, float4(x1[i])); a2 += dot(wf, float4(x2[i]));
            a3 += dot(wf, float4(x3[i])); a4 += dot(wf, float4(x4[i])); a5 += dot(wf, float4(x5[i]));
        }
    } else if (T == 8u) {
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 wv = w4[i];
            float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
            a0 += dot(wf, float4(x0[i])); a1 += dot(wf, float4(x1[i])); a2 += dot(wf, float4(x2[i])); a3 += dot(wf, float4(x3[i]));
            a4 += dot(wf, float4(x4[i])); a5 += dot(wf, float4(x5[i])); a6 += dot(wf, float4(x6[i])); a7 += dot(wf, float4(x7[i]));
        }
    } else {
        for (uint i = tid; i < k4; i += 128u) {
            uchar4 wv = w4[i];
            float4 wf = float4(kQ4E4M3Lut[wv.x], kQ4E4M3Lut[wv.y], kQ4E4M3Lut[wv.z], kQ4E4M3Lut[wv.w]);
            a0 += dot(wf, float4(x0[i]));
            if (T > 1u) a1 += dot(wf, float4(x1[i]));
            if (T > 2u) a2 += dot(wf, float4(x2[i]));
            if (T > 3u) a3 += dot(wf, float4(x3[i]));
            if (T > 4u) a4 += dot(wf, float4(x4[i]));
            if (T > 5u) a5 += dot(wf, float4(x5[i]));
            if (T > 6u) a6 += dot(wf, float4(x6[i]));
            if (T > 7u) a7 += dot(wf, float4(x7[i]));
        }
    }
    a0 = simd_sum(a0); if (lane == 0u) sm[0][sg_id] = a0;
    if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) sm[1][sg_id] = a1; }
    if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) sm[2][sg_id] = a2; }
    if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) sm[3][sg_id] = a3; }
    if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) sm[4][sg_id] = a4; }
    if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) sm[5][sg_id] = a5; }
    if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) sm[6][sg_id] = a6; }
    if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) sm[7][sg_id] = a7; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float tot = ((sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3])) * Wsc[n];
        out[long(tid) * long(p.N) + long(n)] = bfloat(q4_silu(tot * p.inv_hc));
    }
}

kernel void qwen4_hc_down_silu_inj_bf16_kernel(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* W       [[buffer(1)]],
    device const bfloat* W_inj   [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    device float* part_out       [[buffer(4)]],
    constant Q4HcDownParams& p   [[buffer(5)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]])
{
    uint k4 = p.K >> 2;
    uint T = p.T;
    if (tgid >= p.N) {
        uint blk = tgid - p.N;
        const uint split_k = 32u;
        const uint hc = 4u;
        if (blk >= split_k || sg_id >= hc) return;
        uint k4_per_tg = (k4 + split_k - 1u) / split_k;
        uint k4_start = blk * k4_per_tg;
        uint k4_end = min(k4, k4_start + k4_per_tg);
        uint k4_cnt = (k4_end > k4_start) ? (k4_end - k4_start) : 0u;
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W_inj + long(sg_id) * long(p.K));
        if (T == 1u) {
            device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
            float a0 = 0.0f;
            for (uint i = lane; i < k4_cnt; i += 32u) {
                uint idx = k4_start + i;
                a0 += dot(float4(w4[idx]), float4(x0[idx]));
            }
            a0 = simd_sum(a0);
            if (lane == 0u) part_out[blk * hc + sg_id] = a0;
            return;
        }
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0L * long(p.K));
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1L * long(p.K));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2L * long(p.K));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3L * long(p.K));
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4L * long(p.K));
        device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + 5L * long(p.K));
        device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + 6L * long(p.K));
        device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + 7L * long(p.K));
        float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
        for (uint i = lane; i < k4_cnt; i += 32u) {
            uint idx = k4_start + i;
            float4 wf = float4(w4[idx]);
            a0 += dot(wf, float4(x0[idx]));
            if (T > 1u) a1 += dot(wf, float4(x1[idx]));
            if (T > 2u) a2 += dot(wf, float4(x2[idx]));
            if (T > 3u) a3 += dot(wf, float4(x3[idx]));
            if (T > 4u) a4 += dot(wf, float4(x4[idx]));
            if (T > 5u) a5 += dot(wf, float4(x5[idx]));
            if (T > 6u) a6 += dot(wf, float4(x6[idx]));
            if (T > 7u) a7 += dot(wf, float4(x7[idx]));
        }
        uint base_p = blk * T * hc + sg_id;
        a0 = simd_sum(a0); if (lane == 0u) part_out[base_p + 0u * hc] = a0;
        if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) part_out[base_p + 1u * hc] = a1; }
        if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) part_out[base_p + 2u * hc] = a2; }
        if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) part_out[base_p + 3u * hc] = a3; }
        if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) part_out[base_p + 4u * hc] = a4; }
        if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) part_out[base_p + 5u * hc] = a5; }
        if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) part_out[base_p + 6u * hc] = a6; }
        if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) part_out[base_p + 7u * hc] = a7; }
        return;
    }

    uint n = tgid;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W + long(n) * long(p.K));
    threadgroup float sm[8][4];
    if (T == 1u) {
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x);
        float a0 = 0.0f;
        for (uint i = tid; i < k4; i += 128u) {
            a0 += dot(float4(w4[i]), float4(x0[i]));
        }
        float s0 = simd_sum(a0);
        if (lane == 0u) sm[0][sg_id] = s0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = (sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3]);
            out[n] = bfloat(q4_silu(tot * p.inv_hc));
        }
        return;
    }
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(x + 0L * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(x + 1L * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(x + 2L * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(x + 3L * long(p.K));
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + 4L * long(p.K));
    device const bfloat4* x5 = reinterpret_cast<device const bfloat4*>(x + 5L * long(p.K));
    device const bfloat4* x6 = reinterpret_cast<device const bfloat4*>(x + 6L * long(p.K));
    device const bfloat4* x7 = reinterpret_cast<device const bfloat4*>(x + 7L * long(p.K));
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
    if (T == 6u) {
        for (uint i = tid; i < k4; i += 128u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(x0[i])); a1 += dot(wf, float4(x1[i])); a2 += dot(wf, float4(x2[i]));
            a3 += dot(wf, float4(x3[i])); a4 += dot(wf, float4(x4[i])); a5 += dot(wf, float4(x5[i]));
        }
    } else if (T == 8u) {
        for (uint i = tid; i < k4; i += 128u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(x0[i])); a1 += dot(wf, float4(x1[i])); a2 += dot(wf, float4(x2[i])); a3 += dot(wf, float4(x3[i]));
            a4 += dot(wf, float4(x4[i])); a5 += dot(wf, float4(x5[i])); a6 += dot(wf, float4(x6[i])); a7 += dot(wf, float4(x7[i]));
        }
    } else {
        for (uint i = tid; i < k4; i += 128u) {
            float4 wf = float4(w4[i]);
            a0 += dot(wf, float4(x0[i]));
            if (T > 1u) a1 += dot(wf, float4(x1[i]));
            if (T > 2u) a2 += dot(wf, float4(x2[i]));
            if (T > 3u) a3 += dot(wf, float4(x3[i]));
            if (T > 4u) a4 += dot(wf, float4(x4[i]));
            if (T > 5u) a5 += dot(wf, float4(x5[i]));
            if (T > 6u) a6 += dot(wf, float4(x6[i]));
            if (T > 7u) a7 += dot(wf, float4(x7[i]));
        }
    }
    a0 = simd_sum(a0); if (lane == 0u) sm[0][sg_id] = a0;
    if (T > 1u) { a1 = simd_sum(a1); if (lane == 0u) sm[1][sg_id] = a1; }
    if (T > 2u) { a2 = simd_sum(a2); if (lane == 0u) sm[2][sg_id] = a2; }
    if (T > 3u) { a3 = simd_sum(a3); if (lane == 0u) sm[3][sg_id] = a3; }
    if (T > 4u) { a4 = simd_sum(a4); if (lane == 0u) sm[4][sg_id] = a4; }
    if (T > 5u) { a5 = simd_sum(a5); if (lane == 0u) sm[5][sg_id] = a5; }
    if (T > 6u) { a6 = simd_sum(a6); if (lane == 0u) sm[6][sg_id] = a6; }
    if (T > 7u) { a7 = simd_sum(a7); if (lane == 0u) sm[7][sg_id] = a7; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < T) {
        float tot = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
        out[long(tid) * long(p.N) + long(n)] = bfloat(q4_silu(tot * p.inv_hc));
    }
}


// ============================================================================
// Adaptive-Loop Sidecar kernels (PreFoldedFourStreamEntry, CrossPassMixer,
// 4-stream HC Syndrome L27 early exit, masked adaptive update)
// ============================================================================

struct Q4LoopEntryPrepParams {
    uint T;
    uint hc;
    uint H;
    float eps;
    uint mul_ref_rms;
};

// Grid: (T, hc, 1), TG: (256, 1, 1)
kernel void qwen4_loop_entry_prep_kernel(
    device const bfloat* anchor    [[buffer(0)]],
    device const bfloat* s_prev    [[buffer(1)]],
    device const float*  norm_s_w  [[buffer(2)]],
    device const float*  norm_a_w  [[buffer(3)]],
    device float*        cat_out   [[buffer(4)]], // [T, 2 * hc * H]
    device float*        s_hat_out [[buffer(5)]], // [T, hc * H]
    device float*        af_rms_out[[buffer(6)]], // [T, hc]
    constant Q4LoopEntryPrepParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint tok = tgid.x;
    uint c = tgid.y;
    if (tok >= p.T || c >= p.hc) return;

    uint SD = p.hc * p.H;
    long base = long(tok) * long(SD) + long(c) * long(p.H);
    uint w_base = c * p.H;

    float sq_s = 0.0f;
    float sq_a = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float sv = float(s_prev[base + long(d)]);
        float av = float(anchor[base + long(d)]);
        sq_s += sv * sv;
        sq_a += av * av;
    }
    sq_s = simd_sum(sq_s);
    sq_a = simd_sum(sq_a);
    threadgroup float sm_s[8];
    threadgroup float sm_a[8];
    if (lane == 0u) { sm_s[sg_id] = sq_s; sm_a[sg_id] = sq_a; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float ts = 0.0f, ta = 0.0f;
        for (uint i = 0u; i < 8u; ++i) { ts += sm_s[i]; ta += sm_a[i]; }
        sm_s[0] = rsqrt(ts / float(p.H) + p.eps);
        float a_mean = ta / float(p.H) + p.eps;
        sm_a[0] = rsqrt(a_mean);
        sm_a[1] = sqrt(a_mean);
        af_rms_out[long(tok) * long(p.hc) + long(c)] = sm_a[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_s = sm_s[0];
    float inv_a = sm_a[0];
    float af_rms = sm_a[1];

    long cat_ns_base = long(tok) * long(2u * SD) + long(c) * long(p.H);
    long cat_na_base = cat_ns_base + long(SD);

    float sq_ns = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float sv = float(s_prev[base + long(d)]);
        float av = float(anchor[base + long(d)]);
        float ns_v = sv * inv_s * norm_s_w[w_base + d];
        float na_v = av * inv_a * norm_a_w[w_base + d];
        cat_out[cat_ns_base + long(d)] = ns_v;
        cat_out[cat_na_base + long(d)] = na_v;
        sq_ns += ns_v * ns_v;
    }
    sq_ns = simd_sum(sq_ns);
    threadgroup float sm_ns[8];
    if (lane == 0u) sm_ns[sg_id] = sq_ns;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tns = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tns += sm_ns[i];
        float ns_rms = sqrt(tns / float(p.H) + p.eps);
        sm_ns[0] = (p.mul_ref_rms != 0u) ? af_rms : (af_rms / ns_rms);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float s_scale = sm_ns[0];
    for (uint d = tid; d < p.H; d += 256u) {
        float ns_v = cat_out[cat_ns_base + long(d)];
        s_hat_out[base + long(d)] = ns_v * s_scale;
    }
}

struct Q4LoopProjParams {
    uint T;
    uint N;
    uint K;
};

// Y[t, n] = sum_k X[t, k] * float(W[n, k]), X:[T,K] f32, W:[N,K] bf16, Y:[T,N] f32
// Grid: (N, (T + 7) / 8, 1), TG: (128, 1, 1)
kernel void qwen4_loop_bf16w_f32io_proj_kernel(
    device const float*  X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device float*        Y [[buffer(2)]],
    constant Q4LoopProjParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint n = tgid.x;
    uint t0 = tgid.y * 8u;
    if (n >= p.N || t0 >= p.T) return;
    uint nt = min(8u, p.T - t0);
    uint k4 = p.K >> 2;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(W + long(n) * long(p.K));
    threadgroup float sm[8][4];

    if (nt == 1u) {
        device const float4* x0 = reinterpret_cast<device const float4*>(X + long(t0) * long(p.K));
        float a0 = 0.0f;
        for (uint i = tid; i < k4; i += 128u) {
            a0 += dot(float4(w4[i]), x0[i]);
        }
        a0 = simd_sum(a0);
        if (lane == 0u) sm[0][sg_id] = a0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            Y[long(t0) * long(p.N) + long(n)] = (sm[0][0] + sm[0][1]) + (sm[0][2] + sm[0][3]);
        }
        return;
    }

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint i = tid; i < k4; i += 128u) {
        float4 wf = float4(w4[i]);
        for (uint b = 0u; b < nt; ++b) {
            device const float4* xb = reinterpret_cast<device const float4*>(X + long(t0 + b) * long(p.K));
            acc[b] += dot(wf, xb[i]);
        }
    }
    for (uint b = 0u; b < nt; ++b) {
        float s = simd_sum(acc[b]);
        if (lane == 0u) sm[b][sg_id] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        Y[long(t0 + tid) * long(p.N) + long(n)] = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
    }
}

struct Q4LoopCombineParams {
    uint T;
    uint hc;
    uint H;
    float eps;
    uint delta_rms_match;
};

// Grid: (T, hc, 1), TG: (256, 1, 1)
kernel void qwen4_loop_entry_combine_kernel(
    device const bfloat* anchor  [[buffer(0)]],
    device const float*  s_hat   [[buffer(1)]],
    device const float*  delta   [[buffer(2)]],
    device const float*  af_rms  [[buffer(3)]],
    device const float*  gs_tanh [[buffer(4)]],
    device const float*  gm_eff  [[buffer(5)]],
    device bfloat*       out     [[buffer(6)]],
    constant Q4LoopCombineParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint tok = tgid.x;
    uint c = tgid.y;
    if (tok >= p.T || c >= p.hc) return;

    uint SD = p.hc * p.H;
    long base = long(tok) * long(SD) + long(c) * long(p.H);
    uint w_base = c * p.H;

    float d_scale = 1.0f;
    if (p.delta_rms_match != 0u) {
        float sq_d = 0.0f;
        for (uint d = tid; d < p.H; d += 256u) {
            float dv = delta[base + long(d)];
            sq_d += dv * dv;
        }
        sq_d = simd_sum(sq_d);
        threadgroup float sm[8];
        if (lane == 0u) sm[sg_id] = sq_d;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float td = 0.0f;
            for (uint i = 0u; i < 8u; ++i) td += sm[i];
            float d_rms = sqrt(td / float(p.H) + p.eps);
            sm[0] = af_rms[long(tok) * long(p.hc) + long(c)] / d_rms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        d_scale = sm[0];
    }

    for (uint d = tid; d < p.H; d += 256u) {
        float av = float(anchor[base + long(d)]);
        float sh = s_hat[base + long(d)];
        float dv = delta[base + long(d)] * d_scale;
        float y = av + gs_tanh[w_base + d] * (sh - av) + gm_eff[w_base + d] * dv;
        out[base + long(d)] = bfloat(y);
    }
}

// Grid: (T, hc, 1), TG: (256, 1, 1)
kernel void qwen4_loop_mixer_norm_kernel(
    device const bfloat* m_prev [[buffer(0)]],
    device const float*  norm_w [[buffer(1)]],
    device float*        u_out  [[buffer(2)]],
    constant Q4LoopCombineParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint tok = tgid.x;
    uint c = tgid.y;
    if (tok >= p.T || c >= p.hc) return;

    uint SD = p.hc * p.H;
    long base = long(tok) * long(SD) + long(c) * long(p.H);
    uint w_base = c * p.H;

    float sq = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float v = float(m_prev[base + long(d)]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    threadgroup float sm[8];
    if (lane == 0u) sm[sg_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint i = 0u; i < 8u; ++i) t += sm[i];
        sm[0] = rsqrt(t / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint d = tid; d < p.H; d += 256u) {
        u_out[base + long(d)] = float(m_prev[base + long(d)]) * inv * norm_w[w_base + d];
    }
}

// Grid: (T, hc, 1), TG: (256, 1, 1) — updates x in-place
kernel void qwen4_loop_mixer_combine_kernel(
    device bfloat*       x      [[buffer(0)]],
    device const float*  delta  [[buffer(1)]],
    device const float*  g_eff  [[buffer(2)]],
    device const float*  dk_eff [[buffer(3)]],
    constant Q4LoopCombineParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint tok = tgid.x;
    uint c = tgid.y;
    if (tok >= p.T || c >= p.hc) return;

    uint SD = p.hc * p.H;
    long base = long(tok) * long(SD) + long(c) * long(p.H);
    uint w_base = c * p.H;

    float d_scale = 1.0f;
    if (p.delta_rms_match != 0u) {
        float sq_x = 0.0f, sq_d = 0.0f;
        for (uint d = tid; d < p.H; d += 256u) {
            float xv = float(x[base + long(d)]);
            float dv = delta[base + long(d)];
            sq_x += xv * xv;
            sq_d += dv * dv;
        }
        sq_x = simd_sum(sq_x);
        sq_d = simd_sum(sq_d);
        threadgroup float sm_x[8], sm_d[8];
        if (lane == 0u) { sm_x[sg_id] = sq_x; sm_d[sg_id] = sq_d; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tx = 0.0f, td = 0.0f;
            for (uint i = 0u; i < 8u; ++i) { tx += sm_x[i]; td += sm_d[i]; }
            sm_x[0] = sqrt(tx / float(p.H) + p.eps) / sqrt(td / float(p.H) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        d_scale = sm_x[0];
    }

    for (uint d = tid; d < p.H; d += 256u) {
        float xv = float(x[base + long(d)]);
        float dv = delta[base + long(d)] * d_scale;
        float y = xv + dk_eff[w_base + d] * xv + g_eff[w_base + d] * dv;
        x[base + long(d)] = bfloat(y);
    }
}

struct Q4LoopSyndromeParams {
    uint T;
    uint hc;
    uint H;
};

// Grid: (T, 1, 1), TG: (256, 1, 1)
kernel void qwen4_loop_hc_syndrome_kernel(
    device const bfloat* h        [[buffer(0)]],
    device float*        syndrome [[buffer(1)]],
    constant Q4LoopSyndromeParams& p [[buffer(2)]],
    uint tgid  [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    uint tok = tgid;
    if (tok >= p.T) return;
    uint SD = p.hc * p.H;
    long base = long(tok) * long(SD);

    threadgroup float inv_norm[8];
    threadgroup float sm[8];

    for (uint c = 0u; c < p.hc; ++c) {
        float sq = 0.0f;
        long cbase = base + long(c) * long(p.H);
        for (uint d = tid; d < p.H; d += 256u) {
            float v = float(h[cbase + long(d)]);
            sq += v * v;
        }
        sq = simd_sum(sq);
        if (lane == 0u) sm[sg_id] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float t = 0.0f;
            for (uint i = 0u; i < 8u; ++i) t += sm[i];
            inv_norm[c] = 1.0f / (sqrt(t) + 1e-8f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float sum_sq = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        float s = 0.0f;
        for (uint c = 0u; c < p.hc; ++c) {
            s += float(h[base + long(c) * long(p.H) + long(d)]) * inv_norm[c];
        }
        sum_sq += s * s;
    }
    sum_sq = simd_sum(sum_sq);
    if (lane == 0u) sm[sg_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sm[i];
        syndrome[tok] = float(p.hc) - tot / float(p.hc);
    }
}

struct Q4LoopMaskedCopyParams {
    uint T;
    uint SD;
};

// Grid: ((T * SD + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void qwen4_loop_masked_copy_kernel(
    device const bfloat*  src  [[buffer(0)]],
    device const uint8_t* mask [[buffer(1)]],
    device bfloat*        dst  [[buffer(2)]],
    constant Q4LoopMaskedCopyParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.T * p.SD;
    if (gid >= total) return;
    uint tok = gid / p.SD;
    if (mask[tok] != 0u) {
        dst[gid] = src[gid];
    }
}

struct Q4VisEmbedPosParams {
    uint gh;
    uint gw;
    uint pg;
    uint D;
};

struct Q4VisRopeParams {
    uint S;
    uint n_heads;
    uint head_dim;
    uint gw;
    float theta;
};

struct Q4VisBiasParams {
    uint S;
    uint D;
    uint has_bias;
};

struct Q4VisMergeParams {
    uint gh;
    uint gw;
    uint D;
};

kernel void qwen4_vision_embed_pos_kernel(
    device const bfloat* patch_proj  [[buffer(0)]],
    device const bfloat* patch_bias  [[buffer(1)]],
    device const bfloat* pos_emb     [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant Q4VisEmbedPosParams& p  [[buffer(4)]],
    uint2 gid                        [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint s = gid.y;
    uint N = p.gh * p.gw;
    if (d >= p.D || s >= N) return;

    uint py = s / p.gw;
    uint px = s % p.gw;
    float fy = (p.gh > 1u) ? (float(py) * float(p.pg - 1u) / float(p.gh - 1u)) : 0.0f;
    float fx = (p.gw > 1u) ? (float(px) * float(p.pg - 1u) / float(p.gw - 1u)) : 0.0f;

    uint y0 = uint(floor(fy));
    uint x0 = uint(floor(fx));
    uint y1 = min(y0 + 1u, p.pg - 1u);
    uint x1 = min(x0 + 1u, p.pg - 1u);
    float wy = fy - float(y0);
    float wx = fx - float(x0);

    float p00 = float(pos_emb[(long(y0) * long(p.pg) + long(x0)) * long(p.D) + long(d)]);
    float p01 = float(pos_emb[(long(y0) * long(p.pg) + long(x1)) * long(p.D) + long(d)]);
    float p10 = float(pos_emb[(long(y1) * long(p.pg) + long(x0)) * long(p.D) + long(d)]);
    float p11 = float(pos_emb[(long(y1) * long(p.pg) + long(x1)) * long(p.D) + long(d)]);
    float pe = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) + wy * ((1.0f - wx) * p10 + wx * p11);

    long idx = long(s) * long(p.D) + long(d);
    out[idx] = bfloat(float(patch_proj[idx]) + float(patch_bias[d]) + pe);
}

kernel void qwen4_vision_add_bias_rope_kernel(
    device bfloat* qk            [[buffer(0)]],
    device const bfloat* bias    [[buffer(1)]],
    constant Q4VisRopeParams& p  [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint half_hd = p.head_dim >> 1;
    uint total_pairs = p.n_heads * half_hd;
    uint p_idx = gid.x;
    uint s = gid.y;
    if (p_idx >= total_pairs || s >= p.S) return;

    uint h = p_idx / half_hd;
    uint pair = p_idx % half_hd;
    uint D = p.n_heads * p.head_dim;
    uint d0 = h * p.head_dim + pair;
    uint d1 = d0 + half_hd;

    long base = long(s) * long(D);
    float x0 = float(qk[base + long(d0)]) + float(bias[d0]);
    float x1 = float(qk[base + long(d1)]) + float(bias[d1]);

    uint py = s / p.gw;
    uint px = s % p.gw;
    uint quarter = p.head_dim >> 2;
    uint fidx = (pair < quarter) ? pair : (pair - quarter);
    float pos = (pair < quarter) ? float(py) : float(px);
    float inv_freq = pow(p.theta, -2.0f * float(fidx) / float(half_hd));
    float angle = pos * inv_freq;
    float c = cos(angle);
    float sn = sin(angle);

    qk[base + long(d0)] = bfloat(x0 * c - x1 * sn);
    qk[base + long(d1)] = bfloat(x1 * c + x0 * sn);
}

kernel void qwen4_vision_bias_residual_kernel(
    device bfloat* resid         [[buffer(0)]],
    device const bfloat* proj    [[buffer(1)]],
    device const bfloat* bias    [[buffer(2)]],
    constant Q4VisBiasParams& p  [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    long idx = long(s) * long(p.D) + long(d);
    resid[idx] = bfloat(float(resid[idx]) + float(proj[idx]) + float(bias[d]));
}

kernel void qwen4_vision_bias_gelu_tanh_kernel(
    device bfloat* x             [[buffer(0)]],
    device const bfloat* bias    [[buffer(1)]],
    constant Q4VisBiasParams& p  [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint s = gid.y;
    if (d >= p.D || s >= p.S) return;
    long idx = long(s) * long(p.D) + long(d);
    float v = float(x[idx]) + ((p.has_bias != 0u) ? float(bias[d]) : 0.0f);
    float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    float g = 0.5f * v * (1.0f + tanh(inner));
    x[idx] = bfloat(g);
}

kernel void qwen4_vision_spatial_merge_kernel(
    device const bfloat* hidden  [[buffer(0)]],
    device bfloat* merged        [[buffer(1)]],
    constant Q4VisMergeParams& p [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint out_d = gid.x;
    uint m_idx = gid.y;
    uint M = p.gh * p.gw;
    if (out_d >= 4u * p.D || m_idx >= M) return;

    uint gy = m_idx / p.gw;
    uint gx = m_idx % p.gw;
    uint sub = out_d / p.D;
    uint d = out_d % p.D;
    uint dy = sub >> 1;
    uint dx = sub & 1u;
    uint src_tok = (gy * 2u + dy) * (p.gw * 2u) + (gx * 2u + dx);
    merged[long(m_idx) * long(4u * p.D) + long(out_d)] = hidden[long(src_tok) * long(p.D) + long(d)];
}

struct Q4AttnQkPrepMRoPEParams {
    uint T;
    uint start_pos;
    uint Hq;
    uint Hkv;
    uint head_dim;
    uint rotary_dim;
    float rope_theta;
    float eps;
    int mrope_prompt_len;
    int mrope_delta;
};

kernel void qwen4_attn_qk_prep_mrope_kernel(
    device const bfloat* q_proj_out      [[buffer(0)]],
    device const bfloat* k_in            [[buffer(1)]],
    device const bfloat* v_in            [[buffer(2)]],
    device const bfloat* q_norm_w        [[buffer(3)]],
    device const bfloat* k_norm_w        [[buffer(4)]],
    device bfloat* q_out                 [[buffer(5)]],
    device bfloat* gate_out              [[buffer(6)]],
    device bfloat* k_cache               [[buffer(7)]],
    device bfloat* v_cache               [[buffer(8)]],
    device const int* mrope_pos          [[buffer(9)]],
    constant Q4AttnQkPrepMRoPEParams& p  [[buffer(10)]],
    uint2 tgid                           [[threadgroup_position_in_grid]],
    uint d                               [[thread_index_in_threadgroup]],
    uint2 tg_size2                       [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint t = tgid.x;
    uint h = tgid.y;
    uint pos = p.start_pos + t;
    threadgroup float smem[32];
    threadgroup float s_buf[256];

    if (h < p.Hq) {
        long in_base = (long(t) * long(p.Hq) + long(h)) * long(2u * p.head_dim);
        long out_base = (long(t) * long(p.Hq) + long(h)) * long(p.head_dim);
        float qv = float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + p.head_dim + d];
        float ss = q4_tg_reduce_sum(qv * qv, d, tg_size, smem);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        s_buf[d] = qv * inv * (1.0f + float(q_norm_w[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r = p.rotary_dim >> 1;
        if (d < half_r) {
            int rpos = (int(pos) < p.mrope_prompt_len)
                ? mrope_pos[int(pos) * 3 + int(d % 3u)]
                : (int(pos) + p.mrope_delta);
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, uint(max(0, rpos)), p.rotary_dim, p.rope_theta);
            q_out[out_base + d] = bfloat(x0);
            q_out[out_base + d + half_r] = bfloat(x1);
        } else if (d >= p.rotary_dim) {
            q_out[out_base + d] = bfloat(s_buf[d]);
        }
    } else {
        uint kh = h - p.Hq;
        long in_base = (long(t) * long(p.Hkv) + long(kh)) * long(p.head_dim);
        long cache_base = (long(pos) * long(p.Hkv) + long(kh)) * long(p.head_dim);
        v_cache[cache_base + d] = v_in[in_base + d];
        float kv = float(k_in[in_base + d]);
        float ss = q4_tg_reduce_sum(kv * kv, d, tg_size, smem);
        float inv = rsqrt(ss / float(p.head_dim) + p.eps);
        s_buf[d] = kv * inv * (1.0f + float(k_norm_w[d]));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint half_r = p.rotary_dim >> 1;
        if (d < half_r) {
            int rpos = (int(pos) < p.mrope_prompt_len)
                ? mrope_pos[int(pos) * 3 + int(d % 3u)]
                : (int(pos) + p.mrope_delta);
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, uint(max(0, rpos)), p.rotary_dim, p.rope_theta);
            k_cache[cache_base + d] = bfloat(x0);
            k_cache[cache_base + d + half_r] = bfloat(x1);
        } else if (d >= p.rotary_dim) {
            k_cache[cache_base + d] = bfloat(s_buf[d]);
        }
    }
}
