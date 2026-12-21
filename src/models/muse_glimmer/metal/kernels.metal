#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

constant float kMgE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant half kMgE2M1LutH[16] = {
     0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h
};

constant float kMgE4M3Lut[256] = {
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

struct MgEmbedParams {
    uint32_t T;
    uint32_t D;
    uint32_t vocab_size;
    float gscale;
    float eps;
};

struct MgRmsNormParams {
    uint32_t rows;
    uint32_t D;
    float eps;
    uint32_t centered;
    uint32_t has_weight;
};

struct MgPostNormResParams {
    uint32_t rows;
    uint32_t D;
    float post_eps;
    float next_eps;
    uint32_t next_centered;
};

struct MgNvfp4GemvParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    float gscale;
};

struct MgNvfp4QkvgParams {
    uint32_t M;
    uint32_t K;
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t Ng;
    float gsq;
    float gsk;
    float gsv;
    float gsg;
};

struct MgNvfp4GateUpParams {
    uint32_t M;
    uint32_t inter;
    uint32_t K;
    float gsg;
    float gsu;
};

struct MgSwigluParams {
    uint32_t n;
};

struct MgQkRopeParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t slot_id;
    uint64_t slot_stride;
    float rope_theta;
    float eps;
    float qk_scale;
};

struct MgAttnParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint64_t slot_stride;
};

struct MgAttnSplitKParams {
    uint32_t T;
    uint32_t start_pos;
    uint32_t Hq;
    uint32_t Hkv;
    uint32_t HD;
    uint32_t kv_cap;
    uint32_t sliding_window;
    uint32_t slot_id;
    uint64_t slot_stride;
    uint32_t num_splits;
};

struct MgLmHeadParams {
    uint32_t M;
    uint32_t V;
    uint32_t K;
    float gscale;
    float out_mult;
    float softcap;
};

struct MgArgmaxParams {
    uint32_t B;
    uint32_t V;
};

inline float mg_tg_sum(float v, threadgroup float* smem, uint sg_id, uint lane, uint n_sgs) {
    v = simd_sum(v);
    if (lane == 0u) smem[sg_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg_id == 0u) {
        total = (lane < n_sgs) ? smem[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0u) smem[0] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

inline float mg_dot16(uint w0, uint w1, float4 x0, float4 x1, float4 x2, float4 x3) {
    float4 f0 = float4(kMgE2M1Lut[w0 & 0xFu],         kMgE2M1Lut[(w0 >> 4u) & 0xFu],
                       kMgE2M1Lut[(w0 >> 8u) & 0xFu],  kMgE2M1Lut[(w0 >> 12u) & 0xFu]);
    float4 f1 = float4(kMgE2M1Lut[(w0 >> 16u) & 0xFu], kMgE2M1Lut[(w0 >> 20u) & 0xFu],
                       kMgE2M1Lut[(w0 >> 24u) & 0xFu], kMgE2M1Lut[(w0 >> 28u) & 0xFu]);
    float4 f2 = float4(kMgE2M1Lut[w1 & 0xFu],         kMgE2M1Lut[(w1 >> 4u) & 0xFu],
                       kMgE2M1Lut[(w1 >> 8u) & 0xFu],  kMgE2M1Lut[(w1 >> 12u) & 0xFu]);
    float4 f3 = float4(kMgE2M1Lut[(w1 >> 16u) & 0xFu], kMgE2M1Lut[(w1 >> 20u) & 0xFu],
                       kMgE2M1Lut[(w1 >> 24u) & 0xFu], kMgE2M1Lut[(w1 >> 28u) & 0xFu]);
    return dot(f0, x0) + dot(f1, x1) + dot(f2, x2) + dot(f3, x3);
}

inline void mg_unpack16_h(uint w0, uint w1,
                          thread half4& f0, thread half4& f1,
                          thread half4& f2, thread half4& f3) {
    f0 = half4(kMgE2M1LutH[w0 & 0xFu],         kMgE2M1LutH[(w0 >> 4u) & 0xFu],
               kMgE2M1LutH[(w0 >> 8u) & 0xFu],  kMgE2M1LutH[(w0 >> 12u) & 0xFu]);
    f1 = half4(kMgE2M1LutH[(w0 >> 16u) & 0xFu], kMgE2M1LutH[(w0 >> 20u) & 0xFu],
               kMgE2M1LutH[(w0 >> 24u) & 0xFu], kMgE2M1LutH[(w0 >> 28u) & 0xFu]);
    f2 = half4(kMgE2M1LutH[w1 & 0xFu],         kMgE2M1LutH[(w1 >> 4u) & 0xFu],
               kMgE2M1LutH[(w1 >> 8u) & 0xFu],  kMgE2M1LutH[(w1 >> 12u) & 0xFu]);
    f3 = half4(kMgE2M1LutH[(w1 >> 16u) & 0xFu], kMgE2M1LutH[(w1 >> 20u) & 0xFu],
               kMgE2M1LutH[(w1 >> 24u) & 0xFu], kMgE2M1LutH[(w1 >> 28u) & 0xFu]);
}

inline void mg_unpack16_scaled(uint w0, uint w1, float sc,
                               thread float4& f0, thread float4& f1,
                               thread float4& f2, thread float4& f3) {
    f0 = float4(kMgE2M1Lut[w0 & 0xFu],         kMgE2M1Lut[(w0 >> 4u) & 0xFu],
                kMgE2M1Lut[(w0 >> 8u) & 0xFu],  kMgE2M1Lut[(w0 >> 12u) & 0xFu]) * sc;
    f1 = float4(kMgE2M1Lut[(w0 >> 16u) & 0xFu], kMgE2M1Lut[(w0 >> 20u) & 0xFu],
                kMgE2M1Lut[(w0 >> 24u) & 0xFu], kMgE2M1Lut[(w0 >> 28u) & 0xFu]) * sc;
    f2 = float4(kMgE2M1Lut[w1 & 0xFu],         kMgE2M1Lut[(w1 >> 4u) & 0xFu],
                kMgE2M1Lut[(w1 >> 8u) & 0xFu],  kMgE2M1Lut[(w1 >> 12u) & 0xFu]) * sc;
    f3 = float4(kMgE2M1Lut[(w1 >> 16u) & 0xFu], kMgE2M1Lut[(w1 >> 20u) & 0xFu],
                kMgE2M1Lut[(w1 >> 24u) & 0xFu], kMgE2M1Lut[(w1 >> 28u) & 0xFu]) * sc;
}

kernel void mg_embed_norm_nvfp4(
    device const int32_t* tokens [[buffer(0)]],
    device const uchar* w_fp4    [[buffer(1)]],
    device const uchar* w_sc     [[buffer(2)]],
    device bfloat* out           [[buffer(3)]],
    constant MgEmbedParams& p    [[buffer(4)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint tpg                     [[threads_per_threadgroup]])
{
    if (tgid >= p.T) return;
    int32_t tok = tokens[tgid];
    if (tok < 0 || uint32_t(tok) >= p.vocab_size) tok = 0;

    device const uint2* row_fp4 = reinterpret_cast<device const uint2*>(
        w_fp4 + ulong(tok) * ulong(p.D >> 1u));
    device const uchar* row_sc = w_sc + ulong(tok) * ulong(p.D >> 4u);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out + ulong(tgid) * ulong(p.D));

    uint n_blks = p.D >> 4u;
    float ss = 0.0f;
    for (uint b = tid; b < n_blks; b += tpg) {
        float sc = kMgE4M3Lut[row_sc[b]] * p.gscale;
        uint2 bw = row_fp4[b];
        float4 f0, f1, f2, f3;
        mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
        ss += dot(f0, f0) + dot(f1, f1) + dot(f2, f2) + dot(f3, f3);
        out4[b * 4u + 0u] = bfloat4(f0);
        out4[b * 4u + 1u] = bfloat4(f1);
        out4[b * 4u + 2u] = bfloat4(f2);
        out4[b * 4u + 3u] = bfloat4(f3);
    }
    if (p.eps < 0.0f) return;

    threadgroup float smem[32];
    float total_ss = mg_tg_sum(ss, smem, sg_id, lane, tpg >> 5u);
    float inv_rms = rsqrt(total_ss / float(p.D) + p.eps);
    uint n_vec = p.D >> 2u;
    for (uint i = tid; i < n_vec; i += tpg) {
        out4[i] = bfloat4(float4(out4[i]) * inv_rms);
    }
}

kernel void mg_rmsnorm(
    device const bfloat* x       [[buffer(0)]],
    device const bfloat* w       [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant MgRmsNormParams& p  [[buffer(3)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint sg_id                   [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]],
    uint tpg                     [[threads_per_threadgroup]])
{
    if (tgid >= p.rows) return;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + ulong(tgid) * ulong(p.D));
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + ulong(tgid) * ulong(p.D));
    uint n4 = p.D >> 2u;

    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 xv = float4(x4[i]);
        ss += dot(xv, xv);
    }
    threadgroup float smem[32];
    float total_ss = mg_tg_sum(ss, smem, sg_id, lane, tpg >> 5u);
    float inv_rms = rsqrt(total_ss / float(p.D) + p.eps);

    if (p.has_weight != 0u) {
        device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w);
        float bias = (p.centered != 0u) ? 1.0f : 0.0f;
        for (uint i = tid; i < n4; i += tpg) {
            float4 xv = float4(x4[i]);
            float4 wv = float4(w4[i]) + bias;
            o4[i] = bfloat4(xv * inv_rms * wv);
        }
    } else {
        for (uint i = tid; i < n4; i += tpg) {
            o4[i] = bfloat4(float4(x4[i]) * inv_rms);
        }
    }
}

kernel void mg_centered_rmsnorm_residual_add(
    device const bfloat* sub_out     [[buffer(0)]],
    device const bfloat* w           [[buffer(1)]],
    device bfloat* residual          [[buffer(2)]],
    constant MgPostNormResParams& p  [[buffer(3)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tpg                         [[threads_per_threadgroup]])
{
    if (tgid >= p.rows) return;
    device const bfloat4* s4 = reinterpret_cast<device const bfloat4*>(sub_out + ulong(tgid) * ulong(p.D));
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w);
    device bfloat4* r4 = reinterpret_cast<device bfloat4*>(residual + ulong(tgid) * ulong(p.D));
    uint n4 = p.D >> 2u;

    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 sv = float4(s4[i]);
        ss += dot(sv, sv);
    }
    threadgroup float smem[32];
    float total_ss = mg_tg_sum(ss, smem, sg_id, lane, tpg >> 5u);
    float inv_rms = rsqrt(total_ss / float(p.D) + p.post_eps);

    for (uint i = tid; i < n4; i += tpg) {
        float4 sv = float4(s4[i]);
        float4 wv = float4(w4[i]) + 1.0f;
        float4 rv = float4(r4[i]);
        r4[i] = bfloat4(rv + sv * inv_rms * wv);
    }
}

kernel void mg_post_norm_res_pre_norm(
    device const bfloat* sub_out     [[buffer(0)]],
    device const bfloat* post_w      [[buffer(1)]],
    device bfloat* residual          [[buffer(2)]],
    device const bfloat* next_w      [[buffer(3)]],
    device bfloat* next_norm_out     [[buffer(4)]],
    constant MgPostNormResParams& p  [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint tpg                         [[threads_per_threadgroup]])
{
    if (tgid >= p.rows) return;
    device const bfloat4* s4 = reinterpret_cast<device const bfloat4*>(sub_out + ulong(tgid) * ulong(p.D));
    device const bfloat4* pw4 = reinterpret_cast<device const bfloat4*>(post_w);
    device const bfloat4* nw4 = reinterpret_cast<device const bfloat4*>(next_w);
    device bfloat4* r4 = reinterpret_cast<device bfloat4*>(residual + ulong(tgid) * ulong(p.D));
    device bfloat4* n4_out = reinterpret_cast<device bfloat4*>(next_norm_out + ulong(tgid) * ulong(p.D));
    uint n4 = p.D >> 2u;
    threadgroup float smem[32];

    if (n4 <= 4u * tpg) {
        float4 sv_reg[4];
        float ss1 = 0.0f;
        uint c = 0u;
        for (uint i = tid; i < n4; i += tpg) {
            float4 sv = float4(s4[i]);
            sv_reg[c++] = sv;
            ss1 += dot(sv, sv);
        }
        float total_ss1 = mg_tg_sum(ss1, smem, sg_id, lane, tpg >> 5u);
        float inv_rms1 = rsqrt(total_ss1 / float(p.D) + p.post_eps);

        float4 uf_reg[4];
        float ss2 = 0.0f;
        c = 0u;
        for (uint i = tid; i < n4; i += tpg) {
            float4 pw = float4(pw4[i]) + 1.0f;
            float4 rv = float4(r4[i]);
            bfloat4 updated = bfloat4(rv + sv_reg[c] * inv_rms1 * pw);
            r4[i] = updated;
            float4 uf = float4(updated);
            uf_reg[c++] = uf;
            ss2 += dot(uf, uf);
        }
        float total_ss2 = mg_tg_sum(ss2, smem, sg_id, lane, tpg >> 5u);
        float inv_rms2 = rsqrt(total_ss2 / float(p.D) + p.next_eps);
        float bias = (p.next_centered != 0u) ? 1.0f : 0.0f;

        c = 0u;
        for (uint i = tid; i < n4; i += tpg) {
            float4 nw = float4(nw4[i]) + bias;
            n4_out[i] = bfloat4(uf_reg[c++] * inv_rms2 * nw);
        }
        return;
    }

    float ss1 = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 sv = float4(s4[i]);
        ss1 += dot(sv, sv);
    }
    float total_ss1 = mg_tg_sum(ss1, smem, sg_id, lane, tpg >> 5u);
    float inv_rms1 = rsqrt(total_ss1 / float(p.D) + p.post_eps);

    float ss2 = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 sv = float4(s4[i]);
        float4 pw = float4(pw4[i]) + 1.0f;
        float4 rv = float4(r4[i]);
        bfloat4 updated = bfloat4(rv + sv * inv_rms1 * pw);
        r4[i] = updated;
        float4 uf = float4(updated);
        ss2 += dot(uf, uf);
    }
    float total_ss2 = mg_tg_sum(ss2, smem, sg_id, lane, tpg >> 5u);
    float inv_rms2 = rsqrt(total_ss2 / float(p.D) + p.next_eps);
    float bias = (p.next_centered != 0u) ? 1.0f : 0.0f;

    for (uint i = tid; i < n4; i += tpg) {
        float4 uf = float4(r4[i]);
        float4 nw = float4(nw4[i]) + bias;
        n4_out[i] = bfloat4(uf * inv_rms2 * nw);
    }
}

kernel void mg_nvfp4_gemv_t1(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg_id) * 2u;
    uint row1 = row0 + 1u;
    if (row0 >= p.N) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    bool ok1 = row1 < p.N;

    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0) * w_stride);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(w_sc + ulong(row0) * sc_stride);
    device const uint4* w1 = ok1 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row1) * w_stride) : w0;
    device const ushort* s1 = ok1 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row1) * sc_stride) : s0;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        uint4 q0 = w0[pr];
        ushort sc0 = s0[pr];
        uint4 q1 = ok1 ? w1[pr] : uint4(0u);
        ushort sc1 = ok1 ? s1[pr] : 0u;

        float4 xv0 = float4(x4[xb + 0u]);
        float4 xv1 = float4(x4[xb + 1u]);
        float4 xv2 = float4(x4[xb + 2u]);
        float4 xv3 = float4(x4[xb + 3u]);
        sum0 = fma(mg_dot16(q0.x, q0.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc0 & 0xFFu], sum0);
        if (ok1) sum1 = fma(mg_dot16(q1.x, q1.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc1 & 0xFFu], sum1);

        xv0 = float4(x4[xb + 4u]);
        xv1 = float4(x4[xb + 5u]);
        xv2 = float4(x4[xb + 6u]);
        xv3 = float4(x4[xb + 7u]);
        sum0 = fma(mg_dot16(q0.z, q0.w, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc0 >> 8u], sum0);
        if (ok1) sum1 = fma(mg_dot16(q1.z, q1.w, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc1 >> 8u], sum1);
    }

    sum0 = simd_sum(sum0) * p.gscale;
    if (lane == 0u) y[row0] = bfloat(sum0);
    if (ok1) {
        sum1 = simd_sum(sum1) * p.gscale;
        if (lane == 0u) y[row1] = bfloat(sum1);
    }
}

constant uint kMgMultiM [[function_constant(0)]];

inline float4 mg_unpack4(uint w16, float sc) {
    return float4(kMgE2M1Lut[w16 & 0xFu],         kMgE2M1Lut[(w16 >> 4u) & 0xFu],
                  kMgE2M1Lut[(w16 >> 8u) & 0xFu], kMgE2M1Lut[(w16 >> 12u) & 0xFu]) * sc;
}

inline void mg_dot4_multi_m(
    uint w16, float sc,
    device const bfloat* x, ulong K_u, ulong oq,
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7)
{
    float4 fv = mg_unpack4(w16, sc);
    s0 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + oq)));
    if (kMgMultiM > 1u) s1 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + K_u + oq)));
    if (kMgMultiM > 2u) s2 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 2u * K_u + oq)));
    if (kMgMultiM > 3u) s3 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 3u * K_u + oq)));
    if (kMgMultiM > 4u) s4 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 4u * K_u + oq)));
    if (kMgMultiM > 5u) s5 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 5u * K_u + oq)));
    if (kMgMultiM > 6u) s6 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 6u * K_u + oq)));
    if (kMgMultiM > 7u) s7 += dot(fv, float4(*reinterpret_cast<device const bfloat4*>(x + 7u * K_u + oq)));
}

inline void mg_dot16_multi_m(
    uint w0, uint w1, float sc,
    device const bfloat* x, ulong K_u, ulong off,
    thread float& s0, thread float& s1, thread float& s2, thread float& s3,
    thread float& s4, thread float& s5, thread float& s6, thread float& s7)
{
    mg_dot4_multi_m(w0 & 0xFFFFu, sc, x, K_u, off + 0u,  s0, s1, s2, s3, s4, s5, s6, s7);
    mg_dot4_multi_m(w0 >> 16u,    sc, x, K_u, off + 4u,  s0, s1, s2, s3, s4, s5, s6, s7);
    mg_dot4_multi_m(w1 & 0xFFFFu, sc, x, K_u, off + 8u,  s0, s1, s2, s3, s4, s5, s6, s7);
    mg_dot4_multi_m(w1 >> 16u,    sc, x, K_u, off + 12u, s0, s1, s2, s3, s4, s5, s6, s7);
}

kernel void mg_nvfp4_gemv_multi_m(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg_id;
    if (row >= p.N) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row) * w_stride);
    device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(row) * sc_stride);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    uint n_pairs = p.K >> 5u;
    ulong K_u = ulong(p.K);
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint4 qw = wr[pr];
        ushort sp = sr[pr];
        ulong off0 = ulong(pr) * 32u;
        mg_dot16_multi_m(qw.x, qw.y, kMgE4M3Lut[sp & 0xFFu], x, K_u, off0, s0, s1, s2, s3, s4, s5, s6, s7);
        mg_dot16_multi_m(qw.z, qw.w, kMgE4M3Lut[sp >> 8u], x, K_u, off0 + 16u, s0, s1, s2, s3, s4, s5, s6, s7);
    }

    ulong N_u = ulong(p.N);
    s0 = simd_sum(s0) * p.gscale; if (lane == 0u) y[row] = bfloat(s0);
    if (kMgMultiM > 1u) { s1 = simd_sum(s1) * p.gscale; if (lane == 0u) y[N_u + row] = bfloat(s1); }
    if (kMgMultiM > 2u) { s2 = simd_sum(s2) * p.gscale; if (lane == 0u) y[2u * N_u + row] = bfloat(s2); }
    if (kMgMultiM > 3u) { s3 = simd_sum(s3) * p.gscale; if (lane == 0u) y[3u * N_u + row] = bfloat(s3); }
    if (kMgMultiM > 4u) { s4 = simd_sum(s4) * p.gscale; if (lane == 0u) y[4u * N_u + row] = bfloat(s4); }
    if (kMgMultiM > 5u) { s5 = simd_sum(s5) * p.gscale; if (lane == 0u) y[5u * N_u + row] = bfloat(s5); }
    if (kMgMultiM > 6u) { s6 = simd_sum(s6) * p.gscale; if (lane == 0u) y[6u * N_u + row] = bfloat(s6); }
    if (kMgMultiM > 7u) { s7 = simd_sum(s7) * p.gscale; if (lane == 0u) y[7u * N_u + row] = bfloat(s7); }
}

kernel void mg_nvfp4_gemv_qkvg_t1(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device bfloat* yq                [[buffer(3)]],
    device const uchar* wk_fp4       [[buffer(4)]],
    device const uchar* wk_sc        [[buffer(5)]],
    device bfloat* yk                [[buffer(6)]],
    device const uchar* wv_fp4       [[buffer(7)]],
    device const uchar* wv_sc        [[buffer(8)]],
    device bfloat* yv                [[buffer(9)]],
    device const uchar* wg_fp4       [[buffer(10)]],
    device const uchar* wg_sc        [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    constant MgNvfp4QkvgParams& p    [[buffer(13)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint total_N = p.Nq + p.Nk + p.Nv + p.Ng;
    uint gr0 = (tgid * 4u + sg_id) * 2u;
    uint gr1 = gr0 + 1u;
    if (gr0 >= total_N) return;

    device const uchar* wf0 = nullptr; device const uchar* ws0 = nullptr;
    device bfloat* yd0 = nullptr; float gs0 = 0.0f; uint lr0 = 0u;
    if (gr0 < p.Nq) {
        wf0 = wq_fp4; ws0 = wq_sc; yd0 = yq; gs0 = p.gsq; lr0 = gr0;
    } else if (gr0 < p.Nq + p.Nk) {
        wf0 = wk_fp4; ws0 = wk_sc; yd0 = yk; gs0 = p.gsk; lr0 = gr0 - p.Nq;
    } else if (gr0 < p.Nq + p.Nk + p.Nv) {
        wf0 = wv_fp4; ws0 = wv_sc; yd0 = yv; gs0 = p.gsv; lr0 = gr0 - p.Nq - p.Nk;
    } else {
        wf0 = wg_fp4; ws0 = wg_sc; yd0 = yg; gs0 = p.gsg; lr0 = gr0 - p.Nq - p.Nk - p.Nv;
    }

    bool ok1 = gr1 < total_N;
    device const uchar* wf1 = wf0; device const uchar* ws1 = ws0;
    device bfloat* yd1 = yd0; float gs1 = gs0; uint lr1 = lr0;
    if (ok1) {
        if (gr1 < p.Nq) {
            wf1 = wq_fp4; ws1 = wq_sc; yd1 = yq; gs1 = p.gsq; lr1 = gr1;
        } else if (gr1 < p.Nq + p.Nk) {
            wf1 = wk_fp4; ws1 = wk_sc; yd1 = yk; gs1 = p.gsk; lr1 = gr1 - p.Nq;
        } else if (gr1 < p.Nq + p.Nk + p.Nv) {
            wf1 = wv_fp4; ws1 = wv_sc; yd1 = yv; gs1 = p.gsv; lr1 = gr1 - p.Nq - p.Nk;
        } else {
            wf1 = wg_fp4; ws1 = wg_sc; yd1 = yg; gs1 = p.gsg; lr1 = gr1 - p.Nq - p.Nk - p.Nv;
        }
    }

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* w0 = reinterpret_cast<device const uint4*>(wf0 + ulong(lr0) * w_stride);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(ws0 + ulong(lr0) * sc_stride);
    device const uint4* w1 = reinterpret_cast<device const uint4*>(wf1 + ulong(lr1) * w_stride);
    device const ushort* s1 = reinterpret_cast<device const ushort*>(ws1 + ulong(lr1) * sc_stride);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        float4 xv0 = float4(x4[xb + 0u]);
        float4 xv1 = float4(x4[xb + 1u]);
        float4 xv2 = float4(x4[xb + 2u]);
        float4 xv3 = float4(x4[xb + 3u]);
        float4 xv4 = float4(x4[xb + 4u]);
        float4 xv5 = float4(x4[xb + 5u]);
        float4 xv6 = float4(x4[xb + 6u]);
        float4 xv7 = float4(x4[xb + 7u]);

        uint4 q0 = w0[pr];
        ushort sc0 = s0[pr];
        sum0 = fma(mg_dot16(q0.x, q0.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc0 & 0xFFu], sum0);
        sum0 = fma(mg_dot16(q0.z, q0.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc0 >> 8u], sum0);

        if (ok1) {
            uint4 q1 = w1[pr];
            ushort sc1 = s1[pr];
            sum1 = fma(mg_dot16(q1.x, q1.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc1 & 0xFFu], sum1);
            sum1 = fma(mg_dot16(q1.z, q1.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc1 >> 8u], sum1);
        }
    }

    sum0 = simd_sum(sum0) * gs0;
    if (lane == 0u) yd0[lr0] = bfloat(sum0);
    if (ok1) {
        sum1 = simd_sum(sum1) * gs1;
        if (lane == 0u) yd1[lr1] = bfloat(sum1);
    }
}

kernel void mg_nvfp4_gemv_qkvg_multi_m(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device bfloat* yq                [[buffer(3)]],
    device const uchar* wk_fp4       [[buffer(4)]],
    device const uchar* wk_sc        [[buffer(5)]],
    device bfloat* yk                [[buffer(6)]],
    device const uchar* wv_fp4       [[buffer(7)]],
    device const uchar* wv_sc        [[buffer(8)]],
    device bfloat* yv                [[buffer(9)]],
    device const uchar* wg_fp4       [[buffer(10)]],
    device const uchar* wg_sc        [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    constant MgNvfp4QkvgParams& p    [[buffer(13)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint total_N = p.Nq + p.Nk + p.Nv + p.Ng;
    uint gr = tgid * 4u + sg_id;
    if (gr >= total_N) return;

    device const uchar* wf; device const uchar* ws;
    device bfloat* yd; float gs; uint lr; uint lN;
    if (gr < p.Nq) {
        wf = wq_fp4; ws = wq_sc; yd = yq; gs = p.gsq; lr = gr; lN = p.Nq;
    } else if (gr < p.Nq + p.Nk) {
        wf = wk_fp4; ws = wk_sc; yd = yk; gs = p.gsk; lr = gr - p.Nq; lN = p.Nk;
    } else if (gr < p.Nq + p.Nk + p.Nv) {
        wf = wv_fp4; ws = wv_sc; yd = yv; gs = p.gsv; lr = gr - p.Nq - p.Nk; lN = p.Nv;
    } else {
        wf = wg_fp4; ws = wg_sc; yd = yg; gs = p.gsg; lr = gr - p.Nq - p.Nk - p.Nv; lN = p.Ng;
    }

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wr = reinterpret_cast<device const uint4*>(wf + ulong(lr) * w_stride);
    device const ushort* sr = reinterpret_cast<device const ushort*>(ws + ulong(lr) * sc_stride);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    uint n_pairs = p.K >> 5u;
    ulong K_u = ulong(p.K);
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint4 qw = wr[pr];
        ushort sp = sr[pr];
        ulong off0 = ulong(pr) * 32u;
        mg_dot16_multi_m(qw.x, qw.y, kMgE4M3Lut[sp & 0xFFu], x, K_u, off0, s0, s1, s2, s3, s4, s5, s6, s7);
        mg_dot16_multi_m(qw.z, qw.w, kMgE4M3Lut[sp >> 8u], x, K_u, off0 + 16u, s0, s1, s2, s3, s4, s5, s6, s7);
    }

    ulong lN_u = ulong(lN);
    s0 = simd_sum(s0) * gs; if (lane == 0u) yd[lr] = bfloat(s0);
    if (kMgMultiM > 1u) { s1 = simd_sum(s1) * gs; if (lane == 0u) yd[lN_u + lr] = bfloat(s1); }
    if (kMgMultiM > 2u) { s2 = simd_sum(s2) * gs; if (lane == 0u) yd[2u * lN_u + lr] = bfloat(s2); }
    if (kMgMultiM > 3u) { s3 = simd_sum(s3) * gs; if (lane == 0u) yd[3u * lN_u + lr] = bfloat(s3); }
    if (kMgMultiM > 4u) { s4 = simd_sum(s4) * gs; if (lane == 0u) yd[4u * lN_u + lr] = bfloat(s4); }
    if (kMgMultiM > 5u) { s5 = simd_sum(s5) * gs; if (lane == 0u) yd[5u * lN_u + lr] = bfloat(s5); }
    if (kMgMultiM > 6u) { s6 = simd_sum(s6) * gs; if (lane == 0u) yd[6u * lN_u + lr] = bfloat(s6); }
    if (kMgMultiM > 7u) { s7 = simd_sum(s7) * gs; if (lane == 0u) yd[7u * lN_u + lr] = bfloat(s7); }
}

kernel void mg_nvfp4_gate_up_swiglu_t1(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg_id;
    if (row >= p.inter) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wgr = reinterpret_cast<device const uint4*>(wg_fp4 + ulong(row) * w_stride);
    device const ushort* sgr = reinterpret_cast<device const ushort*>(wg_sc + ulong(row) * sc_stride);
    device const uint4* wur = reinterpret_cast<device const uint4*>(wu_fp4 + ulong(row) * w_stride);
    device const ushort* sur = reinterpret_cast<device const ushort*>(wu_sc + ulong(row) * sc_stride);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float g_sum = 0.0f;
    float u_sum = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        uint4 qg = wgr[pr];
        ushort sg = sgr[pr];
        uint4 qu = wur[pr];
        ushort su = sur[pr];

        float4 xv0 = float4(x4[xb + 0u]);
        float4 xv1 = float4(x4[xb + 1u]);
        float4 xv2 = float4(x4[xb + 2u]);
        float4 xv3 = float4(x4[xb + 3u]);
        g_sum = fma(mg_dot16(qg.x, qg.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sg & 0xFFu], g_sum);
        u_sum = fma(mg_dot16(qu.x, qu.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[su & 0xFFu], u_sum);

        xv0 = float4(x4[xb + 4u]);
        xv1 = float4(x4[xb + 5u]);
        xv2 = float4(x4[xb + 6u]);
        xv3 = float4(x4[xb + 7u]);
        g_sum = fma(mg_dot16(qg.z, qg.w, xv0, xv1, xv2, xv3), kMgE4M3Lut[sg >> 8u], g_sum);
        u_sum = fma(mg_dot16(qu.z, qu.w, xv0, xv1, xv2, xv3), kMgE4M3Lut[su >> 8u], u_sum);
    }

    g_sum = simd_sum(g_sum) * p.gsg;
    u_sum = simd_sum(u_sum) * p.gsu;
    if (lane == 0u) {
        out[row] = bfloat((g_sum / (1.0f + exp(-g_sum))) * u_sum);
    }
}

kernel void mg_nvfp4_gate_up_swiglu_multi_m(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg_id;
    if (row >= p.inter) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wgr = reinterpret_cast<device const uint4*>(wg_fp4 + ulong(row) * w_stride);
    device const ushort* sgr = reinterpret_cast<device const ushort*>(wg_sc + ulong(row) * sc_stride);
    device const uint4* wur = reinterpret_cast<device const uint4*>(wu_fp4 + ulong(row) * w_stride);
    device const ushort* sur = reinterpret_cast<device const ushort*>(wu_sc + ulong(row) * sc_stride);

    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
    float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f, u5 = 0.0f, u6 = 0.0f, u7 = 0.0f;

    uint n_pairs = p.K >> 5u;
    ulong K_u = ulong(p.K);
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint4 qg = wgr[pr];
        ushort sg = sgr[pr];
        uint4 qu = wur[pr];
        ushort su = sur[pr];
        ulong off0 = ulong(pr) * 32u;
        mg_dot16_multi_m(qg.x, qg.y, kMgE4M3Lut[sg & 0xFFu], x, K_u, off0, g0, g1, g2, g3, g4, g5, g6, g7);
        mg_dot16_multi_m(qu.x, qu.y, kMgE4M3Lut[su & 0xFFu], x, K_u, off0, u0, u1, u2, u3, u4, u5, u6, u7);
        mg_dot16_multi_m(qg.z, qg.w, kMgE4M3Lut[sg >> 8u], x, K_u, off0 + 16u, g0, g1, g2, g3, g4, g5, g6, g7);
        mg_dot16_multi_m(qu.z, qu.w, kMgE4M3Lut[su >> 8u], x, K_u, off0 + 16u, u0, u1, u2, u3, u4, u5, u6, u7);
    }

    ulong I_u = ulong(p.inter);
    g0 = simd_sum(g0) * p.gsg; u0 = simd_sum(u0) * p.gsu; if (lane == 0u) out[row] = bfloat((g0 / (1.0f + exp(-g0))) * u0);
    if (kMgMultiM > 1u) { g1 = simd_sum(g1) * p.gsg; u1 = simd_sum(u1) * p.gsu; if (lane == 0u) out[I_u + row] = bfloat((g1 / (1.0f + exp(-g1))) * u1); }
    if (kMgMultiM > 2u) { g2 = simd_sum(g2) * p.gsg; u2 = simd_sum(u2) * p.gsu; if (lane == 0u) out[2u * I_u + row] = bfloat((g2 / (1.0f + exp(-g2))) * u2); }
    if (kMgMultiM > 3u) { g3 = simd_sum(g3) * p.gsg; u3 = simd_sum(u3) * p.gsu; if (lane == 0u) out[3u * I_u + row] = bfloat((g3 / (1.0f + exp(-g3))) * u3); }
    if (kMgMultiM > 4u) { g4 = simd_sum(g4) * p.gsg; u4 = simd_sum(u4) * p.gsu; if (lane == 0u) out[4u * I_u + row] = bfloat((g4 / (1.0f + exp(-g4))) * u4); }
    if (kMgMultiM > 5u) { g5 = simd_sum(g5) * p.gsg; u5 = simd_sum(u5) * p.gsu; if (lane == 0u) out[5u * I_u + row] = bfloat((g5 / (1.0f + exp(-g5))) * u5); }
    if (kMgMultiM > 6u) { g6 = simd_sum(g6) * p.gsg; u6 = simd_sum(u6) * p.gsu; if (lane == 0u) out[6u * I_u + row] = bfloat((g6 / (1.0f + exp(-g6))) * u6); }
    if (kMgMultiM > 7u) { g7 = simd_sum(g7) * p.gsg; u7 = simd_sum(u7) * p.gsu; if (lane == 0u) out[7u * I_u + row] = bfloat((g7 / (1.0f + exp(-g7))) * u7); }
}

kernel void mg_nvfp4_gemv_t1_4r(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg_id) * 4u;
    if (row0 >= p.N) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    bool ok1 = (row0 + 1u) < p.N;
    bool ok2 = (row0 + 2u) < p.N;
    bool ok3 = (row0 + 3u) < p.N;

    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0) * w_stride);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(w_sc + ulong(row0) * sc_stride);
    device const uint4* w1 = ok1 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 1u) * w_stride) : w0;
    device const ushort* s1 = ok1 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 1u) * sc_stride) : s0;
    device const uint4* w2 = ok2 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 2u) * w_stride) : w0;
    device const ushort* s2 = ok2 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 2u) * sc_stride) : s0;
    device const uint4* w3 = ok3 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 3u) * w_stride) : w0;
    device const ushort* s3 = ok3 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 3u) * sc_stride) : s0;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        float4 xv0 = float4(x4[xb + 0u]);
        float4 xv1 = float4(x4[xb + 1u]);
        float4 xv2 = float4(x4[xb + 2u]);
        float4 xv3 = float4(x4[xb + 3u]);
        float4 xv4 = float4(x4[xb + 4u]);
        float4 xv5 = float4(x4[xb + 5u]);
        float4 xv6 = float4(x4[xb + 6u]);
        float4 xv7 = float4(x4[xb + 7u]);

        uint4 q0 = w0[pr]; ushort sc0 = s0[pr];
        sum0 = fma(mg_dot16(q0.x, q0.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc0 & 0xFFu], sum0);
        sum0 = fma(mg_dot16(q0.z, q0.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc0 >> 8u], sum0);

        if (ok1) {
            uint4 q1 = w1[pr]; ushort sc1 = s1[pr];
            sum1 = fma(mg_dot16(q1.x, q1.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc1 & 0xFFu], sum1);
            sum1 = fma(mg_dot16(q1.z, q1.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc1 >> 8u], sum1);
        }
        if (ok2) {
            uint4 q2 = w2[pr]; ushort sc2 = s2[pr];
            sum2 = fma(mg_dot16(q2.x, q2.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc2 & 0xFFu], sum2);
            sum2 = fma(mg_dot16(q2.z, q2.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc2 >> 8u], sum2);
        }
        if (ok3) {
            uint4 q3 = w3[pr]; ushort sc3 = s3[pr];
            sum3 = fma(mg_dot16(q3.x, q3.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc3 & 0xFFu], sum3);
            sum3 = fma(mg_dot16(q3.z, q3.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc3 >> 8u], sum3);
        }
    }

    sum0 = simd_sum(sum0) * p.gscale;
    if (lane == 0u) y[row0] = bfloat(sum0);
    if (ok1) { sum1 = simd_sum(sum1) * p.gscale; if (lane == 0u) y[row0 + 1u] = bfloat(sum1); }
    if (ok2) { sum2 = simd_sum(sum2) * p.gscale; if (lane == 0u) y[row0 + 2u] = bfloat(sum2); }
    if (ok3) { sum3 = simd_sum(sum3) * p.gscale; if (lane == 0u) y[row0 + 3u] = bfloat(sum3); }
}

inline void mg_qkvg_resolve_row(
    uint gr, constant MgNvfp4QkvgParams& p,
    device const uchar* wq_fp4, device const uchar* wq_sc, device bfloat* yq,
    device const uchar* wk_fp4, device const uchar* wk_sc, device bfloat* yk,
    device const uchar* wv_fp4, device const uchar* wv_sc, device bfloat* yv,
    device const uchar* wg_fp4, device const uchar* wg_sc, device bfloat* yg,
    thread device const uchar*& wf, thread device const uchar*& ws,
    thread device bfloat*& yd, thread float& gs, thread uint& lr, thread uint& lN)
{
    if (gr < p.Nq) {
        wf = wq_fp4; ws = wq_sc; yd = yq; gs = p.gsq; lr = gr; lN = p.Nq;
    } else if (gr < p.Nq + p.Nk) {
        wf = wk_fp4; ws = wk_sc; yd = yk; gs = p.gsk; lr = gr - p.Nq; lN = p.Nk;
    } else if (gr < p.Nq + p.Nk + p.Nv) {
        wf = wv_fp4; ws = wv_sc; yd = yv; gs = p.gsv; lr = gr - p.Nq - p.Nk; lN = p.Nv;
    } else {
        wf = wg_fp4; ws = wg_sc; yd = yg; gs = p.gsg; lr = gr - p.Nq - p.Nk - p.Nv; lN = p.Ng;
    }
}

kernel void mg_nvfp4_gemv_qkvg_t1_4r(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device bfloat* yq                [[buffer(3)]],
    device const uchar* wk_fp4       [[buffer(4)]],
    device const uchar* wk_sc        [[buffer(5)]],
    device bfloat* yk                [[buffer(6)]],
    device const uchar* wv_fp4       [[buffer(7)]],
    device const uchar* wv_sc        [[buffer(8)]],
    device bfloat* yv                [[buffer(9)]],
    device const uchar* wg_fp4       [[buffer(10)]],
    device const uchar* wg_sc        [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    constant MgNvfp4QkvgParams& p    [[buffer(13)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint total_N = p.Nq + p.Nk + p.Nv + p.Ng;
    uint gr0 = (tgid * 4u + sg_id) * 4u;
    if (gr0 >= total_N) return;

    device const uchar* wf[4]; device const uchar* ws[4];
    device bfloat* yd[4]; float gs[4]; uint lr[4]; uint lN[4];
    bool ok[4];
    for (uint r = 0u; r < 4u; ++r) {
        ok[r] = (gr0 + r) < total_N;
        uint gr = ok[r] ? (gr0 + r) : gr0;
        mg_qkvg_resolve_row(gr, p, wq_fp4, wq_sc, yq, wk_fp4, wk_sc, yk,
                            wv_fp4, wv_sc, yv, wg_fp4, wg_sc, yg,
                            wf[r], ws[r], yd[r], gs[r], lr[r], lN[r]);
    }

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* w0 = reinterpret_cast<device const uint4*>(wf[0] + ulong(lr[0]) * w_stride);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(ws[0] + ulong(lr[0]) * sc_stride);
    device const uint4* w1 = reinterpret_cast<device const uint4*>(wf[1] + ulong(lr[1]) * w_stride);
    device const ushort* s1 = reinterpret_cast<device const ushort*>(ws[1] + ulong(lr[1]) * sc_stride);
    device const uint4* w2 = reinterpret_cast<device const uint4*>(wf[2] + ulong(lr[2]) * w_stride);
    device const ushort* s2 = reinterpret_cast<device const ushort*>(ws[2] + ulong(lr[2]) * sc_stride);
    device const uint4* w3 = reinterpret_cast<device const uint4*>(wf[3] + ulong(lr[3]) * w_stride);
    device const ushort* s3 = reinterpret_cast<device const ushort*>(ws[3] + ulong(lr[3]) * sc_stride);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        float4 xv0 = float4(x4[xb + 0u]); float4 xv1 = float4(x4[xb + 1u]);
        float4 xv2 = float4(x4[xb + 2u]); float4 xv3 = float4(x4[xb + 3u]);
        float4 xv4 = float4(x4[xb + 4u]); float4 xv5 = float4(x4[xb + 5u]);
        float4 xv6 = float4(x4[xb + 6u]); float4 xv7 = float4(x4[xb + 7u]);

        uint4 q0 = w0[pr]; ushort sc0 = s0[pr];
        sum0 = fma(mg_dot16(q0.x, q0.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc0 & 0xFFu], sum0);
        sum0 = fma(mg_dot16(q0.z, q0.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc0 >> 8u], sum0);

        if (ok[1]) {
            uint4 q1 = w1[pr]; ushort sc1 = s1[pr];
            sum1 = fma(mg_dot16(q1.x, q1.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc1 & 0xFFu], sum1);
            sum1 = fma(mg_dot16(q1.z, q1.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc1 >> 8u], sum1);
        }
        if (ok[2]) {
            uint4 q2 = w2[pr]; ushort sc2 = s2[pr];
            sum2 = fma(mg_dot16(q2.x, q2.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc2 & 0xFFu], sum2);
            sum2 = fma(mg_dot16(q2.z, q2.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc2 >> 8u], sum2);
        }
        if (ok[3]) {
            uint4 q3 = w3[pr]; ushort sc3 = s3[pr];
            sum3 = fma(mg_dot16(q3.x, q3.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc3 & 0xFFu], sum3);
            sum3 = fma(mg_dot16(q3.z, q3.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc3 >> 8u], sum3);
        }
    }

    sum0 = simd_sum(sum0) * gs[0]; if (lane == 0u) yd[0][lr[0]] = bfloat(sum0);
    if (ok[1]) { sum1 = simd_sum(sum1) * gs[1]; if (lane == 0u) yd[1][lr[1]] = bfloat(sum1); }
    if (ok[2]) { sum2 = simd_sum(sum2) * gs[2]; if (lane == 0u) yd[2][lr[2]] = bfloat(sum2); }
    if (ok[3]) { sum3 = simd_sum(sum3) * gs[3]; if (lane == 0u) yd[3][lr[3]] = bfloat(sum3); }
}

kernel void mg_nvfp4_gate_up_swiglu_t1_2r(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg_id) * 2u;
    if (row0 >= p.inter) return;
    bool ok1 = (row0 + 1u) < p.inter;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wgr0 = reinterpret_cast<device const uint4*>(wg_fp4 + ulong(row0) * w_stride);
    device const ushort* sgr0 = reinterpret_cast<device const ushort*>(wg_sc + ulong(row0) * sc_stride);
    device const uint4* wur0 = reinterpret_cast<device const uint4*>(wu_fp4 + ulong(row0) * w_stride);
    device const ushort* sur0 = reinterpret_cast<device const ushort*>(wu_sc + ulong(row0) * sc_stride);
    device const uint4* wgr1 = ok1 ? reinterpret_cast<device const uint4*>(wg_fp4 + ulong(row0 + 1u) * w_stride) : wgr0;
    device const ushort* sgr1 = ok1 ? reinterpret_cast<device const ushort*>(wg_sc + ulong(row0 + 1u) * sc_stride) : sgr0;
    device const uint4* wur1 = ok1 ? reinterpret_cast<device const uint4*>(wu_fp4 + ulong(row0 + 1u) * w_stride) : wur0;
    device const ushort* sur1 = ok1 ? reinterpret_cast<device const ushort*>(wu_sc + ulong(row0 + 1u) * sc_stride) : sur0;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        float4 xv0 = float4(x4[xb + 0u]); float4 xv1 = float4(x4[xb + 1u]);
        float4 xv2 = float4(x4[xb + 2u]); float4 xv3 = float4(x4[xb + 3u]);
        float4 xv4 = float4(x4[xb + 4u]); float4 xv5 = float4(x4[xb + 5u]);
        float4 xv6 = float4(x4[xb + 6u]); float4 xv7 = float4(x4[xb + 7u]);

        uint4 qg0 = wgr0[pr]; ushort sg0 = sgr0[pr];
        uint4 qu0 = wur0[pr]; ushort su0 = sur0[pr];
        g0 = fma(mg_dot16(qg0.x, qg0.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sg0 & 0xFFu], g0);
        u0 = fma(mg_dot16(qu0.x, qu0.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[su0 & 0xFFu], u0);
        g0 = fma(mg_dot16(qg0.z, qg0.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sg0 >> 8u], g0);
        u0 = fma(mg_dot16(qu0.z, qu0.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[su0 >> 8u], u0);

        if (ok1) {
            uint4 qg1 = wgr1[pr]; ushort sg1 = sgr1[pr];
            uint4 qu1 = wur1[pr]; ushort su1 = sur1[pr];
            g1 = fma(mg_dot16(qg1.x, qg1.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sg1 & 0xFFu], g1);
            u1 = fma(mg_dot16(qu1.x, qu1.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[su1 & 0xFFu], u1);
            g1 = fma(mg_dot16(qg1.z, qg1.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sg1 >> 8u], g1);
            u1 = fma(mg_dot16(qu1.z, qu1.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[su1 >> 8u], u1);
        }
    }

    g0 = simd_sum(g0) * p.gsg;
    u0 = simd_sum(u0) * p.gsu;
    if (lane == 0u) out[row0] = bfloat((g0 / (1.0f + exp(-g0))) * u0);
    if (ok1) {
        g1 = simd_sum(g1) * p.gsg;
        u1 = simd_sum(u1) * p.gsu;
        if (lane == 0u) out[row0 + 1u] = bfloat((g1 / (1.0f + exp(-g1))) * u1);
    }
}

kernel void mg_nvfp4_gemv_m4_h4(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg_id) * 4u;
    if (row0 >= p.N) return;
    bool ok1 = (row0 + 1u) < p.N;
    bool ok2 = (row0 + 2u) < p.N;
    bool ok3 = (row0 + 3u) < p.N;

    ulong ws = ulong(p.K >> 1u), ss = ulong(p.K >> 4u);
    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0) * ws);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(w_sc + ulong(row0) * ss);
    device const uint4* w1 = ok1 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 1u) * ws) : w0;
    device const ushort* s1 = ok1 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 1u) * ss) : s0;
    device const uint4* w2 = ok2 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 2u) * ws) : w0;
    device const ushort* s2 = ok2 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 2u) * ss) : s0;
    device const uint4* w3 = ok3 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 3u) * ws) : w0;
    device const ushort* s3 = ok3 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 3u) * ss) : s0;

    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    ulong K_u = ulong(p.K);
    uint n_pairs = p.K >> 5u;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        ulong off = ulong(pr) * 32u;
        uint4 q0 = w0[pr]; ushort sc0 = s0[pr];
        uint4 q1 = ok1 ? w1[pr] : uint4(0u); ushort sc1 = ok1 ? s1[pr] : 0u;
        uint4 q2 = ok2 ? w2[pr] : uint4(0u); ushort sc2 = ok2 ? s2[pr] : 0u;
        uint4 q3 = ok3 ? w3[pr] : uint4(0u); ushort sc3 = ok3 ? s3[pr] : 0u;
        for (uint h = 0u; h < 2u; ++h) {
            half4 p0, p1, p2, p3, r0, r1, r2, r3, t0, t1, t2, t3, u0, u1, u2, u3;
            mg_unpack16_h(h == 0u ? q0.x : q0.z, h == 0u ? q0.y : q0.w, p0, p1, p2, p3);
            if (ok1) mg_unpack16_h(h == 0u ? q1.x : q1.z, h == 0u ? q1.y : q1.w, r0, r1, r2, r3);
            if (ok2) mg_unpack16_h(h == 0u ? q2.x : q2.z, h == 0u ? q2.y : q2.w, t0, t1, t2, t3);
            if (ok3) mg_unpack16_h(h == 0u ? q3.x : q3.z, h == 0u ? q3.y : q3.w, u0, u1, u2, u3);
            float f0 = kMgE4M3Lut[h == 0u ? (sc0 & 0xFFu) : (sc0 >> 8u)];
            float f1 = kMgE4M3Lut[h == 0u ? (sc1 & 0xFFu) : (sc1 >> 8u)];
            float f2 = kMgE4M3Lut[h == 0u ? (sc2 & 0xFFu) : (sc2 >> 8u)];
            float f3 = kMgE4M3Lut[h == 0u ? (sc3 & 0xFFu) : (sc3 >> 8u)];
            ulong o = off + h * 16u;
            for (uint m = 0u; m < kMgMultiM; ++m) {
                device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(x + ulong(m) * K_u + o);
                float4 v0 = float4(xm[0]), v1 = float4(xm[1]), v2 = float4(xm[2]), v3 = float4(xm[3]);
                a[m] = fma(dot(float4(p0), v0) + dot(float4(p1), v1) + dot(float4(p2), v2) + dot(float4(p3), v3), f0, a[m]);
                if (ok1) b[m] = fma(dot(float4(r0), v0) + dot(float4(r1), v1) + dot(float4(r2), v2) + dot(float4(r3), v3), f1, b[m]);
                if (ok2) c[m] = fma(dot(float4(t0), v0) + dot(float4(t1), v1) + dot(float4(t2), v2) + dot(float4(t3), v3), f2, c[m]);
                if (ok3) d[m] = fma(dot(float4(u0), v0) + dot(float4(u1), v1) + dot(float4(u2), v2) + dot(float4(u3), v3), f3, d[m]);
            }
        }
    }

    ulong N_u = ulong(p.N);
    for (uint m = 0u; m < kMgMultiM; ++m) {
        float va = simd_sum(a[m]) * p.gscale;
        if (lane == 0u) y[ulong(m) * N_u + row0] = bfloat(va);
        if (ok1) { float vb = simd_sum(b[m]) * p.gscale; if (lane == 0u) y[ulong(m) * N_u + row0 + 1u] = bfloat(vb); }
        if (ok2) { float vc = simd_sum(c[m]) * p.gscale; if (lane == 0u) y[ulong(m) * N_u + row0 + 2u] = bfloat(vc); }
        if (ok3) { float vd = simd_sum(d[m]) * p.gscale; if (lane == 0u) y[ulong(m) * N_u + row0 + 3u] = bfloat(vd); }
    }
}

kernel void mg_nvfp4_gemv_qkvg_m4_h4(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device bfloat* yq                [[buffer(3)]],
    device const uchar* wk_fp4       [[buffer(4)]],
    device const uchar* wk_sc        [[buffer(5)]],
    device bfloat* yk                [[buffer(6)]],
    device const uchar* wv_fp4       [[buffer(7)]],
    device const uchar* wv_sc        [[buffer(8)]],
    device bfloat* yv                [[buffer(9)]],
    device const uchar* wg_fp4       [[buffer(10)]],
    device const uchar* wg_sc        [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    constant MgNvfp4QkvgParams& p    [[buffer(13)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint total_N = p.Nq + p.Nk + p.Nv + p.Ng;
    uint gr0 = (tgid * 4u + sg_id) * 4u;
    if (gr0 >= total_N) return;

    device const uchar* wf[4]; device const uchar* ws[4];
    device bfloat* yd[4]; float gs[4]; uint lr[4]; uint lN[4];
    bool ok[4];
    for (uint r = 0u; r < 4u; ++r) {
        ok[r] = (gr0 + r) < total_N;
        uint gr = ok[r] ? (gr0 + r) : gr0;
        mg_qkvg_resolve_row(gr, p, wq_fp4, wq_sc, yq, wk_fp4, wk_sc, yk,
                            wv_fp4, wv_sc, yv, wg_fp4, wg_sc, yg,
                            wf[r], ws[r], yd[r], gs[r], lr[r], lN[r]);
    }

    ulong w_stride = ulong(p.K >> 1u), sc_stride = ulong(p.K >> 4u);
    device const uint4* w0 = reinterpret_cast<device const uint4*>(wf[0] + ulong(lr[0]) * w_stride);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(ws[0] + ulong(lr[0]) * sc_stride);
    device const uint4* w1 = reinterpret_cast<device const uint4*>(wf[1] + ulong(lr[1]) * w_stride);
    device const ushort* s1 = reinterpret_cast<device const ushort*>(ws[1] + ulong(lr[1]) * sc_stride);
    device const uint4* w2 = reinterpret_cast<device const uint4*>(wf[2] + ulong(lr[2]) * w_stride);
    device const ushort* s2 = reinterpret_cast<device const ushort*>(ws[2] + ulong(lr[2]) * sc_stride);
    device const uint4* w3 = reinterpret_cast<device const uint4*>(wf[3] + ulong(lr[3]) * w_stride);
    device const ushort* s3 = reinterpret_cast<device const ushort*>(ws[3] + ulong(lr[3]) * sc_stride);

    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    ulong K_u = ulong(p.K);
    uint n_pairs = p.K >> 5u;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        ulong off = ulong(pr) * 32u;
        uint4 q0 = w0[pr]; ushort sc0 = s0[pr];
        uint4 q1 = ok[1] ? w1[pr] : uint4(0u); ushort sc1 = ok[1] ? s1[pr] : 0u;
        uint4 q2 = ok[2] ? w2[pr] : uint4(0u); ushort sc2 = ok[2] ? s2[pr] : 0u;
        uint4 q3 = ok[3] ? w3[pr] : uint4(0u); ushort sc3 = ok[3] ? s3[pr] : 0u;
        for (uint h = 0u; h < 2u; ++h) {
            half4 p0, p1, p2, p3, r0, r1, r2, r3, t0, t1, t2, t3, u0, u1, u2, u3;
            mg_unpack16_h(h == 0u ? q0.x : q0.z, h == 0u ? q0.y : q0.w, p0, p1, p2, p3);
            if (ok[1]) mg_unpack16_h(h == 0u ? q1.x : q1.z, h == 0u ? q1.y : q1.w, r0, r1, r2, r3);
            if (ok[2]) mg_unpack16_h(h == 0u ? q2.x : q2.z, h == 0u ? q2.y : q2.w, t0, t1, t2, t3);
            if (ok[3]) mg_unpack16_h(h == 0u ? q3.x : q3.z, h == 0u ? q3.y : q3.w, u0, u1, u2, u3);
            float f0 = kMgE4M3Lut[h == 0u ? (sc0 & 0xFFu) : (sc0 >> 8u)];
            float f1 = kMgE4M3Lut[h == 0u ? (sc1 & 0xFFu) : (sc1 >> 8u)];
            float f2 = kMgE4M3Lut[h == 0u ? (sc2 & 0xFFu) : (sc2 >> 8u)];
            float f3 = kMgE4M3Lut[h == 0u ? (sc3 & 0xFFu) : (sc3 >> 8u)];
            ulong o = off + h * 16u;
            for (uint m = 0u; m < kMgMultiM; ++m) {
                device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(x + ulong(m) * K_u + o);
                float4 v0 = float4(xm[0]), v1 = float4(xm[1]), v2 = float4(xm[2]), v3 = float4(xm[3]);
                a[m] = fma(dot(float4(p0), v0) + dot(float4(p1), v1) + dot(float4(p2), v2) + dot(float4(p3), v3), f0, a[m]);
                if (ok[1]) b[m] = fma(dot(float4(r0), v0) + dot(float4(r1), v1) + dot(float4(r2), v2) + dot(float4(r3), v3), f1, b[m]);
                if (ok[2]) c[m] = fma(dot(float4(t0), v0) + dot(float4(t1), v1) + dot(float4(t2), v2) + dot(float4(t3), v3), f2, c[m]);
                if (ok[3]) d[m] = fma(dot(float4(u0), v0) + dot(float4(u1), v1) + dot(float4(u2), v2) + dot(float4(u3), v3), f3, d[m]);
            }
        }
    }

    for (uint m = 0u; m < kMgMultiM; ++m) {
        float va = simd_sum(a[m]) * gs[0];
        if (lane == 0u) yd[0][ulong(m) * ulong(lN[0]) + lr[0]] = bfloat(va);
        if (ok[1]) { float vb = simd_sum(b[m]) * gs[1]; if (lane == 0u) yd[1][ulong(m) * ulong(lN[1]) + lr[1]] = bfloat(vb); }
        if (ok[2]) { float vc = simd_sum(c[m]) * gs[2]; if (lane == 0u) yd[2][ulong(m) * ulong(lN[2]) + lr[2]] = bfloat(vc); }
        if (ok[3]) { float vd = simd_sum(d[m]) * gs[3]; if (lane == 0u) yd[3][ulong(m) * ulong(lN[3]) + lr[3]] = bfloat(vd); }
    }
}

kernel void mg_nvfp4_gate_up_swiglu_m4_h4(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* out               [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg_id) * 2u;
    if (row0 >= p.inter) return;
    bool ok1 = (row0 + 1u) < p.inter;

    ulong ws = ulong(p.K >> 1u), ss = ulong(p.K >> 4u);
    device const uint4* wgr0 = reinterpret_cast<device const uint4*>(wg_fp4 + ulong(row0) * ws);
    device const ushort* sgr0 = reinterpret_cast<device const ushort*>(wg_sc + ulong(row0) * ss);
    device const uint4* wur0 = reinterpret_cast<device const uint4*>(wu_fp4 + ulong(row0) * ws);
    device const ushort* sur0 = reinterpret_cast<device const ushort*>(wu_sc + ulong(row0) * ss);
    device const uint4* wgr1 = ok1 ? reinterpret_cast<device const uint4*>(wg_fp4 + ulong(row0 + 1u) * ws) : wgr0;
    device const ushort* sgr1 = ok1 ? reinterpret_cast<device const ushort*>(wg_sc + ulong(row0 + 1u) * ss) : sgr0;
    device const uint4* wur1 = ok1 ? reinterpret_cast<device const uint4*>(wu_fp4 + ulong(row0 + 1u) * ws) : wur0;
    device const ushort* sur1 = ok1 ? reinterpret_cast<device const ushort*>(wu_sc + ulong(row0 + 1u) * ss) : sur0;

    float g0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float g1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    ulong K_u = ulong(p.K);
    uint n_pairs = p.K >> 5u;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        ulong off = ulong(pr) * 32u;
        uint4 qg0 = wgr0[pr]; ushort sg0 = sgr0[pr];
        uint4 qu0 = wur0[pr]; ushort su0 = sur0[pr];
        uint4 qg1 = ok1 ? wgr1[pr] : uint4(0u); ushort sg1 = ok1 ? sgr1[pr] : 0u;
        uint4 qu1 = ok1 ? wur1[pr] : uint4(0u); ushort su1 = ok1 ? sur1[pr] : 0u;
        for (uint h = 0u; h < 2u; ++h) {
            half4 pg0, pg1, pg2, pg3, pu0, pu1, pu2, pu3;
            half4 rg0, rg1, rg2, rg3, ru0, ru1, ru2, ru3;
            mg_unpack16_h(h == 0u ? qg0.x : qg0.z, h == 0u ? qg0.y : qg0.w, pg0, pg1, pg2, pg3);
            mg_unpack16_h(h == 0u ? qu0.x : qu0.z, h == 0u ? qu0.y : qu0.w, pu0, pu1, pu2, pu3);
            if (ok1) {
                mg_unpack16_h(h == 0u ? qg1.x : qg1.z, h == 0u ? qg1.y : qg1.w, rg0, rg1, rg2, rg3);
                mg_unpack16_h(h == 0u ? qu1.x : qu1.z, h == 0u ? qu1.y : qu1.w, ru0, ru1, ru2, ru3);
            }
            float fg0 = kMgE4M3Lut[h == 0u ? (sg0 & 0xFFu) : (sg0 >> 8u)];
            float fu0 = kMgE4M3Lut[h == 0u ? (su0 & 0xFFu) : (su0 >> 8u)];
            float fg1 = kMgE4M3Lut[h == 0u ? (sg1 & 0xFFu) : (sg1 >> 8u)];
            float fu1 = kMgE4M3Lut[h == 0u ? (su1 & 0xFFu) : (su1 >> 8u)];
            ulong o = off + h * 16u;
            for (uint m = 0u; m < kMgMultiM; ++m) {
                device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(x + ulong(m) * K_u + o);
                float4 v0 = float4(xm[0]), v1 = float4(xm[1]), v2 = float4(xm[2]), v3 = float4(xm[3]);
                g0[m] = fma(dot(float4(pg0), v0) + dot(float4(pg1), v1) + dot(float4(pg2), v2) + dot(float4(pg3), v3), fg0, g0[m]);
                u0[m] = fma(dot(float4(pu0), v0) + dot(float4(pu1), v1) + dot(float4(pu2), v2) + dot(float4(pu3), v3), fu0, u0[m]);
                if (ok1) {
                    g1[m] = fma(dot(float4(rg0), v0) + dot(float4(rg1), v1) + dot(float4(rg2), v2) + dot(float4(rg3), v3), fg1, g1[m]);
                    u1[m] = fma(dot(float4(ru0), v0) + dot(float4(ru1), v1) + dot(float4(ru2), v2) + dot(float4(ru3), v3), fu1, u1[m]);
                }
            }
        }
    }

    ulong I_u = ulong(p.inter);
    for (uint m = 0u; m < kMgMultiM; ++m) {
        float vg0 = simd_sum(g0[m]) * p.gsg;
        float vu0 = simd_sum(u0[m]) * p.gsu;
        if (lane == 0u) out[ulong(m) * I_u + row0] = bfloat((vg0 / (1.0f + exp(-vg0))) * vu0);
        if (ok1) {
            float vg1 = simd_sum(g1[m]) * p.gsg;
            float vu1 = simd_sum(u1[m]) * p.gsu;
            if (lane == 0u) out[ulong(m) * I_u + row0 + 1u] = bfloat((vg1 / (1.0f + exp(-vg1))) * vu1);
        }
    }
}

kernel void mg_nvfp4_lm_head_m4_h4(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg_id) * 4u;
    if (row0 >= p.V) return;
    bool ok1 = (row0 + 1u) < p.V;
    bool ok2 = (row0 + 2u) < p.V;
    bool ok3 = (row0 + 3u) < p.V;

    ulong ws = ulong(p.K >> 1u), ss = ulong(p.K >> 4u);
    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0) * ws);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(w_sc + ulong(row0) * ss);
    device const uint4* w1 = ok1 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 1u) * ws) : w0;
    device const ushort* s1 = ok1 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 1u) * ss) : s0;
    device const uint4* w2 = ok2 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 2u) * ws) : w0;
    device const ushort* s2 = ok2 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 2u) * ss) : s0;
    device const uint4* w3 = ok3 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 3u) * ws) : w0;
    device const ushort* s3 = ok3 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 3u) * ss) : s0;

    float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    ulong K_u = ulong(p.K);
    uint n_pairs = p.K >> 5u;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        ulong off = ulong(pr) * 32u;
        uint4 q0 = w0[pr]; ushort sc0 = s0[pr];
        uint4 q1 = ok1 ? w1[pr] : uint4(0u); ushort sc1 = ok1 ? s1[pr] : 0u;
        uint4 q2 = ok2 ? w2[pr] : uint4(0u); ushort sc2 = ok2 ? s2[pr] : 0u;
        uint4 q3 = ok3 ? w3[pr] : uint4(0u); ushort sc3 = ok3 ? s3[pr] : 0u;
        for (uint h = 0u; h < 2u; ++h) {
            half4 p0, p1, p2, p3, r0, r1, r2, r3, t0, t1, t2, t3, u0, u1, u2, u3;
            mg_unpack16_h(h == 0u ? q0.x : q0.z, h == 0u ? q0.y : q0.w, p0, p1, p2, p3);
            if (ok1) mg_unpack16_h(h == 0u ? q1.x : q1.z, h == 0u ? q1.y : q1.w, r0, r1, r2, r3);
            if (ok2) mg_unpack16_h(h == 0u ? q2.x : q2.z, h == 0u ? q2.y : q2.w, t0, t1, t2, t3);
            if (ok3) mg_unpack16_h(h == 0u ? q3.x : q3.z, h == 0u ? q3.y : q3.w, u0, u1, u2, u3);
            float f0 = kMgE4M3Lut[h == 0u ? (sc0 & 0xFFu) : (sc0 >> 8u)];
            float f1 = kMgE4M3Lut[h == 0u ? (sc1 & 0xFFu) : (sc1 >> 8u)];
            float f2 = kMgE4M3Lut[h == 0u ? (sc2 & 0xFFu) : (sc2 >> 8u)];
            float f3 = kMgE4M3Lut[h == 0u ? (sc3 & 0xFFu) : (sc3 >> 8u)];
            ulong o = off + h * 16u;
            for (uint m = 0u; m < kMgMultiM; ++m) {
                device const bfloat4* xm = reinterpret_cast<device const bfloat4*>(x + ulong(m) * K_u + o);
                float4 v0 = float4(xm[0]), v1 = float4(xm[1]), v2 = float4(xm[2]), v3 = float4(xm[3]);
                a[m] = fma(dot(float4(p0), v0) + dot(float4(p1), v1) + dot(float4(p2), v2) + dot(float4(p3), v3), f0, a[m]);
                if (ok1) b[m] = fma(dot(float4(r0), v0) + dot(float4(r1), v1) + dot(float4(r2), v2) + dot(float4(r3), v3), f1, b[m]);
                if (ok2) c[m] = fma(dot(float4(t0), v0) + dot(float4(t1), v1) + dot(float4(t2), v2) + dot(float4(t3), v3), f2, c[m]);
                if (ok3) d[m] = fma(dot(float4(u0), v0) + dot(float4(u1), v1) + dot(float4(u2), v2) + dot(float4(u3), v3), f3, d[m]);
            }
        }
    }

    ulong V_u = ulong(p.V);
    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    for (uint m = 0u; m < kMgMultiM; ++m) {
        float va = simd_sum(a[m]) * p.gscale;
        if (lane == 0u) logits_out[ulong(m) * V_u + row0] = (p.softcap > 0.0f) ? (p.softcap * tanh(va * inv_sc)) : (va * inv_sc);
        if (ok1) {
            float vb = simd_sum(b[m]) * p.gscale;
            if (lane == 0u) logits_out[ulong(m) * V_u + row0 + 1u] = (p.softcap > 0.0f) ? (p.softcap * tanh(vb * inv_sc)) : (vb * inv_sc);
        }
        if (ok2) {
            float vc = simd_sum(c[m]) * p.gscale;
            if (lane == 0u) logits_out[ulong(m) * V_u + row0 + 2u] = (p.softcap > 0.0f) ? (p.softcap * tanh(vc * inv_sc)) : (vc * inv_sc);
        }
        if (ok3) {
            float vd = simd_sum(d[m]) * p.gscale;
            if (lane == 0u) logits_out[ulong(m) * V_u + row0 + 3u] = (p.softcap > 0.0f) ? (p.softcap * tanh(vd * inv_sc)) : (vd * inv_sc);
        }
    }
}

kernel void mg_copy_bf16(
    device const bfloat* src    [[buffer(0)]],
    device bfloat* dst          [[buffer(1)]],
    constant MgSwigluParams& p  [[buffer(2)]],
    uint gid                    [[thread_position_in_grid]])
{
    uint idx = gid * 4u;
    if (idx >= p.n) return;
    if (idx + 3u < p.n) {
        reinterpret_cast<device bfloat4*>(dst)[gid] = reinterpret_cast<device const bfloat4*>(src)[gid];
    } else {
        for (uint i = idx; i < p.n; ++i) dst[i] = src[i];
    }
}

struct MgDf2RmsParams {
    uint T;
    uint D;
    float eps;
};

kernel void mg_df2_add_rmsnorm(
    device const bfloat* x        [[buffer(0)]],
    device bfloat* res            [[buffer(1)]],
    device const bfloat* w        [[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant MgDf2RmsParams& p    [[buffer(4)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]],
    uint tpg                      [[threads_per_threadgroup]])
{
    if (tgid >= p.T) return;
    ulong off = ulong(tgid) * ulong(p.D);
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + off);
    device bfloat4* r4 = reinterpret_cast<device bfloat4*>(res + off);
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w);
    device bfloat4* o4 = reinterpret_cast<device bfloat4*>(out + off);
    uint n4 = p.D >> 2u;
    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tpg) {
        float4 v = float4(r4[i]) + float4(x4[i]);
        r4[i] = bfloat4(v);
        ss += dot(v, v);
    }
    threadgroup float smem[32];
    float total_ss = mg_tg_sum(ss, smem, sg_id, lane, tpg >> 5u);
    float inv_rms = rsqrt(total_ss / float(p.D) + p.eps);
    for (uint i = tid; i < n4; i += tpg) {
        o4[i] = bfloat4(float4(r4[i]) * inv_rms * float4(w4[i]));
    }
}

kernel void mg_swiglu(
    device const bfloat* gate   [[buffer(0)]],
    device const bfloat* up     [[buffer(1)]],
    device bfloat* out          [[buffer(2)]],
    constant MgSwigluParams& p  [[buffer(3)]],
    uint gid                    [[thread_position_in_grid]])
{
    uint idx = gid * 4u;
    if (idx >= p.n) return;
    if (idx + 3u < p.n) {
        float4 g = float4(reinterpret_cast<device const bfloat4*>(gate)[gid]);
        float4 u = float4(reinterpret_cast<device const bfloat4*>(up)[gid]);
        float4 silu = g / (1.0f + exp(-g));
        reinterpret_cast<device bfloat4*>(out)[gid] = bfloat4(silu * u);
    } else {
        for (uint i = idx; i < p.n; ++i) {
            float g = float(gate[i]);
            float u = float(up[i]);
            out[i] = bfloat((g / (1.0f + exp(-g))) * u);
        }
    }
}

#if __METAL_VERSION__ >= 400
kernel void mg_dequant_nvfp4_bf16(
    device const uchar* w_fp4        [[buffer(0)]],
    device const uchar* w_sc         [[buffer(1)]],
    device bfloat* out               [[buffer(2)]],
    constant MgNvfp4GemvParams& p    [[buffer(3)]],
    uint gid                         [[thread_position_in_grid]])
{
    ulong total_blks = ulong(p.N) * ulong(p.K >> 4u);
    if (ulong(gid) >= total_blks) return;
    float sc = kMgE4M3Lut[w_sc[gid]] * p.gscale;
    uint2 bw = reinterpret_cast<device const uint2*>(w_fp4)[gid];
    float4 f0, f1, f2, f3;
    mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
    device bfloat4* dst = reinterpret_cast<device bfloat4*>(out + ulong(gid) * 16u);
    dst[0] = bfloat4(f0);
    dst[1] = bfloat4(f1);
    dst[2] = bfloat4(f2);
    dst[3] = bfloat4(f3);
}

kernel void mg_bf16_gemm_mpp128x64(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* w           [[buffer(1)]],
    device bfloat* y                 [[buffer(2)]],
    constant MgNvfp4GemvParams& p    [[buffer(3)]],
    uint2 tgid                       [[threadgroup_position_in_grid]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(w), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.N)));
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        y, dextents<int32_t, 2>(int32_t(p.N), int32_t(p.M)));
    constexpr auto desc = matmul2d_descriptor(128, 64, static_cast<int>(dynamic_extent), false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, int32_t(m0));
    auto mB = tB.slice(0, int32_t(n0));
    auto mC = tC.slice(int32_t(n0), int32_t(m0));
    op.run(mA, mB, mC);
}

kernel void mg_nvfp4_gemm_mpp(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat sB[64 * 64];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint br = tid >> 2u;
    uint bc = (tid & 3u) * 16u;
    uint gn = n0 + br;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + bc;
        threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + bc);
        if (gn < p.N && b_gk < p.K) {
            uint g = b_gk >> 4u;
            float sc = kMgE4M3Lut[w_sc[ulong(gn) * sc_stride + ulong(g)]] * p.gscale;
            uint2 bw = reinterpret_cast<device const uint2*>(w_fp4 + ulong(gn) * w_stride)[g];
            float4 f0, f1, f2, f3;
            mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
            dst_b[0] = bfloat4(f0);
            dst_b[1] = bfloat4(f1);
            dst_b[2] = bfloat4(f2);
            dst_b[3] = bfloat4(f3);
        } else {
            dst_b[0] = bfloat4(0.0bf);
            dst_b[1] = bfloat4(0.0bf);
            dst_b[2] = bfloat4(0.0bf);
            dst_b[3] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                y[ulong(gmm) * ulong(p.N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}

kernel void mg_nvfp4_gemm_mpp16_splitk(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* partial            [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 16u;
    uint s = tgid.z;
    if (n0 >= p.N || m0 >= p.M || s >= 4u) return;

    uint k_tiles = (p.K + 127u) >> 7u;
    uint t_per = (k_tiles + 3u) >> 2u;
    uint k_start = (s * t_per) << 7u;
    uint k_end = min(p.K, ((s + 1u) * t_per) << 7u);

    threadgroup bfloat sB[32 * 128];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(
        sB, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 3u;
    uint b_c = (tid & 7u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < p.N && b_gk < k_end) {
                uint g = b_gk >> 4u;
                float sc = kMgE4M3Lut[w_sc[ulong(gn) * sc_stride + ulong(g)]] * p.gscale;
                uint2 bw = reinterpret_cast<device const uint2*>(w_fp4 + ulong(gn) * w_stride)[g];
                float4 f0, f1, f2, f3;
                mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong s_off = ulong(s) * ulong(p.M) * ulong(p.N);
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                partial[s_off + ulong(gmm) * ulong(p.N) + ulong(gnn)] = cOut[i];
            }
        }
    }
}

kernel void mg_splitk4_reduce_bf16(
    device const float* partial      [[buffer(0)]],
    device bfloat* y                 [[buffer(1)]],
    constant MgSwigluParams& p       [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    uint idx = gid * 4u;
    if (idx >= p.n) return;
    ulong stride = ulong(p.n);
    if (idx + 3u < p.n) {
        device const float4* p0 = reinterpret_cast<device const float4*>(partial + idx);
        device const float4* p1 = reinterpret_cast<device const float4*>(partial + stride + idx);
        device const float4* p2 = reinterpret_cast<device const float4*>(partial + 2u * stride + idx);
        device const float4* p3 = reinterpret_cast<device const float4*>(partial + 3u * stride + idx);
        reinterpret_cast<device bfloat4*>(y + idx)[0] = bfloat4(p0[0] + p1[0] + p2[0] + p3[0]);
    } else {
        for (uint i = idx; i < p.n; ++i) {
            float sum = partial[i] + partial[stride + i] + partial[2u * stride + i] + partial[3u * stride + i];
            y[i] = bfloat(sum);
        }
    }
}

kernel void mg_nvfp4_gemm_mpp16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat sB[32 * 128];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(
        sB, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 3u;
    uint b_c = (tid & 7u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < p.N && b_gk < p.K) {
                uint g = b_gk >> 4u;
                float sc = kMgE4M3Lut[w_sc[ulong(gn) * sc_stride + ulong(g)]] * p.gscale;
                uint2 bw = reinterpret_cast<device const uint2*>(w_fp4 + ulong(gn) * w_stride)[g];
                float4 f0, f1, f2, f3;
                mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                y[ulong(gmm) * ulong(p.N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}

kernel void mg_nvfp4_qkvg_mpp16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wq_fp4       [[buffer(1)]],
    device const uchar* wq_sc        [[buffer(2)]],
    device const uchar* wk_fp4       [[buffer(3)]],
    device const uchar* wk_sc        [[buffer(4)]],
    device const uchar* wv_fp4       [[buffer(5)]],
    device const uchar* wv_sc        [[buffer(6)]],
    device const uchar* wg_fp4       [[buffer(7)]],
    device const uchar* wg_sc        [[buffer(8)]],
    device bfloat* yq                [[buffer(9)]],
    device bfloat* yk                [[buffer(10)]],
    device bfloat* yv                [[buffer(11)]],
    device bfloat* yg                [[buffer(12)]],
    constant MgNvfp4QkvgParams& p    [[buffer(13)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint global_n0 = tgid.x * 32u;
    uint m0 = tgid.y * 16u;
    if (m0 >= p.M) return;

    device const uchar* w_fp4;
    device const uchar* w_sc;
    device bfloat* y;
    uint n0;
    uint N;
    float gscale;
    if (global_n0 < p.Nq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; y = yq; n0 = global_n0; N = p.Nq; gscale = p.gsq;
    } else if (global_n0 < p.Nq + p.Nk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; y = yk; n0 = global_n0 - p.Nq; N = p.Nk; gscale = p.gsk;
    } else if (global_n0 < p.Nq + p.Nk + p.Nv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; y = yv; n0 = global_n0 - p.Nq - p.Nk; N = p.Nv; gscale = p.gsv;
    } else {
        uint off = p.Nq + p.Nk + p.Nv;
        if (global_n0 >= off + p.Ng) return;
        w_fp4 = wg_fp4; w_sc = wg_sc; y = yg; n0 = global_n0 - off; N = p.Ng; gscale = p.gsg;
    }

    threadgroup bfloat sB[32 * 128];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(
        sB, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 3u;
    uint b_c = (tid & 7u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < N && b_gk < p.K) {
                uint g = b_gk >> 4u;
                float sc = kMgE4M3Lut[w_sc[ulong(gn) * sc_stride + ulong(g)]] * gscale;
                uint2 bw = reinterpret_cast<device const uint2*>(w_fp4 + ulong(gn) * w_stride)[g];
                float4 f0, f1, f2, f3;
                mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < N) {
                y[ulong(gmm) * ulong(N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}

kernel void mg_nvfp4_gate_up_swiglu_mpp16(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* wg_fp4       [[buffer(1)]],
    device const uchar* wg_sc        [[buffer(2)]],
    device const uchar* wu_fp4       [[buffer(3)]],
    device const uchar* wu_sc        [[buffer(4)]],
    device bfloat* y                 [[buffer(5)]],
    constant MgNvfp4GateUpParams& p  [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 32u;
    uint m0 = tgid.y * 16u;
    if (n0 >= p.inter || m0 >= p.M) return;

    threadgroup bfloat sB[32 * 128];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(
        sB, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(
        16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cGate = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    auto cUp   = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            cGate[i] = 0.0f;
            cUp[i] = 0.0f;
        }
    }

    uint b_r0 = tid >> 3u;
    uint b_c = (tid & 7u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < p.inter && b_gk < p.K) {
                uint g = b_gk >> 4u;
                float sc = kMgE4M3Lut[wg_sc[ulong(gn) * sc_stride + ulong(g)]] * p.gsg;
                uint2 bw = reinterpret_cast<device const uint2*>(wg_fp4 + ulong(gn) * w_stride)[g];
                float4 f0, f1, f2, f3;
                mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cGate);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 16u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 128u + b_c);
            if (gn < p.inter && b_gk < p.K) {
                uint g = b_gk >> 4u;
                float sc = kMgE4M3Lut[wu_sc[ulong(gn) * sc_stride + ulong(g)]] * p.gsu;
                uint2 bw = reinterpret_cast<device const uint2*>(wu_fp4 + ulong(gn) * w_stride)[g];
                float4 f0, f1, f2, f3;
                mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        op.run(tA, tB, cUp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cGate.get_capacity(); ++i) {
        if (cGate.is_valid_element(i)) {
            auto idx = cGate.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.inter) {
                float gv = cGate[i];
                float uv = cUp[i];
                y[ulong(gmm) * ulong(p.inter) + ulong(gnn)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
            }
        }
    }
}

kernel void mg_nvfp4_gemm_mpp32(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat sB[64 * 64];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < p.N && b_gk < p.K) {
                uint g = b_gk >> 4u;
                float sc = kMgE4M3Lut[w_sc[ulong(gn) * sc_stride + ulong(g)]] * p.gscale;
                uint2 bw = reinterpret_cast<device const uint2*>(w_fp4 + ulong(gn) * w_stride)[g];
                float4 f0, f1, f2, f3;
                mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.N) {
                y[ulong(gmm) * ulong(p.N) + ulong(gnn)] = bfloat(cOut[i]);
            }
        }
    }
}
#else
kernel void mg_nvfp4_gemm_mpp(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 128u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    uint n_pairs = p.K >> 5u;
    for (uint dn = sg_id; dn < 64u; dn += 8u) {
        uint gn = n0 + dn;
        if (gn >= p.N) continue;
        device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(gn) * w_stride);
        device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(gn) * sc_stride);
        for (uint dm = 0u; dm < 128u; ++dm) {
            uint gm = m0 + dm;
            if (gm >= p.M) continue;
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + ulong(gm) * ulong(p.K));
            float acc = 0.0f;
            for (uint pr = lane; pr < n_pairs; pr += 32u) {
                uint4 qw = wr[pr];
                ushort sp = sr[pr];
                uint xb = pr * 8u;
                acc = fma(mg_dot16(qw.x, qw.y, float4(x4[xb]), float4(x4[xb+1]), float4(x4[xb+2]), float4(x4[xb+3])),
                          kMgE4M3Lut[sp & 0xFFu], acc);
                acc = fma(mg_dot16(qw.z, qw.w, float4(x4[xb+4]), float4(x4[xb+5]), float4(x4[xb+6]), float4(x4[xb+7])),
                          kMgE4M3Lut[sp >> 8u], acc);
            }
            acc = simd_sum(acc) * p.gscale;
            if (lane == 0u) y[ulong(gm) * ulong(p.N) + ulong(gn)] = bfloat(acc);
        }
    }
}

kernel void mg_nvfp4_gemm_mpp32(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device bfloat* y                 [[buffer(3)]],
    constant MgNvfp4GemvParams& p    [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    uint n_pairs = p.K >> 5u;
    for (uint dn = sg_id; dn < 64u; dn += 4u) {
        uint gn = n0 + dn;
        if (gn >= p.N) continue;
        device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(gn) * w_stride);
        device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(gn) * sc_stride);
        for (uint dm = 0u; dm < 32u; ++dm) {
            uint gm = m0 + dm;
            if (gm >= p.M) continue;
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + ulong(gm) * ulong(p.K));
            float acc = 0.0f;
            for (uint pr = lane; pr < n_pairs; pr += 32u) {
                uint4 qw = wr[pr];
                ushort sp = sr[pr];
                uint xb = pr * 8u;
                acc = fma(mg_dot16(qw.x, qw.y, float4(x4[xb]), float4(x4[xb+1]), float4(x4[xb+2]), float4(x4[xb+3])),
                          kMgE4M3Lut[sp & 0xFFu], acc);
                acc = fma(mg_dot16(qw.z, qw.w, float4(x4[xb+4]), float4(x4[xb+5]), float4(x4[xb+6]), float4(x4[xb+7])),
                          kMgE4M3Lut[sp >> 8u], acc);
            }
            acc = simd_sum(acc) * p.gscale;
            if (lane == 0u) y[ulong(gm) * ulong(p.N) + ulong(gn)] = bfloat(acc);
        }
    }
}
#endif

inline void mg_head_qk_norm_rope_reg128(
    device const bfloat* src,
    device bfloat* dst,
    uint pos,
    float rope_theta,
    float eps,
    float scale_factor,
    uint lane)
{
    uint d0 = lane * 2u;
    uint d1 = d0 + 64u;
    float2 v0 = float2(reinterpret_cast<device const bfloat2*>(src + d0)[0]);
    float2 v1 = float2(reinterpret_cast<device const bfloat2*>(src + d1)[0]);
    float ss = simd_sum(dot(v0, v0) + dot(v1, v1));
    float inv_rms = rsqrt(ss / 128.0f + eps) * scale_factor;
    v0 *= inv_rms;
    v1 *= inv_rms;

    if (rope_theta > 0.0f) {
        float neg_log2_theta = -log2(rope_theta) * (1.0f / 64.0f);
        float f0 = float(pos) * exp2(neg_log2_theta * float(d0));
        float c0 = cos(f0), s0 = sin(f0);
        float f1 = float(pos) * exp2(neg_log2_theta * float(d0 + 1u));
        float c1 = cos(f1), s1 = sin(f1);
        float2 r0 = float2(v0.x * c0 - v1.x * s0, v0.y * c1 - v1.y * s1);
        float2 r1 = float2(v1.x * c0 + v0.x * s0, v1.y * c1 + v0.y * s1);
        v0 = r0;
        v1 = r1;
    }

    reinterpret_cast<device bfloat2*>(dst + d0)[0] = bfloat2(v0);
    reinterpret_cast<device bfloat2*>(dst + d1)[0] = bfloat2(v1);
}

kernel void mg_qk_norm_rope_kv_write(
    device bfloat* q                 [[buffer(0)]],
    device const bfloat* k_in        [[buffer(1)]],
    device const bfloat* v_in        [[buffer(2)]],
    device bfloat* k_cache           [[buffer(3)]],
    device bfloat* v_cache           [[buffer(4)]],
    constant MgQkRopeParams& p       [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (t >= p.T) return;
    uint pos = p.start_pos + t;

    if (h < p.Hq) {
        device bfloat* qr = q + (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
        mg_head_qk_norm_rope_reg128(qr, qr, pos, p.rope_theta, p.eps, p.qk_scale, lane);
    } else if (h < p.Hq + p.Hkv) {
        uint kh = h - p.Hq;
        uint slot_pos = pos % p.kv_cap;
        ulong base_slot = ulong(p.slot_id) * p.slot_stride;
        device const bfloat* kr = k_in + (ulong(t) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device const bfloat* vr = v_in + (ulong(t) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device bfloat* kc = k_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device bfloat* vc = v_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        reinterpret_cast<device bfloat4*>(vc)[lane] = reinterpret_cast<device const bfloat4*>(vr)[lane];
        mg_head_qk_norm_rope_reg128(kr, kc, pos, p.rope_theta, p.eps, 1.0f, lane);
    }
}

kernel void mg_qk_norm_rope_kv_write_batch(
    device bfloat* q                 [[buffer(0)]],
    device const bfloat* k_in        [[buffer(1)]],
    device const bfloat* v_in        [[buffer(2)]],
    device bfloat* k_cache           [[buffer(3)]],
    device bfloat* v_cache           [[buffer(4)]],
    device const int32_t* d_slots    [[buffer(5)]],
    device const int32_t* d_pos      [[buffer(6)]],
    constant MgQkRopeParams& p       [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint b = tgid.y;
    if (b >= p.T) return;
    uint pos = uint(d_pos[b]);
    uint sid = uint(d_slots[b]);

    if (h < p.Hq) {
        device bfloat* qr = q + (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
        mg_head_qk_norm_rope_reg128(qr, qr, pos, p.rope_theta, p.eps, p.qk_scale, lane);
    } else if (h < p.Hq + p.Hkv) {
        uint kh = h - p.Hq;
        uint slot_pos = pos % p.kv_cap;
        ulong base_slot = ulong(sid) * p.slot_stride;
        device const bfloat* kr = k_in + (ulong(b) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device const bfloat* vr = v_in + (ulong(b) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device bfloat* kc = k_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        device bfloat* vc = v_cache + base_slot + (ulong(slot_pos) * ulong(p.Hkv) + ulong(kh)) * ulong(p.HD);
        reinterpret_cast<device bfloat4*>(vc)[lane] = reinterpret_cast<device const bfloat4*>(vr)[lane];
        mg_head_qk_norm_rope_reg128(kr, kc, pos, p.rope_theta, p.eps, 1.0f, lane);
    }
}

inline void mg_attn_head_impl(
    device const bfloat* q_head,
    device const bfloat* gate_head,
    device const bfloat* k_cache,
    device const bfloat* v_cache,
    device bfloat* out_head,
    threadgroup float* sh_m,
    threadgroup float* sh_l,
    threadgroup float* sh_o,
    uint pos,
    uint kv_head,
    uint Hkv,
    uint HD,
    uint kv_cap,
    uint sliding_window,
    uint tid,
    uint sg_id,
    uint lane,
    uint tpg)
{
    uint k_start = (sliding_window > 0u && pos >= sliding_window) ? (pos - sliding_window + 1u) : 0u;
    uint k_end = pos + 1u;
    float scale2 = rsqrt(float(HD)) * 1.4426950408889634f;
    uint n_sgs = tpg >> 5u;

    float4 q_reg = float4(reinterpret_cast<device const bfloat4*>(q_head)[lane]) * scale2;
    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float4 o_reg = float4(0.0f);

    uint k0 = k_start + sg_id;
    uint slot_k = (sliding_window > 0u) ? (k0 % kv_cap) : k0;
    for (uint k = k0; k < k_end; k += n_sgs) {
        ulong off = (ulong(slot_k) * ulong(Hkv) + ulong(kv_head)) * ulong(HD);
        float4 kv = float4(reinterpret_cast<device const bfloat4*>(k_cache + off)[lane]);
        float dot_v = simd_sum(dot(q_reg, kv));
        float m_new = max(m_w, dot_v);
        float alpha = (m_w > -1e30f) ? exp2(m_w - m_new) : 0.0f;
        float pv = exp2(dot_v - m_new);
        l_w = l_w * alpha + pv;
        float4 vv = float4(reinterpret_cast<device const bfloat4*>(v_cache + off)[lane]);
        o_reg = fma(float4(pv), vv, o_reg * alpha);
        m_w = m_new;
        slot_k += n_sgs;
        while (slot_k >= kv_cap) slot_k -= kv_cap;
    }

    if (lane == 0u) {
        sh_m[sg_id] = m_w;
        sh_l[sg_id] = l_w;
    }
    reinterpret_cast<threadgroup float4*>(sh_o)[sg_id * 32u + lane] = o_reg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_all = -FLT_MAX;
        for (uint w = 0u; w < n_sgs; ++w) m_all = max(m_all, sh_m[w]);
        float l_all = 0.0f;
        float4 o_all = float4(0.0f);
        for (uint w = 0u; w < n_sgs; ++w) {
            if (sh_l[w] > 0.0f) {
                float fac = exp2(sh_m[w] - m_all);
                l_all += sh_l[w] * fac;
                o_all = fma(float4(fac), reinterpret_cast<threadgroup float4*>(sh_o)[w * 32u + lane], o_all);
            }
        }
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float4 gv = float4(reinterpret_cast<device const bfloat4*>(gate_head)[lane]);
        float4 sig = 1.0f / (1.0f + exp(-gv));
        reinterpret_cast<device bfloat4*>(out_head)[lane] = bfloat4((o_all * inv_l) * sig);
    }
}

kernel void mg_attn_gated_decode(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MgAttnParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tpg2                       [[threads_per_threadgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.T) return;
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * 128];
    uint pos = p.start_pos + t;
    uint kv_head = h / (p.Hq / p.Hkv);
    ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;
    mg_attn_head_impl(
        q + q_off, gate + q_off, k_cache + base_slot, v_cache + base_slot, out + q_off,
        sh_m, sh_l, sh_o,
        pos, kv_head, p.Hkv, p.HD, p.kv_cap, p.sliding_window, tid, sg_id, lane, tpg2.x);
}

kernel void mg_attn_gated_decode_splitk(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* k_cache     [[buffer(1)]],
    device const bfloat* v_cache     [[buffer(2)]],
    device float* sk_m               [[buffer(3)]],
    device float* sk_l               [[buffer(4)]],
    device float* sk_o               [[buffer(5)]],
    constant MgAttnSplitKParams& p   [[buffer(6)]],
    uint3 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint3 tpg3                       [[threads_per_threadgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    uint s = tgid.z;
    if (h >= p.Hq || t >= p.T || s >= p.num_splits) return;

    uint pos = p.start_pos + t;
    uint k_start = (p.sliding_window > 0u && pos >= p.sliding_window) ? (pos - p.sliding_window + 1u) : 0u;
    uint k_end = pos + 1u;
    uint k_len = k_end - k_start;
    uint chunk = (k_len + p.num_splits - 1u) / p.num_splits;
    uint c_start = k_start + s * chunk;
    uint c_end = min(k_end, c_start + chunk);

    ulong out_idx = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits) + ulong(s);
    if (c_start >= c_end) {
        if (sg_id == 0u && lane == 0u) {
            sk_m[out_idx] = -FLT_MAX;
            sk_l[out_idx] = 0.0f;
        }
        return;
    }

    uint kv_head = h / (p.Hq / p.Hkv);
    ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;
    device const bfloat* kc = k_cache + base_slot;
    device const bfloat* vc = v_cache + base_slot;

    float scale2 = rsqrt(float(p.HD)) * 1.4426950408889634f;
    uint n_sgs = tpg3.x >> 5u;
    float4 q_reg = float4(reinterpret_cast<device const bfloat4*>(q + q_off)[lane]) * scale2;
    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float4 o_reg = float4(0.0f);

    uint k0 = c_start + sg_id;
    uint slot_k = (p.sliding_window > 0u) ? (k0 % p.kv_cap) : k0;
    for (uint k = k0; k < c_end; k += n_sgs) {
        ulong off = (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * ulong(p.HD);
        float4 kv = float4(reinterpret_cast<device const bfloat4*>(kc + off)[lane]);
        float dot_v = simd_sum(dot(q_reg, kv));
        float m_new = max(m_w, dot_v);
        float alpha = (m_w > -1e30f) ? exp2(m_w - m_new) : 0.0f;
        float pv = exp2(dot_v - m_new);
        l_w = l_w * alpha + pv;
        float4 vv = float4(reinterpret_cast<device const bfloat4*>(vc + off)[lane]);
        o_reg = fma(float4(pv), vv, o_reg * alpha);
        m_w = m_new;
        slot_k += n_sgs;
        while (slot_k >= p.kv_cap) slot_k -= p.kv_cap;
    }

    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * 128];
    if (lane == 0u) {
        sh_m[sg_id] = m_w;
        sh_l[sg_id] = l_w;
    }
    reinterpret_cast<threadgroup float4*>(sh_o)[sg_id * 32u + lane] = o_reg;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0u) {
        float m_all = -FLT_MAX;
        for (uint w = 0u; w < n_sgs; ++w) m_all = max(m_all, sh_m[w]);
        float l_all = 0.0f;
        float4 o_all = float4(0.0f);
        for (uint w = 0u; w < n_sgs; ++w) {
            if (sh_l[w] > 0.0f) {
                float fac = exp2(sh_m[w] - m_all);
                l_all += sh_l[w] * fac;
                o_all = fma(float4(fac), reinterpret_cast<threadgroup float4*>(sh_o)[w * 32u + lane], o_all);
            }
        }
        if (lane == 0u) {
            sk_m[out_idx] = m_all;
            sk_l[out_idx] = l_all;
        }
        reinterpret_cast<device float4*>(sk_o + out_idx * ulong(p.HD))[lane] = o_all;
    }
}

kernel void mg_attn_gated_splitk_reduce(
    device const bfloat* gate        [[buffer(0)]],
    device const float* sk_m         [[buffer(1)]],
    device const float* sk_l         [[buffer(2)]],
    device const float* sk_o         [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MgAttnSplitKParams& p   [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.Hq || t >= p.T) return;

    ulong base = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.num_splits);
    float m_all = -FLT_MAX;
    for (uint s = 0u; s < p.num_splits; ++s) {
        m_all = max(m_all, sk_m[base + ulong(s)]);
    }
    float l_all = 0.0f;
    float4 o_all = float4(0.0f);
    for (uint s = 0u; s < p.num_splits; ++s) {
        float ls = sk_l[base + ulong(s)];
        if (ls > 0.0f) {
            float fac = exp2(sk_m[base + ulong(s)] - m_all);
            l_all += ls * fac;
            float4 ov = reinterpret_cast<device const float4*>(sk_o + (base + ulong(s)) * ulong(p.HD))[lane];
            o_all = fma(float4(fac), ov, o_all);
        }
    }
    float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
    float4 gv = float4(reinterpret_cast<device const bfloat4*>(gate + q_off)[lane]);
    float4 sig = 1.0f / (1.0f + exp(-gv));
    reinterpret_cast<device bfloat4*>(out + q_off)[lane] = bfloat4((o_all * inv_l) * sig);
}

kernel void mg_attn_gated_batch(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    device const int32_t* d_slots    [[buffer(5)]],
    device const int32_t* d_pos      [[buffer(6)]],
    constant MgAttnParams& p         [[buffer(7)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tpg2                       [[threads_per_threadgroup]])
{
    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.Hq || b >= p.T) return;
    threadgroup float sh_m[4];
    threadgroup float sh_l[4];
    threadgroup float sh_o[4 * 128];
    uint pos = uint(d_pos[b]);
    uint sid = uint(d_slots[b]);
    uint kv_head = h / (p.Hq / p.Hkv);
    ulong q_off = (ulong(b) * ulong(p.Hq) + ulong(h)) * ulong(p.HD);
    ulong base_slot = ulong(sid) * p.slot_stride;
    mg_attn_head_impl(
        q + q_off, gate + q_off, k_cache + base_slot, v_cache + base_slot, out + q_off,
        sh_m, sh_l, sh_o,
        pos, kv_head, p.Hkv, p.HD, p.kv_cap, p.sliding_window, tid, sg_id, lane, tpg2.x);
}

#if __METAL_VERSION__ >= 400
kernel void mg_attn_gated_prefill(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MgAttnParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    constexpr uint HD = 128u;
    uint h = tgid.x;
    uint q_base = tgid.y * 32u;
    if (h >= p.Hq || q_base >= p.T) return;
    uint nt = min(32u, p.T - q_base);
    uint kv_head = h / (p.Hq / p.Hkv);
    float scale2 = rsqrt(float(HD)) * 1.4426950408889634f;
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;

    threadgroup bfloat sQ[32 * 128];
    threadgroup bfloat sKV[64 * 128];
    threadgroup bfloat sP[32 * 64];
    threadgroup float sM[32];
    threadgroup float sL[32];
    threadgroup float sAlpha[32];

    uint r_load = tid >> 3u;
    uint c_load = (tid & 7u) * 16u;
    if (r_load < nt) {
        ulong q_off = (ulong(q_base + r_load) * ulong(p.Hq) + ulong(h)) * ulong(HD) + ulong(c_load);
        device const bfloat4* qp4 = reinterpret_cast<device const bfloat4*>(q + q_off);
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * 128u + c_load);
        dst4[0] = bfloat4(float4(qp4[0]) * scale2);
        dst4[1] = bfloat4(float4(qp4[1]) * scale2);
        dst4[2] = bfloat4(float4(qp4[2]) * scale2);
        dst4[3] = bfloat4(float4(qp4[3]) * scale2);
    } else {
        threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(sQ + r_load * 128u + c_load);
        dst4[0] = bfloat4(0.0bf);
        dst4[1] = bfloat4(0.0bf);
        dst4[2] = bfloat4(0.0bf);
        dst4[3] = bfloat4(0.0bf);
    }
    if (tid < 32u) {
        sM[tid] = -FLT_MAX;
        sL[tid] = 0.0f;
        sAlpha[tid] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tQ = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sQ, extents<int32_t, 128, 32>());
    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sP, extents<int32_t, 64, 32>());
    auto tV = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(sKV, extents<int32_t, 128, 64>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 128, false, true, true);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;
    auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
    auto cO = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    uint min_pos = p.start_pos + q_base;
    uint max_pos = p.start_pos + q_base + nt - 1u;
    uint k_begin = (p.sliding_window > 0u && min_pos >= p.sliding_window) ? (min_pos - p.sliding_window + 1u) : 0u;
    uint k_limit = max_pos + 1u;
    uint q_row = tid >> 3u;
    uint sub_c = tid & 7u;
    uint j0 = sub_c * 8u;
    uint qp = p.start_pos + q_base + q_row;
    uint q_k_start = (p.sliding_window > 0u && qp >= p.sliding_window) ? (qp - p.sliding_window + 1u) : 0u;

    for (uint kp0 = k_begin; kp0 < k_limit; kp0 += 64u) {
        uint n_kv = min(64u, k_limit - kp0);
        uint base_sk = (p.sliding_window > 0u) ? (kp0 % p.kv_cap) : kp0;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * 128u + c_load);
            if (rr < n_kv) {
                uint slot_k = base_sk + rr;
                while (slot_k >= p.kv_cap) slot_k -= p.kv_cap;
                ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * ulong(HD) + ulong(c_load);
                device const bfloat4* kp4 = reinterpret_cast<device const bfloat4*>(k_cache + off);
                kv_dst4[0] = kp4[0];
                kv_dst4[1] = kp4[1];
                kv_dst4[2] = kp4[2];
                kv_dst4[3] = kp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf);
                kv_dst4[1] = bfloat4(0.0bf);
                kv_dst4[2] = bfloat4(0.0bf);
                kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        opQK.run(tQ, tK, cS);
        threadgroup float* sS = reinterpret_cast<threadgroup float*>(sKV);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                sS[uint(idx[1]) * 64u + uint(idx[0])] = cS[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (q_row < nt) {
            float vals[8];
            float m_loc = -FLT_MAX;
            bool full_interior = (n_kv == 64u) && (kp0 >= q_k_start) && (kp0 + 63u <= qp);
            if (full_interior) {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    float v = sS[q_row * 64u + j0 + jj];
                    vals[jj] = v;
                    m_loc = max(m_loc, v);
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0 + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start && kp <= qp) {
                        float v = sS[q_row * 64u + j];
                        vals[jj] = v;
                        m_loc = max(m_loc, v);
                    } else {
                        vals[jj] = -FLT_MAX;
                    }
                }
            }
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 1u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 2u));
            m_loc = max(m_loc, simd_shuffle_xor(m_loc, 4u));
            float m_old = sM[q_row];
            float m_new = max(m_old, m_loc);
            float al = (m_old > -1e30f) ? exp2(m_old - m_new) : 0.0f;
            float l_loc = 0.0f;
            if (full_interior) {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    float pr = exp2(vals[jj] - m_new);
                    l_loc += pr;
                    sP[q_row * 64u + j0 + jj] = bfloat(pr);
                }
            } else {
                for (uint jj = 0u; jj < 8u; ++jj) {
                    uint j = j0 + jj;
                    uint kp = kp0 + j;
                    if (j < n_kv && kp >= q_k_start && kp <= qp) {
                        float pr = exp2(vals[jj] - m_new);
                        l_loc += pr;
                        sP[q_row * 64u + j] = bfloat(pr);
                    } else {
                        sP[q_row * 64u + j] = bfloat(0.0bf);
                    }
                }
            }
            l_loc += simd_shuffle_xor(l_loc, 1u);
            l_loc += simd_shuffle_xor(l_loc, 2u);
            l_loc += simd_shuffle_xor(l_loc, 4u);
            if (sub_c == 0u) {
                sAlpha[q_row] = al;
                sM[q_row] = m_new;
                sL[q_row] = sL[q_row] * al + l_loc;
            }
        } else {
            for (uint jj = 0u; jj < 8u; ++jj) sP[q_row * 64u + j0 + jj] = bfloat(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint rr = r_load + p2 * 32u;
            threadgroup bfloat4* kv_dst4 = reinterpret_cast<threadgroup bfloat4*>(sKV + rr * 128u + c_load);
            if (rr < n_kv) {
                uint slot_k = base_sk + rr;
                while (slot_k >= p.kv_cap) slot_k -= p.kv_cap;
                ulong off = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * ulong(HD) + ulong(c_load);
                device const bfloat4* vp4 = reinterpret_cast<device const bfloat4*>(v_cache + off);
                kv_dst4[0] = vp4[0];
                kv_dst4[1] = vp4[1];
                kv_dst4[2] = vp4[2];
                kv_dst4[3] = vp4[3];
            } else {
                kv_dst4[0] = bfloat4(0.0bf);
                kv_dst4[1] = bfloat4(0.0bf);
                kv_dst4[2] = bfloat4(0.0bf);
                kv_dst4[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = 0u; i < cO.get_capacity(); ++i) {
            if (cO.is_valid_element(i)) {
                auto idx = cO.get_multidimensional_index(i);
                cO[i] *= sAlpha[uint(idx[1])];
            }
        }
        opPV.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            uint d = uint(idx[0]);
            uint qr = uint(idx[1]);
            if (qr < nt && d < HD) {
                float inv_l = (sL[qr] > 0.0f) ? (1.0f / sL[qr]) : 0.0f;
                ulong off = (ulong(q_base + qr) * ulong(p.Hq) + ulong(h)) * ulong(HD) + ulong(d);
                float g = float(gate[off]);
                float sig = 1.0f / (1.0f + exp(-g));
                out[off] = bfloat((cO[i] * inv_l) * sig);
            }
        }
    }
}
#else
kernel void mg_attn_gated_prefill(
    device const bfloat* q           [[buffer(0)]],
    device const bfloat* gate        [[buffer(1)]],
    device const bfloat* k_cache     [[buffer(2)]],
    device const bfloat* v_cache     [[buffer(3)]],
    device bfloat* out               [[buffer(4)]],
    constant MgAttnParams& p         [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]],
    uint2 tpg2                       [[threads_per_threadgroup]])
{
    constexpr uint HD = 128u;
    constexpr uint BK = 16u;
    uint tpg = tpg2.x;
    uint n_sgs = tpg >> 5u;
    uint h = tgid.x;
    uint q_base = tgid.y * 32u;
    uint kv_head = h / (p.Hq / p.Hkv);
    float scale = rsqrt(float(HD));
    ulong base_slot = ulong(p.slot_id) * p.slot_stride;

    threadgroup bfloat sh_k[BK * HD];
    threadgroup bfloat sh_v[BK * HD];

    for (uint sub = 0u; sub < 32u; sub += n_sgs) {
        uint t = q_base + sub + sg_id;
        uint pos = p.start_pos + t;
        uint max_t = min(q_base + sub + n_sgs - 1u, p.T - 1u);
        uint max_pos = p.start_pos + max_t;
        uint min_pos = p.start_pos + q_base + sub;
        uint k_begin = (p.sliding_window > 0u && min_pos >= p.sliding_window) ? (min_pos - p.sliding_window + 1u) : 0u;
        uint k_limit = max_pos + 1u;
        uint my_k_start = (p.sliding_window > 0u && pos >= p.sliding_window) ? (pos - p.sliding_window + 1u) : 0u;

        float4 q_reg = float4(0.0f);
        float4 o_reg = float4(0.0f);
        if (t < p.T) {
            device const bfloat4* qr = reinterpret_cast<device const bfloat4*>(
                q + (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(HD));
            q_reg = float4(qr[lane]);
        }
        float m_w = -FLT_MAX;
        float l_w = 0.0f;
        for (uint kb = k_begin; kb < k_limit; kb += BK) {
            uint tile_len = min(BK, k_limit - kb);
            for (uint idx = tid; idx < tile_len * 32u; idx += tpg) {
                uint tk = idx >> 5u;
                uint vec = idx & 31u;
                uint slot_k = (kb + tk) % p.kv_cap;
                ulong base = base_slot + (ulong(slot_k) * ulong(p.Hkv) + ulong(kv_head)) * ulong(HD) + ulong(vec) * 4u;
                reinterpret_cast<threadgroup bfloat4*>(sh_k)[tk * 32u + vec] =
                    *reinterpret_cast<device const bfloat4*>(k_cache + base);
                reinterpret_cast<threadgroup bfloat4*>(sh_v)[tk * 32u + vec] =
                    *reinterpret_cast<device const bfloat4*>(v_cache + base);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t < p.T && kb <= pos) {
                uint tk_end = min(tile_len, pos - kb + 1u);
                uint tk_start = (kb < my_k_start) ? (my_k_start - kb) : 0u;
                for (uint tk = tk_start; tk < tk_end; ++tk) {
                    float4 kv = float4(reinterpret_cast<threadgroup bfloat4*>(sh_k)[tk * 32u + lane]);
                    float dot_v = simd_sum(dot(q_reg, kv)) * scale;
                    float m_new = max(m_w, dot_v);
                    float alpha = exp(m_w - m_new);
                    float pv = exp(dot_v - m_new);
                    l_w = l_w * alpha + pv;
                    float4 vv = float4(reinterpret_cast<threadgroup bfloat4*>(sh_v)[tk * 32u + lane]);
                    o_reg = fma(float4(pv), vv, o_reg * alpha);
                    m_w = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t < p.T) {
            ulong q_off = (ulong(t) * ulong(p.Hq) + ulong(h)) * ulong(HD);
            float4 gv = float4(reinterpret_cast<device const bfloat4*>(gate + q_off)[lane]);
            float4 sig = 1.0f / (1.0f + exp(-gv));
            float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
            reinterpret_cast<device bfloat4*>(out + q_off)[lane] = bfloat4((o_reg * inv_l) * sig);
        }
    }
}
#endif

kernel void mg_nvfp4_lm_head_softcap_t1(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row0 = (tgid * 4u + sg_id) * 4u;
    if (row0 >= p.V) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    bool ok1 = (row0 + 1u) < p.V;
    bool ok2 = (row0 + 2u) < p.V;
    bool ok3 = (row0 + 3u) < p.V;

    device const uint4* w0 = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0) * w_stride);
    device const ushort* s0 = reinterpret_cast<device const ushort*>(w_sc + ulong(row0) * sc_stride);
    device const uint4* w1 = ok1 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 1u) * w_stride) : w0;
    device const ushort* s1 = ok1 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 1u) * sc_stride) : s0;
    device const uint4* w2 = ok2 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 2u) * w_stride) : w0;
    device const ushort* s2 = ok2 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 2u) * sc_stride) : s0;
    device const uint4* w3 = ok3 ? reinterpret_cast<device const uint4*>(w_fp4 + ulong(row0 + 3u) * w_stride) : w0;
    device const ushort* s3 = ok3 ? reinterpret_cast<device const ushort*>(w_sc + ulong(row0 + 3u) * sc_stride) : s0;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x);

    uint n_pairs = p.K >> 5u;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint xb = pr * 8u;
        float4 xv0 = float4(x4[xb + 0u]);
        float4 xv1 = float4(x4[xb + 1u]);
        float4 xv2 = float4(x4[xb + 2u]);
        float4 xv3 = float4(x4[xb + 3u]);
        float4 xv4 = float4(x4[xb + 4u]);
        float4 xv5 = float4(x4[xb + 5u]);
        float4 xv6 = float4(x4[xb + 6u]);
        float4 xv7 = float4(x4[xb + 7u]);

        uint4 q0 = w0[pr]; ushort sc0 = s0[pr];
        sum0 = fma(mg_dot16(q0.x, q0.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc0 & 0xFFu], sum0);
        sum0 = fma(mg_dot16(q0.z, q0.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc0 >> 8u], sum0);

        if (ok1) {
            uint4 q1 = w1[pr]; ushort sc1 = s1[pr];
            sum1 = fma(mg_dot16(q1.x, q1.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc1 & 0xFFu], sum1);
            sum1 = fma(mg_dot16(q1.z, q1.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc1 >> 8u], sum1);
        }
        if (ok2) {
            uint4 q2 = w2[pr]; ushort sc2 = s2[pr];
            sum2 = fma(mg_dot16(q2.x, q2.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc2 & 0xFFu], sum2);
            sum2 = fma(mg_dot16(q2.z, q2.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc2 >> 8u], sum2);
        }
        if (ok3) {
            uint4 q3 = w3[pr]; ushort sc3 = s3[pr];
            sum3 = fma(mg_dot16(q3.x, q3.y, xv0, xv1, xv2, xv3), kMgE4M3Lut[sc3 & 0xFFu], sum3);
            sum3 = fma(mg_dot16(q3.z, q3.w, xv4, xv5, xv6, xv7), kMgE4M3Lut[sc3 >> 8u], sum3);
        }
    }

    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    sum0 = simd_sum(sum0) * p.gscale;
    if (lane == 0u) {
        logits_out[row0] = (p.softcap > 0.0f) ? (p.softcap * tanh(sum0 * inv_sc)) : (sum0 * inv_sc);
    }
    if (ok1) {
        sum1 = simd_sum(sum1) * p.gscale;
        if (lane == 0u) {
            logits_out[row0 + 1u] = (p.softcap > 0.0f) ? (p.softcap * tanh(sum1 * inv_sc)) : (sum1 * inv_sc);
        }
    }
    if (ok2) {
        sum2 = simd_sum(sum2) * p.gscale;
        if (lane == 0u) {
            logits_out[row0 + 2u] = (p.softcap > 0.0f) ? (p.softcap * tanh(sum2 * inv_sc)) : (sum2 * inv_sc);
        }
    }
    if (ok3) {
        sum3 = simd_sum(sum3) * p.gscale;
        if (lane == 0u) {
            logits_out[row0 + 3u] = (p.softcap > 0.0f) ? (p.softcap * tanh(sum3 * inv_sc)) : (sum3 * inv_sc);
        }
    }
}

kernel void mg_nvfp4_lm_head_softcap_multi_m(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint row = tgid * 4u + sg_id;
    if (row >= p.V) return;

    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(row) * w_stride);
    device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(row) * sc_stride);

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    uint n_pairs = p.K >> 5u;
    ulong K_u = ulong(p.K);
    for (uint pr = lane; pr < n_pairs; pr += 32u) {
        uint4 qw = wr[pr];
        ushort sp = sr[pr];
        ulong off0 = ulong(pr) * 32u;
        mg_dot16_multi_m(qw.x, qw.y, kMgE4M3Lut[sp & 0xFFu], x, K_u, off0, s0, s1, s2, s3, s4, s5, s6, s7);
        mg_dot16_multi_m(qw.z, qw.w, kMgE4M3Lut[sp >> 8u], x, K_u, off0 + 16u, s0, s1, s2, s3, s4, s5, s6, s7);
    }

    ulong V_u = ulong(p.V);
    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    s0 = simd_sum(s0) * p.gscale; if (lane == 0u) logits_out[row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s0 * inv_sc)) : (s0 * inv_sc);
    if (kMgMultiM > 1u) { s1 = simd_sum(s1) * p.gscale; if (lane == 0u) logits_out[V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s1 * inv_sc)) : (s1 * inv_sc); }
    if (kMgMultiM > 2u) { s2 = simd_sum(s2) * p.gscale; if (lane == 0u) logits_out[2u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s2 * inv_sc)) : (s2 * inv_sc); }
    if (kMgMultiM > 3u) { s3 = simd_sum(s3) * p.gscale; if (lane == 0u) logits_out[3u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s3 * inv_sc)) : (s3 * inv_sc); }
    if (kMgMultiM > 4u) { s4 = simd_sum(s4) * p.gscale; if (lane == 0u) logits_out[4u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s4 * inv_sc)) : (s4 * inv_sc); }
    if (kMgMultiM > 5u) { s5 = simd_sum(s5) * p.gscale; if (lane == 0u) logits_out[5u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s5 * inv_sc)) : (s5 * inv_sc); }
    if (kMgMultiM > 6u) { s6 = simd_sum(s6) * p.gscale; if (lane == 0u) logits_out[6u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s6 * inv_sc)) : (s6 * inv_sc); }
    if (kMgMultiM > 7u) { s7 = simd_sum(s7) * p.gscale; if (lane == 0u) logits_out[7u * V_u + row] = (p.softcap > 0.0f) ? (p.softcap * tanh(s7 * inv_sc)) : (s7 * inv_sc); }
}

#if __METAL_VERSION__ >= 400
kernel void mg_nvfp4_lm_head_mpp32(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.V || m0 >= p.M) return;

    threadgroup bfloat sB[64 * 64];

    auto tX = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        const_cast<device bfloat*>(x), dextents<int32_t, 2>(int32_t(p.K), int32_t(p.M)));
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(
        sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(
        32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA0 = tX.slice(0, int32_t(m0));
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) cOut[i] = 0.0f;
    }

    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < p.V && b_gk < p.K) {
                uint g = b_gk >> 4u;
                float sc = kMgE4M3Lut[w_sc[ulong(gn) * sc_stride + ulong(g)]] * p.gscale;
                uint2 bw = reinterpret_cast<device const uint2*>(w_fp4 + ulong(gn) * w_stride)[g];
                float4 f0, f1, f2, f3;
                mg_unpack16_scaled(bw.x, bw.y, sc, f0, f1, f2, f3);
                dst_b[0] = bfloat4(f0);
                dst_b[1] = bfloat4(f1);
                dst_b[2] = bfloat4(f2);
                dst_b[3] = bfloat4(f3);
            } else {
                dst_b[0] = bfloat4(0.0bf);
                dst_b[1] = bfloat4(0.0bf);
                dst_b[2] = bfloat4(0.0bf);
                dst_b[3] = bfloat4(0.0bf);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tA = tX.slice(int32_t(k0), int32_t(m0));
        op.run(tA, tB, cOut);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    for (uint i = 0u; i < cOut.get_capacity(); ++i) {
        if (cOut.is_valid_element(i)) {
            auto idx = cOut.get_multidimensional_index(i);
            uint gnn = n0 + uint(idx[0]);
            uint gmm = m0 + uint(idx[1]);
            if (gmm < p.M && gnn < p.V) {
                float val = cOut[i];
                logits_out[ulong(gmm) * ulong(p.V) + ulong(gnn)] =
                    (p.softcap > 0.0f) ? (p.softcap * tanh(val * inv_sc)) : (val * inv_sc);
            }
        }
    }
}
#else
kernel void mg_nvfp4_lm_head_mpp32(
    device const bfloat* x           [[buffer(0)]],
    device const uchar* w_fp4        [[buffer(1)]],
    device const uchar* w_sc         [[buffer(2)]],
    device float* logits_out         [[buffer(3)]],
    constant MgLmHeadParams& p       [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint sg_id                       [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    ulong w_stride = ulong(p.K >> 1u);
    ulong sc_stride = ulong(p.K >> 4u);
    uint n_pairs = p.K >> 5u;
    float inv_sc = (p.softcap > 0.0f) ? (p.out_mult / p.softcap) : p.out_mult;
    for (uint dn = sg_id; dn < 64u; dn += 4u) {
        uint gn = n0 + dn;
        if (gn >= p.V) continue;
        device const uint4* wr = reinterpret_cast<device const uint4*>(w_fp4 + ulong(gn) * w_stride);
        device const ushort* sr = reinterpret_cast<device const ushort*>(w_sc + ulong(gn) * sc_stride);
        for (uint dm = 0u; dm < 32u; ++dm) {
            uint gm = m0 + dm;
            if (gm >= p.M) continue;
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(x + ulong(gm) * ulong(p.K));
            float acc = 0.0f;
            for (uint pr = lane; pr < n_pairs; pr += 32u) {
                uint4 qw = wr[pr];
                ushort sp = sr[pr];
                uint xb = pr * 8u;
                acc = fma(mg_dot16(qw.x, qw.y, float4(x4[xb]), float4(x4[xb+1]), float4(x4[xb+2]), float4(x4[xb+3])),
                          kMgE4M3Lut[sp & 0xFFu], acc);
                acc = fma(mg_dot16(qw.z, qw.w, float4(x4[xb+4]), float4(x4[xb+5]), float4(x4[xb+6]), float4(x4[xb+7])),
                          kMgE4M3Lut[sp >> 8u], acc);
            }
            acc = simd_sum(acc) * p.gscale;
            if (lane == 0u) {
                logits_out[ulong(gm) * ulong(p.V) + ulong(gn)] =
                    (p.softcap > 0.0f) ? (p.softcap * tanh(acc * inv_sc)) : (acc * inv_sc);
            }
        }
    }
}
#endif

kernel void mg_argmax_f32(
    device const float* logits   [[buffer(0)]],
    device int32_t* out_ids      [[buffer(1)]],
    constant MgArgmaxParams& p   [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]],
    uint tpg                     [[threads_per_threadgroup]])
{
    if (tgid >= p.B) return;
    device const float* row = logits + ulong(tgid) * ulong(p.V);
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (uint i = tid; i < p.V; i += tpg) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = int32_t(i);
        }
    }
    threadgroup float sm_v[256];
    threadgroup int32_t sm_i[256];
    sm_v[tid] = best_v;
    sm_i[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1u; s > 0u; s >>= 1u) {
        if (tid < s) {
            if (sm_v[tid + s] > sm_v[tid] ||
                (sm_v[tid + s] == sm_v[tid] && sm_i[tid + s] < sm_i[tid])) {
                sm_v[tid] = sm_v[tid + s];
                sm_i[tid] = sm_i[tid + s];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out_ids[tgid] = sm_i[0];
}
