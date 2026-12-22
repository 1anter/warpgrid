#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif
using namespace metal;

constant float kNcE2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

constant float kNcE4M3Lut[256] = {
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

inline float nc_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float nc_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float nc_softplus(float x) {
    return (x > 20.0f) ? x : log(1.0f + exp(x));
}

inline float nc_clamped_relu2(float x, float clamp_scale) {
    float c = clamp_scale * tanh(x / clamp_scale);
    float cb = float(bfloat(c));
    float r = cb > 0.0f ? cb : 0.0f;
    return r * r;
}

inline float nc_maybe_relu2(float v, float clamp_scale) {
    return (clamp_scale > 0.0f) ? nc_clamped_relu2(v, clamp_scale) : v;
}

inline float nc_e8m0_to_f32(uchar exp_bits) {
    return as_type<float>(uint(exp_bits) << 23u);
}

inline float nc_ue8m0_scale(float amax, float amax_floor) {
    float a = amax > amax_floor ? amax : amax_floor;
    float s = a / 448.0f;
    uint u = (as_type<uint>(s) + 0x007FFFFFu) & 0x7F800000u;
    return as_type<float>(u);
}

inline uchar nc_f32_to_fp8_e4m3(float v) {
    if (isnan(v)) return 0x7Fu;
    uint bits = as_type<uint>(v);
    uchar sign = uchar((bits >> 24u) & 0x80u);
    float a = fabs(v);
    if (a >= 448.0f) return uchar(sign | 0x7Eu);
    if (a == 0.0f) return sign;
    uint abits = as_type<uint>(a);
    int exp_v = int((abits >> 23u) & 0xFFu) - 127;
    int e = exp_v + 7;
    if (e <= 0) {
        int m = int(rint(a * 512.0f));
        if (m >= 8) return uchar(sign | 0x08u);
        return uchar(sign | uchar(m));
    }
    uint mant = abits & 0x7FFFFFu;
    uint rem = mant & 0xFFFFFu;
    uint m = mant >> 20u;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u) != 0u)) {
        ++m;
        if (m >= 8u) {
            m = 0u;
            ++e;
        }
    }
    if (e > 15) return uchar(sign | 0x7Eu);
    if (e == 15 && m > 6u) m = 6u;
    return uchar(sign | (uchar(e) << 3u) | uchar(m));
}

inline float nc_tg_sum(float v, threadgroup float* smem, uint tid, uint tg_size) {
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    v = simd_sum(v);
    if (lane == 0u) smem[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_sg = (tg_size + 31u) >> 5u;
    float total = (tid < n_sg) ? smem[tid] : 0.0f;
    if (sg == 0u) total = simd_sum(total);
    if (tid == 0u) smem[0] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float out = smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return out;
}

struct NcEmbedBroadcastParams { uint T; uint D; uint R; };
struct NcWideReadParams { uint T; uint D; uint R; float eps; };
struct NcWideWriteParams { uint T; uint D; uint R; uint has_extra; float max_forget; };
struct NcLinearParams { uint M; uint N; uint K; uint out_fp32; uint use_f32_scale; float clamp_relu2_scale; };
struct NcWideRead2Params { uint T; uint D; uint R; float eps; };
struct NcGdpQkvgConvParams { uint T; uint q_dim; uint k_dim; uint v_dim; uint g_dim; uint K; uint save_ckpts; uint is_batch; uint slot_stride; };
struct NcSplitQkvParams { uint T; uint q_dim; uint k_dim; uint v_dim; };
struct NcGdpConvParams { uint T; uint C; uint K; uint save_ckpts; uint is_batch; uint slot_stride; };
struct NcGdpRecParams { uint T; uint n_heads; uint d_k; uint d_v; uint num_h; uint has_lb; float lb; uint save_ckpts; uint is_batch; uint slot_stride; };
struct NcGdpGatedNormParams { uint T; uint n_heads; uint d_v; float eps; };
struct NcElemScaleParams { uint n_elems; float scale; };
struct NcRmsNormParams { uint T; uint D; float eps; };
struct NcLayerNormParams { uint T; uint D; float eps; };
struct NcIdxQParams { uint T; uint n_heads; uint head_dim; float w_scale; float amax_floor; };
struct NcIdxKParams { uint T; uint start_pos; uint use_dpos; uint is_batch; uint head_dim; uint slot_stride; float eps; float amax_floor; };
struct NcIdxScoreParams { uint T; uint start_pos; uint use_dpos; uint is_batch; uint n_heads; uint head_dim; uint topk; uint max_seq; uint slot_stride; };
struct NcIdxTopkParams { uint T; uint start_pos; uint use_dpos; uint is_batch; uint topk; uint max_seq; };
struct NcKvWriteParams { uint T; uint start_pos; uint use_dpos; uint is_batch; uint head_dim; uint slot_stride; float amax_floor; };
struct NcSparseMqaParams { uint T; uint n_heads; uint head_dim; uint topk; uint is_batch; uint slot_stride; float scale; };
struct NcRouterParams { uint T; uint E; uint K; float routed_scale; uint has_bias; uint bias_on_logits; };
struct NcMoeW1Params { uint T; uint K; uint I; uint D_lat; float clamp_scale; };
struct NcMoeW2Params { uint T; uint K; uint D_lat; uint I; };
struct NcMoeGroupSortParams { uint T; uint K; uint E; };
struct NcMoeGroupedW1Params { uint T; uint K; uint E; uint I; uint D_lat; float clamp_scale; };
struct NcMoeGroupedW2Params { uint T; uint K; uint E; uint D_lat; uint I; };
struct NcArgmaxParams { uint T; uint V; };
struct NcEmbedRowsParams { uint T; uint D; };
struct NcConcatParams { uint T; uint D; };
struct NcResAddParams { uint n_elems; uint has_b; };

kernel void nc_embed_broadcast(
    device const int* tok_ids [[buffer(0)]],
    device const bfloat* tok_emb [[buffer(1)]],
    device bfloat* streams [[buffer(2)]],
    constant NcEmbedBroadcastParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    int id = tok_ids[t];
    device const bfloat* src = tok_emb + long(id) * long(p.D);
    device bfloat* dst = streams + long(t) * long(p.R) * long(p.D);
    for (uint d = tid; d < p.D; d += tg_size) {
        bfloat v = src[d];
        for (uint s = 0u; s < p.R; ++s) {
            dst[long(s) * long(p.D) + long(d)] = v;
        }
    }
}

kernel void nc_wide_residual_read(
    device const bfloat* streams [[buffer(0)]],
    device const float* read_logit [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NcWideReadParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float factors[8];
    if (tid < p.R) {
        factors[tid] = float(bfloat(nc_sigmoid(read_logit[tid])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* row = streams + long(t) * long(p.R) * long(p.D);
    device bfloat* dst = out + long(t) * long(p.D);

    for (uint d = tid; d < p.D; d += tg_size) {
        float mix = 0.0f;
        for (uint s = 0u; s < p.R; ++s) {
            mix = fma(factors[s], float(row[long(s) * long(p.D) + long(d)]), mix);
        }
        dst[d] = bfloat(mix);
    }
}

kernel void nc_wide_residual_read_rmsnorm(
    device const bfloat* streams [[buffer(0)]],
    device const float* read_logit [[buffer(1)]],
    device const bfloat* norm_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NcWideReadParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float smem[32];
    threadgroup float factors[8];
    if (tid < p.R) {
        factors[tid] = float(bfloat(nc_sigmoid(read_logit[tid])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* row = streams + long(t) * long(p.R) * long(p.D);
    device bfloat* dst = out + long(t) * long(p.D);

    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float mix = 0.0f;
        for (uint s = 0u; s < p.R; ++s) {
            mix = fma(factors[s], float(row[long(s) * long(p.D) + long(d)]), mix);
        }
        float mb = float(bfloat(mix));
        sq = fma(mb, mb, sq);
    }
    float total_sq = nc_tg_sum(sq, smem, tid, tg_size);
    float inv_rms = rsqrt(total_sq / float(p.D) + p.eps);

    for (uint d = tid; d < p.D; d += tg_size) {
        float mix = 0.0f;
        for (uint s = 0u; s < p.R; ++s) {
            mix = fma(factors[s], float(row[long(s) * long(p.D) + long(d)]), mix);
        }
        float mb = float(bfloat(mix));
        dst[d] = bfloat(mb * inv_rms * float(norm_w[d]));
    }
}

kernel void nc_wide_residual_read2_rmsnorm(
    device const bfloat* streams [[buffer(0)]],
    device const float* read_logit0 [[buffer(1)]],
    device const bfloat* norm_w0 [[buffer(2)]],
    device bfloat* out0 [[buffer(3)]],
    device const float* read_logit1 [[buffer(4)]],
    device const bfloat* norm_w1 [[buffer(5)]],
    device bfloat* out1 [[buffer(6)]],
    constant NcWideRead2Params& p [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float smem[32];
    threadgroup float f0[8];
    threadgroup float f1[8];
    if (tid < p.R) {
        f0[tid] = float(bfloat(nc_sigmoid(read_logit0[tid])));
        f1[tid] = float(bfloat(nc_sigmoid(read_logit1[tid])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const bfloat* row = streams + long(t) * long(p.R) * long(p.D);
    device bfloat* dst0 = out0 + long(t) * long(p.D);
    device bfloat* dst1 = out1 + long(t) * long(p.D);

    float sq0 = 0.0f;
    float sq1 = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float m0 = 0.0f;
        float m1 = 0.0f;
        for (uint s = 0u; s < p.R; ++s) {
            float xv = float(row[long(s) * long(p.D) + long(d)]);
            m0 = fma(f0[s], xv, m0);
            m1 = fma(f1[s], xv, m1);
        }
        float mb0 = float(bfloat(m0));
        float mb1 = float(bfloat(m1));
        sq0 = fma(mb0, mb0, sq0);
        sq1 = fma(mb1, mb1, sq1);
    }
    float inv0 = rsqrt(nc_tg_sum(sq0, smem, tid, tg_size) / float(p.D) + p.eps);
    float inv1 = rsqrt(nc_tg_sum(sq1, smem, tid, tg_size) / float(p.D) + p.eps);

    for (uint d = tid; d < p.D; d += tg_size) {
        float m0 = 0.0f;
        float m1 = 0.0f;
        for (uint s = 0u; s < p.R; ++s) {
            float xv = float(row[long(s) * long(p.D) + long(d)]);
            m0 = fma(f0[s], xv, m0);
            m1 = fma(f1[s], xv, m1);
        }
        dst0[d] = bfloat(float(bfloat(m0)) * inv0 * float(norm_w0[d]));
        dst1[d] = bfloat(float(bfloat(m1)) * inv1 * float(norm_w1[d]));
    }
}

kernel void nc_wide_residual_write(
    device bfloat* streams [[buffer(0)]],
    device const bfloat* update [[buffer(1)]],
    device const bfloat* extra_update [[buffer(2)]],
    device const float* write_logit [[buffer(3)]],
    device const float* retention_logit [[buffer(4)]],
    constant NcWideWriteParams& p [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float w_fac[8];
    threadgroup float r_fac[8];
    if (tid < p.R) {
        w_fac[tid] = 2.0f * nc_sigmoid(write_logit[tid]);
        r_fac[tid] = 1.0f - p.max_forget * nc_sigmoid(-retention_logit[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* row = streams + long(t) * long(p.R) * long(p.D);
    device const bfloat* upd = update + long(t) * long(p.D);
    device const bfloat* ext = extra_update + long(t) * long(p.D);

    if ((p.D & 3u) == 0u) {
        uint d4 = p.D >> 2u;
        device const bfloat4* u4 = reinterpret_cast<device const bfloat4*>(upd);
        device const bfloat4* e4 = reinterpret_cast<device const bfloat4*>(ext);
        for (uint i = tid; i < d4; i += tg_size) {
            float4 uf = float4(u4[i]);
            if (p.has_extra != 0u) uf += float4(e4[i]);
            for (uint s = 0u; s < p.R; ++s) {
                device bfloat4* s4 = reinterpret_cast<device bfloat4*>(row + long(s) * long(p.D));
                float4 xf = float4(s4[i]);
                s4[i] = bfloat4(fma(uf, float4(w_fac[s]), xf * r_fac[s]));
            }
        }
        return;
    }

    for (uint d = tid; d < p.D; d += tg_size) {
        float u = float(upd[d]);
        if (p.has_extra != 0u) u += float(ext[d]);
        for (uint s = 0u; s < p.R; ++s) {
            float x = float(row[long(s) * long(p.D) + long(d)]);
            row[long(s) * long(p.D) + long(d)] = bfloat(fma(u, w_fac[s], x * r_fac[s]));
        }
    }
}

kernel void nc_bf16_gemv_t1(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* Y_bf [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant NcLinearParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid * 4u + sgitg) * 4u;
    if (n0 >= p.N) return;
    bool ok1 = (n0 + 1u) < p.N;
    bool ok2 = (n0 + 2u) < p.N;
    bool ok3 = (n0 + 3u) < p.N;

    device const bfloat* w0 = W + long(n0) * long(p.K);
    device const bfloat* w1 = ok1 ? (w0 + long(p.K)) : w0;
    device const bfloat* w2 = ok2 ? (w0 + 2L * long(p.K)) : w0;
    device const bfloat* w3 = ok3 ? (w0 + 3L * long(p.K)) : w0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint k4 = p.K >> 2u;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X);
    device const bfloat4* w0_4 = reinterpret_cast<device const bfloat4*>(w0);
    device const bfloat4* w1_4 = reinterpret_cast<device const bfloat4*>(w1);
    device const bfloat4* w2_4 = reinterpret_cast<device const bfloat4*>(w2);
    device const bfloat4* w3_4 = reinterpret_cast<device const bfloat4*>(w3);

    for (uint i = lane; i < k4; i += 32u) {
        float4 xv = float4(x4[i]);
        acc0 += dot(xv, float4(w0_4[i]));
        if (ok1) acc1 += dot(xv, float4(w1_4[i]));
        if (ok2) acc2 += dot(xv, float4(w2_4[i]));
        if (ok3) acc3 += dot(xv, float4(w3_4[i]));
    }
    for (uint k = (k4 << 2u) + lane; k < p.K; k += 32u) {
        float xv = float(X[k]);
        acc0 = fma(xv, float(w0[k]), acc0);
        if (ok1) acc1 = fma(xv, float(w1[k]), acc1);
        if (ok2) acc2 = fma(xv, float(w2[k]), acc2);
        if (ok3) acc3 = fma(xv, float(w3[k]), acc3);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0u) {
        acc0 = nc_maybe_relu2(acc0, p.clamp_relu2_scale);
        acc1 = nc_maybe_relu2(acc1, p.clamp_relu2_scale);
        acc2 = nc_maybe_relu2(acc2, p.clamp_relu2_scale);
        acc3 = nc_maybe_relu2(acc3, p.clamp_relu2_scale);
        if (p.out_fp32 != 0u) {
            Y_f32[n0] = acc0;
            if (ok1) Y_f32[n0 + 1u] = acc1;
            if (ok2) Y_f32[n0 + 2u] = acc2;
            if (ok3) Y_f32[n0 + 3u] = acc3;
        } else {
            Y_bf[n0] = bfloat(acc0);
            if (ok1) Y_bf[n0 + 1u] = bfloat(acc1);
            if (ok2) Y_bf[n0 + 2u] = bfloat(acc2);
            if (ok3) Y_bf[n0 + 3u] = bfloat(acc3);
        }
    }
}

kernel void nc_bf16_linear_small_t(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* Y_bf [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant NcLinearParams& p [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n = tgid * 4u + sgitg;
    if (n >= p.N) return;

    device const bfloat* w_row = W + long(n) * long(p.K);
    uint k4 = p.K >> 2u;
    device const bfloat4* w4 = reinterpret_cast<device const bfloat4*>(w_row);

    if (p.M == 1u) {
        float a0 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X);
        for (uint i = lane; i < k4; i += 32u) a0 += dot(float4(x0[i]), float4(w4[i]));
        for (uint k = (k4 << 2u) + lane; k < p.K; k += 32u) a0 = fma(float(X[k]), float(w_row[k]), a0);
        a0 = simd_sum(a0);
        if (lane == 0u) {
            a0 = nc_maybe_relu2(a0, p.clamp_relu2_scale);
            if (p.out_fp32 != 0u) Y_f32[n] = a0;
            else Y_bf[n] = bfloat(a0);
        }
        return;
    }
    if (p.M == 2u) {
        float a0 = 0.0f, a1 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X);
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(X + long(p.K));
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv = float4(w4[i]);
            a0 += dot(float4(x0[i]), wv);
            a1 += dot(float4(x1[i]), wv);
        }
        for (uint k = (k4 << 2u) + lane; k < p.K; k += 32u) {
            float wv = float(w_row[k]);
            a0 = fma(float(X[k]), wv, a0);
            a1 = fma(float(X[long(p.K) + long(k)]), wv, a1);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (lane == 0u) {
            a0 = nc_maybe_relu2(a0, p.clamp_relu2_scale);
            a1 = nc_maybe_relu2(a1, p.clamp_relu2_scale);
            if (p.out_fp32 != 0u) { Y_f32[n] = a0; Y_f32[long(p.N) + long(n)] = a1; }
            else { Y_bf[n] = bfloat(a0); Y_bf[long(p.N) + long(n)] = bfloat(a1); }
        }
        return;
    }
    if (p.M == 3u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X);
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(X + long(p.K));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(X + 2L * long(p.K));
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv = float4(w4[i]);
            a0 += dot(float4(x0[i]), wv);
            a1 += dot(float4(x1[i]), wv);
            a2 += dot(float4(x2[i]), wv);
        }
        for (uint k = (k4 << 2u) + lane; k < p.K; k += 32u) {
            float wv = float(w_row[k]);
            a0 = fma(float(X[k]), wv, a0);
            a1 = fma(float(X[long(p.K) + long(k)]), wv, a1);
            a2 = fma(float(X[2L * long(p.K) + long(k)]), wv, a2);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        if (lane == 0u) {
            a0 = nc_maybe_relu2(a0, p.clamp_relu2_scale);
            a1 = nc_maybe_relu2(a1, p.clamp_relu2_scale);
            a2 = nc_maybe_relu2(a2, p.clamp_relu2_scale);
            if (p.out_fp32 != 0u) {
                Y_f32[n] = a0;
                Y_f32[long(p.N) + long(n)] = a1;
                Y_f32[2L * long(p.N) + long(n)] = a2;
            } else {
                Y_bf[n] = bfloat(a0);
                Y_bf[long(p.N) + long(n)] = bfloat(a1);
                Y_bf[2L * long(p.N) + long(n)] = bfloat(a2);
            }
        }
        return;
    }
    if (p.M == 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X);
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(X + long(p.K));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(X + 2L * long(p.K));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(X + 3L * long(p.K));
        for (uint i = lane; i < k4; i += 32u) {
            float4 wv = float4(w4[i]);
            a0 += dot(float4(x0[i]), wv);
            a1 += dot(float4(x1[i]), wv);
            a2 += dot(float4(x2[i]), wv);
            a3 += dot(float4(x3[i]), wv);
        }
        for (uint k = (k4 << 2u) + lane; k < p.K; k += 32u) {
            float wv = float(w_row[k]);
            a0 = fma(float(X[k]), wv, a0);
            a1 = fma(float(X[long(p.K) + long(k)]), wv, a1);
            a2 = fma(float(X[2L * long(p.K) + long(k)]), wv, a2);
            a3 = fma(float(X[3L * long(p.K) + long(k)]), wv, a3);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        a3 = simd_sum(a3);
        if (lane == 0u) {
            a0 = nc_maybe_relu2(a0, p.clamp_relu2_scale);
            a1 = nc_maybe_relu2(a1, p.clamp_relu2_scale);
            a2 = nc_maybe_relu2(a2, p.clamp_relu2_scale);
            a3 = nc_maybe_relu2(a3, p.clamp_relu2_scale);
            if (p.out_fp32 != 0u) {
                Y_f32[n] = a0;
                Y_f32[long(p.N) + long(n)] = a1;
                Y_f32[2L * long(p.N) + long(n)] = a2;
                Y_f32[3L * long(p.N) + long(n)] = a3;
            } else {
                Y_bf[n] = bfloat(a0);
                Y_bf[long(p.N) + long(n)] = bfloat(a1);
                Y_bf[2L * long(p.N) + long(n)] = bfloat(a2);
                Y_bf[3L * long(p.N) + long(n)] = bfloat(a3);
            }
        }
        return;
    }

    uint M = min(p.M, 8u);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = lane; i < k4; i += 32u) {
        float4 wv = float4(w4[i]);
        for (uint m = 0u; m < M; ++m) {
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X + long(m) * long(p.K));
            acc[m] += dot(float4(x4[i]), wv);
        }
    }
    for (uint k = (k4 << 2u) + lane; k < p.K; k += 32u) {
        float wv = float(w_row[k]);
        for (uint m = 0u; m < M; ++m) {
            acc[m] = fma(float(X[long(m) * long(p.K) + long(k)]), wv, acc[m]);
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) {
            s = nc_maybe_relu2(s, p.clamp_relu2_scale);
            long idx = long(m) * long(p.N) + long(n);
            if (p.out_fp32 != 0u) Y_f32[idx] = s;
            else Y_bf[idx] = bfloat(s);
        }
    }
}

kernel void nc_bf16_gemm_mpp64(
    device const bfloat* X [[buffer(0)]],
    device const bfloat* W [[buffer(1)]],
    device bfloat* Y_bf [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant NcLinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

#if __METAL_VERSION__ >= 400
    threadgroup bfloat sA[32 * 64];
    threadgroup bfloat sB[64 * 64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

    uint a_r = tid >> 2u;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gm = m0 + a_r;
        uint gk = k0 + a_c;
        threadgroup bfloat4* dst_a = reinterpret_cast<threadgroup bfloat4*>(sA + a_r * 64u + a_c);
        if (gm < p.M && gk + 16u <= p.K) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(X + long(gm) * long(p.K) + long(gk));
            dst_a[0] = xp[0];
            dst_a[1] = xp[1];
            dst_a[2] = xp[2];
            dst_a[3] = xp[3];
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                sA[a_r * 64u + a_c + j] = (gm < p.M && gk + j < p.K) ? X[long(gm) * long(p.K) + long(gk + j)] : bfloat(0.0f);
            }
        }

        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < p.N && b_gk + 16u <= p.K) {
                device const bfloat4* wp = reinterpret_cast<device const bfloat4*>(W + long(gn) * long(p.K) + long(b_gk));
                dst_b[0] = wp[0];
                dst_b[1] = wp[1];
                dst_b[2] = wp[2];
                dst_b[3] = wp[3];
            } else {
                for (uint j = 0u; j < 16u; ++j) {
                    sB[br * 64u + b_c + j] = (gn < p.N && b_gk + j < p.K) ? W[long(gn) * long(p.K) + long(b_gk + j)] : bfloat(0.0f);
                }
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
                long oidx = long(gm) * long(p.N) + long(gn);
                float v = nc_maybe_relu2(cOut[i], p.clamp_relu2_scale);
                if (p.out_fp32 != 0u) Y_f32[oidx] = v;
                else Y_bf[oidx] = bfloat(v);
            }
        }
    }
#else
    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        uint lm = idx >> 6u;
        uint ln = idx & 63u;
        uint gm = m0 + lm;
        uint gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            float acc = 0.0f;
            device const bfloat* xr = X + long(gm) * long(p.K);
            device const bfloat* wr = W + long(gn) * long(p.K);
            for (uint k = 0u; k < p.K; ++k) acc = fma(float(xr[k]), float(wr[k]), acc);
            acc = nc_maybe_relu2(acc, p.clamp_relu2_scale);
            long oidx = long(gm) * long(p.N) + long(gn);
            if (p.out_fp32 != 0u) Y_f32[oidx] = acc;
            else Y_bf[oidx] = bfloat(acc);
        }
    }
#endif
}

inline float nc_fp8_dot16(uint4 w16, float4 x0, float4 x1, float4 x2, float4 x3) {
    uchar4 b0 = as_type<uchar4>(w16.x);
    uchar4 b1 = as_type<uchar4>(w16.y);
    uchar4 b2 = as_type<uchar4>(w16.z);
    uchar4 b3 = as_type<uchar4>(w16.w);
    float4 w0 = float4(kNcE4M3Lut[b0.x], kNcE4M3Lut[b0.y], kNcE4M3Lut[b0.z], kNcE4M3Lut[b0.w]);
    float4 w1 = float4(kNcE4M3Lut[b1.x], kNcE4M3Lut[b1.y], kNcE4M3Lut[b1.z], kNcE4M3Lut[b1.w]);
    float4 w2 = float4(kNcE4M3Lut[b2.x], kNcE4M3Lut[b2.y], kNcE4M3Lut[b2.z], kNcE4M3Lut[b2.w]);
    float4 w3 = float4(kNcE4M3Lut[b3.x], kNcE4M3Lut[b3.y], kNcE4M3Lut[b3.z], kNcE4M3Lut[b3.w]);
    return dot(w0, x0) + dot(w1, x1) + dot(w2, x2) + dot(w3, x3);
}

kernel void nc_mxfp8_gemv_t1(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_fp8 [[buffer(1)]],
    device const float* W_sc_f32 [[buffer(2)]],
    device const uchar* W_sc_u8 [[buffer(3)]],
    device bfloat* Y_bf [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant NcLinearParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n0 = (tgid * 4u + sgitg) * 4u;
    if (n0 >= p.N) return;
    bool ok1 = (n0 + 1u) < p.N;
    bool ok2 = (n0 + 2u) < p.N;
    bool ok3 = (n0 + 3u) < p.N;

    uint n_blocks = p.K >> 5u;
    uint k16 = p.K >> 4u;
    device const uint4* w0 = reinterpret_cast<device const uint4*>(W_fp8 + long(n0) * long(p.K));
    device const uint4* w1 = ok1 ? reinterpret_cast<device const uint4*>(W_fp8 + long(n0 + 1u) * long(p.K)) : w0;
    device const uint4* w2 = ok2 ? reinterpret_cast<device const uint4*>(W_fp8 + long(n0 + 2u) * long(p.K)) : w0;
    device const uint4* w3 = ok3 ? reinterpret_cast<device const uint4*>(W_fp8 + long(n0 + 3u) * long(p.K)) : w0;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = lane; g < k16; g += 32u) {
        uint blk = g >> 1u;
        float4 xv0 = float4(x4[g * 4u + 0u]);
        float4 xv1 = float4(x4[g * 4u + 1u]);
        float4 xv2 = float4(x4[g * 4u + 2u]);
        float4 xv3 = float4(x4[g * 4u + 3u]);

        float sc0 = (p.use_f32_scale != 0u) ? W_sc_f32[long(n0) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(n0) * long(n_blocks) + long(blk)]);
        acc0 = fma(nc_fp8_dot16(w0[g], xv0, xv1, xv2, xv3), sc0, acc0);
        if (ok1) {
            float sc1 = (p.use_f32_scale != 0u) ? W_sc_f32[long(n0 + 1u) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(n0 + 1u) * long(n_blocks) + long(blk)]);
            acc1 = fma(nc_fp8_dot16(w1[g], xv0, xv1, xv2, xv3), sc1, acc1);
        }
        if (ok2) {
            float sc2 = (p.use_f32_scale != 0u) ? W_sc_f32[long(n0 + 2u) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(n0 + 2u) * long(n_blocks) + long(blk)]);
            acc2 = fma(nc_fp8_dot16(w2[g], xv0, xv1, xv2, xv3), sc2, acc2);
        }
        if (ok3) {
            float sc3 = (p.use_f32_scale != 0u) ? W_sc_f32[long(n0 + 3u) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(n0 + 3u) * long(n_blocks) + long(blk)]);
            acc3 = fma(nc_fp8_dot16(w3[g], xv0, xv1, xv2, xv3), sc3, acc3);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0u) {
        acc0 = nc_maybe_relu2(acc0, p.clamp_relu2_scale);
        acc1 = nc_maybe_relu2(acc1, p.clamp_relu2_scale);
        acc2 = nc_maybe_relu2(acc2, p.clamp_relu2_scale);
        acc3 = nc_maybe_relu2(acc3, p.clamp_relu2_scale);
        if (p.out_fp32 != 0u) {
            Y_f32[n0] = acc0;
            if (ok1) Y_f32[n0 + 1u] = acc1;
            if (ok2) Y_f32[n0 + 2u] = acc2;
            if (ok3) Y_f32[n0 + 3u] = acc3;
        } else {
            Y_bf[n0] = bfloat(acc0);
            if (ok1) Y_bf[n0 + 1u] = bfloat(acc1);
            if (ok2) Y_bf[n0 + 2u] = bfloat(acc2);
            if (ok3) Y_bf[n0 + 3u] = bfloat(acc3);
        }
    }
}

kernel void nc_mxfp8_linear_small_t(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_fp8 [[buffer(1)]],
    device const float* W_sc_f32 [[buffer(2)]],
    device const uchar* W_sc_u8 [[buffer(3)]],
    device bfloat* Y_bf [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant NcLinearParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n = tgid * 4u + sgitg;
    if (n >= p.N) return;

    uint n_blocks = p.K >> 5u;
    uint k16 = p.K >> 4u;
    device const uint4* w_row = reinterpret_cast<device const uint4*>(W_fp8 + long(n) * long(p.K));

    if (p.M == 1u) {
        float a0 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X);
        for (uint g = lane; g < k16; g += 32u) {
            uint blk = g >> 1u;
            float sc = (p.use_f32_scale != 0u) ? W_sc_f32[long(n) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(n) * long(n_blocks) + long(blk)]);
            uint g4 = g * 4u;
            a0 = fma(nc_fp8_dot16(w_row[g], float4(x0[g4 + 0u]), float4(x0[g4 + 1u]), float4(x0[g4 + 2u]), float4(x0[g4 + 3u])), sc, a0);
        }
        a0 = simd_sum(a0);
        if (lane == 0u) {
            a0 = nc_maybe_relu2(a0, p.clamp_relu2_scale);
            if (p.out_fp32 != 0u) Y_f32[n] = a0;
            else Y_bf[n] = bfloat(a0);
        }
        return;
    }

    if (p.M == 2u) {
        float a0 = 0.0f, a1 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X);
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(X + long(p.K));
        for (uint g = lane; g < k16; g += 32u) {
            uint blk = g >> 1u;
            float sc = (p.use_f32_scale != 0u) ? W_sc_f32[long(n) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(n) * long(n_blocks) + long(blk)]);
            uint4 raw = w_row[g];
            uchar4 b0 = as_type<uchar4>(raw.x);
            uchar4 b1 = as_type<uchar4>(raw.y);
            uchar4 b2 = as_type<uchar4>(raw.z);
            uchar4 b3 = as_type<uchar4>(raw.w);
            float4 wf0 = float4(kNcE4M3Lut[b0.x], kNcE4M3Lut[b0.y], kNcE4M3Lut[b0.z], kNcE4M3Lut[b0.w]) * sc;
            float4 wf1 = float4(kNcE4M3Lut[b1.x], kNcE4M3Lut[b1.y], kNcE4M3Lut[b1.z], kNcE4M3Lut[b1.w]) * sc;
            float4 wf2 = float4(kNcE4M3Lut[b2.x], kNcE4M3Lut[b2.y], kNcE4M3Lut[b2.z], kNcE4M3Lut[b2.w]) * sc;
            float4 wf3 = float4(kNcE4M3Lut[b3.x], kNcE4M3Lut[b3.y], kNcE4M3Lut[b3.z], kNcE4M3Lut[b3.w]) * sc;
            uint g4 = g * 4u;
            a0 += dot(float4(x0[g4 + 0u]), wf0) + dot(float4(x0[g4 + 1u]), wf1) + dot(float4(x0[g4 + 2u]), wf2) + dot(float4(x0[g4 + 3u]), wf3);
            a1 += dot(float4(x1[g4 + 0u]), wf0) + dot(float4(x1[g4 + 1u]), wf1) + dot(float4(x1[g4 + 2u]), wf2) + dot(float4(x1[g4 + 3u]), wf3);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (lane == 0u) {
            a0 = nc_maybe_relu2(a0, p.clamp_relu2_scale);
            a1 = nc_maybe_relu2(a1, p.clamp_relu2_scale);
            if (p.out_fp32 != 0u) { Y_f32[n] = a0; Y_f32[long(p.N) + long(n)] = a1; }
            else { Y_bf[n] = bfloat(a0); Y_bf[long(p.N) + long(n)] = bfloat(a1); }
        }
        return;
    }

    if (p.M == 3u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X);
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(X + long(p.K));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(X + 2L * long(p.K));
        for (uint g = lane; g < k16; g += 32u) {
            uint blk = g >> 1u;
            float sc = (p.use_f32_scale != 0u) ? W_sc_f32[long(n) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(n) * long(n_blocks) + long(blk)]);
            uint4 raw = w_row[g];
            uchar4 b0 = as_type<uchar4>(raw.x);
            uchar4 b1 = as_type<uchar4>(raw.y);
            uchar4 b2 = as_type<uchar4>(raw.z);
            uchar4 b3 = as_type<uchar4>(raw.w);
            float4 wf0 = float4(kNcE4M3Lut[b0.x], kNcE4M3Lut[b0.y], kNcE4M3Lut[b0.z], kNcE4M3Lut[b0.w]) * sc;
            float4 wf1 = float4(kNcE4M3Lut[b1.x], kNcE4M3Lut[b1.y], kNcE4M3Lut[b1.z], kNcE4M3Lut[b1.w]) * sc;
            float4 wf2 = float4(kNcE4M3Lut[b2.x], kNcE4M3Lut[b2.y], kNcE4M3Lut[b2.z], kNcE4M3Lut[b2.w]) * sc;
            float4 wf3 = float4(kNcE4M3Lut[b3.x], kNcE4M3Lut[b3.y], kNcE4M3Lut[b3.z], kNcE4M3Lut[b3.w]) * sc;
            uint g4 = g * 4u;
            a0 += dot(float4(x0[g4 + 0u]), wf0) + dot(float4(x0[g4 + 1u]), wf1) + dot(float4(x0[g4 + 2u]), wf2) + dot(float4(x0[g4 + 3u]), wf3);
            a1 += dot(float4(x1[g4 + 0u]), wf0) + dot(float4(x1[g4 + 1u]), wf1) + dot(float4(x1[g4 + 2u]), wf2) + dot(float4(x1[g4 + 3u]), wf3);
            a2 += dot(float4(x2[g4 + 0u]), wf0) + dot(float4(x2[g4 + 1u]), wf1) + dot(float4(x2[g4 + 2u]), wf2) + dot(float4(x2[g4 + 3u]), wf3);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        if (lane == 0u) {
            a0 = nc_maybe_relu2(a0, p.clamp_relu2_scale);
            a1 = nc_maybe_relu2(a1, p.clamp_relu2_scale);
            a2 = nc_maybe_relu2(a2, p.clamp_relu2_scale);
            if (p.out_fp32 != 0u) {
                Y_f32[n] = a0;
                Y_f32[long(p.N) + long(n)] = a1;
                Y_f32[2L * long(p.N) + long(n)] = a2;
            } else {
                Y_bf[n] = bfloat(a0);
                Y_bf[long(p.N) + long(n)] = bfloat(a1);
                Y_bf[2L * long(p.N) + long(n)] = bfloat(a2);
            }
        }
        return;
    }

    if (p.M == 4u) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X);
        device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(X + long(p.K));
        device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(X + 2L * long(p.K));
        device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(X + 3L * long(p.K));
        for (uint g = lane; g < k16; g += 32u) {
            uint blk = g >> 1u;
            float sc = (p.use_f32_scale != 0u) ? W_sc_f32[long(n) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(n) * long(n_blocks) + long(blk)]);
            uint4 raw = w_row[g];
            uchar4 b0 = as_type<uchar4>(raw.x);
            uchar4 b1 = as_type<uchar4>(raw.y);
            uchar4 b2 = as_type<uchar4>(raw.z);
            uchar4 b3 = as_type<uchar4>(raw.w);
            float4 wf0 = float4(kNcE4M3Lut[b0.x], kNcE4M3Lut[b0.y], kNcE4M3Lut[b0.z], kNcE4M3Lut[b0.w]) * sc;
            float4 wf1 = float4(kNcE4M3Lut[b1.x], kNcE4M3Lut[b1.y], kNcE4M3Lut[b1.z], kNcE4M3Lut[b1.w]) * sc;
            float4 wf2 = float4(kNcE4M3Lut[b2.x], kNcE4M3Lut[b2.y], kNcE4M3Lut[b2.z], kNcE4M3Lut[b2.w]) * sc;
            float4 wf3 = float4(kNcE4M3Lut[b3.x], kNcE4M3Lut[b3.y], kNcE4M3Lut[b3.z], kNcE4M3Lut[b3.w]) * sc;
            uint g4 = g * 4u;
            a0 += dot(float4(x0[g4 + 0u]), wf0) + dot(float4(x0[g4 + 1u]), wf1) + dot(float4(x0[g4 + 2u]), wf2) + dot(float4(x0[g4 + 3u]), wf3);
            a1 += dot(float4(x1[g4 + 0u]), wf0) + dot(float4(x1[g4 + 1u]), wf1) + dot(float4(x1[g4 + 2u]), wf2) + dot(float4(x1[g4 + 3u]), wf3);
            a2 += dot(float4(x2[g4 + 0u]), wf0) + dot(float4(x2[g4 + 1u]), wf1) + dot(float4(x2[g4 + 2u]), wf2) + dot(float4(x2[g4 + 3u]), wf3);
            a3 += dot(float4(x3[g4 + 0u]), wf0) + dot(float4(x3[g4 + 1u]), wf1) + dot(float4(x3[g4 + 2u]), wf2) + dot(float4(x3[g4 + 3u]), wf3);
        }
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        a2 = simd_sum(a2);
        a3 = simd_sum(a3);
        if (lane == 0u) {
            a0 = nc_maybe_relu2(a0, p.clamp_relu2_scale);
            a1 = nc_maybe_relu2(a1, p.clamp_relu2_scale);
            a2 = nc_maybe_relu2(a2, p.clamp_relu2_scale);
            a3 = nc_maybe_relu2(a3, p.clamp_relu2_scale);
            if (p.out_fp32 != 0u) {
                Y_f32[n] = a0;
                Y_f32[long(p.N) + long(n)] = a1;
                Y_f32[2L * long(p.N) + long(n)] = a2;
                Y_f32[3L * long(p.N) + long(n)] = a3;
            } else {
                Y_bf[n] = bfloat(a0);
                Y_bf[long(p.N) + long(n)] = bfloat(a1);
                Y_bf[2L * long(p.N) + long(n)] = bfloat(a2);
                Y_bf[3L * long(p.N) + long(n)] = bfloat(a3);
            }
        }
        return;
    }

    uint M = min(p.M, 8u);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint g = lane; g < k16; g += 32u) {
        uint blk = g >> 1u;
        float sc = (p.use_f32_scale != 0u) ? W_sc_f32[long(n) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(n) * long(n_blocks) + long(blk)]);
        uint4 raw = w_row[g];
        uchar4 b0 = as_type<uchar4>(raw.x);
        uchar4 b1 = as_type<uchar4>(raw.y);
        uchar4 b2 = as_type<uchar4>(raw.z);
        uchar4 b3 = as_type<uchar4>(raw.w);
        float4 wf0 = float4(kNcE4M3Lut[b0.x], kNcE4M3Lut[b0.y], kNcE4M3Lut[b0.z], kNcE4M3Lut[b0.w]) * sc;
        float4 wf1 = float4(kNcE4M3Lut[b1.x], kNcE4M3Lut[b1.y], kNcE4M3Lut[b1.z], kNcE4M3Lut[b1.w]) * sc;
        float4 wf2 = float4(kNcE4M3Lut[b2.x], kNcE4M3Lut[b2.y], kNcE4M3Lut[b2.z], kNcE4M3Lut[b2.w]) * sc;
        float4 wf3 = float4(kNcE4M3Lut[b3.x], kNcE4M3Lut[b3.y], kNcE4M3Lut[b3.z], kNcE4M3Lut[b3.w]) * sc;
        for (uint m = 0u; m < M; ++m) {
            device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(X + long(m) * long(p.K));
            acc[m] += dot(float4(x4[g * 4u + 0u]), wf0)
                    + dot(float4(x4[g * 4u + 1u]), wf1)
                    + dot(float4(x4[g * 4u + 2u]), wf2)
                    + dot(float4(x4[g * 4u + 3u]), wf3);
        }
    }
    for (uint m = 0u; m < M; ++m) {
        float s = simd_sum(acc[m]);
        if (lane == 0u) {
            s = nc_maybe_relu2(s, p.clamp_relu2_scale);
            long idx = long(m) * long(p.N) + long(n);
            if (p.out_fp32 != 0u) Y_f32[idx] = s;
            else Y_bf[idx] = bfloat(s);
        }
    }
}

kernel void nc_mxfp8_gemm_mpp64(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_fp8 [[buffer(1)]],
    device const float* W_sc_f32 [[buffer(2)]],
    device const uchar* W_sc_u8 [[buffer(3)]],
    device bfloat* Y_bf [[buffer(4)]],
    device float* Y_f32 [[buffer(5)]],
    constant NcLinearParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint n0 = tgid.x * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

#if __METAL_VERSION__ >= 400
    threadgroup bfloat sA[32 * 64];
    threadgroup bfloat sB[64 * 64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
    for (uint i = 0u; i < cOut.get_capacity(); ++i) if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

    uint a_r = tid >> 2u;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;
    uint n_blocks = p.K >> 5u;

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        uint gm = m0 + a_r;
        uint gk = k0 + a_c;
        threadgroup bfloat4* dst_a = reinterpret_cast<threadgroup bfloat4*>(sA + a_r * 64u + a_c);
        if (gm < p.M && gk + 16u <= p.K) {
            device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(X + long(gm) * long(p.K) + long(gk));
            dst_a[0] = xp[0];
            dst_a[1] = xp[1];
            dst_a[2] = xp[2];
            dst_a[3] = xp[3];
        } else {
            for (uint j = 0u; j < 16u; ++j) {
                sA[a_r * 64u + a_c + j] = (gm < p.M && gk + j < p.K) ? X[long(gm) * long(p.K) + long(gk + j)] : bfloat(0.0f);
            }
        }

        uint b_gk = k0 + b_c;
        for (uint p2 = 0u; p2 < 2u; ++p2) {
            uint br = b_r0 + p2 * 32u;
            uint gn = n0 + br;
            threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
            if (gn < p.N && b_gk + 16u <= p.K) {
                uint blk = b_gk >> 5u;
                float sc = (p.use_f32_scale != 0u) ? W_sc_f32[long(gn) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(gn) * long(n_blocks) + long(blk)]);
                uint4 raw = *reinterpret_cast<device const uint4*>(W_fp8 + long(gn) * long(p.K) + long(b_gk));
                uchar4 b0 = as_type<uchar4>(raw.x);
                uchar4 b1 = as_type<uchar4>(raw.y);
                uchar4 b2 = as_type<uchar4>(raw.z);
                uchar4 b3 = as_type<uchar4>(raw.w);
                dst_b[0] = bfloat4(float4(kNcE4M3Lut[b0.x], kNcE4M3Lut[b0.y], kNcE4M3Lut[b0.z], kNcE4M3Lut[b0.w]) * sc);
                dst_b[1] = bfloat4(float4(kNcE4M3Lut[b1.x], kNcE4M3Lut[b1.y], kNcE4M3Lut[b1.z], kNcE4M3Lut[b1.w]) * sc);
                dst_b[2] = bfloat4(float4(kNcE4M3Lut[b2.x], kNcE4M3Lut[b2.y], kNcE4M3Lut[b2.z], kNcE4M3Lut[b2.w]) * sc);
                dst_b[3] = bfloat4(float4(kNcE4M3Lut[b3.x], kNcE4M3Lut[b3.y], kNcE4M3Lut[b3.z], kNcE4M3Lut[b3.w]) * sc);
            } else {
                dst_b[0] = bfloat4(bfloat(0.0f));
                dst_b[1] = bfloat4(bfloat(0.0f));
                dst_b[2] = bfloat4(bfloat(0.0f));
                dst_b[3] = bfloat4(bfloat(0.0f));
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
                long oidx = long(gm) * long(p.N) + long(gn);
                float v = nc_maybe_relu2(cOut[i], p.clamp_relu2_scale);
                if (p.out_fp32 != 0u) Y_f32[oidx] = v;
                else Y_bf[oidx] = bfloat(v);
            }
        }
    }
#else
    uint n_blocks = p.K >> 5u;
    for (uint idx = tid; idx < 32u * 64u; idx += 128u) {
        uint lm = idx >> 6u;
        uint ln = idx & 63u;
        uint gm = m0 + lm;
        uint gn = n0 + ln;
        if (gm < p.M && gn < p.N) {
            float acc = 0.0f;
            device const bfloat* xr = X + long(gm) * long(p.K);
            device const uchar* wr = W_fp8 + long(gn) * long(p.K);
            for (uint k = 0u; k < p.K; ++k) {
                uint blk = k >> 5u;
                float sc = (p.use_f32_scale != 0u) ? W_sc_f32[long(gn) * long(n_blocks) + long(blk)] : nc_e8m0_to_f32(W_sc_u8[long(gn) * long(n_blocks) + long(blk)]);
                acc = fma(float(xr[k]), kNcE4M3Lut[wr[k]] * sc, acc);
            }
            acc = nc_maybe_relu2(acc, p.clamp_relu2_scale);
            long oidx = long(gm) * long(p.N) + long(gn);
            if (p.out_fp32 != 0u) Y_f32[oidx] = acc;
            else Y_bf[oidx] = bfloat(acc);
        }
    }
#endif
}

kernel void nc_gdp_conv1d_silu(
    device const bfloat* x_in [[buffer(0)]],
    device const bfloat* w_conv [[buffer(1)]],
    device bfloat* conv_state [[buffer(2)]],
    device bfloat* x_out [[buffer(3)]],
    device bfloat* conv_ckpts [[buffer(4)]],
    device const int* d_slots [[buffer(5)]],
    constant NcGdpConvParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    if (c >= p.C) return;
    uint state_len = p.K - 1u;
    device const bfloat* wc = w_conv + long(c) * long(p.K);
    float w0 = float(wc[0]);
    float w1 = float(wc[1]);
    float w2 = float(wc[2]);
    float w3 = float(wc[3]);

    if (p.is_batch != 0u) {
        uint b = gid.y;
        if (b >= p.T) return;
        int sl = d_slots[b];
        device bfloat* st = conv_state + long(sl) * long(p.slot_stride) + long(c) * long(state_len);
        bfloat s0 = st[0];
        bfloat s1 = st[1];
        bfloat s2 = st[2];
        bfloat xt = x_in[long(b) * long(p.C) + long(c)];
        float acc = float(s0) * w0 + float(s1) * w1 + float(s2) * w2 + float(xt) * w3;
        x_out[long(b) * long(p.C) + long(c)] = bfloat(nc_silu(acc));
        st[0] = s1;
        st[1] = s2;
        st[2] = xt;
        return;
    }

    device bfloat* st = conv_state + long(c) * long(state_len);
    bfloat s0 = st[0];
    bfloat s1 = st[1];
    bfloat s2 = st[2];
    for (uint t = 0u; t < p.T; ++t) {
        bfloat xt = x_in[long(t) * long(p.C) + long(c)];
        float acc = float(s0) * w0 + float(s1) * w1 + float(s2) * w2 + float(xt) * w3;
        x_out[long(t) * long(p.C) + long(c)] = bfloat(nc_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (p.save_ckpts != 0u) {
            device bfloat* ck = conv_ckpts + (long(t) * long(p.C) + long(c)) * long(state_len);
            ck[0] = s0;
            ck[1] = s1;
            ck[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

kernel void nc_gdp_recurrence(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* decay_in [[buffer(3)]],
    device const bfloat* beta_in [[buffer(4)]],
    device const float* A_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device float* ssm_state [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    device float* ssm_ckpts [[buffer(9)]],
    device const int* d_slots [[buffer(10)]],
    constant NcGdpRecParams& p [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint tg_size = tg_dims.x;
    uint h = tgid.x;
    if (h >= p.n_heads) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    threadgroup float s_q[128];
    threadgroup float s_k[4][128];
    threadgroup float s_v[4][64];
    threadgroup float s_beta[4];
    threadgroup float s_decay_mult;
    threadgroup float s_red[32];

    uint batch_b = (p.is_batch != 0u) ? tgid.y : 0u;
    if (p.is_batch != 0u && batch_b >= p.T) return;
    long ssm_base = (p.is_batch != 0u) ? (long(d_slots[batch_b]) * long(p.slot_stride)) : 0L;
    device float* S_h = ssm_state + ssm_base + long(h) * long(p.d_v) * long(p.d_k);

    float4 s_reg[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg + i * 8u;
        if (r < p.d_v) {
            s_reg[i] = reinterpret_cast<device const float4*>(S_h + long(r) * long(p.d_k))[lane];
        } else {
            s_reg[i] = float4(0.0f);
        }
    }

    float a_exp = exp(A_log[h]);
    float dt_b = dt_bias[h];
    float inv_sqrt_dk = rsqrt(float(p.d_k));

    uint t_begin = (p.is_batch != 0u) ? batch_b : 0u;
    uint t_end = (p.is_batch != 0u) ? (batch_b + 1u) : p.T;

    for (uint t = t_begin; t < t_end; ++t) {
        if (tid == 0u) {
            float dec = float(decay_in[long(t) * long(p.n_heads) + long(h)]);
            float g = -a_exp * nc_softplus(dec + dt_b);
            if (p.has_lb != 0u && g < p.lb) g = p.lb;
            s_decay_mult = exp(g);
            for (uint j = 0u; j < p.num_h; ++j) {
                float bv = float(beta_in[(long(t) * long(p.n_heads) + long(h)) * long(p.num_h) + long(j)]);
                s_beta[j] = nc_sigmoid(bv);
            }
        }
        if (tid < p.d_k) {
            s_q[tid] = float(q[(long(t) * long(p.n_heads) + long(h)) * long(p.d_k) + long(tid)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_sq = (tid < p.d_k) ? (s_q[tid] * s_q[tid]) : 0.0f;
        float q_norm = sqrt(nc_tg_sum(q_sq, s_red, tid, tg_size)) + 1e-6f;
        if (tid < p.d_k) s_q[tid] /= q_norm;

        for (uint j = 0u; j < p.num_h; ++j) {
            if (tid < p.d_k) {
                s_k[j][tid] = float(k[((long(t) * long(p.n_heads) + long(h)) * long(p.num_h) + long(j)) * long(p.d_k) + long(tid)]);
            }
            if (tid < p.d_v) {
                s_v[j][tid] = float(v[((long(t) * long(p.n_heads) + long(h)) * long(p.num_h) + long(j)) * long(p.d_v) + long(tid)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float k_sq = (tid < p.d_k) ? (s_k[j][tid] * s_k[j][tid]) : 0.0f;
            float k_norm = sqrt(nc_tg_sum(k_sq, s_red, tid, tg_size)) + 1e-6f;
            if (tid < p.d_k) s_k[j][tid] /= k_norm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dm = s_decay_mult;
        for (uint i = 0u; i < 8u; ++i) s_reg[i] *= dm;

        uint c0 = lane * 4u;
        for (uint j = 0u; j < p.num_h; ++j) {
            float4 kv = float4(s_k[j][c0], s_k[j][c0 + 1u], s_k[j][c0 + 2u], s_k[j][c0 + 3u]);
            float bj = s_beta[j];
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg + i * 8u;
                if (r < p.d_v) {
                    float d = simd_sum(dot(s_reg[i], kv));
                    float err = bj * (s_v[j][r] - d);
                    s_reg[i] = fma(float4(err), kv, s_reg[i]);
                }
            }
        }

        float4 qv = float4(s_q[c0], s_q[c0 + 1u], s_q[c0 + 2u], s_q[c0 + 3u]);
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg + i * 8u;
            if (r < p.d_v) {
                float d = simd_sum(dot(s_reg[i], qv));
                if (lane == 0u) {
                    out[(long(t) * long(p.n_heads) + long(h)) * long(p.d_v) + long(r)] = bfloat(d * inv_sqrt_dk);
                }
            }
        }

        if (p.is_batch == 0u && p.save_ckpts != 0u) {
            device float* C_h = ssm_ckpts + (long(t) * long(p.n_heads) + long(h)) * long(p.d_v) * long(p.d_k);
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg + i * 8u;
                if (r < p.d_v) {
                    reinterpret_cast<device float4*>(C_h + long(r) * long(p.d_k))[lane] = s_reg[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg + i * 8u;
        if (r < p.d_v) {
            reinterpret_cast<device float4*>(S_h + long(r) * long(p.d_k))[lane] = s_reg[i];
        }
    }
}

kernel void nc_gdp_gated_rmsnorm(
    device const bfloat* y_in [[buffer(0)]],
    device const bfloat* gate_in [[buffer(1)]],
    device const bfloat* o_norm_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NcGdpGatedNormParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    long base = (long(t) * long(p.n_heads) + long(h)) * long(p.d_v);
    uint w_base = h * p.d_v;
    float sq = 0.0f;
    float z_reg[4];
    uint n_iter = (p.d_v + 31u) >> 5u;
    for (uint i = 0u; i < n_iter; ++i) {
        uint idx = lane + i * 32u;
        if (idx < p.d_v) {
            float yv = float(y_in[base + long(idx)]);
            float gv = float(gate_in[base + long(idx)]);
            float zv = yv * nc_silu(gv);
            z_reg[i] = zv;
            sq = fma(zv, zv, sq);
        }
    }
    sq = simd_sum(sq);
    float inv_rms = rsqrt(sq / float(p.d_v) + p.eps);
    for (uint i = 0u; i < n_iter; ++i) {
        uint idx = lane + i * 32u;
        if (idx < p.d_v) {
            out[base + long(idx)] = bfloat(z_reg[i] * inv_rms * float(o_norm_w[w_base + idx]));
        }
    }
}

kernel void nc_clamped_relu2_bf16(
    device bfloat* x [[buffer(0)]],
    constant NcElemScaleParams& p [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n_elems) return;
    x[gid] = bfloat(nc_clamped_relu2(float(x[gid]), p.scale));
}

kernel void nc_rmsnorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant NcRmsNormParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float smem[32];
    device const bfloat* src = x + long(t) * long(p.D);
    device bfloat* dst = y + long(t) * long(p.D);
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = float(src[d]);
        sq = fma(v, v, sq);
    }
    float total = nc_tg_sum(sq, smem, tid, tg_size);
    float inv_rms = rsqrt(total / float(p.D) + p.eps);
    for (uint d = tid; d < p.D; d += tg_size) {
        dst[d] = bfloat(float(src[d]) * inv_rms * float(w[d]));
    }
}

kernel void nc_layernorm_bf16(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    constant NcLayerNormParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float smem[32];
    device const bfloat* src = x + long(t) * long(p.D);
    device bfloat* dst = y + long(t) * long(p.D);
    float sum = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) sum += float(src[d]);
    float mean = nc_tg_sum(sum, smem, tid, tg_size) / float(p.D);
    float var_sum = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float diff = float(src[d]) - mean;
        var_sum = fma(diff, diff, var_sum);
    }
    float inv_std = rsqrt(nc_tg_sum(var_sum, smem, tid, tg_size) / float(p.D) + p.eps);
    for (uint d = tid; d < p.D; d += tg_size) {
        float norm = (float(src[d]) - mean) * inv_std;
        dst[d] = bfloat(fma(norm, float(w[d]), float(b[d])));
    }
}

kernel void nc_indexer_q_quant_scale(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* weights [[buffer(1)]],
    device uchar* q_fp8 [[buffer(2)]],
    device float* w_scaled [[buffer(3)]],
    constant NcIdxQParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint t = tgid.x;
    uint h = tgid.y;
    if (t >= p.T || h >= p.n_heads) return;

    device const bfloat* q_row = q + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    device uchar* out_row = q_fp8 + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);

    float vals[4];
    float amax = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        uint c = lane + i * 32u;
        float v = (c < p.head_dim) ? float(q_row[c]) : 0.0f;
        vals[i] = v;
        amax = max(amax, fabs(v));
    }
    amax = simd_max(amax);
    float q_scale = nc_ue8m0_scale(amax, p.amax_floor);
    float inv_scale = (q_scale == 0.0f) ? 0.0f : (1.0f / q_scale);

    for (uint i = 0u; i < 4u; ++i) {
        uint c = lane + i * 32u;
        if (c < p.head_dim) out_row[c] = nc_f32_to_fp8_e4m3(vals[i] * inv_scale);
    }
    if (lane == 0u) {
        w_scaled[long(t) * long(p.n_heads) + long(h)] = float(weights[long(t) * long(p.n_heads) + long(h)]) * q_scale * p.w_scale;
    }
}

kernel void nc_indexer_k_norm_cache_write(
    device const bfloat* k [[buffer(0)]],
    device const bfloat* k_norm_w [[buffer(1)]],
    device const bfloat* k_norm_b [[buffer(2)]],
    device uchar* k_cache [[buffer(3)]],
    device const int* d_pos [[buffer(4)]],
    device const int* d_slots [[buffer(5)]],
    constant NcIdxKParams& p [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    int pos = (p.is_batch != 0u) ? d_pos[t] : (((p.use_dpos != 0u) ? d_pos[0] : int(p.start_pos)) + int(t));
    long cache_off = (p.is_batch != 0u) ? (long(d_slots[t]) * long(p.slot_stride)) : 0L;

    device const bfloat* src = k + long(t) * long(p.head_dim);
    float vals[4];
    float sum = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        uint c = lane + i * 32u;
        float v = (c < p.head_dim) ? float(src[c]) : 0.0f;
        vals[i] = v;
        sum += v;
    }
    float mean = simd_sum(sum) / float(p.head_dim);

    float var_sum = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        float diff = vals[i] - mean;
        vals[i] = diff;
        var_sum = fma(diff, diff, var_sum);
    }
    float inv_std = rsqrt(simd_sum(var_sum) / float(p.head_dim) + p.eps);

    float amax = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
        uint c = lane + i * 32u;
        if (c < p.head_dim) {
            float v = fma(vals[i] * inv_std, float(k_norm_w[c]), float(k_norm_b[c]));
            vals[i] = v;
            amax = max(amax, fabs(v));
        }
    }
    amax = simd_max(amax);
    float k_scale = nc_ue8m0_scale(amax, p.amax_floor);
    float inv_scale = (k_scale == 0.0f) ? 0.0f : (1.0f / k_scale);

    device uchar* dst = k_cache + cache_off + long(pos) * 132L;
    for (uint i = 0u; i < 4u; ++i) {
        uint c = lane + i * 32u;
        if (c < p.head_dim) dst[c] = nc_f32_to_fp8_e4m3(vals[i] * inv_scale);
    }
    if (lane == 0u) {
        *reinterpret_cast<device float*>(dst + p.head_dim) = k_scale;
    }
}

kernel void nc_indexer_score(
    device const uchar* q_fp8 [[buffer(0)]],
    device const float* w_scaled [[buffer(1)]],
    device const uchar* k_cache [[buffer(2)]],
    device float* score_scratch [[buffer(3)]],
    device const int* d_pos [[buffer(4)]],
    device const int* d_slots [[buffer(5)]],
    constant NcIdxScoreParams& p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint t = gid.y;
    if (t >= p.T) return;
    int pos = (p.is_batch != 0u) ? d_pos[t] : (((p.use_dpos != 0u) ? d_pos[0] : int(p.start_pos)) + int(t));
    uint seq_len = uint(pos + 1);
    if (seq_len <= p.topk) return;

    uint j = gid.x;
    if (j >= seq_len) return;

    long cache_off = (p.is_batch != 0u) ? (long(d_slots[t]) * long(p.slot_stride)) : 0L;
    device const uchar* k_row = k_cache + cache_off + long(j) * 132L;
    float s_k = *reinterpret_cast<device const float*>(k_row + p.head_dim);
    float total = 0.0f;

    for (uint h = 0u; h < p.n_heads; ++h) {
        device const uchar* q_row = q_fp8 + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
        float d = 0.0f;
        for (uint c = 0u; c < p.head_dim; c += 4u) {
            uchar4 qb = *reinterpret_cast<device const uchar4*>(q_row + c);
            uchar4 kb = *reinterpret_cast<device const uchar4*>(k_row + c);
            float4 qf = float4(kNcE4M3Lut[qb.x], kNcE4M3Lut[qb.y], kNcE4M3Lut[qb.z], kNcE4M3Lut[qb.w]);
            float4 kf = float4(kNcE4M3Lut[kb.x], kNcE4M3Lut[kb.y], kNcE4M3Lut[kb.z], kNcE4M3Lut[kb.w]);
            d += dot(qf, kf);
        }
        float val = d * s_k;
        if (val > 0.0f) total = fma(w_scaled[long(t) * long(p.n_heads) + long(h)], val, total);
    }
    score_scratch[long(t) * long(p.max_seq) + long(j)] = total;
}

inline uint nc_f32_to_sortable_u32(float v) {
    if (isnan(v)) return 0u;
    uint bits = as_type<uint>(v);
    return (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
}

kernel void nc_indexer_select_topk(
    device const float* score_scratch [[buffer(0)]],
    device int* topk_indices [[buffer(1)]],
    device const int* d_pos [[buffer(2)]],
    constant NcIdxTopkParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    int pos = (p.is_batch != 0u) ? d_pos[t] : (((p.use_dpos != 0u) ? d_pos[0] : int(p.start_pos)) + int(t));
    uint seq_len = uint(pos + 1);
    device int* out = topk_indices + long(t) * long(p.topk);

    if (seq_len <= p.topk) {
        for (uint i = tid; i < p.topk; i += tg_size) {
            out[i] = (i < seq_len) ? int(i) : -1;
        }
        return;
    }

    device const float* scores = score_scratch + long(t) * long(p.max_seq);
    threadgroup atomic_uint s_hist[2048];
    threadgroup uint s_block_sum[8];
    threadgroup uint s_meta[4];
    threadgroup atomic_uint s_write_idx;

    const uint lane = tid & 31u;
    const uint sg = tid >> 5u;

    for (uint b = tid; b < 2048u; b += tg_size) {
        atomic_store_explicit(&s_hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < seq_len; j += tg_size) {
        uint key = nc_f32_to_sortable_u32(scores[j]);
        atomic_fetch_add_explicit(&s_hist[key >> 21u], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_sum = 0u;
    uint b_base = sg * 256u;
    for (uint i = lane; i < 256u; i += 32u) {
        sg_sum += atomic_load_explicit(&s_hist[b_base + i], memory_order_relaxed);
    }
    sg_sum = simd_sum(sg_sum);
    if (lane == 0u) s_block_sum[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cum = 0u;
        int blk = 0;
        for (int b = 7; b >= 0; --b) {
            uint cnt = s_block_sum[b];
            if (cum + cnt >= p.topk) {
                blk = b;
                break;
            }
            cum += cnt;
        }
        uint b1 = uint(blk) * 256u;
        for (int i = 255; i >= 0; --i) {
            uint idx = uint(blk) * 256u + uint(i);
            uint cnt = atomic_load_explicit(&s_hist[idx], memory_order_relaxed);
            if (cum + cnt >= p.topk) {
                b1 = idx;
                break;
            }
            cum += cnt;
        }
        s_meta[0] = b1;
        s_meta[1] = cum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b1 = s_meta[0];
    const uint above1 = s_meta[1];

    for (uint b = tid; b < 2048u; b += tg_size) {
        atomic_store_explicit(&s_hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < seq_len; j += tg_size) {
        uint key = nc_f32_to_sortable_u32(scores[j]);
        if ((key >> 21u) == b1) {
            atomic_fetch_add_explicit(&s_hist[(key >> 10u) & 2047u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sg_sum = 0u;
    for (uint i = lane; i < 256u; i += 32u) {
        sg_sum += atomic_load_explicit(&s_hist[b_base + i], memory_order_relaxed);
    }
    sg_sum = simd_sum(sg_sum);
    if (lane == 0u) s_block_sum[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cum = above1;
        int blk = 0;
        for (int b = 7; b >= 0; --b) {
            uint cnt = s_block_sum[b];
            if (cum + cnt >= p.topk) {
                blk = b;
                break;
            }
            cum += cnt;
        }
        uint b2 = uint(blk) * 256u;
        for (int i = 255; i >= 0; --i) {
            uint idx = uint(blk) * 256u + uint(i);
            uint cnt = atomic_load_explicit(&s_hist[idx], memory_order_relaxed);
            if (cum + cnt >= p.topk) {
                b2 = idx;
                break;
            }
            cum += cnt;
        }
        s_meta[2] = (b1 << 11u) | b2;
        s_meta[3] = cum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thresh_hi = s_meta[2];
    const uint above2 = s_meta[3];

    for (uint b = tid; b < 1024u; b += tg_size) {
        atomic_store_explicit(&s_hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = tid; j < seq_len; j += tg_size) {
        uint key = nc_f32_to_sortable_u32(scores[j]);
        if ((key >> 10u) == thresh_hi) {
            atomic_fetch_add_explicit(&s_hist[key & 1023u], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    sg_sum = 0u;
    uint b3_base = sg * 128u;
    for (uint i = lane; i < 128u; i += 32u) {
        sg_sum += atomic_load_explicit(&s_hist[b3_base + i], memory_order_relaxed);
    }
    sg_sum = simd_sum(sg_sum);
    if (lane == 0u) s_block_sum[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint cum = above2;
        int blk = 0;
        for (int b = 7; b >= 0; --b) {
            uint cnt = s_block_sum[b];
            if (cum + cnt >= p.topk) {
                blk = b;
                break;
            }
            cum += cnt;
        }
        uint b3 = uint(blk) * 128u;
        for (int i = 127; i >= 0; --i) {
            uint idx = uint(blk) * 128u + uint(i);
            uint cnt = atomic_load_explicit(&s_hist[idx], memory_order_relaxed);
            if (cum + cnt >= p.topk) {
                b3 = idx;
                break;
            }
            cum += cnt;
        }
        s_meta[2] = (thresh_hi << 10u) | b3;
        atomic_store_explicit(&s_write_idx, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thresh_full = s_meta[2];
    for (uint j = tid; j < seq_len; j += tg_size) {
        uint key = nc_f32_to_sortable_u32(scores[j]);
        if (key > thresh_full) {
            uint slot = atomic_fetch_add_explicit(&s_write_idx, 1u, memory_order_relaxed);
            if (slot < p.topk) out[slot] = int(j);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (atomic_load_explicit(&s_write_idx, memory_order_relaxed) < p.topk) {
        for (uint j = tid; j < seq_len; j += tg_size) {
            uint key = nc_f32_to_sortable_u32(scores[j]);
            if (key == thresh_full) {
                uint slot = atomic_fetch_add_explicit(&s_write_idx, 1u, memory_order_relaxed);
                if (slot < p.topk) out[slot] = int(j);
            }
        }
    }
}

kernel void nc_kv_fp8_cache_write(
    device const bfloat* k [[buffer(0)]],
    device const bfloat* v [[buffer(1)]],
    device uchar* kv_cache [[buffer(2)]],
    device const int* d_pos [[buffer(3)]],
    device const int* d_slots [[buffer(4)]],
    constant NcKvWriteParams& p [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    int pos = (p.is_batch != 0u) ? d_pos[t] : (((p.use_dpos != 0u) ? d_pos[0] : int(p.start_pos)) + int(t));
    long cache_off = (p.is_batch != 0u) ? (long(d_slots[t]) * long(p.slot_stride)) : 0L;

    device uchar* row = kv_cache + cache_off + long(pos) * 528L;
    device float* scales = reinterpret_cast<device float*>(row + 2u * p.head_dim);

    for (uint part = 0u; part < 2u; ++part) {
        device const bfloat* src = (part == 0u) ? (k + long(t) * long(p.head_dim)) : (v + long(t) * long(p.head_dim));
        for (uint g = 0u; g < p.head_dim / 128u; ++g) {
            float vals[4];
            float amax = 0.0f;
            for (uint i = 0u; i < 4u; ++i) {
                uint c = g * 128u + lane + i * 32u;
                float x = float(src[c]);
                vals[i] = x;
                amax = max(amax, fabs(x));
            }
            amax = simd_max(amax);
            float sc = nc_ue8m0_scale(amax, p.amax_floor);
            float inv_sc = (sc == 0.0f) ? 0.0f : (1.0f / sc);
            for (uint i = 0u; i < 4u; ++i) {
                uint c = g * 128u + lane + i * 32u;
                row[part * p.head_dim + c] = nc_f32_to_fp8_e4m3(vals[i] * inv_sc);
            }
            if (lane == 0u) {
                scales[part * (p.head_dim / 128u) + g] = sc;
            }
        }
    }
}

kernel void nc_sparse_mqa_attn(
    device const bfloat* q [[buffer(0)]],
    device const uchar* kv_cache [[buffer(1)]],
    device const int* topk_indices [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    device const int* d_slots [[buffer(4)]],
    constant NcSparseMqaParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    long cache_off = (p.is_batch != 0u) ? (long(d_slots[t]) * long(p.slot_stride)) : 0L;
    device const bfloat* q_row = q + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    device const int* idx_row = topk_indices + long(t) * long(p.topk);

    float q_reg[8];
    float acc[8];
    for (uint i = 0u; i < 8u; ++i) {
        q_reg[i] = float(q_row[lane + i * 32u]);
        acc[i] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;

    for (uint step = 0u; step < p.topk; ++step) {
        int j = idx_row[step];
        if (j < 0) break;
        device const uchar* row = kv_cache + cache_off + long(j) * 528L;
        device const float* scales = reinterpret_cast<device const float*>(row + 2u * p.head_dim);
        float sk0 = scales[0];
        float sk1 = scales[1];
        float sv0 = scales[2];
        float sv1 = scales[3];

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (uint i = 0u; i < 4u; ++i) {
            uint c = lane + i * 32u;
            dot0 = fma(q_reg[i], kNcE4M3Lut[row[c]], dot0);
            dot1 = fma(q_reg[i + 4u], kNcE4M3Lut[row[128u + c]], dot1);
        }
        float qk = (simd_sum(dot0) * sk0 + simd_sum(dot1) * sk1) * p.scale;

        float m_new = max(m_i, qk);
        float alpha = exp(m_i - m_new);
        float pv = exp(qk - m_new);
        l_i = l_i * alpha + pv;
        m_i = m_new;

        float p_sv0 = pv * sv0;
        float p_sv1 = pv * sv1;
        for (uint i = 0u; i < 4u; ++i) {
            uint c = lane + i * 32u;
            acc[i] = fma(p_sv0, kNcE4M3Lut[row[256u + c]], acc[i] * alpha);
            acc[i + 4u] = fma(p_sv1, kNcE4M3Lut[row[384u + c]], acc[i + 4u] * alpha);
        }
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    device bfloat* dst = out + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    for (uint i = 0u; i < 8u; ++i) {
        dst[lane + i * 32u] = bfloat(acc[i] * inv_l);
    }
}

struct NcSparseMqaSplitParams {
    uint T;
    uint n_heads;
    uint head_dim;
    uint topk;
    uint is_batch;
    uint slot_stride;
    float scale;
    uint num_splits;
};

kernel void nc_sparse_mqa_attn_splitk(
    device const bfloat* q [[buffer(0)]],
    device const uchar* kv_cache [[buffer(1)]],
    device const int* topk_indices [[buffer(2)]],
    device float* part_o [[buffer(3)]],
    device float* part_ml [[buffer(4)]],
    device const int* d_slots [[buffer(5)]],
    constant NcSparseMqaSplitParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint sp = tgid.x;
    const uint t = tgid.y;
    const uint h_base = tgid.z * 16u;
    if (sp >= p.num_splits || t >= p.T || h_base >= p.n_heads) return;

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint h0 = h_base + sg * 4u;
    const long cache_off = (p.is_batch != 0u) ? (long(d_slots[t]) * long(p.slot_stride)) : 0L;
    device const int* idx_row = topk_indices + long(t) * long(p.topk);

    float q_reg[4][8];
    float acc[4][8];
    float m_i[4];
    float l_i[4];
    for (uint g = 0u; g < 4u; ++g) {
        uint h = h0 + g;
        m_i[g] = -INFINITY;
        l_i[g] = 0.0f;
        if (h < p.n_heads) {
            device const bfloat* q_row = q + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
            for (uint i = 0u; i < 8u; ++i) {
                q_reg[g][i] = float(q_row[lane + i * 32u]);
                acc[g][i] = 0.0f;
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) {
                q_reg[g][i] = 0.0f;
                acc[g][i] = 0.0f;
            }
        }
    }

    const uint chunk = (p.topk + p.num_splits - 1u) / p.num_splits;
    const uint s_beg = sp * chunk;
    const uint s_end = min(p.topk, s_beg + chunk);

    threadgroup float s_k[256];
    threadgroup float s_v[256];

    for (uint step = s_beg; step < s_end; ++step) {
        int j = idx_row[step];
        if (j < 0) break;
        device const uchar* row = kv_cache + cache_off + long(j) * 528L;
        device const float* scales = reinterpret_cast<device const float*>(row + 512u);
        s_k[tid] = kNcE4M3Lut[row[tid]] * scales[0];
        s_k[tid + 128u] = kNcE4M3Lut[row[tid + 128u]] * scales[1];
        s_v[tid] = kNcE4M3Lut[row[256u + tid]] * scales[2];
        s_v[tid + 128u] = kNcE4M3Lut[row[384u + tid]] * scales[3];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float kv[8];
        float vv[8];
        for (uint i = 0u; i < 8u; ++i) {
            kv[i] = s_k[lane + i * 32u];
            vv[i] = s_v[lane + i * 32u];
        }
        for (uint g = 0u; g < 4u; ++g) {
            if (h0 + g >= p.n_heads) break;
            float dot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) {
                dot = fma(q_reg[g][i], kv[i], dot);
            }
            float qk = simd_sum(dot) * p.scale;
            float m_new = max(m_i[g], qk);
            float alpha = (l_i[g] > 0.0f) ? exp(m_i[g] - m_new) : 0.0f;
            float pv = exp(qk - m_new);
            l_i[g] = l_i[g] * alpha + pv;
            m_i[g] = m_new;
            for (uint i = 0u; i < 8u; ++i) {
                acc[g][i] = fma(pv, vv[i], acc[g][i] * alpha);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint g = 0u; g < 4u; ++g) {
        uint h = h0 + g;
        if (h >= p.n_heads) break;
        long base = (long(sp) * long(p.T) + long(t)) * long(p.n_heads) + long(h);
        device float* po = part_o + base * long(p.head_dim);
        for (uint i = 0u; i < 8u; ++i) {
            po[lane + i * 32u] = acc[g][i];
        }
        if (lane == 0u) {
            part_ml[base * 2L] = m_i[g];
            part_ml[base * 2L + 1L] = l_i[g];
        }
    }
}

kernel void nc_sparse_mqa_attn_reduce(
    device const float* part_o [[buffer(0)]],
    device const float* part_ml [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NcSparseMqaSplitParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    float m_tot = -INFINITY;
    float l_tot = 0.0f;
    float acc[8];
    for (uint i = 0u; i < 8u; ++i) acc[i] = 0.0f;

    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        long base = (long(sp) * long(p.T) + long(t)) * long(p.n_heads) + long(h);
        float m_s = part_ml[base * 2L];
        float l_s = part_ml[base * 2L + 1L];
        if (l_s <= 0.0f) continue;
        float m_new = max(m_tot, m_s);
        float a_old = (l_tot > 0.0f) ? exp(m_tot - m_new) : 0.0f;
        float a_new = exp(m_s - m_new);
        l_tot = l_tot * a_old + l_s * a_new;
        m_tot = m_new;
        device const float* po = part_o + base * long(p.head_dim);
        for (uint i = 0u; i < 8u; ++i) {
            acc[i] = acc[i] * a_old + po[lane + i * 32u] * a_new;
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    device bfloat* dst = out + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    for (uint i = 0u; i < 8u; ++i) {
        dst[lane + i * 32u] = bfloat(acc[i] * inv_l);
    }
}

kernel void nc_moe_router_topk(
    device const float* logits [[buffer(0)]],
    device const float* biases [[buffer(1)]],
    device int* topk_ids [[buffer(2)]],
    device float* topk_wts [[buffer(3)]],
    constant NcRouterParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    device const float* row = logits + long(t) * long(p.E);
    device int* out_ids = topk_ids + long(t) * long(p.K);
    device float* out_wts = topk_wts + long(t) * long(p.K);

    threadgroup float s_keys[1024];
    threadgroup float s_scores[1024];
    threadgroup float s_wval[32];
    threadgroup int s_widx[32];
    threadgroup int s_sel_ids[32];
    threadgroup float s_sel_scores[32];

    for (uint e = tid; e < p.E; e += tg_size) {
        float l = row[e];
        float s = nc_sigmoid(l);
        float b = (p.has_bias != 0u) ? biases[e] : 0.0f;
        s_scores[e] = s;
        s_keys[e] = (p.bias_on_logits != 0u) ? (l + b) : (s + b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint n_sg = tg_size >> 5u;

    for (uint k = 0u; k < p.K; ++k) {
        float bv = -1e30f;
        int bi = int(p.E);
        for (uint e = tid; e < p.E; e += tg_size) {
            float kv = s_keys[e];
            if (kv > bv || (kv == bv && int(e) < bi)) {
                bv = kv;
                bi = int(e);
            }
        }
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float ov = simd_shuffle_xor(bv, ushort(offset));
            int oi = simd_shuffle_xor(bi, ushort(offset));
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[sg] = bv;
            s_widx[sg] = bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            float wbv = (lane < n_sg) ? s_wval[lane] : -1e30f;
            int wbi = (lane < n_sg) ? s_widx[lane] : int(p.E);
            for (uint offset = 16u; offset > 0u; offset >>= 1u) {
                float ov = simd_shuffle_xor(wbv, ushort(offset));
                int oi = simd_shuffle_xor(wbi, ushort(offset));
                if (ov > wbv || (ov == wbv && oi < wbi)) {
                    wbv = ov;
                    wbi = oi;
                }
            }
            if (lane == 0u) {
                s_sel_ids[k] = wbi;
                s_sel_scores[k] = (wbi < int(p.E)) ? s_scores[wbi] : 0.0f;
                if (wbi < int(p.E)) s_keys[wbi] = -1e30f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float sum = 0.0f;
        for (uint k = 0u; k < p.K; ++k) sum += s_sel_scores[k];
        float inv_sum = (sum > 0.0f) ? (p.routed_scale / sum) : 0.0f;
        for (uint k = 0u; k < p.K; ++k) {
            out_ids[k] = s_sel_ids[k];
            out_wts[k] = s_sel_scores[k] * inv_sum;
        }
    }
}

kernel void nc_mxfp4_expert_w1_clamped_relu2(
    device const bfloat* h_lat [[buffer(0)]],
    device const int* expert_ids [[buffer(1)]],
    device const uchar* w1_packed [[buffer(2)]],
    device const uchar* w1_scale [[buffer(3)]],
    device bfloat* inter_out [[buffer(4)]],
    constant NcMoeW1Params& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg_dims [[threads_per_threadgroup]])
{
    uint tg_size = tg_dims.x;
    uint k_idx = tgid.y;
    uint t = tgid.z;
    if (k_idx >= p.K || t >= p.T) return;
    int eid = expert_ids[long(t) * long(p.K) + long(k_idx)];
    if (eid < 0) return;

    uint sub_id = tid >> 3u;
    uint lane8 = tid & 7u;
    uint rows_per_tg = tg_size >> 3u;
    uint row = tgid.x * rows_per_tg + sub_id;
    if (row >= p.I) return;

    uint half_d = p.D_lat >> 1u;
    uint n_blocks = p.D_lat >> 5u;
    device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(h_lat + long(t) * long(p.D_lat));
    device const uint4* w_row = reinterpret_cast<device const uint4*>(w1_packed + (long(eid) * long(p.I) + long(row)) * long(half_d));
    device const uchar* s_row = w1_scale + (long(eid) * long(p.I) + long(row)) * long(n_blocks);

    float acc = 0.0f;
    for (uint blk = lane8; blk < n_blocks; blk += 8u) {
        float sc = nc_e8m0_to_f32(s_row[blk]);
        uint4 wv = w_row[blk];
        uint words[4] = {wv.x, wv.y, wv.z, wv.w};
        float blk_acc = 0.0f;
        for (uint g = 0u; g < 4u; ++g) {
            uint w = words[g];
            float4 xa = float4(x4[blk * 8u + g * 2u + 0u]);
            float4 xb = float4(x4[blk * 8u + g * 2u + 1u]);
            float4 wa = float4(kNcE2M1Lut[w & 0xFu], kNcE2M1Lut[(w >> 4u) & 0xFu], kNcE2M1Lut[(w >> 8u) & 0xFu], kNcE2M1Lut[(w >> 12u) & 0xFu]);
            float4 wb = float4(kNcE2M1Lut[(w >> 16u) & 0xFu], kNcE2M1Lut[(w >> 20u) & 0xFu], kNcE2M1Lut[(w >> 24u) & 0xFu], kNcE2M1Lut[(w >> 28u) & 0xFu]);
            blk_acc += dot(xa, wa) + dot(xb, wb);
        }
        acc = fma(blk_acc, sc, acc);
    }
    acc += simd_shuffle_xor(acc, ushort(4u));
    acc += simd_shuffle_xor(acc, ushort(2u));
    acc += simd_shuffle_xor(acc, ushort(1u));
    if (lane8 == 0u) {
        inter_out[(long(t) * long(p.K) + long(k_idx)) * long(p.I) + long(row)] = bfloat(nc_clamped_relu2(acc, p.clamp_scale));
    }
}

kernel void nc_mxfp4_expert_w2_accum(
    device const bfloat* inter_in [[buffer(0)]],
    device const int* expert_ids [[buffer(1)]],
    device const float* topk_wts [[buffer(2)]],
    device const uchar* w2_packed [[buffer(3)]],
    device const uchar* w2_scale [[buffer(4)]],
    device bfloat* y_lat [[buffer(5)]],
    constant NcMoeW2Params& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint row = tgid.x;
    uint t = tgid.y;
    if (row >= p.D_lat || t >= p.T) return;

    uint half_i = p.I >> 1u;
    uint n_blocks = p.I >> 5u;
    float total = 0.0f;

    for (uint k_idx = 0u; k_idx < p.K; ++k_idx) {
        int eid = expert_ids[long(t) * long(p.K) + long(k_idx)];
        if (eid < 0) continue;
        float wt = topk_wts[long(t) * long(p.K) + long(k_idx)];
        device const bfloat4* x4 = reinterpret_cast<device const bfloat4*>(inter_in + (long(t) * long(p.K) + long(k_idx)) * long(p.I));
        device const uint4* w_row = reinterpret_cast<device const uint4*>(w2_packed + (long(eid) * long(p.D_lat) + long(row)) * long(half_i));
        device const uchar* s_row = w2_scale + (long(eid) * long(p.D_lat) + long(row)) * long(n_blocks);

        float acc = 0.0f;
        for (uint blk = tid; blk < n_blocks; blk += 128u) {
            float sc = nc_e8m0_to_f32(s_row[blk]);
            uint4 wv = w_row[blk];
            uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            float blk_acc = 0.0f;
            for (uint g = 0u; g < 4u; ++g) {
                uint w = words[g];
                float4 xa = float4(x4[blk * 8u + g * 2u + 0u]);
                float4 xb = float4(x4[blk * 8u + g * 2u + 1u]);
                float4 wa = float4(kNcE2M1Lut[w & 0xFu], kNcE2M1Lut[(w >> 4u) & 0xFu], kNcE2M1Lut[(w >> 8u) & 0xFu], kNcE2M1Lut[(w >> 12u) & 0xFu]);
                float4 wb = float4(kNcE2M1Lut[(w >> 16u) & 0xFu], kNcE2M1Lut[(w >> 20u) & 0xFu], kNcE2M1Lut[(w >> 24u) & 0xFu], kNcE2M1Lut[(w >> 28u) & 0xFu]);
                blk_acc += dot(xa, wa) + dot(xb, wb);
            }
            acc = fma(blk_acc, sc, acc);
        }
        total = fma(acc, wt, total);
    }

    threadgroup float s_red[4];
    total = simd_sum(total);
    if (lane == 0u) s_red[sgitg] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        y_lat[long(t) * long(p.D_lat) + long(row)] = bfloat(s_red[0] + s_red[1] + s_red[2] + s_red[3]);
    }
}

kernel void nc_moe_group_sort(
    device const int* expert_ids [[buffer(0)]],
    device int* expert_offsets [[buffer(1)]],
    device int* sorted_pair_idx [[buffer(2)]],
    device int* active_experts [[buffer(3)]],
    device uint* active_count [[buffer(4)]],
    constant NcMoeGroupSortParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup uint offsets[513];
    for (uint e = tid; e < p.E; e += tg_size) atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.T * p.K;
    for (uint i = tid; i < total; i += tg_size) {
        int e = expert_ids[i];
        if (e >= 0 && uint(e) < p.E) atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        uint n_act = 0u;
        for (uint e = 0u; e < p.E; ++e) {
            uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = acc;
            expert_offsets[e] = int(acc);
            if (c > 0u) {
                active_experts[n_act++] = int(e);
            }
            acc += c;
            atomic_store_explicit(&counts[e], offsets[e], memory_order_relaxed);
        }
        offsets[p.E] = acc;
        expert_offsets[p.E] = int(acc);
        active_count[0] = n_act;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += tg_size) {
        int e = expert_ids[i];
        if (e >= 0 && uint(e) < p.E) {
            uint dst = atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
            sorted_pair_idx[dst] = int(i);
        }
    }
}

kernel void nc_mxfp4_expert_w1_grouped(
    device const bfloat* h_lat [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count [[buffer(4)]],
    device const uchar* w1_packed [[buffer(5)]],
    device const uchar* w1_scale [[buffer(6)]],
    device bfloat* inter_out [[buffer(7)]],
    constant NcMoeGroupedW1Params& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    int eid = active_experts[act_idx];
    uint start = uint(expert_offsets[eid]);
    uint end = uint(expert_offsets[eid + 1]);
    uint count = end - start;
    if (count == 0u) return;

    uint n0 = tgid.x * 64u;
    if (n0 >= p.I) return;

    uint half_d = p.D_lat >> 1u;
    uint n_blocks = p.D_lat >> 5u;

#if __METAL_VERSION__ >= 400
    threadgroup bfloat sA[32 * 64];
    threadgroup bfloat sB[64 * 64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2u;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;

    for (uint m_off = 0u; m_off < count; m_off += 32u) {
        uint tile_m = min(32u, count - m_off);
        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cOut.get_capacity(); ++i) if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.D_lat; k0 += 64u) {
            uint gk = k0 + a_c;
            threadgroup bfloat4* dst_a = reinterpret_cast<threadgroup bfloat4*>(sA + a_r * 64u + a_c);
            if (a_r < tile_m && gk + 16u <= p.D_lat) {
                int pair = sorted_pair_idx[start + m_off + a_r];
                uint tok = uint(pair) / p.K;
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(h_lat + long(tok) * long(p.D_lat) + long(gk));
                dst_a[0] = xp[0];
                dst_a[1] = xp[1];
                dst_a[2] = xp[2];
                dst_a[3] = xp[3];
            } else {
                dst_a[0] = bfloat4(bfloat(0.0f));
                dst_a[1] = bfloat4(bfloat(0.0f));
                dst_a[2] = bfloat4(bfloat(0.0f));
                dst_a[3] = bfloat4(bfloat(0.0f));
            }

            uint b_gk = k0 + b_c;
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
                if (gn < p.I && b_gk + 16u <= p.D_lat) {
                    uint blk = b_gk >> 5u;
                    float sc = nc_e8m0_to_f32(w1_scale[(long(eid) * long(p.I) + long(gn)) * long(n_blocks) + long(blk)]);
                    uint2 bw = *reinterpret_cast<device const uint2*>(w1_packed + (long(eid) * long(p.I) + long(gn)) * long(half_d) + long(b_gk >> 1u));
                    uint w0 = bw.x;
                    uint w1 = bw.y;
                    dst_b[0] = bfloat4(float4(kNcE2M1Lut[w0 & 0xFu], kNcE2M1Lut[(w0 >> 4u) & 0xFu], kNcE2M1Lut[(w0 >> 8u) & 0xFu], kNcE2M1Lut[(w0 >> 12u) & 0xFu]) * sc);
                    dst_b[1] = bfloat4(float4(kNcE2M1Lut[(w0 >> 16u) & 0xFu], kNcE2M1Lut[(w0 >> 20u) & 0xFu], kNcE2M1Lut[(w0 >> 24u) & 0xFu], kNcE2M1Lut[(w0 >> 28u) & 0xFu]) * sc);
                    dst_b[2] = bfloat4(float4(kNcE2M1Lut[w1 & 0xFu], kNcE2M1Lut[(w1 >> 4u) & 0xFu], kNcE2M1Lut[(w1 >> 8u) & 0xFu], kNcE2M1Lut[(w1 >> 12u) & 0xFu]) * sc);
                    dst_b[3] = bfloat4(float4(kNcE2M1Lut[(w1 >> 16u) & 0xFu], kNcE2M1Lut[(w1 >> 20u) & 0xFu], kNcE2M1Lut[(w1 >> 24u) & 0xFu], kNcE2M1Lut[(w1 >> 28u) & 0xFu]) * sc);
                } else {
                    dst_b[0] = bfloat4(bfloat(0.0f));
                    dst_b[1] = bfloat4(bfloat(0.0f));
                    dst_b[2] = bfloat4(bfloat(0.0f));
                    dst_b[3] = bfloat4(bfloat(0.0f));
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
                if (lm < tile_m && gn < p.I) {
                    int pair = sorted_pair_idx[start + m_off + lm];
                    inter_out[long(pair) * long(p.I) + long(gn)] = bfloat(nc_clamped_relu2(cOut[i], p.clamp_scale));
                }
            }
        }
    }
#else
    for (uint m = 0u; m < count; ++m) {
        int pair = sorted_pair_idx[start + m];
        uint tok = uint(pair) / p.K;
        device const bfloat* x = h_lat + long(tok) * long(p.D_lat);
        for (uint ln = tid; ln < 64u; ln += 128u) {
            uint gn = n0 + ln;
            if (gn >= p.I) continue;
            float acc = 0.0f;
            device const uchar* w_row = w1_packed + (long(eid) * long(p.I) + long(gn)) * long(half_d);
            device const uchar* s_row = w1_scale + (long(eid) * long(p.I) + long(gn)) * long(n_blocks);
            for (uint blk = 0u; blk < n_blocks; ++blk) {
                float sc = nc_e8m0_to_f32(s_row[blk]);
                float bacc = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar byte = w_row[blk * 16u + j];
                    bacc = fma(float(x[blk * 32u + 2u * j]), kNcE2M1Lut[byte & 0xFu], bacc);
                    bacc = fma(float(x[blk * 32u + 2u * j + 1u]), kNcE2M1Lut[byte >> 4u], bacc);
                }
                acc = fma(bacc, sc, acc);
            }
            inter_out[long(pair) * long(p.I) + long(gn)] = bfloat(nc_clamped_relu2(acc, p.clamp_scale));
        }
    }
#endif
}

kernel void nc_mxfp4_expert_w2_grouped(
    device const bfloat* inter_in [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count [[buffer(4)]],
    device const float* topk_wts [[buffer(5)]],
    device const uchar* w2_packed [[buffer(6)]],
    device const uchar* w2_scale [[buffer(7)]],
    device float* pair_out [[buffer(8)]],
    constant NcMoeGroupedW2Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    int eid = active_experts[act_idx];
    uint start = uint(expert_offsets[eid]);
    uint end = uint(expert_offsets[eid + 1]);
    uint count = end - start;
    if (count == 0u) return;

    uint n0 = tgid.x * 64u;
    if (n0 >= p.D_lat) return;

    uint half_i = p.I >> 1u;
    uint n_blocks = p.I >> 5u;

#if __METAL_VERSION__ >= 400
    threadgroup bfloat sA[32 * 64];
    threadgroup bfloat sB[64 * 64];

    auto tA = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(sA, extents<int32_t, 64, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(sB, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;

    uint a_r = tid >> 2u;
    uint a_c = (tid & 3u) * 16u;
    uint b_r0 = tid >> 2u;
    uint b_c = (tid & 3u) * 16u;

    for (uint m_off = 0u; m_off < count; m_off += 32u) {
        uint tile_m = min(32u, count - m_off);
        auto cOut = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        for (uint i = 0u; i < cOut.get_capacity(); ++i) if (cOut.is_valid_element(i)) cOut[i] = 0.0f;

        for (uint k0 = 0u; k0 < p.I; k0 += 64u) {
            uint gk = k0 + a_c;
            threadgroup bfloat4* dst_a = reinterpret_cast<threadgroup bfloat4*>(sA + a_r * 64u + a_c);
            if (a_r < tile_m && gk + 16u <= p.I) {
                int pair = sorted_pair_idx[start + m_off + a_r];
                device const bfloat4* xp = reinterpret_cast<device const bfloat4*>(inter_in + long(pair) * long(p.I) + long(gk));
                dst_a[0] = xp[0];
                dst_a[1] = xp[1];
                dst_a[2] = xp[2];
                dst_a[3] = xp[3];
            } else {
                dst_a[0] = bfloat4(bfloat(0.0f));
                dst_a[1] = bfloat4(bfloat(0.0f));
                dst_a[2] = bfloat4(bfloat(0.0f));
                dst_a[3] = bfloat4(bfloat(0.0f));
            }

            uint b_gk = k0 + b_c;
            for (uint p2 = 0u; p2 < 2u; ++p2) {
                uint br = b_r0 + p2 * 32u;
                uint gn = n0 + br;
                threadgroup bfloat4* dst_b = reinterpret_cast<threadgroup bfloat4*>(sB + br * 64u + b_c);
                if (gn < p.D_lat && b_gk + 16u <= p.I) {
                    uint blk = b_gk >> 5u;
                    float sc = nc_e8m0_to_f32(w2_scale[(long(eid) * long(p.D_lat) + long(gn)) * long(n_blocks) + long(blk)]);
                    uint2 bw = *reinterpret_cast<device const uint2*>(w2_packed + (long(eid) * long(p.D_lat) + long(gn)) * long(half_i) + long(b_gk >> 1u));
                    uint w0 = bw.x;
                    uint w1 = bw.y;
                    dst_b[0] = bfloat4(float4(kNcE2M1Lut[w0 & 0xFu], kNcE2M1Lut[(w0 >> 4u) & 0xFu], kNcE2M1Lut[(w0 >> 8u) & 0xFu], kNcE2M1Lut[(w0 >> 12u) & 0xFu]) * sc);
                    dst_b[1] = bfloat4(float4(kNcE2M1Lut[(w0 >> 16u) & 0xFu], kNcE2M1Lut[(w0 >> 20u) & 0xFu], kNcE2M1Lut[(w0 >> 24u) & 0xFu], kNcE2M1Lut[(w0 >> 28u) & 0xFu]) * sc);
                    dst_b[2] = bfloat4(float4(kNcE2M1Lut[w1 & 0xFu], kNcE2M1Lut[(w1 >> 4u) & 0xFu], kNcE2M1Lut[(w1 >> 8u) & 0xFu], kNcE2M1Lut[(w1 >> 12u) & 0xFu]) * sc);
                    dst_b[3] = bfloat4(float4(kNcE2M1Lut[(w1 >> 16u) & 0xFu], kNcE2M1Lut[(w1 >> 20u) & 0xFu], kNcE2M1Lut[(w1 >> 24u) & 0xFu], kNcE2M1Lut[(w1 >> 28u) & 0xFu]) * sc);
                } else {
                    dst_b[0] = bfloat4(bfloat(0.0f));
                    dst_b[1] = bfloat4(bfloat(0.0f));
                    dst_b[2] = bfloat4(bfloat(0.0f));
                    dst_b[3] = bfloat4(bfloat(0.0f));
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
                if (lm < tile_m && gn < p.D_lat) {
                    int pair = sorted_pair_idx[start + m_off + lm];
                    pair_out[long(pair) * long(p.D_lat) + long(gn)] = cOut[i] * topk_wts[pair];
                }
            }
        }
    }
#else
    for (uint m = 0u; m < count; ++m) {
        int pair = sorted_pair_idx[start + m];
        float wt = topk_wts[pair];
        device const bfloat* x = inter_in + long(pair) * long(p.I);
        for (uint ln = tid; ln < 64u; ln += 128u) {
            uint gn = n0 + ln;
            if (gn >= p.D_lat) continue;
            float acc = 0.0f;
            device const uchar* w_row = w2_packed + (long(eid) * long(p.D_lat) + long(gn)) * long(half_i);
            device const uchar* s_row = w2_scale + (long(eid) * long(p.D_lat) + long(gn)) * long(n_blocks);
            for (uint blk = 0u; blk < n_blocks; ++blk) {
                float sc = nc_e8m0_to_f32(s_row[blk]);
                float bacc = 0.0f;
                for (uint j = 0u; j < 16u; ++j) {
                    uchar byte = w_row[blk * 16u + j];
                    bacc = fma(float(x[blk * 32u + 2u * j]), kNcE2M1Lut[byte & 0xFu], bacc);
                    bacc = fma(float(x[blk * 32u + 2u * j + 1u]), kNcE2M1Lut[byte >> 4u], bacc);
                }
                acc = fma(bacc, sc, acc);
            }
            pair_out[long(pair) * long(p.D_lat) + long(gn)] = acc * wt;
        }
    }
#endif
}

kernel void nc_mxfp4_expert_w1_grouped_small(
    device const bfloat* h_lat [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count [[buffer(4)]],
    device const uchar* w1_packed [[buffer(5)]],
    device const uchar* w1_scale [[buffer(6)]],
    device bfloat* inter_out [[buffer(7)]],
    constant NcMoeGroupedW1Params& p [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    int eid = active_experts[act_idx];
    uint start = uint(expert_offsets[eid]);
    uint end = uint(expert_offsets[eid + 1]);
    uint count = end - start;
    if (count == 0u) return;

    uint sub_id = tid >> 3u;
    uint lane8 = tid & 7u;
    uint rows_per_tg = tg_dims.x >> 3u;
    uint row = tgid.x * rows_per_tg + sub_id;
    if (row >= p.I) return;

    uint half_d = p.D_lat >> 1u;
    uint n_blocks = p.D_lat >> 5u;
    device const uint4* w_row = reinterpret_cast<device const uint4*>(w1_packed + (long(eid) * long(p.I) + long(row)) * long(half_d));
    device const uchar* s_row = w1_scale + (long(eid) * long(p.I) + long(row)) * long(n_blocks);

    for (uint m_off = 0u; m_off < count; m_off += 4u) {
        uint tile_m = min(4u, count - m_off);
        int pairs[4];
        device const bfloat4* xp[4];
        for (uint m = 0u; m < 4u; ++m) {
            uint idx = start + m_off + min(m, tile_m - 1u);
            int pr = sorted_pair_idx[idx];
            pairs[m] = pr;
            uint tok = uint(pr) / p.K;
            xp[m] = reinterpret_cast<device const bfloat4*>(h_lat + long(tok) * long(p.D_lat));
        }

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint blk = lane8; blk < n_blocks; blk += 8u) {
            float sc = nc_e8m0_to_f32(s_row[blk]);
            uint4 wv = w_row[blk];
            uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            for (uint g = 0u; g < 4u; ++g) {
                uint w = words[g];
                float4 wa = float4(kNcE2M1Lut[w & 0xFu], kNcE2M1Lut[(w >> 4u) & 0xFu], kNcE2M1Lut[(w >> 8u) & 0xFu], kNcE2M1Lut[(w >> 12u) & 0xFu]);
                float4 wb = float4(kNcE2M1Lut[(w >> 16u) & 0xFu], kNcE2M1Lut[(w >> 20u) & 0xFu], kNcE2M1Lut[(w >> 24u) & 0xFu], kNcE2M1Lut[(w >> 28u) & 0xFu]);
                uint o0 = blk * 8u + g * 2u;
                b0 += dot(float4(xp[0][o0]), wa) + dot(float4(xp[0][o0 + 1u]), wb);
                if (tile_m > 1u) b1 += dot(float4(xp[1][o0]), wa) + dot(float4(xp[1][o0 + 1u]), wb);
                if (tile_m > 2u) b2 += dot(float4(xp[2][o0]), wa) + dot(float4(xp[2][o0 + 1u]), wb);
                if (tile_m > 3u) b3 += dot(float4(xp[3][o0]), wa) + dot(float4(xp[3][o0 + 1u]), wb);
            }
            a0 = fma(b0, sc, a0);
            if (tile_m > 1u) a1 = fma(b1, sc, a1);
            if (tile_m > 2u) a2 = fma(b2, sc, a2);
            if (tile_m > 3u) a3 = fma(b3, sc, a3);
        }

        a0 += simd_shuffle_xor(a0, ushort(4u));
        a0 += simd_shuffle_xor(a0, ushort(2u));
        a0 += simd_shuffle_xor(a0, ushort(1u));
        if (tile_m > 1u) {
            a1 += simd_shuffle_xor(a1, ushort(4u));
            a1 += simd_shuffle_xor(a1, ushort(2u));
            a1 += simd_shuffle_xor(a1, ushort(1u));
        }
        if (tile_m > 2u) {
            a2 += simd_shuffle_xor(a2, ushort(4u));
            a2 += simd_shuffle_xor(a2, ushort(2u));
            a2 += simd_shuffle_xor(a2, ushort(1u));
        }
        if (tile_m > 3u) {
            a3 += simd_shuffle_xor(a3, ushort(4u));
            a3 += simd_shuffle_xor(a3, ushort(2u));
            a3 += simd_shuffle_xor(a3, ushort(1u));
        }

        if (lane8 == 0u) {
            inter_out[long(pairs[0]) * long(p.I) + long(row)] = bfloat(nc_clamped_relu2(a0, p.clamp_scale));
            if (tile_m > 1u) inter_out[long(pairs[1]) * long(p.I) + long(row)] = bfloat(nc_clamped_relu2(a1, p.clamp_scale));
            if (tile_m > 2u) inter_out[long(pairs[2]) * long(p.I) + long(row)] = bfloat(nc_clamped_relu2(a2, p.clamp_scale));
            if (tile_m > 3u) inter_out[long(pairs[3]) * long(p.I) + long(row)] = bfloat(nc_clamped_relu2(a3, p.clamp_scale));
        }
    }
}

kernel void nc_mxfp4_expert_w2_grouped_small(
    device const bfloat* inter_in [[buffer(0)]],
    device const int* expert_offsets [[buffer(1)]],
    device const int* sorted_pair_idx [[buffer(2)]],
    device const int* active_experts [[buffer(3)]],
    device const uint* active_count [[buffer(4)]],
    device const float* topk_wts [[buffer(5)]],
    device const uchar* w2_packed [[buffer(6)]],
    device const uchar* w2_scale [[buffer(7)]],
    device float* pair_out [[buffer(8)]],
    constant NcMoeGroupedW2Params& p [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint act_idx = tgid.y;
    if (act_idx >= active_count[0]) return;
    int eid = active_experts[act_idx];
    uint start = uint(expert_offsets[eid]);
    uint end = uint(expert_offsets[eid + 1]);
    uint count = end - start;
    if (count == 0u) return;

    uint sub_id = tid >> 3u;
    uint lane8 = tid & 7u;
    uint rows_per_tg = tg_dims.x >> 3u;
    uint row = tgid.x * rows_per_tg + sub_id;
    if (row >= p.D_lat) return;

    uint half_i = p.I >> 1u;
    uint n_blocks = p.I >> 5u;
    device const uint4* w_row = reinterpret_cast<device const uint4*>(w2_packed + (long(eid) * long(p.D_lat) + long(row)) * long(half_i));
    device const uchar* s_row = w2_scale + (long(eid) * long(p.D_lat) + long(row)) * long(n_blocks);

    for (uint m_off = 0u; m_off < count; m_off += 4u) {
        uint tile_m = min(4u, count - m_off);
        int pairs[4];
        device const bfloat4* xp[4];
        for (uint m = 0u; m < 4u; ++m) {
            uint idx = start + m_off + min(m, tile_m - 1u);
            int pr = sorted_pair_idx[idx];
            pairs[m] = pr;
            xp[m] = reinterpret_cast<device const bfloat4*>(inter_in + long(pr) * long(p.I));
        }

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint blk = lane8; blk < n_blocks; blk += 8u) {
            float sc = nc_e8m0_to_f32(s_row[blk]);
            uint4 wv = w_row[blk];
            uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            for (uint g = 0u; g < 4u; ++g) {
                uint w = words[g];
                float4 wa = float4(kNcE2M1Lut[w & 0xFu], kNcE2M1Lut[(w >> 4u) & 0xFu], kNcE2M1Lut[(w >> 8u) & 0xFu], kNcE2M1Lut[(w >> 12u) & 0xFu]);
                float4 wb = float4(kNcE2M1Lut[(w >> 16u) & 0xFu], kNcE2M1Lut[(w >> 20u) & 0xFu], kNcE2M1Lut[(w >> 24u) & 0xFu], kNcE2M1Lut[(w >> 28u) & 0xFu]);
                uint o0 = blk * 8u + g * 2u;
                b0 += dot(float4(xp[0][o0]), wa) + dot(float4(xp[0][o0 + 1u]), wb);
                if (tile_m > 1u) b1 += dot(float4(xp[1][o0]), wa) + dot(float4(xp[1][o0 + 1u]), wb);
                if (tile_m > 2u) b2 += dot(float4(xp[2][o0]), wa) + dot(float4(xp[2][o0 + 1u]), wb);
                if (tile_m > 3u) b3 += dot(float4(xp[3][o0]), wa) + dot(float4(xp[3][o0 + 1u]), wb);
            }
            a0 = fma(b0, sc, a0);
            if (tile_m > 1u) a1 = fma(b1, sc, a1);
            if (tile_m > 2u) a2 = fma(b2, sc, a2);
            if (tile_m > 3u) a3 = fma(b3, sc, a3);
        }

        a0 += simd_shuffle_xor(a0, ushort(4u));
        a0 += simd_shuffle_xor(a0, ushort(2u));
        a0 += simd_shuffle_xor(a0, ushort(1u));
        if (tile_m > 1u) {
            a1 += simd_shuffle_xor(a1, ushort(4u));
            a1 += simd_shuffle_xor(a1, ushort(2u));
            a1 += simd_shuffle_xor(a1, ushort(1u));
        }
        if (tile_m > 2u) {
            a2 += simd_shuffle_xor(a2, ushort(4u));
            a2 += simd_shuffle_xor(a2, ushort(2u));
            a2 += simd_shuffle_xor(a2, ushort(1u));
        }
        if (tile_m > 3u) {
            a3 += simd_shuffle_xor(a3, ushort(4u));
            a3 += simd_shuffle_xor(a3, ushort(2u));
            a3 += simd_shuffle_xor(a3, ushort(1u));
        }

        if (lane8 == 0u) {
            pair_out[long(pairs[0]) * long(p.D_lat) + long(row)] = a0 * topk_wts[pairs[0]];
            if (tile_m > 1u) pair_out[long(pairs[1]) * long(p.D_lat) + long(row)] = a1 * topk_wts[pairs[1]];
            if (tile_m > 2u) pair_out[long(pairs[2]) * long(p.D_lat) + long(row)] = a2 * topk_wts[pairs[2]];
            if (tile_m > 3u) pair_out[long(pairs[3]) * long(p.D_lat) + long(row)] = a3 * topk_wts[pairs[3]];
        }
    }
}

kernel void nc_moe_reduce_pairs(
    device const float* pair_out [[buffer(0)]],
    device bfloat* y_lat [[buffer(1)]],
    constant NcMoeW2Params& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D_lat || t >= p.T) return;
    float sum = 0.0f;
    for (uint k = 0u; k < p.K; ++k) {
        sum += pair_out[(long(t) * long(p.K) + long(k)) * long(p.D_lat) + long(d)];
    }
    y_lat[long(t) * long(p.D_lat) + long(d)] = bfloat(sum);
}

kernel void nc_argmax_f32_batch(
    device const float* logits [[buffer(0)]],
    device int* out_ids [[buffer(1)]],
    constant NcArgmaxParams& p [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    device const float* row = logits + long(t) * long(p.V);
    threadgroup float s_val[32];
    threadgroup int s_idx[32];

    float best_v = -1e30f;
    int best_i = 0;
    uint v4 = p.V >> 2u;
    device const float4* l4 = reinterpret_cast<device const float4*>(row);
    for (uint i = tid; i < v4; i += tg_size) {
        float4 fv = l4[i];
        int base = int(i << 2u);
        if (fv.x > best_v) { best_v = fv.x; best_i = base; }
        if (fv.y > best_v) { best_v = fv.y; best_i = base + 1; }
        if (fv.z > best_v) { best_v = fv.z; best_i = base + 2; }
        if (fv.w > best_v) { best_v = fv.w; best_i = base + 3; }
    }
    for (uint i = (v4 << 2u) + tid; i < p.V; i += tg_size) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = int(i); }
    }

    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    uint n_sg = (tg_size + 31u) >> 5u;
    for (uint offset = 16u; offset > 0u; offset >>= 1u) {
        float ov = simd_shuffle_xor(best_v, ushort(offset));
        int oi = simd_shuffle_xor(best_i, ushort(offset));
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[sg] = best_v;
        s_idx[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        best_v = (lane < n_sg) ? s_val[lane] : -1e30f;
        best_i = (lane < n_sg) ? s_idx[lane] : 0;
        for (uint offset = 16u; offset > 0u; offset >>= 1u) {
            float ov = simd_shuffle_xor(best_v, ushort(offset));
            int oi = simd_shuffle_xor(best_i, ushort(offset));
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) out_ids[t] = best_i;
    }
}

kernel void nc_embed_rows(
    device const int* tok_ids [[buffer(0)]],
    device const bfloat* tok_emb [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NcEmbedRowsParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    int id = tok_ids[t];
    device const bfloat* src = tok_emb + long(id) * long(p.D);
    device bfloat* dst = out + long(t) * long(p.D);
    for (uint d = tid; d < p.D; d += tg_size) dst[d] = src[d];
}

kernel void nc_concat_2d_bf16(
    device const bfloat* a [[buffer(0)]],
    device const bfloat* b [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NcConcatParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    device const bfloat* sa = a + long(t) * long(p.D);
    device const bfloat* sb = b + long(t) * long(p.D);
    device bfloat* dst = out + long(t) * 2L * long(p.D);
    for (uint d = tid; d < p.D; d += tg_size) {
        dst[d] = sa[d];
        dst[p.D + d] = sb[d];
    }
}

kernel void nc_residual_add_bf16(
    device bfloat* res [[buffer(0)]],
    device const bfloat* a [[buffer(1)]],
    device const bfloat* b [[buffer(2)]],
    constant NcResAddParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.n_elems) return;
    float v = float(res[gid]) + float(a[gid]);
    if (p.has_b != 0u) v += float(b[gid]);
    res[gid] = bfloat(v);
}

kernel void nc_gdp_qkvg_conv_split(
    device const bfloat* qkvg_in [[buffer(0)]],
    device const bfloat* w_conv [[buffer(1)]],
    device bfloat* conv_state [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_out [[buffer(4)]],
    device bfloat* v_out [[buffer(5)]],
    device bfloat* g_out [[buffer(6)]],
    device bfloat* conv_ckpts [[buffer(7)]],
    device const int* d_slots [[buffer(8)]],
    constant NcGdpQkvgConvParams& p [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint conv_dim = p.q_dim + p.k_dim + p.v_dim;
    uint total_dim = conv_dim + p.g_dim;
    uint c = gid.x;
    if (c >= total_dim) return;

    if (c >= conv_dim) {
        uint gc = c - conv_dim;
        if (p.is_batch != 0u) {
            uint b = gid.y;
            if (b < p.T) g_out[long(b) * long(p.g_dim) + long(gc)] = qkvg_in[long(b) * long(total_dim) + long(c)];
        } else {
            for (uint t = 0u; t < p.T; ++t) {
                g_out[long(t) * long(p.g_dim) + long(gc)] = qkvg_in[long(t) * long(total_dim) + long(c)];
            }
        }
        return;
    }

    uint state_len = p.K - 1u;
    device const bfloat* wc = w_conv + long(c) * long(p.K);
    float w0 = float(wc[0]);
    float w1 = float(wc[1]);
    float w2 = float(wc[2]);
    float w3 = float(wc[3]);

    if (p.is_batch != 0u) {
        uint b = gid.y;
        if (b >= p.T) return;
        int sl = d_slots[b];
        device bfloat* st = conv_state + long(sl) * long(p.slot_stride) + long(c) * long(state_len);
        bfloat s0 = st[0], s1 = st[1], s2 = st[2];
        bfloat xt = qkvg_in[long(b) * long(total_dim) + long(c)];
        float acc = float(s0) * w0 + float(s1) * w1 + float(s2) * w2 + float(xt) * w3;
        bfloat out_v = bfloat(nc_silu(acc));
        if (c < p.q_dim) q_out[long(b) * long(p.q_dim) + long(c)] = out_v;
        else if (c < p.q_dim + p.k_dim) k_out[long(b) * long(p.k_dim) + long(c - p.q_dim)] = out_v;
        else v_out[long(b) * long(p.v_dim) + long(c - p.q_dim - p.k_dim)] = out_v;
        st[0] = s1; st[1] = s2; st[2] = xt;
        return;
    }

    device bfloat* st = conv_state + long(c) * long(state_len);
    bfloat s0 = st[0], s1 = st[1], s2 = st[2];
    for (uint t = 0u; t < p.T; ++t) {
        bfloat xt = qkvg_in[long(t) * long(total_dim) + long(c)];
        float acc = float(s0) * w0 + float(s1) * w1 + float(s2) * w2 + float(xt) * w3;
        bfloat out_v = bfloat(nc_silu(acc));
        if (c < p.q_dim) q_out[long(t) * long(p.q_dim) + long(c)] = out_v;
        else if (c < p.q_dim + p.k_dim) k_out[long(t) * long(p.k_dim) + long(c - p.q_dim)] = out_v;
        else v_out[long(t) * long(p.v_dim) + long(c - p.q_dim - p.k_dim)] = out_v;
        s0 = s1; s1 = s2; s2 = xt;
        if (p.save_ckpts != 0u) {
            device bfloat* ck = conv_ckpts + (long(t) * long(conv_dim) + long(c)) * long(state_len);
            ck[0] = s0; ck[1] = s1; ck[2] = s2;
        }
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

kernel void nc_split_qkv(
    device const bfloat* qkv_in [[buffer(0)]],
    device bfloat* q_out [[buffer(1)]],
    device bfloat* k_out [[buffer(2)]],
    device bfloat* v_out [[buffer(3)]],
    constant NcSplitQkvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint total = p.q_dim + p.k_dim + p.v_dim;
    uint c = gid.x;
    uint t = gid.y;
    if (c >= total || t >= p.T) return;
    bfloat val = qkv_in[long(t) * long(total) + long(c)];
    if (c < p.q_dim) q_out[long(t) * long(p.q_dim) + long(c)] = val;
    else if (c < p.q_dim + p.k_dim) k_out[long(t) * long(p.k_dim) + long(c - p.q_dim)] = val;
    else v_out[long(t) * long(p.v_dim) + long(c - p.q_dim - p.k_dim)] = val;
}

struct NcDf2EmbedParams {
    uint T;
    uint D;
    uint vocab_size;
};

kernel void nc_df2_embed_lookup(
    device const int* tok_ids [[buffer(0)]],
    device const bfloat* embeddings [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NcDf2EmbedParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    int id = tok_ids[t];
    uint uid = (id >= 0 && uint(id) < p.vocab_size) ? uint(id) : 0u;
    device const bfloat* src = embeddings + long(uid) * long(p.D);
    device bfloat* dst = out + long(t) * long(p.D);
    for (uint d = tid; d < p.D; d += tg_size) {
        dst[d] = src[d];
    }
}

struct NcDf2ConcatParams {
    uint T;
    uint D;
    uint stack_stride;
    uint n_taps;
};

kernel void nc_df2_concat_taps(
    device const bfloat* taps [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant NcDf2ConcatParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint idx = gid.x;
    uint t = gid.y;
    uint total = p.n_taps * p.D;
    if (idx >= total || t >= p.T) return;
    uint tap = idx / p.D;
    uint d = idx % p.D;
    out[long(t) * long(total) + long(idx)] = taps[long(tap) * long(p.stack_stride) + long(t) * long(p.D) + long(d)];
}

kernel void nc_df2_add_rmsnorm(
    device bfloat* res [[buffer(0)]],
    device const bfloat* add_src [[buffer(1)]],
    device const bfloat* w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NcRmsNormParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    threadgroup float smem[32];
    device bfloat* r_row = res + long(t) * long(p.D);
    device const bfloat* a_row = add_src + long(t) * long(p.D);
    device bfloat* o_row = out + long(t) * long(p.D);
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = float(r_row[d]) + float(a_row[d]);
        bfloat vb = bfloat(v);
        r_row[d] = vb;
        float vf = float(vb);
        sq = fma(vf, vf, sq);
    }
    float total = nc_tg_sum(sq, smem, tid, tg_size);
    float inv_rms = rsqrt(total / float(p.D) + p.eps);
    for (uint d = tid; d < p.D; d += tg_size) {
        o_row[d] = bfloat(float(r_row[d]) * inv_rms * float(w[d]));
    }
}

struct NcDf2QkRopeParams {
    uint start_pos;
    uint T;
    uint n_heads;
    uint head_dim;
    float rope_theta;
    float eps;
    uint use_rope;
};

kernel void nc_df2_qk_norm_rope(
    device bfloat* x [[buffer(0)]],
    device const bfloat* w [[buffer(1)]],
    constant NcDf2QkRopeParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;
    threadgroup float smem[32];
    threadgroup float buf[256];
    device bfloat* row = x + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    float sq = 0.0f;
    for (uint d = tid; d < p.head_dim; d += tg_size) {
        float v = float(row[d]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(nc_tg_sum(sq, smem, tid, tg_size) / float(p.head_dim) + p.eps);
    for (uint d = tid; d < p.head_dim; d += tg_size) {
        buf[d] = float(row[d]) * inv_rms * float(w[d]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.use_rope == 0u) {
        for (uint d = tid; d < p.head_dim; d += tg_size) {
            row[d] = bfloat(buf[d]);
        }
        return;
    }
    uint half_d = p.head_dim >> 1u;
    float pos = float(p.start_pos + t);
    for (uint d = tid; d < half_d; d += tg_size) {
        float inv_freq = pow(p.rope_theta, -2.0f * float(d) / float(p.head_dim));
        float ang = pos * inv_freq;
        float c = cos(ang);
        float s = sin(ang);
        float x0 = buf[d];
        float x1 = buf[d + half_d];
        row[d] = bfloat(x0 * c - x1 * s);
        row[d + half_d] = bfloat(x1 * c + x0 * s);
    }
}

struct NcDf2RingKvParams {
    uint T;
    uint start_pos;
    uint cap;
    uint kv_dim;
};

kernel void nc_df2_store_ring_kv(
    device const bfloat* k_in [[buffer(0)]],
    device const bfloat* v_in [[buffer(1)]],
    device bfloat* k_cache [[buffer(2)]],
    device bfloat* v_cache [[buffer(3)]],
    constant NcDf2RingKvParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    uint total = p.T * p.kv_dim;
    if (gid >= total) return;
    uint t = gid / p.kv_dim;
    uint d = gid % p.kv_dim;
    uint pos = (p.start_pos + t) % p.cap;
    k_cache[long(pos) * long(p.kv_dim) + long(d)] = k_in[gid];
    v_cache[long(pos) * long(p.kv_dim) + long(d)] = v_in[gid];
}

struct NcDf2ConvParams {
    uint T;
    uint D;
    uint group_size;
    uint kernel_size;
    uint half_idx;
};

kernel void nc_df2_grouped_dyn_conv(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* base_k [[buffer(1)]],
    device const bfloat* dyn_k [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NcDf2ConvParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (t >= p.T || d >= p.D) return;
    uint nG = p.D / p.group_size;
    uint g = d / p.group_size;
    uint K = p.kernel_size;
    long d_base = long(t) * long(2u * K * nG) + long(p.half_idx * K * nG) + long(g);
    float acc = 0.0f;
    for (uint k = 0u; k < K; ++k) {
        if (t >= k) {
            float w = float(base_k[long(k) * long(p.D) + long(d)]) + float(dyn_k[d_base + long(k) * long(nG)]);
            float xv = float(x[long(t - k) * long(p.D) + long(d)]);
            acc = fma(w, xv, acc);
        }
    }
    out[long(t) * long(p.D) + long(d)] = bfloat(acc);
}

struct NcDf2BlockAttnParams {
    uint anchor_pos;
    uint B;
    uint cap;
    uint window_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
};

kernel void nc_df2_block_attn(
    device const bfloat* q_blk [[buffer(0)]],
    device const bfloat* k_blk [[buffer(1)]],
    device const bfloat* v_blk [[buffer(2)]],
    device const bfloat* k_cache [[buffer(3)]],
    device const bfloat* v_cache [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant NcDf2BlockAttnParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.B) return;

    uint kv_h = h / (p.n_heads / p.n_kv_heads);
    uint q_pos = p.anchor_pos + t;
    uint c_start = (p.window_size > 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (p.anchor_pos > p.cap) {
        c_start = max(c_start, p.anchor_pos - p.cap);
    }
    uint c_end = p.anchor_pos;
    float inv_sqrt_d = rsqrt(float(p.head_dim));

    device const bfloat* qp = q_blk + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    float q0 = float(qp[lane]);
    float q1 = float(qp[lane + 32u]);
    float q2 = float(qp[lane + 64u]);
    float q3 = float(qp[lane + 96u]);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    long kv_stride = long(p.n_kv_heads) * long(p.head_dim);

    for (uint kp = c_start; kp < c_end; ++kp) {
        uint slot = kp % p.cap;
        device const bfloat* kp_ptr = k_cache + long(slot) * kv_stride + long(kv_h) * long(p.head_dim);
        device const bfloat* vp_ptr = v_cache + long(slot) * kv_stride + long(kv_h) * long(p.head_dim);
        float dot = fma(q0, float(kp_ptr[lane]), 0.0f);
        dot = fma(q1, float(kp_ptr[lane + 32u]), dot);
        dot = fma(q2, float(kp_ptr[lane + 64u]), dot);
        dot = fma(q3, float(kp_ptr[lane + 96u]), dot);
        dot = simd_sum(dot) * inv_sqrt_d;
        float m_new = max(m_val, dot);
        float al = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(dot - m_new);
        l_val = l_val * al + pr;
        a0 = a0 * al + pr * float(vp_ptr[lane]);
        a1 = a1 * al + pr * float(vp_ptr[lane + 32u]);
        a2 = a2 * al + pr * float(vp_ptr[lane + 64u]);
        a3 = a3 * al + pr * float(vp_ptr[lane + 96u]);
        m_val = m_new;
    }

    for (uint j = 0u; j < p.B; ++j) {
        device const bfloat* kp_ptr = k_blk + long(j) * kv_stride + long(kv_h) * long(p.head_dim);
        device const bfloat* vp_ptr = v_blk + long(j) * kv_stride + long(kv_h) * long(p.head_dim);
        float dot = fma(q0, float(kp_ptr[lane]), 0.0f);
        dot = fma(q1, float(kp_ptr[lane + 32u]), dot);
        dot = fma(q2, float(kp_ptr[lane + 64u]), dot);
        dot = fma(q3, float(kp_ptr[lane + 96u]), dot);
        dot = simd_sum(dot) * inv_sqrt_d;
        float m_new = max(m_val, dot);
        float al = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(dot - m_new);
        l_val = l_val * al + pr;
        a0 = a0 * al + pr * float(vp_ptr[lane]);
        a1 = a1 * al + pr * float(vp_ptr[lane + 32u]);
        a2 = a2 * al + pr * float(vp_ptr[lane + 64u]);
        a3 = a3 * al + pr * float(vp_ptr[lane + 96u]);
        m_val = m_new;
    }

    float inv_l = 1.0f / l_val;
    device bfloat* op = out + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    op[lane] = bfloat(a0 * inv_l);
    op[lane + 32u] = bfloat(a1 * inv_l);
    op[lane + 64u] = bfloat(a2 * inv_l);
    op[lane + 96u] = bfloat(a3 * inv_l);
}

struct NcDf2BlockAttnSplitParams {
    uint anchor_pos;
    uint B;
    uint cap;
    uint window_size;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;
    uint num_splits;
};

kernel void nc_df2_block_attn_splitk(
    device const bfloat* q_blk [[buffer(0)]],
    device const bfloat* k_cache [[buffer(1)]],
    device const bfloat* v_cache [[buffer(2)]],
    device float* part_o [[buffer(3)]],
    device float* part_ml [[buffer(4)]],
    constant NcDf2BlockAttnSplitParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint kv_h = tgid.x;
    const uint sp = tgid.y;
    const uint t_base = tgid.z * 4u;
    if (kv_h >= p.n_kv_heads || sp >= p.num_splits || t_base >= p.B) return;

    const uint sg = tid >> 5u;
    const uint lane = tid & 31u;
    const uint t = t_base + sg;
    const uint G = p.n_heads / p.n_kv_heads;
    const float inv_sqrt_d = rsqrt(float(p.head_dim));
    const long kv_stride = long(p.n_kv_heads) * long(p.head_dim);

    const uint q_pos_min = p.anchor_pos + t_base;
    uint c_min = (p.window_size > 0u && q_pos_min + 1u > p.window_size) ? (q_pos_min + 1u - p.window_size) : 0u;
    if (p.anchor_pos > p.cap) c_min = max(c_min, p.anchor_pos - p.cap);
    const uint c_end = p.anchor_pos;
    const uint total_ctx = (c_end > c_min) ? (c_end - c_min) : 0u;
    const uint chunk = (total_ctx + p.num_splits - 1u) / p.num_splits;
    const uint s_beg = c_min + sp * chunk;
    const uint s_end = min(c_end, s_beg + chunk);

    uint c_start_t = c_min;
    if (t < p.B) {
        uint q_pos_t = p.anchor_pos + t;
        c_start_t = (p.window_size > 0u && q_pos_t + 1u > p.window_size) ? (q_pos_t + 1u - p.window_size) : 0u;
        if (p.anchor_pos > p.cap) c_start_t = max(c_start_t, p.anchor_pos - p.cap);
    }

    threadgroup bfloat s_k[4 * 128];
    threadgroup bfloat s_v[4 * 128];

    for (uint g_base = 0u; g_base < G; g_base += 4u) {
        const uint g_cnt = min(4u, G - g_base);
        float q0[4], q1[4], q2[4], q3[4];
        float a0[4], a1[4], a2[4], a3[4];
        float mv[4], lv[4];
        for (uint g = 0u; g < 4u; ++g) {
            mv[g] = -INFINITY;
            lv[g] = 0.0f;
            a0[g] = 0.0f; a1[g] = 0.0f; a2[g] = 0.0f; a3[g] = 0.0f;
            if (t < p.B && g < g_cnt) {
                uint h = kv_h * G + g_base + g;
                device const bfloat* qp = q_blk + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
                q0[g] = float(qp[lane]);
                q1[g] = float(qp[lane + 32u]);
                q2[g] = float(qp[lane + 64u]);
                q3[g] = float(qp[lane + 96u]);
            } else {
                q0[g] = 0.0f; q1[g] = 0.0f; q2[g] = 0.0f; q3[g] = 0.0f;
            }
        }

        uint slot = (s_beg < s_end) ? (s_beg % p.cap) : 0u;
        for (uint kp_tile = s_beg; kp_tile < s_end; kp_tile += 4u) {
            const uint n_tile = min(4u, s_end - kp_tile);
            if (sg < n_tile) {
                uint r_slot = slot + sg;
                if (r_slot >= p.cap) r_slot -= p.cap;
                device const bfloat* kp_ptr = k_cache + long(r_slot) * kv_stride + long(kv_h) * long(p.head_dim);
                device const bfloat* vp_ptr = v_cache + long(r_slot) * kv_stride + long(kv_h) * long(p.head_dim);
                uint off = sg * 128u;
                s_k[off + lane] = kp_ptr[lane];
                s_k[off + lane + 32u] = kp_ptr[lane + 32u];
                s_k[off + lane + 64u] = kp_ptr[lane + 64u];
                s_k[off + lane + 96u] = kp_ptr[lane + 96u];
                s_v[off + lane] = vp_ptr[lane];
                s_v[off + lane + 32u] = vp_ptr[lane + 32u];
                s_v[off + lane + 64u] = vp_ptr[lane + 64u];
                s_v[off + lane + 96u] = vp_ptr[lane + 96u];
            }
            slot += n_tile;
            if (slot >= p.cap) slot -= p.cap;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (t < p.B) {
                for (uint u = 0u; u < n_tile; ++u) {
                    if (kp_tile + u < c_start_t) continue;
                    uint off = u * 128u;
                    float k0 = float(s_k[off + lane]);
                    float k1 = float(s_k[off + lane + 32u]);
                    float k2 = float(s_k[off + lane + 64u]);
                    float k3 = float(s_k[off + lane + 96u]);
                    float v0 = float(s_v[off + lane]);
                    float v1 = float(s_v[off + lane + 32u]);
                    float v2 = float(s_v[off + lane + 64u]);
                    float v3 = float(s_v[off + lane + 96u]);
                    for (uint g = 0u; g < g_cnt; ++g) {
                        float dot = fma(q0[g], k0, 0.0f);
                        dot = fma(q1[g], k1, dot);
                        dot = fma(q2[g], k2, dot);
                        dot = fma(q3[g], k3, dot);
                        dot = simd_sum(dot) * inv_sqrt_d;
                        float mn = max(mv[g], dot);
                        float al = (lv[g] > 0.0f) ? exp(mv[g] - mn) : 0.0f;
                        float pr = exp(dot - mn);
                        lv[g] = lv[g] * al + pr;
                        a0[g] = fma(pr, v0, a0[g] * al);
                        a1[g] = fma(pr, v1, a1[g] * al);
                        a2[g] = fma(pr, v2, a2[g] * al);
                        a3[g] = fma(pr, v3, a3[g] * al);
                        mv[g] = mn;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (t < p.B) {
            for (uint g = 0u; g < g_cnt; ++g) {
                uint h = kv_h * G + g_base + g;
                long base = (long(sp) * long(p.B) + long(t)) * long(p.n_heads) + long(h);
                device float* po = part_o + base * long(p.head_dim);
                po[lane] = a0[g];
                po[lane + 32u] = a1[g];
                po[lane + 64u] = a2[g];
                po[lane + 96u] = a3[g];
                if (lane == 0u) {
                    part_ml[base * 2L] = mv[g];
                    part_ml[base * 2L + 1L] = lv[g];
                }
            }
        }
    }
}

kernel void nc_df2_block_attn_reduce(
    device const bfloat* q_blk [[buffer(0)]],
    device const bfloat* k_blk [[buffer(1)]],
    device const bfloat* v_blk [[buffer(2)]],
    device const float* part_o [[buffer(3)]],
    device const float* part_ml [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant NcDf2BlockAttnSplitParams& p [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_heads || t >= p.B) return;

    const uint kv_h = h / (p.n_heads / p.n_kv_heads);
    const float inv_sqrt_d = rsqrt(float(p.head_dim));
    const long kv_stride = long(p.n_kv_heads) * long(p.head_dim);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        long base = (long(sp) * long(p.B) + long(t)) * long(p.n_heads) + long(h);
        float m_s = part_ml[base * 2L];
        float l_s = part_ml[base * 2L + 1L];
        if (l_s <= 0.0f) continue;
        float m_new = max(m_val, m_s);
        float a_old = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float a_new = exp(m_s - m_new);
        l_val = l_val * a_old + l_s * a_new;
        m_val = m_new;
        device const float* po = part_o + base * long(p.head_dim);
        a0 = a0 * a_old + po[lane] * a_new;
        a1 = a1 * a_old + po[lane + 32u] * a_new;
        a2 = a2 * a_old + po[lane + 64u] * a_new;
        a3 = a3 * a_old + po[lane + 96u] * a_new;
    }

    device const bfloat* qp = q_blk + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    float q0 = float(qp[lane]);
    float q1 = float(qp[lane + 32u]);
    float q2 = float(qp[lane + 64u]);
    float q3 = float(qp[lane + 96u]);

    for (uint j = 0u; j < p.B; ++j) {
        device const bfloat* kp_ptr = k_blk + long(j) * kv_stride + long(kv_h) * long(p.head_dim);
        device const bfloat* vp_ptr = v_blk + long(j) * kv_stride + long(kv_h) * long(p.head_dim);
        float dot = fma(q0, float(kp_ptr[lane]), 0.0f);
        dot = fma(q1, float(kp_ptr[lane + 32u]), dot);
        dot = fma(q2, float(kp_ptr[lane + 64u]), dot);
        dot = fma(q3, float(kp_ptr[lane + 96u]), dot);
        dot = simd_sum(dot) * inv_sqrt_d;
        float m_new = max(m_val, dot);
        float al = (l_val > 0.0f) ? exp(m_val - m_new) : 0.0f;
        float pr = exp(dot - m_new);
        l_val = l_val * al + pr;
        a0 = fma(pr, float(vp_ptr[lane]), a0 * al);
        a1 = fma(pr, float(vp_ptr[lane + 32u]), a1 * al);
        a2 = fma(pr, float(vp_ptr[lane + 64u]), a2 * al);
        a3 = fma(pr, float(vp_ptr[lane + 96u]), a3 * al);
        m_val = m_new;
    }

    float inv_l = 1.0f / l_val;
    device bfloat* op = out + (long(t) * long(p.n_heads) + long(h)) * long(p.head_dim);
    op[lane] = bfloat(a0 * inv_l);
    op[lane + 32u] = bfloat(a1 * inv_l);
    op[lane + 64u] = bfloat(a2 * inv_l);
    op[lane + 96u] = bfloat(a3 * inv_l);
}

kernel void nc_df2_swiglu(
    device const bfloat* gate [[buffer(0)]],
    device const bfloat* up [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant uint& n_elems [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n_elems) return;
    out[gid] = bfloat(nc_silu(float(gate[gid])) * float(up[gid]));
}

struct NcDf2TopKParams {
    uint M;
    uint V;
    uint K;
    uint num_splits;
};

kernel void nc_df2_topk_split(
    device float* logits [[buffer(0)]],
    device float* part_vals [[buffer(1)]],
    device int* part_ids [[buffer(2)]],
    constant NcDf2TopKParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size2 [[threads_per_threadgroup]])
{
    uint tg_size = tg_size2.x;
    uint s = tgid.x;
    uint m = tgid.y;
    if (s >= p.num_splits || m >= p.M) return;
    uint chunk = (p.V + p.num_splits - 1u) / p.num_splits;
    uint lo = s * chunk;
    uint hi = min(p.V, lo + chunk);
    device float* row = logits + long(m) * long(p.V);

    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint nw = (tg_size + 31u) >> 5u;

    for (uint k = 0u; k < p.K; ++k) {
        float best_v = -1e30f;
        int best_i = 0;
        for (uint i = lo + tid; i < hi; i += tg_size) {
            float v = row[i];
            if (v > best_v) {
                best_v = v;
                best_i = int(i);
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sm_v[wid] = best_v;
            sm_i[wid] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            best_v = (lane < nw) ? sm_v[lane] : -1e30f;
            best_i = (lane < nw) ? sm_i[lane] : 0;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(best_v, off);
                int oi = simd_shuffle_down(best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0u) {
                long out_idx = (long(m) * long(p.num_splits) + long(s)) * long(p.K) + long(k);
                part_vals[out_idx] = best_v;
                part_ids[out_idx] = best_i;
                if (best_v > -1e29f) {
                    row[best_i] = -1e30f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

kernel void nc_df2_topk_merge(
    device float* part_vals [[buffer(0)]],
    device const int* part_ids [[buffer(1)]],
    device float* top_vals [[buffer(2)]],
    device int* top_ids [[buffer(3)]],
    constant NcDf2TopKParams& p [[buffer(4)]],
    uint m [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (m >= p.M) return;
    uint total = p.num_splits * p.K;
    device float* pv = part_vals + long(m) * long(total);
    device const int* pi = part_ids + long(m) * long(total);

    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    threadgroup uint sm_idx[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    uint nw = (tg_size + 31u) >> 5u;

    for (uint k = 0u; k < p.K; ++k) {
        float best_v = -1e30f;
        int best_i = 0;
        uint best_idx = 0u;
        for (uint i = tid; i < total; i += tg_size) {
            float v = pv[i];
            if (v > best_v) {
                best_v = v;
                best_i = pi[i];
                best_idx = i;
            }
        }
        for (uint off = 16u; off > 0u; off >>= 1u) {
            float ov = simd_shuffle_down(best_v, off);
            int oi = simd_shuffle_down(best_i, off);
            uint oidx = simd_shuffle_down(best_idx, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
                best_idx = oidx;
            }
        }
        if (lane == 0u) {
            sm_v[wid] = best_v;
            sm_i[wid] = best_i;
            sm_idx[wid] = best_idx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0u) {
            best_v = (lane < nw) ? sm_v[lane] : -1e30f;
            best_i = (lane < nw) ? sm_i[lane] : 0;
            best_idx = (lane < nw) ? sm_idx[lane] : 0u;
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float ov = simd_shuffle_down(best_v, off);
                int oi = simd_shuffle_down(best_i, off);
                uint oidx = simd_shuffle_down(best_idx, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                    best_idx = oidx;
                }
            }
            if (lane == 0u) {
                top_vals[long(m) * long(p.K) + long(k)] = best_v;
                top_ids[long(m) * long(p.K) + long(k)] = best_i;
                pv[best_idx] = -1e30f;
            }
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    }
}

struct NcDf2SelectPathParams {
    int anchor_tok;
    uint nd;
    uint rank;
    uint cand_k;
    uint has_selector;
    uint write_q;
    float inv_temp;
    float top_p;
    int top_k;
    float min_p;
    float softcap;
    float u[16];
};

struct NcDf2DraftTokenDist {
    float probs[16];
    int ids[16];
    int count;
    float pre_conf;
};

kernel void nc_df2_select_path(
    device const float* top_vals [[buffer(0)]],
    device const int* top_ids [[buffer(1)]],
    device const bfloat* h_sel [[buffer(2)]],
    device const bfloat* pred_cb [[buffer(3)]],
    device const bfloat* succ_cb [[buffer(4)]],
    device int* out_drafts [[buffer(5)]],
    device NcDf2DraftTokenDist* out_q [[buffer(6)]],
    constant NcDf2SelectPathParams& p [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float s_pv[512];
    threadgroup float s_scores[64];
    threadgroup int s_cids[64];
    threadgroup int s_pred;

    if (tid == 0u) {
        s_pred = p.anchor_tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cand_k = max(1u, min(p.cand_k, 64u));
    const uint rank = min(p.rank, 512u);
    const bool use_selector = (p.has_selector != 0u && rank > 0u);
    const float inv_cap = (p.softcap > 0.0f) ? (1.0f / p.softcap) : 0.0f;
    const uint lane = tid & 31u;
    const uint wid = tid >> 5u;
    const uint nw = max(1u, (tg_size + 31u) >> 5u);

    for (uint pos = 0u; pos < p.nd; ++pos) {
        const long base_k = long(pos) * long(cand_k);
        if (use_selector) {
            const int pred = s_pred;
            const long pr_off = long(pred) * long(rank);
            const long hr_off = long(pos) * long(rank);
            for (uint r = tid; r < rank; r += tg_size) {
                s_pv[r] = float(pred_cb[pr_off + long(r)]) * float(h_sel[hr_off + long(r)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k = wid; k < cand_k; k += nw) {
                const int cid = top_ids[base_k + long(k)];
                const long sr_off = long(cid) * long(rank);
                float acc = 0.0f;
                for (uint r = lane; r < rank; r += 32u) {
                    acc += s_pv[r] * float(succ_cb[sr_off + long(r)]);
                }
                const float corr = simd_sum(acc);
                if (lane == 0u) {
                    const float raw = top_vals[base_k + long(k)] + corr;
                    s_scores[k] = (p.softcap > 0.0f) ? (tanh(raw * inv_cap) * p.softcap) : raw;
                    s_cids[k] = cid;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (uint k = tid; k < cand_k; k += tg_size) {
                const float raw = top_vals[base_k + long(k)];
                s_scores[k] = (p.softcap > 0.0f) ? (tanh(raw * inv_cap) * p.softcap) : raw;
                s_cids[k] = top_ids[base_k + long(k)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            float pre_conf = 0.0f;
            if (p.write_q != 0u) {
                float pre_max = s_scores[0];
                for (uint k = 1u; k < cand_k; ++k) {
                    if (s_scores[k] > pre_max) pre_max = s_scores[k];
                }
                const float conf_scale = (p.inv_temp > 0.0f) ? p.inv_temp : 1.0f;
                float pre_sum = 0.0f;
                for (uint k = 0u; k < cand_k; ++k) {
                    pre_sum += exp((s_scores[k] - pre_max) * conf_scale);
                }
                pre_conf = (pre_sum > 0.0f) ? (1.0f / pre_sum) : 0.0f;
            }

            if (p.inv_temp <= 0.0f) {
                float best_s = s_scores[0];
                int best_tok = s_cids[0];
                for (uint k = 1u; k < cand_k; ++k) {
                    if (s_scores[k] > best_s || (s_scores[k] == best_s && s_cids[k] < best_tok)) {
                        best_s = s_scores[k];
                        best_tok = s_cids[k];
                    }
                }
                out_drafts[pos] = best_tok;
                if (p.write_q != 0u) {
                    out_q[pos].count = 1;
                    out_q[pos].ids[0] = best_tok;
                    out_q[pos].probs[0] = 1.0f;
                    out_q[pos].pre_conf = pre_conf;
                }
                s_pred = best_tok;
            } else {
                for (uint i = 1u; i < cand_k; ++i) {
                    const float kv = s_scores[i];
                    const int ki = s_cids[i];
                    int j = int(i) - 1;
                    while (j >= 0 && (s_scores[j] < kv || (s_scores[j] == kv && s_cids[j] > ki))) {
                        s_scores[j + 1] = s_scores[j];
                        s_cids[j + 1] = s_cids[j];
                        --j;
                    }
                    s_scores[j + 1] = kv;
                    s_cids[j + 1] = ki;
                }

                int keep = int(min(cand_k, 16u));
                if (p.top_k > 0 && p.top_k < keep) keep = p.top_k;
                const float max_s = s_scores[0];
                float sum_w = 0.0f;
                for (int k = 0; k < keep; ++k) {
                    s_scores[k] = exp((s_scores[k] - max_s) * p.inv_temp);
                    sum_w += s_scores[k];
                }
                if (p.min_p > 0.0f && keep > 1) {
                    const float thresh = min(1.0f, p.min_p) * s_scores[0];
                    int cut = 1;
                    for (int k = 1; k < keep; ++k) {
                        if (s_scores[k] >= thresh) cut = k + 1;
                        else break;
                    }
                    keep = cut;
                    sum_w = 0.0f;
                    for (int k = 0; k < keep; ++k) sum_w += s_scores[k];
                }
                if (p.top_p > 0.0f && p.top_p < 1.0f && sum_w > 0.0f) {
                    float cum = 0.0f;
                    int cut = keep;
                    for (int k = 0; k < keep; ++k) {
                        cum += s_scores[k] / sum_w;
                        if (cum >= p.top_p) {
                            cut = k + 1;
                            break;
                        }
                    }
                    keep = cut;
                    sum_w = 0.0f;
                    for (int k = 0; k < keep; ++k) sum_w += s_scores[k];
                }

                const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;
                int chosen = s_cids[keep - 1];
                const float u = (pos < 16u) ? p.u[pos] : 0.5f;
                float acc_p = 0.0f;
                bool picked = false;
                for (int k = 0; k < keep; ++k) {
                    const float pr = s_scores[k] * inv_sum;
                    if (p.write_q != 0u) {
                        out_q[pos].probs[k] = pr;
                        out_q[pos].ids[k] = s_cids[k];
                    }
                    acc_p += pr;
                    if (!picked && u < acc_p) {
                        chosen = s_cids[k];
                        picked = true;
                    }
                }
                if (p.write_q != 0u) {
                    out_q[pos].count = keep;
                    out_q[pos].pre_conf = pre_conf;
                }
                out_drafts[pos] = chosen;
                s_pred = chosen;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct NcPackQkvgParams {
    uint T;
    uint q_dim;
    uint k_dim;
    uint v_dim;
    uint g_dim;
};

kernel void nc_pack_qkvg(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* g [[buffer(3)]],
    device bfloat* out     [[buffer(4)]],
    constant NcPackQkvgParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint c = gid.x;
    uint t = gid.y;
    uint tot = p.q_dim + p.k_dim + p.v_dim + p.g_dim;
    if (t >= p.T || c >= tot) return;
    bfloat val;
    if (c < p.q_dim) {
        val = q[ulong(t) * ulong(p.q_dim) + ulong(c)];
    } else if (c < p.q_dim + p.k_dim) {
        val = k[ulong(t) * ulong(p.k_dim) + ulong(c - p.q_dim)];
    } else if (c < p.q_dim + p.k_dim + p.v_dim) {
        val = v[ulong(t) * ulong(p.v_dim) + ulong(c - p.q_dim - p.k_dim)];
    } else {
        val = g[ulong(t) * ulong(p.g_dim) + ulong(c - p.q_dim - p.k_dim - p.v_dim)];
    }
    out[ulong(t) * ulong(tot) + ulong(c)] = val;
}

struct NcMtpAcceptParams {
    uint T;
    uint next_B;
    uint D;
};

kernel void nc_mtp_greedy_accept_and_setup(
    device const int* d_tok_ids [[buffer(0)]],
    device const int* d_verify_argmax [[buffer(1)]],
    device const int* d_verify_pos [[buffer(2)]],
    device const bfloat* d_verify_h [[buffer(3)]],
    device int* d_acc [[buffer(4)]],
    device int* d_emitted [[buffer(5)]],
    device int* d_next_anchor [[buffer(6)]],
    device int* d_next_mtp_pos [[buffer(7)]],
    device bfloat* d_last_hidden [[buffer(8)]],
    constant NcMtpAcceptParams& p [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup int s_acc[1];
    if (tid == 0u) {
        int acc = 0;
        int k = int(p.T) - 1;
        while (acc < k && d_verify_argmax[acc] == d_tok_ids[acc + 1]) {
            ++acc;
        }
        int emitted = acc + 1;
        int next_anchor = d_verify_argmax[acc];
        int start_pos = d_verify_pos[0];
        int next_anchor_pos = start_pos + emitted;
        d_acc[0] = acc;
        d_emitted[0] = emitted;
        d_next_anchor[0] = next_anchor;
        for (uint i = 0u; i < p.next_B; ++i) {
            int mp = next_anchor_pos - 1 + int(i);
            d_next_mtp_pos[i] = (mp > 0) ? mp : 0;
        }
        s_acc[0] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int acc = s_acc[0];
    device const bfloat* src = d_verify_h + long(acc) * long(p.D);
    for (uint d = tid; d < p.D; d += tg_size) {
        d_last_hidden[d] = src[d];
    }
}

struct NcGdpRollbackParams {
    uint T;
    uint conv_elems;
    uint ssm_elems;
};

kernel void nc_gdp_rollback_from_device(
    device const int* d_acc [[buffer(0)]],
    device bfloat* gdp_qkv_conv [[buffer(1)]],
    device const bfloat* ckpt_qkv_conv [[buffer(2)]],
    device float* gdp_ssm [[buffer(3)]],
    device const float* ckpt_ssm [[buffer(4)]],
    constant NcGdpRollbackParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    int acc = d_acc[0];
    if (acc < 0 || acc >= int(p.T) - 1) return;
    if (gid < p.conv_elems) {
        gdp_qkv_conv[gid] = ckpt_qkv_conv[long(acc) * long(p.conv_elems) + long(gid)];
    }
    if (gid < p.ssm_elems) {
        gdp_ssm[gid] = ckpt_ssm[long(acc) * long(p.ssm_elems) + long(gid)];
    }
}

kernel void nc_nvfp4_linear_tiled(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_nvfp4 [[buffer(1)]],
    device const uchar* W_sc_e4m3 [[buffer(2)]],
    device bfloat* Y_bf [[buffer(3)]],
    device float* Y_f32 [[buffer(4)]],
    constant NcLinearParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + sgitg;
    if (n >= p.N) return;
    uint m_base = tgid.y * 4u;
    if (m_base >= p.M) return;
    uint m_cnt = min(4u, p.M - m_base);

    uint n_blocks = p.K >> 4u;
    device const uint2* w_row = reinterpret_cast<device const uint2*>(W_nvfp4 + long(n) * long(p.K >> 1u));
    device const uchar* s_row = W_sc_e4m3 + long(n) * long(n_blocks);

    if (m_cnt == 1u) {
        float a0 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X + long(m_base) * long(p.K));
        for (uint blk = lane; blk < n_blocks; blk += 32u) {
            float sc = kNcE4M3Lut[s_row[blk]];
            uint2 raw = w_row[blk];
            uint wx = raw.x, wy = raw.y;
            uint b4 = blk * 4u;
            float4 wf0 = float4(kNcE2M1Lut[wx & 0xFu], kNcE2M1Lut[(wx >> 4u) & 0xFu], kNcE2M1Lut[(wx >> 8u) & 0xFu], kNcE2M1Lut[(wx >> 12u) & 0xFu]);
            float4 wf1 = float4(kNcE2M1Lut[(wx >> 16u) & 0xFu], kNcE2M1Lut[(wx >> 20u) & 0xFu], kNcE2M1Lut[(wx >> 24u) & 0xFu], kNcE2M1Lut[(wx >> 28u) & 0xFu]);
            float4 wf2 = float4(kNcE2M1Lut[wy & 0xFu], kNcE2M1Lut[(wy >> 4u) & 0xFu], kNcE2M1Lut[(wy >> 8u) & 0xFu], kNcE2M1Lut[(wy >> 12u) & 0xFu]);
            float4 wf3 = float4(kNcE2M1Lut[(wy >> 16u) & 0xFu], kNcE2M1Lut[(wy >> 20u) & 0xFu], kNcE2M1Lut[(wy >> 24u) & 0xFu], kNcE2M1Lut[(wy >> 28u) & 0xFu]);
            float blk_acc = dot(float4(x0[b4 + 0u]), wf0) + dot(float4(x0[b4 + 1u]), wf1) +
                            dot(float4(x0[b4 + 2u]), wf2) + dot(float4(x0[b4 + 3u]), wf3);
            a0 = fma(blk_acc, sc, a0);
        }
        a0 = simd_sum(a0);
        if (lane == 0u) {
            a0 = nc_maybe_relu2(a0, p.clamp_relu2_scale);
            long out_idx = long(m_base) * long(p.N) + long(n);
            if (p.out_fp32 != 0u) Y_f32[out_idx] = a0;
            else Y_bf[out_idx] = bfloat(a0);
        }
        return;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X + long(m_base) * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(X + long(m_base + min(1u, m_cnt - 1u)) * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(X + long(m_base + min(2u, m_cnt - 1u)) * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(X + long(m_base + min(3u, m_cnt - 1u)) * long(p.K));

    for (uint blk = lane; blk < n_blocks; blk += 32u) {
        float sc = kNcE4M3Lut[s_row[blk]];
        uint2 raw = w_row[blk];
        uint wx = raw.x, wy = raw.y;
        uint b4 = blk * 4u;
        float4 wf0 = float4(kNcE2M1Lut[wx & 0xFu], kNcE2M1Lut[(wx >> 4u) & 0xFu], kNcE2M1Lut[(wx >> 8u) & 0xFu], kNcE2M1Lut[(wx >> 12u) & 0xFu]) * sc;
        float4 wf1 = float4(kNcE2M1Lut[(wx >> 16u) & 0xFu], kNcE2M1Lut[(wx >> 20u) & 0xFu], kNcE2M1Lut[(wx >> 24u) & 0xFu], kNcE2M1Lut[(wx >> 28u) & 0xFu]) * sc;
        float4 wf2 = float4(kNcE2M1Lut[wy & 0xFu], kNcE2M1Lut[(wy >> 4u) & 0xFu], kNcE2M1Lut[(wy >> 8u) & 0xFu], kNcE2M1Lut[(wy >> 12u) & 0xFu]) * sc;
        float4 wf3 = float4(kNcE2M1Lut[(wy >> 16u) & 0xFu], kNcE2M1Lut[(wy >> 20u) & 0xFu], kNcE2M1Lut[(wy >> 24u) & 0xFu], kNcE2M1Lut[(wy >> 28u) & 0xFu]) * sc;
        acc[0] += dot(float4(x0[b4 + 0u]), wf0) + dot(float4(x0[b4 + 1u]), wf1) + dot(float4(x0[b4 + 2u]), wf2) + dot(float4(x0[b4 + 3u]), wf3);
        if (m_cnt > 1u) acc[1] += dot(float4(x1[b4 + 0u]), wf0) + dot(float4(x1[b4 + 1u]), wf1) + dot(float4(x1[b4 + 2u]), wf2) + dot(float4(x1[b4 + 3u]), wf3);
        if (m_cnt > 2u) acc[2] += dot(float4(x2[b4 + 0u]), wf0) + dot(float4(x2[b4 + 1u]), wf1) + dot(float4(x2[b4 + 2u]), wf2) + dot(float4(x2[b4 + 3u]), wf3);
        if (m_cnt > 3u) acc[3] += dot(float4(x3[b4 + 0u]), wf0) + dot(float4(x3[b4 + 1u]), wf1) + dot(float4(x3[b4 + 2u]), wf2) + dot(float4(x3[b4 + 3u]), wf3);
    }

    for (uint i = 0u; i < m_cnt; ++i) {
        float v = simd_sum(acc[i]);
        if (lane == 0u) {
            v = nc_maybe_relu2(v, p.clamp_relu2_scale);
            long out_idx = long(m_base + i) * long(p.N) + long(n);
            if (p.out_fp32 != 0u) Y_f32[out_idx] = v;
            else Y_bf[out_idx] = bfloat(v);
        }
    }
}

struct NcQ4LinearParams {
    uint M;
    uint N;
    uint K;
};

kernel void nc_q4_linear_f32(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W_q4 [[buffer(1)]],
    device const half* W_sc [[buffer(2)]],
    device float* Y_f32 [[buffer(3)]],
    constant NcQ4LinearParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint sg = tid >> 5u;
    uint lane = tid & 31u;
    uint rows_per_tg = tg_dims.x >> 5u;
    uint n = tgid.x * rows_per_tg + sg;
    uint m_base = tgid.y * 4u;
    if (n >= p.N || m_base >= p.M) return;
    uint m_cnt = min(4u, p.M - m_base);

    uint n_blocks = p.K >> 5u;
    device const uint4* w_row = reinterpret_cast<device const uint4*>(W_q4 + long(n) * long(p.K >> 1u));
    device const half* s_row = W_sc + long(n) * long(n_blocks);

    if (m_cnt == 1u) {
        float a0 = 0.0f;
        device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X + long(m_base) * long(p.K));
        for (uint blk = lane; blk < n_blocks; blk += 32u) {
            float sc = float(s_row[blk]);
            uint4 wv = w_row[blk];
            uint words[4] = {wv.x, wv.y, wv.z, wv.w};
            float blk_acc = 0.0f;
            for (uint g = 0u; g < 4u; ++g) {
                uint w = words[g];
                float4 wa = float4(
                    float(int(w & 0xFu) - 8),
                    float(int((w >> 4u) & 0xFu) - 8),
                    float(int((w >> 8u) & 0xFu) - 8),
                    float(int((w >> 12u) & 0xFu) - 8));
                float4 wb = float4(
                    float(int((w >> 16u) & 0xFu) - 8),
                    float(int((w >> 20u) & 0xFu) - 8),
                    float(int((w >> 24u) & 0xFu) - 8),
                    float(int((w >> 28u) & 0xFu) - 8));
                uint o0 = blk * 8u + g * 2u;
                blk_acc += dot(float4(x0[o0]), wa) + dot(float4(x0[o0 + 1u]), wb);
            }
            a0 = fma(blk_acc, sc, a0);
        }
        a0 = simd_sum(a0);
        if (lane == 0u) {
            Y_f32[long(m_base) * long(p.N) + long(n)] = a0;
        }
        return;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device const bfloat4* x0 = reinterpret_cast<device const bfloat4*>(X + long(m_base) * long(p.K));
    device const bfloat4* x1 = reinterpret_cast<device const bfloat4*>(X + long(m_base + min(1u, m_cnt - 1u)) * long(p.K));
    device const bfloat4* x2 = reinterpret_cast<device const bfloat4*>(X + long(m_base + min(2u, m_cnt - 1u)) * long(p.K));
    device const bfloat4* x3 = reinterpret_cast<device const bfloat4*>(X + long(m_base + min(3u, m_cnt - 1u)) * long(p.K));
    for (uint blk = lane; blk < n_blocks; blk += 32u) {
        float sc = float(s_row[blk]);
        uint4 wv = w_row[blk];
        uint words[4] = {wv.x, wv.y, wv.z, wv.w};
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (uint g = 0u; g < 4u; ++g) {
            uint w = words[g];
            float4 wa = float4(
                float(int(w & 0xFu) - 8),
                float(int((w >> 4u) & 0xFu) - 8),
                float(int((w >> 8u) & 0xFu) - 8),
                float(int((w >> 12u) & 0xFu) - 8));
            float4 wb = float4(
                float(int((w >> 16u) & 0xFu) - 8),
                float(int((w >> 20u) & 0xFu) - 8),
                float(int((w >> 24u) & 0xFu) - 8),
                float(int((w >> 28u) & 0xFu) - 8));
            uint o0 = blk * 8u + g * 2u;
            b0 += dot(float4(x0[o0]), wa) + dot(float4(x0[o0 + 1u]), wb);
            if (m_cnt > 1u) b1 += dot(float4(x1[o0]), wa) + dot(float4(x1[o0 + 1u]), wb);
            if (m_cnt > 2u) b2 += dot(float4(x2[o0]), wa) + dot(float4(x2[o0 + 1u]), wb);
            if (m_cnt > 3u) b3 += dot(float4(x3[o0]), wa) + dot(float4(x3[o0 + 1u]), wb);
        }
        acc[0] = fma(b0, sc, acc[0]);
        if (m_cnt > 1u) acc[1] = fma(b1, sc, acc[1]);
        if (m_cnt > 2u) acc[2] = fma(b2, sc, acc[2]);
        if (m_cnt > 3u) acc[3] = fma(b3, sc, acc[3]);
    }
    for (uint i = 0u; i < m_cnt; ++i) {
        float v = simd_sum(acc[i]);
        if (lane == 0u) {
            Y_f32[long(m_base + i) * long(p.N) + long(n)] = v;
        }
    }
}

struct NcEagle3TapParams {
    uint T;
    uint D;
    uint tap_slot;
    float eps;
};

kernel void nc_eagle3_pack_tap_unit_rmsnorm_bf16(
    device const bfloat* src [[buffer(0)]],
    device bfloat* dst [[buffer(1)]],
    constant NcEagle3TapParams& p [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    device const bfloat* srow = src + long(t) * long(p.D);
    device bfloat* drow = dst + (long(t) * 3L + long(p.tap_slot)) * long(p.D);
    float sq = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = float(srow[d]);
        sq = fma(v, v, sq);
    }
    sq = simd_sum(sq);
    threadgroup float s_warp[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) s_warp[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        uint n_sg = (tg_size + 31u) >> 5u;
        for (uint w = 0u; w < n_sg; ++w) tot += s_warp[w];
        s_warp[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_warp[0];
    for (uint d = tid; d < p.D; d += tg_size) {
        drow[d] = bfloat(float(srow[d]) * inv);
    }
}

struct NcEagle3HcatParams {
    uint T;
    uint D;
    float eps;
};

kernel void nc_eagle3_build_hcat_bf16(
    device const bfloat* taps [[buffer(0)]],
    device const bfloat* h_final [[buffer(1)]],
    device bfloat* h_cat [[buffer(2)]],
    constant NcEagle3HcatParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.T) return;
    device const bfloat* t0 = taps + (long(t) * 3L + 0L) * long(p.D);
    device const bfloat* t1 = taps + (long(t) * 3L + 1L) * long(p.D);
    device const bfloat* t2 = h_final + long(t) * long(p.D);
    device bfloat* dst = h_cat + long(t) * 3L * long(p.D);
    float sq2 = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        dst[d] = t0[d];
        dst[p.D + d] = t1[d];
        float v2 = float(t2[d]);
        sq2 = fma(v2, v2, sq2);
    }
    sq2 = simd_sum(sq2);
    threadgroup float s_warp[8];
    uint lane = tid & 31u;
    uint sg = tid >> 5u;
    if (lane == 0u) s_warp[sg] = sq2;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        uint n_sg = (tg_size + 31u) >> 5u;
        for (uint w = 0u; w < n_sg; ++w) tot += s_warp[w];
        s_warp[0] = rsqrt(tot / float(p.D) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv2 = s_warp[0];
    for (uint d = tid; d < p.D; d += tg_size) {
        dst[2u * p.D + d] = bfloat(float(t2[d]) * inv2);
    }
}

struct NcMapIdsParams {
    uint count;
};

kernel void nc_map_ids_i32(
    device int* ids [[buffer(0)]],
    device const int* row_to_vocab [[buffer(1)]],
    constant NcMapIdsParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) return;
    int r = ids[gid];
    ids[gid] = row_to_vocab[r];
}

struct NcGdpQkvgConvRaggedParams {
    uint B;
    uint q_dim;
    uint k_dim;
    uint v_dim;
    uint g_dim;
    uint K;
    uint save_ckpts;
    uint slot_stride;
    uint ckpt_slot_stride;
    uint ckpt_width;
};

kernel void nc_gdp_qkvg_conv_split_ragged_batch(
    device const bfloat* qkvg_in [[buffer(0)]],
    device const bfloat* w_conv [[buffer(1)]],
    device bfloat* conv_state [[buffer(2)]],
    device bfloat* q_out [[buffer(3)]],
    device bfloat* k_out [[buffer(4)]],
    device bfloat* v_out [[buffer(5)]],
    device bfloat* g_out [[buffer(6)]],
    device bfloat* conv_ckpts [[buffer(7)]],
    device const int* d_slots [[buffer(8)]],
    device const int* d_offsets [[buffer(9)]],
    device const int* d_lens [[buffer(10)]],
    constant NcGdpQkvgConvRaggedParams& p [[buffer(11)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint conv_dim = p.q_dim + p.k_dim + p.v_dim;
    uint total_dim = conv_dim + p.g_dim;
    uint c = gid.x;
    uint b = gid.y;
    if (c >= total_dim || b >= p.B) return;

    int sid = d_slots[b];
    int off = d_offsets[b];
    int L = d_lens[b];
    if (sid < 0 || L <= 0) return;

    if (c >= conv_dim) {
        uint gc = c - conv_dim;
        for (int t = 0; t < L; ++t) {
            long row = long(off + t);
            g_out[row * long(p.g_dim) + long(gc)] = qkvg_in[row * long(total_dim) + long(c)];
        }
        return;
    }

    uint state_len = p.K - 1u;
    device const bfloat* wc = w_conv + long(c) * long(p.K);
    float w0 = float(wc[0]);
    float w1 = float(wc[1]);
    float w2 = float(wc[2]);
    float w3 = float(wc[3]);

    device bfloat* st = conv_state + long(sid) * long(p.slot_stride) + long(c) * long(state_len);
    device bfloat* ck_base = conv_ckpts + long(sid) * long(p.ckpt_slot_stride);
    bfloat s0 = st[0], s1 = st[1], s2 = st[2];
    for (int t = 0; t < L; ++t) {
        long row = long(off + t);
        bfloat xt = qkvg_in[row * long(total_dim) + long(c)];
        float acc = float(s0) * w0 + float(s1) * w1 + float(s2) * w2 + float(xt) * w3;
        bfloat out_v = bfloat(nc_silu(acc));
        if (c < p.q_dim) q_out[row * long(p.q_dim) + long(c)] = out_v;
        else if (c < p.q_dim + p.k_dim) k_out[row * long(p.k_dim) + long(c - p.q_dim)] = out_v;
        else v_out[row * long(p.v_dim) + long(c - p.q_dim - p.k_dim)] = out_v;
        s0 = s1; s1 = s2; s2 = xt;
        if (p.save_ckpts != 0u && L > 1 && uint(t) < p.ckpt_width) {
            device bfloat* ck = ck_base + (long(t) * long(conv_dim) + long(c)) * long(state_len);
            ck[0] = s0; ck[1] = s1; ck[2] = s2;
        }
    }
    st[0] = s0; st[1] = s1; st[2] = s2;
}

struct NcGdpRecRaggedParams {
    uint B;
    uint n_heads;
    uint d_k;
    uint d_v;
    uint num_h;
    uint has_lb;
    float lb;
    uint save_ckpts;
    uint slot_stride;
    uint ckpt_slot_stride;
    uint ckpt_width;
};

kernel void nc_gdp_recurrence_ragged_batch(
    device const bfloat* q [[buffer(0)]],
    device const bfloat* k [[buffer(1)]],
    device const bfloat* v [[buffer(2)]],
    device const bfloat* decay_in [[buffer(3)]],
    device const bfloat* beta_in [[buffer(4)]],
    device const float* A_log [[buffer(5)]],
    device const float* dt_bias [[buffer(6)]],
    device float* ssm_state [[buffer(7)]],
    device bfloat* out [[buffer(8)]],
    device float* ssm_ckpts [[buffer(9)]],
    device const int* d_slots [[buffer(10)]],
    device const int* d_offsets [[buffer(11)]],
    device const int* d_lens [[buffer(12)]],
    constant NcGdpRecRaggedParams& p [[buffer(13)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_dims [[threads_per_threadgroup]])
{
    uint tg_size = tg_dims.x;
    uint h = tgid.x;
    uint b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;

    int sid = d_slots[b];
    int off = d_offsets[b];
    int L = d_lens[b];
    if (sid < 0 || L <= 0) return;

    uint sg = tid >> 5u;
    uint lane = tid & 31u;

    threadgroup float s_q[128];
    threadgroup float s_k[4][128];
    threadgroup float s_v[4][64];
    threadgroup float s_beta[4];
    threadgroup float s_decay_mult;
    threadgroup float s_red[32];

    device float* S_h = ssm_state + long(sid) * long(p.slot_stride) + long(h) * long(p.d_v) * long(p.d_k);
    device float* ckpt_base = ssm_ckpts + long(sid) * long(p.ckpt_slot_stride);

    float4 s_reg[8];
    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg + i * 8u;
        if (r < p.d_v) {
            s_reg[i] = reinterpret_cast<device const float4*>(S_h + long(r) * long(p.d_k))[lane];
        } else {
            s_reg[i] = float4(0.0f);
        }
    }

    float a_exp = exp(A_log[h]);
    float dt_b = dt_bias[h];
    float inv_sqrt_dk = rsqrt(float(p.d_k));

    for (int t = 0; t < L; ++t) {
        long row = long(off + t);
        if (tid == 0u) {
            float dec = float(decay_in[row * long(p.n_heads) + long(h)]);
            float g = -a_exp * nc_softplus(dec + dt_b);
            if (p.has_lb != 0u && g < p.lb) g = p.lb;
            s_decay_mult = exp(g);
            for (uint j = 0u; j < p.num_h; ++j) {
                float bv = float(beta_in[(row * long(p.n_heads) + long(h)) * long(p.num_h) + long(j)]);
                s_beta[j] = nc_sigmoid(bv);
            }
        }
        if (tid < p.d_k) {
            s_q[tid] = float(q[(row * long(p.n_heads) + long(h)) * long(p.d_k) + long(tid)]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float q_sq = (tid < p.d_k) ? (s_q[tid] * s_q[tid]) : 0.0f;
        float q_norm = sqrt(nc_tg_sum(q_sq, s_red, tid, tg_size)) + 1e-6f;
        if (tid < p.d_k) s_q[tid] /= q_norm;

        for (uint j = 0u; j < p.num_h; ++j) {
            if (tid < p.d_k) {
                s_k[j][tid] = float(k[((row * long(p.n_heads) + long(h)) * long(p.num_h) + long(j)) * long(p.d_k) + long(tid)]);
            }
            if (tid < p.d_v) {
                s_v[j][tid] = float(v[((row * long(p.n_heads) + long(h)) * long(p.num_h) + long(j)) * long(p.d_v) + long(tid)]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float k_sq = (tid < p.d_k) ? (s_k[j][tid] * s_k[j][tid]) : 0.0f;
            float k_norm = sqrt(nc_tg_sum(k_sq, s_red, tid, tg_size)) + 1e-6f;
            if (tid < p.d_k) s_k[j][tid] /= k_norm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float dm = s_decay_mult;
        for (uint i = 0u; i < 8u; ++i) s_reg[i] *= dm;

        uint c0 = lane * 4u;
        for (uint j = 0u; j < p.num_h; ++j) {
            float4 kv = float4(s_k[j][c0], s_k[j][c0 + 1u], s_k[j][c0 + 2u], s_k[j][c0 + 3u]);
            float bj = s_beta[j];
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg + i * 8u;
                if (r < p.d_v) {
                    float d = simd_sum(dot(s_reg[i], kv));
                    float err = bj * (s_v[j][r] - d);
                    s_reg[i] = fma(float4(err), kv, s_reg[i]);
                }
            }
        }

        float4 qv = float4(s_q[c0], s_q[c0 + 1u], s_q[c0 + 2u], s_q[c0 + 3u]);
        for (uint i = 0u; i < 8u; ++i) {
            uint r = sg + i * 8u;
            if (r < p.d_v) {
                float d = simd_sum(dot(s_reg[i], qv));
                if (lane == 0u) {
                    out[(row * long(p.n_heads) + long(h)) * long(p.d_v) + long(r)] = bfloat(d * inv_sqrt_dk);
                }
            }
        }

        if (p.save_ckpts != 0u && L > 1 && uint(t) < p.ckpt_width) {
            device float* C_h = ckpt_base + (long(t) * long(p.n_heads) + long(h)) * long(p.d_v) * long(p.d_k);
            for (uint i = 0u; i < 8u; ++i) {
                uint r = sg + i * 8u;
                if (r < p.d_v) {
                    reinterpret_cast<device float4*>(C_h + long(r) * long(p.d_k))[lane] = s_reg[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 8u; ++i) {
        uint r = sg + i * 8u;
        if (r < p.d_v) {
            reinterpret_cast<device float4*>(S_h + long(r) * long(p.d_k))[lane] = s_reg[i];
        }
    }
}

struct NcMtpTapRingPushParams {
    uint B;
    uint D;
    uint has_3tap;
    uint ring_cap;
};

kernel void nc_mtp_tap_ring_push_batch(
    device const bfloat* d_e3_taps [[buffer(0)]],
    device const bfloat* d_h_final [[buffer(1)]],
    device bfloat* d_tap_ring [[buffer(2)]],
    device const int* d_slots [[buffer(3)]],
    device const int* d_write_indices [[buffer(4)]],
    constant NcMtpTapRingPushParams& p [[buffer(5)]],
    uint b [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (b >= p.B) return;
    int widx = d_write_indices[b];
    if (widx < 0 || uint(widx) >= p.ring_cap) return;
    int sid = d_slots[b];
    if (sid < 0) return;

    long taps_per_row = (p.has_3tap != 0u) ? 3L : 1L;
    device bfloat* dst = d_tap_ring + (long(sid) * long(p.ring_cap) + long(widx)) * taps_per_row * long(p.D);
    device const bfloat* src_h = d_h_final + long(b) * long(p.D);
    if (p.has_3tap != 0u) {
        device const bfloat* src_t = d_e3_taps + long(b) * 3L * long(p.D);
        for (uint d = tid; d < p.D; d += tg_size) {
            dst[d] = src_t[d];
            dst[p.D + d] = src_t[p.D + d];
            dst[2u * p.D + d] = src_h[d];
        }
    } else {
        for (uint d = tid; d < p.D; d += tg_size) {
            dst[d] = src_h[d];
        }
    }
}

struct NcMtpTapRingExtractParams {
    uint N;
    uint D;
    uint ring_start;
    uint has_3tap;
};

kernel void nc_mtp_tap_ring_extract_h(
    device const bfloat* d_ring_base [[buffer(0)]],
    device bfloat* d_out_h [[buffer(1)]],
    constant NcMtpTapRingExtractParams& p [[buffer(2)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    if (t >= p.N) return;
    long stride = (p.has_3tap != 0u) ? (3L * long(p.D)) : long(p.D);
    long h_off = (p.has_3tap != 0u) ? (2L * long(p.D)) : 0L;
    device const bfloat* src = d_ring_base + long(p.ring_start + t) * stride + h_off;
    device bfloat* dst = d_out_h + long(t) * long(p.D);
    for (uint d = tid; d < p.D; d += tg_size) {
        dst[d] = src[d];
    }
}
