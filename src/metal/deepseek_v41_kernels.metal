#include <metal_stdlib>
using namespace metal;

inline uint ds_kv_ring_pos(uint pos, uint cap) {
    return (cap > 0u) ? (pos % cap) : pos;
}

struct DsEmbedParams {
    uint T;
    uint D;
    uint vocab_size;
};

kernel void ds_embed_bf16_to_f32(
    device const bfloat* embed_w [[buffer(0)]],
    device const int* tokens     [[buffer(1)]],
    device float* out            [[buffer(2)]],
    constant DsEmbedParams& p    [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    int tok = tokens[t];
    uint uid = (tok >= 0 && uint(tok) < p.vocab_size) ? uint(tok) : 0u;
    out[ulong(t) * ulong(p.D) + ulong(d)] = float(embed_w[ulong(uid) * ulong(p.D) + ulong(d)]);
}

struct DsRmsNormParams {
    uint T;
    uint D;
    uint has_weight;
    float eps;
};

kernel void ds_rmsnorm_f32(
    device const float* x       [[buffer(0)]],
    device const float* w       [[buffer(1)]],
    device float* y             [[buffer(2)]],
    constant DsRmsNormParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    device const float* xp = x + ulong(t) * ulong(p.D);
    device float* yp = y + ulong(t) * ulong(p.D);
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = xp[d];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float sm[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    if (lane == 0u) sm[wid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = (tg_size + 31u) >> 5u;
    float tot = (tid < nw) ? sm[lane] : 0.0f;
    if (wid == 0u) tot = simd_sum(tot);
    if (tid == 0u) sm[0] = rsqrt(tot / float(p.D) + p.eps);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sm[0];
    for (uint d = tid; d < p.D; d += tg_size) {
        yp[d] = (p.has_weight != 0u) ? (xp[d] * inv * w[d]) : (xp[d] * inv);
    }
}

kernel void ds_rmsnorm_inv_bf16(
    device const bfloat* x      [[buffer(0)]],
    device float* inv_out       [[buffer(1)]],
    constant DsRmsNormParams& p [[buffer(2)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    device const bfloat* xp = x + ulong(t) * ulong(p.D);
    float ss = 0.0f;
    for (uint d = tid; d < p.D; d += tg_size) {
        float v = float(xp[d]);
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    threadgroup float sm[32];
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    if (lane == 0u) sm[wid] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint nw = (tg_size + 31u) >> 5u;
    float tot = (tid < nw) ? sm[lane] : 0.0f;
    if (wid == 0u) tot = simd_sum(tot);
    if (tid == 0u) inv_out[t] = rsqrt(tot / float(p.D) + p.eps);
}

struct DsHcExpandParams {
    uint T;
    uint D;
    uint hc;
};

kernel void ds_mhc_expand_bf16(
    device const float* x       [[buffer(0)]],
    device bfloat* streams      [[buffer(1)]],
    constant DsHcExpandParams& p [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    bfloat v = bfloat(x[ulong(t) * ulong(p.D) + ulong(d)]);
    for (uint s = 0u; s < p.hc; ++s) {
        streams[(ulong(t) * ulong(p.hc) + ulong(s)) * ulong(p.D) + ulong(d)] = v;
    }
}

kernel void ds_bf16_stream0_to_f32(
    device const bfloat* streams [[buffer(0)]],
    device float* out_hidden     [[buffer(1)]],
    constant DsHcExpandParams& p [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    out_hidden[ulong(t) * ulong(p.D) + ulong(d)] = float(streams[ulong(t) * ulong(p.hc) * ulong(p.D) + ulong(d)]);
}

kernel void ds_hc_mean_to_f32(
    device const bfloat* streams [[buffer(0)]],
    device float* out_hidden     [[buffer(1)]],
    constant DsHcExpandParams& p [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc; ++s) {
        acc += float(streams[(ulong(t) * ulong(p.hc) + ulong(s)) * ulong(p.D) + ulong(d)]);
    }
    out_hidden[ulong(t) * ulong(p.D) + ulong(d)] = acc / float(p.hc);
}

struct DsHcMixParams {
    uint T;
    uint hc;
    uint sinkhorn_iters;
    uint has_inv_rms;
    float eps;
};

kernel void ds_hc_mixes(
    device const float* raw     [[buffer(0)]],
    device const float* scale   [[buffer(1)]],
    device const float* base    [[buffer(2)]],
    device const float* inv_rms [[buffer(3)]],
    device float* out_pre       [[buffer(4)]],
    device float* out_post      [[buffer(5)]],
    device float* out_comb      [[buffer(6)]],
    constant DsHcMixParams& p   [[buffer(7)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    float inv = (p.has_inv_rms != 0u) ? inv_rms[t] : 1.0f;
    if (p.hc == 4u) {
        device const float* rp = raw + ulong(t) * 24ul;
        float s_pre = scale[0] * inv;
        float s_post = scale[1] * inv;
        float s_comb = scale[2] * inv;
        if (lane < 4u) {
            float vp = rp[lane] * s_pre + base[lane];
            out_pre[ulong(t) * 4ul + ulong(lane)] = (1.0f / (1.0f + exp(-vp))) + p.eps;
            float vo = rp[4u + lane] * s_post + base[4u + lane];
            out_post[ulong(t) * 4ul + ulong(lane)] = 2.0f / (1.0f + exp(-vo));
        }
        float v = (lane < 16u) ? (rp[8u + lane] * s_comb + base[8u + lane]) : -1e30f;
        float rmax = max(v, simd_shuffle_xor(v, 1));
        rmax = max(rmax, simd_shuffle_xor(rmax, 2));
        float ev = (lane < 16u) ? exp(v - rmax) : 0.0f;
        float rsum = ev + simd_shuffle_xor(ev, 1);
        rsum += simd_shuffle_xor(rsum, 2);
        float m = (lane < 16u) ? (ev / max(rsum, 1e-20f) + p.eps) : 0.0f;
        for (uint it = 0u; it < p.sinkhorn_iters; ++it) {
            if (it > 0u) {
                float rs = m + simd_shuffle_xor(m, 1);
                rs += simd_shuffle_xor(rs, 2);
                m = m / (rs + p.eps);
            }
            float cs = m + simd_shuffle_xor(m, 4);
            cs += simd_shuffle_xor(cs, 8);
            m = m / (cs + p.eps);
        }
        if (lane < 16u) out_comb[ulong(t) * 16ul + ulong(lane)] = m;
        return;
    }
    if (lane != 0u) return;
    uint hc = min(p.hc, 8u);
    uint total = (2u + hc) * hc;
    device const float* rp = raw + ulong(t) * ulong(total);
    float s_pre = scale[0] * inv;
    float s_post = scale[1] * inv;
    float s_comb = scale[2] * inv;
    for (uint i = 0u; i < hc; ++i) {
        float vp = rp[i] * s_pre + base[i];
        out_pre[ulong(t) * ulong(hc) + ulong(i)] = (1.0f / (1.0f + exp(-vp))) + p.eps;
        float vo = rp[hc + i] * s_post + base[hc + i];
        out_post[ulong(t) * ulong(hc) + ulong(i)] = 2.0f / (1.0f + exp(-vo));
    }
    float M[64];
    for (uint src = 0u; src < hc; ++src) {
        float mx = -1e30f;
        for (uint dst = 0u; dst < hc; ++dst) {
            uint idx = src * hc + dst;
            float v = rp[2u * hc + idx] * s_comb + base[2u * hc + idx];
            M[idx] = v;
            mx = max(mx, v);
        }
        float sm = 0.0f;
        for (uint dst = 0u; dst < hc; ++dst) {
            float e = exp(M[src * hc + dst] - mx);
            M[src * hc + dst] = e;
            sm += e;
        }
        float inv_s = 1.0f / max(sm, 1e-20f);
        for (uint dst = 0u; dst < hc; ++dst) {
            M[src * hc + dst] = M[src * hc + dst] * inv_s + p.eps;
        }
    }
    for (uint it = 0u; it < p.sinkhorn_iters; ++it) {
        if (it > 0u) {
            for (uint src = 0u; src < hc; ++src) {
                float rs = p.eps;
                for (uint dst = 0u; dst < hc; ++dst) rs += M[src * hc + dst];
                float inv_r = 1.0f / rs;
                for (uint dst = 0u; dst < hc; ++dst) M[src * hc + dst] *= inv_r;
            }
        }
        for (uint dst = 0u; dst < hc; ++dst) {
            float cs = p.eps;
            for (uint src = 0u; src < hc; ++src) cs += M[src * hc + dst];
            float inv_c = 1.0f / cs;
            for (uint src = 0u; src < hc; ++src) M[src * hc + dst] *= inv_c;
        }
    }
    for (uint i = 0u; i < hc * hc; ++i) {
        out_comb[ulong(t) * ulong(hc * hc) + ulong(i)] = M[i];
    }
}

kernel void ds_hc_pre_bf16(
    device const bfloat* streams [[buffer(0)]],
    device const float* pre_w    [[buffer(1)]],
    device float* out_hidden     [[buffer(2)]],
    constant DsHcExpandParams& p [[buffer(3)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    float acc = 0.0f;
    for (uint s = 0u; s < p.hc; ++s) {
        acc = fma(pre_w[ulong(t) * ulong(p.hc) + ulong(s)],
                  float(streams[(ulong(t) * ulong(p.hc) + ulong(s)) * ulong(p.D) + ulong(d)]),
                  acc);
    }
    out_hidden[ulong(t) * ulong(p.D) + ulong(d)] = acc;
}

kernel void ds_hc_post_bf16(
    device const float* sub      [[buffer(0)]],
    device const bfloat* res     [[buffer(1)]],
    device const float* post_w   [[buffer(2)]],
    device const float* comb_w   [[buffer(3)]],
    device bfloat* out_streams   [[buffer(4)]],
    constant DsHcExpandParams& p [[buffer(5)]],
    uint2 gid                    [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.D || t >= p.T) return;
    float sv = sub[ulong(t) * ulong(p.D) + ulong(d)];
    device const float* pw = post_w + ulong(t) * ulong(p.hc);
    device const float* cw = comb_w + ulong(t) * ulong(p.hc * p.hc);
    for (uint s = 0u; s < p.hc; ++s) {
        float acc = pw[s] * sv;
        for (uint r = 0u; r < p.hc; ++r) {
            acc = fma(cw[r * p.hc + s],
                      float(res[(ulong(t) * ulong(p.hc) + ulong(r)) * ulong(p.D) + ulong(d)]),
                      acc);
        }
        out_streams[(ulong(t) * ulong(p.hc) + ulong(s)) * ulong(p.D) + ulong(d)] = bfloat(acc);
    }
}

struct DsEngramParams {
    uint T;
    uint D;
    uint hc;
    float eps;
};

kernel void ds_engram_apply_bf16(
    device bfloat* streams     [[buffer(0)]],
    device const float* ekv    [[buffer(1)]],
    device const float* gate   [[buffer(2)]],
    constant DsEngramParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint lane                  [[thread_index_in_simdgroup]])
{
    uint s = tgid.x;
    uint t = tgid.y;
    if (s >= p.hc || t >= p.T) return;
    device bfloat* xp = streams + (ulong(t) * ulong(p.hc) + ulong(s)) * ulong(p.D);
    device const float* kv_base = ekv + ulong(t) * ulong(p.hc + 1u) * ulong(p.D);
    device const float* kp = kv_base + ulong(s) * ulong(p.D);
    device const float* vp = kv_base + ulong(p.hc) * ulong(p.D);
    device const float* gp = gate + ulong(s) * ulong(p.D);

    float x_ss = 0.0f;
    float k_ss = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        float xv = float(xp[d]);
        float kv = kp[d];
        x_ss = fma(xv, xv, x_ss);
        k_ss = fma(kv, kv, k_ss);
    }
    float inv_x = rsqrt(simd_sum(x_ss) / float(p.D) + p.eps);
    float inv_k = rsqrt(simd_sum(k_ss) / float(p.D) + p.eps);

    float dot_v = 0.0f;
    for (uint d = lane; d < p.D; d += 32u) {
        dot_v = fma((float(xp[d]) * inv_x) * (kp[d] * inv_k), gp[d], dot_v);
    }
    float dval = simd_sum(dot_v) * rsqrt(float(p.D));
    float mag = sqrt(max(abs(dval), 1e-6f));
    float signed_mag = (dval < 0.0f) ? -mag : mag;
    float g = 1.0f / (1.0f + exp(-signed_mag));
    for (uint d = lane; d < p.D; d += 32u) {
        xp[d] = bfloat(float(xp[d]) + vp[d] * g);
    }
}

struct DsRopeParams {
    uint T;
    uint start_pos;
    uint n_heads;
    uint head_dim;
    uint n_nope;
    uint n_rot;
    uint inverse;
    float freq_base;
};

kernel void ds_rope_partial_f32(
    device float* x          [[buffer(0)]],
    constant DsRopeParams& p [[buffer(1)]],
    uint3 gid                [[thread_position_in_grid]])
{
    uint pair = gid.x;
    uint h = gid.y;
    uint t = gid.z;
    uint pairs = p.n_rot >> 1u;
    if (pair >= pairs || h >= p.n_heads || t >= p.T) return;
    float pos = float(p.start_pos + t);
    float freq = pow(p.freq_base, -2.0f * float(pair) / float(p.n_rot));
    float ang = pos * freq;
    float c = cos(ang);
    float s = (p.inverse != 0u) ? -sin(ang) : sin(ang);
    device float* hp = x + (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + ulong(p.n_nope);
    float x0 = hp[pair * 2u];
    float x1 = hp[pair * 2u + 1u];
    hp[pair * 2u] = x0 * c - x1 * s;
    hp[pair * 2u + 1u] = x0 * s + x1 * c;
}

struct DsKvWriteParams {
    uint T;
    uint start_pos;
    uint kv_ring_cap;
    uint head_dim;
    uint n_nope;
    uint n_rot;
    float freq_base;
    float eps;
};

kernel void ds_kv_norm_rope_write_f16(
    device const float* kv_in   [[buffer(0)]],
    device const float* norm_w  [[buffer(1)]],
    device half* kv_cache       [[buffer(2)]],
    constant DsKvWriteParams& p [[buffer(3)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    device const float* src = kv_in + ulong(t) * ulong(p.head_dim);
    uint pos = p.start_pos + t;
    uint slot_pos = ds_kv_ring_pos(pos, p.kv_ring_cap);
    device half* dst = kv_cache + ulong(slot_pos) * ulong(p.head_dim);

    float ss = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float v = src[d];
        ss = fma(v, v, ss);
    }
    float inv = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);

    for (uint d = lane; d < p.n_nope; d += 32u) {
        dst[d] = half(src[d] * inv * norm_w[d]);
    }
    uint pairs = p.n_rot >> 1u;
    for (uint pair = lane; pair < pairs; pair += 32u) {
        uint d0 = p.n_nope + pair * 2u;
        float x0 = src[d0] * inv * norm_w[d0];
        float x1 = src[d0 + 1u] * inv * norm_w[d0 + 1u];
        float freq = pow(p.freq_base, -2.0f * float(pair) / float(p.n_rot));
        float ang = float(pos) * freq;
        float c = cos(ang);
        float s = sin(ang);
        dst[d0] = half(x0 * c - x1 * s);
        dst[d0 + 1u] = half(x0 * s + x1 * c);
    }
}

struct DsKvRingWriteF32Params {
    uint T;
    uint start_pos;
    uint ring_cap;
    uint head_dim;
};

kernel void ds_kv_write_f32_ring(
    device const float* src           [[buffer(0)]],
    device float* dst_ring            [[buffer(1)]],
    constant DsKvRingWriteF32Params& p [[buffer(2)]],
    uint2 gid                         [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.head_dim || t >= p.T) return;
    uint slot_pos = ds_kv_ring_pos(p.start_pos + t, p.ring_cap);
    dst_ring[ulong(slot_pos) * ulong(p.head_dim) + ulong(d)] = src[ulong(t) * ulong(p.head_dim) + ulong(d)];
}

struct DsCompReduceParams {
    uint n_blocks;
    uint ratio;
    uint head_dim;
    uint start_raw_pos;
    uint raw_cap;
    float eps;
};

kernel void ds_comp_group_reduce(
    device const float* raw_kv     [[buffer(0)]],
    device const float* raw_score  [[buffer(1)]],
    device const float* norm_w     [[buffer(2)]],
    device float* comp_kv          [[buffer(3)]],
    constant DsCompReduceParams& p [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]])
{
    uint b = tgid;
    if (b >= p.n_blocks) return;
    device float* out = comp_kv + ulong(b) * ulong(p.head_dim);
    uint base_pos = p.start_raw_pos + b * p.ratio;
    float ss = 0.0f;
    for (uint d = lane; d < p.head_dim; d += 32u) {
        float acc = 0.0f;
        if (p.ratio == 1u) {
            uint pos = ds_kv_ring_pos(base_pos, p.raw_cap);
            acc = raw_kv[ulong(pos) * ulong(p.head_dim) + ulong(d)];
        } else {
            float mx = -1e30f;
            for (uint r = 0u; r < p.ratio; ++r) {
                uint pos = ds_kv_ring_pos(base_pos + r, p.raw_cap);
                float sc = raw_score[ulong(pos) * ulong(p.head_dim) + ulong(d)];
                mx = max(mx, sc);
            }
            float denom = 0.0f;
            for (uint r = 0u; r < p.ratio; ++r) {
                uint pos = ds_kv_ring_pos(base_pos + r, p.raw_cap);
                float w = exp(raw_score[ulong(pos) * ulong(p.head_dim) + ulong(d)] - mx);
                denom += w;
                acc = fma(w, raw_kv[ulong(pos) * ulong(p.head_dim) + ulong(d)], acc);
            }
            acc /= denom;
        }
        out[d] = acc;
        ss = fma(acc, acc, ss);
    }
    float inv = rsqrt(simd_sum(ss) / float(p.head_dim) + p.eps);
    for (uint d = lane; d < p.head_dim; d += 32u) {
        out[d] = out[d] * inv * norm_w[d];
    }
}

struct DsCompScatterParams {
    uint n_blocks;
    uint start_comp;
    uint ratio;
    uint head_dim;
    uint idx_dim;
    uint n_rot;
    float freq_base;
};

kernel void ds_comp_scatter_rope_f16(
    device const float* comp_kv_in  [[buffer(0)]],
    device const float* comp_ik_in  [[buffer(1)]],
    device half* comp_kv_cache      [[buffer(2)]],
    device half* comp_ik_cache      [[buffer(3)]],
    constant DsCompScatterParams& p [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]])
{
    uint b = tgid;
    if (b >= p.n_blocks) return;
    uint comp_idx = p.start_comp + b;
    float pos = float(comp_idx * p.ratio);
    uint kv_nope = (p.head_dim > p.n_rot) ? (p.head_dim - p.n_rot) : 0u;
    device const float* src_kv = comp_kv_in + ulong(b) * ulong(p.head_dim);
    device half* dst_kv = comp_kv_cache + ulong(comp_idx) * ulong(p.head_dim);
    for (uint d = lane; d < kv_nope; d += 32u) {
        dst_kv[d] = half(src_kv[d]);
    }
    uint pairs = p.n_rot >> 1u;
    for (uint pair = lane; pair < pairs; pair += 32u) {
        uint d0 = kv_nope + pair * 2u;
        float x0 = src_kv[d0];
        float x1 = src_kv[d0 + 1u];
        float freq = pow(p.freq_base, -2.0f * float(pair) / float(p.n_rot));
        float ang = pos * freq;
        float c = cos(ang);
        float s = sin(ang);
        dst_kv[d0] = half(x0 * c - x1 * s);
        dst_kv[d0 + 1u] = half(x0 * s + x1 * c);
    }

    uint ik_nope = (p.idx_dim > p.n_rot) ? (p.idx_dim - p.n_rot) : 0u;
    device const float* src_ik = comp_ik_in + ulong(b) * ulong(p.idx_dim);
    device half* dst_ik = comp_ik_cache + ulong(comp_idx) * ulong(p.idx_dim);
    for (uint d = lane; d < ik_nope; d += 32u) {
        dst_ik[d] = half(src_ik[d]);
    }
    for (uint pair = lane; pair < pairs; pair += 32u) {
        uint d0 = ik_nope + pair * 2u;
        float x0 = src_ik[d0];
        float x1 = src_ik[d0 + 1u];
        float freq = pow(p.freq_base, -2.0f * float(pair) / float(p.n_rot));
        float ang = pos * freq;
        float c = cos(ang);
        float s = sin(ang);
        dst_ik[d0] = half(x0 * c - x1 * s);
        dst_ik[d0 + 1u] = half(x0 * s + x1 * c);
    }
}

struct DsIndexerParams {
    uint T;
    uint start_pos;
    uint n_comp;
    uint max_comp;
    uint n_idx_head;
    uint idx_dim;
    uint ratio;
    uint top_k;
    float iw_scale;
};

kernel void ds_indexer_score_topk(
    device const float* idx_q     [[buffer(0)]],
    device const half* comp_ik    [[buffer(1)]],
    device const float* idx_w     [[buffer(2)]],
    device float* scratch_scores  [[buffer(3)]],
    device int* out_topk          [[buffer(4)]],
    constant DsIndexerParams& p   [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint tg_size                  [[threads_per_threadgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    uint q_pos = p.start_pos + t;
    uint n_elig = min((q_pos + 1u) / max(1u, p.ratio), p.n_comp);
    device int* dst = out_topk + ulong(t) * ulong(p.top_k);
    if (n_elig <= p.top_k) {
        for (uint k = tid; k < p.top_k; k += tg_size) {
            dst[k] = (k < n_elig) ? int(k) : -1;
        }
        return;
    }

    device float* sc_buf = scratch_scores + ulong(t) * ulong(p.max_comp);
    device const float* qp = idx_q + ulong(t) * ulong(p.n_idx_head) * ulong(p.idx_dim);
    device const float* wp = idx_w + ulong(t) * ulong(p.n_idx_head);
    uint wid = tid >> 5u;
    uint lane = tid & 31u;
    uint nw = tg_size >> 5u;

    for (uint c = wid; c < n_elig; c += nw) {
        device const half* kp = comp_ik + ulong(c) * ulong(p.idx_dim);
        float tot = 0.0f;
        for (uint h = 0u; h < p.n_idx_head; ++h) {
            device const float* qh = qp + ulong(h) * ulong(p.idx_dim);
            float dot_v = 0.0f;
            for (uint d = lane; d < p.idx_dim; d += 32u) {
                dot_v = fma(qh[d], float(kp[d]), dot_v);
            }
            float s = simd_sum(dot_v);
            if (lane == 0u && s > 0.0f) {
                tot = fma(wp[h] * p.iw_scale, s, tot);
            }
        }
        if (lane == 0u) sc_buf[c] = tot;
    }
    threadgroup_barrier(mem_flags::mem_device);

    if (tid == 0u) {
        for (uint k = 0u; k < p.top_k; ++k) {
            float best_s = -1e30f;
            int best_c = -1;
            for (uint c = 0u; c < n_elig; ++c) {
                float sv = sc_buf[c];
                if (sv > best_s) {
                    best_s = sv;
                    best_c = int(c);
                }
            }
            dst[k] = best_c;
            if (best_c >= 0) sc_buf[best_c] = -1e30f;
        }
    }
}

struct DsMqaAttnParams {
    uint T;
    uint start_pos;
    uint n_heads;
    uint head_dim;
    uint sliding_window;
    uint n_comp_sel;
    uint kv_ring_cap;
    uint swa_min_pos;
    uint use_comp;
    float scale;
};

kernel void ds_mqa_sink_comp_attn(
    device const float* Q         [[buffer(0)]],
    device const half* kv_cache   [[buffer(1)]],
    device const half* comp_kv    [[buffer(2)]],
    device const int* topk_sel    [[buffer(3)]],
    device const float* sinks     [[buffer(4)]],
    device float* out             [[buffer(5)]],
    constant DsMqaAttnParams& p   [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint h = tgid.x;
    uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    device const float* qp = Q + (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    device float* op = out + (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim);
    uint q_pos = p.start_pos + t;
    uint win_start = (p.sliding_window > 0u && q_pos + 1u > p.sliding_window)
        ? (q_pos + 1u - p.sliding_window) : 0u;
    if (win_start < p.swa_min_pos) win_start = min(p.swa_min_pos, q_pos);

    float m = sinks[h];
    float l = 1.0f;
    float q_reg[16];
    float acc_reg[16];
    uint n_it = min(16u, (p.head_dim + 31u) >> 5u);
    for (uint i = 0u; i < n_it; ++i) {
        uint d = i * 32u + lane;
        q_reg[i] = (d < p.head_dim) ? qp[d] : 0.0f;
        acc_reg[i] = 0.0f;
    }

    if (p.use_comp != 0u && p.n_comp_sel > 0u) {
        device const int* sel = topk_sel + ulong(t) * ulong(p.n_comp_sel);
        for (uint idx = 0u; idx < p.n_comp_sel; ++idx) {
            int c = sel[idx];
            if (c < 0) continue;
            device const half* kvp = comp_kv + ulong(uint(c)) * ulong(p.head_dim);
            float kv_reg[16];
            float dot_v = 0.0f;
            for (uint i = 0u; i < n_it; ++i) {
                uint d = i * 32u + lane;
                float kv_v = (d < p.head_dim) ? float(kvp[d]) : 0.0f;
                kv_reg[i] = kv_v;
                dot_v = fma(q_reg[i], kv_v, dot_v);
            }
            float sc = simd_sum(dot_v) * p.scale;
            float m_new = max(m, sc);
            float alpha = exp(m - m_new);
            float beta = exp(sc - m_new);
            l = l * alpha + beta;
            for (uint i = 0u; i < n_it; ++i) {
                acc_reg[i] = fma(beta, kv_reg[i], acc_reg[i] * alpha);
            }
            m = m_new;
        }
    }

    for (uint pos = win_start; pos <= q_pos; ++pos) {
        uint slot_pos = ds_kv_ring_pos(pos, p.kv_ring_cap);
        device const half* kvp = kv_cache + ulong(slot_pos) * ulong(p.head_dim);
        float kv_reg[16];
        float dot_v = 0.0f;
        for (uint i = 0u; i < n_it; ++i) {
            uint d = i * 32u + lane;
            float kv_v = (d < p.head_dim) ? float(kvp[d]) : 0.0f;
            kv_reg[i] = kv_v;
            dot_v = fma(q_reg[i], kv_v, dot_v);
        }
        float sc = simd_sum(dot_v) * p.scale;
        float m_new = max(m, sc);
        float alpha = exp(m - m_new);
        float beta = exp(sc - m_new);
        l = l * alpha + beta;
        for (uint i = 0u; i < n_it; ++i) {
            acc_reg[i] = fma(beta, kv_reg[i], acc_reg[i] * alpha);
        }
        m = m_new;
    }

    float inv_l = 1.0f / l;
    for (uint i = 0u; i < n_it; ++i) {
        uint d = i * 32u + lane;
        if (d < p.head_dim) op[d] = acc_reg[i] * inv_l;
    }
}

struct DsRouterParams {
    uint T;
    uint E;
    uint top_k;
    uint has_bias;
    float route_scale;
    float router_top_p;
    uint router_min_k;
};

kernel void ds_router_sqrtsoftplus_topk(
    device const float* logits  [[buffer(0)]],
    device const float* bias    [[buffer(1)]],
    device int* out_ids         [[buffer(2)]],
    device float* out_w         [[buffer(3)]],
    constant DsRouterParams& p  [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint lane                   [[thread_index_in_simdgroup]])
{
    uint t = tgid;
    if (t >= p.T) return;
    device const float* lp = logits + ulong(t) * ulong(p.E);
    device int* ids = out_ids + ulong(t) * ulong(p.top_k);
    device float* ws = out_w + ulong(t) * ulong(p.top_k);

    threadgroup float s_p[512];
    threadgroup float s_s[512];
    if (p.E <= 512u) {
        for (uint e = lane; e < p.E; e += 32u) {
            float x = lp[e];
            float sp = (x > 20.0f) ? x : log(1.0f + exp(x));
            float pv = sqrt(max(sp, 0.0f));
            s_p[e] = pv;
            s_s[e] = (p.has_bias != 0u) ? (pv + bias[e]) : pv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float picked_w[16];
        int picked_id[16];
        for (uint k = 0u; k < p.top_k; ++k) {
            float best_s = -1e30f;
            int best_e = -1;
            for (uint e = lane; e < p.E; e += 32u) {
                float sv = s_s[e];
                if (sv > best_s || (sv == best_s && (best_e < 0 || int(e) < best_e))) {
                    best_s = sv;
                    best_e = int(e);
                }
            }
            for (uint off = 16u; off > 0u; off >>= 1u) {
                float os = simd_shuffle_xor(best_s, ushort(off));
                int oe = simd_shuffle_xor(best_e, ushort(off));
                if (os > best_s || (os == best_s && oe >= 0 && (best_e < 0 || oe < best_e))) {
                    best_s = os;
                    best_e = oe;
                }
            }
            if (lane == 0u) {
                picked_id[k] = best_e;
                picked_w[k] = (best_e >= 0) ? s_p[best_e] : 0.0f;
                if (best_e >= 0) s_s[best_e] = -1e30f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (lane == 0u) {
            float denom = 1e-20f;
            for (uint k = 0u; k < p.top_k; ++k) denom += picked_w[k];
            if (p.router_top_p >= 1.0f || p.top_k <= 1u) {
                for (uint k = 0u; k < p.top_k; ++k) {
                    ids[k] = picked_id[k];
                    ws[k] = (picked_w[k] / denom) * p.route_scale;
                }
            } else {
                for (uint i = 1u; i < p.top_k; ++i) {
                    float kw = picked_w[i];
                    int ki = picked_id[i];
                    uint j = i;
                    while (j > 0u && (picked_w[j - 1u] < kw || (picked_w[j - 1u] == kw && picked_id[j - 1u] > ki))) {
                        picked_w[j] = picked_w[j - 1u];
                        picked_id[j] = picked_id[j - 1u];
                        --j;
                    }
                    picked_w[j] = kw;
                    picked_id[j] = ki;
                }
                uint min_keep = (p.router_min_k > 0u) ? min(p.router_min_k, p.top_k) : 1u;
                float kept_w = 0.0f;
                uint keep = 0u;
                for (uint k = 0u; k < p.top_k; ++k) {
                    kept_w += picked_w[k];
                    keep = k + 1u;
                    if (keep >= min_keep && (kept_w / denom) >= p.router_top_p) break;
                }
                float keep_denom = 1e-20f + kept_w;
                for (uint k = 0u; k < p.top_k; ++k) {
                    if (k < keep) {
                        ids[k] = picked_id[k];
                        ws[k] = (picked_w[k] / keep_denom) * p.route_scale;
                    } else {
                        ids[k] = -1;
                        ws[k] = 0.0f;
                    }
                }
            }
        }
    }
}

struct DsSwigluParams {
    uint n;
    float clamp_val;
};

kernel void ds_swiglu_f32(
    device const float* gate   [[buffer(0)]],
    device const float* up     [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant DsSwigluParams& p [[buffer(3)]],
    uint gid                   [[thread_position_in_grid]])
{
    if (gid >= p.n) return;
    float g = gate[gid];
    float u = up[gid];
    if (p.clamp_val > 0.0f) {
        g = min(g, p.clamp_val);
        u = clamp(u, -p.clamp_val, p.clamp_val);
    }
    out[gid] = (g / (1.0f + exp(-g))) * u;
}

struct DsDenseGemvParams {
    uint M;
    uint N;
    uint K;
};

kernel void ds_dense_bf16_gemv(
    device const float* x         [[buffer(0)]],
    device const bfloat* w        [[buffer(1)]],
    device float* y               [[buffer(2)]],
    constant DsDenseGemvParams& p [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + sg_id;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;
    device const float* xp = x + ulong(m) * ulong(p.K);
    device const bfloat* wp = w + ulong(n) * ulong(p.K);
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(xp[k], float(wp[k]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[ulong(m) * ulong(p.N) + ulong(n)] = acc;
    }
}

kernel void ds_dense_bf16_xbf16_gemv(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* w        [[buffer(1)]],
    device float* y               [[buffer(2)]],
    constant DsDenseGemvParams& p [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg_id                    [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]])
{
    uint n = tgid.x * 4u + sg_id;
    uint m = tgid.y;
    if (n >= p.N || m >= p.M) return;
    device const bfloat* xp = x + ulong(m) * ulong(p.K);
    device const bfloat* wp = w + ulong(n) * ulong(p.K);
    float acc = 0.0f;
    for (uint k = lane; k < p.K; k += 32u) {
        acc = fma(float(xp[k]), float(wp[k]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[ulong(m) * ulong(p.N) + ulong(n)] = acc;
    }
}

struct DsArgmaxParams {
    uint V;
};

kernel void ds_argmax_f32(
    device const float* logits [[buffer(0)]],
    device int* out_tok        [[buffer(1)]],
    constant DsArgmaxParams& p [[buffer(2)]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]])
{
    float best_v = -1e30f;
    int best_i = 0;
    for (uint i = tid; i < p.V; i += tg_size) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = int(i);
        }
    }
    uint lane = tid & 31u;
    uint wid = tid >> 5u;
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(best_v, ushort(off));
        int oi = simd_shuffle_xor(best_i, ushort(off));
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    threadgroup float sm_v[32];
    threadgroup int sm_i[32];
    if (lane == 0u) {
        sm_v[wid] = best_v;
        sm_i[wid] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint nw = (tg_size + 31u) >> 5u;
        float fv = sm_v[0];
        int fi = sm_i[0];
        for (uint w = 1u; w < nw; ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        out_tok[0] = fi;
    }
}
