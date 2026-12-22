#include "dflash2/rocm/kernels.hpp"
#include <cmath>

namespace ink::dflash2_rocm {
namespace {

__device__ __forceinline__ float df2_wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float df2_warp_sum(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    return v;
}

__device__ __forceinline__ float df2_block_sum(float v, float* smem) {
    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    v = df2_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = 0.0f;
    if (wid == 0) {
        tot = (lane < nw) ? smem[lane] : 0.0f;
        tot = df2_warp_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float2 df2_bf16x2_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t df2_f32x2_to_bf16x2(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16) & 1u);
    ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__global__ void fill_block_tokens_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    int32_t mask_id,
    int32_t* __restrict__ out_tokens,
    int B) {
    const int i = threadIdx.x;
    if (i < B) {
        out_tokens[i] = (i == 0) ? *d_anchor_tok : mask_id;
    }
}

__global__ void embed_lookup_kernel(
    const int32_t* __restrict__ tok_ids,
    const __hip_bfloat16* __restrict__ embeddings,
    __hip_bfloat16* __restrict__ out,
    int T,
    int D,
    int vocab_size) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int id = tok_ids[t];
    if (id < 0 || id >= vocab_size) id = 0;
    const __hip_bfloat16* src = embeddings + (size_t)id * (size_t)D;
    __hip_bfloat16* dst = out + (size_t)t * (size_t)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

__global__ void concat_taps_kernel(
    const __hip_bfloat16* __restrict__ taps,
    int stride,
    __hip_bfloat16* __restrict__ out,
    int T,
    int D,
    int n_taps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (idx >= n_taps * D || t >= T) return;
    const int tap = idx / D;
    const int d = idx % D;
    out[(size_t)t * (size_t)(n_taps * D) + (size_t)idx] =
        taps[((size_t)tap * (size_t)stride + (size_t)t) * (size_t)D + (size_t)d];
}

__global__ void rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int D,
    float eps) {
    const int row = blockIdx.x;
    const __hip_bfloat16* xr = x + (size_t)row * (size_t)D;
    __hip_bfloat16* yr = out + (size_t)row * (size_t)D;
    const int D8 = D >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(xr);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* y4 = reinterpret_cast<uint4*>(yr);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 xv = x4[i];
        const float2 f0 = df2_bf16x2_to_f32x2(xv.x);
        const float2 f1 = df2_bf16x2_to_f32x2(xv.y);
        const float2 f2 = df2_bf16x2_to_f32x2(xv.z);
        const float2 f3 = df2_bf16x2_to_f32x2(xv.w);
        ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, ss));
        ss = fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss));
        ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, ss));
        ss = fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss));
    }
    for (int d = (D8 << 3) + threadIdx.x; d < D; d += blockDim.x) {
        const float v = __bfloat162float(xr[d]);
        ss = fmaf(v, v, ss);
    }
    __shared__ float smem[32];
    const float inv = rsqrtf(df2_block_sum(ss, smem) / (float)D + eps);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 xv = x4[i];
        const uint4 wv = w4[i];
        const float2 x0 = df2_bf16x2_to_f32x2(xv.x);
        const float2 x1 = df2_bf16x2_to_f32x2(xv.y);
        const float2 x2 = df2_bf16x2_to_f32x2(xv.z);
        const float2 x3 = df2_bf16x2_to_f32x2(xv.w);
        const float2 w0 = df2_bf16x2_to_f32x2(wv.x);
        const float2 w1 = df2_bf16x2_to_f32x2(wv.y);
        const float2 w2 = df2_bf16x2_to_f32x2(wv.z);
        const float2 w3 = df2_bf16x2_to_f32x2(wv.w);
        y4[i] = make_uint4(
            df2_f32x2_to_bf16x2(x0.x * inv * w0.x, x0.y * inv * w0.y),
            df2_f32x2_to_bf16x2(x1.x * inv * w1.x, x1.y * inv * w1.y),
            df2_f32x2_to_bf16x2(x2.x * inv * w2.x, x2.y * inv * w2.y),
            df2_f32x2_to_bf16x2(x3.x * inv * w3.x, x3.y * inv * w3.y));
    }
    for (int d = (D8 << 3) + threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16(__bfloat162float(xr[d]) * inv * __bfloat162float(w[d]));
    }
}

__global__ void add_rmsnorm_kernel(
    __hip_bfloat16* __restrict__ res,
    const __hip_bfloat16* __restrict__ add_src,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int D,
    float eps) {
    const int row = blockIdx.x;
    __hip_bfloat16* rr = res + (size_t)row * (size_t)D;
    const __hip_bfloat16* ar = add_src + (size_t)row * (size_t)D;
    __hip_bfloat16* yr = out + (size_t)row * (size_t)D;
    const int D8 = D >> 3;
    uint4* r4 = reinterpret_cast<uint4*>(rr);
    const uint4* a4 = reinterpret_cast<const uint4*>(ar);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* y4 = reinterpret_cast<uint4*>(yr);
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 rv = r4[i];
        const uint4 av = a4[i];
        const float2 r0 = df2_bf16x2_to_f32x2(rv.x);
        const float2 r1 = df2_bf16x2_to_f32x2(rv.y);
        const float2 r2 = df2_bf16x2_to_f32x2(rv.z);
        const float2 r3 = df2_bf16x2_to_f32x2(rv.w);
        const float2 a0 = df2_bf16x2_to_f32x2(av.x);
        const float2 a1 = df2_bf16x2_to_f32x2(av.y);
        const float2 a2 = df2_bf16x2_to_f32x2(av.z);
        const float2 a3 = df2_bf16x2_to_f32x2(av.w);
        const float s0x = r0.x + a0.x, s0y = r0.y + a0.y;
        const float s1x = r1.x + a1.x, s1y = r1.y + a1.y;
        const float s2x = r2.x + a2.x, s2y = r2.y + a2.y;
        const float s3x = r3.x + a3.x, s3y = r3.y + a3.y;
        r4[i] = make_uint4(
            df2_f32x2_to_bf16x2(s0x, s0y),
            df2_f32x2_to_bf16x2(s1x, s1y),
            df2_f32x2_to_bf16x2(s2x, s2y),
            df2_f32x2_to_bf16x2(s3x, s3y));
        ss = fmaf(s0x, s0x, fmaf(s0y, s0y, ss));
        ss = fmaf(s1x, s1x, fmaf(s1y, s1y, ss));
        ss = fmaf(s2x, s2x, fmaf(s2y, s2y, ss));
        ss = fmaf(s3x, s3x, fmaf(s3y, s3y, ss));
    }
    for (int d = (D8 << 3) + threadIdx.x; d < D; d += blockDim.x) {
        const float v = __bfloat162float(rr[d]) + __bfloat162float(ar[d]);
        rr[d] = __float2bfloat16(v);
        ss = fmaf(v, v, ss);
    }
    __shared__ float smem[32];
    const float inv = rsqrtf(df2_block_sum(ss, smem) / (float)D + eps);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 rv = r4[i];
        const uint4 wv = w4[i];
        const float2 x0 = df2_bf16x2_to_f32x2(rv.x);
        const float2 x1 = df2_bf16x2_to_f32x2(rv.y);
        const float2 x2 = df2_bf16x2_to_f32x2(rv.z);
        const float2 x3 = df2_bf16x2_to_f32x2(rv.w);
        const float2 w0 = df2_bf16x2_to_f32x2(wv.x);
        const float2 w1 = df2_bf16x2_to_f32x2(wv.y);
        const float2 w2 = df2_bf16x2_to_f32x2(wv.z);
        const float2 w3 = df2_bf16x2_to_f32x2(wv.w);
        y4[i] = make_uint4(
            df2_f32x2_to_bf16x2(x0.x * inv * w0.x, x0.y * inv * w0.y),
            df2_f32x2_to_bf16x2(x1.x * inv * w1.x, x1.y * inv * w1.y),
            df2_f32x2_to_bf16x2(x2.x * inv * w2.x, x2.y * inv * w2.y),
            df2_f32x2_to_bf16x2(x3.x * inv * w3.x, x3.y * inv * w3.y));
    }
    for (int d = (D8 << 3) + threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16(__bfloat162float(rr[d]) * inv * __bfloat162float(w[d]));
    }
}

__global__ void head_norm_rope_kernel(
    __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    int T,
    int H,
    int HD,
    int start_pos,
    const int32_t* __restrict__ d_start_pos,
    float theta,
    float eps,
    int use_rope) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= T || h >= H || d >= HD) return;
    const int sp = d_start_pos ? *d_start_pos : start_pos;
    __hip_bfloat16* row = x + ((size_t)t * (size_t)H + (size_t)h) * (size_t)HD;
    __shared__ float smem[32];
    __shared__ float buf[256];

    const float v = __bfloat162float(row[d]);
    const float inv = rsqrtf(df2_block_sum(v * v, smem) / (float)HD + eps);
    buf[d] = v * inv * __bfloat162float(w[d]);
    __syncthreads();

    if (!use_rope) {
        row[d] = __float2bfloat16(buf[d]);
        return;
    }
    const int half = HD >> 1;
    if (d < half) {
        const float freq = powf(theta, -2.0f * (float)d / (float)HD);
        const float ang = (float)(sp + t) * freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = buf[d];
        const float x1 = buf[d + half];
        row[d] = __float2bfloat16(x0 * c - x1 * s);
        row[d + half] = __float2bfloat16(x1 * c + x0 * s);
    }
}

__global__ void store_ring_kv_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    int T,
    int start_pos,
    int cap,
    int kv_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kv_dim) return;
    const int t = idx / kv_dim;
    const int d = idx % kv_dim;
    const int pos = (start_pos + t) % cap;
    k_cache[(size_t)pos * (size_t)kv_dim + (size_t)d] = k_in[idx];
    v_cache[(size_t)pos * (size_t)kv_dim + (size_t)d] = v_in[idx];
}

__global__ void grouped_dyn_conv_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ base_k,
    const __hip_bfloat16* __restrict__ dyn_k,
    __hip_bfloat16* __restrict__ out,
    int T,
    int D,
    int group_size,
    int kernel_size,
    int half_idx) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (t >= T || d >= D) return;
    const int nG = D / group_size;
    const int g = d / group_size;
    const int64_t d_base = (int64_t)t * (int64_t)(2 * kernel_size * nG) + (int64_t)(half_idx * kernel_size * nG) + g;
    float acc = 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
        if (t >= k) {
            const float w = __bfloat162float(base_k[(int64_t)k * D + d]) + __bfloat162float(dyn_k[d_base + (int64_t)k * nG]);
            const float xv = __bfloat162float(x[(int64_t)(t - k) * D + d]);
            acc = fmaf(w, xv, acc);
        }
    }
    out[(int64_t)t * D + d] = __float2bfloat16(acc);
}

__global__ void block_attn_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= n_heads || t >= blk) return;
    const int kv_h = h / (n_heads / n_kv_heads);
    const int apos = *d_anchor_pos;
    const int q_pos = apos + t;
    int c_start = (window_size > 0 && q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    if (apos > cap && apos - cap > c_start) c_start = apos - cap;
    const int c_end = apos;
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const int d = threadIdx.x;
    __shared__ float smem[32];

    const __hip_bfloat16* q_ptr = q_blk + ((int64_t)t * n_heads + h) * head_dim;
    const float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;
    const int kv_stride = n_kv_heads * head_dim;

    for (int kp = c_start; kp < c_end; ++kp) {
        const int slot = kp % cap;
        const __hip_bfloat16* kp_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __hip_bfloat16* vp_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        const float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        const float dot = df2_block_sum(qv * kv, smem) * inv_sqrt_d;
        const float mn = fmaxf(m_val, dot);
        const float al = (l_val > 0.0f) ? expf(m_val - mn) : 0.0f;
        const float p = expf(dot - mn);
        l_val = l_val * al + p;
        acc = acc * al + p * vv;
        m_val = mn;
    }

    for (int j = 0; j < blk; ++j) {
        const __hip_bfloat16* kp_ptr = k_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
        const __hip_bfloat16* vp_ptr = v_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
        const float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        const float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        const float dot = df2_block_sum(qv * kv, smem) * inv_sqrt_d;
        const float mn = fmaxf(m_val, dot);
        const float al = (l_val > 0.0f) ? expf(m_val - mn) : 0.0f;
        const float p = expf(dot - mn);
        l_val = l_val * al + p;
        acc = acc * al + p * vv;
        m_val = mn;
    }

    if (d < head_dim) {
        __hip_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * head_dim;
        o_ptr[d] = __float2bfloat16(acc / l_val);
    }
}

__global__ void block_attn_splitk_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int num_splits) {
    const int kv_h = blockIdx.x;
    const int sp = blockIdx.y;
    const int t_base = blockIdx.z * 4;
    if (kv_h >= n_kv_heads || sp >= num_splits || t_base >= blk) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = t_base + wid;
    const int G = n_heads / n_kv_heads;
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const int64_t kv_stride = (int64_t)n_kv_heads * head_dim;

    const int apos = *d_anchor_pos;
    const int q_pos_min = apos + t_base;
    int c_min = (window_size > 0 && q_pos_min + 1 > window_size) ? (q_pos_min + 1 - window_size) : 0;
    if (apos > cap && apos - cap > c_min) c_min = apos - cap;
    const int c_end = apos;
    const int total_ctx = (c_end > c_min) ? (c_end - c_min) : 0;
    const int chunk = (total_ctx + num_splits - 1) / num_splits;
    const int s_beg = c_min + sp * chunk;
    const int s_end = (s_beg + chunk < c_end) ? (s_beg + chunk) : c_end;

    int c_start_t = c_min;
    if (t < blk) {
        const int q_pos_t = apos + t;
        c_start_t = (window_size > 0 && q_pos_t + 1 > window_size) ? (q_pos_t + 1 - window_size) : 0;
        if (apos > cap && apos - cap > c_start_t) c_start_t = apos - cap;
    }

    __shared__ __hip_bfloat16 s_k[4 * 128];
    __shared__ __hip_bfloat16 s_v[4 * 128];

    for (int g_base = 0; g_base < G; g_base += 4) {
        const int g_cnt = (G - g_base < 4) ? (G - g_base) : 4;
        float q0[4], q1[4], q2[4], q3[4];
        float a0[4], a1[4], a2[4], a3[4];
        float mv[4], lv[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            mv[g] = -3.402823466e38f;
            lv[g] = 0.0f;
            a0[g] = 0.0f; a1[g] = 0.0f; a2[g] = 0.0f; a3[g] = 0.0f;
            if (t < blk && g < g_cnt) {
                const int h = kv_h * G + g_base + g;
                const __hip_bfloat16* qp = q_blk + ((int64_t)t * n_heads + h) * head_dim;
                q0[g] = __bfloat162float(qp[lane]);
                q1[g] = __bfloat162float(qp[lane + 32]);
                q2[g] = __bfloat162float(qp[lane + 64]);
                q3[g] = __bfloat162float(qp[lane + 96]);
            } else {
                q0[g] = 0.0f; q1[g] = 0.0f; q2[g] = 0.0f; q3[g] = 0.0f;
            }
        }

        int slot = (s_beg < s_end) ? (s_beg % cap) : 0;
        for (int kp_tile = s_beg; kp_tile < s_end; kp_tile += 4) {
            const int n_tile = (s_end - kp_tile < 4) ? (s_end - kp_tile) : 4;
            if (wid < n_tile) {
                int r_slot = slot + wid;
                if (r_slot >= cap) r_slot -= cap;
                const __hip_bfloat16* kp_ptr = k_cache + (int64_t)r_slot * kv_stride + kv_h * head_dim;
                const __hip_bfloat16* vp_ptr = v_cache + (int64_t)r_slot * kv_stride + kv_h * head_dim;
                const int off = wid * 128;
                s_k[off + lane] = kp_ptr[lane];
                s_k[off + lane + 32] = kp_ptr[lane + 32];
                s_k[off + lane + 64] = kp_ptr[lane + 64];
                s_k[off + lane + 96] = kp_ptr[lane + 96];
                s_v[off + lane] = vp_ptr[lane];
                s_v[off + lane + 32] = vp_ptr[lane + 32];
                s_v[off + lane + 64] = vp_ptr[lane + 64];
                s_v[off + lane + 96] = vp_ptr[lane + 96];
            }
            slot += n_tile;
            if (slot >= cap) slot -= cap;
            __syncthreads();

            if (t < blk) {
                for (int u = 0; u < n_tile; ++u) {
                    if (kp_tile + u < c_start_t) continue;
                    const int off = u * 128;
                    const float k0 = __bfloat162float(s_k[off + lane]);
                    const float k1 = __bfloat162float(s_k[off + lane + 32]);
                    const float k2 = __bfloat162float(s_k[off + lane + 64]);
                    const float k3 = __bfloat162float(s_k[off + lane + 96]);
                    const float v0 = __bfloat162float(s_v[off + lane]);
                    const float v1 = __bfloat162float(s_v[off + lane + 32]);
                    const float v2 = __bfloat162float(s_v[off + lane + 64]);
                    const float v3 = __bfloat162float(s_v[off + lane + 96]);
                    for (int g = 0; g < g_cnt; ++g) {
                        float dot = fmaf(q0[g], k0, 0.0f);
                        dot = fmaf(q1[g], k1, dot);
                        dot = fmaf(q2[g], k2, dot);
                        dot = fmaf(q3[g], k3, dot);
                        dot = df2_wave32_sum(dot) * inv_sqrt_d;
                        const float mn = fmaxf(mv[g], dot);
                        const float al = (lv[g] > 0.0f) ? expf(mv[g] - mn) : 0.0f;
                        const float pr = expf(dot - mn);
                        lv[g] = lv[g] * al + pr;
                        a0[g] = fmaf(pr, v0, a0[g] * al);
                        a1[g] = fmaf(pr, v1, a1[g] * al);
                        a2[g] = fmaf(pr, v2, a2[g] * al);
                        a3[g] = fmaf(pr, v3, a3[g] * al);
                        mv[g] = mn;
                    }
                }
            }
            __syncthreads();
        }

        if (t < blk) {
            for (int g = 0; g < g_cnt; ++g) {
                const int h = kv_h * G + g_base + g;
                const int64_t base = ((int64_t)sp * blk + t) * n_heads + h;
                float* po = part_o + base * head_dim;
                po[lane] = a0[g];
                po[lane + 32] = a1[g];
                po[lane + 64] = a2[g];
                po[lane + 96] = a3[g];
                if (lane == 0) {
                    part_ml[base * 2] = mv[g];
                    part_ml[base * 2 + 1] = lv[g];
                }
            }
        }
    }
}

__global__ void block_attn_reduce_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    __hip_bfloat16* __restrict__ out,
    int blk,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int num_splits) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    if (h >= n_heads || t >= blk || lane >= 32) return;

    const int kv_h = h / (n_heads / n_kv_heads);
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    const int64_t kv_stride = (int64_t)n_kv_heads * head_dim;

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int sp = 0; sp < num_splits; ++sp) {
        const int64_t base = ((int64_t)sp * blk + t) * n_heads + h;
        const float m_s = part_ml[base * 2];
        const float l_s = part_ml[base * 2 + 1];
        if (l_s <= 0.0f) continue;
        const float m_new = fmaxf(m_val, m_s);
        const float a_old = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        const float a_new = expf(m_s - m_new);
        l_val = l_val * a_old + l_s * a_new;
        m_val = m_new;
        const float* po = part_o + base * head_dim;
        a0 = a0 * a_old + po[lane] * a_new;
        a1 = a1 * a_old + po[lane + 32] * a_new;
        a2 = a2 * a_old + po[lane + 64] * a_new;
        a3 = a3 * a_old + po[lane + 96] * a_new;
    }

    const __hip_bfloat16* qp = q_blk + ((int64_t)t * n_heads + h) * head_dim;
    const float q0 = __bfloat162float(qp[lane]);
    const float q1 = __bfloat162float(qp[lane + 32]);
    const float q2 = __bfloat162float(qp[lane + 64]);
    const float q3 = __bfloat162float(qp[lane + 96]);

    for (int j = 0; j < blk; ++j) {
        const __hip_bfloat16* kp_ptr = k_blk + (int64_t)j * kv_stride + kv_h * head_dim;
        const __hip_bfloat16* vp_ptr = v_blk + (int64_t)j * kv_stride + kv_h * head_dim;
        float dot = fmaf(q0, __bfloat162float(kp_ptr[lane]), 0.0f);
        dot = fmaf(q1, __bfloat162float(kp_ptr[lane + 32]), dot);
        dot = fmaf(q2, __bfloat162float(kp_ptr[lane + 64]), dot);
        dot = fmaf(q3, __bfloat162float(kp_ptr[lane + 96]), dot);
        dot = df2_wave32_sum(dot) * inv_sqrt_d;
        const float mn = fmaxf(m_val, dot);
        const float al = (l_val > 0.0f) ? expf(m_val - mn) : 0.0f;
        const float pr = expf(dot - mn);
        l_val = l_val * al + pr;
        a0 = fmaf(pr, __bfloat162float(vp_ptr[lane]), a0 * al);
        a1 = fmaf(pr, __bfloat162float(vp_ptr[lane + 32]), a1 * al);
        a2 = fmaf(pr, __bfloat162float(vp_ptr[lane + 64]), a2 * al);
        a3 = fmaf(pr, __bfloat162float(vp_ptr[lane + 96]), a3 * al);
        m_val = mn;
    }

    const float inv_l = 1.0f / l_val;
    __hip_bfloat16* op = out + ((int64_t)t * n_heads + h) * head_dim;
    op[lane] = __float2bfloat16(a0 * inv_l);
    op[lane + 32] = __float2bfloat16(a1 * inv_l);
    op[lane + 64] = __float2bfloat16(a2 * inv_l);
    op[lane + 96] = __float2bfloat16(a3 * inv_l);
}

__global__ void swiglu_inplace_kernel(
    __hip_bfloat16* __restrict__ gate_out,
    const __hip_bfloat16* __restrict__ up,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = __bfloat162float(gate_out[i]);
    const float u = __bfloat162float(up[i]);
    const float s = g / (1.0f + expf(-g));
    gate_out[i] = __float2bfloat16(s * u);
}

__global__ void topk_f32_kernel(
    float* __restrict__ logits,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ draft_to_target,
    int M,
    int V,
    int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    float* row = logits + (size_t)m * (size_t)V;
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;

    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int32_t bi = 0;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            const float v = row[i];
            if (v > bv) {
                bv = v;
                bi = i;
            }
        }
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off);
            const int32_t oi = __shfl_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm_v[wid] = bv;
            sm_i[wid] = bi;
        }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < nw) ? sm_v[lane] : -1e30f;
            bi = (lane < nw) ? sm_i[lane] : 0;
            for (int off = warpSize >> 1; off > 0; off >>= 1) {
                const float ov = __shfl_xor(bv, off);
                const int32_t oi = __shfl_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                top_vals[(size_t)m * (size_t)K + (size_t)k] = bv;
                top_ids[(size_t)m * (size_t)K + (size_t)k] = draft_to_target ? draft_to_target[bi] : bi;
                row[bi] = -1e30f;
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ double df2_keyed_uniform01(uint64_t seed, uint32_t pos, uint32_t token_id) {
    uint64_t x = seed ^ (static_cast<uint64_t>(pos) * 0x9e3779b97f4a7c15ULL) ^
                 (static_cast<uint64_t>(token_id) * 0xbf58476d1ce4e5b9ULL);
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    uint64_t h = x ^ (x >> 31);
    return (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

__global__ void select_path_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __hip_bfloat16* __restrict__ h_sel,
    const __hip_bfloat16* __restrict__ pred_cb,
    const __hip_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_drafts,
    DraftTokenDist* __restrict__ out_q,
    int nd,
    int sel_rank,
    int top_k,
    const DFlash2SelectParams* __restrict__ sel_params) {
    __shared__ float pv[1024];
    __shared__ float smem[32];
    __shared__ float scs[64];
    __shared__ int32_t cids[64];
    __shared__ int32_t pred_tok;

    const bool use_selector = (sel_rank > 0 && h_sel != nullptr && pred_cb != nullptr && succ_cb != nullptr);
    const int cand_k = (top_k < 1) ? 1 : ((top_k > 64) ? 64 : top_k);
    const float inv_temp = sel_params ? sel_params->inv_temp : 0.0f;
    const float top_p = sel_params ? sel_params->top_p : 1.0f;
    const int32_t sp_top_k = sel_params ? sel_params->top_k : 0;
    const float min_p = sel_params ? sel_params->min_p : 0.0f;
    const float softcap = sel_params ? sel_params->softcap : 0.0f;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool use_keyed = sel_params && (sel_params->use_keyed_coupling != 0);
    const uint64_t keyed_seed = sel_params ? sel_params->keyed_seed : 0ULL;
    const uint32_t keyed_base_pos = sel_params ? sel_params->keyed_base_pos : 0u;

    if (threadIdx.x == 0) pred_tok = *d_anchor_tok;
    __syncthreads();

    for (int pos = 0; pos < nd; ++pos) {
        if (use_selector) {
            const __hip_bfloat16* pr = pred_cb + (size_t)pred_tok * (size_t)sel_rank;
            const __hip_bfloat16* hr = h_sel + (size_t)pos * (size_t)sel_rank;
            for (int r = threadIdx.x; r < sel_rank; r += blockDim.x) {
                pv[r] = __bfloat162float(pr[r]) * __bfloat162float(hr[r]);
            }
            __syncthreads();

            for (int k = 0; k < cand_k; ++k) {
                const int32_t cid = top_ids[(size_t)pos * (size_t)top_k + (size_t)k];
                const __hip_bfloat16* sr = succ_cb + (size_t)cid * (size_t)sel_rank;
                float part = 0.0f;
                for (int r = threadIdx.x; r < sel_rank; r += blockDim.x) {
                    part = fmaf(pv[r], __bfloat162float(sr[r]), part);
                }
                const float corr = df2_block_sum(part, smem);
                if (threadIdx.x == 0) {
                    const float raw = top_vals[(size_t)pos * (size_t)top_k + (size_t)k] + corr;
                    scs[k] = (softcap > 0.0f) ? (tanhf(raw * inv_cap) * softcap) : raw;
                    cids[k] = cid;
                }
                __syncthreads();
            }
        } else {
            if (threadIdx.x < cand_k) {
                const float raw = top_vals[(size_t)pos * (size_t)top_k + (size_t)threadIdx.x];
                scs[threadIdx.x] = (softcap > 0.0f) ? (tanhf(raw * inv_cap) * softcap) : raw;
                cids[threadIdx.x] = top_ids[(size_t)pos * (size_t)top_k + (size_t)threadIdx.x];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            float pre_conf = 0.0f;
            if (out_q) {
                float pre_max = scs[0];
                for (int k = 1; k < cand_k; ++k) {
                    if (scs[k] > pre_max) pre_max = scs[k];
                }
                const float conf_scale = (inv_temp > 0.0f) ? inv_temp : 1.0f;
                float pre_sum = 0.0f;
                for (int k = 0; k < cand_k; ++k) {
                    pre_sum += expf((scs[k] - pre_max) * conf_scale);
                }
                pre_conf = (pre_sum > 0.0f) ? (1.0f / pre_sum) : 0.0f;
            }

            if (inv_temp <= 0.0f) {
                float best_s = scs[0];
                int32_t best_tok = cids[0];
                for (int k = 1; k < cand_k; ++k) {
                    if (scs[k] > best_s || (scs[k] == best_s && cids[k] < best_tok)) {
                        best_s = scs[k];
                        best_tok = cids[k];
                    }
                }
                out_drafts[pos] = best_tok;
                if (out_q) {
                    out_q[pos].count = 1;
                    out_q[pos].ids[0] = best_tok;
                    out_q[pos].probs[0] = 1.0f;
                    out_q[pos].pre_conf = pre_conf;
                }
                pred_tok = best_tok;
            } else {
                for (int i = 1; i < cand_k; ++i) {
                    const float kv = scs[i];
                    const int32_t ki = cids[i];
                    int j = i - 1;
                    while (j >= 0 && (scs[j] < kv || (scs[j] == kv && cids[j] > ki))) {
                        scs[j + 1] = scs[j];
                        cids[j + 1] = cids[j];
                        --j;
                    }
                    scs[j + 1] = kv;
                    cids[j + 1] = ki;
                }
                int keep = (cand_k < 16) ? cand_k : 16;
                if (sp_top_k > 0 && sp_top_k < keep) keep = sp_top_k;
                const float max_s = scs[0];
                float sum_w = 0.0f;
                for (int k = 0; k < keep; ++k) {
                    scs[k] = expf((scs[k] - max_s) * inv_temp);
                    sum_w += scs[k];
                }
                if (min_p > 0.0f && keep > 1) {
                    const float thresh = fminf(1.0f, min_p) * scs[0];
                    int cut = 1;
                    for (int k = 1; k < keep; ++k) {
                        if (scs[k] >= thresh) cut = k + 1;
                        else break;
                    }
                    keep = cut;
                    sum_w = 0.0f;
                    for (int k = 0; k < keep; ++k) sum_w += scs[k];
                }
                if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
                    float cum = 0.0f;
                    int cut = keep;
                    for (int k = 0; k < keep; ++k) {
                        cum += scs[k] / sum_w;
                        if (cum >= top_p) {
                            cut = k + 1;
                            break;
                        }
                    }
                    keep = cut;
                    sum_w = 0.0f;
                    for (int k = 0; k < keep; ++k) sum_w += scs[k];
                }
                const float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;
                int32_t chosen = cids[keep - 1];
                if (use_keyed) {
                    double best_g = -1e300;
                    bool found = false;
                    for (int k = 0; k < keep; ++k) {
                        const float p = scs[k] * inv_sum;
                        if (out_q) {
                            out_q[pos].probs[k] = p;
                            out_q[pos].ids[k] = cids[k];
                        }
                        if (p > 0.0f) {
                            const double uk = df2_keyed_uniform01(
                                keyed_seed, keyed_base_pos + static_cast<uint32_t>(pos), static_cast<uint32_t>(cids[k]));
                            const double g = log(static_cast<double>(p)) - log(-log(uk));
                            if (!found || g > best_g || (g == best_g && cids[k] < chosen)) {
                                best_g = g;
                                chosen = cids[k];
                                found = true;
                            }
                        }
                    }
                } else {
                    const float u = (pos < 16) ? sel_params->u[pos] : 0.5f;
                    float acc = 0.0f;
                    bool picked = false;
                    for (int k = 0; k < keep; ++k) {
                        const float p = scs[k] * inv_sum;
                        if (out_q) {
                            out_q[pos].probs[k] = p;
                            out_q[pos].ids[k] = cids[k];
                        }
                        acc += p;
                        if (!picked && u < acc) {
                            chosen = cids[k];
                            picked = true;
                        }
                    }
                }
                if (out_q) {
                    out_q[pos].count = keep;
                    out_q[pos].pre_conf = pre_conf;
                }
                out_drafts[pos] = chosen;
                pred_tok = chosen;
            }
        }
        __syncthreads();
    }
}

__global__ void gather_rows_u8_kernel(
    const uint8_t* __restrict__ src,
    const int32_t* __restrict__ ids,
    uint8_t* __restrict__ dst,
    int M,
    int row_bytes) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)M * (size_t)row_bytes;
    if (idx >= total) return;
    const size_t row = idx / (size_t)row_bytes;
    const size_t col = idx % (size_t)row_bytes;
    dst[idx] = src[(size_t)ids[row] * (size_t)row_bytes + col];
}

}

void launch_fill_block_tokens(
    const int32_t* d_anchor_tok,
    int32_t mask_id,
    int32_t* out_tokens,
    int B,
    hipStream_t stream) {
    hipLaunchKernelGGL(fill_block_tokens_kernel, dim3(1), dim3(32), 0, stream, d_anchor_tok, mask_id, out_tokens, B);
}

void launch_embed_lookup(
    const int32_t* tok_ids,
    const __hip_bfloat16* embeddings,
    __hip_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    hipStream_t stream) {
    hipLaunchKernelGGL(embed_lookup_kernel, dim3(T), dim3(256), 0, stream, tok_ids, embeddings, out, T, D, vocab_size);
}

void launch_concat_taps(
    const __hip_bfloat16* taps,
    int stride,
    __hip_bfloat16* out,
    int T,
    int D,
    int n_taps,
    hipStream_t stream) {
    hipLaunchKernelGGL(
        concat_taps_kernel, dim3((n_taps * D + 255) / 256, T), dim3(256), 0, stream,
        taps, stride, out, T, D, n_taps);
}

void launch_rmsnorm(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* out,
    int M,
    int D,
    float eps,
    hipStream_t stream) {
    hipLaunchKernelGGL(rmsnorm_kernel, dim3(M), dim3(256), 0, stream, x, w, out, D, eps);
}

void launch_add_rmsnorm(
    __hip_bfloat16* res,
    const __hip_bfloat16* add_src,
    const __hip_bfloat16* w,
    __hip_bfloat16* out,
    int M,
    int D,
    float eps,
    hipStream_t stream) {
    hipLaunchKernelGGL(add_rmsnorm_kernel, dim3(M), dim3(256), 0, stream, res, add_src, w, out, D, eps);
}

void launch_head_norm_rope(
    __hip_bfloat16* x,
    const __hip_bfloat16* w,
    int T,
    int H,
    int HD,
    int start_pos,
    const int32_t* d_start_pos,
    float theta,
    float eps,
    int use_rope,
    hipStream_t stream) {
    hipLaunchKernelGGL(
        head_norm_rope_kernel, dim3(T, H), dim3(HD), 0, stream,
        x, w, T, H, HD, start_pos, d_start_pos, theta, eps, use_rope);
}

void launch_store_ring_kv(
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
    int T,
    int start_pos,
    int cap,
    int kv_dim,
    hipStream_t stream) {
    const int n = T * kv_dim;
    hipLaunchKernelGGL(
        store_ring_kv_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
        k_in, v_in, k_cache, v_cache, T, start_pos, cap, kv_dim);
}

void launch_grouped_dyn_conv(
    const __hip_bfloat16* x,
    const __hip_bfloat16* base_k,
    const __hip_bfloat16* dyn_k,
    __hip_bfloat16* out,
    int T,
    int D,
    int group_size,
    int kernel_size,
    int half_idx,
    hipStream_t stream) {
    hipLaunchKernelGGL(
        grouped_dyn_conv_kernel, dim3((D + 255) / 256, T), dim3(256), 0, stream,
        x, base_k, dyn_k, out, T, D, group_size, kernel_size, half_idx);
}

void launch_block_attn(
    const __hip_bfloat16* q_blk,
    const __hip_bfloat16* k_blk,
    const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    __hip_bfloat16* out,
    const int32_t* d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    hipStream_t stream) {
    hipLaunchKernelGGL(
        block_attn_kernel, dim3(n_heads, blk), dim3(head_dim), 0, stream,
        q_blk, k_blk, v_blk, k_cache, v_cache, out, d_anchor_pos,
        blk, cap, window_size, n_heads, n_kv_heads, head_dim);
}

void launch_block_attn_splitk(
    const __hip_bfloat16* q_blk,
    const __hip_bfloat16* k_blk,
    const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    float* part_o,
    float* part_ml,
    __hip_bfloat16* out,
    const int32_t* d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int num_splits,
    hipStream_t stream) {
    if (head_dim != 128 || num_splits <= 1 || !part_o || !part_ml) {
        launch_block_attn(
            q_blk, k_blk, v_blk, k_cache, v_cache, out, d_anchor_pos,
            blk, cap, window_size, n_heads, n_kv_heads, head_dim, stream);
        return;
    }
    hipLaunchKernelGGL(
        block_attn_splitk_kernel, dim3(n_kv_heads, num_splits, (blk + 3) / 4), dim3(128), 0, stream,
        q_blk, k_cache, v_cache, part_o, part_ml, d_anchor_pos,
        blk, cap, window_size, n_heads, n_kv_heads, head_dim, num_splits);
    hipLaunchKernelGGL(
        block_attn_reduce_kernel, dim3(n_heads, blk), dim3(32), 0, stream,
        q_blk, k_blk, v_blk, part_o, part_ml, out,
        blk, n_heads, n_kv_heads, head_dim, num_splits);
}

void launch_swiglu_inplace(
    __hip_bfloat16* gate_out,
    const __hip_bfloat16* up,
    int n,
    hipStream_t stream) {
    hipLaunchKernelGGL(swiglu_inplace_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, gate_out, up, n);
}

void launch_topk_f32(
    float* logits,
    float* top_vals,
    int32_t* top_ids,
    const int32_t* draft_to_target,
    int M,
    int V,
    int K,
    hipStream_t stream) {
    hipLaunchKernelGGL(topk_f32_kernel, dim3(M), dim3(512), 0, stream, logits, top_vals, top_ids, draft_to_target, M, V, K);
}

void launch_select_path(
    const int32_t* d_anchor_tok,
    const float* top_vals,
    const int32_t* top_ids,
    const __hip_bfloat16* h_sel,
    const __hip_bfloat16* pred_cb,
    const __hip_bfloat16* succ_cb,
    int32_t* out_drafts,
    DraftTokenDist* out_q,
    int nd,
    int sel_rank,
    int top_k,
    hipStream_t stream,
    const DFlash2SelectParams* d_sel_params) {
    hipLaunchKernelGGL(
        select_path_kernel, dim3(1), dim3(256), 0, stream,
        d_anchor_tok, top_vals, top_ids, h_sel, pred_cb, succ_cb, out_drafts, out_q, nd, sel_rank, top_k, d_sel_params);
}

void launch_gather_rows_u8(
    const uint8_t* src,
    const int32_t* ids,
    uint8_t* dst,
    int M,
    int row_bytes,
    hipStream_t stream) {
    const size_t total = (size_t)M * (size_t)row_bytes;
    hipLaunchKernelGGL(
        gather_rows_u8_kernel, dim3((unsigned)((total + 255u) / 256u)), dim3(256), 0, stream,
        src, ids, dst, M, row_bytes);
}

}
