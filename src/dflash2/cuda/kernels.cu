#include "dflash2/cuda/kernels.cuh"
#include <cmath>

namespace ink::dflash2_cuda {
namespace {

__device__ __forceinline__ float df2_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float df2_block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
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
    const __nv_bfloat16* __restrict__ embeddings,
    __nv_bfloat16* __restrict__ out,
    int T,
    int D,
    int vocab_size) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int id = tok_ids[t];
    if (id < 0 || id >= vocab_size) id = 0;
    const __nv_bfloat16* src = embeddings + (size_t)id * (size_t)D;
    __nv_bfloat16* dst = out + (size_t)t * (size_t)D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dst[d] = src[d];
    }
}

__global__ void embed_pair_kernel(
    const __nv_bfloat16* __restrict__ anchor_emb,
    const __nv_bfloat16* __restrict__ mask_emb,
    __nv_bfloat16* __restrict__ out,
    int B,
    int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    const int b = idx / D;
    const int d = idx % D;
    out[idx] = (b == 0) ? anchor_emb[d] : mask_emb[d];
}

__global__ void concat_taps_kernel(
    const __nv_bfloat16* __restrict__ taps,
    int stride,
    __nv_bfloat16* __restrict__ out,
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

__global__ void concat_taps_batch_kernel(
    const __nv_bfloat16* __restrict__ taps,
    int stride,
    const int32_t* __restrict__ aux_idx,
    __nv_bfloat16* __restrict__ out,
    int T,
    int D,
    int n_taps) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (idx >= n_taps * D || t >= T) return;
    const int tap = idx / D;
    const int d = idx % D;
    const int src_t = aux_idx[t];
    out[(size_t)t * (size_t)(n_taps * D) + (size_t)idx] =
        taps[((size_t)tap * (size_t)stride + (size_t)src_t) * (size_t)D + (size_t)d];
}

__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D,
    float eps) {
    const int row = blockIdx.x;
    const __nv_bfloat16* xr = x + (size_t)row * (size_t)D;
    __nv_bfloat16* yr = out + (size_t)row * (size_t)D;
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
    __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ add_src,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D,
    float eps) {
    const int row = blockIdx.x;
    __nv_bfloat16* rr = res + (size_t)row * (size_t)D;
    const __nv_bfloat16* ar = add_src + (size_t)row * (size_t)D;
    __nv_bfloat16* yr = out + (size_t)row * (size_t)D;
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
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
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
    __nv_bfloat16* row = x + ((size_t)t * (size_t)H + (size_t)h) * (size_t)HD;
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

__global__ void head_norm_rope_batch_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int T,
    int H,
    int HD,
    const int32_t* __restrict__ d_pos_arr,
    float theta,
    float eps,
    int use_rope) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (t >= T || h >= H || d >= HD) return;
    const int pos = d_pos_arr[t];
    __nv_bfloat16* row = x + ((size_t)t * (size_t)H + (size_t)h) * (size_t)HD;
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
        const float ang = (float)pos * freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = buf[d];
        const float x1 = buf[d + half];
        row[d] = __float2bfloat16(x0 * c - x1 * s);
        row[d + half] = __float2bfloat16(x1 * c + x0 * s);
    }
}

__global__ void store_ring_kv_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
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

__global__ void store_ring_kv_batch_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache_base,
    __nv_bfloat16* __restrict__ v_cache_base,
    const int32_t* __restrict__ d_pos_arr,
    const int32_t* __restrict__ d_slot_arr,
    int T,
    int cap,
    int kv_dim) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kv_dim) return;
    const int t = idx / kv_dim;
    const int d = idx % kv_dim;
    const int slot = d_slot_arr[t];
    const int pos = d_pos_arr[t] % cap;
    const size_t dst = ((size_t)slot * (size_t)cap + (size_t)pos) * (size_t)kv_dim + (size_t)d;
    k_cache_base[dst] = k_in[idx];
    v_cache_base[dst] = v_in[idx];
}

__global__ void grouped_dyn_conv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ base_k,
    const __nv_bfloat16* __restrict__ dyn_k,
    __nv_bfloat16* __restrict__ out,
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
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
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

    const __nv_bfloat16* q_ptr = q_blk + ((int64_t)t * n_heads + h) * head_dim;
    const float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;
    const int kv_stride = n_kv_heads * head_dim;

    for (int kp = c_start; kp < c_end; ++kp) {
        const int slot = kp % cap;
        const __nv_bfloat16* kp_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __nv_bfloat16* vp_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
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
        const __nv_bfloat16* kp_ptr = k_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
        const __nv_bfloat16* vp_ptr = v_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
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
        __nv_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * head_dim;
        o_ptr[d] = __float2bfloat16(acc / l_val);
    }
}

__global__ void swiglu_inplace_kernel(
    __nv_bfloat16* __restrict__ gate_out,
    const __nv_bfloat16* __restrict__ up,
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
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;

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
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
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
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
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

__global__ void topk_bf16_kernel(
    __nv_bfloat16* __restrict__ logits,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ draft_to_target,
    int M,
    int V,
    int K) {
    const int m = blockIdx.x;
    if (m >= M) return;
    __nv_bfloat16* row = logits + (size_t)m * (size_t)V;
    __shared__ float sm_v[32];
    __shared__ int32_t sm_i[32];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;

    for (int k = 0; k < K; ++k) {
        float bv = -1e30f;
        int32_t bi = 0;
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            const float v = __bfloat162float(row[i]);
            if (v > bv) {
                bv = v;
                bi = i;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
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
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                top_vals[(size_t)m * (size_t)K + (size_t)k] = bv;
                top_ids[(size_t)m * (size_t)K + (size_t)k] = draft_to_target ? draft_to_target[bi] : bi;
                row[bi] = __float2bfloat16(-1e30f);
            }
        }
        __syncthreads();
    }
}

__global__ void select_path_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_drafts,
    DraftTokenDist* __restrict__ out_q,
    int nd,
    int sel_rank,
    int top_k) {
    __shared__ float pv[1024];
    __shared__ float smem[32];
    __shared__ float scs[64];
    __shared__ int32_t pred_tok;

    const bool use_selector = (sel_rank > 0 && h_sel != nullptr && pred_cb != nullptr && succ_cb != nullptr);
    if (threadIdx.x == 0) pred_tok = *d_anchor_tok;
    __syncthreads();

    for (int pos = 0; pos < nd; ++pos) {
        if (use_selector) {
            const __nv_bfloat16* pr = pred_cb + (size_t)pred_tok * (size_t)sel_rank;
            const __nv_bfloat16* hr = h_sel + (size_t)pos * (size_t)sel_rank;
            for (int r = threadIdx.x; r < sel_rank; r += blockDim.x) {
                pv[r] = __bfloat162float(pr[r]) * __bfloat162float(hr[r]);
            }
            __syncthreads();

            for (int k = 0; k < top_k; ++k) {
                const int32_t cid = top_ids[(size_t)pos * (size_t)top_k + (size_t)k];
                const __nv_bfloat16* sr = succ_cb + (size_t)cid * (size_t)sel_rank;
                float part = 0.0f;
                for (int r = threadIdx.x; r < sel_rank; r += blockDim.x) {
                    part = fmaf(pv[r], __bfloat162float(sr[r]), part);
                }
                const float corr = df2_block_sum(part, smem);
                if (threadIdx.x == 0) {
                    scs[k] = top_vals[(size_t)pos * (size_t)top_k + (size_t)k] + corr;
                }
                __syncthreads();
            }
        } else {
            if (threadIdx.x < top_k) {
                scs[threadIdx.x] = top_vals[(size_t)pos * (size_t)top_k + (size_t)threadIdx.x];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0) {
            float best_s = scs[0];
            int32_t best_tok = top_ids[(size_t)pos * (size_t)top_k];
            for (int k = 1; k < top_k; ++k) {
                if (scs[k] > best_s) {
                    best_s = scs[k];
                    best_tok = top_ids[(size_t)pos * (size_t)top_k + (size_t)k];
                }
            }
            out_drafts[pos] = best_tok;
            if (out_q) {
                float sum_e = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    sum_e += expf(scs[k] - best_s);
                }
                out_q[pos].count = 1;
                out_q[pos].ids[0] = best_tok;
                out_q[pos].probs[0] = 1.0f;
                out_q[pos].pre_conf = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
            }
            pred_tok = best_tok;
        }
        __syncthreads();
    }
}

__global__ void gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ dst,
    int M,
    int D) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    const size_t total = (size_t)M * (size_t)D;
    if (idx >= total) return;
    const size_t row = idx / (size_t)D;
    const size_t col = idx % (size_t)D;
    dst[idx] = src[(size_t)ids[row] * (size_t)D + col];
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
    cudaStream_t stream) {
    fill_block_tokens_kernel<<<1, 32, 0, stream>>>(d_anchor_tok, mask_id, out_tokens, B);
}

void launch_embed_lookup(
    const int32_t* tok_ids,
    const __nv_bfloat16* embeddings,
    __nv_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    cudaStream_t stream) {
    embed_lookup_kernel<<<T, 256, 0, stream>>>(tok_ids, embeddings, out, T, D, vocab_size);
}

void launch_embed_pair(
    const __nv_bfloat16* anchor_emb,
    const __nv_bfloat16* mask_emb,
    __nv_bfloat16* out,
    int B,
    int D,
    cudaStream_t stream) {
    const int n = B * D;
    embed_pair_kernel<<<(n + 255) / 256, 256, 0, stream>>>(anchor_emb, mask_emb, out, B, D);
}

void launch_concat_taps(
    const __nv_bfloat16* taps,
    int stride,
    __nv_bfloat16* out,
    int T,
    int D,
    int n_taps,
    cudaStream_t stream) {
    concat_taps_kernel<<<dim3((n_taps * D + 255) / 256, T), 256, 0, stream>>>(
        taps, stride, out, T, D, n_taps);
}

void launch_concat_taps_batch(
    const __nv_bfloat16* taps,
    int stride,
    const int32_t* aux_idx,
    __nv_bfloat16* out,
    int T,
    int D,
    int n_taps,
    cudaStream_t stream) {
    concat_taps_batch_kernel<<<dim3((n_taps * D + 255) / 256, T), 256, 0, stream>>>(
        taps, stride, aux_idx, out, T, D, n_taps);
}

void launch_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int M,
    int D,
    float eps,
    cudaStream_t stream) {
    rmsnorm_kernel<<<M, 256, 0, stream>>>(x, w, out, D, eps);
}

void launch_add_rmsnorm(
    __nv_bfloat16* res,
    const __nv_bfloat16* add_src,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int M,
    int D,
    float eps,
    cudaStream_t stream) {
    add_rmsnorm_kernel<<<M, 256, 0, stream>>>(res, add_src, w, out, D, eps);
}

void launch_head_norm_rope(
    __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int T,
    int H,
    int HD,
    int start_pos,
    const int32_t* d_start_pos,
    float theta,
    float eps,
    int use_rope,
    cudaStream_t stream) {
    head_norm_rope_kernel<<<dim3(T, H), HD, 0, stream>>>(
        x, w, T, H, HD, start_pos, d_start_pos, theta, eps, use_rope);
}

void launch_head_norm_rope_batch(
    __nv_bfloat16* x,
    const __nv_bfloat16* w,
    int T,
    int H,
    int HD,
    const int32_t* d_pos_arr,
    float theta,
    float eps,
    int use_rope,
    cudaStream_t stream) {
    head_norm_rope_batch_kernel<<<dim3(T, H), HD, 0, stream>>>(
        x, w, T, H, HD, d_pos_arr, theta, eps, use_rope);
}

void launch_store_ring_kv(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
    int T,
    int start_pos,
    int cap,
    int kv_dim,
    cudaStream_t stream) {
    const int n = T * kv_dim;
    store_ring_kv_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        k_in, v_in, k_cache, v_cache, T, start_pos, cap, kv_dim);
}

void launch_store_ring_kv_batch(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache_base,
    __nv_bfloat16* v_cache_base,
    const int32_t* d_pos_arr,
    const int32_t* d_slot_arr,
    int T,
    int cap,
    int kv_dim,
    cudaStream_t stream) {
    const int n = T * kv_dim;
    store_ring_kv_batch_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
        k_in, v_in, k_cache_base, v_cache_base, d_pos_arr, d_slot_arr, T, cap, kv_dim);
}

void launch_grouped_dyn_conv(
    const __nv_bfloat16* x,
    const __nv_bfloat16* base_k,
    const __nv_bfloat16* dyn_k,
    __nv_bfloat16* out,
    int T,
    int D,
    int group_size,
    int kernel_size,
    int half_idx,
    cudaStream_t stream) {
    grouped_dyn_conv_kernel<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
        x, base_k, dyn_k, out, T, D, group_size, kernel_size, half_idx);
}

void launch_block_attn(
    const __nv_bfloat16* q_blk,
    const __nv_bfloat16* k_blk,
    const __nv_bfloat16* v_blk,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    const int32_t* d_anchor_pos,
    int blk,
    int cap,
    int window_size,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    cudaStream_t stream) {
    block_attn_kernel<<<dim3(n_heads, blk), head_dim, 0, stream>>>(
        q_blk, k_blk, v_blk, k_cache, v_cache, out, d_anchor_pos,
        blk, cap, window_size, n_heads, n_kv_heads, head_dim);
}

void launch_swiglu_inplace(
    __nv_bfloat16* gate_out,
    const __nv_bfloat16* up,
    int n,
    cudaStream_t stream) {
    swiglu_inplace_kernel<<<(n + 255) / 256, 256, 0, stream>>>(gate_out, up, n);
}

void launch_topk_f32(
    float* logits,
    float* top_vals,
    int32_t* top_ids,
    const int32_t* draft_to_target,
    int M,
    int V,
    int K,
    cudaStream_t stream) {
    topk_f32_kernel<<<M, 512, 0, stream>>>(logits, top_vals, top_ids, draft_to_target, M, V, K);
}

void launch_topk_bf16(
    __nv_bfloat16* logits,
    float* top_vals,
    int32_t* top_ids,
    const int32_t* draft_to_target,
    int M,
    int V,
    int K,
    cudaStream_t stream) {
    topk_bf16_kernel<<<M, 512, 0, stream>>>(logits, top_vals, top_ids, draft_to_target, M, V, K);
}

void launch_select_path(
    const int32_t* d_anchor_tok,
    const float* top_vals,
    const int32_t* top_ids,
    const __nv_bfloat16* h_sel,
    const __nv_bfloat16* pred_cb,
    const __nv_bfloat16* succ_cb,
    int32_t* out_drafts,
    DraftTokenDist* out_q,
    int nd,
    int sel_rank,
    int top_k,
    cudaStream_t stream) {
    select_path_kernel<<<1, 256, 0, stream>>>(
        d_anchor_tok, top_vals, top_ids, h_sel, pred_cb, succ_cb,
        out_drafts, out_q, nd, sel_rank, top_k);
}

void launch_gather_rows_bf16(
    const __nv_bfloat16* src,
    const int32_t* ids,
    __nv_bfloat16* dst,
    int M,
    int D,
    cudaStream_t stream) {
    const size_t total = (size_t)M * (size_t)D;
    gather_rows_bf16_kernel<<<(unsigned)((total + 255u) / 256u), 256, 0, stream>>>(
        src, ids, dst, M, D);
}

void launch_gather_rows_u8(
    const uint8_t* src,
    const int32_t* ids,
    uint8_t* dst,
    int M,
    int row_bytes,
    cudaStream_t stream) {
    const size_t total = (size_t)M * (size_t)row_bytes;
    gather_rows_u8_kernel<<<(unsigned)((total + 255u) / 256u), 256, 0, stream>>>(
        src, ids, dst, M, row_bytes);
}

}
