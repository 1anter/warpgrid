#include "models/nemochonk/cuda/dflash2.cuh"
#include "cuda/kernels_exl3.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink {

#define NCDF_CHECK_CUDA(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        throw std::runtime_error(std::string("NemoChonkDF2 CUDA error: ") + cudaGetErrorString(_e)); \
    } \
} while (0)

#define NCDF_CHECK_CUBLAS(call) do { \
    cublasStatus_t _s = (call); \
    if (_s != CUBLAS_STATUS_SUCCESS) { \
        throw std::runtime_error("NemoChonkDF2 cuBLAS error: " + std::to_string((int)_s)); \
    } \
} while (0)

namespace {

__device__ __forceinline__ float ncdf_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float ncdf_block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nw = (blockDim.x + 31) >> 5;
    v = ncdf_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float tot = 0.0f;
    if (wid == 0) {
        tot = (lane < nw) ? smem[lane] : 0.0f;
        tot = ncdf_warp_sum(tot);
        if (lane == 0) smem[0] = tot;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float2 ncdf_bf16x2_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t ncdf_f32x2_to_bf16x2(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16) & 1u);
    ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__global__ void ncdf_fill_block_tokens_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    int32_t mask_id,
    int32_t* __restrict__ out_tokens,
    int B) {
    const int i = threadIdx.x;
    if (i < B) {
        out_tokens[i] = (i == 0) ? *d_anchor_tok : mask_id;
    }
}

__global__ void ncdf_embed_lookup_kernel(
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

__global__ void ncdf_concat_taps_kernel(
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

__global__ void ncdf_rmsnorm_kernel(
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
        const float2 f0 = ncdf_bf16x2_to_f32x2(xv.x);
        const float2 f1 = ncdf_bf16x2_to_f32x2(xv.y);
        const float2 f2 = ncdf_bf16x2_to_f32x2(xv.z);
        const float2 f3 = ncdf_bf16x2_to_f32x2(xv.w);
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
    const float inv = rsqrtf(ncdf_block_sum(ss, smem) / (float)D + eps);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 xv = x4[i];
        const uint4 wv = w4[i];
        const float2 x0 = ncdf_bf16x2_to_f32x2(xv.x);
        const float2 x1 = ncdf_bf16x2_to_f32x2(xv.y);
        const float2 x2 = ncdf_bf16x2_to_f32x2(xv.z);
        const float2 x3 = ncdf_bf16x2_to_f32x2(xv.w);
        const float2 w0 = ncdf_bf16x2_to_f32x2(wv.x);
        const float2 w1 = ncdf_bf16x2_to_f32x2(wv.y);
        const float2 w2 = ncdf_bf16x2_to_f32x2(wv.z);
        const float2 w3 = ncdf_bf16x2_to_f32x2(wv.w);
        y4[i] = make_uint4(
            ncdf_f32x2_to_bf16x2(x0.x * inv * w0.x, x0.y * inv * w0.y),
            ncdf_f32x2_to_bf16x2(x1.x * inv * w1.x, x1.y * inv * w1.y),
            ncdf_f32x2_to_bf16x2(x2.x * inv * w2.x, x2.y * inv * w2.y),
            ncdf_f32x2_to_bf16x2(x3.x * inv * w3.x, x3.y * inv * w3.y));
    }
    for (int d = (D8 << 3) + threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16(__bfloat162float(xr[d]) * inv * __bfloat162float(w[d]));
    }
}

__global__ void ncdf_add_rmsnorm_kernel(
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
        const float2 r0 = ncdf_bf16x2_to_f32x2(rv.x);
        const float2 r1 = ncdf_bf16x2_to_f32x2(rv.y);
        const float2 r2 = ncdf_bf16x2_to_f32x2(rv.z);
        const float2 r3 = ncdf_bf16x2_to_f32x2(rv.w);
        const float2 a0 = ncdf_bf16x2_to_f32x2(av.x);
        const float2 a1 = ncdf_bf16x2_to_f32x2(av.y);
        const float2 a2 = ncdf_bf16x2_to_f32x2(av.z);
        const float2 a3 = ncdf_bf16x2_to_f32x2(av.w);
        const float s0x = r0.x + a0.x, s0y = r0.y + a0.y;
        const float s1x = r1.x + a1.x, s1y = r1.y + a1.y;
        const float s2x = r2.x + a2.x, s2y = r2.y + a2.y;
        const float s3x = r3.x + a3.x, s3y = r3.y + a3.y;
        r4[i] = make_uint4(
            ncdf_f32x2_to_bf16x2(s0x, s0y),
            ncdf_f32x2_to_bf16x2(s1x, s1y),
            ncdf_f32x2_to_bf16x2(s2x, s2y),
            ncdf_f32x2_to_bf16x2(s3x, s3y));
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
    const float inv = rsqrtf(ncdf_block_sum(ss, smem) / (float)D + eps);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        const uint4 rv = r4[i];
        const uint4 wv = w4[i];
        const float2 x0 = ncdf_bf16x2_to_f32x2(rv.x);
        const float2 x1 = ncdf_bf16x2_to_f32x2(rv.y);
        const float2 x2 = ncdf_bf16x2_to_f32x2(rv.z);
        const float2 x3 = ncdf_bf16x2_to_f32x2(rv.w);
        const float2 w0 = ncdf_bf16x2_to_f32x2(wv.x);
        const float2 w1 = ncdf_bf16x2_to_f32x2(wv.y);
        const float2 w2 = ncdf_bf16x2_to_f32x2(wv.z);
        const float2 w3 = ncdf_bf16x2_to_f32x2(wv.w);
        y4[i] = make_uint4(
            ncdf_f32x2_to_bf16x2(x0.x * inv * w0.x, x0.y * inv * w0.y),
            ncdf_f32x2_to_bf16x2(x1.x * inv * w1.x, x1.y * inv * w1.y),
            ncdf_f32x2_to_bf16x2(x2.x * inv * w2.x, x2.y * inv * w2.y),
            ncdf_f32x2_to_bf16x2(x3.x * inv * w3.x, x3.y * inv * w3.y));
    }
    for (int d = (D8 << 3) + threadIdx.x; d < D; d += blockDim.x) {
        yr[d] = __float2bfloat16(__bfloat162float(rr[d]) * inv * __bfloat162float(w[d]));
    }
}

__global__ void ncdf_head_norm_rope_kernel(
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
    const float inv = rsqrtf(ncdf_block_sum(v * v, smem) / (float)HD + eps);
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

__global__ void ncdf_store_ring_kv_kernel(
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

__global__ void ncdf_grouped_dyn_conv_kernel(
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

__global__ void ncdf_block_attn_kernel(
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
        const float dot = ncdf_block_sum(qv * kv, smem) * inv_sqrt_d;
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
        const float dot = ncdf_block_sum(qv * kv, smem) * inv_sqrt_d;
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

__global__ void ncdf_swiglu_inplace_kernel(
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

__global__ void ncdf_topk_kernel(
    float* __restrict__ logits,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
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
                top_ids[(size_t)m * (size_t)K + (size_t)k] = bi;
                row[bi] = -1e30f;
            }
        }
        __syncthreads();
    }
}

__global__ void ncdf_select_path_kernel(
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

    if (threadIdx.x == 0) pred_tok = *d_anchor_tok;
    __syncthreads();

    for (int pos = 0; pos < nd; ++pos) {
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
            const float corr = ncdf_block_sum(part, smem);
            if (threadIdx.x == 0) {
                scs[k] = top_vals[(size_t)pos * (size_t)top_k + (size_t)k] + corr;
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

}

void launch_ncdf_grouped_dyn_conv(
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
    ncdf_grouped_dyn_conv_kernel<<<dim3((D + 255) / 256, T), 256, 0, stream>>>(
        x, base_k, dyn_k, out, T, D, group_size, kernel_size, half_idx);
}

void launch_ncdf_head_norm_rope(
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
    ncdf_head_norm_rope_kernel<<<dim3(T, H), HD, 0, stream>>>(
        x, w, T, H, HD, start_pos, d_start_pos, theta, eps, use_rope);
}

void launch_ncdf_block_attn(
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
    ncdf_block_attn_kernel<<<dim3(n_heads, blk), head_dim, 0, stream>>>(
        q_blk, k_blk, v_blk, k_cache, v_cache, out, d_anchor_pos,
        blk, cap, window_size, n_heads, n_kv_heads, head_dim);
}

void launch_ncdf_topk(
    float* logits,
    float* top_vals,
    int32_t* top_ids,
    int M,
    int V,
    int K,
    cudaStream_t stream) {
    ncdf_topk_kernel<<<M, 512, 0, stream>>>(logits, top_vals, top_ids, M, V, K);
}

NemoChonkDFlash2Cuda::~NemoChonkDFlash2Cuda() {
    for (auto& arr : draft_graphs) {
        for (auto& g : arr) {
            if (g) {
                (void)cudaGraphExecDestroy(g);
                g = nullptr;
            }
        }
    }
    draft_graphs.clear();
    for (void* p : allocs) {
        if (p) (void)cudaFree(p);
    }
    allocs.clear();
}

void* NemoChonkDFlash2Cuda::gpu_alloc(size_t bytes) {
    void* p = nullptr;
    NCDF_CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(bytes, 16u)));
    allocs.push_back(p);
    return p;
}

__nv_bfloat16* NemoChonkDFlash2Cuda::load_bf16(const std::string& name) {
    const auto& info = st.info(name);
    if (info.dtype != "BF16") {
        throw std::runtime_error("NemoChonkDFlash2Cuda: expected BF16 for " + name + ", got " + info.dtype);
    }
    std::vector<uint8_t> buf(info.nbytes);
    st.read_into(name, buf.data(), buf.size());
    auto* ptr = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(buf.size()));
    NCDF_CHECK_CUDA(cudaMemcpy(ptr, buf.data(), buf.size(), cudaMemcpyHostToDevice));
    return ptr;
}

void NemoChonkDFlash2Cuda::bf16_linear(
    const __nv_bfloat16* X, const __nv_bfloat16* W, __nv_bfloat16* Y, int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    NCDF_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void NemoChonkDFlash2Cuda::lm_head_f32(const __nv_bfloat16* X, float* Y, int M) {
    const int D = cfg.hidden_size;
    if (target_lm_exl3_trellis) {
        cuda_exl3::launch_exl3_gemv_from_bf16(
            reinterpret_cast<const uint16_t*>(X), target_lm_exl3_trellis, target_lm_exl3_suh, target_lm_exl3_svh,
            d_exl3_xh, Y, (uint32_t)M, (uint32_t)hot_vocab, (uint32_t)D, (uint32_t)target_lm_exl3_bits, stream,
            target_lm_exl3_n_major);
        return;
    }
    if (target_lm_fp8 && (target_lm_scale_f32 || target_lm_scale_u8)) {
        launch_nemochonk_mxfp8_linear_f32(
            X, target_lm_fp8, target_lm_scale_f32, target_lm_scale_u8,
            Y, M, hot_vocab, D, stream);
        return;
    }
    if (!target_lm_bf16) {
        throw std::runtime_error("NemoChonk DFlash2: target lm_head has no supported weight pointer");
    }
    const float alpha = 1.0f;
    const float beta = 0.0f;
    NCDF_CHECK_CUBLAS(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        hot_vocab, M, D,
        &alpha,
        target_lm_bf16, CUDA_R_16BF, D,
        X, CUDA_R_16BF, D,
        &beta,
        Y, CUDA_R_32F, hot_vocab,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

void NemoChonkDFlash2Cuda::load(
    const std::string& df2_dir,
    const __nv_bfloat16* embed_bf16,
    const __nv_bfloat16* lm_bf16,
    const uint8_t* lm_fp8,
    const float* lm_scale_f32,
    const uint8_t* lm_scale_u8,
    int vocab_size,
    int vocab_local,
    int target_dim,
    int max_seq_len,
    cublasHandle_t shared_cublas,
    cudaStream_t shared_stream,
    int max_ctx_chunk,
    int n_slots,
    const uint8_t* lm_exl3_trellis,
    const uint16_t* lm_exl3_suh,
    const uint16_t* lm_exl3_svh,
    int lm_exl3_bits,
    bool lm_exl3_n_major) {
    target_embed = embed_bf16;
    target_lm_bf16 = lm_bf16;
    target_lm_fp8 = lm_fp8;
    target_lm_scale_f32 = lm_scale_f32;
    target_lm_scale_u8 = lm_scale_u8;
    target_lm_exl3_trellis = lm_exl3_trellis;
    target_lm_exl3_suh = lm_exl3_suh;
    target_lm_exl3_svh = lm_exl3_svh;
    target_lm_exl3_bits = lm_exl3_bits;
    target_lm_exl3_n_major = lm_exl3_n_major;
    target_vocab_size = vocab_size;
    target_vocab_local = (vocab_local > 0) ? vocab_local : vocab_size;
    cublas = shared_cublas;
    stream = shared_stream;
    max_slots = std::max(1, n_slots);

    const bool has_exl3_lm = (target_lm_exl3_trellis != nullptr && target_lm_exl3_suh != nullptr &&
                              target_lm_exl3_svh != nullptr && target_lm_exl3_bits > 0);
    const bool has_fp8_lm = (target_lm_fp8 != nullptr && (target_lm_scale_f32 != nullptr || target_lm_scale_u8 != nullptr));
    if (!has_exl3_lm && !has_fp8_lm && target_lm_bf16 == nullptr) {
        throw std::runtime_error("NemoChonk DFlash2: target lm_head has no BF16, MXFP8, or EXL3 weight");
    }

    cfg = NemoChonkDFlash2Config::load_from_dir(df2_dir);
    if (cfg.hidden_size != target_dim) {
        throw std::runtime_error("NemoChonk DFlash2 hidden_size mismatch: expected " + std::to_string(target_dim) +
                                 ", got " + std::to_string(cfg.hidden_size));
    }
    if (cfg.head_dim > 256) {
        throw std::runtime_error("NemoChonk DFlash2 unsupported head_dim > 256: " + std::to_string(cfg.head_dim));
    }
    if (cfg.selector_rank > 1024) {
        throw std::runtime_error("NemoChonk DFlash2 unsupported selector_rank > 1024: " + std::to_string(cfg.selector_rank));
    }
    int req_hot = 65536;
    if (const char* ev = std::getenv("WARPGRID_DF2_HOT_VOCAB"); ev) {
        req_hot = std::atoi(ev);
    }
    hot_vocab = nemochonk_dflash2_tp_hot_vocab_size(vocab_size, vocab_local, req_hot);
    if (has_exl3_lm) {
        if (target_lm_exl3_n_major && hot_vocab >= 16) {
            hot_vocab = (hot_vocab / 16) * 16;
        } else {
            hot_vocab = target_vocab_local;
        }
    }

    st.open(df2_dir);
    const int n_taps = (int)cfg.target_layer_ids.size();
    const int D = cfg.hidden_size;
    const int q_dim = cfg.num_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int dyn_dim = cfg.dyn_conv_dim();

    df2_fc = load_bf16("fc.weight");
    df2_hidden_norm = load_bf16("hidden_norm.weight");
    df2_final_norm = load_bf16("norm.weight");
    df2_sel_hproj = load_bf16("candidate_selector.hidden_projection.weight");
    df2_sel_pred_cb = load_bf16("candidate_selector.predecessor_codebook");
    df2_sel_succ_cb = load_bf16("candidate_selector.successor_codebook");

    layers.resize((size_t)cfg.num_layers);
    for (int l = 0; l < cfg.num_layers; ++l) {
        auto& lw = layers[(size_t)l];
        const std::string p = "layers." + std::to_string(l) + ".";
        lw.input_ln = load_bf16(p + "input_layernorm.weight");
        lw.post_ln = load_bf16(p + "post_attention_layernorm.weight");
        lw.q_norm = load_bf16(p + "self_attn.q_norm.weight");
        lw.k_norm = load_bf16(p + "self_attn.k_norm.weight");
        lw.attn_conv_base = load_bf16(p + "attention_conv.base_kernel");
        lw.attn_conv_proj = load_bf16(p + "attention_conv.kernel_projection.weight");
        lw.mlp_conv_base = load_bf16(p + "mlp_conv.base_kernel");
        lw.mlp_conv_proj = load_bf16(p + "mlp_conv.kernel_projection.weight");
        lw.q_proj = load_bf16(p + "self_attn.q_proj.weight");
        lw.k_proj = load_bf16(p + "self_attn.k_proj.weight");
        lw.v_proj = load_bf16(p + "self_attn.v_proj.weight");
        lw.o_proj = load_bf16(p + "self_attn.o_proj.weight");
        lw.gate_proj = load_bf16(p + "mlp.gate_proj.weight");
        lw.up_proj = load_bf16(p + "mlp.up_proj.weight");
        lw.down_proj = load_bf16(p + "mlp.down_proj.weight");
    }

    layer_kv_cap.resize((size_t)cfg.num_layers);
    k_cache.resize((size_t)cfg.num_layers);
    v_cache.resize((size_t)cfg.num_layers);
    max_kv_cap = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const bool is_swa = cfg.layer_window(l) > 0;
        const int cap = nemochonk_dflash2_kv_cap(is_swa, cfg.sliding_window, max_seq_len);
        layer_kv_cap[(size_t)l] = cap;
        max_kv_cap = std::max(max_kv_cap, cap);
        const size_t bytes = sizeof(__nv_bfloat16) * (size_t)max_slots * (size_t)cap * (size_t)kv_dim;
        k_cache[(size_t)l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
        v_cache[(size_t)l] = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(bytes));
        NCDF_CHECK_CUDA(cudaMemsetAsync(k_cache[(size_t)l], 0, bytes, stream));
        NCDF_CHECK_CUDA(cudaMemsetAsync(v_cache[(size_t)l], 0, bytes, stream));
    }

    max_ctx_cap = std::max(64, std::min(max_ctx_chunk, 256));
    d_ctx_cat = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)n_taps * (size_t)D));
    d_ctx_fc = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)D));
    d_ctx_norm = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)D));
    d_ctx_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)kv_dim));
    d_ctx_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)max_ctx_cap * (size_t)kv_dim));

    const int blk = cfg.block_size;
    d_df2_tokens = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)blk));
    d_res = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)D));
    d_x = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)D));
    d_xc = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)D));
    d_dyn = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)dyn_dim));
    d_q = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)q_dim));
    d_k = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)kv_dim));
    d_v = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)kv_dim));
    d_attn_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)q_dim));
    d_proj_out = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)D));
    d_mlp_g = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)cfg.intermediate_size));
    d_mlp_u = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)cfg.intermediate_size));
    d_h_sel = reinterpret_cast<__nv_bfloat16*>(gpu_alloc(sizeof(__nv_bfloat16) * (size_t)blk * (size_t)cfg.selector_rank));
    d_logits_f32 = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)blk * (size_t)hot_vocab));
    if (has_exl3_lm) {
        d_exl3_xh = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)blk * (size_t)D));
    }
    d_top_v = reinterpret_cast<float*>(gpu_alloc(sizeof(float) * (size_t)blk * (size_t)cfg.selector_top_k));
    d_top_i = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)blk * (size_t)cfg.selector_top_k));
    d_anchor_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_slots));
    d_anchor_pos = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_slots));
    d_draft_tok = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t) * (size_t)max_slots * (size_t)blk));
    d_q_out = reinterpret_cast<DraftTokenDist*>(gpu_alloc(sizeof(DraftTokenDist) * (size_t)max_slots * (size_t)blk));

    draft_graphs.assign((size_t)max_slots, {});
    if (const char* ev = std::getenv("WARPGRID_DISABLE_CUDA_GRAPH"); ev && std::atoi(ev) != 0) {
        use_cuda_graph = false;
    }

    swa_window = nemochonk_dflash2_server_swa_window(cfg);
    NCDF_CHECK_CUDA(cudaStreamSynchronize(stream));
    loaded = true;
    fprintf(stderr,
            "[warpgrid] NemoChonk DFlash2 CUDA loaded (%d layers, D=%d, I=%d, H=%d/%d, block=%d, mask=%d, conv_k=%d, top_k=%d, hot_vocab=%d, swa_srv=%d)\n",
            cfg.num_layers, cfg.hidden_size, cfg.intermediate_size, cfg.num_heads, cfg.num_kv_heads,
            cfg.block_size, cfg.mask_token_id, cfg.conv_kernel_size, cfg.selector_top_k, hot_vocab, swa_window);
}

void NemoChonkDFlash2Cuda::reset_slot(int slot_id) {
    if (!loaded || slot_id < 0 || slot_id >= max_slots) return;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    for (int l = 0; l < cfg.num_layers; ++l) {
        const int cap = layer_kv_cap[(size_t)l];
        const size_t bytes = sizeof(__nv_bfloat16) * (size_t)cap * (size_t)kv_dim;
        NCDF_CHECK_CUDA(cudaMemsetAsync(k_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim, 0, bytes, stream));
        NCDF_CHECK_CUDA(cudaMemsetAsync(v_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim, 0, bytes, stream));
    }
}

void NemoChonkDFlash2Cuda::store_context_kv(
    const __nv_bfloat16* aux_taps, int aux_stride, int T, int start_pos, int slot_id) {
    if (!loaded || T <= 0 || slot_id < 0 || slot_id >= max_slots) return;
    const int n_taps = (int)cfg.target_layer_ids.size();
    const int D = cfg.hidden_size;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int chunk_cap = std::max(1, max_ctx_cap);
    for (int off = 0; off < T; off += chunk_cap) {
        const int cur_T = std::min(T - off, chunk_cap);
        const __nv_bfloat16* cur_taps = aux_taps + (size_t)off * (size_t)D;
        const int cur_start = start_pos + off;
        ncdf_concat_taps_kernel<<<dim3((n_taps * D + 255) / 256, cur_T), 256, 0, stream>>>(
            cur_taps, aux_stride, d_ctx_cat, cur_T, D, n_taps);
        bf16_linear(d_ctx_cat, df2_fc, d_ctx_fc, cur_T, D, n_taps * D);
        ncdf_rmsnorm_kernel<<<cur_T, 256, 0, stream>>>(
            d_ctx_fc, df2_hidden_norm, d_ctx_norm, D, cfg.rms_norm_eps);

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers[(size_t)l];
            const int cap = layer_kv_cap[(size_t)l];
            const int use_rope = cfg.layer_uses_rope(l) ? 1 : 0;
            bf16_linear(d_ctx_norm, lw.k_proj, d_ctx_k, cur_T, kv_dim, D);
            bf16_linear(d_ctx_norm, lw.v_proj, d_ctx_v, cur_T, kv_dim, D);
            launch_ncdf_head_norm_rope(
                d_ctx_k, lw.k_norm, cur_T, cfg.num_kv_heads, cfg.head_dim, cur_start, nullptr,
                cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);
            __nv_bfloat16* kc = k_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            __nv_bfloat16* vc = v_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            const int n = cur_T * kv_dim;
            ncdf_store_ring_kv_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
                d_ctx_k, d_ctx_v, kc, vc, cur_T, cur_start, cap, kv_dim);
        }
    }
}

int NemoChonkDFlash2Cuda::draft_tokens(
    int32_t anchor_tok, int anchor_pos, int num_draft, int32_t* h_out_drafts, int slot_id,
    const DFlash2SelectParams* sel_params, DraftTokenDist* h_out_q) {
    (void)sel_params;
    if (!loaded || !h_out_drafts || num_draft <= 0 || slot_id < 0 || slot_id >= max_slots) return 0;
    const int B = std::min(num_draft + 1, cfg.block_size);
    const int nd = B - 1;
    if (nd <= 0) return 0;

    const int D = cfg.hidden_size;
    const int q_dim = cfg.num_heads * cfg.head_dim;
    const int kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const int dyn_dim = cfg.dyn_conv_dim();
    const int K_conv = cfg.conv_kernel_size;

    int32_t* d_at = d_anchor_tok + slot_id;
    int32_t* d_ap = d_anchor_pos + slot_id;
    int32_t* d_dt = d_draft_tok + (size_t)slot_id * (size_t)cfg.block_size;
    DraftTokenDist* d_qo = d_q_out + (size_t)slot_id * (size_t)cfg.block_size;

    NCDF_CHECK_CUDA(cudaMemcpyAsync(d_at, &anchor_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    NCDF_CHECK_CUDA(cudaMemcpyAsync(d_ap, &anchor_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    auto run_draft_gpu = [&]() {
        ncdf_fill_block_tokens_kernel<<<1, 32, 0, stream>>>(
            d_at, cfg.mask_token_id, d_df2_tokens, B);
        ncdf_embed_lookup_kernel<<<B, 256, 0, stream>>>(
            d_df2_tokens, target_embed, d_res, B, D, target_vocab_size);

        for (int l = 0; l < cfg.num_layers; ++l) {
            const auto& lw = layers[(size_t)l];
            const int cap = layer_kv_cap[(size_t)l];
            const int win = cfg.layer_window(l);
            const int use_rope = cfg.layer_uses_rope(l) ? 1 : 0;

            if (l == 0) {
                ncdf_rmsnorm_kernel<<<B, 256, 0, stream>>>(
                    d_res, lw.input_ln, d_x, D, cfg.rms_norm_eps);
            }
            bf16_linear(d_x, lw.attn_conv_proj, d_dyn, B, dyn_dim, D);
            launch_ncdf_grouped_dyn_conv(
                d_x, lw.attn_conv_base, d_dyn, d_xc, B, D, cfg.conv_group_size, K_conv, 0, stream);

            bf16_linear(d_xc, lw.q_proj, d_q, B, q_dim, D);
            bf16_linear(d_xc, lw.k_proj, d_k, B, kv_dim, D);
            bf16_linear(d_xc, lw.v_proj, d_v, B, kv_dim, D);

            launch_ncdf_head_norm_rope(
                d_q, lw.q_norm, B, cfg.num_heads, cfg.head_dim, 0, d_ap, cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);
            launch_ncdf_head_norm_rope(
                d_k, lw.k_norm, B, cfg.num_kv_heads, cfg.head_dim, 0, d_ap, cfg.rope_theta, cfg.rms_norm_eps, use_rope, stream);

            const __nv_bfloat16* kc = k_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            const __nv_bfloat16* vc = v_cache[(size_t)l] + (size_t)slot_id * (size_t)cap * (size_t)kv_dim;
            launch_ncdf_block_attn(
                d_q, d_k, d_v, kc, vc, d_attn_out, d_ap, B, cap, win,
                cfg.num_heads, cfg.num_kv_heads, cfg.head_dim, stream);

            bf16_linear(d_attn_out, lw.o_proj, d_proj_out, B, D, q_dim);
            launch_ncdf_grouped_dyn_conv(
                d_proj_out, lw.attn_conv_base + (size_t)K_conv * (size_t)D, d_dyn, d_xc,
                B, D, cfg.conv_group_size, K_conv, 1, stream);

            ncdf_add_rmsnorm_kernel<<<B, 256, 0, stream>>>(
                d_res, d_xc, lw.post_ln, d_x, D, cfg.rms_norm_eps);

            bf16_linear(d_x, lw.mlp_conv_proj, d_dyn, B, dyn_dim, D);
            launch_ncdf_grouped_dyn_conv(
                d_x, lw.mlp_conv_base, d_dyn, d_xc, B, D, cfg.conv_group_size, K_conv, 0, stream);

            bf16_linear(d_xc, lw.gate_proj, d_mlp_g, B, cfg.intermediate_size, D);
            bf16_linear(d_xc, lw.up_proj, d_mlp_u, B, cfg.intermediate_size, D);
            const int n_sw = B * cfg.intermediate_size;
            ncdf_swiglu_inplace_kernel<<<(n_sw + 255) / 256, 256, 0, stream>>>(
                d_mlp_g, d_mlp_u, n_sw);
            bf16_linear(d_mlp_g, lw.down_proj, d_proj_out, B, D, cfg.intermediate_size);

            launch_ncdf_grouped_dyn_conv(
                d_proj_out, lw.mlp_conv_base + (size_t)K_conv * (size_t)D, d_dyn, d_xc,
                B, D, cfg.conv_group_size, K_conv, 1, stream);

            if (l + 1 < cfg.num_layers) {
                ncdf_add_rmsnorm_kernel<<<B, 256, 0, stream>>>(
                    d_res, d_xc, layers[(size_t)(l + 1)].input_ln, d_x, D, cfg.rms_norm_eps);
            } else {
                ncdf_add_rmsnorm_kernel<<<nd, 256, 0, stream>>>(
                    d_res + D, d_xc + D, df2_final_norm, d_x, D, cfg.rms_norm_eps);
            }
        }

        lm_head_f32(d_x, d_logits_f32, nd);
        launch_ncdf_topk(d_logits_f32, d_top_v, d_top_i, nd, hot_vocab, cfg.selector_top_k, stream);

        bf16_linear(d_x, df2_sel_hproj, d_h_sel, nd, cfg.selector_rank, D);
        ncdf_select_path_kernel<<<1, 256, 0, stream>>>(
            d_at, d_top_v, d_top_i, d_h_sel, df2_sel_pred_cb, df2_sel_succ_cb,
            d_dt, d_qo, nd, cfg.selector_rank, cfg.selector_top_k);
    };

    if (use_cuda_graph && B >= 2 && B <= 16) {
        if (!draft_graphs[(size_t)slot_id][B]) {
            cudaGraph_t graph = nullptr;
            NCDF_CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            run_draft_gpu();
            NCDF_CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            NCDF_CHECK_CUDA(cudaGraphInstantiate(&draft_graphs[(size_t)slot_id][B], graph, nullptr, nullptr, 0));
            NCDF_CHECK_CUDA(cudaGraphDestroy(graph));
        }
        NCDF_CHECK_CUDA(cudaGraphLaunch(draft_graphs[(size_t)slot_id][B], stream));
    } else {
        run_draft_gpu();
    }

    NCDF_CHECK_CUDA(cudaMemcpyAsync(h_out_drafts, d_dt, sizeof(int32_t) * (size_t)nd, cudaMemcpyDeviceToHost, stream));
    if (h_out_q) {
        NCDF_CHECK_CUDA(cudaMemcpyAsync(h_out_q, d_qo, sizeof(DraftTokenDist) * (size_t)nd, cudaMemcpyDeviceToHost, stream));
    }
    NCDF_CHECK_CUDA(cudaStreamSynchronize(stream));
    return nd;
}

}
