#include "models/ergo/cuda/kernels.cuh"
#include <cuda_fp8.h>
#include <cmath>
#include <cfloat>
#include <cstdlib>
#include <mutex>
#include <type_traits>

namespace ink {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    int nwarps = (blockDim.x + 31) >> 5;
    float out = (threadIdx.x < nwarps) ? smem[lane] : 0.0f;
    if (wid == 0) out = warp_sum(out);
    __shared__ float total;
    if (threadIdx.x == 0) total = out;
    __syncthreads();
    return total;
}

__device__ __forceinline__ float q_code_f32(uint32_t q) {
    return __uint_as_float(0x4B000000u | q) - 8388608.0f;
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __forceinline__ float e2m1_nib(uint32_t n) {
    uint32_t sign = (n & 8u) << 28;
    uint32_t mag3 = n & 7u;
    uint32_t e = mag3 >> 1;
    uint32_t m = mag3 & 1u;
    uint32_t bits = (e == 0u) ? (m ? 0x3F000000u : 0u)
                              : (((e + 126u) << 23) | (m << 22));
    return __uint_as_float(sign | bits);
}
#endif

__device__ __forceinline__ float2 e2m1x2_f32(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2;
    asm("{\n\t"
        ".reg .b8 b;\n\t"
        "cvt.u8.u32 b, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n\t"
        "}"
        : "=r"(h2) : "r"(byte_val));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(e2m1_nib(byte_val & 0xFu), e2m1_nib((byte_val >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float ue8m0_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    return __uint_as_float(uint32_t(e) << 23);
}

__device__ __forceinline__ float e4m3_f32(uint8_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(b, __NV_E4M3);
    return __half2float(__half(h));
}

__device__ __forceinline__ float2 e4m3x2_f32(uint16_t raw2) {
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(raw2, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__global__ void embed_lookup_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ tokens,
    __nv_bfloat16* __restrict__ out,
    int T, int D)
{
    int t = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    int32_t tok = tokens[t];
    out[(int64_t)t * D + d] = embed[(int64_t)tok * D + d];
}

__global__ void rmsnorm_f32w_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D, float eps)
{
    int t = blockIdx.x;
    const __nv_bfloat16* xr = x + (int64_t)t * D;
    __nv_bfloat16* yr = out + (int64_t)t * D;
    float ss = 0.0f;
    if ((D & 3) == 0) {
        int n4 = D >> 2;
        const uint2* x4 = reinterpret_cast<const uint2*>(xr);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            uint2 v = x4[i];
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
        }
        float inv = rsqrtf(block_sum(ss) / (float)D + eps);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        uint2* y4 = reinterpret_cast<uint2*>(yr);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            uint2 v = x4[i];
            float4 ww = __ldg(&w4[i]);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * inv * ww.x, f0.y * inv * ww.y);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * inv * ww.z, f1.y * inv * ww.w);
            uint2 outv;
            outv.x = *reinterpret_cast<const uint32_t*>(&b0);
            outv.y = *reinterpret_cast<const uint32_t*>(&b1);
            y4[i] = outv;
        }
        return;
    }
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]);
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(xr[d]) * inv * w[d];
        yr[d] = __float2bfloat16(v);
    }
}

__global__ void post_norm_res_add_next_norm_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ proj_out,
    const float* __restrict__ post_norm_w,
    const float* __restrict__ res_scale,
    const float* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    int D, float eps)
{
    int t = blockIdx.x;
    __nv_bfloat16* hr = hidden + (int64_t)t * D;
    const __nv_bfloat16* pr = proj_out + (int64_t)t * D;
    __nv_bfloat16* nr = next_norm_out + (int64_t)t * D;

    float ss1 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(pr[d]);
        ss1 = fmaf(v, v, ss1);
    }
    float inv1 = rsqrtf(block_sum(ss1) / (float)D + eps);

    float ss2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float sub = __bfloat162float(__float2bfloat16(__bfloat162float(pr[d]) * inv1 * __ldg(&post_norm_w[d])));
        float g = 1.0f / (1.0f + __expf(-__ldg(&res_scale[d])));
        float r_keep = sqrtf(fmaxf(0.0f, (1.0f - g) * (1.0f + g)));
        float h_new = __bfloat162float(hr[d]) * r_keep + sub * g;
        __nv_bfloat16 h_bf = __float2bfloat16(h_new);
        hr[d] = h_bf;
        float hf = __bfloat162float(h_bf);
        ss2 = fmaf(hf, hf, ss2);
    }
    float inv2 = rsqrtf(block_sum(ss2) / (float)D + eps);

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(hr[d]) * inv2 * __ldg(&next_norm_w[d]);
        nr[d] = __float2bfloat16(v);
    }
}

__global__ void residual_scale_add_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ residual_scale,
    const __nv_bfloat16* __restrict__ sub_out,
    __nv_bfloat16* __restrict__ out,
    int T, int D)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    float g = 1.0f / (1.0f + expf(-residual_scale[d]));
    float r_keep = sqrtf(fmaxf(0.0f, (1.0f - g) * (1.0f + g)));
    float r = __bfloat162float(residual[idx]) * r_keep + __bfloat162float(sub_out[idx]) * g;
    out[idx] = __float2bfloat16(r);
}

__global__ void qk_norm_rope_kernel(
    __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    int start_pos, int n_heads, int n_kv_heads, int head_dim,
    bool apply_rope, float rope_theta, float eps)
{
    int t = blockIdx.y;
    int h = blockIdx.x;
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    bool is_q = (h < n_heads);
    const float* nw = is_q ? q_norm_w : k_norm_w;
    __nv_bfloat16* vec = qkv + (int64_t)t * qkv_stride + (int64_t)h * head_dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(vec[i]);
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss) / (float)head_dim + eps);

    int half = head_dim >> 1;
    int pos = start_pos + t;
    if (apply_rope) {
        for (int i = threadIdx.x; i < half; i += blockDim.x) {
            int j0 = i << 1;
            int j1 = j0 + 1;
            float x0 = __bfloat162float(vec[j0]) * inv * nw[j0];
            float x1 = __bfloat162float(vec[j1]) * inv * nw[j1];
            float freq = powf(rope_theta, -2.0f * (float)i / (float)head_dim);
            float ang = (float)pos * freq;
            float c, s;
            __sincosf(ang, &s, &c);
            vec[j0] = __float2bfloat16(x0 * c - x1 * s);
            vec[j1] = __float2bfloat16(x0 * s + x1 * c);
        }
    } else {
        for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
            float v = __bfloat162float(vec[i]) * inv * nw[i];
            vec[i] = __float2bfloat16(v);
        }
    }
}

__global__ void kv_write_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim)
{
    int kv_dim = n_kv_heads * head_dim;
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    int t = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= kv_dim) return;
    int pos = start_pos + t;
    int slot = pos % kv_capacity;
    const __nv_bfloat16* row = qkv + (int64_t)t * qkv_stride;
    k_cache[(int64_t)slot * kv_dim + idx] = row[n_heads * head_dim + idx];
    v_cache[(int64_t)slot * kv_dim + idx] = row[(n_heads + n_kv_heads) * head_dim + idx];
}

__global__ void kv_write_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    int T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim)
{
    int kv_dim = n_kv_heads * head_dim;
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    int t = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= kv_dim) return;
    int pos = start_pos + t;
    int slot = pos % kv_capacity;
    const __nv_bfloat16* row = qkv + (int64_t)t * qkv_stride;
    float kf = __bfloat162float(row[n_heads * head_dim + idx]);
    float vf = __bfloat162float(row[(n_heads + n_kv_heads) * head_dim + idx]);
    k_cache_fp8[(int64_t)slot * kv_dim + idx] = __nv_cvt_float_to_fp8(kf, __NV_SATFINITE, __NV_E4M3);
    v_cache_fp8[(int64_t)slot * kv_dim + idx] = __nv_cvt_float_to_fp8(vf, __NV_SATFINITE, __NV_E4M3);
}

template <bool IsFp8>
__global__ void gqa_attn_prefill_tiled_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    __nv_bfloat16* __restrict__ attn_out,
    int cur_T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int window_size, float attn_scale)
{
    constexpr int kBQ = 4;
    constexpr int kBK = 32;
    const int gqa = n_heads / n_kv_heads;
    const int kv_h = blockIdx.x;
    const int t_base = blockIdx.y * kBQ;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = kv_h * gqa + warp_id;
    const int qkv_stride = (n_heads + 2 * n_kv_heads) * 128;
    const int kv_dim = n_kv_heads * 128;
    const int d0 = lane << 2;

    __shared__ float sh_k[kBK][128];
    __shared__ float sh_v[kBK][128];

    float q0[kBQ], q1[kBQ], q2[kBQ], q3[kBQ];
    float a0[kBQ], a1[kBQ], a2[kBQ], a3[kBQ];
    float max_s[kBQ], sum_e[kBQ];
    int pos_b[kBQ], k_start_b[kBQ];

    #pragma unroll
    for (int b = 0; b < kBQ; ++b) {
        int t = t_base + b;
        max_s[b] = -FLT_MAX;
        sum_e[b] = 0.0f;
        a0[b] = a1[b] = a2[b] = a3[b] = 0.0f;
        if (t < cur_T) {
            const __nv_bfloat16* qp = qkv + (int64_t)t * qkv_stride + (int64_t)h * 128 + d0;
            uint2 qv = *reinterpret_cast<const uint2*>(qp);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));
            q0[b] = f0.x; q1[b] = f0.y; q2[b] = f1.x; q3[b] = f1.y;
            int p = start_pos + t;
            pos_b[b] = p;
            k_start_b[b] = (window_size > 0 && p + 1 > window_size) ? (p + 1 - window_size) : 0;
        } else {
            q0[b] = q1[b] = q2[b] = q3[b] = 0.0f;
            pos_b[b] = -1;
            k_start_b[b] = 0;
        }
    }

    int last_valid = (t_base + kBQ - 1 < cur_T) ? (t_base + kBQ - 1) : (cur_T - 1);
    int tile_k_start = k_start_b[0];
    int tile_k_end = start_pos + last_valid + 1;
    const int nthreads = blockDim.x;

    for (int k_base = tile_k_start; k_base < tile_k_end; k_base += kBK) {
        int tile_len = tile_k_end - k_base;
        if (tile_len > kBK) tile_len = kBK;
        int total_vec = tile_len * 32;
        for (int idx = threadIdx.x; idx < total_vec; idx += nthreads) {
            int ki = idx >> 5;
            int li = idx & 31;
            int p = k_base + ki;
            int slot = p % kv_capacity;
            int ld0 = li << 2;
            if constexpr (IsFp8) {
                const uint8_t* kc = static_cast<const uint8_t*>(k_cache_v);
                const uint8_t* vc = static_cast<const uint8_t*>(v_cache_v);
                uint32_t kw = __ldg(reinterpret_cast<const uint32_t*>(
                    kc + (int64_t)slot * kv_dim + (int64_t)kv_h * 128 + ld0));
                uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(
                    vc + (int64_t)slot * kv_dim + (int64_t)kv_h * 128 + ld0));
                float2 k01 = e4m3x2_f32((uint16_t)(kw & 0xFFFFu));
                float2 k23 = e4m3x2_f32((uint16_t)(kw >> 16));
                float2 v01 = e4m3x2_f32((uint16_t)(vw & 0xFFFFu));
                float2 v23 = e4m3x2_f32((uint16_t)(vw >> 16));
                *reinterpret_cast<float4*>(&sh_k[ki][ld0]) = make_float4(k01.x, k01.y, k23.x, k23.y);
                *reinterpret_cast<float4*>(&sh_v[ki][ld0]) = make_float4(v01.x, v01.y, v23.x, v23.y);
            } else {
                const __nv_bfloat16* kc = static_cast<const __nv_bfloat16*>(k_cache_v);
                const __nv_bfloat16* vc = static_cast<const __nv_bfloat16*>(v_cache_v);
                uint2 kw = __ldg(reinterpret_cast<const uint2*>(
                    kc + (int64_t)slot * kv_dim + (int64_t)kv_h * 128 + ld0));
                uint2 vw = __ldg(reinterpret_cast<const uint2*>(
                    vc + (int64_t)slot * kv_dim + (int64_t)kv_h * 128 + ld0));
                float2 k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw.x));
                float2 k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw.y));
                float2 v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.x));
                float2 v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.y));
                *reinterpret_cast<float4*>(&sh_k[ki][ld0]) = make_float4(k01.x, k01.y, k23.x, k23.y);
                *reinterpret_cast<float4*>(&sh_v[ki][ld0]) = make_float4(v01.x, v01.y, v23.x, v23.y);
            }
        }
        __syncthreads();

        for (int ki = 0; ki < tile_len; ++ki) {
            int p = k_base + ki;
            float4 kv = *reinterpret_cast<const float4*>(&sh_k[ki][d0]);
            float4 vv = *reinterpret_cast<const float4*>(&sh_v[ki][d0]);
            #pragma unroll
            for (int b = 0; b < kBQ; ++b) {
                if (p >= k_start_b[b] && p <= pos_b[b]) {
                    float dot = fmaf(q0[b], kv.x, fmaf(q1[b], kv.y, fmaf(q2[b], kv.z, q3[b] * kv.w)));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    }
                    float score = dot * attn_scale;
                    float new_max = fmaxf(max_s[b], score);
                    float rescale = (sum_e[b] > 0.0f) ? __expf(max_s[b] - new_max) : 0.0f;
                    float w = __expf(score - new_max);
                    sum_e[b] = sum_e[b] * rescale + w;
                    a0[b] = fmaf(a0[b], rescale, w * vv.x);
                    a1[b] = fmaf(a1[b], rescale, w * vv.y);
                    a2[b] = fmaf(a2[b], rescale, w * vv.z);
                    a3[b] = fmaf(a3[b], rescale, w * vv.w);
                    max_s[b] = new_max;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int b = 0; b < kBQ; ++b) {
        int t = t_base + b;
        if (t < cur_T) {
            float inv = (sum_e[b] > 0.0f) ? (1.0f / sum_e[b]) : 0.0f;
            __nv_bfloat16* out = attn_out + (int64_t)t * (n_heads * 128) + (int64_t)h * 128 + d0;
            out[0] = __float2bfloat16(a0[b] * inv);
            out[1] = __float2bfloat16(a1[b] * inv);
            out[2] = __float2bfloat16(a2[b] * inv);
            out[3] = __float2bfloat16(a3[b] * inv);
        }
    }
}

template <bool IsFp8>
__global__ void gqa_attn_decode_splitk_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    float* __restrict__ split_buf,
    int pos, int kv_capacity,
    int n_heads, int n_kv_heads,
    int window_size, float attn_scale, int num_splits)
{
    constexpr int kWarps = 8;
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int kv_h = h / (n_heads / n_kv_heads);
    const int kv_dim = n_kv_heads * 128;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = lane << 2;

    int k_start = (window_size > 0 && pos + 1 > window_size) ? (pos + 1 - window_size) : 0;
    int k_end = pos + 1;
    int total_k = k_end - k_start;
    int chunk = (total_k + num_splits - 1) / num_splits;
    int s_start = k_start + sp * chunk;
    int s_end = s_start + chunk;
    if (s_end > k_end) s_end = k_end;

    const __nv_bfloat16* q = qkv + (int64_t)h * 128 + d0;
    uint2 qv = *reinterpret_cast<const uint2*>(q);
    float2 qf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.x));
    float2 qf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&qv.y));

    float max_score = -FLT_MAX;
    float sum_exp = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int p = s_start + warp_id; p < s_end; p += kWarps) {
        int slot = p % kv_capacity;
        float2 k01, k23, v01, v23;
        if constexpr (IsFp8) {
            const uint8_t* kc = static_cast<const uint8_t*>(k_cache_v);
            const uint8_t* vc = static_cast<const uint8_t*>(v_cache_v);
            uint32_t kw = __ldg(reinterpret_cast<const uint32_t*>(
                kc + (int64_t)slot * kv_dim + (int64_t)kv_h * 128 + d0));
            uint32_t vw = __ldg(reinterpret_cast<const uint32_t*>(
                vc + (int64_t)slot * kv_dim + (int64_t)kv_h * 128 + d0));
            k01 = e4m3x2_f32((uint16_t)(kw & 0xFFFFu));
            k23 = e4m3x2_f32((uint16_t)(kw >> 16));
            v01 = e4m3x2_f32((uint16_t)(vw & 0xFFFFu));
            v23 = e4m3x2_f32((uint16_t)(vw >> 16));
        } else {
            const __nv_bfloat16* kc = static_cast<const __nv_bfloat16*>(k_cache_v);
            const __nv_bfloat16* vc = static_cast<const __nv_bfloat16*>(v_cache_v);
            uint2 kw = __ldg(reinterpret_cast<const uint2*>(
                kc + (int64_t)slot * kv_dim + (int64_t)kv_h * 128 + d0));
            uint2 vw = __ldg(reinterpret_cast<const uint2*>(
                vc + (int64_t)slot * kv_dim + (int64_t)kv_h * 128 + d0));
            k01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw.x));
            k23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&kw.y));
            v01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.x));
            v23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&vw.y));
        }
        float dot = fmaf(qf0.x, k01.x, fmaf(qf0.y, k01.y, fmaf(qf1.x, k23.x, qf1.y * k23.y)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float score = dot * attn_scale;
        float new_max = fmaxf(max_score, score);
        float rescale = (sum_exp > 0.0f) ? __expf(max_score - new_max) : 0.0f;
        float w = __expf(score - new_max);
        sum_exp = sum_exp * rescale + w;
        acc0 = fmaf(acc0, rescale, w * v01.x);
        acc1 = fmaf(acc1, rescale, w * v01.y);
        acc2 = fmaf(acc2, rescale, w * v23.x);
        acc3 = fmaf(acc3, rescale, w * v23.y);
        max_score = new_max;
    }

    __shared__ float sh_max[kWarps];
    __shared__ float sh_sum[kWarps];
    __shared__ float sh_acc[kWarps * 128];
    if (lane == 0) {
        sh_max[warp_id] = max_score;
        sh_sum[warp_id] = sum_exp;
    }
    sh_acc[warp_id * 128 + d0] = acc0;
    sh_acc[warp_id * 128 + d0 + 1] = acc1;
    sh_acc[warp_id * 128 + d0 + 2] = acc2;
    sh_acc[warp_id * 128 + d0 + 3] = acc3;
    __syncthreads();

    if (warp_id == 0) {
        float g_max = -FLT_MAX;
        for (int w = 0; w < kWarps; ++w) {
            if (sh_sum[w] > 0.0f) g_max = fmaxf(g_max, sh_max[w]);
        }
        float g_sum = 0.0f;
        float w_scale[kWarps];
        for (int w = 0; w < kWarps; ++w) {
            if (sh_sum[w] > 0.0f) {
                w_scale[w] = __expf(sh_max[w] - g_max);
                g_sum += sh_sum[w] * w_scale[w];
            } else {
                w_scale[w] = 0.0f;
            }
        }
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int w = 0; w < kWarps; ++w) {
            float ws = w_scale[w];
            o0 = fmaf(sh_acc[w * 128 + d0], ws, o0);
            o1 = fmaf(sh_acc[w * 128 + d0 + 1], ws, o1);
            o2 = fmaf(sh_acc[w * 128 + d0 + 2], ws, o2);
            o3 = fmaf(sh_acc[w * 128 + d0 + 3], ws, o3);
        }
        float* dst = split_buf + ((size_t)h * num_splits + sp) * 130;
        if (lane == 0) {
            dst[0] = g_max;
            dst[1] = g_sum;
        }
        dst[2 + d0] = o0;
        dst[2 + d0 + 1] = o1;
        dst[2 + d0 + 2] = o2;
        dst[2 + d0 + 3] = o3;
    }
}

__global__ void gqa_attn_decode_reduce_kernel(
    const float* __restrict__ split_buf,
    __nv_bfloat16* __restrict__ attn_out,
    int num_splits)
{
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const int d0 = lane << 2;
    const float* base = split_buf + (size_t)h * num_splits * 130;

    float g_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        if (base[s * 130 + 1] > 0.0f) g_max = fmaxf(g_max, base[s * 130 + 0]);
    }
    float g_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ss = base[s * 130 + 1];
        if (ss > 0.0f) {
            float ws = __expf(base[s * 130 + 0] - g_max);
            g_sum += ss * ws;
            o0 = fmaf(base[s * 130 + 2 + d0], ws, o0);
            o1 = fmaf(base[s * 130 + 2 + d0 + 1], ws, o1);
            o2 = fmaf(base[s * 130 + 2 + d0 + 2], ws, o2);
            o3 = fmaf(base[s * 130 + 2 + d0 + 3], ws, o3);
        }
    }
    float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
    __nv_bfloat16* out = attn_out + (int64_t)h * 128 + d0;
    out[0] = __float2bfloat16(o0 * inv);
    out[1] = __float2bfloat16(o1 * inv);
    out[2] = __float2bfloat16(o2 * inv);
    out[3] = __float2bfloat16(o3 * inv);
}

__global__ void gqa_attn_fp8_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    __nv_bfloat16* __restrict__ attn_out,
    int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim,
    int window_size, float attn_scale)
{
    constexpr int kWarps = 16;
    int t = blockIdx.y;
    int h = blockIdx.x;
    int kv_h = h / (n_heads / n_kv_heads);
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int pos = start_pos + t;
    int k_start = (window_size > 0 && pos + 1 > window_size) ? (pos + 1 - window_size) : 0;
    int k_end = pos + 1;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const __nv_bfloat16* q = qkv + (int64_t)t * qkv_stride + (int64_t)h * head_dim;
    __nv_bfloat16* out = attn_out + (int64_t)t * (n_heads * head_dim) + (int64_t)h * head_dim;

    float max_score = -FLT_MAX;
    float sum_exp = 0.0f;
    float q_reg[8];
    float acc[8];

    if (head_dim == 128) {
        int d0 = lane << 2;
        q_reg[0] = __bfloat162float(q[d0]);
        q_reg[1] = __bfloat162float(q[d0 + 1]);
        q_reg[2] = __bfloat162float(q[d0 + 2]);
        q_reg[3] = __bfloat162float(q[d0 + 3]);
        acc[0] = acc[1] = acc[2] = acc[3] = 0.0f;

        for (int p = k_start + warp_id; p < k_end; p += kWarps) {
            int slot = p % kv_capacity;
            const uint32_t* k4 = reinterpret_cast<const uint32_t*>(
                k_cache_fp8 + (int64_t)slot * kv_dim + (int64_t)kv_h * 128);
            const uint32_t* v4 = reinterpret_cast<const uint32_t*>(
                v_cache_fp8 + (int64_t)slot * kv_dim + (int64_t)kv_h * 128);
            uint32_t kw = __ldg(&k4[lane]);
            float dot = fmaf(q_reg[0], e4m3_f32(kw & 0xFFu),
                        fmaf(q_reg[1], e4m3_f32((kw >> 8) & 0xFFu),
                        fmaf(q_reg[2], e4m3_f32((kw >> 16) & 0xFFu),
                             q_reg[3] * e4m3_f32((kw >> 24) & 0xFFu))));
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffff, dot, off);
            }
            float score = dot * attn_scale;
            float new_max = fmaxf(max_score, score);
            float rescale = (sum_exp > 0.0f) ? __expf(max_score - new_max) : 0.0f;
            float w = __expf(score - new_max);
            sum_exp = sum_exp * rescale + w;
            uint32_t vw = __ldg(&v4[lane]);
            acc[0] = fmaf(acc[0], rescale, w * e4m3_f32(vw & 0xFFu));
            acc[1] = fmaf(acc[1], rescale, w * e4m3_f32((vw >> 8) & 0xFFu));
            acc[2] = fmaf(acc[2], rescale, w * e4m3_f32((vw >> 16) & 0xFFu));
            acc[3] = fmaf(acc[3], rescale, w * e4m3_f32((vw >> 24) & 0xFFu));
            max_score = new_max;
        }

        __shared__ float sh_max[kWarps];
        __shared__ float sh_sum[kWarps];
        extern __shared__ float sh_acc[];
        if (lane == 0) {
            sh_max[warp_id] = max_score;
            sh_sum[warp_id] = sum_exp;
        }
        sh_acc[warp_id * 128 + d0] = acc[0];
        sh_acc[warp_id * 128 + d0 + 1] = acc[1];
        sh_acc[warp_id * 128 + d0 + 2] = acc[2];
        sh_acc[warp_id * 128 + d0 + 3] = acc[3];
        __syncthreads();

        if (warp_id == 0) {
            float g_max = -FLT_MAX;
            for (int w = 0; w < kWarps; ++w) {
                if (sh_sum[w] > 0.0f) g_max = fmaxf(g_max, sh_max[w]);
            }
            float g_sum = 0.0f;
            float w_scale[kWarps];
            for (int w = 0; w < kWarps; ++w) {
                if (sh_sum[w] > 0.0f) {
                    w_scale[w] = __expf(sh_max[w] - g_max);
                    g_sum += sh_sum[w] * w_scale[w];
                } else {
                    w_scale[w] = 0.0f;
                }
            }
            float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
            for (int w = 0; w < kWarps; ++w) {
                float ws = w_scale[w];
                o0 = fmaf(sh_acc[w * 128 + d0], ws, o0);
                o1 = fmaf(sh_acc[w * 128 + d0 + 1], ws, o1);
                o2 = fmaf(sh_acc[w * 128 + d0 + 2], ws, o2);
                o3 = fmaf(sh_acc[w * 128 + d0 + 3], ws, o3);
            }
            out[d0] = __float2bfloat16(o0 * inv);
            out[d0 + 1] = __float2bfloat16(o1 * inv);
            out[d0 + 2] = __float2bfloat16(o2 * inv);
            out[d0 + 3] = __float2bfloat16(o3 * inv);
        }
        return;
    }

    int n_regs = (head_dim + 31) >> 5;
    for (int r = 0; r < n_regs; ++r) {
        int d = lane + (r << 5);
        q_reg[r] = (d < head_dim) ? __bfloat162float(q[d]) : 0.0f;
        acc[r] = 0.0f;
    }

    for (int p = k_start + warp_id; p < k_end; p += kWarps) {
        int slot = p % kv_capacity;
        const uint8_t* k = k_cache_fp8 + (int64_t)slot * kv_dim + (int64_t)kv_h * head_dim;
        const uint8_t* v = v_cache_fp8 + (int64_t)slot * kv_dim + (int64_t)kv_h * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < n_regs; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) dot += q_reg[r] * e4m3_f32(__ldg(&k[d]));
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        float score = dot * attn_scale;
        float new_max = fmaxf(max_score, score);
        float rescale = (sum_exp > 0.0f) ? __expf(max_score - new_max) : 0.0f;
        float w = __expf(score - new_max);
        sum_exp = sum_exp * rescale + w;
        for (int r = 0; r < n_regs; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                acc[r] = acc[r] * rescale + w * e4m3_f32(__ldg(&v[d]));
            }
        }
        max_score = new_max;
    }

    __shared__ float sh_max[kWarps];
    __shared__ float sh_sum[kWarps];
    extern __shared__ float sh_acc[];
    if (lane == 0) {
        sh_max[warp_id] = max_score;
        sh_sum[warp_id] = sum_exp;
    }
    for (int r = 0; r < n_regs; ++r) {
        int d = lane + (r << 5);
        if (d < head_dim) sh_acc[warp_id * head_dim + d] = acc[r];
    }
    __syncthreads();

    if (warp_id == 0) {
        float g_max = -FLT_MAX;
        for (int w = 0; w < kWarps; ++w) {
            if (sh_sum[w] > 0.0f) g_max = fmaxf(g_max, sh_max[w]);
        }
        float g_sum = 0.0f;
        float w_scale[kWarps];
        for (int w = 0; w < kWarps; ++w) {
            if (sh_sum[w] > 0.0f) {
                w_scale[w] = __expf(sh_max[w] - g_max);
                g_sum += sh_sum[w] * w_scale[w];
            } else {
                w_scale[w] = 0.0f;
            }
        }
        float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        for (int r = 0; r < n_regs; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                float val = 0.0f;
                for (int w = 0; w < kWarps; ++w) {
                    val += sh_acc[w * head_dim + d] * w_scale[w];
                }
                out[d] = __float2bfloat16(val * inv);
            }
        }
    }
}

__global__ void gqa_attn_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ attn_out,
    int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim,
    int window_size, float attn_scale)
{
    constexpr int kWarps = 4;
    int t = blockIdx.y;
    int h = blockIdx.x;
    int kv_h = h / (n_heads / n_kv_heads);
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int pos = start_pos + t;
    int k_start = (window_size > 0 && pos + 1 > window_size) ? (pos + 1 - window_size) : 0;
    int k_end = pos + 1;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    const __nv_bfloat16* q = qkv + (int64_t)t * qkv_stride + (int64_t)h * head_dim;
    __nv_bfloat16* out = attn_out + (int64_t)t * (n_heads * head_dim) + (int64_t)h * head_dim;

    float q_reg[8];
    float acc[8];
    int n_regs = (head_dim + 31) >> 5;
    for (int r = 0; r < n_regs; ++r) {
        int d = lane + (r << 5);
        q_reg[r] = (d < head_dim) ? __bfloat162float(q[d]) : 0.0f;
        acc[r] = 0.0f;
    }

    float max_score = -FLT_MAX;
    float sum_exp = 0.0f;

    for (int p = k_start + warp_id; p < k_end; p += kWarps) {
        int slot = p % kv_capacity;
        const __nv_bfloat16* k = k_cache + (int64_t)slot * kv_dim + (int64_t)kv_h * head_dim;
        const __nv_bfloat16* v = v_cache + (int64_t)slot * kv_dim + (int64_t)kv_h * head_dim;
        float dot = 0.0f;
        for (int r = 0; r < n_regs; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) dot += q_reg[r] * __bfloat162float(k[d]);
        }
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, off);
        }
        float score = dot * attn_scale;
        float new_max = fmaxf(max_score, score);
        float rescale = (sum_exp > 0.0f) ? expf(max_score - new_max) : 0.0f;
        float w = expf(score - new_max);
        sum_exp = sum_exp * rescale + w;
        for (int r = 0; r < n_regs; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                acc[r] = acc[r] * rescale + w * __bfloat162float(v[d]);
            }
        }
        max_score = new_max;
    }

    __shared__ float sh_max[kWarps];
    __shared__ float sh_sum[kWarps];
    extern __shared__ float sh_acc[];
    if (lane == 0) {
        sh_max[warp_id] = max_score;
        sh_sum[warp_id] = sum_exp;
    }
    for (int r = 0; r < n_regs; ++r) {
        int d = lane + (r << 5);
        if (d < head_dim) sh_acc[warp_id * head_dim + d] = acc[r];
    }
    __syncthreads();

    if (warp_id == 0) {
        float g_max = -FLT_MAX;
        for (int w = 0; w < kWarps; ++w) {
            if (sh_sum[w] > 0.0f) g_max = fmaxf(g_max, sh_max[w]);
        }
        float g_sum = 0.0f;
        float w_scale[kWarps];
        for (int w = 0; w < kWarps; ++w) {
            if (sh_sum[w] > 0.0f) {
                w_scale[w] = expf(sh_max[w] - g_max);
                g_sum += sh_sum[w] * w_scale[w];
            } else {
                w_scale[w] = 0.0f;
            }
        }
        float inv = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
        for (int r = 0; r < n_regs; ++r) {
            int d = lane + (r << 5);
            if (d < head_dim) {
                float val = 0.0f;
                for (int w = 0; w < kWarps; ++w) {
                    val += sh_acc[w * head_dim + d] * w_scale[w];
                }
                out[d] = __float2bfloat16(val * inv);
            }
        }
    }
}

__global__ void relu2_inplace_kernel(__nv_bfloat16* __restrict__ x, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __bfloat162float(x[i]);
    float r = (v > 0.0f) ? (v * v) : 0.0f;
    x[i] = __float2bfloat16(r);
}

__device__ __forceinline__ void ergo_router_finalize_topk(
    int32_t* picked_id, float* picked_prob,
    int32_t* ids, float* wts,
    int K, float scaling_factor, float router_top_p, int router_min_k)
{
    float denom = 0.0f;
    for (int k = 0; k < K; ++k) denom += picked_prob[k];
    if (router_top_p >= 1.0f || K <= 1) {
        float inv = (denom > 0.0f) ? (scaling_factor / denom) : 0.0f;
        for (int k = 0; k < K; ++k) {
            ids[k] = picked_id[k];
            wts[k] = picked_prob[k] * inv;
        }
        return;
    }
    for (int i = 1; i < K; ++i) {
        float kw = picked_prob[i];
        int32_t ki = picked_id[i];
        int j = i;
        while (j > 0 && (picked_prob[j - 1] < kw || (picked_prob[j - 1] == kw && picked_id[j - 1] > ki))) {
            picked_prob[j] = picked_prob[j - 1];
            picked_id[j] = picked_id[j - 1];
            --j;
        }
        picked_prob[j] = kw;
        picked_id[j] = ki;
    }
    int min_keep = (router_min_k > 0) ? (router_min_k < K ? router_min_k : K) : 1;
    float kept_w = 0.0f;
    int keep = 0;
    float safe_denom = (denom > 0.0f) ? denom : 1e-20f;
    for (int k = 0; k < K; ++k) {
        kept_w += picked_prob[k];
        keep = k + 1;
        if (keep >= min_keep && (kept_w / safe_denom) >= router_top_p) break;
    }
    float inv = (kept_w > 0.0f) ? (scaling_factor / kept_w) : 0.0f;
    for (int k = 0; k < K; ++k) {
        if (k < keep) {
            ids[k] = picked_id[k];
            wts[k] = picked_prob[k] * inv;
        } else {
            ids[k] = -1;
            wts[k] = 0.0f;
        }
    }
}

__global__ void router_sigmoid_topk_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_wts,
    int E, int K, float scaling_factor,
    float router_top_p, int router_min_k)
{
    int t = blockIdx.x;
    const float* row = logits + (int64_t)t * E;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float* wts = topk_wts + (int64_t)t * K;

    if (E <= 256 && blockDim.x == 256) {
        __shared__ float sh_prob[256];
        __shared__ float sh_score[256];
        __shared__ float sh_wmax[8];
        __shared__ int32_t sh_widx[8];
        __shared__ float sh_sel_prob[16];
        __shared__ int32_t sh_sel_id[16];
        int tid = threadIdx.x;
        int lane = tid & 31;
        int wid = tid >> 5;

        if (tid < E) {
            float p = 1.0f / (1.0f + __expf(-row[tid]));
            sh_prob[tid] = p;
            sh_score[tid] = p + router_bias[tid];
        } else {
            sh_prob[tid] = 0.0f;
            sh_score[tid] = -FLT_MAX;
        }
        __syncthreads();

        for (int k = 0; k < K; ++k) {
            float val = sh_score[tid];
            int idx = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, val, off);
                int oi = __shfl_down_sync(0xffffffffu, idx, off);
                if (ov > val || (ov == val && oi < idx)) { val = ov; idx = oi; }
            }
            if (lane == 0) { sh_wmax[wid] = val; sh_widx[wid] = idx; }
            __syncthreads();
            if (wid == 0) {
                float v2 = (lane < 8) ? sh_wmax[lane] : -FLT_MAX;
                int i2 = (lane < 8) ? sh_widx[lane] : E;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_down_sync(0xffffffffu, v2, off);
                    int oi = __shfl_down_sync(0xffffffffu, i2, off);
                    if (ov > v2 || (ov == v2 && oi < i2)) { v2 = ov; i2 = oi; }
                }
                if (lane == 0) {
                    sh_sel_id[k] = i2;
                    sh_sel_prob[k] = (i2 < E) ? sh_prob[i2] : 0.0f;
                    if (i2 < E) sh_score[i2] = -FLT_MAX;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            ergo_router_finalize_topk(sh_sel_id, sh_sel_prob, ids, wts, K, scaling_factor, router_top_p, router_min_k);
        }
        return;
    }

    if (threadIdx.x != 0) return;
    float sel_scores[16];
    float sel_probs[16];
    int32_t sel_ids[16];
    for (int k = 0; k < K; ++k) {
        sel_scores[k] = -FLT_MAX;
        sel_probs[k] = 0.0f;
        sel_ids[k] = 0;
    }

    for (int e = 0; e < E; ++e) {
        float prob = 1.0f / (1.0f + expf(-row[e]));
        float biased = prob + router_bias[e];
        if (biased > sel_scores[K - 1]) {
            int pos = K - 1;
            while (pos > 0 && biased > sel_scores[pos - 1]) {
                sel_scores[pos] = sel_scores[pos - 1];
                sel_probs[pos] = sel_probs[pos - 1];
                sel_ids[pos] = sel_ids[pos - 1];
                --pos;
            }
            sel_scores[pos] = biased;
            sel_probs[pos] = prob;
            sel_ids[pos] = e;
        }
    }

    ergo_router_finalize_topk(sel_ids, sel_probs, ids, wts, K, scaling_factor, router_top_p, router_min_k);
}

__global__ void expert_output_rmsnorm_accum_kernel(
    const float* __restrict__ expert_out,
    const float* __restrict__ norm_scale,
    float weight,
    float* __restrict__ accum_out,
    int D, float eps)
{
    if ((D & 3) == 0) {
        int n4 = D >> 2;
        const float4* e4 = reinterpret_cast<const float4*>(expert_out);
        const float4* s4 = reinterpret_cast<const float4*>(norm_scale);
        float4* a4 = reinterpret_cast<float4*>(accum_out);
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = e4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        float w_inv = weight * rsqrtf(block_sum(ss) / (float)D + eps);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            float4 v = e4[i];
            float4 sc = __ldg(&s4[i]);
            float4 a = a4[i];
            a.x = fmaf(v.x * sc.x, w_inv, a.x);
            a.y = fmaf(v.y * sc.y, w_inv, a.y);
            a.z = fmaf(v.z * sc.z, w_inv, a.z);
            a.w = fmaf(v.w * sc.w, w_inv, a.w);
            a4[i] = a;
        }
        return;
    }
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = expert_out[d];
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float norm_v = expert_out[d] * inv * norm_scale[d];
        accum_out[d] += weight * norm_v;
    }
}

__global__ void bf16_output_rmsnorm_accum_kernel(
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ norm_scale,
    float weight,
    float* __restrict__ accum_out,
    int D, float eps)
{
    int t = blockIdx.x;
    const __nv_bfloat16* src = shared_out + (int64_t)t * D;
    float* dst = accum_out + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        ss += v * v;
    }
    float inv = rsqrtf(block_sum(ss) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float norm_v = __bfloat162float(src[d]) * inv * norm_scale[d];
        dst[d] += weight * norm_v;
    }
}

__global__ void bf16_gemv_f32_col_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_kn,
    float* __restrict__ y,
    int N, int K)
{
    int n = threadIdx.x;
    int chunk = (K + gridDim.x - 1) / gridDim.x;
    int k0 = blockIdx.x * chunk;
    int k1 = k0 + chunk;
    if (k1 > K) k1 = K;
    __shared__ float sh_x[256];
    float acc = 0.0f;
    for (int kb = k0; kb < k1; kb += 256) {
        int len = k1 - kb;
        if (len > 256) len = 256;
        if (n < len) sh_x[n] = __bfloat162float(__ldg(&x[kb + n]));
        __syncthreads();
        if (n < N) {
            const __nv_bfloat16* wp = w_kn + (int64_t)kb * N + n;
            for (int i = 0; i < len; ++i) {
                acc = fmaf(sh_x[i], __bfloat162float(__ldg(wp + (int64_t)i * N)), acc);
            }
        }
        __syncthreads();
    }
    if (n < N) atomicAdd(&y[n], acc);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void fp8_rowwise_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    int rows, int cols)
{
    int r = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    int64_t idx = (int64_t)r * cols + c;
    out_bf16[idx] = __float2bfloat16(e4m3_f32(w_fp8[idx]) * w_scale[r]);
}

template <typename InputT>
__device__ __forceinline__ float4 load_x4(const InputT* __restrict__ x, int c) {
    if constexpr (sizeof(InputT) == 2) {
        const uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(x) + c);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        return make_float4(a.x, a.y, b.x, b.y);
    } else {
        return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x) + c);
    }
}

__global__ void fp8_rowwise_gemv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int N, int K)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const uint8_t* wr = w_fp8 + (int64_t)row * K;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if ((K & 15) == 0) {
        int nvec = K >> 4;
        const uint4* wv = reinterpret_cast<const uint4*>(wr);
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        for (int g = threadIdx.x; g < nvec; g += 32) {
            uint4 w16 = __ldg(&wv[g]);
            uint4 x0 = __ldg(&xv[g * 2]);
            uint4 x1 = __ldg(&xv[g * 2 + 1]);
            uint32_t ww[4] = {w16.x, w16.y, w16.z, w16.w};
            uint32_t xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t wb = ww[i];
                float2 wf0 = e4m3x2_f32((uint16_t)(wb & 0xFFFFu));
                float2 wf1 = e4m3x2_f32((uint16_t)(wb >> 16));
                float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xx[i * 2]));
                float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xx[i * 2 + 1]));
                acc0 = fmaf(wf0.x, xf0.x, acc0);
                acc1 = fmaf(wf0.y, xf0.y, acc1);
                acc2 = fmaf(wf1.x, xf1.x, acc2);
                acc3 = fmaf(wf1.y, xf1.y, acc3);
            }
        }
    } else {
        for (int k = threadIdx.x; k < K; k += 32) {
            acc0 += e4m3_f32(wr[k]) * __bfloat162float(x[k]);
        }
    }
    float acc = warp_sum((acc0 + acc1) + (acc2 + acc3));
    if (threadIdx.x == 0) {
        y[row] = __float2bfloat16(acc * __ldg(&w_scale[row]));
    }
}

__global__ void fp8_rowwise_gemm_small_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K)
{
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= N) return;
    const uint8_t* wr = w_fp8 + (int64_t)row * K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if ((K & 15) == 0) {
        int nvec = K >> 4;
        const uint4* wv = reinterpret_cast<const uint4*>(wr);
        for (int g = threadIdx.x; g < nvec; g += 32) {
            uint4 w16 = __ldg(&wv[g]);
            uint32_t ww[4] = {w16.x, w16.y, w16.z, w16.w};
            float2 wf[8];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t wb = ww[i];
                wf[i * 2 + 0] = e4m3x2_f32((uint16_t)(wb & 0xFFFFu));
                wf[i * 2 + 1] = e4m3x2_f32((uint16_t)(wb >> 16));
            }
            for (int m = 0; m < M; ++m) {
                const uint4* xv = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
                uint4 x0 = __ldg(&xv[g * 2]);
                uint4 x1 = __ldg(&xv[g * 2 + 1]);
                uint32_t xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                float a0 = 0.0f, a1 = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 xf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xx[i * 2]));
                    float2 xf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xx[i * 2 + 1]));
                    a0 = fmaf(wf[i * 2 + 0].x, xf0.x, fmaf(wf[i * 2 + 0].y, xf0.y, a0));
                    a1 = fmaf(wf[i * 2 + 1].x, xf1.x, fmaf(wf[i * 2 + 1].y, xf1.y, a1));
                }
                acc[m] += a0 + a1;
            }
        }
    } else {
        for (int k = threadIdx.x; k < K; k += 32) {
            float wv = e4m3_f32(wr[k]);
            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(wv, __bfloat162float(x[(int64_t)m * K + k]), acc[m]);
            }
        }
    }
    float sc = __ldg(&w_scale[row]);
    for (int m = 0; m < M; ++m) {
        float s = warp_sum(acc[m]);
        if (threadIdx.x == 0) {
            y[(int64_t)m * N + row] = __float2bfloat16(s * sc);
        }
    }
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_mxfp4_gemv_kernel(
    const InputT* __restrict__ x,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint4* wr4 = reinterpret_cast<const uint4*>(w_packed + (int64_t)r * (cols >> 1));
    const uint8_t* sr = w_scale + (int64_t)r * (cols >> 5);
    float acc = 0.0f;
    int n_groups = cols >> 5;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        float sc = ue8m0_f32(sr[g]);
        int c0 = g << 5;
        uint4 wp = wr4[g];
        uint32_t ww[4] = {wp.x, wp.y, wp.z, wp.w};
        float gsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t word = ww[w];
            float4 xv0 = load_x4(x, c0 + (w << 3));
            float4 xv1 = load_x4(x, c0 + (w << 3) + 4);
            float2 a0 = e2m1x2_f32(word & 0xFFu);
            float2 a1 = e2m1x2_f32((word >> 8) & 0xFFu);
            float2 a2 = e2m1x2_f32((word >> 16) & 0xFFu);
            float2 a3 = e2m1x2_f32((word >> 24) & 0xFFu);
            gsum = fmaf(a0.x, xv0.x, fmaf(a0.y, xv0.y, fmaf(a1.x, xv0.z, fmaf(a1.y, xv0.w, gsum))));
            gsum = fmaf(a2.x, xv1.x, fmaf(a2.y, xv1.y, fmaf(a3.x, xv1.z, fmaf(a3.y, xv1.w, gsum))));
        }
        acc = fmaf(gsum, sc, acc);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        if constexpr (ApplyRelu2) {
            y[r] = (acc > 0.0f) ? (acc * acc) : 0.0f;
        } else {
            y[r] = acc;
        }
    }
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_q3_g32_gemv_kernel(
    const InputT* __restrict__ x,
    const uint8_t* __restrict__ w_lo,
    const uint8_t* __restrict__ w_hi,
    const __half* __restrict__ w_sc,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint2* lr2 = reinterpret_cast<const uint2*>(w_lo + (int64_t)r * (cols >> 2));
    const uint32_t* hr4 = reinterpret_cast<const uint32_t*>(w_hi + (int64_t)r * (cols >> 3));
    const __half* sr = w_sc + (int64_t)r * (cols >> 5);
    float acc = 0.0f;
    int n_groups = cols >> 5;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        int c0 = g << 5;
        float sc = __half2float(__ldg(&sr[g]));
        uint2 lo2 = __ldg(&lr2[g]);
        uint32_t hi_w = __ldg(&hr4[g]);
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float xsum = 0.0f;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint32_t lo_word = (b < 4) ? lo2.x : lo2.y;
            uint32_t lo_b = (lo_word >> ((b & 3) << 3)) & 0xFFu;
            uint32_t hb = (hi_w >> (b << 2)) & 0xFu;
            float4 xv = load_x4(x, c0 + (b << 2));
            g0 = fmaf(__uint2float_rn((lo_b & 3u) | ((hb & 1u) << 2)), xv.x, g0);
            g1 = fmaf(__uint2float_rn(((lo_b >> 2) & 3u) | ((hb & 2u) << 1)), xv.y, g1);
            g2 = fmaf(__uint2float_rn(((lo_b >> 4) & 3u) | (hb & 4u)), xv.z, g2);
            g3 = fmaf(__uint2float_rn(((lo_b >> 6) & 3u) | ((hb & 8u) >> 1)), xv.w, g3);
            xsum += xv.x + xv.y + xv.z + xv.w;
        }
        acc = fmaf(((g0 + g1) + (g2 + g3)) - 4.0f * xsum, sc, acc);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        if constexpr (ApplyRelu2) {
            y[r] = (acc > 0.0f) ? (acc * acc) : 0.0f;
        } else {
            y[r] = acc;
        }
    }
}

template <typename InputT, bool ApplyRelu2, int GroupSize>
__global__ void moe_q2_g_gemv_kernel(
    const InputT* __restrict__ x,
    const uint8_t* __restrict__ w_lo,
    const __half* __restrict__ w_sc,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint8_t* lr = w_lo + (int64_t)r * (cols >> 2);
    const __half* sr = w_sc + (int64_t)r * (cols / GroupSize);
    float acc = 0.0f;
    int n_groups = cols / GroupSize;
    constexpr int kWordsPerGroup = GroupSize >> 4;
    const uint32_t* lr4 = reinterpret_cast<const uint32_t*>(lr);
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        float sc = __half2float(sr[g]);
        int c0 = g * GroupSize;
        float gsum = 0.0f;
        float xsum = 0.0f;
        if constexpr (GroupSize == 64) {
            uint4 lo4 = reinterpret_cast<const uint4*>(lr)[g];
            uint32_t ww[4] = {lo4.x, lo4.y, lo4.z, lo4.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t word = ww[w];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t lo_b = (word >> (b << 3)) & 0xFFu;
                    float4 xv = load_x4(x, c0 + (w << 4) + (b << 2));
                    float q0 = q_code_f32(lo_b & 3u);
                    float q1 = q_code_f32((lo_b >> 2) & 3u);
                    float q2 = q_code_f32((lo_b >> 4) & 3u);
                    float q3 = q_code_f32((lo_b >> 6) & 3u);
                    gsum = fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, fmaf(q3, xv.w, gsum))));
                    xsum += xv.x + xv.y + xv.z + xv.w;
                }
            }
        } else {
            #pragma unroll
            for (int w = 0; w < kWordsPerGroup; ++w) {
                uint32_t word = lr4[g * kWordsPerGroup + w];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t lo_b = (word >> (b << 3)) & 0xFFu;
                    float4 xv = load_x4(x, c0 + (w << 4) + (b << 2));
                    float q0 = q_code_f32(lo_b & 3u);
                    float q1 = q_code_f32((lo_b >> 2) & 3u);
                    float q2 = q_code_f32((lo_b >> 4) & 3u);
                    float q3 = q_code_f32((lo_b >> 6) & 3u);
                    gsum = fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, fmaf(q3, xv.w, gsum))));
                    xsum += xv.x + xv.y + xv.z + xv.w;
                }
            }
        }
        acc = fmaf(gsum - 1.0f * xsum, sc, acc);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        if constexpr (ApplyRelu2) {
            y[r] = (acc > 0.0f) ? (acc * acc) : 0.0f;
        } else {
            y[r] = acc;
        }
    }
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_q2_k_asym_gemv_kernel(
    const InputT* __restrict__ x,
    const uint8_t* __restrict__ w_lo,
    const __half* __restrict__ w_sc,
    const __half* __restrict__ w_mn,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint4* lr4 = reinterpret_cast<const uint4*>(w_lo + (int64_t)r * (cols >> 2));
    const __half* sr = w_sc + (int64_t)r * (cols >> 6);
    const __half* mr = w_mn + (int64_t)r * (cols >> 6);
    float acc = 0.0f;
    int n_groups = cols >> 6;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        int c0 = g << 6;
        float sc = __half2float(__ldg(&sr[g]));
        float mn = __half2float(__ldg(&mr[g]));
        uint4 lo4 = __ldg(&lr4[g]);
        uint32_t ww[4] = {lo4.x, lo4.y, lo4.z, lo4.w};
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float xsum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t word = ww[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t lo_b = (word >> (b << 3)) & 0xFFu;
                float4 xv = load_x4(x, c0 + (w << 4) + (b << 2));
                g0 = fmaf(__uint2float_rn(lo_b & 3u), xv.x, g0);
                g1 = fmaf(__uint2float_rn((lo_b >> 2) & 3u), xv.y, g1);
                g2 = fmaf(__uint2float_rn((lo_b >> 4) & 3u), xv.z, g2);
                g3 = fmaf(__uint2float_rn((lo_b >> 6) & 3u), xv.w, g3);
                xsum += xv.x + xv.y + xv.z + xv.w;
            }
        }
        acc = fmaf((g0 + g1) + (g2 + g3), sc, fmaf(xsum, mn, acc));
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        if constexpr (ApplyRelu2) {
            y[r] = (acc > 0.0f) ? (acc * acc) : 0.0f;
        } else {
            y[r] = acc;
        }
    }
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_q3_g64_gemv_kernel(
    const InputT* __restrict__ x,
    const uint8_t* __restrict__ w_lo,
    const uint8_t* __restrict__ w_hi,
    const __half* __restrict__ w_sc,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint4* lr4 = reinterpret_cast<const uint4*>(w_lo + (int64_t)r * (cols >> 2));
    const uint2* hr2 = reinterpret_cast<const uint2*>(w_hi + (int64_t)r * (cols >> 3));
    const __half* sr = w_sc + (int64_t)r * (cols >> 6);
    float acc = 0.0f;
    int n_groups = cols >> 6;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        int c0 = g << 6;
        float sc = __half2float(__ldg(&sr[g]));
        uint4 lo4 = __ldg(&lr4[g]);
        uint2 hi2 = __ldg(&hr2[g]);
        uint32_t lw[4] = {lo4.x, lo4.y, lo4.z, lo4.w};
        uint32_t hw[2] = {hi2.x, hi2.y};
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float xsum = 0.0f;
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            uint32_t hi_w = hw[half_i];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                uint32_t lo_word = lw[(half_i << 1) + (b >> 2)];
                uint32_t lo_b = (lo_word >> ((b & 3) << 3)) & 0xFFu;
                uint32_t hb = (hi_w >> (b << 2)) & 0xFu;
                float4 xv = load_x4(x, c0 + (half_i << 5) + (b << 2));
                g0 = fmaf(__uint2float_rn((lo_b & 3u) | ((hb & 1u) << 2)), xv.x, g0);
                g1 = fmaf(__uint2float_rn(((lo_b >> 2) & 3u) | ((hb & 2u) << 1)), xv.y, g1);
                g2 = fmaf(__uint2float_rn(((lo_b >> 4) & 3u) | (hb & 4u)), xv.z, g2);
                g3 = fmaf(__uint2float_rn(((lo_b >> 6) & 3u) | ((hb & 8u) >> 1)), xv.w, g3);
                xsum += xv.x + xv.y + xv.z + xv.w;
            }
        }
        acc = fmaf(((g0 + g1) + (g2 + g3)) - 4.0f * xsum, sc, acc);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        if constexpr (ApplyRelu2) {
            y[r] = (acc > 0.0f) ? (acc * acc) : 0.0f;
        } else {
            y[r] = acc;
        }
    }
}

__device__ __forceinline__ float load_x1(const __nv_bfloat16* x, int c) {
    return __bfloat162float(__ldg(&x[c]));
}

__device__ __forceinline__ float load_x1(const float* x, int c) {
    return __ldg(&x[c]);
}

template <typename T>
__global__ void hadamard64_rows_kernel(const T* __restrict__ src, T* __restrict__ dst, int M, int D) {
    int n_groups = D >> 6;
    int g_total = blockIdx.x * blockDim.y + threadIdx.y;
    if (g_total >= M * n_groups) return;
    int m = g_total / n_groups;
    int g = g_total - m * n_groups;
    int base = m * D + (g << 6);
    int lane = threadIdx.x;
    float v0, v1;
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        v0 = __bfloat162float(src[base + lane]);
        v1 = __bfloat162float(src[base + lane + 32]);
    } else {
        v0 = src[base + lane];
        v1 = src[base + lane + 32];
    }
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        bool hi = (lane & s) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    float out0 = (v0 + v1) * 0.125f;
    float out1 = (v0 - v1) * 0.125f;
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        dst[base + lane] = __float2bfloat16(out0);
        dst[base + lane + 32] = __float2bfloat16(out1);
    } else {
        dst[base + lane] = out0;
        dst[base + lane + 32] = out1;
    }
}

__device__ __forceinline__ void unpack_trit5(uint32_t v, float& t0, float& t1, float& t2, float& t3, float& t4) {
    uint32_t q1 = (v * 171u) >> 9;
    t0 = (float)((int)(v - 3u * q1) - 1);
    uint32_t q2 = (q1 * 171u) >> 9;
    t1 = (float)((int)(q1 - 3u * q2) - 1);
    uint32_t q3 = (q2 * 171u) >> 9;
    t2 = (float)((int)(q2 - 3u * q3) - 1);
    uint32_t q4 = (q3 * 171u) >> 9;
    t3 = (float)((int)(q3 - 3u * q4) - 1);
    t4 = (float)((int)q4 - 1);
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_q1_58_h64_gemv_kernel(
    const InputT* __restrict__ x,
    const uint8_t* __restrict__ w_tr,
    const __half* __restrict__ w_sc,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    int n_groups = cols >> 6;
    const uint8_t* tr_row = w_tr + (int64_t)r * n_groups * 13;
    const __half* sr = w_sc + (int64_t)r * n_groups;
    float acc = 0.0f;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        int c0 = g << 6;
        float sc = __half2float(__ldg(&sr[g]));
        const uint8_t* gp = tr_row + (int64_t)g * 13;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        #pragma unroll
        for (int blk = 0; blk < 3; ++blk) {
            int b = blk * 4;
            int c = c0 + blk * 20;
            float a0, a1, a2, a3, a4, b0, b1, b2, b3, b4, d0, d1, d2, d3, d4, e0, e1, e2, e3, e4;
            unpack_trit5(__ldg(&gp[b]), a0, a1, a2, a3, a4);
            unpack_trit5(__ldg(&gp[b + 1]), b0, b1, b2, b3, b4);
            unpack_trit5(__ldg(&gp[b + 2]), d0, d1, d2, d3, d4);
            unpack_trit5(__ldg(&gp[b + 3]), e0, e1, e2, e3, e4);
            float4 x0 = load_x4(x, c);
            float4 x1 = load_x4(x, c + 4);
            float4 x2 = load_x4(x, c + 8);
            float4 x3 = load_x4(x, c + 12);
            float4 x4 = load_x4(x, c + 16);
            g0 = fmaf(a0, x0.x, fmaf(a4, x1.x, fmaf(b3, x2.x, fmaf(d2, x3.x, fmaf(e1, x4.x, g0)))));
            g1 = fmaf(a1, x0.y, fmaf(b0, x1.y, fmaf(b4, x2.y, fmaf(d3, x3.y, fmaf(e2, x4.y, g1)))));
            g2 = fmaf(a2, x0.z, fmaf(b1, x1.z, fmaf(d0, x2.z, fmaf(d4, x3.z, fmaf(e3, x4.z, g2)))));
            g3 = fmaf(a3, x0.w, fmaf(b2, x1.w, fmaf(d1, x2.w, fmaf(e0, x3.w, fmaf(e4, x4.w, g3)))));
        }
        {
            float t0, t1, t2, t3, t4;
            unpack_trit5(__ldg(&gp[12]), t0, t1, t2, t3, t4);
            float4 x15 = load_x4(x, c0 + 60);
            g0 = fmaf(t0, x15.x, g0);
            g1 = fmaf(t1, x15.y, g1);
            g2 = fmaf(t2, x15.z, g2);
            g3 = fmaf(t3, x15.w, g3);
        }
        acc = fmaf((g0 + g1) + (g2 + g3), sc, acc);
    }
    acc = warp_sum(acc);
    if (threadIdx.x == 0) {
        if constexpr (ApplyRelu2) {
            y[r] = (acc > 0.0f) ? (acc * acc) : 0.0f;
        } else {
            y[r] = acc;
        }
    }
}

__global__ void argmax_bf16_kernel(const __nv_bfloat16* __restrict__ logits, int32_t* __restrict__ out_tok, int V) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    float best = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __bfloat162float(logits[i]);
        if (v > best) {
            best = v;
            best_i = i;
        }
    }
    s_val[threadIdx.x] = best;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) {
            s_val[threadIdx.x] = s_val[threadIdx.x + s];
            s_idx[threadIdx.x] = s_idx[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *out_tok = s_idx[0];
}

}

void ergo_embed_lookup(
    const __nv_bfloat16* d_embed, const int32_t* d_tokens, __nv_bfloat16* d_out,
    int T, int D, cudaStream_t stream)
{
    dim3 block(256);
    dim3 grid((D + 255) / 256, T);
    embed_lookup_kernel<<<grid, block, 0, stream>>>(d_embed, d_tokens, d_out, T, D);
}

void ergo_rmsnorm_f32w(
    const __nv_bfloat16* x, const float* w, __nv_bfloat16* out,
    int T, int D, float eps, cudaStream_t stream)
{
    rmsnorm_f32w_kernel<<<T, 512, 0, stream>>>(x, w, out, D, eps);
}

void ergo_residual_scale_add(
    const __nv_bfloat16* residual, const float* residual_scale,
    const __nv_bfloat16* sub_out, __nv_bfloat16* out,
    int T, int D, cudaStream_t stream)
{
    int64_t total = (int64_t)T * D;
    int blocks = (int)((total + 255) / 256);
    residual_scale_add_kernel<<<blocks, 256, 0, stream>>>(residual, residual_scale, sub_out, out, T, D);
}

void ergo_post_norm_res_add_next_norm(
    __nv_bfloat16* hidden, const __nv_bfloat16* proj_out,
    const float* post_norm_w, const float* res_scale,
    const float* next_norm_w, __nv_bfloat16* next_norm_out,
    int T, int D, float eps, cudaStream_t stream)
{
    post_norm_res_add_next_norm_kernel<<<T, 512, 0, stream>>>(
        hidden, proj_out, post_norm_w, res_scale, next_norm_w, next_norm_out, D, eps);
}

void ergo_qk_norm_rope(
    __nv_bfloat16* qkv, const float* q_norm_w, const float* k_norm_w,
    int T, int start_pos, int n_heads, int n_kv_heads, int head_dim,
    bool apply_rope, float rope_theta, float eps, cudaStream_t stream)
{
    dim3 grid(n_heads + n_kv_heads, T);
    qk_norm_rope_kernel<<<grid, 64, 0, stream>>>(
        qkv, q_norm_w, k_norm_w, start_pos, n_heads, n_kv_heads, head_dim, apply_rope, rope_theta, eps);
}

void ergo_kv_write_and_attn(
    const __nv_bfloat16* qkv, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
    __nv_bfloat16* attn_out, int T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim,
    int window_size, float attn_scale, cudaStream_t stream, float* split_buf)
{
    int kv_dim = n_kv_heads * head_dim;
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    int out_stride = n_heads * head_dim;
    int safe_step = T;
    if (window_size > 0 && kv_capacity < window_size + T) {
        safe_step = (kv_capacity > window_size) ? (kv_capacity - window_size) : 1;
    }
    const int gqa = (n_kv_heads > 0 && (n_heads % n_kv_heads) == 0) ? (n_heads / n_kv_heads) : 0;
    for (int off = 0; off < T; off += safe_step) {
        int cur_T = (off + safe_step <= T) ? safe_step : (T - off);
        const __nv_bfloat16* cur_qkv = qkv + (int64_t)off * qkv_stride;
        __nv_bfloat16* cur_out = attn_out + (int64_t)off * out_stride;

        dim3 wgrid((kv_dim + 255) / 256, cur_T);
        kv_write_kernel<<<wgrid, 256, 0, stream>>>(
            cur_qkv, k_cache, v_cache, cur_T, start_pos + off, kv_capacity, n_heads, n_kv_heads, head_dim);

        int pos = start_pos + off;
        int k_len = (window_size > 0 && pos + cur_T > window_size) ? window_size : (pos + cur_T);
        if (cur_T <= 8 && split_buf && head_dim == 128 && k_len >= 64) {
            int nsplits = (k_len >= 2048) ? 8 : 4;
            dim3 sgrid(n_heads, nsplits);
            for (int t = 0; t < cur_T; ++t) {
                gqa_attn_decode_splitk_kernel<false><<<sgrid, 256, 0, stream>>>(
                    cur_qkv + (int64_t)t * qkv_stride, k_cache, v_cache, split_buf, pos + t, kv_capacity,
                    n_heads, n_kv_heads, window_size, attn_scale, nsplits);
                gqa_attn_decode_reduce_kernel<<<n_heads, 32, 0, stream>>>(
                    split_buf, cur_out + (int64_t)t * out_stride, nsplits);
            }
        } else if (cur_T > 1 && head_dim == 128 && gqa >= 1 && gqa <= 16) {
            dim3 tgrid(n_kv_heads, (cur_T + 3) / 4);
            gqa_attn_prefill_tiled_kernel<false><<<tgrid, gqa * 32, 0, stream>>>(
                cur_qkv, k_cache, v_cache, cur_out, cur_T, pos, kv_capacity,
                n_heads, n_kv_heads, window_size, attn_scale);
        } else {
            dim3 agrid(n_heads, cur_T);
            size_t smem = (size_t)4 * (size_t)head_dim * sizeof(float);
            gqa_attn_kernel<<<agrid, 128, smem, stream>>>(
                cur_qkv, k_cache, v_cache, cur_out, pos, kv_capacity,
                n_heads, n_kv_heads, head_dim, window_size, attn_scale);
        }
    }
}

void ergo_kv_write_and_attn_fp8(
    const __nv_bfloat16* qkv, uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    __nv_bfloat16* attn_out, int T, int start_pos, int kv_capacity,
    int n_heads, int n_kv_heads, int head_dim,
    int window_size, float attn_scale, cudaStream_t stream, float* split_buf)
{
    int kv_dim = n_kv_heads * head_dim;
    int qkv_stride = (n_heads + 2 * n_kv_heads) * head_dim;
    int out_stride = n_heads * head_dim;
    int safe_step = T;
    if (window_size > 0 && kv_capacity < window_size + T) {
        safe_step = (kv_capacity > window_size) ? (kv_capacity - window_size) : 1;
    }
    const int gqa = (n_kv_heads > 0 && (n_heads % n_kv_heads) == 0) ? (n_heads / n_kv_heads) : 0;
    for (int off = 0; off < T; off += safe_step) {
        int cur_T = (off + safe_step <= T) ? safe_step : (T - off);
        const __nv_bfloat16* cur_qkv = qkv + (int64_t)off * qkv_stride;
        __nv_bfloat16* cur_out = attn_out + (int64_t)off * out_stride;

        dim3 wgrid((kv_dim + 255) / 256, cur_T);
        kv_write_fp8_kernel<<<wgrid, 256, 0, stream>>>(
            cur_qkv, k_cache_fp8, v_cache_fp8, cur_T, start_pos + off, kv_capacity, n_heads, n_kv_heads, head_dim);

        int pos = start_pos + off;
        int k_len = (window_size > 0 && pos + cur_T > window_size) ? window_size : (pos + cur_T);
        if (cur_T <= 8 && split_buf && head_dim == 128 && k_len >= 64) {
            int nsplits = (k_len >= 2048) ? 8 : 4;
            dim3 sgrid(n_heads, nsplits);
            for (int t = 0; t < cur_T; ++t) {
                gqa_attn_decode_splitk_kernel<true><<<sgrid, 256, 0, stream>>>(
                    cur_qkv + (int64_t)t * qkv_stride, k_cache_fp8, v_cache_fp8, split_buf, pos + t, kv_capacity,
                    n_heads, n_kv_heads, window_size, attn_scale, nsplits);
                gqa_attn_decode_reduce_kernel<<<n_heads, 32, 0, stream>>>(
                    split_buf, cur_out + (int64_t)t * out_stride, nsplits);
            }
        } else if (cur_T > 1 && head_dim == 128 && gqa >= 1 && gqa <= 16) {
            dim3 tgrid(n_kv_heads, (cur_T + 3) / 4);
            gqa_attn_prefill_tiled_kernel<true><<<tgrid, gqa * 32, 0, stream>>>(
                cur_qkv, k_cache_fp8, v_cache_fp8, cur_out, cur_T, pos, kv_capacity,
                n_heads, n_kv_heads, window_size, attn_scale);
        } else {
            dim3 agrid(n_heads, cur_T);
            size_t smem = (size_t)16 * (size_t)head_dim * sizeof(float);
            gqa_attn_fp8_kernel<<<agrid, 512, smem, stream>>>(
                cur_qkv, k_cache_fp8, v_cache_fp8, cur_out, pos, kv_capacity,
                n_heads, n_kv_heads, head_dim, window_size, attn_scale);
        }
    }
}

void ergo_relu2_inplace(__nv_bfloat16* x, int64_t n, cudaStream_t stream) {
    int blocks = (int)((n + 255) / 256);
    relu2_inplace_kernel<<<blocks, 256, 0, stream>>>(x, n);
}

void ergo_router_sigmoid_topk(
    const float* logits, const float* router_bias,
    int32_t* topk_ids, float* topk_wts,
    int T, int E, int K, float scaling_factor, cudaStream_t stream,
    float router_top_p, int router_min_k)
{
    int threads = (E <= 256) ? 256 : 1;
    router_sigmoid_topk_kernel<<<T, threads, 0, stream>>>(
        logits, router_bias, topk_ids, topk_wts, E, K, scaling_factor, router_top_p, router_min_k);
}

void ergo_expert_output_rmsnorm_accum(
    const float* expert_out, const float* norm_scale, float weight,
    float* accum_out, int D, float eps, cudaStream_t stream)
{
    expert_output_rmsnorm_accum_kernel<<<1, 512, 0, stream>>>(expert_out, norm_scale, weight, accum_out, D, eps);
}

void ergo_bf16_output_rmsnorm_accum(
    const __nv_bfloat16* shared_out, const float* norm_scale, float weight,
    float* accum_out, int D, float eps, cudaStream_t stream, int T)
{
    bf16_output_rmsnorm_accum_kernel<<<T, 256, 0, stream>>>(shared_out, norm_scale, weight, accum_out, D, eps);
}

void ergo_bf16_gemv_f32_col(
    const __nv_bfloat16* x, const __nv_bfloat16* w_kn,
    float* y, int N, int K, cudaStream_t stream)
{
    cudaMemsetAsync(y, 0, (size_t)N * sizeof(float), stream);
    bf16_gemv_f32_col_kernel<<<32, 256, 0, stream>>>(x, w_kn, y, N, K);
}

void ergo_f32_to_bf16(const float* src, __nv_bfloat16* dst, int64_t n, cudaStream_t stream) {
    int blocks = (int)((n + 255) / 256);
    f32_to_bf16_kernel<<<blocks, 256, 0, stream>>>(src, dst, n);
}

void ergo_fp8_rowwise_dequant_bf16(
    const uint8_t* w_fp8, const float* w_scale, __nv_bfloat16* out_bf16,
    int rows, int cols, cudaStream_t stream)
{
    dim3 grid((cols + 255) / 256, rows);
    fp8_rowwise_dequant_bf16_kernel<<<grid, 256, 0, stream>>>(w_fp8, w_scale, out_bf16, rows, cols);
}

void ergo_fp8_rowwise_gemv(
    const __nv_bfloat16* x, const uint8_t* w_fp8, const float* w_scale,
    __nv_bfloat16* y, int N, int K, cudaStream_t stream)
{
    dim3 block(32, 8);
    dim3 grid((N + 7) / 8);
    fp8_rowwise_gemv_kernel<<<grid, block, 0, stream>>>(x, w_fp8, w_scale, y, N, K);
}

void ergo_fp8_rowwise_gemm_small(
    const __nv_bfloat16* x, const uint8_t* w_fp8, const float* w_scale,
    __nv_bfloat16* y, int M, int N, int K, cudaStream_t stream)
{
    dim3 block(32, 8);
    dim3 grid((N + 7) / 8);
    fp8_rowwise_gemm_small_kernel<<<grid, block, 0, stream>>>(x, w_fp8, w_scale, y, M, N, K);
}

void ergo_moe_expert_up_relu2(
    const __nv_bfloat16* x, const uint8_t* blob, const ErgoExpertLayout& l,
    float* inter_out, cudaStream_t stream)
{
    dim3 block(32, 4);
    dim3 grid((l.moe_inter + 3) / 4);
    if (l.quant == ErgoExpertQuant::MXFP4) {
        moe_mxfp4_gemv_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a, blob + l.off_up_sc, inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q3_G32) {
        moe_q3_g32_gemv_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a, blob + l.off_up_b,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q3_G64) {
        moe_q3_g64_gemv_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a, blob + l.off_up_b,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q2_K_ASYM || l.quant == ErgoExpertQuant::Q2_K_H64) {
        moe_q2_k_asym_gemv_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a,
            reinterpret_cast<const __half*>(blob + l.off_up_sc),
            reinterpret_cast<const __half*>(blob + l.off_up_b), inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q1_58_H64) {
        moe_q1_58_h64_gemv_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q2_G32 || l.quant == ErgoExpertQuant::Q2_UP_Q3_DN) {
        moe_q2_g_gemv_kernel<__nv_bfloat16, true, 32><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    } else {
        moe_q2_g_gemv_kernel<__nv_bfloat16, true, 64><<<grid, block, 0, stream>>>(
            x, blob + l.off_up_a,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    }
}

void ergo_moe_expert_down(
    const float* inter_in, const uint8_t* blob, const ErgoExpertLayout& l,
    float* out_f32, cudaStream_t stream)
{
    dim3 block(32, 4);
    dim3 grid((l.hidden_size + 3) / 4);
    if (l.quant == ErgoExpertQuant::MXFP4) {
        moe_mxfp4_gemv_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a, blob + l.off_down_sc, out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q3_G32 || l.quant == ErgoExpertQuant::Q2_UP_Q3_DN) {
        moe_q3_g32_gemv_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a, blob + l.off_down_b,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q3_G64) {
        moe_q3_g64_gemv_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a, blob + l.off_down_b,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q2_K_ASYM || l.quant == ErgoExpertQuant::Q2_K_H64) {
        moe_q2_k_asym_gemv_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a,
            reinterpret_cast<const __half*>(blob + l.off_down_sc),
            reinterpret_cast<const __half*>(blob + l.off_down_b), out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q1_58_H64) {
        moe_q1_58_h64_gemv_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q2_G32) {
        moe_q2_g_gemv_kernel<float, false, 32><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    } else {
        moe_q2_g_gemv_kernel<float, false, 64><<<grid, block, 0, stream>>>(
            inter_in, blob + l.off_down_a,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    }
}

__global__ void ergo_gather_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_ids,
    __nv_bfloat16* __restrict__ dst,
    int M, int D)
{
    int m = blockIdx.y;
    int col = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (m >= M || col >= D) return;
    int t = row_ids[m];
    *reinterpret_cast<uint2*>(dst + (int64_t)m * D + col) =
        *reinterpret_cast<const uint2*>(src + (int64_t)t * D + col);
}

__global__ void expert_batch_rmsnorm_accum_kernel(
    const float* __restrict__ expert_out,
    const float* __restrict__ norm_scale,
    const int32_t* __restrict__ row_ids,
    const float* __restrict__ wts,
    float* __restrict__ accum_out,
    int D, float eps)
{
    int m = blockIdx.x;
    const float* x = expert_out + (int64_t)m * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = x[i];
        ss += v * v;
    }
    __shared__ float s_sum[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_sum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) s_sum[0] = rsqrtf(v / (float)D + eps) * wts[m];
    }
    __syncthreads();
    float s = s_sum[0];
    float* dst = accum_out + (int64_t)row_ids[m] * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dst[i] += x[i] * s * norm_scale[i];
    }
}

__global__ void add_f32_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_q3_g32_gemm_small_kernel(
    const InputT* __restrict__ x_base,
    ErgoBatchRows br,
    int x_stride,
    const uint8_t* __restrict__ w_lo,
    const uint8_t* __restrict__ w_hi,
    const __half* __restrict__ w_sc,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint2* lr2 = reinterpret_cast<const uint2*>(w_lo + (int64_t)r * (cols >> 2));
    const uint32_t* hr4 = reinterpret_cast<const uint32_t*>(w_hi + (int64_t)r * (cols >> 3));
    const __half* sr = w_sc + (int64_t)r * (cols >> 5);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int n_groups = cols >> 5;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        int c0 = g << 5;
        float sc = __half2float(__ldg(&sr[g]));
        uint2 lo2 = __ldg(&lr2[g]);
        uint32_t hi_w = __ldg(&hr4[g]);
        float gsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float xsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint32_t lo_word = (b < 4) ? lo2.x : lo2.y;
            uint32_t lo_b = (lo_word >> ((b & 3) << 3)) & 0xFFu;
            uint32_t hb = (hi_w >> (b << 2)) & 0xFu;
            float q0 = __uint2float_rn((lo_b & 3u) | ((hb & 1u) << 2));
            float q1 = __uint2float_rn(((lo_b >> 2) & 3u) | ((hb & 2u) << 1));
            float q2 = __uint2float_rn(((lo_b >> 4) & 3u) | (hb & 4u));
            float q3 = __uint2float_rn(((lo_b >> 6) & 3u) | ((hb & 8u) >> 1));
            for (int m = 0; m < br.m; ++m) {
                const InputT* xm = x_base + (int64_t)br.idx[m] * x_stride;
                float4 xv = load_x4(xm, c0 + (b << 2));
                gsum[m] = fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, fmaf(q3, xv.w, gsum[m]))));
                xsum[m] += xv.x + xv.y + xv.z + xv.w;
            }
        }
        for (int m = 0; m < br.m; ++m) {
            acc[m] = fmaf(gsum[m] - 4.0f * xsum[m], sc, acc[m]);
        }
    }
    for (int m = 0; m < br.m; ++m) {
        float s = warp_sum(acc[m]);
        if (threadIdx.x == 0) {
            y[(int64_t)m * rows + r] = ApplyRelu2 ? ((s > 0.0f) ? (s * s) : 0.0f) : s;
        }
    }
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_q3_g64_gemm_small_kernel(
    const InputT* __restrict__ x_base,
    ErgoBatchRows br,
    int x_stride,
    const uint8_t* __restrict__ w_lo,
    const uint8_t* __restrict__ w_hi,
    const __half* __restrict__ w_sc,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint4* lr4 = reinterpret_cast<const uint4*>(w_lo + (int64_t)r * (cols >> 2));
    const uint2* hr2 = reinterpret_cast<const uint2*>(w_hi + (int64_t)r * (cols >> 3));
    const __half* sr = w_sc + (int64_t)r * (cols >> 6);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int n_groups = cols >> 6;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        int c0 = g << 6;
        float sc = __half2float(__ldg(&sr[g]));
        uint4 lo4 = __ldg(&lr4[g]);
        uint2 hi2 = __ldg(&hr2[g]);
        uint32_t lw[4] = {lo4.x, lo4.y, lo4.z, lo4.w};
        uint32_t hw[2] = {hi2.x, hi2.y};
        float gsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float xsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            uint32_t hi_w = hw[half_i];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                uint32_t lo_word = lw[(half_i << 1) + (b >> 2)];
                uint32_t lo_b = (lo_word >> ((b & 3) << 3)) & 0xFFu;
                uint32_t hb = (hi_w >> (b << 2)) & 0xFu;
                float q0 = __uint2float_rn((lo_b & 3u) | ((hb & 1u) << 2));
                float q1 = __uint2float_rn(((lo_b >> 2) & 3u) | ((hb & 2u) << 1));
                float q2 = __uint2float_rn(((lo_b >> 4) & 3u) | (hb & 4u));
                float q3 = __uint2float_rn(((lo_b >> 6) & 3u) | ((hb & 8u) >> 1));
                int col_off = c0 + (half_i << 5) + (b << 2);
                for (int m = 0; m < br.m; ++m) {
                    const InputT* xm = x_base + (int64_t)br.idx[m] * x_stride;
                    float4 xv = load_x4(xm, col_off);
                    gsum[m] = fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, fmaf(q3, xv.w, gsum[m]))));
                    xsum[m] += xv.x + xv.y + xv.z + xv.w;
                }
            }
        }
        for (int m = 0; m < br.m; ++m) {
            acc[m] = fmaf(gsum[m] - 4.0f * xsum[m], sc, acc[m]);
        }
    }
    for (int m = 0; m < br.m; ++m) {
        float s = warp_sum(acc[m]);
        if (threadIdx.x == 0) {
            y[(int64_t)m * rows + r] = ApplyRelu2 ? ((s > 0.0f) ? (s * s) : 0.0f) : s;
        }
    }
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_q2_k_asym_gemm_small_kernel(
    const InputT* __restrict__ x_base,
    ErgoBatchRows br,
    int x_stride,
    const uint8_t* __restrict__ w_lo,
    const __half* __restrict__ w_sc,
    const __half* __restrict__ w_mn,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    const uint4* lr4 = reinterpret_cast<const uint4*>(w_lo + (int64_t)r * (cols >> 2));
    const __half* sr = w_sc + (int64_t)r * (cols >> 6);
    const __half* mr = w_mn + (int64_t)r * (cols >> 6);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int n_groups = cols >> 6;
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        int c0 = g << 6;
        float sc = __half2float(__ldg(&sr[g]));
        float mn = __half2float(__ldg(&mr[g]));
        uint4 lo4 = __ldg(&lr4[g]);
        uint32_t ww[4] = {lo4.x, lo4.y, lo4.z, lo4.w};
        float gsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float xsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            uint32_t word = ww[w];
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t lo_b = (word >> (b << 3)) & 0xFFu;
                float q0 = __uint2float_rn(lo_b & 3u);
                float q1 = __uint2float_rn((lo_b >> 2) & 3u);
                float q2 = __uint2float_rn((lo_b >> 4) & 3u);
                float q3 = __uint2float_rn((lo_b >> 6) & 3u);
                int col_off = c0 + (w << 4) + (b << 2);
                for (int m = 0; m < br.m; ++m) {
                    const InputT* xm = x_base + (int64_t)br.idx[m] * x_stride;
                    float4 xv = load_x4(xm, col_off);
                    gsum[m] = fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, fmaf(q3, xv.w, gsum[m]))));
                    xsum[m] += xv.x + xv.y + xv.z + xv.w;
                }
            }
        }
        for (int m = 0; m < br.m; ++m) {
            acc[m] = fmaf(gsum[m], sc, fmaf(xsum[m], mn, acc[m]));
        }
    }
    for (int m = 0; m < br.m; ++m) {
        float s = warp_sum(acc[m]);
        if (threadIdx.x == 0) {
            y[(int64_t)m * rows + r] = ApplyRelu2 ? ((s > 0.0f) ? (s * s) : 0.0f) : s;
        }
    }
}

template <typename InputT, bool ApplyRelu2>
__global__ void moe_q1_58_h64_gemm_small_kernel(
    const InputT* __restrict__ x_base,
    ErgoBatchRows br,
    int x_stride,
    const uint8_t* __restrict__ w_tr,
    const __half* __restrict__ w_sc,
    float* __restrict__ y,
    int rows, int cols)
{
    int r = blockIdx.x * blockDim.y + threadIdx.y;
    if (r >= rows) return;
    int n_groups = cols >> 6;
    const uint8_t* tr_row = w_tr + (int64_t)r * n_groups * 13;
    const __half* sr = w_sc + (int64_t)r * n_groups;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int g = threadIdx.x; g < n_groups; g += 32) {
        int c0 = g << 6;
        float sc = __half2float(__ldg(&sr[g]));
        const uint8_t* gp = tr_row + (int64_t)g * 13;
        float gsum[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            uint32_t v = __ldg(&gp[k]);
            uint32_t q1 = (v * 171u) >> 9;
            float t0 = (float)((int)(v - 3u * q1) - 1);
            uint32_t q2 = (q1 * 171u) >> 9;
            float t1 = (float)((int)(q1 - 3u * q2) - 1);
            uint32_t q3 = (q2 * 171u) >> 9;
            float t2 = (float)((int)(q2 - 3u * q3) - 1);
            uint32_t q4 = (q3 * 171u) >> 9;
            float t3 = (float)((int)(q3 - 3u * q4) - 1);
            float t4 = (float)((int)q4 - 1);
            int c = c0 + k * 5;
            for (int m = 0; m < br.m; ++m) {
                const InputT* xm = x_base + (int64_t)br.idx[m] * x_stride;
                gsum[m] = fmaf(t0, load_x1(xm, c), fmaf(t1, load_x1(xm, c + 1),
                          fmaf(t2, load_x1(xm, c + 2), fmaf(t3, load_x1(xm, c + 3),
                          fmaf(t4, load_x1(xm, c + 4), gsum[m])))));
            }
        }
        {
            uint32_t v = __ldg(&gp[12]);
            uint32_t q1 = (v * 171u) >> 9;
            float t0 = (float)((int)(v - 3u * q1) - 1);
            uint32_t q2 = (q1 * 171u) >> 9;
            float t1 = (float)((int)(q1 - 3u * q2) - 1);
            uint32_t q3 = (q2 * 171u) >> 9;
            float t2 = (float)((int)(q2 - 3u * q3) - 1);
            uint32_t q4 = (q3 * 171u) >> 9;
            float t3 = (float)((int)(q3 - 3u * q4) - 1);
            for (int m = 0; m < br.m; ++m) {
                const InputT* xm = x_base + (int64_t)br.idx[m] * x_stride;
                gsum[m] = fmaf(t0, load_x1(xm, c0 + 60), fmaf(t1, load_x1(xm, c0 + 61),
                          fmaf(t2, load_x1(xm, c0 + 62), fmaf(t3, load_x1(xm, c0 + 63), gsum[m]))));
            }
        }
        for (int m = 0; m < br.m; ++m) {
            acc[m] = fmaf(gsum[m], sc, acc[m]);
        }
    }
    for (int m = 0; m < br.m; ++m) {
        float s = warp_sum(acc[m]);
        if (threadIdx.x == 0) {
            y[(int64_t)m * rows + r] = ApplyRelu2 ? ((s > 0.0f) ? (s * s) : 0.0f) : s;
        }
    }
}

__global__ void dequant_q1_58_h64_bf16_kernel(
    const uint8_t* __restrict__ w_tr, const __half* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out, int rows, int cols)
{
    int n_groups = cols >> 6;
    int64_t g_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_groups = (int64_t)rows * n_groups;
    if (g_idx >= total_groups) return;
    int r = (int)(g_idx / n_groups);
    int g = (int)(g_idx - (int64_t)r * n_groups);
    float sc = __half2float(__ldg(&w_sc[g_idx]));
    const uint8_t* gp = w_tr + g_idx * 13;
    __nv_bfloat16* dst = out + (int64_t)r * cols + (g << 6);
    #pragma unroll
    for (int k = 0; k < 12; ++k) {
        uint32_t v = __ldg(&gp[k]);
        uint32_t q1 = (v * 171u) >> 9;
        int t0 = (int)(v - 3u * q1) - 1;
        uint32_t q2 = (q1 * 171u) >> 9;
        int t1 = (int)(q1 - 3u * q2) - 1;
        uint32_t q3 = (q2 * 171u) >> 9;
        int t2 = (int)(q2 - 3u * q3) - 1;
        uint32_t q4 = (q3 * 171u) >> 9;
        int t3 = (int)(q3 - 3u * q4) - 1;
        int t4 = (int)q4 - 1;
        int c = k * 5;
        dst[c] = __float2bfloat16((float)t0 * sc);
        dst[c + 1] = __float2bfloat16((float)t1 * sc);
        dst[c + 2] = __float2bfloat16((float)t2 * sc);
        dst[c + 3] = __float2bfloat16((float)t3 * sc);
        dst[c + 4] = __float2bfloat16((float)t4 * sc);
    }
    {
        uint32_t v = __ldg(&gp[12]);
        uint32_t q1 = (v * 171u) >> 9;
        int t0 = (int)(v - 3u * q1) - 1;
        uint32_t q2 = (q1 * 171u) >> 9;
        int t1 = (int)(q1 - 3u * q2) - 1;
        uint32_t q3 = (q2 * 171u) >> 9;
        int t2 = (int)(q2 - 3u * q3) - 1;
        uint32_t q4 = (q3 * 171u) >> 9;
        int t3 = (int)(q3 - 3u * q4) - 1;
        dst[60] = __float2bfloat16((float)t0 * sc);
        dst[61] = __float2bfloat16((float)t1 * sc);
        dst[62] = __float2bfloat16((float)t2 * sc);
        dst[63] = __float2bfloat16((float)t3 * sc);
    }
}

__global__ void dequant_mxfp4_bf16_kernel(
    const uint8_t* __restrict__ w_p, const uint8_t* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out, int rows, int cols)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_pairs = (int64_t)rows * (cols >> 1);
    if (idx >= total_pairs) return;
    int r = (int)(idx / (cols >> 1));
    int p = (int)(idx - (int64_t)r * (cols >> 1));
    int c = p << 1;
    uint8_t byte = __ldg(&w_p[idx]);
    float sc = ue8m0_f32(__ldg(&w_sc[(int64_t)r * (cols >> 5) + (c >> 5)]));
    float2 v2 = e2m1x2_f32(byte);
    out[(int64_t)r * cols + c] = __float2bfloat16(v2.x * sc);
    out[(int64_t)r * cols + c + 1] = __float2bfloat16(v2.y * sc);
}

template <int GroupSize>
__global__ void dequant_q3_bf16_kernel(
    const uint8_t* __restrict__ w_lo, const uint8_t* __restrict__ w_hi,
    const __half* __restrict__ w_sc, __nv_bfloat16* __restrict__ out, int rows, int cols)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_quads = (int64_t)rows * (cols >> 2);
    if (idx >= total_quads) return;
    int r = (int)(idx / (cols >> 2));
    int qidx = (int)(idx - (int64_t)r * (cols >> 2));
    int c = qidx << 2;
    uint32_t lo_b = __ldg(&w_lo[idx]);
    uint32_t hi_b = __ldg(&w_hi[(int64_t)r * (cols >> 3) + (qidx >> 1)]);
    uint32_t hb = (hi_b >> ((qidx & 1) << 2)) & 0xFu;
    float sc = __half2float(__ldg(&w_sc[(int64_t)r * (cols / GroupSize) + (c / GroupSize)]));
    __nv_bfloat16* dst = out + (int64_t)r * cols + c;
    dst[0] = __float2bfloat16((q_code_f32((lo_b & 3u) | ((hb & 1u) << 2)) - 4.0f) * sc);
    dst[1] = __float2bfloat16((q_code_f32(((lo_b >> 2) & 3u) | ((hb & 2u) << 1)) - 4.0f) * sc);
    dst[2] = __float2bfloat16((q_code_f32(((lo_b >> 4) & 3u) | (hb & 4u)) - 4.0f) * sc);
    dst[3] = __float2bfloat16((q_code_f32(((lo_b >> 6) & 3u) | ((hb & 8u) >> 1)) - 4.0f) * sc);
}

template <int GroupSize>
__global__ void dequant_q2_bf16_kernel(
    const uint8_t* __restrict__ w_lo, const __half* __restrict__ w_sc,
    __nv_bfloat16* __restrict__ out, int rows, int cols)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_quads = (int64_t)rows * (cols >> 2);
    if (idx >= total_quads) return;
    int r = (int)(idx / (cols >> 2));
    int qidx = (int)(idx - (int64_t)r * (cols >> 2));
    int c = qidx << 2;
    uint32_t lo_b = __ldg(&w_lo[idx]);
    float sc = __half2float(__ldg(&w_sc[(int64_t)r * (cols / GroupSize) + (c / GroupSize)]));
    __nv_bfloat16* dst = out + (int64_t)r * cols + c;
    dst[0] = __float2bfloat16((q_code_f32(lo_b & 3u) - 1.0f) * sc);
    dst[1] = __float2bfloat16((q_code_f32((lo_b >> 2) & 3u) - 1.0f) * sc);
    dst[2] = __float2bfloat16((q_code_f32((lo_b >> 4) & 3u) - 1.0f) * sc);
    dst[3] = __float2bfloat16((q_code_f32((lo_b >> 6) & 3u) - 1.0f) * sc);
}

__global__ void dequant_q2_k_asym_bf16_kernel(
    const uint8_t* __restrict__ w_lo, const __half* __restrict__ w_sc, const __half* __restrict__ w_mn,
    __nv_bfloat16* __restrict__ out, int rows, int cols)
{
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_quads = (int64_t)rows * (cols >> 2);
    if (idx >= total_quads) return;
    int r = (int)(idx / (cols >> 2));
    int qidx = (int)(idx - (int64_t)r * (cols >> 2));
    int c = qidx << 2;
    uint32_t lo_b = __ldg(&w_lo[idx]);
    int g = (int)((int64_t)r * (cols >> 6) + (c >> 6));
    float sc = __half2float(__ldg(&w_sc[g]));
    float mn = __half2float(__ldg(&w_mn[g]));
    __nv_bfloat16* dst = out + (int64_t)r * cols + c;
    dst[0] = __float2bfloat16(fmaf(q_code_f32(lo_b & 3u), sc, mn));
    dst[1] = __float2bfloat16(fmaf(q_code_f32((lo_b >> 2) & 3u), sc, mn));
    dst[2] = __float2bfloat16(fmaf(q_code_f32((lo_b >> 4) & 3u), sc, mn));
    dst[3] = __float2bfloat16(fmaf(q_code_f32((lo_b >> 6) & 3u), sc, mn));
}

void ergo_moe_expert_up_relu2_batch(
    const __nv_bfloat16* x_table, ErgoBatchRows rows, int x_stride,
    const uint8_t* blob, const ErgoExpertLayout& l,
    float* inter_out, cudaStream_t stream)
{
    if (rows.m <= 0) return;
    if (rows.m == 1) {
        ergo_moe_expert_up_relu2(x_table + (int64_t)rows.idx[0] * x_stride, blob, l, inter_out, stream);
        return;
    }
    dim3 block(32, 4);
    dim3 grid((l.moe_inter + 3) / 4);
    if (l.quant == ErgoExpertQuant::Q3_G32) {
        moe_q3_g32_gemm_small_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x_table, rows, x_stride, blob + l.off_up_a, blob + l.off_up_b,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q3_G64) {
        moe_q3_g64_gemm_small_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x_table, rows, x_stride, blob + l.off_up_a, blob + l.off_up_b,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q2_K_ASYM || l.quant == ErgoExpertQuant::Q2_K_H64) {
        moe_q2_k_asym_gemm_small_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x_table, rows, x_stride, blob + l.off_up_a,
            reinterpret_cast<const __half*>(blob + l.off_up_sc),
            reinterpret_cast<const __half*>(blob + l.off_up_b), inter_out, l.moe_inter, l.hidden_size);
    } else if (l.quant == ErgoExpertQuant::Q1_58_H64) {
        moe_q1_58_h64_gemm_small_kernel<__nv_bfloat16, true><<<grid, block, 0, stream>>>(
            x_table, rows, x_stride, blob + l.off_up_a,
            reinterpret_cast<const __half*>(blob + l.off_up_sc), inter_out, l.moe_inter, l.hidden_size);
    } else {
        for (int m = 0; m < rows.m; ++m) {
            ergo_moe_expert_up_relu2(
                x_table + (int64_t)rows.idx[m] * x_stride, blob, l,
                inter_out + (int64_t)m * l.moe_inter, stream);
        }
    }
}

void ergo_moe_expert_down_batch(
    const float* inter_in, int M, const uint8_t* blob, const ErgoExpertLayout& l,
    float* out_f32, cudaStream_t stream)
{
    if (M <= 0) return;
    if (M == 1) {
        ergo_moe_expert_down(inter_in, blob, l, out_f32, stream);
        return;
    }
    ErgoBatchRows seq{};
    seq.m = M;
    for (int m = 0; m < M; ++m) seq.idx[m] = m;
    dim3 block(32, 4);
    dim3 grid((l.hidden_size + 3) / 4);
    if (l.quant == ErgoExpertQuant::Q3_G32 || l.quant == ErgoExpertQuant::Q2_UP_Q3_DN) {
        moe_q3_g32_gemm_small_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, seq, l.moe_inter, blob + l.off_down_a, blob + l.off_down_b,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q3_G64) {
        moe_q3_g64_gemm_small_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, seq, l.moe_inter, blob + l.off_down_a, blob + l.off_down_b,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q2_K_ASYM || l.quant == ErgoExpertQuant::Q2_K_H64) {
        moe_q2_k_asym_gemm_small_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, seq, l.moe_inter, blob + l.off_down_a,
            reinterpret_cast<const __half*>(blob + l.off_down_sc),
            reinterpret_cast<const __half*>(blob + l.off_down_b), out_f32, l.hidden_size, l.moe_inter);
    } else if (l.quant == ErgoExpertQuant::Q1_58_H64) {
        moe_q1_58_h64_gemm_small_kernel<float, false><<<grid, block, 0, stream>>>(
            inter_in, seq, l.moe_inter, blob + l.off_down_a,
            reinterpret_cast<const __half*>(blob + l.off_down_sc), out_f32, l.hidden_size, l.moe_inter);
    } else {
        for (int m = 0; m < M; ++m) {
            ergo_moe_expert_down(
                inter_in + (int64_t)m * l.moe_inter, blob, l,
                out_f32 + (int64_t)m * l.hidden_size, stream);
        }
    }
}

void ergo_moe_expert_dequant_bf16(
    const uint8_t* blob, const ErgoExpertLayout& l, bool is_down,
    __nv_bfloat16* out_bf16, cudaStream_t stream)
{
    int rows = is_down ? l.hidden_size : l.moe_inter;
    int cols = is_down ? l.moe_inter : l.hidden_size;
    size_t off_a = is_down ? l.off_down_a : l.off_up_a;
    size_t off_b = is_down ? l.off_down_b : l.off_up_b;
    size_t off_sc = is_down ? l.off_down_sc : l.off_up_sc;
    if (l.quant == ErgoExpertQuant::MXFP4) {
        int64_t pairs = (int64_t)rows * (cols >> 1);
        dequant_mxfp4_bf16_kernel<<<(int)((pairs + 255) / 256), 256, 0, stream>>>(
            blob + off_a, blob + off_sc, out_bf16, rows, cols);
        return;
    }
    int64_t quads = (int64_t)rows * (cols >> 2);
    int grid = (int)((quads + 255) / 256);
    if (l.quant == ErgoExpertQuant::Q3_G32 || (is_down && l.quant == ErgoExpertQuant::Q2_UP_Q3_DN)) {
        dequant_q3_bf16_kernel<32><<<grid, 256, 0, stream>>>(
            blob + off_a, blob + off_b, reinterpret_cast<const __half*>(blob + off_sc), out_bf16, rows, cols);
    } else if (l.quant == ErgoExpertQuant::Q3_G64) {
        dequant_q3_bf16_kernel<64><<<grid, 256, 0, stream>>>(
            blob + off_a, blob + off_b, reinterpret_cast<const __half*>(blob + off_sc), out_bf16, rows, cols);
    } else if (l.quant == ErgoExpertQuant::Q2_K_ASYM || l.quant == ErgoExpertQuant::Q2_K_H64) {
        dequant_q2_k_asym_bf16_kernel<<<grid, 256, 0, stream>>>(
            blob + off_a, reinterpret_cast<const __half*>(blob + off_sc),
            reinterpret_cast<const __half*>(blob + off_b), out_bf16, rows, cols);
    } else if (l.quant == ErgoExpertQuant::Q1_58_H64) {
        int64_t groups = (int64_t)rows * (cols >> 6);
        dequant_q1_58_h64_bf16_kernel<<<(int)((groups + 255) / 256), 256, 0, stream>>>(
            blob + off_a, reinterpret_cast<const __half*>(blob + off_sc), out_bf16, rows, cols);
    } else if (l.quant == ErgoExpertQuant::Q2_G32 || (!is_down && l.quant == ErgoExpertQuant::Q2_UP_Q3_DN)) {
        dequant_q2_bf16_kernel<32><<<grid, 256, 0, stream>>>(
            blob + off_a, reinterpret_cast<const __half*>(blob + off_sc), out_bf16, rows, cols);
    } else {
        dequant_q2_bf16_kernel<64><<<grid, 256, 0, stream>>>(
            blob + off_a, reinterpret_cast<const __half*>(blob + off_sc), out_bf16, rows, cols);
    }
}

void ergo_gather_rows_bf16(
    const __nv_bfloat16* src, const int32_t* row_ids, __nv_bfloat16* dst,
    int M, int D, cudaStream_t stream)
{
    if (M <= 0) return;
    dim3 grid(((D >> 2) + 255) / 256, M);
    ergo_gather_rows_bf16_kernel<<<grid, 256, 0, stream>>>(src, row_ids, dst, M, D);
}

void ergo_expert_batch_rmsnorm_accum(
    const float* expert_out, const float* norm_scale,
    const int32_t* row_ids, const float* wts,
    float* accum_out, int M, int D, float eps, cudaStream_t stream)
{
    if (M <= 0) return;
    expert_batch_rmsnorm_accum_kernel<<<M, 256, 0, stream>>>(
        expert_out, norm_scale, row_ids, wts, accum_out, D, eps);
}

void ergo_add_f32_inplace(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    add_f32_inplace_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

void ergo_hadamard64_rows_bf16(
    const __nv_bfloat16* src, __nv_bfloat16* dst, int M, int D, cudaStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    int total_groups = M * (D >> 6);
    dim3 block(32, 4);
    dim3 grid((total_groups + 3) / 4);
    hadamard64_rows_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(src, dst, M, D);
}

void ergo_hadamard64_rows_f32(
    const float* src, float* dst, int M, int D, cudaStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    int total_groups = M * (D >> 6);
    dim3 block(32, 4);
    dim3 grid((total_groups + 3) / 4);
    hadamard64_rows_kernel<float><<<grid, block, 0, stream>>>(src, dst, M, D);
}

void ergo_argmax_bf16(const __nv_bfloat16* logits, int32_t* d_out_tok, int V, cudaStream_t stream) {
    argmax_bf16_kernel<<<1, 256, 0, stream>>>(logits, d_out_tok, V);
}

// ============================================================================
// EXL3 (mul1 trellis, out_scales="always") CUDA kernels for ErgoModel
// Supports integer 1..8 bpw, fast half-integer 1.5/2.5/3.5 bpw, and arbitrary
// even bpb in [16, 128] (quarter-bit 2.25/2.75/3.25, eighth-bit 2.625, etc.).
// ============================================================================

namespace {

static constexpr float kExl3InvSqrt128 = 0.08838834764831845f;

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __bfloat162float(src[idx]);
}

__device__ __forceinline__ void ergo_warp_fwht128_f4(float& v0, float& v1, float& v2, float& v3, int lane) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
    #pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, s);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, s);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, s);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, s);
        bool neg = (lane & s) != 0;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kExl3InvSqrt128;
    v1 *= kExl3InvSqrt128;
    v2 *= kExl3InvSqrt128;
    v3 *= kExl3InvSqrt128;
}

__device__ __forceinline__ half2 ergo_decode_mul1_pair(uint32_t w0, uint32_t w1) {
    uint32_t x0 = w0 * 0x83DCD12Du;
    uint32_t x1 = w1 * 0x83DCD12Du;
    uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    half2 k_inv = __half2half2(__ushort_as_half(0x1EEEu));
    half2 k_bias = __half2half2(__ushort_as_half(0xC931u));
    return __hfma2(__halves2half2(__ushort_as_half((uint16_t)sum0), __ushort_as_half((uint16_t)sum1)), k_inv, k_bias);
}

__device__ __forceinline__ int exl3_wrap_words(int idx, int nwords) {
    return (idx >= nwords) ? (idx - nwords) : idx;
}

template <int BITS>
__device__ __forceinline__ void ergo_dq8_int(const uint32_t* __restrict__ tptr, int t_offset, float d[8]) {
    constexpr int words = BITS * 8;
    if constexpr (BITS <= 4) {
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int b0 = (t_offset + g * 4 + 257) * BITS - 16;
            int b2 = b0 + 3 * BITS + 16;
            int i0 = b0 >> 5;
            int i2 = (b2 - 1) >> 5;
            uint32_t s2 = (uint32_t)((-b2) & 31);
            uint32_t a = tptr[exl3_wrap_words(i0, words)];
            uint32_t b = tptr[exl3_wrap_words(i2, words)];
            uint32_t bits32 = __funnelshift_r(b, a, s2);
            uint32_t w3 = bits32 & 0xFFFFu;
            uint32_t w2 = (bits32 >> BITS) & 0xFFFFu;
            uint32_t w1 = (bits32 >> (BITS * 2)) & 0xFFFFu;
            uint32_t w0 = (bits32 >> (BITS * 3)) & 0xFFFFu;
            float2 f01 = __half22float2(ergo_decode_mul1_pair(w0, w1));
            float2 f23 = __half22float2(ergo_decode_mul1_pair(w2, w3));
            d[g * 4 + 0] = f01.x;
            d[g * 4 + 1] = f01.y;
            d[g * 4 + 2] = f23.x;
            d[g * 4 + 3] = f23.y;
        }
    } else {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            int b0 = (t_offset + g * 2 + 257) * BITS - 16;
            int b2 = b0 + BITS + 16;
            int i0 = b0 >> 5;
            int i2 = (b2 - 1) >> 5;
            uint32_t s2 = (uint32_t)((-b2) & 31);
            uint32_t a = tptr[exl3_wrap_words(i0, words)];
            uint32_t b = tptr[exl3_wrap_words(i2, words)];
            uint32_t bits32 = __funnelshift_r(b, a, s2);
            uint32_t w1 = bits32 & 0xFFFFu;
            uint32_t w0 = (bits32 >> BITS) & 0xFFFFu;
            float2 f01 = __half22float2(ergo_decode_mul1_pair(w0, w1));
            d[g * 2 + 0] = f01.x;
            d[g * 2 + 1] = f01.y;
        }
    }
}

template <int KA>
__device__ __forceinline__ void ergo_dq8_half(const uint32_t* __restrict__ tptr, int t_offset, float d[8]) {
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    constexpr int gspan = 18 + 3 * KA;
    const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
    const int e3 = e7 - 2 * bits2;
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    {
        int hi = (e7 - 1) >> 5;
        int lo = (e7 - gspan) >> 5;
        uint32_t s = (uint32_t)((-e7) & 31);
        uint32_t t = __funnelshift_r(tptr[exl3_wrap_words(hi, words)], tptr[exl3_wrap_words(lo, words)], s);
        w7 = t & 0xFFFFu;
        w6 = (t >> (KA + 1)) & 0xFFFFu;
        w5 = (t >> (2 * KA + 1)) & 0xFFFFu;
        w4 = (t >> (3 * KA + 2)) & 0xFFFFu;
    }
    {
        int hi = (e3 - 1) >> 5;
        int lo = (e3 - gspan) >> 5;
        uint32_t s = (uint32_t)((-e3) & 31);
        uint32_t t = __funnelshift_r(tptr[exl3_wrap_words(hi, words)], tptr[exl3_wrap_words(lo, words)], s);
        w3 = t & 0xFFFFu;
        w2 = (t >> (KA + 1)) & 0xFFFFu;
        w1 = (t >> (2 * KA + 1)) & 0xFFFFu;
        w0 = (t >> (3 * KA + 2)) & 0xFFFFu;
    }
    float2 f01 = __half22float2(ergo_decode_mul1_pair(w0, w1));
    float2 f23 = __half22float2(ergo_decode_mul1_pair(w2, w3));
    float2 f45 = __half22float2(ergo_decode_mul1_pair(w4, w5));
    float2 f67 = __half22float2(ergo_decode_mul1_pair(w6, w7));
    d[0] = f01.x; d[1] = f01.y; d[2] = f23.x; d[3] = f23.y;
    d[4] = f45.x; d[5] = f45.y; d[6] = f67.x; d[7] = f67.y;
}

__device__ __forceinline__ void ergo_dq8_generic(const uint32_t* __restrict__ tptr, int t_offset,
                                                 int bpb, int ka, uint32_t mask, float d[8]) {
    const int nw = bpb >> 1;
    const int R = nw * 32;
    int prefix[16];
    int acc = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        acc += ka + (int)((mask >> j) & 1u);
        prefix[j] = acc;
    }
    uint32_t w[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int i = t_offset + j;
        int end_bit = (i >> 4) * bpb + prefix[i & 15];
        int start = (end_bit - 16) % R;
        if (start < 0) start += R;
        int wi = start >> 5;
        int o = start & 31;
        int wi1 = (wi + 1 < nw) ? (wi + 1) : 0;
        uint64_t v = ((uint64_t)tptr[wi] << 32) | (uint64_t)tptr[wi1];
        w[j] = (uint32_t)((v >> (48 - o)) & 0xFFFFu);
    }
    float2 f01 = __half22float2(ergo_decode_mul1_pair(w[0], w[1]));
    float2 f23 = __half22float2(ergo_decode_mul1_pair(w[2], w[3]));
    float2 f45 = __half22float2(ergo_decode_mul1_pair(w[4], w[5]));
    float2 f67 = __half22float2(ergo_decode_mul1_pair(w[6], w[7]));
    d[0] = f01.x; d[1] = f01.y; d[2] = f23.x; d[3] = f23.y;
    d[4] = f45.x; d[5] = f45.y; d[6] = f67.x; d[7] = f67.y;
}

template <typename InT, typename OutT>
__global__ void ergo_exl3_hadamard128_pre_kernel(
    const InT* x, const uint16_t* __restrict__ suh_f16,
    OutT* out, int M, int K)
{
    int m = blockIdx.y;
    int blk = blockIdx.x;
    int lane = threadIdx.x;
    int k0 = blk * 128 + lane * 4;
    if (m >= M || k0 >= K) return;
    const InT* xp = x + (int64_t)m * K + k0;
    float v0, v1, v2, v3;
    if constexpr (std::is_same<InT, __nv_bfloat16>::value) {
        v0 = __bfloat162float(xp[0]);
        v1 = __bfloat162float(xp[1]);
        v2 = __bfloat162float(xp[2]);
        v3 = __bfloat162float(xp[3]);
    } else {
        float4 f = *reinterpret_cast<const float4*>(xp);
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    }
    v0 *= __half2float(__ushort_as_half(suh_f16[k0 + 0]));
    v1 *= __half2float(__ushort_as_half(suh_f16[k0 + 1]));
    v2 *= __half2float(__ushort_as_half(suh_f16[k0 + 2]));
    v3 *= __half2float(__ushort_as_half(suh_f16[k0 + 3]));
    ergo_warp_fwht128_f4(v0, v1, v2, v3, lane);
    OutT* op = out + (int64_t)m * K + k0;
    if constexpr (std::is_same<OutT, __nv_bfloat16>::value) {
        op[0] = __float2bfloat16(v0);
        op[1] = __float2bfloat16(v1);
        op[2] = __float2bfloat16(v2);
        op[3] = __float2bfloat16(v3);
    } else if constexpr (std::is_same<OutT, __half>::value) {
        op[0] = __float2half(v0);
        op[1] = __float2half(v1);
        op[2] = __float2half(v2);
        op[3] = __float2half(v3);
    } else {
        *reinterpret_cast<float4*>(op) = make_float4(v0, v1, v2, v3);
    }
}

template <typename ValT>
__global__ void ergo_exl3_hadamard128_post_svh_kernel(
    ValT* __restrict__ y, const uint16_t* __restrict__ svh_f16,
    int M, int N, bool apply_relu2)
{
    int m = blockIdx.y;
    int blk = blockIdx.x;
    int lane = threadIdx.x;
    int n0 = blk * 128 + lane * 4;
    if (m >= M || n0 >= N) return;
    ValT* yp = y + (int64_t)m * N + n0;
    float v0, v1, v2, v3;
    if constexpr (std::is_same<ValT, __nv_bfloat16>::value) {
        v0 = __bfloat162float(yp[0]);
        v1 = __bfloat162float(yp[1]);
        v2 = __bfloat162float(yp[2]);
        v3 = __bfloat162float(yp[3]);
    } else {
        float4 f = *reinterpret_cast<const float4*>(yp);
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    }
    ergo_warp_fwht128_f4(v0, v1, v2, v3, lane);
    v0 *= __half2float(__ushort_as_half(svh_f16[n0 + 0]));
    v1 *= __half2float(__ushort_as_half(svh_f16[n0 + 1]));
    v2 *= __half2float(__ushort_as_half(svh_f16[n0 + 2]));
    v3 *= __half2float(__ushort_as_half(svh_f16[n0 + 3]));
    if (apply_relu2) {
        v0 = (v0 > 0.0f) ? (v0 * v0) : 0.0f;
        v1 = (v1 > 0.0f) ? (v1 * v1) : 0.0f;
        v2 = (v2 > 0.0f) ? (v2 * v2) : 0.0f;
        v3 = (v3 > 0.0f) ? (v3 * v3) : 0.0f;
    }
    if constexpr (std::is_same<ValT, __nv_bfloat16>::value) {
        yp[0] = __float2bfloat16(v0);
        yp[1] = __float2bfloat16(v1);
        yp[2] = __float2bfloat16(v2);
        yp[3] = __float2bfloat16(v3);
    } else {
        *reinterpret_cast<float4*>(yp) = make_float4(v0, v1, v2, v3);
    }
}

// MODE: 0 = integer (PARAM = BITS 1..8), 1 = half-integer (PARAM = KA 1..3), 2 = generic (runtime bpb/mask)
template <int MODE, int PARAM>
__global__ void ergo_exl3_gemv_128_kernel(
    const float* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh_f16,
    float* __restrict__ y_f32,
    __nv_bfloat16* __restrict__ y_bf16,
    int M, int N, int K,
    int bpb_rt, int ka_rt, uint32_t mask_rt,
    bool apply_relu2)
{
    __shared__ uint32_t s_tile[8][64];
    __shared__ float s_out[128];

    const int n_blk = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M) return;
    const int n_base = n_blk * 128;
    if (n_base >= N) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tn = n_blk * 8 + warp;
    const int tiles_k = K >> 4;
    const int tiles_n = N >> 4;
    const int nw = (MODE == 0) ? (PARAM * 8) : ((MODE == 1) ? (4 * (2 * PARAM + 1)) : (bpb_rt >> 1));
    const float* xh_row = xh + (int64_t)m * K;

    const int r0 = (lane & 3) * 2;
    const int c0 = lane >> 2;
    const int t_off = lane * 8;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    uint32_t* my_tile = s_tile[warp];
    for (int tk = 0; tk < tiles_k; ++tk) {
        const uint32_t* g_tile = trellis + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * (size_t)nw;
        if (lane < nw) my_tile[lane] = __ldcs(g_tile + lane);
        if (lane + 32 < nw) my_tile[lane + 32] = __ldcs(g_tile + lane + 32);
        __syncwarp();

        float d[8];
        if constexpr (MODE == 0) {
            ergo_dq8_int<PARAM>(my_tile, t_off, d);
        } else if constexpr (MODE == 1) {
            ergo_dq8_half<PARAM>(my_tile, t_off, d);
        } else {
            ergo_dq8_generic(my_tile, t_off, bpb_rt, ka_rt, mask_rt, d);
        }

        const int k_base = tk * 16;
        const float xr0 = xh_row[k_base + r0];
        const float xr1 = xh_row[k_base + r0 + 1];
        const float xr8 = xh_row[k_base + r0 + 8];
        const float xr9 = xh_row[k_base + r0 + 9];

        acc0 = fmaf(xr0, d[0], acc0);
        acc0 = fmaf(xr1, d[1], acc0);
        acc0 = fmaf(xr8, d[2], acc0);
        acc0 = fmaf(xr9, d[3], acc0);

        acc1 = fmaf(xr0, d[4], acc1);
        acc1 = fmaf(xr1, d[5], acc1);
        acc1 = fmaf(xr8, d[6], acc1);
        acc1 = fmaf(xr9, d[7], acc1);
        __syncwarp();
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);

    if ((lane & 3) == 0) {
        s_out[warp * 16 + c0] = acc0;
        s_out[warp * 16 + c0 + 8] = acc1;
    }
    __syncthreads();

    if (warp == 0) {
        const int o0 = lane * 4;
        float v0 = s_out[o0 + 0];
        float v1 = s_out[o0 + 1];
        float v2 = s_out[o0 + 2];
        float v3 = s_out[o0 + 3];
        ergo_warp_fwht128_f4(v0, v1, v2, v3, lane);
        v0 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 0]));
        v1 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 1]));
        v2 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 2]));
        v3 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 3]));
        if (apply_relu2) {
            v0 = (v0 > 0.0f) ? (v0 * v0) : 0.0f;
            v1 = (v1 > 0.0f) ? (v1 * v1) : 0.0f;
            v2 = (v2 > 0.0f) ? (v2 * v2) : 0.0f;
            v3 = (v3 > 0.0f) ? (v3 * v3) : 0.0f;
        }
        if (y_f32) {
            *reinterpret_cast<float4*>(y_f32 + (int64_t)m * N + n_base + o0) = make_float4(v0, v1, v2, v3);
        }
        if (y_bf16) {
            __nv_bfloat16* ob = y_bf16 + (int64_t)m * N + n_base + o0;
            ob[0] = __float2bfloat16(v0);
            ob[1] = __float2bfloat16(v1);
            ob[2] = __float2bfloat16(v2);
            ob[3] = __float2bfloat16(v3);
        }
    }
}

template <int MODE, int PARAM>
__global__ void ergo_exl3_dequant_inner_bf16_kernel(
    const uint32_t* __restrict__ trellis,
    __nv_bfloat16* __restrict__ out_bf16,
    int N, int K,
    int bpb_rt, int ka_rt, uint32_t mask_rt)
{
    __shared__ uint32_t s_tile[64];
    const int tn = blockIdx.x;
    const int tk = blockIdx.y;
    const int tiles_n = N >> 4;
    const int nw = (MODE == 0) ? (PARAM * 8) : ((MODE == 1) ? (4 * (2 * PARAM + 1)) : (bpb_rt >> 1));
    const int lane = threadIdx.x;

    const uint32_t* g_tile = trellis + ((size_t)tk * (size_t)tiles_n + (size_t)tn) * (size_t)nw;
    if (lane < nw) s_tile[lane] = __ldcs(g_tile + lane);
    if (lane + 32 < nw) s_tile[lane + 32] = __ldcs(g_tile + lane + 32);
    __syncwarp();

    float d[8];
    const int t_off = lane * 8;
    if constexpr (MODE == 0) {
        ergo_dq8_int<PARAM>(s_tile, t_off, d);
    } else if constexpr (MODE == 1) {
        ergo_dq8_half<PARAM>(s_tile, t_off, d);
    } else {
        ergo_dq8_generic(s_tile, t_off, bpb_rt, ka_rt, mask_rt, d);
    }

    const int r0 = (lane & 3) * 2;
    const int c0 = lane >> 2;
    const int k_base = tk * 16;
    const int n_base = tn * 16;
    const int n0 = n_base + c0;
    const int n1 = n_base + c0 + 8;

    out_bf16[(int64_t)n0 * K + k_base + r0]     = __float2bfloat16(d[0]);
    out_bf16[(int64_t)n0 * K + k_base + r0 + 1] = __float2bfloat16(d[1]);
    out_bf16[(int64_t)n0 * K + k_base + r0 + 8] = __float2bfloat16(d[2]);
    out_bf16[(int64_t)n0 * K + k_base + r0 + 9] = __float2bfloat16(d[3]);

    out_bf16[(int64_t)n1 * K + k_base + r0]     = __float2bfloat16(d[4]);
    out_bf16[(int64_t)n1 * K + k_base + r0 + 1] = __float2bfloat16(d[5]);
    out_bf16[(int64_t)n1 * K + k_base + r0 + 8] = __float2bfloat16(d[6]);
    out_bf16[(int64_t)n1 * K + k_base + r0 + 9] = __float2bfloat16(d[7]);
}

template <int MODE, int PARAM>
__device__ __forceinline__ void ergo_dq8_h2(const uint32_t* __restrict__ tptr, int t_offset,
                                            uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11) {
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (MODE == 0) {
        constexpr int BITS = PARAM;
        constexpr int words = BITS * 8;
        if constexpr (BITS <= 5) {
            const int e7 = (t_offset + 8) * BITS + 256 * BITS;
            const int e3 = e7 - 4 * BITS;
            {
                const int hi = (e7 - 1) >> 5;
                const int lo = (e7 - (16 + 3 * BITS)) >> 5;
                const uint32_t t = __funnelshift_r(tptr[exl3_wrap_words(hi, words)],
                                                   tptr[exl3_wrap_words(lo, words)],
                                                   static_cast<uint32_t>((-e7) & 31));
                w7 = t & 0xFFFFu;
                w6 = (t >> BITS) & 0xFFFFu;
                w5 = (t >> (2 * BITS)) & 0xFFFFu;
                w4 = (t >> (3 * BITS)) & 0xFFFFu;
            }
            {
                const int hi = (e3 - 1) >> 5;
                const int lo = (e3 - (16 + 3 * BITS)) >> 5;
                const uint32_t t = __funnelshift_r(tptr[exl3_wrap_words(hi, words)],
                                                   tptr[exl3_wrap_words(lo, words)],
                                                   static_cast<uint32_t>((-e3) & 31));
                w3 = t & 0xFFFFu;
                w2 = (t >> BITS) & 0xFFFFu;
                w1 = (t >> (2 * BITS)) & 0xFFFFu;
                w0 = (t >> (3 * BITS)) & 0xFFFFu;
            }
        } else {
            auto extract_pair = [&](int end_hi, uint32_t& out_lo, uint32_t& out_hi) {
                const int hi = (end_hi - 1) >> 5;
                const int lo = (end_hi - (16 + BITS)) >> 5;
                const uint32_t t = __funnelshift_r(tptr[exl3_wrap_words(hi, words)],
                                                   tptr[exl3_wrap_words(lo, words)],
                                                   static_cast<uint32_t>((-end_hi) & 31));
                out_hi = t & 0xFFFFu;
                out_lo = (t >> BITS) & 0xFFFFu;
            };
            const int e7 = (t_offset + 8) * BITS + 256 * BITS;
            extract_pair(e7, w6, w7);
            extract_pair(e7 - 2 * BITS, w4, w5);
            extract_pair(e7 - 4 * BITS, w2, w3);
            extract_pair(e7 - 6 * BITS, w0, w1);
        }
    } else {
        constexpr int KA = PARAM;
        constexpr int bits2 = 2 * KA + 1;
        constexpr int words = 4 * bits2;
        constexpr int gspan = 18 + 3 * KA;
        const int e7 = ((t_offset >> 1) + 4) * bits2 + 128 * bits2;
        const int e3 = e7 - 2 * bits2;
        {
            const int hi = (e7 - 1) >> 5;
            const int lo = (e7 - gspan) >> 5;
            const uint32_t t = __funnelshift_r(tptr[exl3_wrap_words(hi, words)],
                                               tptr[exl3_wrap_words(lo, words)],
                                               static_cast<uint32_t>((-e7) & 31));
            w7 = t & 0xFFFFu;
            w6 = (t >> (KA + 1)) & 0xFFFFu;
            w5 = (t >> (2 * KA + 1)) & 0xFFFFu;
            w4 = (t >> (3 * KA + 2)) & 0xFFFFu;
        }
        {
            const int hi = (e3 - 1) >> 5;
            const int lo = (e3 - gspan) >> 5;
            const uint32_t t = __funnelshift_r(tptr[exl3_wrap_words(hi, words)],
                                               tptr[exl3_wrap_words(lo, words)],
                                               static_cast<uint32_t>((-e3) & 31));
            w3 = t & 0xFFFFu;
            w2 = (t >> (KA + 1)) & 0xFFFFu;
            w1 = (t >> (2 * KA + 1)) & 0xFFFFu;
            w0 = (t >> (3 * KA + 2)) & 0xFFFFu;
        }
    }
    const __half2 h01 = ergo_decode_mul1_pair(w0, w1);
    const __half2 h23 = ergo_decode_mul1_pair(w2, w3);
    const __half2 h45 = ergo_decode_mul1_pair(w4, w5);
    const __half2 h67 = ergo_decode_mul1_pair(w6, w7);
    b00 = *reinterpret_cast<const uint32_t*>(&h01);
    b01 = *reinterpret_cast<const uint32_t*>(&h23);
    b10 = *reinterpret_cast<const uint32_t*>(&h45);
    b11 = *reinterpret_cast<const uint32_t*>(&h67);
}

__device__ __forceinline__ void ergo_mma_m16n8k16_f32_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

template <int MODE, int PARAM, bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void ergo_exl3_gemv_4w_mma_kernel(
    const __half* __restrict__ xh_f16,
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh_f16,
    float* __restrict__ out_sk_or_f32,
    __nv_bfloat16* __restrict__ y_bf16,
    int M, int N, int K, int split_k, bool apply_relu2)
{
    constexpr int nw = (MODE == 0) ? (PARAM * 8) : (4 * (2 * PARAM + 1));
    constexpr int blk_int4 = (8 * nw) >> 2;
    constexpr int N_PASS = (blk_int4 + 31) >> 5;

    const int n_blk = blockIdx.x;
    const int n_base = n_blk * 128;
    if (n_base >= N) return;
    const int sk_id = SPLIT_K ? blockIdx.z : 0;
    const int tiles_n = N >> 4;
    const int tiles_k = K >> 4;
    const int tk_per = SPLIT_K ? ((tiles_k + split_k - 1) / split_k) : tiles_k;
    const int cta_tk0 = sk_id * tk_per;
    const int cta_tk1 = min(tiles_k, cta_tk0 + tk_per);

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int t_off = lane * 8;

    const int cta_ntk = max(0, cta_tk1 - cta_tk0);
    const int w_per = (cta_ntk + 3) >> 2;
    const int w_tk0 = cta_tk0 + warp * w_per;
    const int w_tk1 = min(cta_tk1, w_tk0 + w_per);
    const size_t k_stride_int4 = ((size_t)tiles_n * (size_t)nw) >> 2;

    __shared__ union {
        alignas(16) uint32_t w_smem[4][8 * nw];
        float red_smem[4][128];
    } sm;
    uint32_t* my_w = sm.w_smem[warp];
    int4* my_w4 = reinterpret_cast<int4*>(my_w);

    float c0[8] = {}, c1[8] = {}, c2[8] = {}, c3[8] = {};
    if (w_tk0 < w_tk1) {
        const int4* g_ptr = reinterpret_cast<const int4*>(
            trellis + ((size_t)w_tk0 * (size_t)tiles_n + (size_t)n_blk * 8u) * (size_t)nw);
        int4 cur[N_PASS];
        #pragma unroll
        for (int p = 0; p < N_PASS; ++p) {
            const int idx4 = p * 32 + lane;
            if (idx4 < blk_int4) cur[p] = __ldcs(g_ptr + idx4);
        }
        for (int tk = w_tk0; tk < w_tk1; ++tk) {
            #pragma unroll
            for (int p = 0; p < N_PASS; ++p) {
                const int idx4 = p * 32 + lane;
                if (idx4 < blk_int4) my_w4[idx4] = cur[p];
            }
            __syncwarp();
            g_ptr += k_stride_int4;
            if (tk + 1 < w_tk1) {
                #pragma unroll
                for (int p = 0; p < N_PASS; ++p) {
                    const int idx4 = p * 32 + lane;
                    if (idx4 < blk_int4) cur[p] = __ldcs(g_ptr + idx4);
                }
            }
            uint32_t a0 = 0u, a2 = 0u;
            if (gid < M) {
                const __half* xp = xh_f16 + (size_t)gid * (size_t)K + (tk << 4);
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp + tid * 2));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp + tid * 2 + 8));
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t b00, b01, b10, b11;
                ergo_dq8_h2<MODE, PARAM>(my_w + nt * nw, t_off, b00, b01, b10, b11);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                ergo_mma_m16n8k16_f32_f16(c0[nt], c1[nt], d0, d1, a0, 0u, a2, 0u, b00, b01);
                ergo_mma_m16n8k16_f32_f16(c2[nt], c3[nt], d2, d3, a0, 0u, a2, 0u, b10, b11);
            }
            __syncwarp();
        }
    }
    for (int m = 0; m < M; ++m) {
        __syncthreads();
        if (gid == m) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int no = nt * 16;
                sm.red_smem[warp][no + tid * 2 + 0] = c0[nt];
                sm.red_smem[warp][no + tid * 2 + 1] = c1[nt];
                sm.red_smem[warp][no + 8 + tid * 2 + 0] = c2[nt];
                sm.red_smem[warp][no + 8 + tid * 2 + 1] = c3[nt];
            }
        }
        __syncthreads();
        if (warp == 0) {
            const int o0 = lane * 4;
            float v0 = (sm.red_smem[0][o0 + 0] + sm.red_smem[1][o0 + 0]) + (sm.red_smem[2][o0 + 0] + sm.red_smem[3][o0 + 0]);
            float v1 = (sm.red_smem[0][o0 + 1] + sm.red_smem[1][o0 + 1]) + (sm.red_smem[2][o0 + 1] + sm.red_smem[3][o0 + 1]);
            float v2 = (sm.red_smem[0][o0 + 2] + sm.red_smem[1][o0 + 2]) + (sm.red_smem[2][o0 + 2] + sm.red_smem[3][o0 + 2]);
            float v3 = (sm.red_smem[0][o0 + 3] + sm.red_smem[1][o0 + 3]) + (sm.red_smem[2][o0 + 3] + sm.red_smem[3][o0 + 3]);
            if constexpr (SPLIT_K) {
                *reinterpret_cast<float4*>(out_sk_or_f32 + ((size_t)sk_id * (size_t)M + (size_t)m) * (size_t)N + n_base + o0) =
                    make_float4(v0, v1, v2, v3);
            } else {
                ergo_warp_fwht128_f4(v0, v1, v2, v3, lane);
                v0 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 0]));
                v1 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 1]));
                v2 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 2]));
                v3 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 3]));
                if (apply_relu2) {
                    v0 = (v0 > 0.0f) ? (v0 * v0) : 0.0f;
                    v1 = (v1 > 0.0f) ? (v1 * v1) : 0.0f;
                    v2 = (v2 > 0.0f) ? (v2 * v2) : 0.0f;
                    v3 = (v3 > 0.0f) ? (v3 * v3) : 0.0f;
                }
                if (out_sk_or_f32) {
                    *reinterpret_cast<float4*>(out_sk_or_f32 + (size_t)m * (size_t)N + n_base + o0) = make_float4(v0, v1, v2, v3);
                }
                if (y_bf16) {
                    __nv_bfloat16* ob = y_bf16 + (size_t)m * (size_t)N + n_base + o0;
                    ob[0] = __float2bfloat16(v0);
                    ob[1] = __float2bfloat16(v1);
                    ob[2] = __float2bfloat16(v2);
                    ob[3] = __float2bfloat16(v3);
                }
            }
        }
    }
}

__global__ void ergo_exl3_splitk_reduce_fwht_kernel(
    const float* __restrict__ sk_buf,
    const uint16_t* __restrict__ svh_f16,
    float* __restrict__ y_f32,
    __nv_bfloat16* __restrict__ y_bf16,
    int M, int N, int split_k, bool apply_relu2)
{
    const int n_base = blockIdx.x * 128;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int o0 = lane * 4;
    if (m >= M || n_base + o0 >= N) return;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(sk_buf + ((size_t)s * (size_t)M + (size_t)m) * (size_t)N + n_base + o0);
        v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
    }
    ergo_warp_fwht128_f4(v0, v1, v2, v3, lane);
    v0 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 0]));
    v1 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 1]));
    v2 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 2]));
    v3 *= __half2float(__ushort_as_half(svh_f16[n_base + o0 + 3]));
    if (apply_relu2) {
        v0 = (v0 > 0.0f) ? (v0 * v0) : 0.0f;
        v1 = (v1 > 0.0f) ? (v1 * v1) : 0.0f;
        v2 = (v2 > 0.0f) ? (v2 * v2) : 0.0f;
        v3 = (v3 > 0.0f) ? (v3 * v3) : 0.0f;
    }
    if (y_f32) {
        *reinterpret_cast<float4*>(y_f32 + (size_t)m * (size_t)N + n_base + o0) = make_float4(v0, v1, v2, v3);
    }
    if (y_bf16) {
        __nv_bfloat16* ob = y_bf16 + (size_t)m * (size_t)N + n_base + o0;
        ob[0] = __float2bfloat16(v0);
        ob[1] = __float2bfloat16(v1);
        ob[2] = __float2bfloat16(v2);
        ob[3] = __float2bfloat16(v3);
    }
}

__global__ void ergo_exl3_gather_hadamard128_pre_bf16_to_f16_kernel(
    const __nv_bfloat16* __restrict__ x_table,
    const int32_t* __restrict__ row_ids,
    const uint16_t* __restrict__ suh_f16,
    __half* __restrict__ out_f16,
    int M, int K)
{
    int m = blockIdx.y;
    int blk = blockIdx.x;
    int lane = threadIdx.x;
    int k0 = blk * 128 + lane * 4;
    if (m >= M || k0 >= K) return;
    int src_row = row_ids[m];
    const __nv_bfloat16* xp = x_table + (int64_t)src_row * K + k0;
    float v0 = __bfloat162float(xp[0]) * __half2float(__ushort_as_half(suh_f16[k0 + 0]));
    float v1 = __bfloat162float(xp[1]) * __half2float(__ushort_as_half(suh_f16[k0 + 1]));
    float v2 = __bfloat162float(xp[2]) * __half2float(__ushort_as_half(suh_f16[k0 + 2]));
    float v3 = __bfloat162float(xp[3]) * __half2float(__ushort_as_half(suh_f16[k0 + 3]));
    ergo_warp_fwht128_f4(v0, v1, v2, v3, lane);
    __half* op = out_f16 + (int64_t)m * K + k0;
    op[0] = __float2half(v0);
    op[1] = __float2half(v1);
    op[2] = __float2half(v2);
    op[3] = __float2half(v3);
}

__global__ void ergo_exl3_splitk_reduce_fwht_to_pre_h128_f16_kernel(
    const float* __restrict__ sk_buf,
    const uint16_t* __restrict__ up_svh_f16,
    const uint16_t* __restrict__ dn_suh_f16,
    __half* __restrict__ xh_dn_f16,
    int M, int N, int split_k)
{
    const int n_base = blockIdx.x * 128;
    const int m = blockIdx.y;
    const int lane = threadIdx.x;
    const int o0 = lane * 4;
    if (m >= M || n_base + o0 >= N) return;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(sk_buf + ((size_t)s * (size_t)M + (size_t)m) * (size_t)N + n_base + o0);
        v0 += p.x; v1 += p.y; v2 += p.z; v3 += p.w;
    }
    ergo_warp_fwht128_f4(v0, v1, v2, v3, lane);
    v0 *= __half2float(__ushort_as_half(up_svh_f16[n_base + o0 + 0]));
    v1 *= __half2float(__ushort_as_half(up_svh_f16[n_base + o0 + 1]));
    v2 *= __half2float(__ushort_as_half(up_svh_f16[n_base + o0 + 2]));
    v3 *= __half2float(__ushort_as_half(up_svh_f16[n_base + o0 + 3]));
    v0 = (v0 > 0.0f) ? (v0 * v0) : 0.0f;
    v1 = (v1 > 0.0f) ? (v1 * v1) : 0.0f;
    v2 = (v2 > 0.0f) ? (v2 * v2) : 0.0f;
    v3 = (v3 > 0.0f) ? (v3 * v3) : 0.0f;
    v0 *= __half2float(__ushort_as_half(dn_suh_f16[n_base + o0 + 0]));
    v1 *= __half2float(__ushort_as_half(dn_suh_f16[n_base + o0 + 1]));
    v2 *= __half2float(__ushort_as_half(dn_suh_f16[n_base + o0 + 2]));
    v3 *= __half2float(__ushort_as_half(dn_suh_f16[n_base + o0 + 3]));
    ergo_warp_fwht128_f4(v0, v1, v2, v3, lane);
    __half* op = xh_dn_f16 + (size_t)m * (size_t)N + n_base + o0;
    op[0] = __float2half(v0);
    op[1] = __float2half(v1);
    op[2] = __float2half(v2);
    op[3] = __float2half(v3);
}

static float* ergo_exl3_sk_scratch(size_t need_floats) {
    static constexpr int kMaxDevs = 16;
    static std::mutex mtx;
    static float* ptrs[kMaxDevs] = {};
    static size_t caps[kMaxDevs] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return nullptr;
    std::lock_guard<std::mutex> lk(mtx);
    if (caps[dev] < need_floats) {
        if (ptrs[dev]) cudaFree(ptrs[dev]);
        ptrs[dev] = nullptr;
        caps[dev] = 0;
        if (cudaMalloc(&ptrs[dev], need_floats * sizeof(float)) != cudaSuccess) return nullptr;
        caps[dev] = need_floats;
    }
    return ptrs[dev];
}

static bool can_use_ergo_exl3_4w_mma(int M, int N, int K, uint16_t bpb, const uint8_t* trellis) {
    static const bool enabled = []() {
        const char* ev = std::getenv("WARPGRID_ERGO_EXL3_MMA");
        return !(ev && ev[0] == '0');
    }();
    if (!enabled) return false;
    if (M < 1 || M > 8 || (N & 127) != 0 || (K & 127) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(trellis) & 15u) != 0u) return false;
    switch (bpb) {
        case 16: case 24: case 32: case 40: case 48: case 56:
        case 64: case 80: case 96: case 112: case 128:
            return true;
        default:
            return false;
    }
}

static void dispatch_ergo_exl3_gemv_4w_mma(
    const __half* xh_f16, const uint8_t* trellis, const uint16_t* svh_f16,
    float* y_f32, __nv_bfloat16* y_bf16,
    int M, int N, int K, uint16_t bpb, bool apply_relu2, cudaStream_t stream)
{
    int split_k = 1;
    if (N <= 4096 && (K >> 4) >= 16) split_k = 4;
    else if (N <= 8192 && (K >> 4) >= 12) split_k = 3;

    float* sk_buf = nullptr;
    if (split_k > 1) {
        sk_buf = ergo_exl3_sk_scratch((size_t)split_k * (size_t)M * (size_t)N);
        if (!sk_buf) split_k = 1;
    }
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    dim3 grid(N / 128, 1, split_k);
    dim3 red_grid(N / 128, M);
    auto launch = [&]<int MODE, int PARAM>() {
        if (split_k > 1) {
            ergo_exl3_gemv_4w_mma_kernel<MODE, PARAM, true><<<grid, 128, 0, stream>>>(
                xh_f16, tp, svh_f16, sk_buf, nullptr, M, N, K, split_k, apply_relu2);
            ergo_exl3_splitk_reduce_fwht_kernel<<<red_grid, 32, 0, stream>>>(
                sk_buf, svh_f16, y_f32, y_bf16, M, N, split_k, apply_relu2);
        } else {
            ergo_exl3_gemv_4w_mma_kernel<MODE, PARAM, false><<<grid, 128, 0, stream>>>(
                xh_f16, tp, svh_f16, y_f32, y_bf16, M, N, K, 1, apply_relu2);
        }
    };
    switch (bpb) {
        case 16:  launch.template operator()<0, 1>(); break;
        case 24:  launch.template operator()<1, 1>(); break;
        case 32:  launch.template operator()<0, 2>(); break;
        case 40:  launch.template operator()<1, 2>(); break;
        case 48:  launch.template operator()<0, 3>(); break;
        case 56:  launch.template operator()<1, 3>(); break;
        case 64:  launch.template operator()<0, 4>(); break;
        case 80:  launch.template operator()<0, 5>(); break;
        case 96:  launch.template operator()<0, 6>(); break;
        case 112: launch.template operator()<0, 7>(); break;
        case 128: launch.template operator()<0, 8>(); break;
        default: break;
    }
}

static void dispatch_ergo_exl3_gemv(
    const float* xh, const uint8_t* trellis, const uint16_t* svh_f16,
    float* y_f32, __nv_bfloat16* y_bf16,
    int M, int N, int K, uint16_t bpb, bool apply_relu2, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(N / 128, M);
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    switch (bpb) {
        case 16:  ergo_exl3_gemv_128_kernel<0, 1><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 16, 1, 0u, apply_relu2); break;
        case 24:  ergo_exl3_gemv_128_kernel<1, 1><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 24, 1, 0xAAAAu, apply_relu2); break;
        case 32:  ergo_exl3_gemv_128_kernel<0, 2><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 32, 2, 0u, apply_relu2); break;
        case 40:  ergo_exl3_gemv_128_kernel<1, 2><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 40, 2, 0xAAAAu, apply_relu2); break;
        case 48:  ergo_exl3_gemv_128_kernel<0, 3><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 48, 3, 0u, apply_relu2); break;
        case 56:  ergo_exl3_gemv_128_kernel<1, 3><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 56, 3, 0xAAAAu, apply_relu2); break;
        case 64:  ergo_exl3_gemv_128_kernel<0, 4><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 64, 4, 0u, apply_relu2); break;
        case 80:  ergo_exl3_gemv_128_kernel<0, 5><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 80, 5, 0u, apply_relu2); break;
        case 96:  ergo_exl3_gemv_128_kernel<0, 6><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 96, 6, 0u, apply_relu2); break;
        case 112: ergo_exl3_gemv_128_kernel<0, 7><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 112, 7, 0u, apply_relu2); break;
        case 128: ergo_exl3_gemv_128_kernel<0, 8><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, 128, 8, 0u, apply_relu2); break;
        default: {
            const int ka = (int)(bpb >> 4);
            const uint32_t mask = ErgoExl3Spec::frac_mask_for_bpb(bpb);
            ergo_exl3_gemv_128_kernel<2, 0><<<grid, 256, 0, stream>>>(xh, tp, svh_f16, y_f32, y_bf16, M, N, K, (int)bpb, ka, mask, apply_relu2);
            break;
        }
    }
}

} // namespace

void ergo_bf16_to_f32(const __nv_bfloat16* src, float* dst, int64_t n, cudaStream_t stream) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(int)((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
}

void ergo_exl3_hadamard128_pre_bf16_to_bf16(
    const __nv_bfloat16* x, const uint16_t* suh_f16, __nv_bfloat16* out_bf16,
    int M, int K, cudaStream_t stream)
{
    if (M <= 0 || K <= 0) return;
    dim3 grid(K / 128, M);
    ergo_exl3_hadamard128_pre_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 32, 0, stream>>>(x, suh_f16, out_bf16, M, K);
}

void ergo_exl3_hadamard128_post_svh_bf16(
    __nv_bfloat16* y, const uint16_t* svh_f16, int M, int N, bool apply_relu2, cudaStream_t stream)
{
    if (M <= 0 || N <= 0) return;
    dim3 grid(N / 128, M);
    ergo_exl3_hadamard128_post_svh_kernel<__nv_bfloat16><<<grid, 32, 0, stream>>>(y, svh_f16, M, N, apply_relu2);
}

void ergo_exl3_hadamard128_post_svh_f32(
    float* y, const uint16_t* svh_f16, int M, int N, cudaStream_t stream)
{
    if (M <= 0 || N <= 0) return;
    dim3 grid(N / 128, M);
    ergo_exl3_hadamard128_post_svh_kernel<float><<<grid, 32, 0, stream>>>(y, svh_f16, M, N, false);
}

void ergo_exl3_dequant_inner_bf16(
    const uint8_t* trellis, uint16_t bpb, int N, int K, __nv_bfloat16* out_bf16, cudaStream_t stream)
{
    if (N <= 0 || K <= 0) return;
    dim3 grid(N >> 4, K >> 4);
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    switch (bpb) {
        case 16:  ergo_exl3_dequant_inner_bf16_kernel<0, 1><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 16, 1, 0u); break;
        case 24:  ergo_exl3_dequant_inner_bf16_kernel<1, 1><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 24, 1, 0xAAAAu); break;
        case 32:  ergo_exl3_dequant_inner_bf16_kernel<0, 2><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 32, 2, 0u); break;
        case 40:  ergo_exl3_dequant_inner_bf16_kernel<1, 2><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 40, 2, 0xAAAAu); break;
        case 48:  ergo_exl3_dequant_inner_bf16_kernel<0, 3><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 48, 3, 0u); break;
        case 56:  ergo_exl3_dequant_inner_bf16_kernel<1, 3><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 56, 3, 0xAAAAu); break;
        case 64:  ergo_exl3_dequant_inner_bf16_kernel<0, 4><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 64, 4, 0u); break;
        case 80:  ergo_exl3_dequant_inner_bf16_kernel<0, 5><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 80, 5, 0u); break;
        case 96:  ergo_exl3_dequant_inner_bf16_kernel<0, 6><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 96, 6, 0u); break;
        case 112: ergo_exl3_dequant_inner_bf16_kernel<0, 7><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 112, 7, 0u); break;
        case 128: ergo_exl3_dequant_inner_bf16_kernel<0, 8><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, 128, 8, 0u); break;
        default: {
            const int ka = (int)(bpb >> 4);
            const uint32_t mask = ErgoExl3Spec::frac_mask_for_bpb(bpb);
            ergo_exl3_dequant_inner_bf16_kernel<2, 0><<<grid, 32, 0, stream>>>(tp, out_bf16, N, K, (int)bpb, ka, mask);
            break;
        }
    }
}

void ergo_exl3_gemv_bf16_in(
    const __nv_bfloat16* x_bf16, const uint8_t* trellis,
    const uint16_t* suh_f16, const uint16_t* svh_f16,
    float* xh_scratch, float* y_f32, __nv_bfloat16* y_bf16,
    int M, int N, int K, uint16_t bpb, bool apply_relu2, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 pre_grid(K / 128, M);
    if (can_use_ergo_exl3_4w_mma(M, N, K, bpb, trellis)) {
        __half* xh_f16 = reinterpret_cast<__half*>(xh_scratch);
        ergo_exl3_hadamard128_pre_kernel<__nv_bfloat16, __half><<<pre_grid, 32, 0, stream>>>(x_bf16, suh_f16, xh_f16, M, K);
        dispatch_ergo_exl3_gemv_4w_mma(xh_f16, trellis, svh_f16, y_f32, y_bf16, M, N, K, bpb, apply_relu2, stream);
        return;
    }
    ergo_exl3_hadamard128_pre_kernel<__nv_bfloat16, float><<<pre_grid, 32, 0, stream>>>(x_bf16, suh_f16, xh_scratch, M, K);
    dispatch_ergo_exl3_gemv(xh_scratch, trellis, svh_f16, y_f32, y_bf16, M, N, K, bpb, apply_relu2, stream);
}

void ergo_exl3_gemv_f32_in(
    const float* x_f32, const uint8_t* trellis,
    const uint16_t* suh_f16, const uint16_t* svh_f16,
    float* xh_scratch, float* y_f32,
    int M, int N, int K, uint16_t bpb, bool apply_relu2, cudaStream_t stream)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 pre_grid(K / 128, M);
    if (can_use_ergo_exl3_4w_mma(M, N, K, bpb, trellis)) {
        __half* xh_f16 = reinterpret_cast<__half*>(xh_scratch);
        ergo_exl3_hadamard128_pre_kernel<float, __half><<<pre_grid, 32, 0, stream>>>(x_f32, suh_f16, xh_f16, M, K);
        dispatch_ergo_exl3_gemv_4w_mma(xh_f16, trellis, svh_f16, y_f32, nullptr, M, N, K, bpb, apply_relu2, stream);
        return;
    }
    ergo_exl3_hadamard128_pre_kernel<float, float><<<pre_grid, 32, 0, stream>>>(x_f32, suh_f16, xh_scratch, M, K);
    dispatch_ergo_exl3_gemv(xh_scratch, trellis, svh_f16, y_f32, nullptr, M, N, K, bpb, apply_relu2, stream);
}

bool ergo_exl3_expert_fused_mma(
    const __nv_bfloat16* x_bf16_or_table,
    const int32_t* row_ids_or_null,
    const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint16_t up_bpb,
    const uint8_t* dn_trellis, const uint16_t* dn_suh, const uint16_t* dn_svh, uint16_t dn_bpb,
    float* xh_scratch, float* out_f32,
    int M, int I_moe, int D, cudaStream_t stream)
{
    if (!can_use_ergo_exl3_4w_mma(M, I_moe, D, up_bpb, up_trellis) ||
        !can_use_ergo_exl3_4w_mma(M, D, I_moe, dn_bpb, dn_trellis)) {
        return false;
    }
    int up_sk = 1;
    if (I_moe <= 4096 && (D >> 4) >= 16) up_sk = 4;
    else if (I_moe <= 8192 && (D >> 4) >= 12) up_sk = 3;
    if (up_sk <= 1) return false;
    float* sk_buf = ergo_exl3_sk_scratch((size_t)up_sk * (size_t)M * (size_t)I_moe);
    if (!sk_buf) return false;

    __half* xh_f16 = reinterpret_cast<__half*>(xh_scratch);
    dim3 pre_grid(D / 128, M);
    if (row_ids_or_null) {
        ergo_exl3_gather_hadamard128_pre_bf16_to_f16_kernel<<<pre_grid, 32, 0, stream>>>(
            x_bf16_or_table, row_ids_or_null, up_suh, xh_f16, M, D);
    } else {
        ergo_exl3_hadamard128_pre_kernel<__nv_bfloat16, __half><<<pre_grid, 32, 0, stream>>>(
            x_bf16_or_table, up_suh, xh_f16, M, D);
    }

    const uint32_t* up_tp = reinterpret_cast<const uint32_t*>(up_trellis);
    dim3 up_grid(I_moe / 128, 1, up_sk);
    auto launch_up = [&]<int MODE, int PARAM>() {
        ergo_exl3_gemv_4w_mma_kernel<MODE, PARAM, true><<<up_grid, 128, 0, stream>>>(
            xh_f16, up_tp, up_svh, sk_buf, nullptr, M, I_moe, D, up_sk, true);
    };
    switch (up_bpb) {
        case 16:  launch_up.template operator()<0, 1>(); break;
        case 24:  launch_up.template operator()<1, 1>(); break;
        case 32:  launch_up.template operator()<0, 2>(); break;
        case 40:  launch_up.template operator()<1, 2>(); break;
        case 48:  launch_up.template operator()<0, 3>(); break;
        case 56:  launch_up.template operator()<1, 3>(); break;
        case 64:  launch_up.template operator()<0, 4>(); break;
        case 80:  launch_up.template operator()<0, 5>(); break;
        case 96:  launch_up.template operator()<0, 6>(); break;
        case 112: launch_up.template operator()<0, 7>(); break;
        case 128: launch_up.template operator()<0, 8>(); break;
        default: return false;
    }

    dim3 bridge_grid(I_moe / 128, M);
    ergo_exl3_splitk_reduce_fwht_to_pre_h128_f16_kernel<<<bridge_grid, 32, 0, stream>>>(
        sk_buf, up_svh, dn_suh, xh_f16, M, I_moe, up_sk);

    dispatch_ergo_exl3_gemv_4w_mma(
        xh_f16, dn_trellis, dn_svh, out_f32, nullptr, M, D, I_moe, dn_bpb, false, stream);
    return true;
}

__global__ static void ergo_transpose_bf16_kernel(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, int rows, int cols) {
    __shared__ __nv_bfloat16 tile[32][33];
    int x = blockIdx.x * 32 + threadIdx.x;
    int y = blockIdx.y * 32 + threadIdx.y;
    if (x < cols && y < rows) {
        tile[threadIdx.y][threadIdx.x] = src[(size_t)y * cols + x];
    }
    __syncthreads();
    int ox = blockIdx.y * 32 + threadIdx.x;
    int oy = blockIdx.x * 32 + threadIdx.y;
    if (ox < rows && oy < cols) {
        dst[(size_t)oy * rows + ox] = tile[threadIdx.x][threadIdx.y];
    }
}

void ergo_transpose_bf16(
    const __nv_bfloat16* src, __nv_bfloat16* dst, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    dim3 block(32, 32);
    dim3 grid((cols + 31) / 32, (rows + 31) / 32);
    ergo_transpose_bf16_kernel<<<grid, block, 0, stream>>>(src, dst, rows, cols);
}

__global__ static void ergo_gather_chunk_rows_bf16_kernel(
    const __nv_bfloat16* __restrict__ chunk,
    const int32_t* __restrict__ hot_map,
    int draft_vocab, int row_start, int chunk_rows,
    __nv_bfloat16* __restrict__ out, int D) {
    int i = blockIdx.x;
    if (i >= draft_vocab) return;
    int target_row = hot_map[i];
    int rel = target_row - row_start;
    if (rel < 0 || rel >= chunk_rows) return;
    const uint4* src4 = reinterpret_cast<const uint4*>(chunk + (size_t)rel * D);
    uint4* dst4 = reinterpret_cast<uint4*>(out + (size_t)i * D);
    int D8 = D >> 3;
    for (int j = threadIdx.x; j < D8; j += blockDim.x) {
        dst4[j] = src4[j];
    }
}

void ergo_gather_chunk_rows_bf16(
    const __nv_bfloat16* chunk, const int32_t* d_hot_map,
    int draft_vocab, int row_start, int chunk_rows,
    __nv_bfloat16* d_out, int D, cudaStream_t stream) {
    if (draft_vocab <= 0 || chunk_rows <= 0 || D <= 0) return;
    ergo_gather_chunk_rows_bf16_kernel<<<draft_vocab, 256, 0, stream>>>(
        chunk, d_hot_map, draft_vocab, row_start, chunk_rows, d_out, D);
}

}
