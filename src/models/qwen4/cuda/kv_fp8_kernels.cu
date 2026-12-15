#include "models/qwen4/cuda/kv_fp8_kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <float.h>
#include <math.h>

namespace ink {
namespace {

static constexpr int kQ4Fp8SplitK = 8;
static constexpr float kFp8E4M3MaxInv = 1.0f / 448.0f;
static constexpr float kFp8MinScale = 1e-12f;

__device__ __forceinline__ float q4_fp8_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint8_t q4_f32_to_fp8_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float q4_fp8_e4m3_to_f32(uint8_t raw) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float2 q4_fp8x2_e4m3_to_f32x2(uint16_t raw2) {
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(raw2), __NV_E4M3);
    __half2 h2(hr);
    return __half22float2(h2);
}

__device__ __forceinline__ float q4_fp8_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float q4_fp8_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float q4_fp8_block_sum(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = q4_fp8_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = q4_fp8_warp_sum(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float q4_fp8_block_max(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nwarps = (blockDim.x + 31) >> 5;
    v = q4_fp8_warp_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < nwarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) out = q4_fp8_warp_max(out);
    if (threadIdx.x == 0) smem[0] = out;
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void q4_fp8_apply_rope_pair(
    float& x0, float& x1, int pair_idx, int pos, int rotary_dim, float rope_theta) {
    // Use __powf / range-reduced __sincosf to avoid libdevice slowpath stack frames
    // while keeping full precision for large positions (up to 128K+).
    float freq = exp2f((-2.0f * (float)pair_idx / (float)rotary_dim) * __log2f(rope_theta));
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647693;
    double ang = (double)pos * (double)freq;
    double red = ang - rint(ang * kInvTwoPi) * kTwoPi;
    float s, c;
    __sincosf((float)red, &s, &c);
    float r0 = x0 * c - x1 * s;
    float r1 = x1 * c + x0 * s;
    x0 = r0;
    x1 = r1;
}

// Compute dot product of 8 FP32 Q elements with 8 FP8 E4M3 elements packed in a uint2
__device__ __forceinline__ float q4_fp8_dot8(const float q_reg[8], uint2 kv) {
    float2 k0 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(kv.x & 0xFFFFu));
    float2 k1 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(kv.x >> 16));
    float2 k2 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(kv.y & 0xFFFFu));
    float2 k3 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(kv.y >> 16));
    float dot = q_reg[0] * k0.x;
    dot = fmaf(q_reg[1], k0.y, dot);
    dot = fmaf(q_reg[2], k1.x, dot);
    dot = fmaf(q_reg[3], k1.y, dot);
    dot = fmaf(q_reg[4], k2.x, dot);
    dot = fmaf(q_reg[5], k2.y, dot);
    dot = fmaf(q_reg[6], k3.x, dot);
    dot = fmaf(q_reg[7], k3.y, dot);
    return dot;
}

// Accumulate acc[0..7] += pv * dequant(vv[0..7]) where vv holds 8 FP8 E4M3 elements
__device__ __forceinline__ void q4_fp8_acc8(float acc[8], float pv, uint2 vv) {
    float2 v0 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(vv.x & 0xFFFFu));
    float2 v1 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(vv.x >> 16));
    float2 v2 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(vv.y & 0xFFFFu));
    float2 v3 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(vv.y >> 16));
    acc[0] = fmaf(pv, v0.x, acc[0]);
    acc[1] = fmaf(pv, v0.y, acc[1]);
    acc[2] = fmaf(pv, v1.x, acc[2]);
    acc[3] = fmaf(pv, v1.y, acc[3]);
    acc[4] = fmaf(pv, v2.x, acc[4]);
    acc[5] = fmaf(pv, v2.y, acc[5]);
    acc[6] = fmaf(pv, v3.x, acc[6]);
    acc[7] = fmaf(pv, v3.y, acc[7]);
}

// Convert 16 FP8 E4M3 bytes (1 uint4) into 16 BF16 elements (2 uint4s), optionally scaled
__device__ __forceinline__ void q4_fp8x16_to_bf16x16_scaled(
    uint4 raw16, float sc, uint4& out_lo, uint4& out_hi) {
    __nv_bfloat162* blo = reinterpret_cast<__nv_bfloat162*>(&out_lo);
    __nv_bfloat162* bhi = reinterpret_cast<__nv_bfloat162*>(&out_hi);

    float2 f0 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw16.x & 0xFFFFu));
    float2 f1 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw16.x >> 16));
    float2 f2 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw16.y & 0xFFFFu));
    float2 f3 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw16.y >> 16));
    blo[0] = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
    blo[1] = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
    blo[2] = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
    blo[3] = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);

    float2 f4 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw16.z & 0xFFFFu));
    float2 f5 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw16.z >> 16));
    float2 f6 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw16.w & 0xFFFFu));
    float2 f7 = q4_fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw16.w >> 16));
    bhi[0] = __floats2bfloat162_rn(f4.x * sc, f4.y * sc);
    bhi[1] = __floats2bfloat162_rn(f5.x * sc, f5.y * sc);
    bhi[2] = __floats2bfloat162_rn(f6.x * sc, f6.y * sc);
    bhi[3] = __floats2bfloat162_rn(f7.x * sc, f7.y * sc);
}

// ===========================================================================
// 1. WRITE KERNELS: Q/K prep + partial RoPE + dynamic FP8 E4M3 K/V cache write
// ===========================================================================

__device__ __forceinline__ void q4_fp8_prep_kv_body(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    int tok_idx, int h, int d, int pos,
    int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps,
    float* smem, float* s_buf) {
    if (h < Hq) {
        size_t in_base = ((size_t)tok_idx * Hq + h) * (2 * head_dim);
        size_t out_base = ((size_t)tok_idx * Hq + h) * head_dim;
        float qv = __bfloat162float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + head_dim + d];
        float ss = q4_fp8_block_sum(qv * qv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_fp8_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            q_out[out_base + d] = __float2bfloat16(x0);
            q_out[out_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            q_out[out_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else {
        int kh = h - Hq;
        size_t in_base = ((size_t)tok_idx * Hkv + kh) * head_dim;
        size_t scale_idx = (size_t)pos * Hkv + kh;
        size_t cache_base = scale_idx * head_dim;

        // 1. Dynamic per-head-token FP8 E4M3 quantization of V
        float vv = __bfloat162float(v_in[in_base + d]);
        float v_max = q4_fp8_block_max(fabsf(vv), smem);
        float v_sc = fmaxf(v_max * kFp8E4M3MaxInv, kFp8MinScale);
        float v_inv = 1.0f / v_sc;
        if (d == 0) v_scale[scale_idx] = v_sc;
        v_cache_fp8[cache_base + d] = q4_f32_to_fp8_e4m3(vv * v_inv);

        // 2. K-norm (1+w) + partial RoPE + dynamic per-head-token FP8 E4M3 quantization of K
        float kv = __bfloat162float(k_in[in_base + d]);
        float ss = q4_fp8_block_sum(kv * kv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = kv * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_fp8_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            s_buf[d] = x0;
            s_buf[d + half_r] = x1;
        }
        __syncthreads();
        float kf = s_buf[d];
        float k_max = q4_fp8_block_max(fabsf(kf), smem);
        float k_sc = fmaxf(k_max * kFp8E4M3MaxInv, kFp8MinScale);
        float k_inv = 1.0f / k_sc;
        if (d == 0) k_scale[scale_idx] = k_sc;
        k_cache_fp8[cache_base + d] = q4_f32_to_fp8_e4m3(kf * k_inv);
    }
}

__global__ void qwen4_attn_qk_prep_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    q4_fp8_prep_kv_body(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        k_cache_fp8, v_cache_fp8, k_scale, v_scale,
        t, h, d, pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps, smem, s_buf);
}

__global__ void qwen4_attn_qk_prep_decode_fp8_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int pos = *d_pos;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    q4_fp8_prep_kv_body(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        k_cache_fp8, v_cache_fp8, k_scale, v_scale,
        0, h, d, pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps, smem, s_buf);
}

__global__ void qwen4_attn_qk_prep_fp8_dpos_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale,
    float* __restrict__ v_scale,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = (*d_pos) + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    q4_fp8_prep_kv_body(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        k_cache_fp8, v_cache_fp8, k_scale, v_scale,
        t, h, d, pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps, smem, s_buf);
}

__global__ void qwen4_attn_qk_prep_batch_fp8_kernel(
    const __nv_bfloat16* __restrict__ q_proj_out,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ gate_out,
    uint8_t* const* __restrict__ d_k_caches_fp8,
    uint8_t* const* __restrict__ d_v_caches_fp8,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    q4_fp8_prep_kv_body(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        (h >= Hq) ? d_k_caches_fp8[b] : nullptr,
        (h >= Hq) ? d_v_caches_fp8[b] : nullptr,
        (h >= Hq) ? d_k_scales[b] : nullptr,
        (h >= Hq) ? d_v_scales[b] : nullptr,
        gt, h, d, pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps, smem, s_buf);
}

// ===========================================================================
// 2. SELF-CONTAINED QSA GROUP SCORING & TOP-K KERNELS (exact match to BF16)
// ===========================================================================

__global__ void qwen4_fp8_qsa_score_groups_wmma_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    float* __restrict__ scores,
    int T, int start_pos, int num_groups_stride, int compress_ratio) {
    using namespace nvcuda;
    int g0 = blockIdx.x * 16;
    int t0 = blockIdx.y * 4;
    int lane = threadIdx.x;

    __shared__ __nv_bfloat16 s_Q[16 * 128];
    __shared__ __nv_bfloat16 s_K[16 * 128];
    __shared__ float s_S[16 * 16];

    int t_valid = min(4, T - t0);
    int g_valid = min(16, num_groups_stride - g0);
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int u = step * 32 + lane;
        int r = u >> 4;
        int d8 = u & 15;
        int dt = r >> 2;
        uint4* dst = reinterpret_cast<uint4*>(s_Q + r * 128 + d8 * 8);
        if (dt < t_valid) {
            *dst = *reinterpret_cast<const uint4*>(idx_q + ((size_t)(t0 + dt) * 4 + (r & 3)) * 128 + d8 * 8);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int u = step * 32 + lane;
        int r = u >> 4;
        int d8 = u & 15;
        uint4* dst = reinterpret_cast<uint4*>(s_K + r * 128 + d8 * 8);
        if (r < g_valid) {
            *dst = *reinterpret_cast<const uint4*>(comp_k_cache + (size_t)(g0 + r) * 128 + d8 * 8);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    __syncwarp();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    #pragma unroll
    for (int k = 0; k < 128; k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> qa;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> kb;
        wmma::load_matrix_sync(qa, s_Q + k, 128);
        wmma::load_matrix_sync(kb, s_K + k, 128);
        wmma::mma_sync(acc, qa, kb, acc);
    }
    wmma::store_matrix_sync(s_S, acc, 16, wmma::mem_row_major);
    __syncwarp();

    const float scale = 0.08838834764831845f;
    for (int idx = lane; idx < 64; idx += 32) {
        int dt = idx >> 4;
        int dg = idx & 15;
        int t = t0 + dt;
        int g = g0 + dg;
        if (t < T && g < num_groups_stride) {
            int complete_groups = (start_pos + t + 1) / compress_ratio;
            if (g >= complete_groups) {
                scores[(size_t)t * num_groups_stride + g] = -FLT_MAX;
            } else {
                float sum = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float v = s_S[(dt * 4 + h) * 16 + dg];
                    if (v > 0.0f) sum += v;
                }
                scores[(size_t)t * num_groups_stride + g] = sum * scale;
            }
        }
    }
}

__global__ void qwen4_fp8_qsa_score_groups_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    float* __restrict__ scores,
    int T, int start_pos, int num_groups_stride, int idx_heads, int idx_dim, int compress_ratio) {
    int t = blockIdx.y;
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    int pos = start_pos + t;
    int complete_groups = (pos + 1) / compress_ratio;
    if (g >= num_groups_stride) return;
    if (g >= complete_groups) {
        scores[(size_t)t * num_groups_stride + g] = -FLT_MAX;
        return;
    }
    const uint4* ck4 = reinterpret_cast<const uint4*>(comp_k_cache + (size_t)g * idx_dim);
    int d8 = idx_dim / 8;
    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4* iq4 = reinterpret_cast<const uint4*>(idx_q + ((size_t)t * idx_heads + h) * idx_dim);
        float dot = 0.0f;
        for (int i = 0; i < d8; ++i) {
            uint4 qv = iq4[i];
            uint4 kv = ck4[i];
            const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
            const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 qf = __bfloat1622float2(qb[j]);
                float2 kf = __bfloat1622float2(kb[j]);
                dot += qf.x * kf.x + qf.y * kf.y;
            }
        }
        if (dot > 0.0f) total += dot;
    }
    scores[(size_t)t * num_groups_stride + g] = total * rsqrtf((float)idx_dim);
}

__device__ __forceinline__ void q4_fp8_qsa_topk_row(
    const float* __restrict__ row,
    int32_t* __restrict__ out,
    int complete_groups, int group_budget) {
    if (complete_groups <= group_budget) {
        for (int i = threadIdx.x; i < group_budget; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int sink_groups = min(4, complete_groups);
    const int local_start = max(sink_groups, complete_groups - 16);
    const int reserved = sink_groups + (complete_groups - local_start);
    const int rem_budget = max(0, group_budget - reserved);

    float local_min = FLT_MAX, local_max = -FLT_MAX;
    for (int g = sink_groups + threadIdx.x; g < local_start; g += blockDim.x) {
        float v = row[g];
        if (v < local_min) local_min = v;
        if (v > local_max) local_max = v;
    }
    s_val[threadIdx.x] = local_min;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] < s_val[threadIdx.x]) s_val[threadIdx.x] = s_val[threadIdx.x + s];
        __syncthreads();
    }
    float lo = s_val[0];
    __syncthreads();
    s_val[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && s_val[threadIdx.x + s] > s_val[threadIdx.x]) s_val[threadIdx.x] = s_val[threadIdx.x + s];
        __syncthreads();
    }
    float hi = s_val[0];
    __syncthreads();

    for (int it = 0; it < 24; ++it) {
        float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int g = sink_groups + threadIdx.x; g < local_start; g += blockDim.x) {
            if (row[g] >= mid) ++cnt;
        }
        s_idx[threadIdx.x] = cnt;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s) s_idx[threadIdx.x] += s_idx[threadIdx.x + s];
            __syncthreads();
        }
        if (s_idx[0] >= rem_budget) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    float thresh = lo;

    __shared__ int32_t s_wp;
    __shared__ int32_t s_warp_cnt[8];
    __shared__ int32_t s_warp_off[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    for (int g = tid; g < sink_groups; g += blockDim.x) {
        if (g < group_budget) out[g] = g;
    }
    const int local_cnt = complete_groups - local_start;
    for (int i = tid; i < local_cnt; i += blockDim.x) {
        int dst = sink_groups + i;
        if (dst < group_budget) out[dst] = local_start + i;
    }
    if (tid == 0) s_wp = min(group_budget, reserved);
    __syncthreads();

    auto select_pass = [&](bool gt_mode) {
        if (s_wp >= group_budget) return;
        for (int chunk_hi = local_start - 1; chunk_hi >= sink_groups; chunk_hi -= 256) {
            int g = chunk_hi - tid;
            bool hit = (g >= sink_groups) && (gt_mode ? (row[g] > thresh) : (row[g] == thresh));
            uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
            int in_warp_off = __popc(mask & ((1u << lane) - 1u));
            if (lane == 0) s_warp_cnt[wid] = __popc(mask);
            __syncthreads();
            if (tid == 0) {
                int sum = 0;
                for (int w = 0; w < 8; ++w) {
                    s_warp_off[w] = sum;
                    sum += s_warp_cnt[w];
                }
                s_warp_cnt[0] = sum;
            }
            __syncthreads();
            int base_wp = s_wp;
            if (hit) {
                int dst = base_wp + s_warp_off[wid] + in_warp_off;
                if (dst < group_budget) out[dst] = g;
            }
            __syncthreads();
            if (tid == 0) s_wp = min(group_budget, base_wp + s_warp_cnt[0]);
            __syncthreads();
            if (s_wp >= group_budget) break;
        }
    };
    select_pass(true);
    select_pass(false);
    for (int i = s_wp + tid; i < group_budget; i += blockDim.x) {
        out[i] = -1;
    }
}

__global__ void qwen4_fp8_qsa_topk_groups_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups,
    int T, int start_pos, int num_groups_stride, int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int pos = start_pos + t;
    int complete_groups = (pos + 1) / compress_ratio;
    q4_fp8_qsa_topk_row(
        scores + (size_t)t * num_groups_stride,
        selected_groups + (size_t)t * group_budget,
        complete_groups, group_budget);
}

__global__ void qwen4_fp8_qsa_score_groups_dpos_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const __nv_bfloat16* __restrict__ comp_k_cache,
    float* __restrict__ scores,
    int T, const int32_t* __restrict__ d_pos, int max_groups_stride,
    int idx_heads, int idx_dim, int compress_ratio, int budget) {
    int start_pos = *d_pos;
    if (start_pos + T <= budget) return;
    int t = blockIdx.y;
    int pos = start_pos + t;
    if (pos + 1 <= budget) return;
    int complete_groups = (pos + 1) / compress_ratio;
    int d8 = idx_dim / 8;
    float inv_sqrt = rsqrtf((float)idx_dim);
    int g_stride = gridDim.x * blockDim.x;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < complete_groups; g += g_stride) {
        const uint4* ck4 = reinterpret_cast<const uint4*>(comp_k_cache + (size_t)g * idx_dim);
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const uint4* iq4 = reinterpret_cast<const uint4*>(idx_q + ((size_t)t * idx_heads + h) * idx_dim);
            float dot = 0.0f;
            for (int i = 0; i < d8; ++i) {
                uint4 qv = iq4[i];
                uint4 kv = ck4[i];
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 qf = __bfloat1622float2(qb[j]);
                    float2 kf = __bfloat1622float2(kb[j]);
                    dot += qf.x * kf.x + qf.y * kf.y;
                }
            }
            if (dot > 0.0f) total += dot;
        }
        scores[(size_t)t * max_groups_stride + g] = total * inv_sqrt;
    }
}

__global__ void qwen4_fp8_qsa_topk_groups_dpos_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups,
    int T, const int32_t* __restrict__ d_pos, int max_groups_stride,
    int compress_ratio, int group_budget, int budget) {
    int start_pos = *d_pos;
    if (start_pos + T <= budget) return;
    int t = blockIdx.x;
    int pos = start_pos + t;
    if (pos + 1 <= budget) return;
    int complete_groups = (pos + 1) / compress_ratio;
    q4_fp8_qsa_topk_row(
        scores + (size_t)t * max_groups_stride,
        selected_groups + (size_t)t * group_budget,
        complete_groups, group_budget);
}

__global__ void qwen4_fp8_qsa_score_groups_batch_hw128_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    __nv_bfloat16* const* __restrict__ d_comp_ks,
    float* __restrict__ scores,
    int L, const int32_t* __restrict__ d_positions, int max_groups_stride,
    int idx_heads, int compress_ratio, int budget) {
    int b = blockIdx.y;
    int start_pos = d_positions[b];
    if (start_pos + L <= budget) return;
    int max_pos = start_pos + L - 1;
    int max_complete_groups = (max_pos + 1) / compress_ratio;
    const __nv_bfloat16* comp_k_cache = d_comp_ks[b];

    extern __shared__ __nv_bfloat16 s_idx_q[];
    int total_u4 = L * idx_heads * 16;
    const uint4* g_iq4 = reinterpret_cast<const uint4*>(idx_q + (size_t)(b * L) * idx_heads * 128);
    uint4* s_iq4 = reinterpret_cast<uint4*>(s_idx_q);
    for (int i = threadIdx.x; i < total_u4; i += blockDim.x) {
        s_iq4[i] = g_iq4[i];
    }
    __syncthreads();

    int hw = threadIdx.x >> 4;
    int lane = threadIdx.x & 15;
    unsigned hw_mask = (threadIdx.x & 16) ? 0xFFFF0000u : 0x0000FFFFu;
    int g_stride = gridDim.x * 16;
    float inv_sqrt = rsqrtf(128.0f);

    for (int g = blockIdx.x * 16 + hw; g < max_complete_groups; g += g_stride) {
        uint4 kv = __ldg(reinterpret_cast<const uint4*>(comp_k_cache + (size_t)g * 128 + lane * 8));
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
        float kf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(kb[j]);
            kf[2 * j]     = f.x;
            kf[2 * j + 1] = f.y;
        }
        for (int t = 0; t < L; ++t) {
            int pos = start_pos + t;
            if (pos + 1 <= budget) continue;
            int complete_groups = (pos + 1) / compress_ratio;
            if (g >= complete_groups) continue;
            float total = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                uint4 qv = s_iq4[((size_t)t * idx_heads + h) * 16 + lane];
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 qf = __bfloat1622float2(qb[j]);
                    dot = fmaf(qf.x, kf[2 * j], dot);
                    dot = fmaf(qf.y, kf[2 * j + 1], dot);
                }
                dot += __shfl_xor_sync(hw_mask, dot, 8);
                dot += __shfl_xor_sync(hw_mask, dot, 4);
                dot += __shfl_xor_sync(hw_mask, dot, 2);
                dot += __shfl_xor_sync(hw_mask, dot, 1);
                if (dot > 0.0f) total += dot;
            }
            if (lane == 0) {
                scores[(size_t)(b * L + t) * max_groups_stride + g] = total * inv_sqrt;
            }
        }
    }
}

__global__ void qwen4_fp8_qsa_score_groups_batch_generic_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    __nv_bfloat16* const* __restrict__ d_comp_ks,
    float* __restrict__ scores,
    int L, const int32_t* __restrict__ d_positions, int max_groups_stride,
    int idx_heads, int idx_dim, int compress_ratio, int budget) {
    int gt = blockIdx.y;
    int b = gt / L;
    int t = gt - b * L;
    int pos = d_positions[b] + t;
    if (pos + 1 <= budget) return;
    int complete_groups = (pos + 1) / compress_ratio;
    const __nv_bfloat16* comp_k_cache = d_comp_ks[b];
    int d8 = idx_dim / 8;
    float inv_sqrt = rsqrtf((float)idx_dim);
    int g_stride = gridDim.x * blockDim.x;
    for (int g = blockIdx.x * blockDim.x + threadIdx.x; g < complete_groups; g += g_stride) {
        const uint4* ck4 = reinterpret_cast<const uint4*>(comp_k_cache + (size_t)g * idx_dim);
        float total = 0.0f;
        for (int h = 0; h < idx_heads; ++h) {
            const uint4* iq4 = reinterpret_cast<const uint4*>(idx_q + ((size_t)gt * idx_heads + h) * idx_dim);
            float dot = 0.0f;
            for (int i = 0; i < d8; ++i) {
                uint4 qv = iq4[i];
                uint4 kv = ck4[i];
                const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
                const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&kv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 qf = __bfloat1622float2(qb[j]);
                    float2 kf = __bfloat1622float2(kb[j]);
                    dot += qf.x * kf.x + qf.y * kf.y;
                }
            }
            if (dot > 0.0f) total += dot;
        }
        scores[(size_t)gt * max_groups_stride + g] = total * inv_sqrt;
    }
}

__global__ void qwen4_fp8_qsa_topk_groups_batch_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups,
    int L, const int32_t* __restrict__ d_positions, int max_groups_stride,
    int compress_ratio, int group_budget, int budget) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int pos = d_positions[b] + t;
    if (pos + 1 <= budget) return;
    int complete_groups = (pos + 1) / compress_ratio;
    q4_fp8_qsa_topk_row(
        scores + (size_t)gt * max_groups_stride,
        selected_groups + (size_t)gt * group_budget,
        complete_groups, group_budget);
}

// ===========================================================================
// 3. READ KERNELS: Vectorized uint4 FP8 E4M3 KV Attention (FP32 accumulation)
// ===========================================================================

// WMMA BF16 Tensor Core Dense Causal Prefill reading uint4 (16 FP8 bytes/load)
// Grid: ((T + 15) / 16, Hq), Block: 128 threads (4 warps)
__global__ void qwen4_dense_attn_prefill_fp8_wmma_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    int T, int start_pos, int Hq, int Hkv, int head_dim) {
    using namespace nvcuda;
    int tb = blockIdx.x * 16;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int t_valid = min(16, T - tb);
    if (t_valid <= 0) return;

    float scale = rsqrtf((float)head_dim);

    __shared__ __nv_bfloat16 s_Q[16 * 256];
    __shared__ __nv_bfloat16 s_KV[16 * 256];
    __shared__ float s_S[4][256];
    __shared__ __nv_bfloat16 s_P[16 * 16];
    __shared__ float s_m[16];
    __shared__ float s_l[16];
    __shared__ float s_alpha[16];
    __shared__ float s_ks[16];
    __shared__ float s_vs[16];
    __shared__ float s_O[16 * 256];

    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int r = idx >> 5;
        int c8 = idx & 31;
        uint4* dst = reinterpret_cast<uint4*>(s_Q + r * 256 + c8 * 8);
        if (r < t_valid) {
            *dst = *reinterpret_cast<const uint4*>(
                q + ((size_t)(tb + r) * Hq + hq) * 256 + c8 * 8);
        } else {
            *dst = make_uint4(0, 0, 0, 0);
        }
    }
    for (int i = tid; i < 16 * 256; i += 128) s_O[i] = 0.0f;
    if (tid < 16) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    int max_kv_pos = start_pos + tb + t_valid - 1;
    for (int kv0 = 0; kv0 <= max_kv_pos; kv0 += 16) {
        int kv_valid = min(16, max_kv_pos - kv0 + 1);
        if (tid < 16) {
            if (tid < kv_valid) {
                size_t sc_off = (size_t)(kv0 + tid) * Hkv + hkv;
                s_ks[tid] = k_scale[sc_off];
                s_vs[tid] = v_scale[sc_off];
            } else {
                s_ks[tid] = 0.0f;
                s_vs[tid] = 0.0f;
            }
        }
        // Load K tile [16, 256] FP8 via 256 uint4 loads (2 per thread), dequant to BF16 (unscaled; s_ks applied in FP32)
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            int c = idx >> 4;
            int d16 = idx & 15;
            uint4* dst = reinterpret_cast<uint4*>(s_KV + c * 256 + d16 * 16);
            if (c < kv_valid) {
                uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(
                    k_cache_fp8 + ((size_t)(kv0 + c) * Hkv + hkv) * 256 + d16 * 16));
                uint4 b0, b1;
                q4_fp8x16_to_bf16x16_scaled(raw16, 1.0f, b0, b1);
                dst[0] = b0;
                dst[1] = b1;
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        wmma::fragment<wmma::accumulator, 16, 16, 16, float> s_acc;
        wmma::fill_fragment(s_acc, 0.0f);
        int d_start = wid * 64;
        for (int k = 0; k < 64; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> qa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> kb;
            wmma::load_matrix_sync(qa, s_Q + d_start + k, 256);
            wmma::load_matrix_sync(kb, s_KV + d_start + k, 256);
            wmma::mma_sync(s_acc, qa, kb, s_acc);
        }
        wmma::store_matrix_sync(s_S[wid], s_acc, 16, wmma::mem_row_major);
        __syncthreads();

        for (int i = tid; i < 256; i += 128) {
            int r = i >> 4;
            int c = i & 15;
            int q_pos = start_pos + tb + r;
            int k_pos = kv0 + c;
            if (r < t_valid && c < kv_valid && k_pos <= q_pos) {
                float sum = s_S[0][i] + s_S[1][i] + s_S[2][i] + s_S[3][i];
                s_S[0][i] = sum * scale * s_ks[c];
            } else {
                s_S[0][i] = -FLT_MAX;
            }
        }
        __syncthreads();

        if (tid < 16) {
            int r = tid;
            float m_old = s_m[r];
            float m_new = m_old;
            for (int c = 0; c < 16; ++c) m_new = fmaxf(m_new, s_S[0][r * 16 + c]);
            float alpha = (m_old > -1e30f) ? expf(m_old - m_new) : 0.0f;
            float l_sum = 0.0f;
            for (int c = 0; c < 16; ++c) {
                float v = s_S[0][r * 16 + c];
                float p = (v > -1e30f) ? expf(v - m_new) : 0.0f;
                s_P[r * 16 + c] = __float2bfloat16(p);
                l_sum += p;
            }
            s_m[r] = m_new;
            s_l[r] = s_l[r] * alpha + l_sum;
            s_alpha[r] = alpha;
        }
        __syncthreads();

        // Load V tile [16, 256] FP8 via 256 uint4 loads (2 per thread), dequant * s_vs[c] to BF16
        for (int idx = tid; idx < 16 * 16; idx += 128) {
            int c = idx >> 4;
            int d16 = idx & 15;
            uint4* dst = reinterpret_cast<uint4*>(s_KV + c * 256 + d16 * 16);
            if (c < kv_valid) {
                uint4 raw16 = __ldg(reinterpret_cast<const uint4*>(
                    v_cache_fp8 + ((size_t)(kv0 + c) * Hkv + hkv) * 256 + d16 * 16));
                uint4 b0, b1;
                q4_fp8x16_to_bf16x16_scaled(raw16, s_vs[c], b0, b1);
                dst[0] = b0;
                dst[1] = b1;
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        for (int i = tid; i < 16 * 256; i += 128) {
            int r = i >> 8;
            s_O[i] *= s_alpha[r];
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> pa;
        wmma::load_matrix_sync(pa, s_P, 16);
        for (int j = 0; j < 4; ++j) {
            int d0 = wid * 64 + j * 16;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> vb;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> o_acc;
            wmma::load_matrix_sync(vb, s_KV + d0, 256);
            wmma::load_matrix_sync(o_acc, s_O + d0, 256, wmma::mem_row_major);
            wmma::mma_sync(o_acc, pa, vb, o_acc);
            wmma::store_matrix_sync(s_O + d0, o_acc, 256, wmma::mem_row_major);
        }
        __syncthreads();
    }

    for (int i = tid; i < t_valid * 256; i += 128) {
        int r = i >> 8;
        int d = i & 255;
        float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        size_t o_off = ((size_t)(tb + r) * Hq + hq) * 256 + d;
        float g_val = q4_fp8_sigmoid(__bfloat162float(gate[o_off]));
        out[o_off] = __float2bfloat16(s_O[i] * inv_l * g_val);
    }
}

// GQA-8 Warp-Vectorized FP8 Sparse/Dense Attention for Prefill & Eager Decode
// (head_dim=256, compress_ratio=4, Hq == Hkv * 8)
// Grid: (T, Hkv), Block: 256 threads (8 warps = 8 Q heads sharing 1 KV head)
// Uses uint4 (16 FP8 bytes/load) for global KV reads -> 2x effective KV cache bandwidth!
__global__ void qwen4_sparse_attn_prefill_fp8_gqa8_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    int start_pos, int Hq, int Hkv, int compress_ratio, int group_budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + wid;
    const int pos = start_pos + t;
    const float scale = 0.0625f;

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 qf = __bfloat1622float2(qb[j]);
        q_reg[2 * j]     = qf.x * scale;
        q_reg[2 * j + 1] = qf.y * scale;
    }

    __shared__ uint4 s_K[4][16];
    __shared__ uint4 s_V[4][16];
    __shared__ float s_ks[4];
    __shared__ float s_vs[4];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_group = [&](int base_p, int valid_cnt) {
        if (wid < 4) {
            if (wid < valid_cnt) {
                size_t sc_idx = (size_t)(base_p + wid) * Hkv + hkv;
                if (lane < 16) {
                    s_K[wid][lane] = __ldg(reinterpret_cast<const uint4*>(
                        k_cache_fp8 + sc_idx * 256 + lane * 16));
                } else {
                    s_V[wid][lane - 16] = __ldg(reinterpret_cast<const uint4*>(
                        v_cache_fp8 + sc_idx * 256 + (lane - 16) * 16));
                }
                if (lane == 0) s_ks[wid] = k_scale[sc_idx];
                if (lane == 16) s_vs[wid] = v_scale[sc_idx];
            }
        }
        __syncthreads();

        float dots[4];
        float g_max = -FLT_MAX;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < valid_cnt) {
                uint2 kv = reinterpret_cast<const uint2*>(s_K[r])[lane];
                float dot = q4_fp8_dot8(q_reg, kv);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                dot *= s_ks[r];
                dots[r] = dot;
                g_max = fmaxf(g_max, dot);
            } else {
                dots[r] = -FLT_MAX;
            }
        }

        float m_new = fmaxf(m_i, g_max);
        float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;
        l_i *= alpha;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        m_i = m_new;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < valid_cnt) {
                float p = __expf(dots[r] - m_new);
                l_i += p;
                float pv = p * s_vs[r];
                uint2 vv = reinterpret_cast<const uint2*>(s_V[r])[lane];
                q4_fp8_acc8(acc, pv, vv);
            }
        }
        __syncthreads();
    };

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        int n_blks = (pos + 4) / 4;
        for (int b = 0; b < n_blks; ++b) {
            int base_p = b * 4;
            process_group(base_p, min(4, pos + 1 - base_p));
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        int tail_cnt = pos + 1 - tail_start;
        if (tail_cnt > 0) process_group(tail_start, tail_cnt);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 gv = *reinterpret_cast<const uint4*>(gate + q_base);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gb[j]);
        float o0 = acc[2 * j]     * inv_l * q4_fp8_sigmoid(gf.x);
        float o1 = acc[2 * j + 1] * inv_l * q4_fp8_sigmoid(gf.y);
        ob[j] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<uint4*>(out + q_base) = ov;
}

// Generic fallback sparse/dense FP8 attention for arbitrary head_dim / Hq / Hkv
__global__ void qwen4_sparse_attn_fp8_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    int start_pos, int Hq, int Hkv, int head_dim,
    int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = start_pos + t;
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)t * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc = 0.0f;

    auto attend_token = [&](int kv_pos) {
        size_t sc_idx = (size_t)kv_pos * Hkv + hkv;
        size_t kv_base = sc_idx * head_dim;
        float k_val = q4_fp8_e4m3_to_f32(k_cache_fp8[kv_base + d]);
        float score = q4_fp8_block_sum(q_val * k_val, smem) * k_scale[sc_idx];
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4_fp8_e4m3_to_f32(v_cache_fp8[kv_base + d]) * v_scale[sc_idx];
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    };

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            for (int r = 0; r < compress_ratio; ++r) {
                int kv_pos = base_p + r;
                if (kv_pos <= pos) attend_token(kv_pos);
            }
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_fp8_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// GQA-8 Split-K FlashDecoding FP8 kernel (dpos, handles both dense <= budget and sparse > budget)
// Grid: (T, Hkv, S=8), Block: 256 threads
__global__ void qwen4_sparse_attn_splitk_fp8_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int s = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + wid;
    const int pos = (*d_pos) + t;
    const float scale = 0.0625f;

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 qf = __bfloat1622float2(qb[j]);
        q_reg[2 * j]     = qf.x * scale;
        q_reg[2 * j + 1] = qf.y * scale;
    }

    __shared__ uint4 s_K[4][16];
    __shared__ uint4 s_V[4][16];
    __shared__ float s_ks[4];
    __shared__ float s_vs[4];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_group = [&](int base_p, int valid_cnt) {
        if (wid < 4) {
            if (wid < valid_cnt) {
                size_t sc_idx = (size_t)(base_p + wid) * Hkv + hkv;
                if (lane < 16) {
                    s_K[wid][lane] = __ldg(reinterpret_cast<const uint4*>(
                        k_cache_fp8 + sc_idx * 256 + lane * 16));
                } else {
                    s_V[wid][lane - 16] = __ldg(reinterpret_cast<const uint4*>(
                        v_cache_fp8 + sc_idx * 256 + (lane - 16) * 16));
                }
                if (lane == 0) s_ks[wid] = k_scale[sc_idx];
                if (lane == 16) s_vs[wid] = v_scale[sc_idx];
            }
        }
        __syncthreads();

        float dots[4];
        float g_max = -FLT_MAX;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < valid_cnt) {
                uint2 kv = reinterpret_cast<const uint2*>(s_K[r])[lane];
                float dot = q4_fp8_dot8(q_reg, kv);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                dot *= s_ks[r];
                dots[r] = dot;
                g_max = fmaxf(g_max, dot);
            } else {
                dots[r] = -FLT_MAX;
            }
        }

        float m_new = fmaxf(m_i, g_max);
        float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;
        l_i *= alpha;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        m_i = m_new;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < valid_cnt) {
                float p = __expf(dots[r] - m_new);
                l_i += p;
                float pv = p * s_vs[r];
                uint2 vv = reinterpret_cast<const uint2*>(s_V[r])[lane];
                q4_fp8_acc8(acc, pv, vv);
            }
        }
        __syncthreads();
    };

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 4) / 4;
        int b_start = (n_blks * s) / kQ4Fp8SplitK;
        int b_end   = (n_blks * (s + 1)) / kQ4Fp8SplitK;
        for (int b = b_start; b < b_end; ++b) {
            int base_p = b * 4;
            process_group(base_p, min(4, pos + 1 - base_p));
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        int gi_start = (group_budget * s) / kQ4Fp8SplitK;
        int gi_end   = (group_budget * (s + 1)) / kQ4Fp8SplitK;
        for (int gi = gi_start; gi < gi_end; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        if (s == kQ4Fp8SplitK - 1) {
            int complete_groups = (pos + 1) / compress_ratio;
            int tail_start = complete_groups * compress_ratio;
            int tail_cnt = pos + 1 - tail_start;
            if (tail_cnt > 0) process_group(tail_start, tail_cnt);
        }
    }

    size_t ml_idx = (((size_t)t * Hq + hq) * kQ4Fp8SplitK + s) * 2;
    if (lane == 0) {
        part_ml[ml_idx]     = m_i;
        part_ml[ml_idx + 1] = l_i;
    }
    size_t o_base = (((size_t)t * Hq + hq) * kQ4Fp8SplitK + s) * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        part_o[o_base + j] = acc[j];
    }
}

__global__ void qwen4_fp8_splitk_reduce_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int Hq) {
    const int t = blockIdx.x;
    const int hq = blockIdx.y;
    const int d = threadIdx.x;

    float m_max = -FLT_MAX;
    float m_arr[kQ4Fp8SplitK], l_arr[kQ4Fp8SplitK];
    size_t ml_base = ((size_t)t * Hq + hq) * kQ4Fp8SplitK * 2;
    #pragma unroll
    for (int s = 0; s < kQ4Fp8SplitK; ++s) {
        m_arr[s] = part_ml[ml_base + s * 2];
        l_arr[s] = part_ml[ml_base + s * 2 + 1];
        if (l_arr[s] > 0.0f && m_arr[s] > m_max) m_max = m_arr[s];
    }
    float l_tot = 0.0f;
    float o_acc = 0.0f;
    size_t o_base = ((size_t)t * Hq + hq) * kQ4Fp8SplitK * 256 + d;
    #pragma unroll
    for (int s = 0; s < kQ4Fp8SplitK; ++s) {
        if (l_arr[s] > 0.0f) {
            float w = expf(m_arr[s] - m_max);
            l_tot += w * l_arr[s];
            o_acc += w * part_o[o_base + (size_t)s * 256];
        }
    }
    float o_val = (l_tot > 0.0f) ? (o_acc / l_tot) : 0.0f;
    size_t q_base = ((size_t)t * Hq + hq) * 256 + d;
    float g_val = q4_fp8_sigmoid(__bfloat162float(gate[q_base]));
    out[q_base] = __float2bfloat16(o_val * g_val);
}

__global__ void qwen4_sparse_attn_fp8_dpos_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int compress_ratio, int group_budget, int budget) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = (*d_pos) + t;
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)t * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;

    auto attend_token = [&](int kv_pos) {
        size_t sc_idx = (size_t)kv_pos * Hkv + hkv;
        size_t kv_base = sc_idx * head_dim;
        float k_val = q4_fp8_e4m3_to_f32(k_cache_fp8[kv_base + d]);
        float score = q4_fp8_block_sum(q_val * k_val, smem) * k_scale[sc_idx];
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4_fp8_e4m3_to_f32(v_cache_fp8[kv_base + d]) * v_scale[sc_idx];
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    };

    if ((pos + 1) <= budget) {
        for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            for (int r = 0; r < compress_ratio; ++r) {
                int kv_pos = base_p + r;
                if (kv_pos <= pos) attend_token(kv_pos);
            }
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_fp8_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// Vectorized GQA-8 Dense FP8 Attention (dpos, T >= 1, head_dim=256, Hq == Hkv * 8)
// Grid: (T, Hkv), Block: 256 threads (8 warps = 8 Q heads sharing 1 KV head)
// All 256 threads load 8 tokens of K + V in parallel via uint4 (16 FP8 bytes/load)!
__global__ void qwen4_dense_attn_fp8_gqa8_dpos_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + wid;
    const int pos = (*d_pos) + t;
    const int kv_len = pos + 1;
    const float scale = 0.0625f;

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 qf = __bfloat1622float2(qb[j]);
        q_reg[2 * j]     = qf.x * scale;
        q_reg[2 * j + 1] = qf.y * scale;
    }

    __shared__ uint4 s_K[8][16];
    __shared__ uint4 s_V[8][16];
    __shared__ float s_ks[8];
    __shared__ float s_vs[8];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int base_p = 0; base_p < kv_len; base_p += 8) {
        int n_tok = min(8, kv_len - base_p);
        if (wid < n_tok) {
            size_t sc_idx = (size_t)(base_p + wid) * Hkv + hkv;
            if (lane < 16) {
                s_K[wid][lane] = __ldg(reinterpret_cast<const uint4*>(
                    k_cache_fp8 + sc_idx * 256 + lane * 16));
            } else {
                s_V[wid][lane - 16] = __ldg(reinterpret_cast<const uint4*>(
                    v_cache_fp8 + sc_idx * 256 + (lane - 16) * 16));
            }
            if (lane == 0) s_ks[wid] = k_scale[sc_idx];
            if (lane == 16) s_vs[wid] = v_scale[sc_idx];
        }
        __syncthreads();

        for (int ti = 0; ti < n_tok; ++ti) {
            uint2 kv = reinterpret_cast<const uint2*>(s_K[ti])[lane];
            float dot = q4_fp8_dot8(q_reg, kv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            dot *= s_ks[ti];
            float m_new = fmaxf(m_i, dot);
            float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= alpha;
            float pv = p * s_vs[ti];
            uint2 vv = reinterpret_cast<const uint2*>(s_V[ti])[lane];
            q4_fp8_acc8(acc, pv, vv);
            m_i = m_new;
        }
        __syncthreads();
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 gv = *reinterpret_cast<const uint4*>(gate + q_base);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&gv);
    uint4 ov;
    __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 gf = __bfloat1622float2(gb[j]);
        float o0 = acc[2 * j]     * inv_l * q4_fp8_sigmoid(gf.x);
        float o1 = acc[2 * j + 1] * inv_l * q4_fp8_sigmoid(gf.y);
        ob[j] = __floats2bfloat162_rn(o0, o1);
    }
    *reinterpret_cast<uint4*>(out + q_base) = ov;
}

__global__ void qwen4_dense_attn_fp8_dpos_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = (*d_pos) + t;
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)t * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;
    for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
        size_t sc_idx = (size_t)kv_pos * Hkv + hkv;
        size_t kv_base = sc_idx * head_dim;
        float k_val = q4_fp8_e4m3_to_f32(k_cache_fp8[kv_base + d]);
        float score = q4_fp8_block_sum(q_val * k_val, smem) * k_scale[sc_idx];
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4_fp8_e4m3_to_f32(v_cache_fp8[kv_base + d]) * v_scale[sc_idx];
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_fp8_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// ===========================================================================
// 4. BATCHED MULTI-SLOT FP8 ATTENTION KERNELS
// ===========================================================================

// Batched Split-K (8 splits) GQA-8 FP8 Dense Attention (8x less KV reads + 2x FP8 BW!)
// Grid: (B * L, Hkv, 8), Block: 256 threads
__global__ void qwen4_dense_attn_batch_splitk_fp8_gqa8_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ d_k_caches_fp8,
    uint8_t* const* __restrict__ d_v_caches_fp8,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv) {
    constexpr int HD = 256;
    constexpr int SPLITS = kQ4Fp8SplitK;
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int hkv = blockIdx.y;
    int sp = blockIdx.z;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int hq = hkv * 8 + wid;

    int total_len = d_positions[b] + t + 1;
    int chunk = (total_len + SPLITS - 1) / SPLITS;
    int kv_start = sp * chunk;
    int kv_end = min(total_len, kv_start + chunk);

    size_t ml_off = ((size_t)gt * Hq + hq) * SPLITS + sp;
    if (kv_start >= kv_end) {
        if (lane == 0) {
            part_ml[ml_off * 2 + 0] = -FLT_MAX;
            part_ml[ml_off * 2 + 1] = 0.0f;
        }
        return;
    }

    const uint8_t* k_cache_fp8 = d_k_caches_fp8[b];
    const uint8_t* v_cache_fp8 = d_v_caches_fp8[b];
    const float* k_scale = d_k_scales[b];
    const float* v_scale = d_v_scales[b];

    const float scale = 0.0625f;
    size_t q_base = ((size_t)gt * Hq + hq) * HD + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(qb[j]);
        q_reg[2 * j]     = f.x * scale;
        q_reg[2 * j + 1] = f.y * scale;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    __shared__ uint4 s_K[8][16];
    __shared__ uint4 s_V[8][16];
    __shared__ float s_ks[8];
    __shared__ float s_vs[8];

    for (int base_p = kv_start; base_p < kv_end; base_p += 8) {
        int n_tok = min(8, kv_end - base_p);
        if (wid < n_tok) {
            size_t sc_idx = (size_t)(base_p + wid) * Hkv + hkv;
            if (lane < 16) {
                s_K[wid][lane] = __ldcs(reinterpret_cast<const uint4*>(
                    k_cache_fp8 + sc_idx * HD + lane * 16));
            } else {
                s_V[wid][lane - 16] = __ldcs(reinterpret_cast<const uint4*>(
                    v_cache_fp8 + sc_idx * HD + (lane - 16) * 16));
            }
            if (lane == 0) s_ks[wid] = k_scale[sc_idx];
            if (lane == 16) s_vs[wid] = v_scale[sc_idx];
        }
        __syncthreads();

        for (int ti = 0; ti < n_tok; ++ti) {
            uint2 kv = reinterpret_cast<const uint2*>(s_K[ti])[lane];
            float dot = q4_fp8_dot8(q_reg, kv);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
            }
            dot *= s_ks[ti];
            float m_new = fmaxf(m_i, dot);
            float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] *= alpha;
            float pv = p * s_vs[ti];
            uint2 vv = reinterpret_cast<const uint2*>(s_V[ti])[lane];
            q4_fp8_acc8(acc, pv, vv);
            m_i = m_new;
        }
        __syncthreads();
    }

    float* po = part_o + ml_off * HD + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) po[j] = acc[j];
    if (lane == 0) {
        part_ml[ml_off * 2 + 0] = m_i;
        part_ml[ml_off * 2 + 1] = l_i;
    }
}

// Batched Split-K warp-per-split FP8 Dense Attention (non-GQA8 head_dim=256)
// Grid: (B * L, Hq, 8), Block: 32 threads
__global__ void qwen4_dense_attn_batch_splitk_fp8_warp_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ d_k_caches_fp8,
    uint8_t* const* __restrict__ d_v_caches_fp8,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv) {
    constexpr int HD = 256;
    constexpr int SPLITS = kQ4Fp8SplitK;
    int gt = blockIdx.x;
    int hq = blockIdx.y;
    int sp = blockIdx.z;
    int lane = threadIdx.x;

    int b = gt / L;
    int t = gt - b * L;
    int pos = d_positions[b] + t;
    int kv_len = pos + 1;
    int chunk = (kv_len + SPLITS - 1) / SPLITS;
    int kv_start = sp * chunk;
    int kv_end = min(kv_len, kv_start + chunk);

    size_t ml_off = ((size_t)gt * Hq + hq) * SPLITS + sp;
    if (kv_start >= kv_end) {
        if (lane == 0) {
            part_ml[ml_off * 2 + 0] = -FLT_MAX;
            part_ml[ml_off * 2 + 1] = 0.0f;
        }
        return;
    }

    int hkv = hq / (Hq / Hkv);
    const uint8_t* k_cache_fp8 = d_k_caches_fp8[b];
    const uint8_t* v_cache_fp8 = d_v_caches_fp8[b];
    const float* k_scale = d_k_scales[b];
    const float* v_scale = d_v_scales[b];

    const float scale = 0.0625f;
    size_t q_base = ((size_t)gt * Hq + hq) * HD + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 f = __bfloat1622float2(qb[j]);
        q_reg[2 * j]     = f.x * scale;
        q_reg[2 * j + 1] = f.y * scale;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int kv_pos = kv_start; kv_pos < kv_end; ++kv_pos) {
        size_t sc_idx = (size_t)kv_pos * Hkv + hkv;
        size_t kv_base = sc_idx * HD + lane * 8;
        uint2 kv = __ldg(reinterpret_cast<const uint2*>(k_cache_fp8 + kv_base));
        uint2 vv = __ldg(reinterpret_cast<const uint2*>(v_cache_fp8 + kv_base));
        float dot = q4_fp8_dot8(q_reg, kv);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        }
        dot *= k_scale[sc_idx];
        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        float pv = p * v_scale[sc_idx];
        q4_fp8_acc8(acc, pv, vv);
        m_i = m_new;
    }

    float* po = part_o + ml_off * HD + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) po[j] = acc[j];
    if (lane == 0) {
        part_ml[ml_off * 2 + 0] = m_i;
        part_ml[ml_off * 2 + 1] = l_i;
    }
}

__global__ void qwen4_dense_attn_batch_fp8_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    uint8_t* const* __restrict__ d_k_caches_fp8,
    uint8_t* const* __restrict__ d_v_caches_fp8,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    __nv_bfloat16* __restrict__ out,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    const uint8_t* k_cache_fp8 = d_k_caches_fp8[b];
    const uint8_t* v_cache_fp8 = d_v_caches_fp8[b];
    const float* k_scale = d_k_scales[b];
    const float* v_scale = d_v_scales[b];
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)gt * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;
    for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
        size_t sc_idx = (size_t)kv_pos * Hkv + hkv;
        size_t kv_base = sc_idx * head_dim;
        float k_val = q4_fp8_e4m3_to_f32(k_cache_fp8[kv_base + d]);
        float score = q4_fp8_block_sum(q_val * k_val, smem) * k_scale[sc_idx];
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4_fp8_e4m3_to_f32(v_cache_fp8[kv_base + d]) * v_scale[sc_idx];
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_fp8_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// Batched GQA-8 Split-K FP8 Sparse/Dense QSA FlashDecoding
// Grid: (B * L, Hkv, S=8), Block: 256 threads
__global__ void qwen4_sparse_attn_splitk_batch_fp8_kernel(
    const __nv_bfloat16* __restrict__ q,
    uint8_t* const* __restrict__ d_k_caches_fp8,
    uint8_t* const* __restrict__ d_v_caches_fp8,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget) {
    const int gt = blockIdx.x;
    const int b = gt / L;
    const int t = gt - b * L;
    const int hkv = blockIdx.y;
    const int s = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + wid;
    const int pos = d_positions[b] + t;
    const float scale = 0.0625f;

    const uint8_t* k_cache_fp8 = d_k_caches_fp8[b];
    const uint8_t* v_cache_fp8 = d_v_caches_fp8[b];
    const float* k_scale = d_k_scales[b];
    const float* v_scale = d_v_scales[b];

    size_t q_base = ((size_t)gt * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qv);
    float q_reg[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 qf = __bfloat1622float2(qb[j]);
        q_reg[2 * j]     = qf.x * scale;
        q_reg[2 * j + 1] = qf.y * scale;
    }

    __shared__ uint4 s_K[4][16];
    __shared__ uint4 s_V[4][16];
    __shared__ float s_ks[4];
    __shared__ float s_vs[4];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_group = [&](int base_p, int valid_cnt) {
        if (wid < 4) {
            if (wid < valid_cnt) {
                size_t sc_idx = (size_t)(base_p + wid) * Hkv + hkv;
                if (lane < 16) {
                    s_K[wid][lane] = __ldg(reinterpret_cast<const uint4*>(
                        k_cache_fp8 + sc_idx * 256 + lane * 16));
                } else {
                    s_V[wid][lane - 16] = __ldg(reinterpret_cast<const uint4*>(
                        v_cache_fp8 + sc_idx * 256 + (lane - 16) * 16));
                }
                if (lane == 0) s_ks[wid] = k_scale[sc_idx];
                if (lane == 16) s_vs[wid] = v_scale[sc_idx];
            }
        }
        __syncthreads();

        float dots[4];
        float g_max = -FLT_MAX;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < valid_cnt) {
                uint2 kv = reinterpret_cast<const uint2*>(s_K[r])[lane];
                float dot = q4_fp8_dot8(q_reg, kv);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                dot *= s_ks[r];
                dots[r] = dot;
                g_max = fmaxf(g_max, dot);
            } else {
                dots[r] = -FLT_MAX;
            }
        }

        float m_new = fmaxf(m_i, g_max);
        float alpha = (m_i > -1e30f) ? __expf(m_i - m_new) : 0.0f;
        l_i *= alpha;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= alpha;
        m_i = m_new;

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r < valid_cnt) {
                float p = __expf(dots[r] - m_new);
                l_i += p;
                float pv = p * s_vs[r];
                uint2 vv = reinterpret_cast<const uint2*>(s_V[r])[lane];
                q4_fp8_acc8(acc, pv, vv);
            }
        }
        __syncthreads();
    };

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 4) / 4;
        int b_start = (n_blks * s) / kQ4Fp8SplitK;
        int b_end   = (n_blks * (s + 1)) / kQ4Fp8SplitK;
        for (int bi = b_start; bi < b_end; ++bi) {
            int base_p = bi * 4;
            process_group(base_p, min(4, pos + 1 - base_p));
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)gt * group_budget;
        int gi_start = (group_budget * s) / kQ4Fp8SplitK;
        int gi_end   = (group_budget * (s + 1)) / kQ4Fp8SplitK;
        for (int gi = gi_start; gi < gi_end; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = min(4, pos + 1 - base_p);
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        if (s == kQ4Fp8SplitK - 1) {
            int complete_groups = (pos + 1) / compress_ratio;
            int tail_start = complete_groups * compress_ratio;
            int tail_cnt = pos + 1 - tail_start;
            if (tail_cnt > 0) process_group(tail_start, tail_cnt);
        }
    }

    size_t ml_idx = (((size_t)gt * Hq + hq) * kQ4Fp8SplitK + s) * 2;
    if (lane == 0) {
        part_ml[ml_idx]     = m_i;
        part_ml[ml_idx + 1] = l_i;
    }
    size_t o_base = (((size_t)gt * Hq + hq) * kQ4Fp8SplitK + s) * 256 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        part_o[o_base + j] = acc[j];
    }
}

__global__ void qwen4_sparse_attn_batch_fp8_generic_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    uint8_t* const* __restrict__ d_k_caches_fp8,
    uint8_t* const* __restrict__ d_v_caches_fp8,
    float* const* __restrict__ d_k_scales,
    float* const* __restrict__ d_v_scales,
    const int32_t* __restrict__ selected_groups,
    __nv_bfloat16* __restrict__ out,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim, int compress_ratio, int group_budget, int budget) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt - b * L;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    const uint8_t* k_cache_fp8 = d_k_caches_fp8[b];
    const uint8_t* v_cache_fp8 = d_v_caches_fp8[b];
    const float* k_scale = d_k_scales[b];
    const float* v_scale = d_v_scales[b];
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)gt * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;

    auto attend_token = [&](int kv_pos) {
        size_t sc_idx = (size_t)kv_pos * Hkv + hkv;
        size_t kv_base = sc_idx * head_dim;
        float k_val = q4_fp8_e4m3_to_f32(k_cache_fp8[kv_base + d]);
        float score = q4_fp8_block_sum(q_val * k_val, smem) * k_scale[sc_idx];
        float m_new = fmaxf(m_i, score);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        float v_val = q4_fp8_e4m3_to_f32(v_cache_fp8[kv_base + d]) * v_scale[sc_idx];
        acc = acc * alpha + p * v_val;
        m_i = m_new;
    };

    if ((pos + 1) <= budget) {
        for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    } else {
        const int32_t* grps = selected_groups + (size_t)gt * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            for (int r = 0; r < compress_ratio; ++r) {
                int kv_pos = base_p + r;
                if (kv_pos <= pos) attend_token(kv_pos);
            }
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) attend_token(kv_pos);
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_fp8_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

} // anonymous namespace

// ===========================================================================
// 5. PUBLIC LAUNCHERS
// ===========================================================================

void launch_qwen4_attn_qk_prep_and_cache_fp8(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale, float* v_scale,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    dim3 grid(T, Hq + Hkv);
    qwen4_attn_qk_prep_fp8_kernel<<<grid, head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, k_cache_fp8, v_cache_fp8, k_scale, v_scale,
        start_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

void launch_qwen4_attn_qk_prep_decode_fp8_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale, float* v_scale,
    const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    qwen4_attn_qk_prep_decode_fp8_dpos_kernel<<<Hq + Hkv, head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, k_cache_fp8, v_cache_fp8, k_scale, v_scale,
        d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

void launch_qwen4_attn_qk_prep_fp8_dpos(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale, float* v_scale,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, cudaStream_t stream) {
    qwen4_attn_qk_prep_fp8_dpos_kernel<<<dim3(T, Hq + Hkv), head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
        q_out, gate_out, k_cache_fp8, v_cache_fp8, k_scale, v_scale,
        d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

void launch_qwen4_attn_qk_prep_batch_fp8(
    const __nv_bfloat16* q_proj_out, const __nv_bfloat16* k_in, const __nv_bfloat16* v_in,
    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
    __nv_bfloat16* q_out, __nv_bfloat16* gate_out,
    uint8_t* const* d_k_caches_fp8, uint8_t* const* d_v_caches_fp8,
    float* const* d_k_scales, float* const* d_v_scales,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    cudaStream_t stream) {
    qwen4_attn_qk_prep_batch_fp8_kernel<<<dim3(B * L, Hq + Hkv), head_dim, 0, stream>>>(
        q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out,
        d_k_caches_fp8, d_v_caches_fp8, d_k_scales, d_v_scales,
        L, d_positions, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

void launch_qwen4_sparse_attn_fp8(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __nv_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    int max_pos = start_pos + T - 1;
    int group_budget = budget / compress_ratio;

    // Fast path: split straddling chunk so [0 .. budget) uses dense WMMA
    if (start_pos < budget && max_pos + 1 > budget && head_dim == 256) {
        int dense_T = budget - start_pos;
        if (dense_T >= 16) {
            dim3 fgrid((dense_T + 15) / 16, Hq);
            qwen4_dense_attn_prefill_fp8_wmma_kernel<<<fgrid, 128, 0, stream>>>(
                q, gate, k_cache_fp8, v_cache_fp8, k_scale, v_scale, out,
                dense_T, start_pos, Hq, Hkv, head_dim);
            q      += (size_t)dense_T * Hq * head_dim;
            gate   += (size_t)dense_T * Hq * head_dim;
            out    += (size_t)dense_T * Hq * head_dim;
            idx_q  += (size_t)dense_T * idx_heads * idx_dim;
            start_pos += dense_T;
            T         -= dense_T;
            if (T <= 0) return;
        }
    }

    const int32_t* sel_ptr = nullptr;
    if (max_pos + 1 > budget) {
        int max_groups = (max_pos + 1) / compress_ratio;
        if (idx_heads == 4 && idx_dim == 128 && T >= 4) {
            dim3 sgrid((max_groups + 15) / 16, (T + 3) / 4);
            qwen4_fp8_qsa_score_groups_wmma_kernel<<<sgrid, 32, 0, stream>>>(
                idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups, compress_ratio);
        } else {
            int threads = 128;
            dim3 sgrid((max_groups + threads - 1) / threads, T);
            qwen4_fp8_qsa_score_groups_kernel<<<sgrid, threads, 0, stream>>>(
                idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups,
                idx_heads, idx_dim, compress_ratio);
        }
        qwen4_fp8_qsa_topk_groups_kernel<<<T, 256, 0, stream>>>(
            d_group_scores, d_selected_groups, T, start_pos, max_groups, compress_ratio, group_budget);
        sel_ptr = d_selected_groups;
    } else if (T >= 16 && head_dim == 256) {
        dim3 fgrid((T + 15) / 16, Hq);
        qwen4_dense_attn_prefill_fp8_wmma_kernel<<<fgrid, 128, 0, stream>>>(
            q, gate, k_cache_fp8, v_cache_fp8, k_scale, v_scale, out,
            T, start_pos, Hq, Hkv, head_dim);
        return;
    }

    if (head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_prefill_fp8_gqa8_kernel<<<dim3(T, Hkv), 256, 0, stream>>>(
            q, gate, k_cache_fp8, v_cache_fp8, k_scale, v_scale, sel_ptr, out,
            start_pos, Hq, Hkv, compress_ratio, group_budget);
    } else {
        qwen4_sparse_attn_fp8_generic_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache_fp8, v_cache_fp8, k_scale, v_scale, sel_ptr, out,
            start_pos, Hq, Hkv, head_dim, compress_ratio, group_budget);
    }
}

void launch_qwen4_sparse_attn_fp8_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    const __nv_bfloat16* idx_q, const __nv_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    int group_budget = budget / compress_ratio;
    qwen4_fp8_qsa_score_groups_dpos_kernel<<<dim3(64, T), 128, 0, stream>>>(
        idx_q, comp_k_cache, d_group_scores, T, d_pos, max_groups_stride,
        idx_heads, idx_dim, compress_ratio, budget);
    qwen4_fp8_qsa_topk_groups_dpos_kernel<<<T, 256, 0, stream>>>(
        d_group_scores, d_selected_groups, T, d_pos, max_groups_stride,
        compress_ratio, group_budget, budget);
    if (d_part_o && d_part_ml && head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_splitk_fp8_dpos_kernel<<<dim3(T, Hkv, kQ4Fp8SplitK), 256, 0, stream>>>(
            q, k_cache_fp8, v_cache_fp8, k_scale, v_scale, d_selected_groups,
            d_part_o, d_part_ml, d_pos, Hq, Hkv, compress_ratio, group_budget, budget);
        qwen4_fp8_splitk_reduce_kernel<<<dim3(T, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
    } else {
        qwen4_sparse_attn_fp8_dpos_generic_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache_fp8, v_cache_fp8, k_scale, v_scale, d_selected_groups,
            out, d_pos, Hq, Hkv, head_dim, compress_ratio, group_budget, budget);
    }
}

void launch_qwen4_dense_attn_decode_fp8_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    __nv_bfloat16* out, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream) {
    if (head_dim == 256 && Hq == Hkv * 8) {
        qwen4_dense_attn_fp8_gqa8_dpos_kernel<<<dim3(1, Hkv), 256, 0, stream>>>(
            q, gate, k_cache_fp8, v_cache_fp8, k_scale, v_scale, out, d_pos, Hq, Hkv);
    } else {
        qwen4_dense_attn_fp8_dpos_generic_kernel<<<dim3(1, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache_fp8, v_cache_fp8, k_scale, v_scale, out, d_pos, Hq, Hkv, head_dim);
    }
}

void launch_qwen4_dense_attn_fp8_dpos(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale, const float* v_scale,
    __nv_bfloat16* out, int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    cudaStream_t stream) {
    if (head_dim == 256 && Hq == Hkv * 8) {
        qwen4_dense_attn_fp8_gqa8_dpos_kernel<<<dim3(T, Hkv), 256, 0, stream>>>(
            q, gate, k_cache_fp8, v_cache_fp8, k_scale, v_scale, out, d_pos, Hq, Hkv);
    } else {
        qwen4_dense_attn_fp8_dpos_generic_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, k_cache_fp8, v_cache_fp8, k_scale, v_scale, out, d_pos, Hq, Hkv, head_dim);
    }
}

void launch_qwen4_dense_attn_batch_fp8(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    uint8_t* const* d_k_caches_fp8, uint8_t* const* d_v_caches_fp8,
    float* const* d_k_scales, float* const* d_v_scales,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, cudaStream_t stream) {
    if (head_dim == 256 && d_part_o && d_part_ml) {
        if (Hq == Hkv * 8) {
            qwen4_dense_attn_batch_splitk_fp8_gqa8_kernel<<<dim3(B * L, Hkv, kQ4Fp8SplitK), 256, 0, stream>>>(
                q, d_k_caches_fp8, d_v_caches_fp8, d_k_scales, d_v_scales,
                d_part_o, d_part_ml, L, d_positions, Hq, Hkv);
        } else {
            qwen4_dense_attn_batch_splitk_fp8_warp_kernel<<<dim3(B * L, Hq, kQ4Fp8SplitK), 32, 0, stream>>>(
                q, d_k_caches_fp8, d_v_caches_fp8, d_k_scales, d_v_scales,
                d_part_o, d_part_ml, L, d_positions, Hq, Hkv);
        }
        qwen4_fp8_splitk_reduce_kernel<<<dim3(B * L, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
        return;
    }
    qwen4_dense_attn_batch_fp8_generic_kernel<<<dim3(B * L, Hq), head_dim, 0, stream>>>(
        q, gate, d_k_caches_fp8, d_v_caches_fp8, d_k_scales, d_v_scales,
        out, L, d_positions, Hq, Hkv, head_dim);
}

void launch_qwen4_sparse_attn_batch_fp8(
    const __nv_bfloat16* q, const __nv_bfloat16* gate,
    uint8_t* const* d_k_caches_fp8, uint8_t* const* d_v_caches_fp8,
    float* const* d_k_scales, float* const* d_v_scales,
    const __nv_bfloat16* idx_q, __nv_bfloat16* const* d_comp_ks,
    float* d_group_scores, int32_t* d_selected_groups,
    float* d_part_o, float* d_part_ml,
    __nv_bfloat16* out,
    int B, int L, const int32_t* d_positions, int max_groups_stride,
    int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    cudaStream_t stream) {
    const int T = B * L;
    int group_budget = budget / compress_ratio;
    size_t smem_bytes = (size_t)L * idx_heads * 128 * sizeof(__nv_bfloat16);
    if (idx_dim == 128 && smem_bytes <= 48 * 1024) {
        qwen4_fp8_qsa_score_groups_batch_hw128_kernel<<<dim3(32, B), 256, smem_bytes, stream>>>(
            idx_q, d_comp_ks, d_group_scores, L, d_positions, max_groups_stride,
            idx_heads, compress_ratio, budget);
    } else {
        qwen4_fp8_qsa_score_groups_batch_generic_kernel<<<dim3(64, T), 128, 0, stream>>>(
            idx_q, d_comp_ks, d_group_scores, L, d_positions, max_groups_stride,
            idx_heads, idx_dim, compress_ratio, budget);
    }
    qwen4_fp8_qsa_topk_groups_batch_kernel<<<T, 256, 0, stream>>>(
        d_group_scores, d_selected_groups, L, d_positions, max_groups_stride,
        compress_ratio, group_budget, budget);
    if (d_part_o && d_part_ml && head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        qwen4_sparse_attn_splitk_batch_fp8_kernel<<<dim3(T, Hkv, kQ4Fp8SplitK), 256, 0, stream>>>(
            q, d_k_caches_fp8, d_v_caches_fp8, d_k_scales, d_v_scales,
            d_selected_groups, d_part_o, d_part_ml, L, d_positions,
            Hq, Hkv, compress_ratio, group_budget, budget);
        qwen4_fp8_splitk_reduce_kernel<<<dim3(T, Hq), 256, 0, stream>>>(
            d_part_o, d_part_ml, gate, out, Hq);
    } else {
        qwen4_sparse_attn_batch_fp8_generic_kernel<<<dim3(T, Hq), head_dim, 0, stream>>>(
            q, gate, d_k_caches_fp8, d_v_caches_fp8, d_k_scales, d_v_scales,
            d_selected_groups, out, L, d_positions,
            Hq, Hkv, head_dim, compress_ratio, group_budget, budget);
    }
}

} // namespace ink
