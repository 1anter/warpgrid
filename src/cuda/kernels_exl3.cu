#include "kernels_exl3.cuh"
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {
namespace cuda_exl3 {

namespace {

static constexpr float kInvSqrt128 = 0.08838834764831845f;

__device__ __forceinline__ void warp_fwht128_f4(float& v0, float& v1, float& v2, float& v3, int lane) {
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
        float p0 = __shfl_xor_sync(0xffffffffu, v0, s);
        float p1 = __shfl_xor_sync(0xffffffffu, v1, s);
        float p2 = __shfl_xor_sync(0xffffffffu, v2, s);
        float p3 = __shfl_xor_sync(0xffffffffu, v3, s);
        bool neg = (lane & s) != 0;
        v0 = neg ? (p0 - v0) : (v0 + p0);
        v1 = neg ? (p1 - v1) : (v1 + p1);
        v2 = neg ? (p2 - v2) : (v2 + p2);
        v3 = neg ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
}

__device__ __forceinline__ float half_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ half2 decode_mul1_pair(uint32_t w0, uint32_t w1) {
    uint32_t x0 = w0 * 0x83DCD12Du;
    uint32_t x1 = w1 * 0x83DCD12Du;
    uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    half2 k_inv = __half2half2(__ushort_as_half(0x1eee));
    half2 k_bias = __half2half2(__ushort_as_half(0xc931));
    return __hfma2(__halves2half2(__ushort_as_half((uint16_t)sum0), __ushort_as_half((uint16_t)sum1)), k_inv, k_bias);
}

__device__ __forceinline__ uint32_t fshift64(uint32_t b, uint32_t a, int shift) {
    uint64_t merged = ((uint64_t)a << 32) | (uint64_t)b;
    return (uint32_t)(merged >> shift);
}

template <int BITS>
struct WarpTileRegs {
    uint32_t w0;
    uint32_t w1;

    __device__ __forceinline__ void load(const uint32_t* __restrict__ ptr, uint32_t lane) {
        constexpr int nwords = BITS * 4;
        if constexpr (nwords <= 32) {
            w0 = (lane < (uint32_t)nwords) ? __ldcs(ptr + lane) : 0u;
            w1 = 0u;
        } else {
            w0 = __ldcs(ptr + lane);
            w1 = (lane + 32u < (uint32_t)nwords) ? __ldcs(ptr + lane + 32u) : 0u;
        }
    }

    __device__ __forceinline__ uint32_t get(int idx) const {
        constexpr int nwords = BITS * 4;
        int m;
        if constexpr ((nwords & (nwords - 1)) == 0) {
            m = idx & (nwords - 1);
        } else {
            m = (idx >= nwords) ? (idx - nwords) : idx;
        }
        if constexpr (nwords <= 32) {
            return __shfl_sync(0xffffffffu, w0, m);
        } else {
            uint32_t lo = __shfl_sync(0xffffffffu, w0, m & 31);
            uint32_t hi = __shfl_sync(0xffffffffu, w1, m & 31);
            return (m < 32) ? lo : hi;
        }
    }
};

template <int BITS>
__device__ __forceinline__ void dq4_mul1_regs(const WarpTileRegs<BITS>& tr, int t_offset,
                                              float& d0, float& d1, float& d2, float& d3) {
    constexpr int step_hi = (BITS + 1) >> 1;
    if constexpr (BITS <= 8) {
        int b0 = (((t_offset + 257) * BITS) >> 1) - 16;
        int b2 = b0 + BITS + step_hi + 16;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        int s2 = ((i2 + 1) << 5) - b2;
        uint32_t a = tr.get(i0);
        uint32_t b = tr.get(i2);
        uint32_t w3 = fshift64(b, a, s2) & 0xffffu;
        uint32_t w2 = fshift64(b, a, s2 + step_hi) & 0xffffu;
        uint32_t w1 = fshift64(b, a, s2 + BITS) & 0xffffu;
        uint32_t w0 = fshift64(b, a, s2 + BITS + step_hi) & 0xffffu;
        float2 f01 = __half22float2(decode_mul1_pair(w0, w1));
        float2 f23 = __half22float2(decode_mul1_pair(w2, w3));
        d0 = f01.x; d1 = f01.y; d2 = f23.x; d3 = f23.y;
    } else {
        int b0_a = (((t_offset + 257) * BITS) >> 1) - 16;
        int b2_a = b0_a + step_hi + 16;
        int i0_a = b0_a >> 5;
        int i2_a = (b2_a - 1) >> 5;
        int s2_a = ((i2_a + 1) << 5) - b2_a;
        uint32_t aa = tr.get(i0_a);
        uint32_t ba = tr.get(i2_a);
        uint32_t w1 = fshift64(ba, aa, s2_a) & 0xffffu;
        uint32_t w0 = fshift64(ba, aa, s2_a + step_hi) & 0xffffu;

        int b0_b = (((t_offset + 259) * BITS) >> 1) - 16;
        int b2_b = b0_b + step_hi + 16;
        int i0_b = b0_b >> 5;
        int i2_b = (b2_b - 1) >> 5;
        int s2_b = ((i2_b + 1) << 5) - b2_b;
        uint32_t ab = tr.get(i0_b);
        uint32_t bb = tr.get(i2_b);
        uint32_t w3 = fshift64(bb, ab, s2_b) & 0xffffu;
        uint32_t w2 = fshift64(bb, ab, s2_b + step_hi) & 0xffffu;

        float2 f01 = __half22float2(decode_mul1_pair(w0, w1));
        float2 f23 = __half22float2(decode_mul1_pair(w2, w3));
        d0 = f01.x; d1 = f01.y; d2 = f23.x; d3 = f23.y;
    }
}

__device__ __forceinline__ float4 load_h4_as_f4(const uint16_t* __restrict__ p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    float2 lo = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
    float2 hi = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void store_f4_as_h4(__half* __restrict__ p, float v0, float v1, float v2, float v3) {
    half2 h01 = __floats2half2_rn(v0, v1);
    half2 h23 = __floats2half2_rn(v2, v3);
    uint2 packed;
    packed.x = *reinterpret_cast<const uint32_t*>(&h01);
    packed.y = *reinterpret_cast<const uint32_t*>(&h23);
    *reinterpret_cast<uint2*>(p) = packed;
}

__device__ __forceinline__ uint16_t f32_to_bf16_rn_bits(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16_2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&v);
#else
    return (uint32_t)f32_to_bf16_rn_bits(a) | ((uint32_t)f32_to_bf16_rn_bits(b) << 16);
#endif
}

__device__ __forceinline__ void store_f4_as_bf16_4(uint16_t* __restrict__ p, float v0, float v1, float v2, float v3) {
    uint2 packed;
    packed.x = pack_bf16_2(v0, v1);
    packed.y = pack_bf16_2(v2, v3);
    *reinterpret_cast<uint2*>(p) = packed;
}

__device__ __forceinline__ float4 load_bf16_4_as_f4(const uint16_t* __restrict__ p) {
    uint2 raw = *reinterpret_cast<const uint2*>(p);
    return make_float4(
        __uint_as_float((raw.x & 0xFFFFu) << 16),
        __uint_as_float(raw.x & 0xFFFF0000u),
        __uint_as_float((raw.y & 0xFFFFu) << 16),
        __uint_as_float(raw.y & 0xFFFF0000u));
}

static inline uint32_t hadamard_warps_per_block(uint32_t rows) {
    return (rows >= 8u) ? 8u : (rows > 0u ? rows : 1u);
}

__global__ void k_hadamard128_pre_f16(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                      __half* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + (size_t)m * K + k0, v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_bf16_to_f16(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ suh,
                                              __half* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = load_bf16_4_as_f4(x_bf16 + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + (size_t)m * K + k0, v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_bf16_to_f32(const uint16_t* __restrict__ x_bf16, const uint16_t* __restrict__ suh,
                                              float* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = load_bf16_4_as_f4(x_bf16 + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    *reinterpret_cast<float4*>(xh + (size_t)m * K + k0) = make_float4(v0, v1, v2, v3);
}

template <bool DUAL>
__global__ void k_rmsnorm_hadamard128_pre_f16(const float* x,
                                              const float* __restrict__ norm_w,
                                              const uint16_t* __restrict__ suh_a,
                                              const uint16_t* __restrict__ suh_b,
                                              __half* __restrict__ xh_a,
                                              __half* __restrict__ xh_b,
                                              float* out_norm,
                                              uint32_t M, uint32_t K, float eps,
                                              uint32_t* __restrict__ amax_a = nullptr,
                                              uint32_t* __restrict__ amax_b = nullptr) {
    uint32_t m = blockIdx.x;
    if (m >= M) return;
    const float* xp = x + (size_t)m * K;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_warps = blockDim.x >> 5;
    uint32_t n_blks = K >> 7;

    float ss = 0.0f;
    for (uint32_t blk = warp; blk < n_blks; blk += n_warps) {
        uint32_t k0 = blk * 128u + lane * 4u;
        float4 xv = *reinterpret_cast<const float4*>(xp + k0);
        ss = fmaf(xv.x, xv.x, ss);
        ss = fmaf(xv.y, xv.y, ss);
        ss = fmaf(xv.z, xv.z, ss);
        ss = fmaf(xv.w, xv.w, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    __shared__ float partials[32];
    if (lane == 0u) partials[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < n_warps) ? partials[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        if (lane == 0u) partials[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv = partials[0];

    float* yp = out_norm ? (out_norm + (size_t)m * K) : nullptr;
    __half* xha_p = xh_a + (size_t)m * K;
    __half* xhb_p = DUAL ? (xh_b + (size_t)m * K) : nullptr;

    float mx_a = 0.0f;
    float mx_b = 0.0f;
    for (uint32_t blk = warp; blk < n_blks; blk += n_warps) {
        uint32_t k0 = blk * 128u + lane * 4u;
        float4 xv = *reinterpret_cast<const float4*>(xp + k0);
        float y0, y1, y2, y3;
        if (norm_w) {
            float4 wv = *reinterpret_cast<const float4*>(norm_w + k0);
            y0 = xv.x * inv * wv.x;
            y1 = xv.y * inv * wv.y;
            y2 = xv.z * inv * wv.z;
            y3 = xv.w * inv * wv.w;
        } else {
            y0 = xv.x * inv;
            y1 = xv.y * inv;
            y2 = xv.z * inv;
            y3 = xv.w * inv;
        }
        if (yp) {
            *reinterpret_cast<float4*>(yp + k0) = make_float4(y0, y1, y2, y3);
        }
        float4 sa = load_h4_as_f4(suh_a + k0);
        float a0 = y0 * sa.x;
        float a1 = y1 * sa.y;
        float a2 = y2 * sa.z;
        float a3 = y3 * sa.w;
        warp_fwht128_f4(a0, a1, a2, a3, (int)lane);
        store_f4_as_h4(xha_p + k0, a0, a1, a2, a3);
        if (amax_a) {
            mx_a = fmaxf(mx_a, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));
        }

        if constexpr (DUAL) {
            float4 sb = load_h4_as_f4(suh_b + k0);
            float b0 = y0 * sb.x;
            float b1 = y1 * sb.y;
            float b2 = y2 * sb.z;
            float b3 = y3 * sb.w;
            warp_fwht128_f4(b0, b1, b2, b3, (int)lane);
            store_f4_as_h4(xhb_p + k0, b0, b1, b2, b3);
            if (amax_b) {
                mx_b = fmaxf(mx_b, fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))));
            }
        }
    }
    if (amax_a) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, off));
        if (lane == 0u && mx_a > 0.0f) atomicMax(amax_a, __float_as_uint(mx_a));
    }
    if constexpr (DUAL) {
        if (amax_b) {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, off));
            if (lane == 0u && mx_b > 0.0f) atomicMax(amax_b, __float_as_uint(mx_b));
        }
    }
}

__global__ void k_hadamard128_pre_grouped_f16(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                              __half* __restrict__ xh, uint32_t M, uint32_t groups, uint32_t K) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t g = blockIdx.z;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || g >= groups || k0 >= K) return;
    size_t row_off = ((size_t)m * groups + g) * K + k0;
    float4 xv = *reinterpret_cast<const float4*>(x + row_off);
    float4 sv = load_h4_as_f4(suh + (size_t)g * K + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + row_off, v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_moe_f16(const float* __restrict__ x,
                                          const uint16_t* __restrict__ suh,
                                          const int32_t* __restrict__ topk_ids,
                                          __half* __restrict__ xh,
                                          uint32_t T, uint32_t top_k, uint32_t K,
                                          uint32_t e_start, uint32_t e_count, bool x_per_slot,
                                          const uint32_t* __restrict__ exp_inter = nullptr,
                                          const uint64_t* __restrict__ exp_inter_offsets = nullptr) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slot = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (slot >= T * top_k || k0 >= K) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    uint32_t K_e = exp_inter ? exp_inter[le] : K;
    if (k0 >= K_e) return;
    uint64_t inter_off = exp_inter_offsets ? exp_inter_offsets[le] : ((uint64_t)le * K);
    uint32_t t = slot / top_k;
    const float* xm = x_per_slot ? (x + (size_t)slot * K + k0) : (x + (size_t)t * K + k0);
    float4 xv = *reinterpret_cast<const float4*>(xm);
    float4 sv = load_h4_as_f4(suh + (size_t)inter_off + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + (size_t)slot * K + k0, v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_moe_bf16_to_f16(const uint16_t* __restrict__ x_bf16,
                                                  const uint16_t* __restrict__ suh,
                                                  const int32_t* __restrict__ topk_ids,
                                                  __half* __restrict__ xh,
                                                  uint32_t T, uint32_t top_k, uint32_t K,
                                                  uint32_t e_start, uint32_t e_count) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slot = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (slot >= T * top_k || k0 >= K) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    uint32_t t = slot / top_k;
    float4 xv = load_bf16_4_as_f4(x_bf16 + (size_t)t * K + k0);
    float4 sv = load_h4_as_f4(suh + (size_t)le * K + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + (size_t)slot * K + k0, v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_moe_bf16_sorted_f16(const uint16_t* __restrict__ x_bf16,
                                                      const uint16_t* __restrict__ suh,
                                                      const int32_t* __restrict__ num_active,
                                                      const int32_t* __restrict__ active_exps,
                                                      const int32_t* __restrict__ exp_offsets,
                                                      const int32_t* __restrict__ sorted_slots,
                                                      __half* __restrict__ xh,
                                                      uint32_t top_k, uint32_t K) {
    uint32_t a_idx = blockIdx.x;
    if ((int32_t)a_idx >= num_active[0]) return;
    uint32_t le = (uint32_t)active_exps[a_idx];
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_warps = blockDim.x >> 5;
    uint32_t k0 = blockIdx.y * 128u + lane * 4u;
    if (k0 >= K) return;
    float4 sv = load_h4_as_f4(suh + (size_t)le * K + k0);
    for (int32_t pos = s_begin + (int32_t)warp; pos < s_end; pos += (int32_t)n_warps) {
        uint32_t t = (uint32_t)sorted_slots[pos] / top_k;
        float4 xv = load_bf16_4_as_f4(x_bf16 + (size_t)t * K + k0);
        float v0 = xv.x * sv.x;
        float v1 = xv.y * sv.y;
        float v2 = xv.z * sv.z;
        float v3 = xv.w * sv.w;
        warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
        store_f4_as_h4(xh + (size_t)pos * K + k0, v0, v1, v2, v3);
    }
}

template <bool X_BF16 = false>
__global__ void k_hadamard128_pre_moe_gate_up_f16(const void* __restrict__ x_raw,
                                                  const uint16_t* __restrict__ gate_suh,
                                                  const uint16_t* __restrict__ up_suh,
                                                  const int32_t* __restrict__ topk_ids,
                                                  __half* __restrict__ xh_g,
                                                  __half* __restrict__ xh_u,
                                                  uint32_t T, uint32_t top_k, uint32_t K,
                                                  uint32_t e_start, uint32_t e_count,
                                                  const uint16_t* __restrict__ shexp_gate_suh = nullptr,
                                                  const uint16_t* __restrict__ shexp_up_suh = nullptr,
                                                  const int32_t* __restrict__ sorted_slots = nullptr,
                                                  const int32_t* __restrict__ num_active = nullptr,
                                                  const int32_t* __restrict__ exp_offsets = nullptr) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t pos = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    uint32_t routed_slots = T * top_k;
    uint32_t total_slots = routed_slots + (shexp_gate_suh ? T : 0u);
    if (pos >= total_slots || k0 >= K) return;
    uint32_t slot = pos;
    if (sorted_slots != nullptr) {
        int32_t na = num_active[0];
        int32_t valid_slots = (na > 0) ? exp_offsets[na] : 0;
        if ((int32_t)pos >= valid_slots) return;
        slot = (uint32_t)sorted_slots[pos];
    }
    uint32_t t;
    const uint16_t* g_suh_ptr;
    const uint16_t* u_suh_ptr;
    if (slot < routed_slots) {
        int32_t e = topk_ids[slot];
        if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
        uint32_t le = (uint32_t)e - e_start;
        t = slot / top_k;
        g_suh_ptr = gate_suh + (size_t)le * K + k0;
        u_suh_ptr = up_suh + (size_t)le * K + k0;
    } else {
        t = slot - routed_slots;
        g_suh_ptr = shexp_gate_suh + k0;
        u_suh_ptr = shexp_up_suh + k0;
    }
    float4 xv;
    if constexpr (X_BF16) {
        const uint16_t* xb = reinterpret_cast<const uint16_t*>(x_raw);
        uint2 u = *reinterpret_cast<const uint2*>(xb + (size_t)t * K + k0);
        xv.x = __uint_as_float((u.x & 0xFFFFu) << 16);
        xv.y = __uint_as_float(u.x & 0xFFFF0000u);
        xv.z = __uint_as_float((u.y & 0xFFFFu) << 16);
        xv.w = __uint_as_float(u.y & 0xFFFF0000u);
    } else {
        const float* xf = reinterpret_cast<const float*>(x_raw);
        xv = *reinterpret_cast<const float4*>(xf + (size_t)t * K + k0);
    }
    float4 gs = load_h4_as_f4(g_suh_ptr);
    float g0 = xv.x * gs.x;
    float g1 = xv.y * gs.y;
    float g2 = xv.z * gs.z;
    float g3 = xv.w * gs.w;
    warp_fwht128_f4(g0, g1, g2, g3, (int)lane);
    store_f4_as_h4(xh_g + (size_t)pos * K + k0, g0, g1, g2, g3);

    float4 us = load_h4_as_f4(u_suh_ptr);
    float u0 = xv.x * us.x;
    float u1 = xv.y * us.y;
    float u2 = xv.z * us.z;
    float u3 = xv.w * us.w;
    warp_fwht128_f4(u0, u1, u2, u3, (int)lane);
    store_f4_as_h4(xh_u + (size_t)pos * K + k0, u0, u1, u2, u3);
}

template <bool X_BF16 = false>
__global__ void k_hadamard128_pre_moe_gate_up_expert_f16(const void* __restrict__ x_raw,
                                                         const uint16_t* __restrict__ gate_suh,
                                                         const uint16_t* __restrict__ up_suh,
                                                         const int32_t* __restrict__ num_active,
                                                         const int32_t* __restrict__ active_exps,
                                                         const int32_t* __restrict__ exp_offsets,
                                                         const int32_t* __restrict__ sorted_slots,
                                                         __half* __restrict__ xh_g,
                                                         __half* __restrict__ xh_u,
                                                         uint32_t top_k, uint32_t K) {
    uint32_t a_idx = blockIdx.x;
    if ((int32_t)a_idx >= num_active[0]) return;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_warps = blockDim.x >> 5;
    uint32_t k0 = blockIdx.y * 128u + lane * 4u;
    if (k0 >= K) return;

    int32_t le = active_exps[a_idx];
    int32_t s_beg = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];

    float4 gs = load_h4_as_f4(gate_suh + (size_t)le * K + k0);
    float4 us = load_h4_as_f4(up_suh + (size_t)le * K + k0);

    for (int32_t pos = s_beg + (int32_t)warp; pos < s_end; pos += (int32_t)n_warps) {
        uint32_t t = (uint32_t)sorted_slots[pos] / top_k;
        float4 xv;
        if constexpr (X_BF16) {
            const uint16_t* xb = reinterpret_cast<const uint16_t*>(x_raw);
            uint2 u = __ldg(reinterpret_cast<const uint2*>(xb + (size_t)t * K + k0));
            xv.x = __uint_as_float((u.x & 0xFFFFu) << 16);
            xv.y = __uint_as_float(u.x & 0xFFFF0000u);
            xv.z = __uint_as_float((u.y & 0xFFFFu) << 16);
            xv.w = __uint_as_float(u.y & 0xFFFF0000u);
        } else {
            const float* xf = reinterpret_cast<const float*>(x_raw);
            xv = __ldg(reinterpret_cast<const float4*>(xf + (size_t)t * K + k0));
        }
        float g0 = xv.x * gs.x, g1 = xv.y * gs.y, g2 = xv.z * gs.z, g3 = xv.w * gs.w;
        warp_fwht128_f4(g0, g1, g2, g3, (int)lane);
        __half2 gh0 = __floats2half2_rn(g0, g1);
        __half2 gh1 = __floats2half2_rn(g2, g3);
        uint2 gp = make_uint2(*reinterpret_cast<const uint32_t*>(&gh0), *reinterpret_cast<const uint32_t*>(&gh1));
        __stcs(reinterpret_cast<uint2*>(xh_g + (size_t)pos * K + k0), gp);

        float u0 = xv.x * us.x, u1 = xv.y * us.y, u2 = xv.z * us.z, u3 = xv.w * us.w;
        warp_fwht128_f4(u0, u1, u2, u3, (int)lane);
        __half2 uh0 = __floats2half2_rn(u0, u1);
        __half2 uh1 = __floats2half2_rn(u2, u3);
        uint2 up = make_uint2(*reinterpret_cast<const uint32_t*>(&uh0), *reinterpret_cast<const uint32_t*>(&uh1));
        __stcs(reinterpret_cast<uint2*>(xh_u + (size_t)pos * K + k0), up);
    }
}

template <bool X_BF16 = false>
__global__ void k_moe_token_scale_fp8(const void* __restrict__ x_raw,
                                      float* __restrict__ scale_out,
                                      float* __restrict__ inv_scale_out,
                                      uint32_t T, uint32_t K) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t t = blockIdx.x * (blockDim.x >> 5) + warp;
    if (t >= T) return;
    float amax = 0.0f;
    float sum_sq = 0.0f;
    if constexpr (X_BF16) {
        const uint16_t* xb = reinterpret_cast<const uint16_t*>(x_raw) + (size_t)t * K;
        for (uint32_t k = lane * 8u; k < K; k += 256u) {
            uint4 u = __ldg(reinterpret_cast<const uint4*>(xb + k));
            float f0 = __uint_as_float((u.x & 0xFFFFu) << 16);
            float f1 = __uint_as_float(u.x & 0xFFFF0000u);
            float f2 = __uint_as_float((u.y & 0xFFFFu) << 16);
            float f3 = __uint_as_float(u.y & 0xFFFF0000u);
            float f4 = __uint_as_float((u.z & 0xFFFFu) << 16);
            float f5 = __uint_as_float(u.z & 0xFFFF0000u);
            float f6 = __uint_as_float((u.w & 0xFFFFu) << 16);
            float f7 = __uint_as_float(u.w & 0xFFFF0000u);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
            sum_sq = fmaf(f0, f0, fmaf(f1, f1, fmaf(f2, f2, fmaf(f3, f3, sum_sq))));
            sum_sq = fmaf(f4, f4, fmaf(f5, f5, fmaf(f6, f6, fmaf(f7, f7, sum_sq))));
        }
    } else {
        const float* xf = reinterpret_cast<const float*>(x_raw) + (size_t)t * K;
        for (uint32_t k = lane * 4u; k < K; k += 128u) {
            float4 v = __ldg(reinterpret_cast<const float4*>(xf + k));
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0u) {
        float rms = sqrtf(sum_sq / (float)K);
        float s = fmaxf(fmaxf(amax * 1.25f, rms * 12.0f), 1e-6f) / 448.0f;
        scale_out[t] = s;
        inv_scale_out[t] = 1.0f / s;
    }
}

__device__ __forceinline__ uint32_t pack_f4_to_e4m3x4(float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t e01, e23;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e01) : "f"(v0), "f"(v1));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(e23) : "f"(v2), "f"(v3));
    return (uint32_t)e01 | ((uint32_t)e23 << 16);
#else
    (void)v0; (void)v1; (void)v2; (void)v3;
    return 0u;
#endif
}

template <bool X_BF16 = false>
__global__ void k_hadamard128_pre_moe_gate_up_expert_fp8(const void* __restrict__ x_raw,
                                                         const uint16_t* __restrict__ gate_suh,
                                                         const uint16_t* __restrict__ up_suh,
                                                         const float* __restrict__ inv_scale_x,
                                                         const int32_t* __restrict__ num_active,
                                                         const int32_t* __restrict__ active_exps,
                                                         const int32_t* __restrict__ exp_offsets,
                                                         const int32_t* __restrict__ sorted_slots,
                                                         uint8_t* __restrict__ xh_g,
                                                         uint8_t* __restrict__ xh_u,
                                                         uint32_t top_k, uint32_t K) {
    uint32_t a_idx = blockIdx.x;
    if ((int32_t)a_idx >= num_active[0]) return;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_warps = blockDim.x >> 5;
    uint32_t k0 = blockIdx.y * 128u + lane * 4u;
    if (k0 >= K) return;

    int32_t le = active_exps[a_idx];
    int32_t s_beg = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];

    float4 gs = load_h4_as_f4(gate_suh + (size_t)le * K + k0);
    float4 us = load_h4_as_f4(up_suh + (size_t)le * K + k0);

    for (int32_t pos = s_beg + (int32_t)warp; pos < s_end; pos += (int32_t)n_warps) {
        uint32_t t = (uint32_t)sorted_slots[pos] / top_k;
        float inv_s = inv_scale_x[t];
        float4 xv;
        if constexpr (X_BF16) {
            const uint16_t* xb = reinterpret_cast<const uint16_t*>(x_raw);
            uint2 u = __ldg(reinterpret_cast<const uint2*>(xb + (size_t)t * K + k0));
            xv.x = __uint_as_float((u.x & 0xFFFFu) << 16);
            xv.y = __uint_as_float(u.x & 0xFFFF0000u);
            xv.z = __uint_as_float((u.y & 0xFFFFu) << 16);
            xv.w = __uint_as_float(u.y & 0xFFFF0000u);
        } else {
            const float* xf = reinterpret_cast<const float*>(x_raw);
            xv = __ldg(reinterpret_cast<const float4*>(xf + (size_t)t * K + k0));
        }
        float g0 = xv.x * gs.x, g1 = xv.y * gs.y, g2 = xv.z * gs.z, g3 = xv.w * gs.w;
        warp_fwht128_f4(g0, g1, g2, g3, (int)lane);
        uint32_t gp = pack_f4_to_e4m3x4(g0 * inv_s, g1 * inv_s, g2 * inv_s, g3 * inv_s);
        __stcs(reinterpret_cast<uint32_t*>(xh_g + (size_t)pos * K + k0), gp);

        float u0 = xv.x * us.x, u1 = xv.y * us.y, u2 = xv.z * us.z, u3 = xv.w * us.w;
        warp_fwht128_f4(u0, u1, u2, u3, (int)lane);
        uint32_t up = pack_f4_to_e4m3x4(u0 * inv_s, u1 * inv_s, u2 * inv_s, u3 * inv_s);
        __stcs(reinterpret_cast<uint32_t*>(xh_u + (size_t)pos * K + k0), up);
    }
}

__global__ void k_hadamard128_pre(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                  float* __restrict__ xh, uint32_t M, uint32_t K) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    *reinterpret_cast<float4*>(xh + (size_t)m * K + k0) = make_float4(v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_grouped(const float* __restrict__ x, const uint16_t* __restrict__ suh,
                                          float* __restrict__ xh, uint32_t M, uint32_t groups, uint32_t K) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t g = blockIdx.z;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || g >= groups || k0 >= K) return;
    size_t row_off = ((size_t)m * groups + g) * K + k0;
    float4 xv = *reinterpret_cast<const float4*>(x + row_off);
    float4 sv = load_h4_as_f4(suh + (size_t)g * K + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    *reinterpret_cast<float4*>(xh + row_off) = make_float4(v0, v1, v2, v3);
}

__global__ void k_hadamard128_pre_moe(const float* __restrict__ x,
                                      const uint16_t* __restrict__ suh,
                                      const int32_t* __restrict__ topk_ids,
                                      float* __restrict__ xh,
                                      uint32_t T, uint32_t top_k, uint32_t K,
                                      uint32_t e_start, uint32_t e_count, bool x_per_slot) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t slot = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (slot >= T * top_k || k0 >= K) return;
    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    uint32_t t = slot / top_k;
    const float* xm = x_per_slot ? (x + (size_t)slot * K + k0) : (x + (size_t)t * K + k0);
    float4 xv = *reinterpret_cast<const float4*>(xm);
    float4 sv = load_h4_as_f4(suh + (size_t)le * K + k0);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    *reinterpret_cast<float4*>(xh + (size_t)slot * K + k0) = make_float4(v0, v1, v2, v3);
}

template <int BITS, int TM, bool ATOMIC_OUT>
__global__ void k_exl3_gemv_128_sk(const float* __restrict__ xh,
                                   const uint32_t* __restrict__ trellis,
                                   const uint16_t* __restrict__ svh,
                                   float* __restrict__ y,
                                   uint32_t M, uint32_t N, uint32_t K, uint32_t split_k, bool n_major = false) {
    uint32_t n_blk = blockIdx.x;
    uint32_t m_base = blockIdx.y * TM;
    uint32_t sk_id = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n || m_base >= M) return;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    uint32_t r0 = (lane & 3u) << 1;
    uint32_t c0 = lane >> 2;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    float acc0[TM];
    float acc1[TM];
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    size_t k_stride = n_major ? (8u * tile_words) : ((size_t)tiles_n * tile_words);
    const uint32_t* tptr = trellis + (n_major ? ((((size_t)n_blk * tiles_k + tk_start) * 8u + warp) * tile_words)
                                              : (((size_t)tk_start * tiles_n + tn) * tile_words));
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, tptr += k_stride) {
        WarpTileRegs<BITS> tr;
        tr.load(tptr, lane);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        dq4_mul1_regs<BITS>(tr, t_off0, w0, w1, w2, w3);
        dq4_mul1_regs<BITS>(tr, t_off1, w4, w5, w6, w7);

        uint32_t kbase = tk << 4;
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            if (m_base + (uint32_t)m < M) {
                const float* xm = xh + (size_t)(m_base + (uint32_t)m) * K + kbase;
                float x0 = xm[r0];
                float x1 = xm[r0 + 1u];
                float x2 = xm[r0 + 8u];
                float x3 = xm[r0 + 9u];
                acc0[m] = fmaf(x0, w0, acc0[m]);
                acc0[m] = fmaf(x1, w1, acc0[m]);
                acc0[m] = fmaf(x2, w2, acc0[m]);
                acc0[m] = fmaf(x3, w3, acc0[m]);
                acc1[m] = fmaf(x0, w4, acc1[m]);
                acc1[m] = fmaf(x1, w5, acc1[m]);
                acc1[m] = fmaf(x2, w6, acc1[m]);
                acc1[m] = fmaf(x3, w7, acc1[m]);
            }
        }
    }

    __shared__ float smem[TM][128];

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        acc0[m] += __shfl_xor_sync(0xffffffffu, acc0[m], 1);
        acc0[m] += __shfl_xor_sync(0xffffffffu, acc0[m], 2);
        acc1[m] += __shfl_xor_sync(0xffffffffu, acc1[m], 1);
        acc1[m] += __shfl_xor_sync(0xffffffffu, acc1[m], 2);
        if ((lane & 3u) == 0u) {
            smem[m][warp * 16u + c0] = acc0[m];
            smem[m][warp * 16u + c0 + 8u] = acc1[m];
        }
    }
    __syncthreads();

    if (warp < (uint32_t)TM) {
        uint32_t m = warp;
        if (m_base + m < M) {
            uint32_t idx = lane * 4u;
            float v0 = smem[m][idx + 0u];
            float v1 = smem[m][idx + 1u];
            float v2 = smem[m][idx + 2u];
            float v3 = smem[m][idx + 3u];
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            uint32_t n0 = n_blk * 128u + idx;
            float* ym = y + (size_t)(m_base + m) * N + n0;
            float o0 = v0 * half_bits_to_f32(svh[n0 + 0u]);
            float o1 = v1 * half_bits_to_f32(svh[n0 + 1u]);
            float o2 = v2 * half_bits_to_f32(svh[n0 + 2u]);
            float o3 = v3 * half_bits_to_f32(svh[n0 + 3u]);
            if constexpr (ATOMIC_OUT) {
                atomicAdd(&ym[0], o0);
                atomicAdd(&ym[1], o1);
                atomicAdd(&ym[2], o2);
                atomicAdd(&ym[3], o3);
            } else {
                ym[0] = o0; ym[1] = o1; ym[2] = o2; ym[3] = o3;
            }
        }
    }
}

template <int BITS>
__global__ void k_exl3_grouped_gemv_128(const float* __restrict__ xh,
                                        const uint8_t* __restrict__ trellis_bytes,
                                        const uint16_t* __restrict__ svh,
                                        float* __restrict__ y,
                                        uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                        uint32_t group_stride_bytes, uint32_t split_k, bool n_major = false) {
    uint32_t n_blk = blockIdx.x;
    uint32_t gm = blockIdx.y;
    uint32_t sk_id = blockIdx.z;
    uint32_t g = gm % groups;
    uint32_t m = gm / groups;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n || m >= M) return;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_bytes + (size_t)g * group_stride_bytes);
    const float* xm = xh + ((size_t)m * groups + g) * K;
    const uint16_t* sg = svh + (size_t)g * N;

    uint32_t r0 = (lane & 3u) << 1;
    uint32_t c0 = lane >> 2;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    float acc0 = 0.0f, acc1 = 0.0f;
    size_t k_stride = n_major ? (8u * tile_words) : ((size_t)tiles_n * tile_words);
    const uint32_t* tptr = trellis + (n_major ? ((((size_t)n_blk * tiles_k + tk_start) * 8u + warp) * tile_words)
                                              : (((size_t)tk_start * tiles_n + tn) * tile_words));
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, tptr += k_stride) {
        WarpTileRegs<BITS> tr;
        tr.load(tptr, lane);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        dq4_mul1_regs<BITS>(tr, t_off0, w0, w1, w2, w3);
        dq4_mul1_regs<BITS>(tr, t_off1, w4, w5, w6, w7);
        const float* xk = xm + (tk << 4);
        float x0 = xk[r0], x1 = xk[r0 + 1u], x2 = xk[r0 + 8u], x3 = xk[r0 + 9u];
        acc0 = fmaf(x0, w0, acc0);
        acc0 = fmaf(x1, w1, acc0);
        acc0 = fmaf(x2, w2, acc0);
        acc0 = fmaf(x3, w3, acc0);
        acc1 = fmaf(x0, w4, acc1);
        acc1 = fmaf(x1, w5, acc1);
        acc1 = fmaf(x2, w6, acc1);
        acc1 = fmaf(x3, w7, acc1);
    }

    __shared__ float smem[128];
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if ((lane & 3u) == 0u) {
        smem[warp * 16u + c0] = acc0;
        smem[warp * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t idx = lane * 4u;
        float v0 = smem[idx + 0u], v1 = smem[idx + 1u], v2 = smem[idx + 2u], v3 = smem[idx + 3u];
        warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
        uint32_t n0 = n_blk * 128u + idx;
        float* ym = y + ((size_t)m * groups + g) * N + n0;
        float o0 = v0 * half_bits_to_f32(sg[n0 + 0u]);
        float o1 = v1 * half_bits_to_f32(sg[n0 + 1u]);
        float o2 = v2 * half_bits_to_f32(sg[n0 + 2u]);
        float o3 = v3 * half_bits_to_f32(sg[n0 + 3u]);
        if (split_k > 1u) {
            atomicAdd(&ym[0], o0);
            atomicAdd(&ym[1], o1);
            atomicAdd(&ym[2], o2);
            atomicAdd(&ym[3], o3);
        } else {
            ym[0] = o0; ym[1] = o1; ym[2] = o2; ym[3] = o3;
        }
    }
}

__device__ __forceinline__ float swiglu_elem(float g, float u, float clamp) {
    if (clamp > 0.0f) {
        g = fminf(g, clamp);
        u = fmaxf(fminf(u, clamp), -clamp);
    }
    return (g / (1.0f + expf(-g))) * u;
}

template <int BITS_G, int BITS_U>
__global__ void k_exl3_moe_gate_up_sk_128(
    const float* __restrict__ xh_g, const float* __restrict__ xh_u,
    const uint8_t* __restrict__ g_bytes, const uint16_t* __restrict__ g_svh, uint32_t g_stride,
    const uint8_t* __restrict__ u_bytes, const uint16_t* __restrict__ u_svh, uint32_t u_stride,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ out_gate, float* __restrict__ out_up,
    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t e_start, uint32_t e_count, uint32_t split_k) {
    uint32_t n_blk = blockIdx.x;
    uint32_t slot = blockIdx.y;
    uint32_t sk_id = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n || slot >= T * top_k) return;

    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    const uint32_t* g_ptr = reinterpret_cast<const uint32_t*>(g_bytes + (size_t)le * g_stride);
    const uint32_t* u_ptr = reinterpret_cast<const uint32_t*>(u_bytes + (size_t)le * u_stride);
    const float* xg = xh_g + (size_t)slot * K;
    const float* xu = xh_u + (size_t)slot * K;

    uint32_t r0 = (lane & 3u) << 1;
    uint32_t c0 = lane >> 2;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t g_words = (size_t)BITS_G * 4u;
    constexpr size_t u_words = (size_t)BITS_U * 4u;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t tk = tk_start; tk < tk_end; ++tk) {
        size_t tile_idx = (size_t)tk * tiles_n + tn;
        WarpTileRegs<BITS_G> trg;
        trg.load(g_ptr + tile_idx * g_words, lane);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        dq4_mul1_regs<BITS_G>(trg, t_off0, w0, w1, w2, w3);
        dq4_mul1_regs<BITS_G>(trg, t_off1, w4, w5, w6, w7);
        const float* xgk = xg + (tk << 4);
        float gx0 = xgk[r0], gx1 = xgk[r0 + 1u], gx2 = xgk[r0 + 8u], gx3 = xgk[r0 + 9u];
        ga0 = fmaf(gx0, w0, ga0); ga0 = fmaf(gx1, w1, ga0);
        ga0 = fmaf(gx2, w2, ga0); ga0 = fmaf(gx3, w3, ga0);
        ga1 = fmaf(gx0, w4, ga1); ga1 = fmaf(gx1, w5, ga1);
        ga1 = fmaf(gx2, w6, ga1); ga1 = fmaf(gx3, w7, ga1);

        WarpTileRegs<BITS_U> tru;
        tru.load(u_ptr + tile_idx * u_words, lane);
        dq4_mul1_regs<BITS_U>(tru, t_off0, w0, w1, w2, w3);
        dq4_mul1_regs<BITS_U>(tru, t_off1, w4, w5, w6, w7);
        const float* xuk = xu + (tk << 4);
        float ux0 = xuk[r0], ux1 = xuk[r0 + 1u], ux2 = xuk[r0 + 8u], ux3 = xuk[r0 + 9u];
        ua0 = fmaf(ux0, w0, ua0); ua0 = fmaf(ux1, w1, ua0);
        ua0 = fmaf(ux2, w2, ua0); ua0 = fmaf(ux3, w3, ua0);
        ua1 = fmaf(ux0, w4, ua1); ua1 = fmaf(ux1, w5, ua1);
        ua1 = fmaf(ux2, w6, ua1); ua1 = fmaf(ux3, w7, ua1);
    }

    __shared__ float smem_g[128];
    __shared__ float smem_u[128];
    ga0 += __shfl_xor_sync(0xffffffffu, ga0, 1); ga0 += __shfl_xor_sync(0xffffffffu, ga0, 2);
    ga1 += __shfl_xor_sync(0xffffffffu, ga1, 1); ga1 += __shfl_xor_sync(0xffffffffu, ga1, 2);
    ua0 += __shfl_xor_sync(0xffffffffu, ua0, 1); ua0 += __shfl_xor_sync(0xffffffffu, ua0, 2);
    ua1 += __shfl_xor_sync(0xffffffffu, ua1, 1); ua1 += __shfl_xor_sync(0xffffffffu, ua1, 2);
    if ((lane & 3u) == 0u) {
        smem_g[warp * 16u + c0] = ga0;
        smem_g[warp * 16u + c0 + 8u] = ga1;
        smem_u[warp * 16u + c0] = ua0;
        smem_u[warp * 16u + c0 + 8u] = ua1;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t idx = lane * 4u;
        float g0 = smem_g[idx + 0u], g1 = smem_g[idx + 1u], g2 = smem_g[idx + 2u], g3 = smem_g[idx + 3u];
        float u0 = smem_u[idx + 0u], u1 = smem_u[idx + 1u], u2 = smem_u[idx + 2u], u3 = smem_u[idx + 3u];
        warp_fwht128_f4(g0, g1, g2, g3, (int)lane);
        warp_fwht128_f4(u0, u1, u2, u3, (int)lane);
        uint32_t n0 = n_blk * 128u + idx;
        const uint16_t* gs = g_svh + (size_t)le * N + n0;
        const uint16_t* us = u_svh + (size_t)le * N + n0;
        float* og = out_gate + (size_t)slot * N + n0;
        float* ou = out_up + (size_t)slot * N + n0;
        atomicAdd(&og[0], g0 * half_bits_to_f32(gs[0]));
        atomicAdd(&og[1], g1 * half_bits_to_f32(gs[1]));
        atomicAdd(&og[2], g2 * half_bits_to_f32(gs[2]));
        atomicAdd(&og[3], g3 * half_bits_to_f32(gs[3]));
        atomicAdd(&ou[0], u0 * half_bits_to_f32(us[0]));
        atomicAdd(&ou[1], u1 * half_bits_to_f32(us[1]));
        atomicAdd(&ou[2], u2 * half_bits_to_f32(us[2]));
        atomicAdd(&ou[3], u3 * half_bits_to_f32(us[3]));
    }
}

__global__ void k_exl3_swiglu_vec(const float* __restrict__ g, const float* __restrict__ u,
                                  float* __restrict__ out, uint32_t n, float clamp) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = swiglu_elem(g[i], u[i], clamp);
}

__global__ void k_exl3_swiglu_hadamard128_pre_f16(const float* __restrict__ g, const float* __restrict__ u,
                                                  const uint16_t* __restrict__ suh, __half* __restrict__ xh,
                                                  uint32_t M, uint32_t K, float clamp,
                                                  uint32_t* __restrict__ amax_u = nullptr) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    size_t off = (size_t)m * K + k0;
    float4 gv = *reinterpret_cast<const float4*>(g + off);
    float4 uv = *reinterpret_cast<const float4*>(u + off);
    float4 sv = load_h4_as_f4(suh + k0);
    float v0 = swiglu_elem(gv.x, uv.x, clamp) * sv.x;
    float v1 = swiglu_elem(gv.y, uv.y, clamp) * sv.y;
    float v2 = swiglu_elem(gv.z, uv.z, clamp) * sv.z;
    float v3 = swiglu_elem(gv.w, uv.w, clamp) * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(xh + off, v0, v1, v2, v3);
    if (amax_u) {
        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
        if (lane == 0u && mx > 0.0f) atomicMax(amax_u, __float_as_uint(mx));
    }
}

template <int BITS_G, int BITS_U>
__global__ void k_exl3_moe_gate_up_swiglu_128(
    const float* __restrict__ xh_g, const float* __restrict__ xh_u,
    const uint8_t* __restrict__ g_bytes, const uint16_t* __restrict__ g_svh, uint32_t g_stride,
    const uint8_t* __restrict__ u_bytes, const uint16_t* __restrict__ u_svh, uint32_t u_stride,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ out_act,
    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t e_start, uint32_t e_count, float clamp) {
    uint32_t n_blk = blockIdx.x;
    uint32_t slot = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n || slot >= T * top_k) return;

    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;

    const uint32_t* g_ptr = reinterpret_cast<const uint32_t*>(g_bytes + (size_t)le * g_stride);
    const uint32_t* u_ptr = reinterpret_cast<const uint32_t*>(u_bytes + (size_t)le * u_stride);
    const float* xg = xh_g + (size_t)slot * K;
    const float* xu = xh_u + (size_t)slot * K;

    uint32_t r0 = (lane & 3u) << 1;
    uint32_t c0 = lane >> 2;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t g_words = (size_t)BITS_G * 4u;
    constexpr size_t u_words = (size_t)BITS_U * 4u;

    float ga0 = 0.0f, ga1 = 0.0f, ua0 = 0.0f, ua1 = 0.0f;
    for (uint32_t tk = 0; tk < tiles_k; ++tk) {
        size_t tile_idx = (size_t)tk * tiles_n + tn;
        WarpTileRegs<BITS_G> trg;
        trg.load(g_ptr + tile_idx * g_words, lane);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        dq4_mul1_regs<BITS_G>(trg, t_off0, w0, w1, w2, w3);
        dq4_mul1_regs<BITS_G>(trg, t_off1, w4, w5, w6, w7);
        const float* xgk = xg + (tk << 4);
        float gx0 = xgk[r0], gx1 = xgk[r0 + 1u], gx2 = xgk[r0 + 8u], gx3 = xgk[r0 + 9u];
        ga0 = fmaf(gx0, w0, ga0); ga0 = fmaf(gx1, w1, ga0);
        ga0 = fmaf(gx2, w2, ga0); ga0 = fmaf(gx3, w3, ga0);
        ga1 = fmaf(gx0, w4, ga1); ga1 = fmaf(gx1, w5, ga1);
        ga1 = fmaf(gx2, w6, ga1); ga1 = fmaf(gx3, w7, ga1);

        WarpTileRegs<BITS_U> tru;
        tru.load(u_ptr + tile_idx * u_words, lane);
        dq4_mul1_regs<BITS_U>(tru, t_off0, w0, w1, w2, w3);
        dq4_mul1_regs<BITS_U>(tru, t_off1, w4, w5, w6, w7);
        const float* xuk = xu + (tk << 4);
        float ux0 = xuk[r0], ux1 = xuk[r0 + 1u], ux2 = xuk[r0 + 8u], ux3 = xuk[r0 + 9u];
        ua0 = fmaf(ux0, w0, ua0); ua0 = fmaf(ux1, w1, ua0);
        ua0 = fmaf(ux2, w2, ua0); ua0 = fmaf(ux3, w3, ua0);
        ua1 = fmaf(ux0, w4, ua1); ua1 = fmaf(ux1, w5, ua1);
        ua1 = fmaf(ux2, w6, ua1); ua1 = fmaf(ux3, w7, ua1);
    }

    __shared__ float smem_g[128];
    __shared__ float smem_u[128];
    ga0 += __shfl_xor_sync(0xffffffffu, ga0, 1); ga0 += __shfl_xor_sync(0xffffffffu, ga0, 2);
    ga1 += __shfl_xor_sync(0xffffffffu, ga1, 1); ga1 += __shfl_xor_sync(0xffffffffu, ga1, 2);
    ua0 += __shfl_xor_sync(0xffffffffu, ua0, 1); ua0 += __shfl_xor_sync(0xffffffffu, ua0, 2);
    ua1 += __shfl_xor_sync(0xffffffffu, ua1, 1); ua1 += __shfl_xor_sync(0xffffffffu, ua1, 2);
    if ((lane & 3u) == 0u) {
        smem_g[warp * 16u + c0] = ga0;
        smem_g[warp * 16u + c0 + 8u] = ga1;
        smem_u[warp * 16u + c0] = ua0;
        smem_u[warp * 16u + c0 + 8u] = ua1;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t idx = lane * 4u;
        float g0 = smem_g[idx + 0u], g1 = smem_g[idx + 1u], g2 = smem_g[idx + 2u], g3 = smem_g[idx + 3u];
        float u0 = smem_u[idx + 0u], u1 = smem_u[idx + 1u], u2 = smem_u[idx + 2u], u3 = smem_u[idx + 3u];
        warp_fwht128_f4(g0, g1, g2, g3, (int)lane);
        warp_fwht128_f4(u0, u1, u2, u3, (int)lane);
        uint32_t n0 = n_blk * 128u + idx;
        const uint16_t* gs = g_svh + (size_t)le * N + n0;
        const uint16_t* us = u_svh + (size_t)le * N + n0;
        float* oa = out_act + (size_t)slot * N + n0;
        oa[0] = swiglu_elem(g0 * half_bits_to_f32(gs[0]), u0 * half_bits_to_f32(us[0]), clamp);
        oa[1] = swiglu_elem(g1 * half_bits_to_f32(gs[1]), u1 * half_bits_to_f32(us[1]), clamp);
        oa[2] = swiglu_elem(g2 * half_bits_to_f32(gs[2]), u2 * half_bits_to_f32(us[2]), clamp);
        oa[3] = swiglu_elem(g3 * half_bits_to_f32(gs[3]), u3 * half_bits_to_f32(us[3]), clamp);
    }
}

template <int BITS>
__global__ void k_exl3_moe_down_accum_128(
    const float* __restrict__ xh,
    const uint8_t* __restrict__ d_bytes, const uint16_t* __restrict__ d_svh, uint32_t d_stride,
    const int32_t* __restrict__ topk_ids, const float* __restrict__ topk_w,
    float* __restrict__ out_hidden,
    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t e_start, uint32_t e_count, uint32_t split_k) {
    uint32_t n_blk = blockIdx.x;
    uint32_t slot = blockIdx.y;
    uint32_t sk_id = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n || slot >= T * top_k) return;

    int32_t e = topk_ids[slot];
    if (e < (int32_t)e_start || e >= (int32_t)(e_start + e_count)) return;
    uint32_t le = (uint32_t)e - e_start;
    uint32_t t = slot / top_k;
    float rw = topk_w[slot];

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(d_bytes + (size_t)le * d_stride);
    const float* xm = xh + (size_t)slot * K;

    uint32_t r0 = (lane & 3u) << 1;
    uint32_t c0 = lane >> 2;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t tk = tk_start; tk < tk_end; ++tk) {
        const uint32_t* tptr = d_ptr + ((size_t)tk * tiles_n + tn) * tile_words;
        WarpTileRegs<BITS> tr;
        tr.load(tptr, lane);
        float w0, w1, w2, w3, w4, w5, w6, w7;
        dq4_mul1_regs<BITS>(tr, t_off0, w0, w1, w2, w3);
        dq4_mul1_regs<BITS>(tr, t_off1, w4, w5, w6, w7);
        const float* xk = xm + (tk << 4);
        float x0 = xk[r0], x1 = xk[r0 + 1u], x2 = xk[r0 + 8u], x3 = xk[r0 + 9u];
        acc0 = fmaf(x0, w0, acc0); acc0 = fmaf(x1, w1, acc0);
        acc0 = fmaf(x2, w2, acc0); acc0 = fmaf(x3, w3, acc0);
        acc1 = fmaf(x0, w4, acc1); acc1 = fmaf(x1, w5, acc1);
        acc1 = fmaf(x2, w6, acc1); acc1 = fmaf(x3, w7, acc1);
    }

    __shared__ float smem[128];
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
    if ((lane & 3u) == 0u) {
        smem[warp * 16u + c0] = acc0;
        smem[warp * 16u + c0 + 8u] = acc1;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t idx = lane * 4u;
        float v0 = smem[idx + 0u], v1 = smem[idx + 1u], v2 = smem[idx + 2u], v3 = smem[idx + 3u];
        warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
        uint32_t n0 = n_blk * 128u + idx;
        const uint16_t* ds = d_svh + (size_t)le * N + n0;
        float* oh = out_hidden + (size_t)t * N + n0;
        atomicAdd(&oh[0], rw * v0 * half_bits_to_f32(ds[0]));
        atomicAdd(&oh[1], rw * v1 * half_bits_to_f32(ds[1]));
        atomicAdd(&oh[2], rw * v2 * half_bits_to_f32(ds[2]));
        atomicAdd(&oh[3], rw * v3 * half_bits_to_f32(ds[3]));
    }
}

struct SplitKScratch {
    float* d_buf = nullptr;
    size_t cap = 0;
    static constexpr size_t kInitCap = 4u * 1024u * 1024u;
    ~SplitKScratch() {
        if (d_buf) cudaFree(d_buf);
    }
    float* ensure(size_t need) {
        if (need <= cap) return d_buf;
        size_t alloc_n = need < kInitCap ? kInitCap : need;
        if (d_buf) cudaFree(d_buf);
        if (cudaMalloc(&d_buf, alloc_n * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("EXL3 split-K scratch cudaMalloc failed");
        }
        cap = alloc_n;
        return d_buf;
    }
};

SplitKScratch& splitk_scratch(cudaStream_t stream = nullptr) {
    int dev = 0;
    cudaGetDevice(&dev);
    static std::mutex mu;
    static std::map<std::pair<int, cudaStream_t>, std::unique_ptr<SplitKScratch>> pool;
    std::lock_guard<std::mutex> lk(mu);
    auto& ptr = pool[{dev, stream}];
    if (!ptr) ptr = std::make_unique<SplitKScratch>();
    return *ptr;
}

SplitKScratch& moe_splitk_scratch() {
    static SplitKScratch s;
    return s;
}

SplitKScratch& moe_prefill_splitk_scratch() {
    static SplitKScratch s;
    return s;
}

__global__ void k_exl3_splitk_reduce(const float* __restrict__ sk_buf, float* __restrict__ y,
                                     uint32_t elems, uint32_t sk) {
    uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t e4 = elems >> 2;
    if (i4 >= e4) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < sk; ++s) {
        float4 v = reinterpret_cast<const float4*>(sk_buf + (size_t)s * elems)[i4];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    reinterpret_cast<float4*>(y)[i4] = acc;
}

__global__ void k_exl3_splitk_reduce_dual(const float* __restrict__ sk_a, float* __restrict__ ya, uint32_t ea,
                                          const float* __restrict__ sk_b, float* __restrict__ yb, uint32_t eb,
                                          uint32_t sk) {
    uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t ea4 = ea >> 2;
    uint32_t eb4 = eb >> 2;
    if (i4 < ea4) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0; s < sk; ++s) {
            float4 v = reinterpret_cast<const float4*>(sk_a + (size_t)s * ea)[i4];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        reinterpret_cast<float4*>(ya)[i4] = acc;
    } else if (i4 < ea4 + eb4) {
        uint32_t j4 = i4 - ea4;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0; s < sk; ++s) {
            float4 v = reinterpret_cast<const float4*>(sk_b + (size_t)s * eb)[j4];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        reinterpret_cast<float4*>(yb)[j4] = acc;
    }
}

__device__ __forceinline__ void exl3_st_release_sys_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

__global__ void k_exl3_splitk_reduce_rdma_bf16_signal(const float* __restrict__ sk_buf,
                                                      uint16_t* __restrict__ send_arena,
                                                      uint32_t elems, uint32_t sk,
                                                      uint32_t slot_elems, uint32_t slot_mask,
                                                      uint32_t* __restrict__ d_seq_counter,
                                                      uint32_t* __restrict__ ctrl_elems,
                                                      uint32_t* __restrict__ ctrl_doorbell) {
    uint32_t next_seq = *d_seq_counter + 1u;
    uint32_t slot = next_seq & slot_mask;
    uint16_t* dst = send_arena + (size_t)slot * slot_elems;
    uint32_t tid = threadIdx.x;
    uint32_t gid = blockIdx.x * blockDim.x + tid;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t e4 = elems >> 2;
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (uint32_t i4 = gid; i4 < e4; i4 += stride) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0; s < sk; ++s) {
            float4 v = reinterpret_cast<const float4*>(sk_buf + (size_t)s * elems)[i4];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        uint2 p;
        p.x = (uint32_t)f32_to_bf16_rn_bits(acc.x) | ((uint32_t)f32_to_bf16_rn_bits(acc.y) << 16);
        p.y = (uint32_t)f32_to_bf16_rn_bits(acc.z) | ((uint32_t)f32_to_bf16_rn_bits(acc.w) << 16);
        d2[i4] = p;
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence_system();
        if (gridDim.x == 1u || (atomicAdd(d_seq_counter + 1u, 1u) + 1u) == gridDim.x) {
            if (gridDim.x > 1u) d_seq_counter[1] = 0u;
            *d_seq_counter = next_seq;
            *ctrl_elems = elems;
            __threadfence_system();
            exl3_st_release_sys_u32(ctrl_doorbell, next_seq);
        }
    }
}

__global__ void k_exl3_splitk_reduce_swiglu(const float* __restrict__ sk_g, const float* __restrict__ sk_u,
                                            float* __restrict__ out, uint32_t elems, uint32_t sk, float clamp) {
    uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t e4 = elems >> 2;
    if (i4 >= e4) return;
    float4 ag = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 au = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < sk; ++s) {
        float4 vg = reinterpret_cast<const float4*>(sk_g + (size_t)s * elems)[i4];
        float4 vu = reinterpret_cast<const float4*>(sk_u + (size_t)s * elems)[i4];
        ag.x += vg.x; ag.y += vg.y; ag.z += vg.z; ag.w += vg.w;
        au.x += vu.x; au.y += vu.y; au.z += vu.z; au.w += vu.w;
    }
    float g[4] = {ag.x, ag.y, ag.z, ag.w};
    float u[4] = {au.x, au.y, au.z, au.w};
    float o[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float gv = g[k], uv = u[k];
        if (clamp > 0.0f) {
            gv = fminf(gv, clamp);
            uv = fminf(fmaxf(uv, -clamp), clamp);
        }
        o[k] = (gv / (1.0f + expf(-gv))) * uv;
    }
    reinterpret_cast<float4*>(out)[i4] = make_float4(o[0], o[1], o[2], o[3]);
}

inline uint32_t pick_split_k(uint32_t n_blocks, uint32_t m_blocks, uint32_t tiles_k) {
    uint32_t base_blocks = n_blocks * m_blocks;
    if (base_blocks >= 48u || tiles_k < 16u) return 1u;
    uint32_t target = 192u;
    uint32_t sk = (target + base_blocks - 1u) / base_blocks;
    uint32_t max_sk = (base_blocks <= 32u && tiles_k >= 128u) ? 8u : 4u;
    if (sk > max_sk) sk = max_sk;
    if (sk > tiles_k / 8u) sk = tiles_k / 8u;
    return sk < 1u ? 1u : sk;
}

template <int BITS>
__device__ __forceinline__ uint32_t smem_tile_get(const uint32_t* __restrict__ p, int idx) {
    constexpr int nwords = BITS * 4;
    int m;
    if constexpr ((nwords & (nwords - 1)) == 0) {
        m = idx & (nwords - 1);
    } else {
        m = (idx >= nwords) ? (idx - nwords) : idx;
    }
    return p[m];
}

template <int BITS>
__device__ __forceinline__ void dq4_mul1_h2_smem(const uint32_t* __restrict__ tptr, int t_offset,
                                                 uint32_t& h01_u32, uint32_t& h23_u32) {
    constexpr int step_hi = (BITS + 1) >> 1;
    if constexpr (BITS <= 8) {
        int b0 = (((t_offset + 257) * BITS) >> 1) - 16;
        int b2 = b0 + BITS + step_hi + 16;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        uint32_t s2 = (uint32_t)(((i2 + 1) << 5) - b2);
        uint32_t a = smem_tile_get<BITS>(tptr, i0);
        uint32_t b = smem_tile_get<BITS>(tptr, i2);
        uint32_t bits32 = __funnelshift_r(b, a, s2);
        uint32_t w3 = bits32 & 0xffffu;
        uint32_t w2 = (bits32 >> step_hi) & 0xffffu;
        uint32_t w1 = (bits32 >> BITS) & 0xffffu;
        uint32_t w0 = (bits32 >> (BITS + step_hi)) & 0xffffu;
        half2 h01 = decode_mul1_pair(w0, w1);
        half2 h23 = decode_mul1_pair(w2, w3);
        h01_u32 = *reinterpret_cast<const uint32_t*>(&h01);
        h23_u32 = *reinterpret_cast<const uint32_t*>(&h23);
    } else {
        int b0_a = (((t_offset + 257) * BITS) >> 1) - 16;
        int b2_a = b0_a + step_hi + 16;
        int i0_a = b0_a >> 5;
        int i2_a = (b2_a - 1) >> 5;
        uint32_t s2_a = (uint32_t)(((i2_a + 1) << 5) - b2_a);
        uint32_t aa = smem_tile_get<BITS>(tptr, i0_a);
        uint32_t ba = smem_tile_get<BITS>(tptr, i2_a);
        uint32_t bits32_a = __funnelshift_r(ba, aa, s2_a);
        uint32_t w1 = bits32_a & 0xffffu;
        uint32_t w0 = (bits32_a >> step_hi) & 0xffffu;

        int b0_b = (((t_offset + 259) * BITS) >> 1) - 16;
        int b2_b = b0_b + step_hi + 16;
        int i0_b = b0_b >> 5;
        int i2_b = (b2_b - 1) >> 5;
        uint32_t s2_b = (uint32_t)(((i2_b + 1) << 5) - b2_b);
        uint32_t ab = smem_tile_get<BITS>(tptr, i0_b);
        uint32_t bb = smem_tile_get<BITS>(tptr, i2_b);
        uint32_t bits32_b = __funnelshift_r(bb, ab, s2_b);
        uint32_t w3 = bits32_b & 0xffffu;
        uint32_t w2 = (bits32_b >> step_hi) & 0xffffu;

        half2 h01 = decode_mul1_pair(w0, w1);
        half2 h23 = decode_mul1_pair(w2, w3);
        h01_u32 = *reinterpret_cast<const uint32_t*>(&h01);
        h23_u32 = *reinterpret_cast<const uint32_t*>(&h23);
    }
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int4 ld_trellis_int4(const int4* p) {
    int4 v;
    asm volatile("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
#endif

template <int BITS>
__device__ __forceinline__ void prefetch_exl3_tile_l2(const uint32_t* tptr, uint32_t lane) {
    if (lane == 0u) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(tptr));
    } else if constexpr (BITS >= 9) {
        if (lane == 1u) {
            asm volatile("prefetch.global.L2 [%0];" :: "l"(tptr + 32u));
        }
    }
}

template <int BITS, bool ATOMIC_OUT, bool M_LE_8 = false>
__global__ void k_exl3_gemm_mma_16x128(const __half* __restrict__ xh,
                                       const uint32_t* __restrict__ trellis,
                                       const uint16_t* __restrict__ svh,
                                       float* __restrict__ y,
                                       uint32_t M, uint32_t N, uint32_t K, uint32_t split_k, bool n_major = false) {
    uint32_t n_blk = blockIdx.x;
    uint32_t m_base = blockIdx.y * 16u;
    uint32_t sk_id = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n || m_base >= M) return;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t m0 = m_base + gid;
    uint32_t m1 = m_base + gid + 8u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    size_t k_stride = n_major ? (8u * tile_words) : ((size_t)tiles_n * tile_words);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint32_t b_smem[3][8 * BITS * 4];
    constexpr uint32_t total_int4 = 8u * (uint32_t)BITS;
    size_t k_stride_int4 = k_stride >> 2;
    const int4* g_base = reinterpret_cast<const int4*>(
        trellis + (n_major ? (((size_t)n_blk * tiles_k + tk_start) * 8u * tile_words)
                           : (((size_t)tk_start * tiles_n + n_blk * 8u) * tile_words)));
    uint32_t tid_lin = threadIdx.x;
    if (tid_lin < total_int4) {
        cp_async_cg_16(&b_smem[0][tid_lin * 4u], g_base + tid_lin);
    }
    cp_async_commit();
    if (tk_start + 1u < tk_end && tid_lin < total_int4) {
        cp_async_cg_16(&b_smem[1][tid_lin * 4u], g_base + k_stride_int4 + tid_lin);
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    uint32_t stage = 0u;
    uint32_t wr_stage = 2u;
    const int4* g_pref = g_base + 2u * k_stride_int4;
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, g_pref += k_stride_int4) {
        if (tk + 2u < tk_end && tid_lin < total_int4) {
            cp_async_cg_16(&b_smem[wr_stage][tid_lin * 4u], g_pref + tid_lin);
        }
        cp_async_commit();

        const uint32_t* my_b = &b_smem[stage][warp * tile_words];
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
        dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);

        uint32_t kbase = tk << 4;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (m0 < M) {
            const __half* xp0 = xh + (size_t)m0 * K + kbase;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
        }
        if constexpr (!M_LE_8) {
            if (m1 < M) {
                const __half* xp1 = xh + (size_t)m1 * K + kbase;
                a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
            }
        }
        mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);

        cp_async_wait<1>();
        __syncthreads();
        wr_stage = stage;
        stage = (stage == 2u) ? 0u : (stage + 1u);
    }
    cp_async_wait<0>();
#else
    __shared__ uint32_t b_smem[8][BITS * 4];
    uint32_t* my_b = b_smem[warp];
    const uint32_t* t_ptr = trellis + (n_major ? ((((size_t)n_blk * tiles_k + tk_start) * 8u + warp) * tile_words)
                                               : (((size_t)tk_start * tiles_n + tn) * tile_words));
    int4 cur_v{};
    if (lane < (uint32_t)BITS) {
        cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(t_ptr) + lane);
    }
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, t_ptr += k_stride) {
        if (tk + 3u < tk_end) {
            prefetch_exl3_tile_l2<BITS>(t_ptr + 3u * k_stride, lane);
        }
        if (lane < (uint32_t)BITS) {
            reinterpret_cast<int4*>(my_b)[lane] = cur_v;
        }
        __syncwarp();
        if (tk + 1u < tk_end && lane < (uint32_t)BITS) {
            cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(t_ptr + k_stride) + lane);
        }
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
        dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);
        __syncwarp();

        uint32_t kbase = tk << 4;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (m0 < M) {
            const __half* xp0 = xh + (size_t)m0 * K + kbase;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
        }
        if constexpr (!M_LE_8) {
            if (m1 < M) {
                const __half* xp1 = xh + (size_t)m1 * K + kbase;
                a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
            }
        }
        mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
    }
#endif

    constexpr uint32_t SM_ROWS = M_LE_8 ? 8u : 16u;
    __shared__ float smem[SM_ROWS][128];
    uint32_t n_off = warp * 16u;
    smem[gid][n_off + tid * 2u] = c00;
    smem[gid][n_off + tid * 2u + 1u] = c01;
    smem[gid][n_off + 8u + tid * 2u] = c10;
    smem[gid][n_off + 8u + tid * 2u + 1u] = c11;
    if constexpr (!M_LE_8) {
        smem[gid + 8u][n_off + tid * 2u] = c02;
        smem[gid + 8u][n_off + tid * 2u + 1u] = c03;
        smem[gid + 8u][n_off + 8u + tid * 2u] = c12;
        smem[gid + 8u][n_off + 8u + tid * 2u + 1u] = c13;
    }
    __syncthreads();

    constexpr uint32_t R_MAX = M_LE_8 ? 1u : 2u;
    #pragma unroll
    for (uint32_t r = 0; r < R_MAX; ++r) {
        uint32_t rm = warp + r * 8u;
        if (m_base + rm < M) {
            uint32_t idx = lane * 4u;
            float v0 = smem[rm][idx + 0u];
            float v1 = smem[rm][idx + 1u];
            float v2 = smem[rm][idx + 2u];
            float v3 = smem[rm][idx + 3u];
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            uint32_t n0 = n_blk * 128u + idx;
            float* ym = (ATOMIC_OUT ? (y + (size_t)sk_id * (size_t)M * N) : y) + (size_t)(m_base + rm) * N + n0;
            float o0 = v0 * half_bits_to_f32(svh[n0 + 0u]);
            float o1 = v1 * half_bits_to_f32(svh[n0 + 1u]);
            float o2 = v2 * half_bits_to_f32(svh[n0 + 2u]);
            float o3 = v3 * half_bits_to_f32(svh[n0 + 3u]);
            *reinterpret_cast<float4*>(ym) = make_float4(o0, o1, o2, o3);
        }
    }
}

cublasHandle_t exl3_cublas_handle() {
    static cublasHandle_t h = nullptr;
    if (!h) {
        cublasCreate(&h);
    }
    return h;
}

struct Exl3PrefillScratch {
    __half* d_w = nullptr;
    size_t w_cap = 0;
    __half* ensure_w(size_t elems) {
        if (elems > w_cap) {
            if (d_w) cudaFree(d_w);
            cudaMalloc(&d_w, elems * sizeof(__half));
            w_cap = elems;
        }
        return d_w;
    }
};

Exl3PrefillScratch& exl3_prefill_scratch() {
    static Exl3PrefillScratch s;
    return s;
}

template <int BITS>
__device__ __forceinline__ void dq4_mul1_h2_smem_shfr(const uint32_t* __restrict__ tptr, int t_offset,
                                                      uint32_t& h01_u32, uint32_t& h23_u32) {
    constexpr int step_hi = (BITS + 1) >> 1;
    if constexpr (BITS <= 8) {
        int b0 = (((t_offset + 257) * BITS) >> 1) - 16;
        int b2 = b0 + BITS + step_hi + 16;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        uint32_t s2 = (uint32_t)(((i2 + 1) << 5) - b2);
        uint32_t a = smem_tile_get<BITS>(tptr, i0);
        uint32_t b = smem_tile_get<BITS>(tptr, i2);
        uint32_t bits32 = __funnelshift_r(b, a, s2);
        uint32_t w3 = bits32 & 0xffffu;
        uint32_t w2 = (bits32 >> step_hi) & 0xffffu;
        uint32_t w1 = (bits32 >> BITS) & 0xffffu;
        uint32_t w0 = (bits32 >> (BITS + step_hi)) & 0xffffu;
        half2 h01 = decode_mul1_pair(w0, w1);
        half2 h23 = decode_mul1_pair(w2, w3);
        h01_u32 = *reinterpret_cast<const uint32_t*>(&h01);
        h23_u32 = *reinterpret_cast<const uint32_t*>(&h23);
    } else {
        int b0_a = (((t_offset + 257) * BITS) >> 1) - 16;
        int b2_a = b0_a + step_hi + 16;
        int i0_a = b0_a >> 5;
        int i2_a = (b2_a - 1) >> 5;
        uint32_t s2_a = (uint32_t)(((i2_a + 1) << 5) - b2_a);
        uint32_t aa = smem_tile_get<BITS>(tptr, i0_a);
        uint32_t ba = smem_tile_get<BITS>(tptr, i2_a);
        uint32_t bits32_a = __funnelshift_r(ba, aa, s2_a);
        uint32_t w1 = bits32_a & 0xffffu;
        uint32_t w0 = (bits32_a >> step_hi) & 0xffffu;

        int b0_b = (((t_offset + 259) * BITS) >> 1) - 16;
        int b2_b = b0_b + step_hi + 16;
        int i0_b = b0_b >> 5;
        int i2_b = (b2_b - 1) >> 5;
        uint32_t s2_b = (uint32_t)(((i2_b + 1) << 5) - b2_b);
        uint32_t ab = smem_tile_get<BITS>(tptr, i0_b);
        uint32_t bb = smem_tile_get<BITS>(tptr, i2_b);
        uint32_t bits32_b = __funnelshift_r(bb, ab, s2_b);
        uint32_t w3 = bits32_b & 0xffffu;
        uint32_t w2 = (bits32_b >> step_hi) & 0xffffu;

        half2 h01 = decode_mul1_pair(w0, w1);
        half2 h23 = decode_mul1_pair(w2, w3);
        h01_u32 = *reinterpret_cast<const uint32_t*>(&h01);
        h23_u32 = *reinterpret_cast<const uint32_t*>(&h23);
    }
}

__global__ void k_hadamard128_post_inplace(float* __restrict__ y, const uint16_t* __restrict__ svh,
                                           uint32_t M, uint32_t N, uint32_t row_stride) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t n0 = blk * 128u + lane * 4u;
    if (m >= M || n0 >= N) return;
    float* ym = y + (size_t)m * row_stride + n0;
    float4 yv = *reinterpret_cast<const float4*>(ym);
    float v0 = yv.x, v1 = yv.y, v2 = yv.z, v3 = yv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    float4 sv = load_h4_as_f4(svh + n0);
    *reinterpret_cast<float4*>(ym) = make_float4(v0 * sv.x, v1 * sv.y, v2 * sv.z, v3 * sv.w);
}

template <int BITS>
__global__ void k_exl3_dequant_f16_rm(const uint32_t* __restrict__ trellis, __half* __restrict__ out_w,
                                      uint32_t N, uint32_t K, bool n_major = false) {
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    uint32_t total_tiles = tiles_k * tiles_n;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (warp_id >= total_tiles) return;

    uint32_t tk = warp_id / tiles_n;
    uint32_t tn = warp_id % tiles_n;
    constexpr size_t tile_words = (size_t)BITS * 4u;
    union alignas(16) WarpTileSmem {
        uint32_t b[BITS * 4];
        uint32_t out[16][12];
    };
    __shared__ WarpTileSmem smem[8];
    uint32_t* my_b = smem[warp].b;
    size_t tidx = n_major ? ((((size_t)(tn >> 3) * tiles_k + tk) * 8u) + (tn & 7u)) : (size_t)warp_id;
    const uint32_t* tptr = trellis + tidx * tile_words;
    if (lane < (uint32_t)BITS) {
        reinterpret_cast<int4*>(my_b)[lane] = reinterpret_cast<const int4*>(tptr)[lane];
    }
    __syncwarp();

    int t_off0 = (int)(lane * 8u);
    uint32_t b00, b01, b10, b11;
    dq4_mul1_h2_smem_shfr<BITS>(my_b, t_off0, b00, b01);
    dq4_mul1_h2_smem_shfr<BITS>(my_b, t_off0 + 4, b10, b11);
    __syncwarp();

    uint32_t r0 = (lane & 3u) << 1;
    uint32_t c0 = lane >> 2;
    uint32_t odd = c0 & 1u;
    uint32_t col_pair = c0 >> 1;
    auto pair_pack = [&](uint32_t v) -> uint32_t {
        uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 4);
        return odd ? __byte_perm(peer, v, 0x7632u) : __byte_perm(v, peer, 0x5410u);
    };
    uint32_t (*my_out)[12] = smem[warp].out;
    my_out[r0 + odd][col_pair] = pair_pack(b00);
    my_out[r0 + 8u + odd][col_pair] = pair_pack(b01);
    my_out[r0 + odd][col_pair + 4u] = pair_pack(b10);
    my_out[r0 + 8u + odd][col_pair + 4u] = pair_pack(b11);
    __syncwarp();

    uint32_t out_r = lane >> 1;
    uint32_t out_c_u32 = (lane & 1u) << 2;
    uint32_t out_c_h = (lane & 1u) << 3;
    size_t kbase = (size_t)(tk << 4);
    size_t nbase = (size_t)(tn << 4);
    int4 vec = *reinterpret_cast<const int4*>(&my_out[out_r][out_c_u32]);
    *reinterpret_cast<int4*>(out_w + (kbase + out_r) * N + nbase + out_c_h) = vec;
}

__device__ __forceinline__ void prefill_dense_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

template <int BITS, bool OUT_BF16, bool BETA_ADD = false, int M_TILES = 4, bool OUT_NEXT_XH_F16 = false>
__global__ __launch_bounds__(256, M_TILES == 8 ? 2 : 4) void k_exl3_prefill_dense_mma(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh,
    float* __restrict__ y_f32,
    uint16_t* __restrict__ y_bf16,
    uint32_t M, uint32_t N, uint32_t K, bool n_major = false,
    uint32_t groups = 1u, uint32_t group_stride_bytes = 0u,
    const uint16_t* __restrict__ next_suh = nullptr) {
    constexpr uint32_t M_TILE = (uint32_t)(M_TILES * 16);
    constexpr uint32_t M_SUBS = (uint32_t)(M_TILES / 4);
    uint32_t g = blockIdx.y;
    if (g >= groups) return;
    uint32_t m_blocks = (M + M_TILE - 1u) / M_TILE;
    uint32_t n_blocks = N >> 7;
    uint32_t linear_id = blockIdx.x;
    constexpr uint32_t kGroupM = 8u;
    uint32_t group_size = kGroupM * n_blocks;
    uint32_t group_id = linear_id / group_size;
    uint32_t first_m = group_id * kGroupM;
    uint32_t cur_group_m = min(m_blocks - first_m, kGroupM);
    uint32_t in_group = linear_id - group_id * group_size;
    uint32_t m_blk = first_m + (in_group % cur_group_m);
    uint32_t n_blk = in_group / cur_group_m;

    uint32_t m_base = m_blk * M_TILE;
    if (m_base >= M || n_blk >= n_blocks) return;
    uint32_t chunk_m = min(M_TILE, M - m_base);

    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tiles_k == 0u) return;

    if (groups > 1u) {
        trellis = reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint8_t*>(trellis) + (size_t)g * group_stride_bytes);
        svh = svh + (size_t)g * N;
    }
    size_t x_row_stride = (size_t)groups * K;
    size_t y_row_stride = (size_t)groups * N;

    uint32_t tid_cta = threadIdx.x;
    uint32_t warp = tid_cta >> 5;
    uint32_t lane = tid_cta & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;

    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 8u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 16u * (uint32_t)BITS;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kDenseStages = (BITS <= 10) ? 3 : 2;
    __shared__ union {
        struct {
            alignas(16) uint16_t a_smem[kDenseStages][M_TILE][32];
            alignas(16) uint32_t b_smem[kDenseStages][2 * 8 * BITS * 4];
        } main;
        alignas(16) float epi[16][136];
    } smem_u;
#else
    __shared__ union {
        struct {
            alignas(16) uint16_t a_smem[M_TILE][32];
            alignas(16) uint32_t b_smem[2 * 8 * BITS * 4];
        } main;
        alignas(16) float epi[16][136];
    } smem_u;
#endif

    float c[M_TILES][8];
    #pragma unroll
    for (int mb = 0; mb < M_TILES; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    uint32_t lr = tid_cta >> 2;
    uint32_t lc_chunk = tid_cta & 3u;
    uint32_t swiz_chunk = lc_chunk ^ ((lr >> 1) & 3u);
    const __half* xh_base[M_SUBS];
    bool valid_a[M_SUBS];
    #pragma unroll
    for (uint32_t sub = 0u; sub < M_SUBS; ++sub) {
        uint32_t row = lr + sub * 64u;
        valid_a[sub] = (row < chunk_m);
        xh_base[sub] = valid_a[sub] ? (xh + (size_t)(m_base + row) * x_row_stride + (size_t)g * K + lc_chunk * 8u) : nullptr;
    }

    uint32_t k_sub_b = (tid_cta >= n_b_int4_1k) ? 1u : 0u;
    uint32_t b_idx = tid_cta - k_sub_b * n_b_int4_1k;
    bool do_b = (tid_cta < n_b_int4_2k);

    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    #pragma unroll
    for (uint32_t sub = 0u; sub < M_SUBS; ++sub) {
        if (!valid_a[sub]) {
            uint32_t row = lr + sub * 64u;
            #pragma unroll
            for (int st = 0; st < kDenseStages; ++st) {
                *reinterpret_cast<int4*>(&smem_u.main.a_smem[st][row][swiz_chunk * 8u]) = make_int4(0, 0, 0, 0);
            }
        }
    }
    auto issue_stage = [&](uint32_t st, uint32_t tk_idx) {
        #pragma unroll
        for (uint32_t sub = 0u; sub < M_SUBS; ++sub) {
            if (valid_a[sub]) {
                cp_async_cg_16(&smem_u.main.a_smem[st][lr + sub * 64u][swiz_chunk * 8u], xh_base[sub] + (tk_idx << 4));
            }
        }
        if (do_b) {
            size_t woff = n_major ? (((size_t)n_blk * tiles_k + tk_idx + k_sub_b) * 8u * tile_words)
                                  : (((size_t)(tk_idx + k_sub_b) * tiles_n + n_blk * 8u) * tile_words);
            cp_async_cg_16(reinterpret_cast<int4*>(smem_u.main.b_smem[st]) + tid_cta,
                           reinterpret_cast<const int4*>(trellis + woff) + b_idx);
        }
        cp_async_commit();
    };
    issue_stage(0u, 0u);
    if (2u < tiles_k) {
        issue_stage(1u, 2u);
    } else {
        cp_async_commit();
    }

    if constexpr (kDenseStages == 3) {
        cp_async_wait<1>();
        __syncthreads();
        uint32_t stage = 0u;
        for (uint32_t tk = 0u; tk < tiles_k; tk += 2u) {
            uint32_t st_wr = (stage == 0u) ? 2u : (stage - 1u);
            if (tk + 4u < tiles_k) {
                issue_stage(st_wr, tk + 4u);
            } else {
                cp_async_commit();
            }

            #pragma unroll
            for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
                const uint32_t* tptr = smem_u.main.b_smem[stage] + (k_sub * 8u + warp) * tile_words;
                uint32_t b00, b01, b10, b11;
                dq4_mul1_h2_smem_shfr<BITS>(tptr, t_off0, b00, b01);
                dq4_mul1_h2_smem_shfr<BITS>(tptr, t_off1, b10, b11);

                #pragma unroll
                for (uint32_t mb = 0u; mb < (uint32_t)M_TILES; ++mb) {
                    if (mb * 16u >= chunk_m) break;
                    uint32_t a_row = mb * 16u + (lane & 15u);
                    uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                    uint32_t a0, a1, a2, a3;
                    prefill_dense_ldmatrix_x4(a0, a1, a2, a3, &smem_u.main.a_smem[stage][a_row][a_col_chunk * 8u]);
                    mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                }
            }
            cp_async_wait<1>();
            __syncthreads();
            stage = (stage == 2u) ? 0u : (stage + 1u);
        }
        cp_async_wait<0>();
        __syncthreads();
    } else {
        uint32_t stage = 0u;
        for (uint32_t tk = 0u; tk < tiles_k; tk += 2u, stage ^= 1u) {
            cp_async_wait<1>();
            __syncthreads();

            #pragma unroll
            for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
                const uint32_t* tptr = smem_u.main.b_smem[stage] + (k_sub * 8u + warp) * tile_words;
                uint32_t b00, b01, b10, b11;
                dq4_mul1_h2_smem_shfr<BITS>(tptr, t_off0, b00, b01);
                dq4_mul1_h2_smem_shfr<BITS>(tptr, t_off1, b10, b11);

                #pragma unroll
                for (uint32_t mb = 0u; mb < (uint32_t)M_TILES; ++mb) {
                    if (mb * 16u >= chunk_m) break;
                    uint32_t a_row = mb * 16u + (lane & 15u);
                    uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                    uint32_t a0, a1, a2, a3;
                    prefill_dense_ldmatrix_x4(a0, a1, a2, a3, &smem_u.main.a_smem[stage][a_row][a_col_chunk * 8u]);
                    mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                }
            }
            __syncthreads();
            if (tk + 4u < tiles_k) {
                issue_stage(stage, tk + 4u);
            } else {
                cp_async_commit();
            }
        }
        cp_async_wait<0>();
        __syncthreads();
    }
#else
    int4 next_a[M_SUBS];
    int4 next_b{};
    #pragma unroll
    for (uint32_t sub = 0u; sub < M_SUBS; ++sub) {
        next_a[sub] = valid_a[sub] ? __ldg(reinterpret_cast<const int4*>(xh_base[sub])) : make_int4(0, 0, 0, 0);
    }
    if (do_b) {
        size_t woff0 = n_major ? (((size_t)n_blk * tiles_k + k_sub_b) * 8u * tile_words)
                               : (((size_t)k_sub_b * tiles_n + n_blk * 8u) * tile_words);
        next_b = ld_trellis_int4(reinterpret_cast<const int4*>(trellis + woff0) + b_idx);
    }

    for (uint32_t tk = 0u; tk < tiles_k; tk += 2u) {
        #pragma unroll
        for (uint32_t sub = 0u; sub < M_SUBS; ++sub) {
            *reinterpret_cast<int4*>(&smem_u.main.a_smem[lr + sub * 64u][swiz_chunk * 8u]) = next_a[sub];
        }
        if (do_b) {
            reinterpret_cast<int4*>(smem_u.main.b_smem)[tid_cta] = next_b;
        }
        __syncthreads();

        if (tk + 2u < tiles_k) {
            uint32_t kbase_n = (tk + 2u) << 4;
            #pragma unroll
            for (uint32_t sub = 0u; sub < M_SUBS; ++sub) {
                if (valid_a[sub]) {
                    next_a[sub] = __ldg(reinterpret_cast<const int4*>(xh_base[sub] + kbase_n));
                }
            }
            if (do_b) {
                size_t woff = n_major ? (((size_t)n_blk * tiles_k + tk + 2u + k_sub_b) * 8u * tile_words)
                                      : (((size_t)(tk + 2u + k_sub_b) * tiles_n + n_blk * 8u) * tile_words);
                next_b = ld_trellis_int4(reinterpret_cast<const int4*>(trellis + woff) + b_idx);
            }
        }

        #pragma unroll
        for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
            const uint32_t* tptr = smem_u.main.b_smem + (k_sub * 8u + warp) * tile_words;
            uint32_t b00, b01, b10, b11;
            dq4_mul1_h2_smem_shfr<BITS>(tptr, t_off0, b00, b01);
            dq4_mul1_h2_smem_shfr<BITS>(tptr, t_off1, b10, b11);

            #pragma unroll
            for (uint32_t mb = 0u; mb < (uint32_t)M_TILES; ++mb) {
                if (mb * 16u >= chunk_m) break;
                uint32_t a_row = mb * 16u + (lane & 15u);
                uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                uint32_t a0, a1, a2, a3;
                prefill_dense_ldmatrix_x4(a0, a1, a2, a3, &smem_u.main.a_smem[a_row][a_col_chunk * 8u]);
                mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
            }
        }
        __syncthreads();
    }
#endif

    uint32_t n_off = warp * 16u;
    uint32_t idx = lane * 4u;
    uint32_t n0 = n_blk * 128u + idx;
    float4 sv = load_h4_as_f4(svh + n0);
    float4 nsu = make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    if constexpr (OUT_NEXT_XH_F16) {
        nsu = load_h4_as_f4(next_suh + (size_t)g * N + n0);
    }

    for (uint32_t mb = 0u; mb < (uint32_t)M_TILES; ++mb) {
        if (mb * 16u >= chunk_m) break;
        uint32_t sub_m = min(16u, chunk_m - mb * 16u);
        *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][0], c[mb][1]);
        *reinterpret_cast<float2*>(&smem_u.epi[gid + 8u][n_off + tid * 2u]) = make_float2(c[mb][2], c[mb][3]);
        *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][4], c[mb][5]);
        *reinterpret_cast<float2*>(&smem_u.epi[gid + 8u][n_off + 8u + tid * 2u]) = make_float2(c[mb][6], c[mb][7]);
        __syncthreads();

        #pragma unroll
        for (uint32_t r = 0u; r < 2u; ++r) {
            uint32_t rm = warp + r * 8u;
            if (rm < sub_m) {
                float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[rm][idx]);
                warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
                float o0 = v.x * sv.x;
                float o1 = v.y * sv.y;
                float o2 = v.z * sv.z;
                float o3 = v.w * sv.w;
                size_t out_off = (size_t)(m_base + mb * 16u + rm) * y_row_stride + (size_t)g * N + n0;
                if constexpr (OUT_NEXT_XH_F16) {
                    o0 *= nsu.x;
                    o1 *= nsu.y;
                    o2 *= nsu.z;
                    o3 *= nsu.w;
                    warp_fwht128_f4(o0, o1, o2, o3, (int)lane);
                    store_f4_as_h4(reinterpret_cast<__half*>(y_bf16) + out_off, o0, o1, o2, o3);
                } else if constexpr (OUT_BF16) {
                    if constexpr (BETA_ADD) {
                        float4 prev = load_bf16_4_as_f4(y_bf16 + out_off);
                        o0 += prev.x;
                        o1 += prev.y;
                        o2 += prev.z;
                        o3 += prev.w;
                    }
                    store_f4_as_bf16_4(y_bf16 + out_off, o0, o1, o2, o3);
                } else {
                    if constexpr (BETA_ADD) {
                        float4 prev = *reinterpret_cast<const float4*>(y_f32 + out_off);
                        o0 += prev.x;
                        o1 += prev.y;
                        o2 += prev.z;
                        o3 += prev.w;
                    }
                    *reinterpret_cast<float4*>(y_f32 + out_off) = make_float4(o0, o1, o2, o3);
                }
            }
        }
        if (mb + 1u < (uint32_t)M_TILES && (mb + 1u) * 16u < chunk_m) {
            __syncthreads();
        }
    }
}

template <int BITS, bool COMPUTE_AMAX>
__global__ void k_exl3_dequant_fwht_svh_to_fp8(const uint32_t* __restrict__ trellis,
                                               const uint16_t* __restrict__ svh,
                                               __nv_fp8_e4m3* __restrict__ out_w_fp8,
                                               uint32_t* __restrict__ d_amax_u,
                                               const float* __restrict__ d_scale_w,
                                               uint32_t N, uint32_t K, bool n_major) {
    uint32_t n_blk = blockIdx.x;
    uint32_t tk = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    uint32_t tn = n_blk * 8u + warp;

    constexpr size_t tile_words = (size_t)BITS * 4u;
    __shared__ uint32_t smem_b[8][BITS * 4];
    __shared__ uint32_t smem_f16[16][64];
    __shared__ uint8_t smem_fp8[128][16];

    uint32_t* my_b = smem_b[warp];
    size_t tidx = n_major ? ((((size_t)(tn >> 3) * tiles_k + tk) * 8u) + (tn & 7u)) : ((size_t)tk * tiles_n + tn);
    const uint32_t* tptr = trellis + tidx * tile_words;
    if (lane < (uint32_t)BITS) {
        reinterpret_cast<int4*>(my_b)[lane] = reinterpret_cast<const int4*>(tptr)[lane];
    }
    __syncwarp();

    int t_off0 = (int)(lane * 8u);
    uint32_t b00, b01, b10, b11;
    dq4_mul1_h2_smem_shfr<BITS>(my_b, t_off0, b00, b01);
    dq4_mul1_h2_smem_shfr<BITS>(my_b, t_off0 + 4, b10, b11);

    uint32_t r0 = (lane & 3u) << 1;
    uint32_t c0 = lane >> 2;
    uint32_t odd = c0 & 1u;
    uint32_t col_pair = c0 >> 1;
    auto pair_pack = [&](uint32_t v) -> uint32_t {
        uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 4);
        return odd ? __byte_perm(peer, v, 0x7632u) : __byte_perm(v, peer, 0x5410u);
    };
    uint32_t w_col = warp * 8u;
    smem_f16[r0 + odd][w_col + col_pair] = pair_pack(b00);
    smem_f16[r0 + 8u + odd][w_col + col_pair] = pair_pack(b01);
    smem_f16[r0 + odd][w_col + col_pair + 4u] = pair_pack(b10);
    smem_f16[r0 + 8u + odd][w_col + col_pair + 4u] = pair_pack(b11);
    __syncthreads();

    uint32_t n0 = n_blk * 128u + lane * 4u;
    float4 sv = load_h4_as_f4(svh + n0);
    float inv_sw = COMPUTE_AMAX ? 1.0f : (1.0f / d_scale_w[0]);
    float mx = 0.0f;

    #pragma unroll
    for (uint32_t ri = 0u; ri < 2u; ++ri) {
        uint32_t r = warp * 2u + ri;
        uint2 u = *reinterpret_cast<const uint2*>(&smem_f16[r][lane * 2u]);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        float v0 = f0.x, v1 = f0.y, v2 = f1.x, v3 = f1.y;
        warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
        v0 *= sv.x; v1 *= sv.y; v2 *= sv.z; v3 *= sv.w;
        if constexpr (COMPUTE_AMAX) {
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        } else {
            __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(v0 * inv_sw, v1 * inv_sw), __NV_SATFINITE, __NV_E4M3);
            __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(v2 * inv_sw, v3 * inv_sw), __NV_SATFINITE, __NV_E4M3);
            uint32_t nl = lane * 4u;
            smem_fp8[nl + 0u][r] = (uint8_t)(p0 & 0xFFu);
            smem_fp8[nl + 1u][r] = (uint8_t)(p0 >> 8);
            smem_fp8[nl + 2u][r] = (uint8_t)(p1 & 0xFFu);
            smem_fp8[nl + 3u][r] = (uint8_t)(p1 >> 8);
        }
    }

    if constexpr (COMPUTE_AMAX) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if (lane == 0u && mx > 0.0f) atomicMax(d_amax_u, __float_as_uint(mx));
    } else {
        __syncthreads();
        if (threadIdx.x < 128u) {
            uint32_t nl = threadIdx.x;
            *reinterpret_cast<uint4*>(out_w_fp8 + (size_t)(n_blk * 128u + nl) * K + (size_t)tk * 16u) =
                *reinterpret_cast<const uint4*>(&smem_fp8[nl][0]);
        }
    }
}

__global__ void k_exl3_amax_f16(const __half* __restrict__ x, uint32_t* __restrict__ amax_u, size_t n) {
    float mx = 0.0f;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    size_t nv = n >> 3;
    for (size_t i = idx; i < nv; i += stride) {
        uint4 v = xv[i];
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((threadIdx.x & 31u) == 0u && mx > 0.0f) atomicMax(amax_u, __float_as_uint(mx));
}

__global__ void k_exl3_quant_f16_to_fp8(const __half* __restrict__ x, __nv_fp8_e4m3* __restrict__ out,
                                        const uint32_t* __restrict__ amax_u, float* __restrict__ scale_out, size_t n) {
    float amax = __uint_as_float(amax_u[0]);
    float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    float inv = 1.0f / scale;
    if (blockIdx.x == 0u && threadIdx.x == 0u) scale_out[0] = scale;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    uint2* ov = reinterpret_cast<uint2*>(out);
    size_t nv = n >> 3;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if (inv > 1e-4f && inv < 60000.0f) {
        __half2 hinv = __float2half2_rn(inv);
        for (size_t i = idx; i < nv; i += stride) {
            uint4 v = __ldg(xv + i);
            __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&v.x), hinv);
            __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&v.y), hinv);
            __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&v.z), hinv);
            __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&v.w), hinv);
            uint16_t p0, p1, p2, p3;
            asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(p0) : "r"(*reinterpret_cast<const uint32_t*>(&h0)));
            asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(p1) : "r"(*reinterpret_cast<const uint32_t*>(&h1)));
            asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(p2) : "r"(*reinterpret_cast<const uint32_t*>(&h2)));
            asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(p3) : "r"(*reinterpret_cast<const uint32_t*>(&h3)));
            __stcs(ov + i, make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16)));
        }
        return;
    }
#endif
    for (size_t i = idx; i < nv; i += stride) {
        uint4 v = __ldg(xv + i);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3);
        __stcs(ov + i, make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16)));
    }
}

__global__ void k_exl3_amax_f16_strided(const __half* __restrict__ x, uint32_t* __restrict__ amax_u,
                                        uint32_t M, uint32_t K, uint32_t row_stride, uint32_t col_off) {
    float mx = 0.0f;
    uint32_t kv = K >> 3;
    size_t total = (size_t)M * kv;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < total; i += stride) {
        uint32_t m = (uint32_t)(i / kv);
        uint32_t c = (uint32_t)(i - (size_t)m * kv);
        uint4 v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * row_stride + col_off + (c << 3)));
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((threadIdx.x & 31u) == 0u && mx > 0.0f) atomicMax(amax_u, __float_as_uint(mx));
}

__global__ void k_exl3_quant_f16_to_fp8_strided(const __half* __restrict__ x, __nv_fp8_e4m3* __restrict__ out,
                                                const uint32_t* __restrict__ amax_u, float* __restrict__ scale_out,
                                                uint32_t M, uint32_t K, uint32_t row_stride, uint32_t col_off) {
    float amax = __uint_as_float(amax_u[0]);
    float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    float inv = 1.0f / scale;
    if (blockIdx.x == 0u && threadIdx.x == 0u) scale_out[0] = scale;
    uint32_t kv = K >> 3;
    size_t total = (size_t)M * kv;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    uint2* ov = reinterpret_cast<uint2*>(out);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    if (inv > 1e-4f && inv < 60000.0f) {
        __half2 hinv = __float2half2_rn(inv);
        for (size_t i = idx; i < total; i += stride) {
            uint32_t m = (uint32_t)(i / kv);
            uint32_t c = (uint32_t)(i - (size_t)m * kv);
            uint4 v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * row_stride + col_off + (c << 3)));
            __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&v.x), hinv);
            __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&v.y), hinv);
            __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&v.z), hinv);
            __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&v.w), hinv);
            uint16_t p0, p1, p2, p3;
            asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(p0) : "r"(*reinterpret_cast<const uint32_t*>(&h0)));
            asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(p1) : "r"(*reinterpret_cast<const uint32_t*>(&h1)));
            asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(p2) : "r"(*reinterpret_cast<const uint32_t*>(&h2)));
            asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(p3) : "r"(*reinterpret_cast<const uint32_t*>(&h3)));
            __stcs(ov + i, make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16)));
        }
        return;
    }
#endif
    for (size_t i = idx; i < total; i += stride) {
        uint32_t m = (uint32_t)(i / kv);
        uint32_t c = (uint32_t)(i - (size_t)m * kv);
        uint4 v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)m * row_stride + col_off + (c << 3)));
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * inv, f0.y * inv), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(f1.x * inv, f1.y * inv), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p2 = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * inv, f2.y * inv), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p3 = __nv_cvt_float2_to_fp8x2(make_float2(f3.x * inv, f3.y * inv), __NV_SATFINITE, __NV_E4M3);
        __stcs(ov + i, make_uint2((uint32_t)p0 | ((uint32_t)p1 << 16), (uint32_t)p2 | ((uint32_t)p3 << 16)));
    }
}

__global__ void k_bf16_hadamard128_pre_inplace_f16(uint16_t* __restrict__ buf,
                                                   const uint16_t* __restrict__ next_suh,
                                                   uint32_t M, uint32_t K,
                                                   uint32_t* __restrict__ amax_u = nullptr) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    size_t off = (size_t)m * K + k0;
    uint2 u = *reinterpret_cast<const uint2*>(buf + off);
    float4 sv = load_h4_as_f4(next_suh + k0);
    float v0 = __uint_as_float((u.x & 0xFFFFu) << 16) * sv.x;
    float v1 = __uint_as_float(u.x & 0xFFFF0000u) * sv.y;
    float v2 = __uint_as_float((u.y & 0xFFFFu) << 16) * sv.z;
    float v3 = __uint_as_float(u.y & 0xFFFF0000u) * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(reinterpret_cast<__half*>(buf) + off, v0, v1, v2, v3);
    if (amax_u) {
        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, s));
        if (lane == 0u && mx > 0.0f) atomicMax(amax_u, __float_as_uint(mx));
    }
}

struct Exl3Fp8DenseState {
    std::mutex mu;
    cublasLtHandle_t lt = nullptr;
    bool initialized = false;
    bool enabled = false;
    __nv_fp8_e4m3* d_w = nullptr;
    size_t cap_w = 0;
    __nv_fp8_e4m3* d_x = nullptr;
    size_t cap_x = 0;
    void* d_ws = nullptr;
    size_t ws_bytes = 4u * 1024u * 1024u;
    uint32_t* d_amax_u = nullptr;
    uint32_t* d_pre_amax = nullptr;
    struct PreAmaxSlot {
        const void* ptr = nullptr;
        size_t elems = 0;
        cudaStream_t stream = nullptr;
    } pre_amax[2];
    float* d_scale_x = nullptr;
    float* d_scale_w_pool = nullptr;
    uint32_t scale_w_cap = 4096u;
    uint32_t scale_w_used = 0u;
    cudaStream_t last_stream = nullptr;
    cudaEvent_t ev_done = nullptr;
    bool ev_recorded = false;
    std::unordered_map<const void*, uint32_t> scale_w_idx;
    struct AlgoKey {
        uint32_t M, N, K, ldc;
        bool out_bf16;
        bool operator==(const AlgoKey& o) const { return M == o.M && N == o.N && K == o.K && ldc == o.ldc && out_bf16 == o.out_bf16; }
    };
    struct AlgoKeyHash {
        size_t operator()(const AlgoKey& k) const {
            return ((size_t)k.M * 1315423911u) ^ ((size_t)k.N * 2654435761u) ^ ((size_t)k.K * 97u) ^ ((size_t)k.ldc * 31u) ^ (size_t)k.out_bf16;
        }
    };
    struct CachedAlgo {
        bool ok = false;
        cublasLtMatmulAlgo_t algo{};
    };
    std::unordered_map<AlgoKey, CachedAlgo, AlgoKeyHash> algo_cache;

    bool init_if_needed() {
        if (initialized) return enabled;
        initialized = true;
        const char* env = std::getenv("WARPGRID_EXL3_FP8_DENSE");
        if (env && env[0] == '0') { enabled = false; return false; }
        int dev = 0, cc_major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cc_major < 9) {
            enabled = false;
            return false;
        }
        if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) { enabled = false; return false; }
        if (cudaMalloc(&d_ws, ws_bytes) != cudaSuccess ||
            cudaMalloc(&d_amax_u, sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_pre_amax, 2u * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&d_scale_x, sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scale_w_pool, scale_w_cap * sizeof(float)) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_done, cudaEventDisableTiming) != cudaSuccess) {
            enabled = false;
            return false;
        }
        enabled = true;
        return true;
    }

    uint32_t* prepare_pre_amax(int slot, const void* ptr, size_t elems, cudaStream_t stream) {
        if (!init_if_needed() || slot < 0 || slot > 1) return nullptr;
        pre_amax[slot] = {ptr, elems, stream};
        cudaMemsetAsync(d_pre_amax + slot, 0, sizeof(uint32_t), stream);
        return d_pre_amax + slot;
    }

    uint32_t* consume_pre_amax(const void* ptr, size_t elems, cudaStream_t stream) {
        for (int s = 0; s < 2; ++s) {
            if (pre_amax[s].ptr == ptr && pre_amax[s].elems == elems && pre_amax[s].stream == stream) {
                pre_amax[s] = {};
                return d_pre_amax + s;
            }
        }
        return nullptr;
    }

    void invalidate_pre_amax(const void* ptr) {
        for (int s = 0; s < 2; ++s) {
            if (pre_amax[s].ptr == ptr) {
                pre_amax[s] = {};
            }
        }
    }

    bool ensure_buffers(size_t need_w, size_t need_x) {
        if (need_w > cap_w) {
            if (d_w) cudaFree(d_w);
            d_w = nullptr;
            cap_w = 0;
            if (cudaMalloc(&d_w, need_w) != cudaSuccess) return false;
            cap_w = need_w;
        }
        if (need_x > cap_x) {
            if (d_x) cudaFree(d_x);
            d_x = nullptr;
            cap_x = 0;
            if (cudaMalloc(&d_x, need_x) != cudaSuccess) return false;
            cap_x = need_x;
        }
        return true;
    }
};

Exl3Fp8DenseState& exl3_fp8_dense_state() {
    static Exl3Fp8DenseState s;
    return s;
}

template <int BITS, bool OUT_BF16, bool BETA_ADD>
bool try_exl3_prefill_dense_fp8(const __half* xh, const uint32_t* trellis, const uint16_t* svh,
                                float* y_f32, uint16_t* y_bf16,
                                uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream, bool n_major) {
    if (M < 512u || N < 512u || K < 1024u || (M & 15u) != 0u || (uint64_t)M * N * K < 4000000000ull) {
        Exl3Fp8DenseState& st = exl3_fp8_dense_state();
        std::lock_guard<std::mutex> lk(st.mu);
        st.invalidate_pre_amax(xh);
        return false;
    }
    Exl3Fp8DenseState& st = exl3_fp8_dense_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.init_if_needed()) return false;
    if (!st.ensure_buffers((size_t)N * K, (size_t)M * K)) return false;
    if (st.ev_recorded && stream != st.last_stream) {
        cudaStreamWaitEvent(stream, st.ev_done, 0);
    }

    const float* d_sw = nullptr;
    auto it_sw = st.scale_w_idx.find(trellis);
    if (it_sw != st.scale_w_idx.end()) {
        d_sw = st.d_scale_w_pool + it_sw->second;
    } else {
        if (st.scale_w_used >= st.scale_w_cap) return false;
        cudaMemsetAsync(st.d_amax_u, 0, sizeof(uint32_t), stream);
        k_exl3_dequant_fwht_svh_to_fp8<BITS, true><<<dim3(N >> 7, K >> 4, 1u), 256u, 0, stream>>>(
            trellis, svh, nullptr, st.d_amax_u, nullptr, N, K, n_major);
        uint32_t h_amax_u = 0u;
        cudaMemcpyAsync(&h_amax_u, st.d_amax_u, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        float amax = 0.0f;
        std::memcpy(&amax, &h_amax_u, sizeof(float));
        float sw = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
        uint32_t slot = st.scale_w_used++;
        cudaMemcpyAsync(st.d_scale_w_pool + slot, &sw, sizeof(float), cudaMemcpyHostToDevice, stream);
        st.scale_w_idx.emplace(trellis, slot);
        d_sw = st.d_scale_w_pool + slot;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layC = nullptr;
    cudaDataType_t out_type = OUT_BF16 ? CUDA_R_16BF : CUDA_R_32F;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sw, sizeof(d_sw));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &st.d_scale_x, sizeof(st.d_scale_x));

    if (cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layC, out_type, N, M, N) != CUBLAS_STATUS_SUCCESS) {
        if (layB) cublasLtMatrixLayoutDestroy(layB);
        if (layA) cublasLtMatrixLayoutDestroy(layA);
        if (layC) cublasLtMatrixLayoutDestroy(layC);
        cublasLtMatmulDescDestroy(desc);
        return false;
    }

    Exl3Fp8DenseState::AlgoKey key{M, N, K, N, OUT_BF16};
    auto it_a = st.algo_cache.find(key);
    Exl3Fp8DenseState::CachedAlgo ca{};
    if (it_a != st.algo_cache.end()) {
        ca = it_a->second;
    } else {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &st.ws_bytes, sizeof(st.ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(st.lt, desc, layB, layA, layC, layC, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS &&
            returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
            ca.ok = true;
            ca.algo = heur.algo;
        }
        cublasLtMatmulPreferenceDestroy(pref);
        st.algo_cache.emplace(key, ca);
    }

    if (!ca.ok) {
        cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layA);
        cublasLtMatrixLayoutDestroy(layC);
        cublasLtMatmulDescDestroy(desc);
        return false;
    }

    k_exl3_dequant_fwht_svh_to_fp8<BITS, false><<<dim3(N >> 7, K >> 4, 1u), 256u, 0, stream>>>(
        trellis, svh, st.d_w, nullptr, d_sw, N, K, n_major);
    uint32_t* amax_src = st.consume_pre_amax(xh, (size_t)M * K, stream);
    if (!amax_src) {
        cudaMemsetAsync(st.d_amax_u, 0, sizeof(uint32_t), stream);
        k_exl3_amax_f16<<<256u, 256u, 0, stream>>>(xh, st.d_amax_u, (size_t)M * K);
        amax_src = st.d_amax_u;
    }
    k_exl3_quant_f16_to_fp8<<<256u, 256u, 0, stream>>>(xh, st.d_x, amax_src, st.d_scale_x, (size_t)M * K);

    float alpha = 1.0f;
    float beta = BETA_ADD ? 1.0f : 0.0f;
    void* out_ptr = OUT_BF16 ? static_cast<void*>(y_bf16) : static_cast<void*>(y_f32);
    cublasStatus_t stat = cublasLtMatmul(
        st.lt, desc, &alpha, st.d_w, layB, st.d_x, layA, &beta, out_ptr, layC, out_ptr, layC,
        &ca.algo, st.d_ws, st.ws_bytes, stream);
    cudaEventRecord(st.ev_done, stream);
    st.last_stream = stream;
    st.ev_recorded = true;

    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
    return stat == CUBLAS_STATUS_SUCCESS;
}

template <int BITS, bool OUT_BF16, bool BETA_ADD = false>
void dispatch_prefill_dense_bits(const __half* xh, const uint32_t* trellis, const uint16_t* svh,
                           float* y_f32, uint16_t* y_bf16,
                           uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream, bool n_major = false) {
    if (M >= 512u) {
        uint32_t m_main = M & ~15u;
        if (try_exl3_prefill_dense_fp8<BITS, OUT_BF16, BETA_ADD>(xh, trellis, svh, y_f32, y_bf16, m_main, N, K, stream, n_major)) {
            uint32_t m_rem = M - m_main;
            if (m_rem > 0u) {
                uint32_t n_blocks = N >> 7;
                uint32_t m_blocks = (m_rem + 63u) >> 6;
                k_exl3_prefill_dense_mma<BITS, OUT_BF16, BETA_ADD, 4><<<m_blocks * n_blocks, 256, 0, stream>>>(
                    xh + (size_t)m_main * K, trellis, svh,
                    y_f32 ? (y_f32 + (size_t)m_main * N) : nullptr,
                    y_bf16 ? (y_bf16 + (size_t)m_main * N) : nullptr,
                    m_rem, N, K, n_major);
            }
            return;
        }
    }
    uint32_t n_blocks = N >> 7;
    uint32_t m_blocks_128 = (M + 127u) >> 7;
    if (M >= 128u && (M >= 256u || m_blocks_128 * n_blocks >= 48u)) {
        k_exl3_prefill_dense_mma<BITS, OUT_BF16, BETA_ADD, 8><<<m_blocks_128 * n_blocks, 256, 0, stream>>>(
            xh, trellis, svh, y_f32, y_bf16, M, N, K, n_major);
    } else {
        uint32_t m_blocks = (M + 63u) >> 6;
        k_exl3_prefill_dense_mma<BITS, OUT_BF16, BETA_ADD, 4><<<m_blocks * n_blocks, 256, 0, stream>>>(
            xh, trellis, svh, y_f32, y_bf16, M, N, K, n_major);
    }
}

template <int BITS, bool SPLIT_K>
__device__ __forceinline__ void exl3_dense_4w_ksplit_core(
    const __half* __restrict__ xh_base,
    uint32_t x_row_stride,
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh,
    float* __restrict__ out_base,
    uint32_t y_row_stride,
    size_t sk_stride_elems,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t n_blk, uint32_t sk_id, uint32_t split_k, bool n_major = false) {
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    uint32_t tk_per = SPLIT_K ? ((tiles_k + split_k - 1u) / split_k) : tiles_k;
    uint32_t cta_tk0 = sk_id * tk_per;
    uint32_t cta_tk1 = min(tiles_k, cta_tk0 + tk_per);
    if (cta_tk0 >= cta_tk1) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

    uint32_t cta_ntk = cta_tk1 - cta_tk0;
    uint32_t w_per = (cta_ntk + 3u) >> 2;
    uint32_t w_tk0 = cta_tk0 + warp * w_per;
    uint32_t w_tk1 = min(cta_tk1, w_tk0 + w_per);

    constexpr uint32_t tile_words = (uint32_t)(BITS * 4);
    constexpr uint32_t blk_int4 = 8u * (uint32_t)BITS;
    constexpr uint32_t N_PASS = (blk_int4 + 31u) >> 5;
    size_t k_stride_int4 = n_major ? (size_t)blk_int4 : (((size_t)tiles_n * tile_words) >> 2);

    __shared__ union {
        alignas(16) uint32_t w_smem[4][8 * BITS * 4];
        float red_smem[4][8][128];
    } sm;
    uint32_t* my_w = sm.w_smem[warp];
    int4* my_w4 = reinterpret_cast<int4*>(my_w);

    float c0[8][2];
    float c1[8][2];
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        c0[nt][0] = 0.0f; c0[nt][1] = 0.0f;
        c1[nt][0] = 0.0f; c1[nt][1] = 0.0f;
    }

    if (w_tk0 < w_tk1) {
        const int4* g_ptr = reinterpret_cast<const int4*>(
            trellis + (n_major ? (((size_t)n_blk * tiles_k + w_tk0) * 8u * tile_words)
                               : (((size_t)w_tk0 * tiles_n + n_blk * 8u) * tile_words)));
        int4 cur[N_PASS];
        #pragma unroll
        for (uint32_t p = 0; p < N_PASS; ++p) {
            uint32_t idx4 = p * 32u + lane;
            if (idx4 < blk_int4) cur[p] = ld_trellis_int4(g_ptr + idx4);
        }
        for (uint32_t tk = w_tk0; tk < w_tk1; ++tk) {
            #pragma unroll
            for (uint32_t p = 0; p < N_PASS; ++p) {
                uint32_t idx4 = p * 32u + lane;
                if (idx4 < blk_int4) my_w4[idx4] = cur[p];
            }
            __syncwarp();
            g_ptr += k_stride_int4;
            if (tk + 1u < w_tk1) {
                #pragma unroll
                for (uint32_t p = 0; p < N_PASS; ++p) {
                    uint32_t idx4 = p * 32u + lane;
                    if (idx4 < blk_int4) cur[p] = ld_trellis_int4(g_ptr + idx4);
                }
            }
            uint32_t kbase = tk << 4;
            uint32_t a0 = 0u, a2 = 0u;
            if (gid < M) {
                const __half* xp0 = xh_base + (size_t)gid * x_row_stride + kbase;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
            }
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t* tp = my_w + (uint32_t)nt * tile_words;
                uint32_t b00, b01, b10, b11;
                dq4_mul1_h2_smem<BITS>(tp, t_off0, b00, b01);
                dq4_mul1_h2_smem<BITS>(tp, t_off1, b10, b11);
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                mma_m16n8k16_f32_f16(c0[nt][0], c0[nt][1], d0, d1, a0, 0u, a2, 0u, b00, b01);
                mma_m16n8k16_f32_f16(c1[nt][0], c1[nt][1], d2, d3, a0, 0u, a2, 0u, b10, b11);
            }
            __syncwarp();
        }
    }

    __syncthreads();
    if (gid < M) {
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uint32_t n_off = (uint32_t)nt * 16u;
            sm.red_smem[warp][gid][n_off + tid * 2u + 0u] = c0[nt][0];
            sm.red_smem[warp][gid][n_off + tid * 2u + 1u] = c0[nt][1];
            sm.red_smem[warp][gid][n_off + 8u + tid * 2u + 0u] = c1[nt][0];
            sm.red_smem[warp][gid][n_off + 8u + tid * 2u + 1u] = c1[nt][1];
        }
    }
    __syncthreads();

    uint32_t idx = lane * 4u;
    float4 sv = load_h4_as_f4(svh + n_blk * 128u + idx);
    size_t sk_off = SPLIT_K ? ((size_t)sk_id * sk_stride_elems) : 0u;
    for (uint32_t r = warp; r < M; r += 4u) {
        float v0 = (sm.red_smem[0][r][idx + 0u] + sm.red_smem[1][r][idx + 0u]) + (sm.red_smem[2][r][idx + 0u] + sm.red_smem[3][r][idx + 0u]);
        float v1 = (sm.red_smem[0][r][idx + 1u] + sm.red_smem[1][r][idx + 1u]) + (sm.red_smem[2][r][idx + 1u] + sm.red_smem[3][r][idx + 1u]);
        float v2 = (sm.red_smem[0][r][idx + 2u] + sm.red_smem[1][r][idx + 2u]) + (sm.red_smem[2][r][idx + 2u] + sm.red_smem[3][r][idx + 2u]);
        float v3 = (sm.red_smem[0][r][idx + 3u] + sm.red_smem[1][r][idx + 3u]) + (sm.red_smem[2][r][idx + 3u] + sm.red_smem[3][r][idx + 3u]);
        warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
        v0 *= sv.x; v1 *= sv.y; v2 *= sv.z; v3 *= sv.w;
        float* dst = out_base + sk_off + (size_t)r * y_row_stride + n_blk * 128u + idx;
        *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
    }
}

template <int BITS, bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void k_exl3_dense_4w_ksplit(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ trellis,
    const uint16_t* __restrict__ svh,
    float* __restrict__ out,
    uint32_t M, uint32_t N, uint32_t K, uint32_t split_k, bool n_major = false) {
    exl3_dense_4w_ksplit_core<BITS, SPLIT_K>(
        xh, K, trellis, svh, out, N, (size_t)M * (size_t)N,
        M, N, K, blockIdx.x, SPLIT_K ? blockIdx.z : 0u, split_k, n_major);
}

template <int BITS, bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void k_exl3_dual_gemm_4w_ksplit(
    const __half* __restrict__ xh_g, const __half* __restrict__ xh_u,
    const uint32_t* __restrict__ tg, const uint32_t* __restrict__ tu,
    const uint16_t* __restrict__ svg, const uint16_t* __restrict__ svu,
    float* __restrict__ yg, float* __restrict__ yu,
    uint32_t M, uint32_t N, uint32_t K, uint32_t split_k, bool n_major = false) {
    bool is_u = (blockIdx.y & 1u) != 0u;
    exl3_dense_4w_ksplit_core<BITS, SPLIT_K>(
        is_u ? xh_u : xh_g, K, is_u ? tu : tg, is_u ? svu : svg,
        is_u ? yu : yg, N, (size_t)M * (size_t)N,
        M, N, K, blockIdx.x, SPLIT_K ? blockIdx.z : 0u, split_k, n_major);
}

template <int BITS, bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void k_exl3_dual_dense_4w_ksplit(
    const __half* __restrict__ xh_a, const __half* __restrict__ xh_b,
    const uint32_t* __restrict__ ta, const uint32_t* __restrict__ tb,
    const uint16_t* __restrict__ sva, const uint16_t* __restrict__ svb,
    float* __restrict__ ya, float* __restrict__ yb,
    uint32_t M, uint32_t N_a, uint32_t N_b, uint32_t K, uint32_t split_k, bool n_major = false) {
    uint32_t n_blk_a = N_a >> 7;
    bool is_b = (blockIdx.x >= n_blk_a);
    uint32_t n_blk = is_b ? (blockIdx.x - n_blk_a) : blockIdx.x;
    uint32_t N_use = is_b ? N_b : N_a;
    exl3_dense_4w_ksplit_core<BITS, SPLIT_K>(
        is_b ? xh_b : xh_a, K, is_b ? tb : ta, is_b ? svb : sva,
        is_b ? yb : ya, N_use, (size_t)M * (size_t)N_use,
        M, N_use, K, n_blk, SPLIT_K ? blockIdx.z : 0u, split_k, n_major);
}

template <int BITS, bool SPLIT_K>
__global__ __launch_bounds__(128, 4) void k_exl3_grouped_4w_ksplit(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ trellis_bytes,
    const uint16_t* __restrict__ svh,
    float* __restrict__ out,
    uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
    uint32_t group_stride_bytes, uint32_t split_k, bool n_major = false) {
    uint32_t g = blockIdx.y;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_bytes + (size_t)g * group_stride_bytes);
    exl3_dense_4w_ksplit_core<BITS, SPLIT_K>(
        xh + (size_t)g * K, groups * K, trellis, svh + (size_t)g * N,
        out + (size_t)g * N, groups * N, (size_t)M * (size_t)groups * (size_t)N,
        M, N, K, blockIdx.x, SPLIT_K ? blockIdx.z : 0u, split_k, n_major);
}

template <int BITS>
void dispatch_gemv_bits(const float* xh, const uint32_t* trellis, const uint16_t* svh,
                        float* y, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream, bool n_major = false) {
    uint32_t n_blocks = N / 128u;
    uint32_t tiles_k = K / 16u;
    if (M == 1u) {
        uint32_t sk = pick_split_k(n_blocks, 1u, tiles_k);
        if (sk > 1u) {
            cudaMemsetAsync(y, 0, (size_t)N * sizeof(float), stream);
            k_exl3_gemv_128_sk<BITS, 1, true><<<dim3(n_blocks, 1u, sk), 256, 0, stream>>>(xh, trellis, svh, y, M, N, K, sk, n_major);
        } else {
            k_exl3_gemv_128_sk<BITS, 1, false><<<dim3(n_blocks, 1u, 1u), 256, 0, stream>>>(xh, trellis, svh, y, M, N, K, 1u, n_major);
        }
    } else if (M >= 32u) {
        const __half* d_x = reinterpret_cast<const __half*>(xh);
        dispatch_prefill_dense_bits<BITS, false, false>(d_x, trellis, svh, y, nullptr, M, N, K, stream, n_major);
    } else {
        const __half* xh_f16 = reinterpret_cast<const __half*>(xh);
        uint32_t m_blocks = (M + 15u) / 16u;
        uint32_t sk = pick_split_k(n_blocks, m_blocks, tiles_k);
        if (sk > 1u) {
            uint32_t elems = M * N;
            float* sk_buf = splitk_scratch(stream).ensure((size_t)sk * elems);
            if (M <= 8u && tiles_k >= 16u) {
                k_exl3_dense_4w_ksplit<BITS, true><<<dim3(n_blocks, 1u, sk), 128, 0, stream>>>(xh_f16, trellis, svh, sk_buf, M, N, K, sk, n_major);
            } else if (M <= 8u) {
                k_exl3_gemm_mma_16x128<BITS, true, true><<<dim3(n_blocks, 1u, sk), 256, 0, stream>>>(xh_f16, trellis, svh, sk_buf, M, N, K, sk, n_major);
            } else {
                k_exl3_gemm_mma_16x128<BITS, true, false><<<dim3(n_blocks, m_blocks, sk), 256, 0, stream>>>(xh_f16, trellis, svh, sk_buf, M, N, K, sk, n_major);
            }
            uint32_t e4 = elems >> 2;
            k_exl3_splitk_reduce<<<(e4 + 255u) / 256u, 256, 0, stream>>>(sk_buf, y, elems, sk);
        } else {
            if (M <= 8u && tiles_k >= 16u) {
                k_exl3_dense_4w_ksplit<BITS, false><<<dim3(n_blocks, 1u, 1u), 128, 0, stream>>>(xh_f16, trellis, svh, y, M, N, K, 1u, n_major);
            } else if (M <= 8u) {
                k_exl3_gemm_mma_16x128<BITS, false, true><<<dim3(n_blocks, 1u, 1u), 256, 0, stream>>>(xh_f16, trellis, svh, y, M, N, K, 1u, n_major);
            } else {
                k_exl3_gemm_mma_16x128<BITS, false, false><<<dim3(n_blocks, m_blocks, 1u), 256, 0, stream>>>(xh_f16, trellis, svh, y, M, N, K, 1u, n_major);
            }
        }
    }
}

template <int BITS>
void dispatch_gemv_bits_bf16(const __half* d_x, const uint32_t* trellis, const uint16_t* svh,
                             float* y_f32_scratch, uint16_t* y_bf16,
                             uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream, bool n_major = false) {
    (void)y_f32_scratch;
    dispatch_prefill_dense_bits<BITS, true, false>(d_x, trellis, svh, nullptr, y_bf16, M, N, K, stream, n_major);
}

}

void launch_hadamard128_pre(const float* x, const uint16_t* suh_f16, float* xh,
                            uint32_t M, uint32_t K, cudaStream_t stream) {
    if (M == 0u || K == 0u) return;
    uint32_t wpb = hadamard_warps_per_block(M);
    k_hadamard128_pre<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(x, suh_f16, xh, M, K);
}

void launch_hadamard128_pre_bf16_to_f16(const uint16_t* x_bf16, const uint16_t* suh_f16, uint16_t* xh_f16,
                                        uint32_t M, uint32_t K, cudaStream_t stream) {
    if (M == 0u || K == 0u) return;
    if ((K & 127u) != 0u) {
        throw std::runtime_error("launch_hadamard128_pre_bf16_to_f16 requires K divisible by 128");
    }
    uint32_t wpb = hadamard_warps_per_block(M);
    k_hadamard128_pre_bf16_to_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
        x_bf16, suh_f16, reinterpret_cast<__half*>(xh_f16), M, K);
}

void launch_rmsnorm_hadamard128_pre_f16(const float* x, const float* norm_w,
                                        const uint16_t* suh_f16, uint16_t* xh_f16,
                                        float* out_norm,
                                        uint32_t M, uint32_t K, float eps,
                                        cudaStream_t stream) {
    if (M == 0u || K == 0u) return;
    if ((K & 127u) != 0u) {
        throw std::runtime_error("launch_rmsnorm_hadamard128_pre_f16 requires K divisible by 128");
    }
    uint32_t n_blks = K >> 7;
    uint32_t n_warps = (n_blks >= 20u) ? 20u : ((n_blks >= 8u) ? 8u : n_blks);
    uint32_t* d_amax = nullptr;
    if (M >= 1024u && K >= 1024u) {
        Exl3Fp8DenseState& st = exl3_fp8_dense_state();
        std::lock_guard<std::mutex> lk(st.mu);
        d_amax = st.prepare_pre_amax(0, xh_f16, (size_t)M * K, stream);
    }
    k_rmsnorm_hadamard128_pre_f16<false><<<M, n_warps * 32u, 0, stream>>>(
        x, norm_w, suh_f16, nullptr, reinterpret_cast<__half*>(xh_f16), nullptr, out_norm, M, K, eps, d_amax, nullptr);
}

void launch_rmsnorm_hadamard128_pre_dual_f16(const float* x, const float* norm_w,
                                             const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                             uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                             float* out_norm,
                                             uint32_t M, uint32_t K, float eps,
                                             cudaStream_t stream) {
    if (M == 0u || K == 0u) return;
    if ((K & 127u) != 0u) {
        throw std::runtime_error("launch_rmsnorm_hadamard128_pre_dual_f16 requires K divisible by 128");
    }
    uint32_t n_blks = K >> 7;
    uint32_t n_warps = (n_blks >= 20u) ? 20u : ((n_blks >= 8u) ? 8u : n_blks);
    uint32_t* d_amax_a = nullptr;
    uint32_t* d_amax_b = nullptr;
    if (M >= 1024u && K >= 1024u) {
        Exl3Fp8DenseState& st = exl3_fp8_dense_state();
        std::lock_guard<std::mutex> lk(st.mu);
        d_amax_a = st.prepare_pre_amax(0, xh_a_f16, (size_t)M * K, stream);
        d_amax_b = st.prepare_pre_amax(1, xh_b_f16, (size_t)M * K, stream);
    }
    k_rmsnorm_hadamard128_pre_f16<true><<<M, n_warps * 32u, 0, stream>>>(
        x, norm_w, suh_a_f16, suh_b_f16,
        reinterpret_cast<__half*>(xh_a_f16), reinterpret_cast<__half*>(xh_b_f16),
        out_norm, M, K, eps, d_amax_a, d_amax_b);
}

__global__ void k_hc_pre_rmsnorm_hadamard128_pre_dual_f16(const uint16_t* __restrict__ streams,
                                                          const float* __restrict__ pre_w,
                                                          const float* __restrict__ norm_w,
                                                          const uint16_t* __restrict__ suh_a,
                                                          const uint16_t* __restrict__ suh_b,
                                                          __half* __restrict__ xh_a,
                                                          __half* __restrict__ xh_b,
                                                          float* out_norm,
                                                          uint16_t* out_norm_bf16,
                                                          uint32_t M, uint32_t K, uint32_t hc, float eps,
                                                          uint32_t* __restrict__ amax_a = nullptr,
                                                          uint32_t* __restrict__ amax_b = nullptr) {
    uint32_t m = blockIdx.x;
    if (m >= M) return;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_warps = blockDim.x >> 5;
    uint32_t n_blks = K >> 7;

    float4 w_hc4 = (hc == 4u) ? *reinterpret_cast<const float4*>(pre_w + (size_t)m * 4u) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    auto load_hc_f4 = [&](uint32_t k0) -> float4 {
        if (hc == 4u) {
            float4 w = w_hc4;
            uint2 b0 = *reinterpret_cast<const uint2*>(streams + ((size_t)m * 4u + 0u) * K + k0);
            uint2 b1 = *reinterpret_cast<const uint2*>(streams + ((size_t)m * 4u + 1u) * K + k0);
            uint2 b2 = *reinterpret_cast<const uint2*>(streams + ((size_t)m * 4u + 2u) * K + k0);
            uint2 b3 = *reinterpret_cast<const uint2*>(streams + ((size_t)m * 4u + 3u) * K + k0);
            float4 o;
            o.x = fmaf(w.w, __uint_as_float((b3.x & 0xFFFFu) << 16), fmaf(w.z, __uint_as_float((b2.x & 0xFFFFu) << 16), fmaf(w.y, __uint_as_float((b1.x & 0xFFFFu) << 16), w.x * __uint_as_float((b0.x & 0xFFFFu) << 16))));
            o.y = fmaf(w.w, __uint_as_float(b3.x & 0xFFFF0000u), fmaf(w.z, __uint_as_float(b2.x & 0xFFFF0000u), fmaf(w.y, __uint_as_float(b1.x & 0xFFFF0000u), w.x * __uint_as_float(b0.x & 0xFFFF0000u))));
            o.z = fmaf(w.w, __uint_as_float((b3.y & 0xFFFFu) << 16), fmaf(w.z, __uint_as_float((b2.y & 0xFFFFu) << 16), fmaf(w.y, __uint_as_float((b1.y & 0xFFFFu) << 16), w.x * __uint_as_float((b0.y & 0xFFFFu) << 16))));
            o.w = fmaf(w.w, __uint_as_float(b3.y & 0xFFFF0000u), fmaf(w.z, __uint_as_float(b2.y & 0xFFFF0000u), fmaf(w.y, __uint_as_float(b1.y & 0xFFFF0000u), w.x * __uint_as_float(b0.y & 0xFFFF0000u))));
            return o;
        }
        float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (uint32_t s = 0; s < hc; ++s) {
            float ws = pre_w[(size_t)m * hc + s];
            uint2 bs = *reinterpret_cast<const uint2*>(streams + ((size_t)m * hc + s) * K + k0);
            o.x = fmaf(ws, __uint_as_float((bs.x & 0xFFFFu) << 16), o.x);
            o.y = fmaf(ws, __uint_as_float(bs.x & 0xFFFF0000u), o.y);
            o.z = fmaf(ws, __uint_as_float((bs.y & 0xFFFFu) << 16), o.z);
            o.w = fmaf(ws, __uint_as_float(bs.y & 0xFFFF0000u), o.w);
        }
        return o;
    };

    constexpr uint32_t kMaxRegBlks = 5u;
    float4 h_reg[kMaxRegBlks];
    bool use_reg = (n_blks <= n_warps * kMaxRegBlks);

    float ss = 0.0f;
    uint32_t ri = 0u;
    for (uint32_t blk = warp; blk < n_blks; blk += n_warps, ++ri) {
        uint32_t k0 = blk * 128u + lane * 4u;
        float4 xv = load_hc_f4(k0);
        if (use_reg && ri < kMaxRegBlks) h_reg[ri] = xv;
        ss = fmaf(xv.x, xv.x, ss);
        ss = fmaf(xv.y, xv.y, ss);
        ss = fmaf(xv.z, xv.z, ss);
        ss = fmaf(xv.w, xv.w, ss);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __shared__ float partials[32];
    if (lane == 0u) partials[warp] = ss;
    __syncthreads();
    if (warp == 0u) {
        float v = (lane < n_warps) ? partials[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0u) partials[0] = rsqrtf(v / (float)K + eps);
    }
    __syncthreads();
    float inv = partials[0];

    float* yp = out_norm ? (out_norm + (size_t)m * K) : nullptr;
    uint16_t* ybp = out_norm_bf16 ? (out_norm_bf16 + (size_t)m * K) : nullptr;
    __half* xha_p = xh_a + (size_t)m * K;
    __half* xhb_p = xh_b + (size_t)m * K;

    float mx_a = 0.0f;
    float mx_b = 0.0f;
    ri = 0u;
    for (uint32_t blk = warp; blk < n_blks; blk += n_warps, ++ri) {
        uint32_t k0 = blk * 128u + lane * 4u;
        float4 xv = (use_reg && ri < kMaxRegBlks) ? h_reg[ri] : load_hc_f4(k0);
        float y0, y1, y2, y3;
        if (norm_w) {
            float4 wv = *reinterpret_cast<const float4*>(norm_w + k0);
            y0 = xv.x * inv * wv.x;
            y1 = xv.y * inv * wv.y;
            y2 = xv.z * inv * wv.z;
            y3 = xv.w * inv * wv.w;
        } else {
            y0 = xv.x * inv;
            y1 = xv.y * inv;
            y2 = xv.z * inv;
            y3 = xv.w * inv;
        }
        if (yp) *reinterpret_cast<float4*>(yp + k0) = make_float4(y0, y1, y2, y3);
        if (ybp) {
            __nv_bfloat162 b01 = __floats2bfloat162_rn(y0, y1);
            __nv_bfloat162 b23 = __floats2bfloat162_rn(y2, y3);
            uint2 packed = make_uint2(
                *reinterpret_cast<const uint32_t*>(&b01),
                *reinterpret_cast<const uint32_t*>(&b23));
            *reinterpret_cast<uint2*>(ybp + k0) = packed;
        }
        float4 sa = load_h4_as_f4(suh_a + k0);
        float a0 = y0 * sa.x, a1 = y1 * sa.y, a2 = y2 * sa.z, a3 = y3 * sa.w;
        warp_fwht128_f4(a0, a1, a2, a3, (int)lane);
        store_f4_as_h4(xha_p + k0, a0, a1, a2, a3);
        if (amax_a) mx_a = fmaxf(mx_a, fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))));

        float4 sb = load_h4_as_f4(suh_b + k0);
        float b0 = y0 * sb.x, b1 = y1 * sb.y, b2 = y2 * sb.z, b3 = y3 * sb.w;
        warp_fwht128_f4(b0, b1, b2, b3, (int)lane);
        store_f4_as_h4(xhb_p + k0, b0, b1, b2, b3);
        if (amax_b) mx_b = fmaxf(mx_b, fmaxf(fmaxf(fabsf(b0), fabsf(b1)), fmaxf(fabsf(b2), fabsf(b3))));
    }
    if (amax_a) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, off));
        if (lane == 0u && mx_a > 0.0f) atomicMax(amax_a, __float_as_uint(mx_a));
    }
    if (amax_b) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, off));
        if (lane == 0u && mx_b > 0.0f) atomicMax(amax_b, __float_as_uint(mx_b));
    }
}

void launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16(const uint16_t* streams_bf16, const float* pre_w,
                                                    const float* norm_w,
                                                    const uint16_t* suh_a_f16, const uint16_t* suh_b_f16,
                                                    uint16_t* xh_a_f16, uint16_t* xh_b_f16,
                                                    float* out_norm,
                                                    uint32_t M, uint32_t K, uint32_t hc, float eps,
                                                    cudaStream_t stream,
                                                    uint16_t* out_norm_bf16) {
    if (M == 0u || K == 0u || hc == 0u) return;
    if ((K & 127u) != 0u) {
        throw std::runtime_error("launch_hc_pre_rmsnorm_hadamard128_pre_dual_f16 requires K divisible by 128");
    }
    uint32_t n_blks = K >> 7;
    uint32_t n_warps = (n_blks >= 20u) ? 20u : ((n_blks >= 8u) ? 8u : n_blks);
    uint32_t* d_amax_a = nullptr;
    uint32_t* d_amax_b = nullptr;
    if (M >= 1024u && K >= 1024u) {
        Exl3Fp8DenseState& st = exl3_fp8_dense_state();
        std::lock_guard<std::mutex> lk(st.mu);
        d_amax_a = st.prepare_pre_amax(0, xh_a_f16, (size_t)M * K, stream);
        d_amax_b = st.prepare_pre_amax(1, xh_b_f16, (size_t)M * K, stream);
    }
    k_hc_pre_rmsnorm_hadamard128_pre_dual_f16<<<M, n_warps * 32u, 0, stream>>>(
        streams_bf16, pre_w, norm_w, suh_a_f16, suh_b_f16,
        reinterpret_cast<__half*>(xh_a_f16), reinterpret_cast<__half*>(xh_b_f16),
        out_norm, out_norm_bf16, M, K, hc, eps, d_amax_a, d_amax_b);
}

template <int BITS, bool ATOMIC_OUT>
__global__ void k_exl3_dual_gemm_mma_16x128(const __half* __restrict__ xh_g,
                                            const __half* __restrict__ xh_u,
                                            const uint32_t* __restrict__ trellis_g,
                                            const uint32_t* __restrict__ trellis_u,
                                            const uint16_t* __restrict__ svh_g,
                                            const uint16_t* __restrict__ svh_u,
                                            float* __restrict__ y_g,
                                            float* __restrict__ y_u,
                                            uint32_t M, uint32_t N, uint32_t K, uint32_t split_k, bool n_major = false) {
    uint32_t n_blk = blockIdx.x;
    uint32_t which = blockIdx.y & 1u;
    uint32_t m_base = (blockIdx.y >> 1) * 16u;
    uint32_t sk_id = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n || m_base >= M) return;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    const __half* xh = which ? xh_u : xh_g;
    const uint32_t* trellis = which ? trellis_u : trellis_g;
    const uint16_t* svh = which ? svh_u : svh_g;
    float* y = which ? y_u : y_g;

    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t m0 = m_base + gid;
    uint32_t m1 = m_base + gid + 8u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    size_t k_stride = n_major ? (8u * tile_words) : ((size_t)tiles_n * tile_words);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint32_t b_smem[3][8 * BITS * 4];
    constexpr uint32_t total_int4 = 8u * (uint32_t)BITS;
    size_t k_stride_int4 = k_stride >> 2;
    const int4* g_base = reinterpret_cast<const int4*>(
        trellis + (n_major ? (((size_t)n_blk * tiles_k + tk_start) * 8u * tile_words)
                           : (((size_t)tk_start * tiles_n + n_blk * 8u) * tile_words)));
    uint32_t tid_lin = threadIdx.x;
    if (tid_lin < total_int4) {
        cp_async_cg_16(&b_smem[0][tid_lin * 4u], g_base + tid_lin);
    }
    cp_async_commit();
    if (tk_start + 1u < tk_end && tid_lin < total_int4) {
        cp_async_cg_16(&b_smem[1][tid_lin * 4u], g_base + k_stride_int4 + tid_lin);
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    uint32_t stage = 0u;
    uint32_t wr_stage = 2u;
    const int4* g_pref = g_base + 2u * k_stride_int4;
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, g_pref += k_stride_int4) {
        if (tk + 2u < tk_end && tid_lin < total_int4) {
            cp_async_cg_16(&b_smem[wr_stage][tid_lin * 4u], g_pref + tid_lin);
        }
        cp_async_commit();

        const uint32_t* my_b = &b_smem[stage][warp * tile_words];
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
        dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);

        uint32_t kbase = tk << 4;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (m0 < M) {
            const __half* xp0 = xh + (size_t)m0 * K + kbase;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
        }
        if (m1 < M) {
            const __half* xp1 = xh + (size_t)m1 * K + kbase;
            a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
            a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
        }
        mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);

        cp_async_wait<1>();
        __syncthreads();
        wr_stage = stage;
        stage = (stage == 2u) ? 0u : (stage + 1u);
    }
    cp_async_wait<0>();
#else
    __shared__ uint32_t b_smem[8][BITS * 4];
    uint32_t* my_b = b_smem[warp];
    const uint32_t* t_ptr = trellis + (n_major ? ((((size_t)n_blk * tiles_k + tk_start) * 8u + warp) * tile_words)
                                               : (((size_t)tk_start * tiles_n + tn) * tile_words));
    int4 cur_v{};
    if (lane < (uint32_t)BITS) {
        cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(t_ptr) + lane);
    }

    for (uint32_t tk = tk_start; tk < tk_end; ++tk, t_ptr += k_stride) {
        if (tk + 3u < tk_end) {
            prefetch_exl3_tile_l2<BITS>(t_ptr + 3u * k_stride, lane);
        }
        if (lane < (uint32_t)BITS) {
            reinterpret_cast<int4*>(my_b)[lane] = cur_v;
        }
        __syncwarp();
        if (tk + 1u < tk_end && lane < (uint32_t)BITS) {
            cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(t_ptr + k_stride) + lane);
        }
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
        dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);
        __syncwarp();

        uint32_t kbase = tk << 4;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (m0 < M) {
            const __half* xp0 = xh + (size_t)m0 * K + kbase;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
        }
        if (m1 < M) {
            const __half* xp1 = xh + (size_t)m1 * K + kbase;
            a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
            a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
        }
        mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
    }
#endif

    __shared__ float smem[16][128];
    uint32_t n_off = warp * 16u;
    smem[gid][n_off + tid * 2u] = c00;
    smem[gid][n_off + tid * 2u + 1u] = c01;
    smem[gid + 8u][n_off + tid * 2u] = c02;
    smem[gid + 8u][n_off + tid * 2u + 1u] = c03;
    smem[gid][n_off + 8u + tid * 2u] = c10;
    smem[gid][n_off + 8u + tid * 2u + 1u] = c11;
    smem[gid + 8u][n_off + 8u + tid * 2u] = c12;
    smem[gid + 8u][n_off + 8u + tid * 2u + 1u] = c13;
    __syncthreads();

    #pragma unroll
    for (uint32_t r = 0; r < 2u; ++r) {
        uint32_t rm = warp + r * 8u;
        if (m_base + rm < M) {
            uint32_t idx = lane * 4u;
            float v0 = smem[rm][idx + 0u];
            float v1 = smem[rm][idx + 1u];
            float v2 = smem[rm][idx + 2u];
            float v3 = smem[rm][idx + 3u];
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            uint32_t n0 = n_blk * 128u + idx;
            float* ym = (ATOMIC_OUT ? (y + (size_t)sk_id * (size_t)M * N) : y) + (size_t)(m_base + rm) * N + n0;
            float o0 = v0 * half_bits_to_f32(svh[n0 + 0u]);
            float o1 = v1 * half_bits_to_f32(svh[n0 + 1u]);
            float o2 = v2 * half_bits_to_f32(svh[n0 + 2u]);
            float o3 = v3 * half_bits_to_f32(svh[n0 + 3u]);
            *reinterpret_cast<float4*>(ym) = make_float4(o0, o1, o2, o3);
        }
    }
}

__global__ void k_hadamard128_pre_dual_f16(const float* __restrict__ x,
                                           const uint16_t* __restrict__ suh_g,
                                           const uint16_t* __restrict__ suh_u,
                                           __half* __restrict__ xh_g,
                                           __half* __restrict__ xh_u,
                                           uint32_t M, uint32_t K) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t blk = blockIdx.y;
    uint32_t k0 = blk * 128u + lane * 4u;
    if (m >= M || k0 >= K) return;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k0);
    float4 sg = load_h4_as_f4(suh_g + k0);
    float g0 = xv.x * sg.x;
    float g1 = xv.y * sg.y;
    float g2 = xv.z * sg.z;
    float g3 = xv.w * sg.w;
    warp_fwht128_f4(g0, g1, g2, g3, (int)lane);
    store_f4_as_h4(xh_g + (size_t)m * K + k0, g0, g1, g2, g3);

    float4 su = load_h4_as_f4(suh_u + k0);
    float u0 = xv.x * su.x;
    float u1 = xv.y * su.y;
    float u2 = xv.z * su.z;
    float u3 = xv.w * su.w;
    warp_fwht128_f4(u0, u1, u2, u3, (int)lane);
    store_f4_as_h4(xh_u + (size_t)m * K + k0, u0, u1, u2, u3);
}

__global__ void k_exl3_splitk_reduce_swiglu_dsuh(const float* __restrict__ sk_g,
                                                 const float* __restrict__ sk_u,
                                                 const uint16_t* __restrict__ down_suh,
                                                 __half* __restrict__ out_xh,
                                                 uint32_t M, uint32_t N, uint32_t sk, float clamp) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t n0 = blockIdx.y * 128u;
    if (m >= M || n0 >= N) return;

    uint32_t elems = M * N;
    uint32_t base = m * N + n0 + lane * 4u;
    uint32_t base4 = base >> 2;
    uint32_t e4 = elems >> 2;
    float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float4* sg4 = reinterpret_cast<const float4*>(sk_g);
    const float4* su4 = reinterpret_cast<const float4*>(sk_u);
    for (uint32_t s = 0u; s < sk; ++s) {
        float4 vg = sg4[(size_t)s * e4 + base4];
        float4 vu = su4[(size_t)s * e4 + base4];
        g[0] += vg.x; g[1] += vg.y; g[2] += vg.z; g[3] += vg.w;
        u[0] += vu.x; u[1] += vu.y; u[2] += vu.z; u[3] += vu.w;
    }
    float4 sd = load_h4_as_f4(down_suh + n0 + lane * 4u);
    float v[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] = swiglu_elem(g[k], u[k], clamp);
    }
    v[0] *= sd.x; v[1] *= sd.y; v[2] *= sd.z; v[3] *= sd.w;
    warp_fwht128_f4(v[0], v[1], v[2], v[3], (int)lane);
    store_f4_as_h4(out_xh + base, v[0], v[1], v[2], v[3]);
}

__global__ void k_exl3_splitk_reduce_hadamard128_pre_f16(const float* __restrict__ sk_buf,
                                                         const uint16_t* __restrict__ next_suh,
                                                         __half* __restrict__ out_xh,
                                                         uint32_t M, uint32_t total_N, uint32_t sk) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t m = blockIdx.x * (blockDim.x >> 5) + warp;
    uint32_t n0 = blockIdx.y * 128u;
    if (m >= M || n0 >= total_N) return;

    uint32_t elems = M * total_N;
    uint32_t base = m * total_N + n0 + lane * 4u;
    uint32_t base4 = base >> 2;
    uint32_t e4 = elems >> 2;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    const float4* s4 = reinterpret_cast<const float4*>(sk_buf);
    for (uint32_t s = 0u; s < sk; ++s) {
        float4 vs = s4[(size_t)s * e4 + base4];
        v0 += vs.x; v1 += vs.y; v2 += vs.z; v3 += vs.w;
    }
    float4 sd = load_h4_as_f4(next_suh + n0 + lane * 4u);
    v0 *= sd.x; v1 *= sd.y; v2 *= sd.z; v3 *= sd.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
    store_f4_as_h4(out_xh + base, v0, v1, v2, v3);
}

template <int BITS>
void dispatch_dual_gemm_swiglu_bits(const __half* xh_g, const __half* xh_u,
                                    const uint32_t* tg, const uint32_t* tu,
                                    const uint16_t* svg, const uint16_t* svu,
                                    float* yg, float* yu, float* out_act,
                                    uint32_t M, uint32_t N, uint32_t K, float clamp, cudaStream_t stream,
                                    bool n_major = false,
                                    const uint16_t* down_suh = nullptr, bool* out_act_is_f16_xh = nullptr) {
    uint32_t n_blocks = N / 128u;
    uint32_t m_blocks = (M + 15u) / 16u;
    uint32_t sk = pick_split_k(n_blocks, 2u * m_blocks, K / 16u);
    uint32_t elems = M * N;
    if (sk > 1u) {
        float* sk_g = splitk_scratch(stream).ensure((size_t)sk * 2u * elems);
        float* sk_u = sk_g + (size_t)sk * elems;
        if (M <= 8u && (K / 16u) >= 16u) {
            k_exl3_dual_gemm_4w_ksplit<BITS, true><<<dim3(n_blocks, 2u, sk), 128, 0, stream>>>(
                xh_g, xh_u, tg, tu, svg, svu, sk_g, sk_u, M, N, K, sk, n_major);
        } else {
            k_exl3_dual_gemm_mma_16x128<BITS, true><<<dim3(n_blocks, 2u * m_blocks, sk), 256, 0, stream>>>(
                xh_g, xh_u, tg, tu, svg, svu, sk_g, sk_u, M, N, K, sk, n_major);
        }
        if (down_suh != nullptr && out_act_is_f16_xh != nullptr && (N & 127u) == 0u) {
            uint32_t wpb = hadamard_warps_per_block(M);
            k_exl3_splitk_reduce_swiglu_dsuh<<<dim3((M + wpb - 1u) / wpb, N / 128u, 1u), wpb * 32u, 0, stream>>>(
                sk_g, sk_u, down_suh, reinterpret_cast<__half*>(out_act), M, N, sk, clamp);
            *out_act_is_f16_xh = true;
        } else {
            uint32_t e4 = elems >> 2;
            k_exl3_splitk_reduce_swiglu<<<(e4 + 255u) / 256u, 256, 0, stream>>>(sk_g, sk_u, out_act, elems, sk, clamp);
        }
    } else {
        if (M <= 8u && (K / 16u) >= 16u) {
            k_exl3_dual_gemm_4w_ksplit<BITS, false><<<dim3(n_blocks, 2u, 1u), 128, 0, stream>>>(
                xh_g, xh_u, tg, tu, svg, svu, yg, yu, M, N, K, 1u, n_major);
        } else {
            k_exl3_dual_gemm_mma_16x128<BITS, false><<<dim3(n_blocks, 2u * m_blocks, 1u), 256, 0, stream>>>(
                xh_g, xh_u, tg, tu, svg, svu, yg, yu, M, N, K, 1u, n_major);
        }
        k_exl3_swiglu_vec<<<(elems + 255u) / 256u, 256, 0, stream>>>(yg, yu, out_act, elems, clamp);
    }
}

template <int BITS, bool ATOMIC_OUT, bool M_LE_8 = false>
__global__ void k_exl3_dual_dense_mma_16x128(const __half* __restrict__ xh_a,
                                             const __half* __restrict__ xh_b,
                                             const uint32_t* __restrict__ ta,
                                             const uint32_t* __restrict__ tb,
                                             const uint16_t* __restrict__ sva,
                                             const uint16_t* __restrict__ svb,
                                             float* __restrict__ ya,
                                             float* __restrict__ yb,
                                             uint32_t M, uint32_t N_a, uint32_t N_b, uint32_t K, uint32_t split_k, bool n_major = false) {
    uint32_t n_blk_a = N_a >> 7;
    uint32_t gx = blockIdx.x;
    bool is_b = (gx >= n_blk_a);
    uint32_t n_blk = is_b ? (gx - n_blk_a) : gx;
    uint32_t N = is_b ? N_b : N_a;
    uint32_t m_base = blockIdx.y * 16u;
    uint32_t sk_id = blockIdx.z;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n || m_base >= M) return;

    const __half* xh = is_b ? xh_b : xh_a;
    const uint32_t* trellis = is_b ? tb : ta;
    const uint16_t* svh = is_b ? svb : sva;
    float* y = is_b ? yb : ya;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t m0 = m_base + gid;
    uint32_t m1 = m_base + gid + 8u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    size_t k_stride = n_major ? (8u * tile_words) : ((size_t)tiles_n * tile_words);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint32_t b_smem[3][8 * BITS * 4];
    constexpr uint32_t total_int4 = 8u * (uint32_t)BITS;
    size_t k_stride_int4 = k_stride >> 2;
    const int4* g_base = reinterpret_cast<const int4*>(
        trellis + (n_major ? (((size_t)n_blk * tiles_k + tk_start) * 8u * tile_words)
                           : (((size_t)tk_start * tiles_n + n_blk * 8u) * tile_words)));
    uint32_t tid_lin = threadIdx.x;
    if (tid_lin < total_int4) {
        cp_async_cg_16(&b_smem[0][tid_lin * 4u], g_base + tid_lin);
    }
    cp_async_commit();
    if (tk_start + 1u < tk_end && tid_lin < total_int4) {
        cp_async_cg_16(&b_smem[1][tid_lin * 4u], g_base + k_stride_int4 + tid_lin);
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    uint32_t stage = 0u;
    uint32_t wr_stage = 2u;
    const int4* g_pref = g_base + 2u * k_stride_int4;
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, g_pref += k_stride_int4) {
        if (tk + 2u < tk_end && tid_lin < total_int4) {
            cp_async_cg_16(&b_smem[wr_stage][tid_lin * 4u], g_pref + tid_lin);
        }
        cp_async_commit();

        const uint32_t* my_b = &b_smem[stage][warp * tile_words];
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
        dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);

        uint32_t kbase = tk << 4;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (m0 < M) {
            const __half* xp0 = xh + (size_t)m0 * K + kbase;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
        }
        if constexpr (!M_LE_8) {
            if (m1 < M) {
                const __half* xp1 = xh + (size_t)m1 * K + kbase;
                a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
            }
        }
        mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);

        cp_async_wait<1>();
        __syncthreads();
        wr_stage = stage;
        stage = (stage == 2u) ? 0u : (stage + 1u);
    }
    cp_async_wait<0>();
#else
    __shared__ uint32_t b_smem[8][BITS * 4];
    uint32_t* my_b = b_smem[warp];
    const uint32_t* t_ptr = trellis + (n_major ? ((((size_t)n_blk * tiles_k + tk_start) * 8u + warp) * tile_words)
                                               : (((size_t)tk_start * tiles_n + tn) * tile_words));
    int4 cur_v{};
    if (lane < (uint32_t)BITS) {
        cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(t_ptr) + lane);
    }
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, t_ptr += k_stride) {
        if (tk + 3u < tk_end) {
            prefetch_exl3_tile_l2<BITS>(t_ptr + 3u * k_stride, lane);
        }
        if (lane < (uint32_t)BITS) {
            reinterpret_cast<int4*>(my_b)[lane] = cur_v;
        }
        __syncwarp();
        if (tk + 1u < tk_end && lane < (uint32_t)BITS) {
            cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(t_ptr + k_stride) + lane);
        }
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
        dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);
        __syncwarp();

        uint32_t kbase = tk << 4;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (m0 < M) {
            const __half* xp0 = xh + (size_t)m0 * K + kbase;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
        }
        if constexpr (!M_LE_8) {
            if (m1 < M) {
                const __half* xp1 = xh + (size_t)m1 * K + kbase;
                a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
            }
        }
        mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
    }
#endif

    constexpr uint32_t SM_ROWS = M_LE_8 ? 8u : 16u;
    __shared__ float smem[SM_ROWS][128];
    uint32_t n_off = warp * 16u;
    smem[gid][n_off + tid * 2u] = c00;
    smem[gid][n_off + tid * 2u + 1u] = c01;
    smem[gid][n_off + 8u + tid * 2u] = c10;
    smem[gid][n_off + 8u + tid * 2u + 1u] = c11;
    if constexpr (!M_LE_8) {
        smem[gid + 8u][n_off + tid * 2u] = c02;
        smem[gid + 8u][n_off + tid * 2u + 1u] = c03;
        smem[gid + 8u][n_off + 8u + tid * 2u] = c12;
        smem[gid + 8u][n_off + 8u + tid * 2u + 1u] = c13;
    }
    __syncthreads();

    constexpr uint32_t R_MAX = M_LE_8 ? 1u : 2u;
    #pragma unroll
    for (uint32_t r = 0; r < R_MAX; ++r) {
        uint32_t rm = warp + r * 8u;
        if (m_base + rm < M) {
            uint32_t idx = lane * 4u;
            float v0 = smem[rm][idx + 0u];
            float v1 = smem[rm][idx + 1u];
            float v2 = smem[rm][idx + 2u];
            float v3 = smem[rm][idx + 3u];
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            uint32_t n0 = n_blk * 128u + idx;
            float* ym = (ATOMIC_OUT ? (y + (size_t)sk_id * (size_t)M * N) : y) + (size_t)(m_base + rm) * N + n0;
            float o0 = v0 * half_bits_to_f32(svh[n0 + 0u]);
            float o1 = v1 * half_bits_to_f32(svh[n0 + 1u]);
            float o2 = v2 * half_bits_to_f32(svh[n0 + 2u]);
            float o3 = v3 * half_bits_to_f32(svh[n0 + 3u]);
            *reinterpret_cast<float4*>(ym) = make_float4(o0, o1, o2, o3);
        }
    }
}

template <int BITS>
void dispatch_dual_dense_bits(const __half* xh_a, const __half* xh_b,
                              const uint32_t* ta, const uint32_t* tb,
                              const uint16_t* sva, const uint16_t* svb,
                              float* ya, float* yb,
                              uint32_t M, uint32_t N_a, uint32_t N_b, uint32_t K, cudaStream_t stream, bool n_major = false) {
    uint32_t n_blocks = (N_a + N_b) / 128u;
    uint32_t m_blocks = (M + 15u) / 16u;
    uint32_t sk = pick_split_k(n_blocks, m_blocks, K / 16u);
    if (sk > 1u) {
        uint32_t ea = M * N_a;
        uint32_t eb = M * N_b;
        float* sk_a = splitk_scratch(stream).ensure((size_t)sk * ((size_t)ea + (size_t)eb));
        float* sk_b = sk_a + (size_t)sk * ea;
        if (M <= 8u && (K / 16u) >= 16u) {
            k_exl3_dual_dense_4w_ksplit<BITS, true><<<dim3(n_blocks, 1u, sk), 128, 0, stream>>>(
                xh_a, xh_b, ta, tb, sva, svb, sk_a, sk_b, M, N_a, N_b, K, sk, n_major);
        } else if (M <= 8u) {
            k_exl3_dual_dense_mma_16x128<BITS, true, true><<<dim3(n_blocks, 1u, sk), 256, 0, stream>>>(
                xh_a, xh_b, ta, tb, sva, svb, sk_a, sk_b, M, N_a, N_b, K, sk, n_major);
        } else {
            k_exl3_dual_dense_mma_16x128<BITS, true, false><<<dim3(n_blocks, m_blocks, sk), 256, 0, stream>>>(
                xh_a, xh_b, ta, tb, sva, svb, sk_a, sk_b, M, N_a, N_b, K, sk, n_major);
        }
        uint32_t tot4 = (ea >> 2) + (eb >> 2);
        k_exl3_splitk_reduce_dual<<<(tot4 + 255u) / 256u, 256, 0, stream>>>(sk_a, ya, ea, sk_b, yb, eb, sk);
    } else {
        if (M <= 8u && (K / 16u) >= 16u) {
            k_exl3_dual_dense_4w_ksplit<BITS, false><<<dim3(n_blocks, 1u, 1u), 128, 0, stream>>>(
                xh_a, xh_b, ta, tb, sva, svb, ya, yb, M, N_a, N_b, K, 1u, n_major);
        } else if (M <= 8u) {
            k_exl3_dual_dense_mma_16x128<BITS, false, true><<<dim3(n_blocks, 1u, 1u), 256, 0, stream>>>(
                xh_a, xh_b, ta, tb, sva, svb, ya, yb, M, N_a, N_b, K, 1u, n_major);
        } else {
            k_exl3_dual_dense_mma_16x128<BITS, false, false><<<dim3(n_blocks, m_blocks, 1u), 256, 0, stream>>>(
                xh_a, xh_b, ta, tb, sva, svb, ya, yb, M, N_a, N_b, K, 1u, n_major);
        }
    }
}

void launch_exl3_dual_dense(const float* x,
                            const uint8_t* a_trellis, const uint16_t* a_suh, const uint16_t* a_svh, uint32_t a_bits, uint32_t N_a,
                            const uint8_t* b_trellis, const uint16_t* b_suh, const uint16_t* b_svh, uint32_t b_bits, uint32_t N_b,
                            float* xh_scratch, float* out_a, float* out_b,
                            uint32_t M, uint32_t K, cudaStream_t stream, bool n_major) {
    if (M == 0u || N_a == 0u || N_b == 0u || K == 0u) return;
    if (M >= 2u && M < 32u && a_bits == b_bits && (N_a & 127u) == 0u && (N_b & 127u) == 0u && (K & 127u) == 0u) {
        __half* xh_a = reinterpret_cast<__half*>(xh_scratch);
        __half* xh_b = xh_a + (size_t)M * K;
        uint32_t wpb = hadamard_warps_per_block(M);
        k_hadamard128_pre_dual_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(x, a_suh, b_suh, xh_a, xh_b, M, K);
        const uint32_t* ta = reinterpret_cast<const uint32_t*>(a_trellis);
        const uint32_t* tb = reinterpret_cast<const uint32_t*>(b_trellis);
        switch (a_bits) {
            case 2: dispatch_dual_dense_bits<2>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 3: dispatch_dual_dense_bits<3>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 4: dispatch_dual_dense_bits<4>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 5: dispatch_dual_dense_bits<5>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 6: dispatch_dual_dense_bits<6>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 7: dispatch_dual_dense_bits<7>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 8: dispatch_dual_dense_bits<8>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 9: dispatch_dual_dense_bits<9>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 10: dispatch_dual_dense_bits<10>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 11: dispatch_dual_dense_bits<11>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 12: dispatch_dual_dense_bits<12>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 13: dispatch_dual_dense_bits<13>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 14: dispatch_dual_dense_bits<14>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 15: dispatch_dual_dense_bits<15>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 16: dispatch_dual_dense_bits<16>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            default: break;
        }
    }
    launch_exl3_gemv(x, a_trellis, a_suh, a_svh, xh_scratch, out_a, M, N_a, K, a_bits, stream, n_major);
    launch_exl3_gemv(x, b_trellis, b_suh, b_svh, xh_scratch, out_b, M, N_b, K, b_bits, stream, n_major);
}

void launch_exl3_dual_dense_from_xh_f16(const uint16_t* xh_a_f16, const uint16_t* xh_b_f16,
                                        const uint8_t* a_trellis, const uint16_t* a_svh, uint32_t a_bits, uint32_t N_a,
                                        const uint8_t* b_trellis, const uint16_t* b_svh, uint32_t b_bits, uint32_t N_b,
                                        float* out_a, float* out_b,
                                        uint32_t M, uint32_t K, cudaStream_t stream, bool n_major) {
    if (M == 0u || N_a == 0u || N_b == 0u || K == 0u) return;
    if (M >= 2u && M < 32u && a_bits == b_bits && (N_a & 127u) == 0u && (N_b & 127u) == 0u && (K & 127u) == 0u) {
        const __half* xh_a = reinterpret_cast<const __half*>(xh_a_f16);
        const __half* xh_b = reinterpret_cast<const __half*>(xh_b_f16);
        const uint32_t* ta = reinterpret_cast<const uint32_t*>(a_trellis);
        const uint32_t* tb = reinterpret_cast<const uint32_t*>(b_trellis);
        switch (a_bits) {
            case 2: dispatch_dual_dense_bits<2>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 3: dispatch_dual_dense_bits<3>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 4: dispatch_dual_dense_bits<4>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 5: dispatch_dual_dense_bits<5>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 6: dispatch_dual_dense_bits<6>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 7: dispatch_dual_dense_bits<7>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 8: dispatch_dual_dense_bits<8>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 9: dispatch_dual_dense_bits<9>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 10: dispatch_dual_dense_bits<10>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 11: dispatch_dual_dense_bits<11>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 12: dispatch_dual_dense_bits<12>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 13: dispatch_dual_dense_bits<13>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 14: dispatch_dual_dense_bits<14>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 15: dispatch_dual_dense_bits<15>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            case 16: dispatch_dual_dense_bits<16>(xh_a, xh_b, ta, tb, a_svh, b_svh, out_a, out_b, M, N_a, N_b, K, stream, n_major); return;
            default: break;
        }
    }
    launch_exl3_gemv_from_xh_f16(xh_a_f16, a_trellis, a_svh, out_a, M, N_a, K, a_bits, stream, n_major);
    launch_exl3_gemv_from_xh_f16(xh_b_f16, b_trellis, b_svh, out_b, M, N_b, K, b_bits, stream, n_major);
}

void launch_exl3_gemv(const float* x, const uint8_t* trellis,
                      const uint16_t* suh_f16, const uint16_t* svh_f16,
                      float* xh_scratch, float* y,
                      uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                      cudaStream_t stream, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("EXL3 GEMV requires N and K divisible by 128");
    }
    if (M == 1u) {
        launch_hadamard128_pre(x, suh_f16, xh_scratch, M, K, stream);
    } else {
        {
            Exl3Fp8DenseState& st = exl3_fp8_dense_state();
            std::lock_guard<std::mutex> lk(st.mu);
            st.invalidate_pre_amax(xh_scratch);
        }
        uint32_t wpb = hadamard_warps_per_block(M);
        k_hadamard128_pre_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(x, suh_f16, reinterpret_cast<__half*>(xh_scratch), M, K);
    }
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    switch (bits) {
        case 2: dispatch_gemv_bits<2>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 3: dispatch_gemv_bits<3>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 4: dispatch_gemv_bits<4>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 5: dispatch_gemv_bits<5>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 6: dispatch_gemv_bits<6>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 7: dispatch_gemv_bits<7>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 8: dispatch_gemv_bits<8>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 9: dispatch_gemv_bits<9>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 10: dispatch_gemv_bits<10>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 11: dispatch_gemv_bits<11>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 12: dispatch_gemv_bits<12>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 13: dispatch_gemv_bits<13>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 14: dispatch_gemv_bits<14>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 15: dispatch_gemv_bits<15>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 16: dispatch_gemv_bits<16>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        default: throw std::runtime_error("Unsupported EXL3 bitrate: " + std::to_string(bits));
    }
}

template <int BITS>
static void dispatch_gemv_from_bf16_m1_mma(const __half* xh_f16, const uint32_t* trellis, const uint16_t* svh,
                                           float* y, uint32_t N, uint32_t K, cudaStream_t stream, bool n_major) {
    uint32_t n_blocks = N / 128u;
    uint32_t tiles_k = K / 16u;
    uint32_t sk = (n_blocks >= 40u) ? 1u : pick_split_k(n_blocks, 1u, tiles_k);
    if (sk > 1u) {
        float* sk_buf = splitk_scratch(stream).ensure((size_t)sk * N);
        k_exl3_dense_4w_ksplit<BITS, true><<<dim3(n_blocks, 1u, sk), 128, 0, stream>>>(
            xh_f16, trellis, svh, sk_buf, 1u, N, K, sk, n_major);
        uint32_t e4 = N >> 2;
        k_exl3_splitk_reduce<<<(e4 + 255u) / 256u, 256, 0, stream>>>(sk_buf, y, N, sk);
    } else {
        k_exl3_dense_4w_ksplit<BITS, false><<<dim3(n_blocks, 1u, 1u), 128, 0, stream>>>(
            xh_f16, trellis, svh, y, 1u, N, K, 1u, n_major);
    }
}

void launch_exl3_gemv_from_bf16(const uint16_t* x_bf16, const uint8_t* trellis,
                                const uint16_t* suh_f16, const uint16_t* svh_f16,
                                float* xh_scratch, float* y,
                                uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                cudaStream_t stream, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("EXL3 GEMV requires N and K divisible by 128");
    }
    uint32_t wpb = hadamard_warps_per_block(M);
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    if (M == 1u && (K / 16u) >= 16u) {
        __half* xh_f16 = reinterpret_cast<__half*>(xh_scratch);
        k_hadamard128_pre_bf16_to_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
            x_bf16, suh_f16, xh_f16, 1u, K);
        switch (bits) {
            case 2: dispatch_gemv_from_bf16_m1_mma<2>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 3: dispatch_gemv_from_bf16_m1_mma<3>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 4: dispatch_gemv_from_bf16_m1_mma<4>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 5: dispatch_gemv_from_bf16_m1_mma<5>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 6: dispatch_gemv_from_bf16_m1_mma<6>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 7: dispatch_gemv_from_bf16_m1_mma<7>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 8: dispatch_gemv_from_bf16_m1_mma<8>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 9: dispatch_gemv_from_bf16_m1_mma<9>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 10: dispatch_gemv_from_bf16_m1_mma<10>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 11: dispatch_gemv_from_bf16_m1_mma<11>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 12: dispatch_gemv_from_bf16_m1_mma<12>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 13: dispatch_gemv_from_bf16_m1_mma<13>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 14: dispatch_gemv_from_bf16_m1_mma<14>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 15: dispatch_gemv_from_bf16_m1_mma<15>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            case 16: dispatch_gemv_from_bf16_m1_mma<16>(xh_f16, tp, svh_f16, y, N, K, stream, n_major); return;
            default: throw std::runtime_error("Unsupported EXL3 bitrate: " + std::to_string(bits));
        }
    }
    if (M == 1u) {
        k_hadamard128_pre_bf16_to_f32<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
            x_bf16, suh_f16, xh_scratch, M, K);
    } else {
        {
            Exl3Fp8DenseState& st = exl3_fp8_dense_state();
            std::lock_guard<std::mutex> lk(st.mu);
            st.invalidate_pre_amax(xh_scratch);
        }
        k_hadamard128_pre_bf16_to_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
            x_bf16, suh_f16, reinterpret_cast<__half*>(xh_scratch), M, K);
    }
    switch (bits) {
        case 2: dispatch_gemv_bits<2>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 3: dispatch_gemv_bits<3>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 4: dispatch_gemv_bits<4>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 5: dispatch_gemv_bits<5>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 6: dispatch_gemv_bits<6>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 7: dispatch_gemv_bits<7>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 8: dispatch_gemv_bits<8>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 9: dispatch_gemv_bits<9>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 10: dispatch_gemv_bits<10>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 11: dispatch_gemv_bits<11>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 12: dispatch_gemv_bits<12>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 13: dispatch_gemv_bits<13>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 14: dispatch_gemv_bits<14>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 15: dispatch_gemv_bits<15>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 16: dispatch_gemv_bits<16>(xh_scratch, tp, svh_f16, y, M, N, K, stream, n_major); break;
        default: throw std::runtime_error("Unsupported EXL3 bitrate: " + std::to_string(bits));
    }
}

void launch_exl3_gemv_from_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                  const uint16_t* svh_f16, float* y,
                                  uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                  cudaStream_t stream, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    if (M < 2u) {
        throw std::runtime_error("launch_exl3_gemv_from_xh_f16 requires M >= 2");
    }
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("EXL3 GEMV requires N and K divisible by 128");
    }
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    const float* xh = reinterpret_cast<const float*>(xh_f16);
    switch (bits) {
        case 2: dispatch_gemv_bits<2>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 3: dispatch_gemv_bits<3>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 4: dispatch_gemv_bits<4>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 5: dispatch_gemv_bits<5>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 6: dispatch_gemv_bits<6>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 7: dispatch_gemv_bits<7>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 8: dispatch_gemv_bits<8>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 9: dispatch_gemv_bits<9>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 10: dispatch_gemv_bits<10>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 11: dispatch_gemv_bits<11>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 12: dispatch_gemv_bits<12>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 13: dispatch_gemv_bits<13>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 14: dispatch_gemv_bits<14>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 15: dispatch_gemv_bits<15>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        case 16: dispatch_gemv_bits<16>(xh, tp, svh_f16, y, M, N, K, stream, n_major); break;
        default: throw std::runtime_error("Unsupported EXL3 bitrate: " + std::to_string(bits));
    }
}

template <int BITS>
static void dispatch_gemv_to_rdma_bf16_bits(const __half* xh_f16, const uint32_t* tp, const uint16_t* svh_f16,
                                            float* sk_buf, uint32_t M, uint32_t N, uint32_t K, uint32_t n_blocks,
                                            uint32_t m_blocks, uint32_t sk, cudaStream_t stream, bool n_major) {
    if (M <= 8u && (K / 16u) >= 16u) {
        k_exl3_dense_4w_ksplit<BITS, true><<<dim3(n_blocks, 1u, sk), 128, 0, stream>>>(
            xh_f16, tp, svh_f16, sk_buf, M, N, K, sk, n_major);
    } else if (M <= 8u) {
        k_exl3_gemm_mma_16x128<BITS, true, true><<<dim3(n_blocks, 1u, sk), 256, 0, stream>>>(
            xh_f16, tp, svh_f16, sk_buf, M, N, K, sk, n_major);
    } else {
        k_exl3_gemm_mma_16x128<BITS, true, false><<<dim3(n_blocks, m_blocks, sk), 256, 0, stream>>>(
            xh_f16, tp, svh_f16, sk_buf, M, N, K, sk, n_major);
    }
}

bool launch_exl3_gemv_to_rdma_bf16_signal(const float* x, const uint8_t* trellis,
                                          const uint16_t* suh_f16, const uint16_t* svh_f16,
                                          float* xh_scratch,
                                          uint16_t* send_arena, uint32_t slot_elems, uint32_t slot_mask,
                                          uint32_t* d_seq_counter, uint32_t* ctrl_elems, uint32_t* ctrl_doorbell,
                                          uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                          cudaStream_t stream, bool n_major, bool x_is_xh_f16) {
    if (M < 2u || M >= 32u || (N & 127u) != 0u || (K & 127u) != 0u) return false;
    uint32_t n_blocks = N / 128u;
    uint32_t m_blocks = (M + 15u) / 16u;
    uint32_t sk = pick_split_k(n_blocks, m_blocks, K / 16u);
    if (sk <= 1u) return false;
    uint32_t elems = M * N;
    if ((elems & 3u) != 0u) return false;
    const __half* xh_f16 = nullptr;
    if (x_is_xh_f16) {
        xh_f16 = reinterpret_cast<const __half*>(x);
    } else {
        uint32_t wpb = hadamard_warps_per_block(M);
        __half* xh_w = reinterpret_cast<__half*>(xh_scratch);
        k_hadamard128_pre_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
            x, suh_f16, xh_w, M, K);
        xh_f16 = xh_w;
    }
    float* sk_buf = splitk_scratch(stream).ensure((size_t)sk * elems);
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    switch (bits) {
        case 2: dispatch_gemv_to_rdma_bf16_bits<2>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 3: dispatch_gemv_to_rdma_bf16_bits<3>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 4: dispatch_gemv_to_rdma_bf16_bits<4>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 5: dispatch_gemv_to_rdma_bf16_bits<5>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 6: dispatch_gemv_to_rdma_bf16_bits<6>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 7: dispatch_gemv_to_rdma_bf16_bits<7>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 8: dispatch_gemv_to_rdma_bf16_bits<8>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 9: dispatch_gemv_to_rdma_bf16_bits<9>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 10: dispatch_gemv_to_rdma_bf16_bits<10>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 11: dispatch_gemv_to_rdma_bf16_bits<11>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 12: dispatch_gemv_to_rdma_bf16_bits<12>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 13: dispatch_gemv_to_rdma_bf16_bits<13>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 14: dispatch_gemv_to_rdma_bf16_bits<14>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 15: dispatch_gemv_to_rdma_bf16_bits<15>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        case 16: dispatch_gemv_to_rdma_bf16_bits<16>(xh_f16, tp, svh_f16, sk_buf, M, N, K, n_blocks, m_blocks, sk, stream, n_major); break;
        default: return false;
    }
    uint32_t e4 = elems >> 2;
    uint32_t rblk = std::min<uint32_t>(16u, std::max<uint32_t>(1u, (e4 + 255u) / 256u));
    k_exl3_splitk_reduce_rdma_bf16_signal<<<rblk, 256, 0, stream>>>(
        sk_buf, send_arena, elems, sk, slot_elems, slot_mask, d_seq_counter, ctrl_elems, ctrl_doorbell);
    return true;
}

void launch_exl3_gemv_to_bf16(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y_f32_scratch, uint16_t* y_bf16,
                              uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                              cudaStream_t stream, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    if (M < 32u) {
        throw std::runtime_error("launch_exl3_gemv_to_bf16 requires M >= 32");
    }
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("EXL3 GEMV requires N and K divisible by 128");
    }
    uint32_t wpb = hadamard_warps_per_block(M);
    __half* xh_f16 = reinterpret_cast<__half*>(xh_scratch);
    k_hadamard128_pre_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
        x, suh_f16, xh_f16, M, K);
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    switch (bits) {
        case 2: dispatch_gemv_bits_bf16<2>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 3: dispatch_gemv_bits_bf16<3>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 4: dispatch_gemv_bits_bf16<4>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 5: dispatch_gemv_bits_bf16<5>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 6: dispatch_gemv_bits_bf16<6>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 7: dispatch_gemv_bits_bf16<7>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 8: dispatch_gemv_bits_bf16<8>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 9: dispatch_gemv_bits_bf16<9>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 10: dispatch_gemv_bits_bf16<10>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 11: dispatch_gemv_bits_bf16<11>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 12: dispatch_gemv_bits_bf16<12>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 13: dispatch_gemv_bits_bf16<13>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 14: dispatch_gemv_bits_bf16<14>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 15: dispatch_gemv_bits_bf16<15>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        case 16: dispatch_gemv_bits_bf16<16>(xh_f16, tp, svh_f16, y_f32_scratch, y_bf16, M, N, K, stream, n_major); break;
        default: throw std::runtime_error("Unsupported EXL3 bitrate: " + std::to_string(bits));
    }
}

void launch_exl3_prefill_dense_f16_to_f32(const uint16_t* xh_f16, const uint8_t* trellis,
                                    const uint16_t* svh_f16, float* y,
                                    uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                    cudaStream_t stream, bool beta_add) {
    if (M == 0u || N == 0u || K == 0u) return;
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("launch_exl3_prefill_dense_f16_to_f32 requires N and K divisible by 128");
    }
    const __half* d_x = reinterpret_cast<const __half*>(xh_f16);
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    if (beta_add) {
        switch (bits) {
            case 2: dispatch_prefill_dense_bits<2, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 3: dispatch_prefill_dense_bits<3, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 4: dispatch_prefill_dense_bits<4, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 5: dispatch_prefill_dense_bits<5, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 6: dispatch_prefill_dense_bits<6, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 7: dispatch_prefill_dense_bits<7, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 8: dispatch_prefill_dense_bits<8, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 9: dispatch_prefill_dense_bits<9, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 10: dispatch_prefill_dense_bits<10, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 11: dispatch_prefill_dense_bits<11, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 12: dispatch_prefill_dense_bits<12, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 13: dispatch_prefill_dense_bits<13, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 14: dispatch_prefill_dense_bits<14, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 15: dispatch_prefill_dense_bits<15, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 16: dispatch_prefill_dense_bits<16, false, true>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            default: throw std::runtime_error("Unsupported EXL3 bitrate: " + std::to_string(bits));
        }
    } else {
        switch (bits) {
            case 2: dispatch_prefill_dense_bits<2, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 3: dispatch_prefill_dense_bits<3, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 4: dispatch_prefill_dense_bits<4, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 5: dispatch_prefill_dense_bits<5, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 6: dispatch_prefill_dense_bits<6, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 7: dispatch_prefill_dense_bits<7, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 8: dispatch_prefill_dense_bits<8, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 9: dispatch_prefill_dense_bits<9, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 10: dispatch_prefill_dense_bits<10, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 11: dispatch_prefill_dense_bits<11, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 12: dispatch_prefill_dense_bits<12, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 13: dispatch_prefill_dense_bits<13, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 14: dispatch_prefill_dense_bits<14, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 15: dispatch_prefill_dense_bits<15, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            case 16: dispatch_prefill_dense_bits<16, false, false>(d_x, tp, svh_f16, y, nullptr, M, N, K, stream); break;
            default: throw std::runtime_error("Unsupported EXL3 bitrate: " + std::to_string(bits));
        }
    }
}

void launch_exl3_prefill_dense_f16_to_bf16(const uint16_t* xh_f16, const uint8_t* trellis,
                                     const uint16_t* svh_f16, uint16_t* y_bf16,
                                     uint32_t M, uint32_t N, uint32_t K, uint32_t bits,
                                     cudaStream_t stream, bool beta_add, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("launch_exl3_prefill_dense_f16_to_bf16 requires N and K divisible by 128");
    }
    const __half* d_x = reinterpret_cast<const __half*>(xh_f16);
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    if (beta_add) {
        switch (bits) {
            case 2: dispatch_prefill_dense_bits<2, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 3: dispatch_prefill_dense_bits<3, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 4: dispatch_prefill_dense_bits<4, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 5: dispatch_prefill_dense_bits<5, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 6: dispatch_prefill_dense_bits<6, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 7: dispatch_prefill_dense_bits<7, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 8: dispatch_prefill_dense_bits<8, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 9: dispatch_prefill_dense_bits<9, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 10: dispatch_prefill_dense_bits<10, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 11: dispatch_prefill_dense_bits<11, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 12: dispatch_prefill_dense_bits<12, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 13: dispatch_prefill_dense_bits<13, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 14: dispatch_prefill_dense_bits<14, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 15: dispatch_prefill_dense_bits<15, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 16: dispatch_prefill_dense_bits<16, true, true>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            default: throw std::runtime_error("Unsupported EXL3 bitrate: " + std::to_string(bits));
        }
    } else {
        switch (bits) {
            case 2: dispatch_prefill_dense_bits<2, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 3: dispatch_prefill_dense_bits<3, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 4: dispatch_prefill_dense_bits<4, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 5: dispatch_prefill_dense_bits<5, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 6: dispatch_prefill_dense_bits<6, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 7: dispatch_prefill_dense_bits<7, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 8: dispatch_prefill_dense_bits<8, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 9: dispatch_prefill_dense_bits<9, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 10: dispatch_prefill_dense_bits<10, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 11: dispatch_prefill_dense_bits<11, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 12: dispatch_prefill_dense_bits<12, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 13: dispatch_prefill_dense_bits<13, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 14: dispatch_prefill_dense_bits<14, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 15: dispatch_prefill_dense_bits<15, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            case 16: dispatch_prefill_dense_bits<16, true, false>(d_x, tp, svh_f16, nullptr, y_bf16, M, N, K, stream, n_major); break;
            default: throw std::runtime_error("Unsupported EXL3 bitrate: " + std::to_string(bits));
        }
    }
}

void clear_exl3_fp8_dense_scale_cache() {
    Exl3Fp8DenseState& st = exl3_fp8_dense_state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.scale_w_idx.clear();
    st.scale_w_used = 0u;
    st.pre_amax[0] = {};
    st.pre_amax[1] = {};
}

void launch_exl3_swiglu(const float* gate, const float* up, float* out,
                        uint32_t n, float clamp, cudaStream_t stream) {
    if (n == 0u) return;
    k_exl3_swiglu_vec<<<(n + 255u) / 256u, 256, 0, stream>>>(gate, up, out, n, clamp);
}

void launch_exl3_swiglu_hadamard128_pre_f16(const float* gate, const float* up,
                                            const uint16_t* suh_f16, uint16_t* xh_f16,
                                            uint32_t M, uint32_t K, float clamp, cudaStream_t stream) {
    if (M == 0u || K == 0u) return;
    if ((K & 127u) != 0u) {
        throw std::runtime_error("launch_exl3_swiglu_hadamard128_pre_f16 requires K divisible by 128");
    }
    uint32_t wpb = hadamard_warps_per_block(M);
    uint32_t* d_amax = nullptr;
    if (M >= 1024u && K >= 1024u) {
        Exl3Fp8DenseState& st = exl3_fp8_dense_state();
        std::lock_guard<std::mutex> lk(st.mu);
        d_amax = st.prepare_pre_amax(0, xh_f16, (size_t)M * K, stream);
    }
    k_exl3_swiglu_hadamard128_pre_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
        gate, up, suh_f16, reinterpret_cast<__half*>(xh_f16), M, K, clamp, d_amax);
}

void launch_exl3_dense_gate_up_swiglu(const float* x,
                                      const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh, uint32_t gate_bits,
                                      const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint32_t up_bits,
                                      float* xh_scratch, float* gate_tmp, float* up_tmp, float* out_act,
                                      uint32_t M, uint32_t N, uint32_t K, float clamp, cudaStream_t stream, bool n_major) {
    if (M == 0u || N == 0u || K == 0u) return;
    if (M >= 2u && M < 32u && gate_bits == up_bits && (N & 127u) == 0u && (K & 127u) == 0u) {
        __half* xh_g = reinterpret_cast<__half*>(xh_scratch);
        __half* xh_u = xh_g + (size_t)M * K;
        uint32_t wpb = hadamard_warps_per_block(M);
        k_hadamard128_pre_dual_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(x, gate_suh, up_suh, xh_g, xh_u, M, K);
        const uint32_t* tg = reinterpret_cast<const uint32_t*>(gate_trellis);
        const uint32_t* tu = reinterpret_cast<const uint32_t*>(up_trellis);
        switch (gate_bits) {
            case 2: dispatch_dual_gemm_swiglu_bits<2>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 3: dispatch_dual_gemm_swiglu_bits<3>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 4: dispatch_dual_gemm_swiglu_bits<4>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 5: dispatch_dual_gemm_swiglu_bits<5>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 6: dispatch_dual_gemm_swiglu_bits<6>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 7: dispatch_dual_gemm_swiglu_bits<7>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 8: dispatch_dual_gemm_swiglu_bits<8>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 9: dispatch_dual_gemm_swiglu_bits<9>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 10: dispatch_dual_gemm_swiglu_bits<10>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 11: dispatch_dual_gemm_swiglu_bits<11>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 12: dispatch_dual_gemm_swiglu_bits<12>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 13: dispatch_dual_gemm_swiglu_bits<13>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 14: dispatch_dual_gemm_swiglu_bits<14>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 15: dispatch_dual_gemm_swiglu_bits<15>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            case 16: dispatch_dual_gemm_swiglu_bits<16>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major); return;
            default: throw std::runtime_error("Unsupported EXL3 dual bitrate: " + std::to_string(gate_bits));
        }
    }
    launch_exl3_gemv(x, gate_trellis, gate_suh, gate_svh, xh_scratch, gate_tmp, M, N, K, gate_bits, stream, n_major);
    launch_exl3_gemv(x, up_trellis, up_suh, up_svh, xh_scratch, up_tmp, M, N, K, up_bits, stream, n_major);
    uint32_t total = M * N;
    k_exl3_swiglu_vec<<<(total + 255u) / 256u, 256, 0, stream>>>(gate_tmp, up_tmp, out_act, total, clamp);
}

void launch_exl3_dense_gate_up_swiglu_from_xh_f16(const uint16_t* xh_g_f16, const uint16_t* xh_u_f16,
                                                  const uint8_t* gate_trellis, const uint16_t* gate_svh, uint32_t gate_bits,
                                                  const uint8_t* up_trellis, const uint16_t* up_svh, uint32_t up_bits,
                                                  float* gate_tmp, float* up_tmp, float* out_act,
                                                  uint32_t M, uint32_t N, uint32_t K, float clamp, cudaStream_t stream,
                                                  bool n_major, const uint16_t* down_suh, bool* out_act_is_f16_xh) {
    if (out_act_is_f16_xh != nullptr) *out_act_is_f16_xh = false;
    if (M == 0u || N == 0u || K == 0u) return;
    if (M >= 2u && M < 32u && gate_bits == up_bits && (N & 127u) == 0u && (K & 127u) == 0u) {
        const __half* xh_g = reinterpret_cast<const __half*>(xh_g_f16);
        const __half* xh_u = reinterpret_cast<const __half*>(xh_u_f16);
        const uint32_t* tg = reinterpret_cast<const uint32_t*>(gate_trellis);
        const uint32_t* tu = reinterpret_cast<const uint32_t*>(up_trellis);
        switch (gate_bits) {
            case 2: dispatch_dual_gemm_swiglu_bits<2>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 3: dispatch_dual_gemm_swiglu_bits<3>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 4: dispatch_dual_gemm_swiglu_bits<4>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 5: dispatch_dual_gemm_swiglu_bits<5>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 6: dispatch_dual_gemm_swiglu_bits<6>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 7: dispatch_dual_gemm_swiglu_bits<7>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 8: dispatch_dual_gemm_swiglu_bits<8>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 9: dispatch_dual_gemm_swiglu_bits<9>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 10: dispatch_dual_gemm_swiglu_bits<10>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 11: dispatch_dual_gemm_swiglu_bits<11>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 12: dispatch_dual_gemm_swiglu_bits<12>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 13: dispatch_dual_gemm_swiglu_bits<13>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 14: dispatch_dual_gemm_swiglu_bits<14>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 15: dispatch_dual_gemm_swiglu_bits<15>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            case 16: dispatch_dual_gemm_swiglu_bits<16>(xh_g, xh_u, tg, tu, gate_svh, up_svh, gate_tmp, up_tmp, out_act, M, N, K, clamp, stream, n_major, down_suh, out_act_is_f16_xh); return;
            default: throw std::runtime_error("Unsupported EXL3 dual bitrate: " + std::to_string(gate_bits));
        }
    }
    launch_exl3_gemv_from_xh_f16(xh_g_f16, gate_trellis, gate_svh, gate_tmp, M, N, K, gate_bits, stream, n_major);
    launch_exl3_gemv_from_xh_f16(xh_u_f16, up_trellis, up_svh, up_tmp, M, N, K, up_bits, stream, n_major);
    uint32_t total = M * N;
    k_exl3_swiglu_vec<<<(total + 255u) / 256u, 256, 0, stream>>>(gate_tmp, up_tmp, out_act, total, clamp);
}

template <int BITS, bool ATOMIC_OUT>
__global__ void k_exl3_grouped_gemm_mma_16x128(const __half* __restrict__ xh,
                                               const uint8_t* __restrict__ trellis_bytes,
                                               const uint16_t* __restrict__ svh,
                                               float* __restrict__ y,
                                               uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                               uint32_t group_stride_bytes, uint32_t split_k, bool n_major = false) {
    uint32_t n_blk = blockIdx.x;
    uint32_t gm = blockIdx.y;
    uint32_t sk_id = blockIdx.z;
    uint32_t g = gm % groups;
    uint32_t m_base = (gm / groups) * 16u;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n || m_base >= M) return;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(trellis_bytes + (size_t)g * group_stride_bytes);
    const uint16_t* sg = svh + (size_t)g * N;

    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t m0 = m_base + gid;
    uint32_t m1 = m_base + gid + 8u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;
    size_t k_stride = n_major ? (8u * tile_words) : ((size_t)tiles_n * tile_words);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint32_t b_smem[3][8 * BITS * 4];
    constexpr uint32_t total_int4 = 8u * (uint32_t)BITS;
    size_t k_stride_int4 = k_stride >> 2;
    const int4* g_base = reinterpret_cast<const int4*>(
        trellis + (n_major ? (((size_t)n_blk * tiles_k + tk_start) * 8u * tile_words)
                           : (((size_t)tk_start * tiles_n + n_blk * 8u) * tile_words)));
    uint32_t tid_lin = threadIdx.x;
    if (tid_lin < total_int4) {
        cp_async_cg_16(&b_smem[0][tid_lin * 4u], g_base + tid_lin);
    }
    cp_async_commit();
    if (tk_start + 1u < tk_end && tid_lin < total_int4) {
        cp_async_cg_16(&b_smem[1][tid_lin * 4u], g_base + k_stride_int4 + tid_lin);
    }
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    uint32_t stage = 0u;
    uint32_t wr_stage = 2u;
    const int4* g_pref = g_base + 2u * k_stride_int4;
    for (uint32_t tk = tk_start; tk < tk_end; ++tk, g_pref += k_stride_int4) {
        if (tk + 2u < tk_end && tid_lin < total_int4) {
            cp_async_cg_16(&b_smem[wr_stage][tid_lin * 4u], g_pref + tid_lin);
        }
        cp_async_commit();

        const uint32_t* my_b = &b_smem[stage][warp * tile_words];
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
        dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);

        uint32_t kbase = tk << 4;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (m0 < M) {
            const __half* xp0 = xh + ((size_t)m0 * groups + g) * K + kbase;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
        }
        if (m1 < M) {
            const __half* xp1 = xh + ((size_t)m1 * groups + g) * K + kbase;
            a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
            a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
        }
        mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);

        cp_async_wait<1>();
        __syncthreads();
        wr_stage = stage;
        stage = (stage == 2u) ? 0u : (stage + 1u);
    }
    cp_async_wait<0>();
#else
    __shared__ uint32_t b_smem[8][BITS * 4];
    uint32_t* my_b = b_smem[warp];
    const uint32_t* t_ptr = trellis + (n_major ? ((((size_t)n_blk * tiles_k + tk_start) * 8u + warp) * tile_words)
                                               : (((size_t)tk_start * tiles_n + tn) * tile_words));
    int4 cur_v{};
    if (lane < (uint32_t)BITS) {
        cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(t_ptr) + lane);
    }

    for (uint32_t tk = tk_start; tk < tk_end; ++tk, t_ptr += k_stride) {
        if (tk + 3u < tk_end) {
            prefetch_exl3_tile_l2<BITS>(t_ptr + 3u * k_stride, lane);
        }
        if (lane < (uint32_t)BITS) {
            reinterpret_cast<int4*>(my_b)[lane] = cur_v;
        }
        __syncwarp();
        if (tk + 1u < tk_end && lane < (uint32_t)BITS) {
            cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(t_ptr + k_stride) + lane);
        }
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
        dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);
        __syncwarp();

        uint32_t kbase = tk << 4;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (m0 < M) {
            const __half* xp0 = xh + ((size_t)m0 * groups + g) * K + kbase;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
        }
        if (m1 < M) {
            const __half* xp1 = xh + ((size_t)m1 * groups + g) * K + kbase;
            a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
            a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
        }
        mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
    }
#endif

    __shared__ float smem[16][128];
    uint32_t n_off = warp * 16u;
    smem[gid][n_off + tid * 2u] = c00;
    smem[gid][n_off + tid * 2u + 1u] = c01;
    smem[gid + 8u][n_off + tid * 2u] = c02;
    smem[gid + 8u][n_off + tid * 2u + 1u] = c03;
    smem[gid][n_off + 8u + tid * 2u] = c10;
    smem[gid][n_off + 8u + tid * 2u + 1u] = c11;
    smem[gid + 8u][n_off + 8u + tid * 2u] = c12;
    smem[gid + 8u][n_off + 8u + tid * 2u + 1u] = c13;
    __syncthreads();

    #pragma unroll
    for (uint32_t r = 0; r < 2u; ++r) {
        uint32_t rm = warp + r * 8u;
        if (m_base + rm < M) {
            uint32_t idx = lane * 4u;
            float v0 = smem[rm][idx + 0u], v1 = smem[rm][idx + 1u], v2 = smem[rm][idx + 2u], v3 = smem[rm][idx + 3u];
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            uint32_t n0 = n_blk * 128u + idx;
            float* ym = (ATOMIC_OUT ? (y + (size_t)sk_id * (size_t)M * groups * N) : y) + ((size_t)(m_base + rm) * groups + g) * N + n0;
            float o0 = v0 * half_bits_to_f32(sg[n0 + 0u]);
            float o1 = v1 * half_bits_to_f32(sg[n0 + 1u]);
            float o2 = v2 * half_bits_to_f32(sg[n0 + 2u]);
            float o3 = v3 * half_bits_to_f32(sg[n0 + 3u]);
            *reinterpret_cast<float4*>(ym) = make_float4(o0, o1, o2, o3);
        }
    }
}

template <int BITS>
void dispatch_grouped_bits(const float* xh, const uint8_t* trellis, const uint16_t* svh, float* y,
                           uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                           uint32_t group_stride_bytes, cudaStream_t stream,
                           const uint16_t* next_suh = nullptr, bool* out_is_f16_xh = nullptr) {
    uint32_t n_blocks = N / 128u;
    if (M == 1u) {
        uint32_t sk = pick_split_k(n_blocks, groups, K / 16u);
        if (sk > 1u) cudaMemsetAsync(y, 0, (size_t)groups * N * sizeof(float), stream);
        k_exl3_grouped_gemv_128<BITS><<<dim3(n_blocks, groups, sk), 256, 0, stream>>>(
            xh, trellis, svh, y, M, groups, N, K, group_stride_bytes, sk);
    } else if (M >= 32u) {
        const __half* d_x = reinterpret_cast<const __half*>(xh);
        if (M >= 128u) {
            uint32_t m_blocks = (M + 127u) >> 7;
            k_exl3_prefill_dense_mma<BITS, false, false, 8><<<dim3(m_blocks * n_blocks, groups, 1u), 256, 0, stream>>>(
                d_x, reinterpret_cast<const uint32_t*>(trellis), svh, y, nullptr, M, N, K, false, groups, group_stride_bytes);
        } else {
            uint32_t m_blocks = (M + 63u) >> 6;
            k_exl3_prefill_dense_mma<BITS, false, false, 4><<<dim3(m_blocks * n_blocks, groups, 1u), 256, 0, stream>>>(
                d_x, reinterpret_cast<const uint32_t*>(trellis), svh, y, nullptr, M, N, K, false, groups, group_stride_bytes);
        }
    } else {
        const __half* xh_f16 = reinterpret_cast<const __half*>(xh);
        uint32_t m_blocks = (M + 15u) / 16u;
        uint32_t sk = pick_split_k(n_blocks, groups * m_blocks, K / 16u);
        if (sk > 1u) {
            uint32_t total_N = groups * N;
            uint32_t elems = M * total_N;
            float* sk_buf = splitk_scratch(stream).ensure((size_t)sk * elems);
            if (M <= 8u && (K / 16u) >= 16u) {
                k_exl3_grouped_4w_ksplit<BITS, true><<<dim3(n_blocks, groups, sk), 128, 0, stream>>>(
                    xh_f16, trellis, svh, sk_buf, M, groups, N, K, group_stride_bytes, sk);
            } else {
                k_exl3_grouped_gemm_mma_16x128<BITS, true><<<dim3(n_blocks, groups * m_blocks, sk), 256, 0, stream>>>(
                    xh_f16, trellis, svh, sk_buf, M, groups, N, K, group_stride_bytes, sk);
            }
            if (next_suh != nullptr && out_is_f16_xh != nullptr && (total_N & 127u) == 0u) {
                uint32_t wpb = hadamard_warps_per_block(M);
                k_exl3_splitk_reduce_hadamard128_pre_f16<<<dim3((M + wpb - 1u) / wpb, total_N / 128u, 1u), wpb * 32u, 0, stream>>>(
                    sk_buf, next_suh, reinterpret_cast<__half*>(y), M, total_N, sk);
                *out_is_f16_xh = true;
            } else {
                uint32_t e4 = elems >> 2;
                k_exl3_splitk_reduce<<<(e4 + 255u) / 256u, 256, 0, stream>>>(sk_buf, y, elems, sk);
            }
        } else {
            if (M <= 8u && (K / 16u) >= 16u) {
                k_exl3_grouped_4w_ksplit<BITS, false><<<dim3(n_blocks, groups, 1u), 128, 0, stream>>>(
                    xh_f16, trellis, svh, y, M, groups, N, K, group_stride_bytes, 1u);
            } else {
                k_exl3_grouped_gemm_mma_16x128<BITS, false><<<dim3(n_blocks, groups * m_blocks, 1u), 256, 0, stream>>>(
                    xh_f16, trellis, svh, y, M, groups, N, K, group_stride_bytes, 1u);
            }
        }
    }
}

void launch_exl3_grouped_gemv(const float* x, const uint8_t* trellis,
                              const uint16_t* suh_f16, const uint16_t* svh_f16,
                              float* xh_scratch, float* y,
                              uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                              uint32_t bits, uint32_t group_stride_bytes,
                              cudaStream_t stream,
                              const uint16_t* next_suh, bool* out_is_f16_xh) {
    if (out_is_f16_xh != nullptr) *out_is_f16_xh = false;
    if (M == 0u || groups == 0u || N == 0u || K == 0u) return;
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("EXL3 grouped GEMV requires N and K divisible by 128");
    }
    uint32_t wpb = hadamard_warps_per_block(M);
    if (M == 1u) {
        k_hadamard128_pre_grouped<<<dim3((M + wpb - 1u) / wpb, K / 128u, groups), wpb * 32u, 0, stream>>>(x, suh_f16, xh_scratch, M, groups, K);
    } else {
        k_hadamard128_pre_grouped_f16<<<dim3((M + wpb - 1u) / wpb, K / 128u, groups), wpb * 32u, 0, stream>>>(x, suh_f16, reinterpret_cast<__half*>(xh_scratch), M, groups, K);
    }
    switch (bits) {
        case 2: dispatch_grouped_bits<2>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 3: dispatch_grouped_bits<3>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 4: dispatch_grouped_bits<4>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 5: dispatch_grouped_bits<5>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 6: dispatch_grouped_bits<6>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 7: dispatch_grouped_bits<7>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 8: dispatch_grouped_bits<8>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 9: dispatch_grouped_bits<9>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 10: dispatch_grouped_bits<10>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 11: dispatch_grouped_bits<11>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 12: dispatch_grouped_bits<12>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 13: dispatch_grouped_bits<13>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 14: dispatch_grouped_bits<14>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 15: dispatch_grouped_bits<15>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        case 16: dispatch_grouped_bits<16>(xh_scratch, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream, next_suh, out_is_f16_xh); break;
        default: throw std::runtime_error("Unsupported EXL3 grouped bitrate: " + std::to_string(bits));
    }
}

void launch_exl3_grouped_gemv_from_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                          const uint16_t* svh_f16, float* y,
                                          uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                          uint32_t bits, uint32_t group_stride_bytes,
                                          cudaStream_t stream) {
    if (M == 0u || groups == 0u || N == 0u || K == 0u) return;
    if (M < 2u) {
        throw std::runtime_error("EXL3 grouped GEMV from xh_f16 requires M >= 2");
    }
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("EXL3 grouped GEMV requires N and K divisible by 128");
    }
    const float* xh_ptr = reinterpret_cast<const float*>(xh_f16);
    switch (bits) {
        case 2: dispatch_grouped_bits<2>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 3: dispatch_grouped_bits<3>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 4: dispatch_grouped_bits<4>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 5: dispatch_grouped_bits<5>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 6: dispatch_grouped_bits<6>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 7: dispatch_grouped_bits<7>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 8: dispatch_grouped_bits<8>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 9: dispatch_grouped_bits<9>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 10: dispatch_grouped_bits<10>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 11: dispatch_grouped_bits<11>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 12: dispatch_grouped_bits<12>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 13: dispatch_grouped_bits<13>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 14: dispatch_grouped_bits<14>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 15: dispatch_grouped_bits<15>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        case 16: dispatch_grouped_bits<16>(xh_ptr, trellis, svh_f16, y, M, groups, N, K, group_stride_bytes, stream); break;
        default: throw std::runtime_error("Unsupported EXL3 grouped bitrate: " + std::to_string(bits));
    }
}

template <int BITS>
bool try_exl3_grouped_prefill_to_xh_fp8(const __half* d_x, const uint8_t* trellis, const uint16_t* svh,
                                        const uint16_t* next_suh, uint16_t* out_xh_f16,
                                        uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                        uint32_t group_stride_bytes, cudaStream_t stream) {
    if (M < 1024u || N < 512u || K < 1024u || (M & 15u) != 0u || (uint64_t)M * N * K < 10000000000ull) {
        Exl3Fp8DenseState& st = exl3_fp8_dense_state();
        std::lock_guard<std::mutex> lk(st.mu);
        st.invalidate_pre_amax(d_x);
        return false;
    }
    Exl3Fp8DenseState& st = exl3_fp8_dense_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.init_if_needed()) return false;
    if (st.scale_w_used + groups > st.scale_w_cap) return false;
    if (!st.ensure_buffers((size_t)N * K, (size_t)M * K)) return false;
    if (st.ev_recorded && stream != st.last_stream) {
        cudaStreamWaitEvent(stream, st.ev_done, 0);
    }

    uint32_t ldc = groups * N;
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layB = nullptr, layA = nullptr, layC = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &st.d_scale_x, sizeof(st.d_scale_x));

    if (cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, N, M, ldc) != CUBLAS_STATUS_SUCCESS) {
        if (layB) cublasLtMatrixLayoutDestroy(layB);
        if (layA) cublasLtMatrixLayoutDestroy(layA);
        if (layC) cublasLtMatrixLayoutDestroy(layC);
        cublasLtMatmulDescDestroy(desc);
        return false;
    }

    Exl3Fp8DenseState::AlgoKey key{M, N, K, ldc, true};
    auto it_a = st.algo_cache.find(key);
    Exl3Fp8DenseState::CachedAlgo ca{};
    if (it_a != st.algo_cache.end()) {
        ca = it_a->second;
    } else {
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &st.ws_bytes, sizeof(st.ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        const float* d_sw_dummy = st.d_scale_w_pool;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sw_dummy, sizeof(d_sw_dummy));
        if (cublasLtMatmulAlgoGetHeuristic(st.lt, desc, layB, layA, layC, layC, pref, 1, &heur, &returned) == CUBLAS_STATUS_SUCCESS &&
            returned > 0 && heur.state == CUBLAS_STATUS_SUCCESS) {
            ca.ok = true;
            ca.algo = heur.algo;
        }
        cublasLtMatmulPreferenceDestroy(pref);
        st.algo_cache.emplace(key, ca);
    }

    if (!ca.ok) {
        cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layA);
        cublasLtMatrixLayoutDestroy(layC);
        cublasLtMatmulDescDestroy(desc);
        return false;
    }

    uint32_t x_row_stride = groups * K;
    float alpha = 1.0f;
    float beta = 0.0f;
    bool all_ok = true;
    for (uint32_t g = 0u; g < groups; ++g) {
        const uint32_t* tg = reinterpret_cast<const uint32_t*>(trellis + (size_t)g * group_stride_bytes);
        const uint16_t* svh_g = svh + (size_t)g * N;
        const float* d_sw = nullptr;
        auto it_sw = st.scale_w_idx.find(tg);
        if (it_sw != st.scale_w_idx.end()) {
            d_sw = st.d_scale_w_pool + it_sw->second;
        } else {
            if (st.scale_w_used >= st.scale_w_cap) { all_ok = false; break; }
            cudaMemsetAsync(st.d_amax_u, 0, sizeof(uint32_t), stream);
            k_exl3_dequant_fwht_svh_to_fp8<BITS, true><<<dim3(N >> 7, K >> 4, 1u), 256u, 0, stream>>>(
                tg, svh_g, nullptr, st.d_amax_u, nullptr, N, K, false);
            uint32_t h_amax_u = 0u;
            cudaMemcpyAsync(&h_amax_u, st.d_amax_u, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            float amax = 0.0f;
            std::memcpy(&amax, &h_amax_u, sizeof(float));
            float sw = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
            uint32_t slot = st.scale_w_used++;
            cudaMemcpyAsync(st.d_scale_w_pool + slot, &sw, sizeof(float), cudaMemcpyHostToDevice, stream);
            st.scale_w_idx.emplace(tg, slot);
            d_sw = st.d_scale_w_pool + slot;
        }
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sw, sizeof(d_sw));
        k_exl3_dequant_fwht_svh_to_fp8<BITS, false><<<dim3(N >> 7, K >> 4, 1u), 256u, 0, stream>>>(
            tg, svh_g, st.d_w, nullptr, d_sw, N, K, false);
        cudaMemsetAsync(st.d_amax_u, 0, sizeof(uint32_t), stream);
        k_exl3_amax_f16_strided<<<256u, 256u, 0, stream>>>(d_x, st.d_amax_u, M, K, x_row_stride, g * K);
        k_exl3_quant_f16_to_fp8_strided<<<256u, 256u, 0, stream>>>(d_x, st.d_x, st.d_amax_u, st.d_scale_x, M, K, x_row_stride, g * K);
        uint16_t* out_g = out_xh_f16 + (size_t)g * N;
        cublasStatus_t stat = cublasLtMatmul(
            st.lt, desc, &alpha, st.d_w, layB, st.d_x, layA, &beta, out_g, layC, out_g, layC,
            &ca.algo, st.d_ws, st.ws_bytes, stream);
        if (stat != CUBLAS_STATUS_SUCCESS) { all_ok = false; break; }
    }
    if (all_ok) {
        uint32_t total_n = groups * N;
        uint32_t wpb = hadamard_warps_per_block(M);
        uint32_t* d_amax_out = st.prepare_pre_amax(0, out_xh_f16, (size_t)M * total_n, stream);
        k_bf16_hadamard128_pre_inplace_f16<<<dim3((M + wpb - 1u) / wpb, total_n / 128u, 1u), wpb * 32u, 0, stream>>>(
            out_xh_f16, next_suh, M, total_n, d_amax_out);
    }
    cudaEventRecord(st.ev_done, stream);
    st.last_stream = stream;
    st.ev_recorded = true;
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatmulDescDestroy(desc);
    return all_ok;
}

template <int BITS>
void dispatch_grouped_prefill_to_xh_f16(const __half* d_x, const uint8_t* trellis, const uint16_t* svh,
                                        const uint16_t* next_suh, uint16_t* out_xh_f16,
                                        uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                        uint32_t group_stride_bytes, cudaStream_t stream) {
    if (try_exl3_grouped_prefill_to_xh_fp8<BITS>(d_x, trellis, svh, next_suh, out_xh_f16, M, groups, N, K, group_stride_bytes, stream)) {
        return;
    }
    uint32_t n_blocks = N >> 7;
    if (M >= 128u) {
        uint32_t m_blocks = (M + 127u) >> 7;
        k_exl3_prefill_dense_mma<BITS, false, false, 8, true><<<dim3(m_blocks * n_blocks, groups, 1u), 256, 0, stream>>>(
            d_x, reinterpret_cast<const uint32_t*>(trellis), svh, nullptr, out_xh_f16, M, N, K, false, groups, group_stride_bytes, next_suh);
    } else {
        uint32_t m_blocks = (M + 63u) >> 6;
        k_exl3_prefill_dense_mma<BITS, false, false, 4, true><<<dim3(m_blocks * n_blocks, groups, 1u), 256, 0, stream>>>(
            d_x, reinterpret_cast<const uint32_t*>(trellis), svh, nullptr, out_xh_f16, M, N, K, false, groups, group_stride_bytes, next_suh);
    }
}

void launch_exl3_grouped_gemv_from_xh_f16_to_xh_f16(const uint16_t* xh_f16, const uint8_t* trellis,
                                                    const uint16_t* svh_f16, const uint16_t* next_suh_f16,
                                                    uint16_t* out_xh_f16,
                                                    uint32_t M, uint32_t groups, uint32_t N, uint32_t K,
                                                    uint32_t bits, uint32_t group_stride_bytes,
                                                    cudaStream_t stream) {
    if (M == 0u || groups == 0u || N == 0u || K == 0u) return;
    if (M < 32u) {
        throw std::runtime_error("EXL3 grouped GEMV to_xh_f16 requires M >= 32");
    }
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("EXL3 grouped GEMV to_xh_f16 requires N and K divisible by 128");
    }
    const __half* d_x = reinterpret_cast<const __half*>(xh_f16);
    switch (bits) {
        case 2: dispatch_grouped_prefill_to_xh_f16<2>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 3: dispatch_grouped_prefill_to_xh_f16<3>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 4: dispatch_grouped_prefill_to_xh_f16<4>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 5: dispatch_grouped_prefill_to_xh_f16<5>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 6: dispatch_grouped_prefill_to_xh_f16<6>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 7: dispatch_grouped_prefill_to_xh_f16<7>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 8: dispatch_grouped_prefill_to_xh_f16<8>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 9: dispatch_grouped_prefill_to_xh_f16<9>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 10: dispatch_grouped_prefill_to_xh_f16<10>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 11: dispatch_grouped_prefill_to_xh_f16<11>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 12: dispatch_grouped_prefill_to_xh_f16<12>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 13: dispatch_grouped_prefill_to_xh_f16<13>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 14: dispatch_grouped_prefill_to_xh_f16<14>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 15: dispatch_grouped_prefill_to_xh_f16<15>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        case 16: dispatch_grouped_prefill_to_xh_f16<16>(d_x, trellis, svh_f16, next_suh_f16, out_xh_f16, M, groups, N, K, group_stride_bytes, stream); break;
        default: throw std::runtime_error("Unsupported EXL3 grouped bitrate: " + std::to_string(bits));
    }
}

namespace {

struct MoeGroupScratch {
    int32_t* d_buf = nullptr;
    size_t cap_ints = 0;
    uint32_t last_tile_m_step = 64u;
    bool last_out_act_fp8 = false;
    bool last_out_act_sorted = true;
    const void* last_out_act_ptr = nullptr;
    cudaStream_t last_out_act_stream = nullptr;
    float* d_scales = nullptr;
    size_t cap_scales = 0;
    int32_t* ensure(size_t need_ints) {
        if (need_ints > cap_ints) {
            if (d_buf) cudaFree(d_buf);
            size_t alloc_ints = std::max<size_t>(need_ints, 65536u);
            cudaMalloc(&d_buf, alloc_ints * sizeof(int32_t));
            cap_ints = alloc_ints;
        }
        return d_buf;
    }
    float* ensure_scales(size_t need_floats) {
        if (need_floats > cap_scales) {
            if (d_scales) cudaFree(d_scales);
            size_t alloc_f = std::max<size_t>(need_floats, 16384u);
            cudaMalloc(&d_scales, alloc_f * sizeof(float));
            cap_scales = alloc_f;
        }
        return d_scales;
    }
};

MoeGroupScratch& moe_group_scratch() {
    static MoeGroupScratch s;
    return s;
}

std::atomic<int> g_exl3_moe_fp8_override{-1};

bool exl3_moe_fp8_enabled() {
    static int cc_ok = -1;
    if (cc_ok < 0) {
        int dev = 0, cc_major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cc_major >= 9) {
            cc_ok = 1;
        } else {
            cc_ok = 0;
        }
    }
    const int ov = g_exl3_moe_fp8_override.load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov == 1) return cc_ok == 1;
    static int env_ok = -1;
    if (env_ok < 0) {
        const char* env = std::getenv("WARPGRID_EXL3_FP8_MOE");
        env_ok = (env && env[0] == '0') ? 0 : 1;
    }
    return (env_ok == 1) && (cc_ok == 1);
}

__global__ void k_exl3_moe_group_slots(const int32_t* __restrict__ topk_ids,
                                       uint32_t slots, uint32_t e_start, uint32_t e_count,
                                       int32_t* __restrict__ out_num_active,
                                       int32_t* __restrict__ out_active_exps,
                                       int32_t* __restrict__ out_exp_offsets,
                                       int32_t* __restrict__ out_sorted_slots,
                                       int32_t* __restrict__ out_num_tiles,
                                       int32_t* __restrict__ out_tile_a,
                                       int32_t* __restrict__ out_tile_m,
                                       uint32_t tile_m_step = 64u) {
    __shared__ int32_t counts[512];
    __shared__ int32_t write_pos[512];
    uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < e_count; e += blockDim.x) counts[e] = 0;
    __syncthreads();

    for (uint32_t s = tid; s < slots; s += blockDim.x) {
        int32_t e = topk_ids[s];
        if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
            atomicAdd(&counts[(uint32_t)e - e_start], 1);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        int32_t off = 0;
        int32_t na = 0;
        int32_t nt = 0;
        int32_t step = (int32_t)tile_m_step;
        for (uint32_t le = 0; le < e_count; ++le) write_pos[le] = -1;
        auto emit_exp = [&](uint32_t le, int32_t c) {
            out_active_exps[na] = (int32_t)le;
            out_exp_offsets[na] = off;
            write_pos[le] = off;
            if (out_num_tiles) {
                for (int32_t mb = 0; mb < c; mb += step) {
                    out_tile_a[nt] = na;
                    out_tile_m[nt] = mb;
                    ++nt;
                }
            }
            off += c;
            ++na;
        };
        if (out_num_tiles) {
            for (uint32_t le = 0; le < e_count; ++le) if (counts[le] > 128) emit_exp(le, counts[le]);
            for (uint32_t le = 0; le < e_count; ++le) if (counts[le] > 64 && counts[le] <= 128) emit_exp(le, counts[le]);
            for (uint32_t le = 0; le < e_count; ++le) if (counts[le] > 0 && counts[le] <= 64) emit_exp(le, counts[le]);
        } else {
            for (uint32_t le = 0; le < e_count; ++le) if (counts[le] > 0) emit_exp(le, counts[le]);
        }
        out_exp_offsets[na] = off;
        out_num_active[0] = na;
        if (out_num_tiles) out_num_tiles[0] = nt;
    }
    __syncthreads();

    for (uint32_t s = tid; s < slots; s += blockDim.x) {
        int32_t e = topk_ids[s];
        if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
            int32_t pos = atomicAdd(&write_pos[(uint32_t)e - e_start], 1);
            out_sorted_slots[pos] = (int32_t)s;
        }
    }
}

__global__ void k_exl3_moe_rebuild_tiles(const int32_t* __restrict__ num_active,
                                         const int32_t* __restrict__ exp_offsets,
                                         int32_t* __restrict__ out_num_tiles,
                                         int32_t* __restrict__ out_tile_a,
                                         int32_t* __restrict__ out_tile_m,
                                         uint32_t tile_m_step) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    int32_t na = num_active[0];
    int32_t step = (int32_t)tile_m_step;
    int32_t nt = 0;
    for (int32_t a = 0; a < na; ++a) {
        int32_t c = exp_offsets[a + 1] - exp_offsets[a];
        for (int32_t mb = 0; mb < c; mb += step) {
            out_tile_a[nt] = a;
            out_tile_m[nt] = mb;
            ++nt;
        }
    }
    out_num_tiles[0] = nt;
}

template <int BITS, bool ATOMIC_OUT>
__global__ void k_exl3_moe_proj_grouped_mma(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ w_bytes, const uint16_t* __restrict__ w_svh, uint32_t w_stride,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ out_y,
    uint32_t N, uint32_t K, uint32_t split_k) {
    uint32_t n_blk = blockIdx.x;
    uint32_t a_idx = blockIdx.y;
    uint32_t sk_id = blockIdx.z;
    if ((int32_t)a_idx >= num_active[0]) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n) return;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    uint32_t le = (uint32_t)active_exps[a_idx];
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    if (M_e <= 0) return;

    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(w_bytes + (size_t)le * w_stride);
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    __shared__ float smem[16][128];
    __shared__ uint32_t b_smem[8][BITS * 4];
    uint32_t* my_b = b_smem[warp];

    for (int32_t m_base = 0; m_base < M_e; m_base += 16) {
        int32_t chunk_m = min(16, M_e - m_base);
        int32_t sl0 = (gid < (uint32_t)chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)gid] : -1;
        int32_t sl1 = (gid + 8u < (uint32_t)chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)(gid + 8u)] : -1;

        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

        for (uint32_t tk = tk_start; tk < tk_end; ++tk) {
            const uint32_t* tptr = w_ptr + ((size_t)tk * tiles_n + tn) * tile_words;
            if (lane < (uint32_t)BITS) {
                reinterpret_cast<int4*>(my_b)[lane] = reinterpret_cast<const int4*>(tptr)[lane];
            }
            __syncwarp();
            uint32_t b00, b01, b10, b11;
            dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
            dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);
            __syncwarp();

            uint32_t kbase = tk << 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (sl0 >= 0) {
                const __half* xp0 = xh + (size_t)sl0 * K + kbase;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
            }
            if (sl1 >= 0) {
                const __half* xp1 = xh + (size_t)sl1 * K + kbase;
                a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
            }
            mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
        }

        uint32_t n_off = warp * 16u;
        smem[gid][n_off + tid * 2u] = c00;
        smem[gid][n_off + tid * 2u + 1u] = c01;
        smem[gid + 8u][n_off + tid * 2u] = c02;
        smem[gid + 8u][n_off + tid * 2u + 1u] = c03;
        smem[gid][n_off + 8u + tid * 2u] = c10;
        smem[gid][n_off + 8u + tid * 2u + 1u] = c11;
        smem[gid + 8u][n_off + 8u + tid * 2u] = c12;
        smem[gid + 8u][n_off + 8u + tid * 2u + 1u] = c13;
        __syncthreads();

        #pragma unroll
        for (uint32_t r = 0; r < 2u; ++r) {
            uint32_t rm = warp + r * 8u;
            if ((int32_t)rm < chunk_m) {
                int32_t sl = sorted_slots[s_begin + m_base + (int32_t)rm];
                uint32_t idx = lane * 4u;
                float v0 = smem[rm][idx + 0u], v1 = smem[rm][idx + 1u], v2 = smem[rm][idx + 2u], v3 = smem[rm][idx + 3u];
                warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
                uint32_t n0 = n_blk * 128u + idx;
                const uint16_t* ws = w_svh + (size_t)le * N + n0;
                float* oy = out_y + (size_t)sl * N + n0;
                float o0 = v0 * half_bits_to_f32(ws[0]);
                float o1 = v1 * half_bits_to_f32(ws[1]);
                float o2 = v2 * half_bits_to_f32(ws[2]);
                float o3 = v3 * half_bits_to_f32(ws[3]);
                if constexpr (ATOMIC_OUT) {
                    atomicAdd(&oy[0], o0);
                    atomicAdd(&oy[1], o1);
                    atomicAdd(&oy[2], o2);
                    atomicAdd(&oy[3], o3);
                } else {
                    oy[0] = o0; oy[1] = o1; oy[2] = o2; oy[3] = o3;
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void ldmatrix_m8n8_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

template <int BITS>
__device__ __forceinline__ void dq4_mul1_h2_smem_fast(const uint32_t* __restrict__ tptr, int t_offset,
                                                      uint32_t& h01_u32, uint32_t& h23_u32) {
    constexpr int step_hi = (BITS + 1) >> 1;
    if constexpr (BITS <= 8) {
        int b0 = (((t_offset + 257) * BITS) >> 1) - 16;
        int b2 = b0 + BITS + step_hi + 16;
        int i0 = b0 >> 5;
        int i2 = (b2 - 1) >> 5;
        uint32_t s2 = (uint32_t)(((i2 + 1) << 5) - b2);
        uint32_t a = smem_tile_get<BITS>(tptr, i0);
        uint32_t b = smem_tile_get<BITS>(tptr, i2);
        uint32_t bits32 = __funnelshift_r(b, a, s2);
        uint32_t w3 = bits32 & 0xffffu;
        uint32_t w2 = (bits32 >> step_hi) & 0xffffu;
        uint32_t w1 = (bits32 >> BITS) & 0xffffu;
        uint32_t w0 = (bits32 >> (BITS + step_hi)) & 0xffffu;
        half2 h01 = decode_mul1_pair(w0, w1);
        half2 h23 = decode_mul1_pair(w2, w3);
        h01_u32 = *reinterpret_cast<const uint32_t*>(&h01);
        h23_u32 = *reinterpret_cast<const uint32_t*>(&h23);
    } else {
        int b0_a = (((t_offset + 257) * BITS) >> 1) - 16;
        int b2_a = b0_a + step_hi + 16;
        int i0_a = b0_a >> 5;
        int i2_a = (b2_a - 1) >> 5;
        uint32_t s2_a = (uint32_t)(((i2_a + 1) << 5) - b2_a);
        uint32_t aa = smem_tile_get<BITS>(tptr, i0_a);
        uint32_t ba = smem_tile_get<BITS>(tptr, i2_a);
        uint32_t bits32_a = __funnelshift_r(ba, aa, s2_a);
        uint32_t w1 = bits32_a & 0xffffu;
        uint32_t w0 = (bits32_a >> step_hi) & 0xffffu;

        int b0_b = (((t_offset + 259) * BITS) >> 1) - 16;
        int b2_b = b0_b + step_hi + 16;
        int i0_b = b0_b >> 5;
        int i2_b = (b2_b - 1) >> 5;
        uint32_t s2_b = (uint32_t)(((i2_b + 1) << 5) - b2_b);
        uint32_t ab = smem_tile_get<BITS>(tptr, i0_b);
        uint32_t bb = smem_tile_get<BITS>(tptr, i2_b);
        uint32_t bits32_b = __funnelshift_r(bb, ab, s2_b);
        uint32_t w3 = bits32_b & 0xffffu;
        uint32_t w2 = (bits32_b >> step_hi) & 0xffffu;

        half2 h01 = decode_mul1_pair(w0, w1);
        half2 h23 = decode_mul1_pair(w2, w3);
        h01_u32 = *reinterpret_cast<const uint32_t*>(&h01);
        h23_u32 = *reinterpret_cast<const uint32_t*>(&h23);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int BITS, int ACTIVE_M16, int STAGES>
__device__ __forceinline__ void exl3_moe_gate_up_fat64_kloop(
    const __half* __restrict__ xh_ptr,
    const uint32_t* __restrict__ w_ptr,
    uint16_t (&a_smem)[STAGES][2][64][32],
    uint32_t (&b_smem)[STAGES][2][2 * 8 * BITS * 4],
    float (&c)[4][8],
    uint32_t is_up, uint32_t w_local, uint32_t lane, uint32_t local_tid,
    uint32_t lr, uint32_t lc_chunk, uint32_t swiz_chunk, int32_t lsl,
    uint32_t n_blk, uint32_t tiles_n, uint32_t tiles_k, uint32_t K) {
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 8u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 16u * (uint32_t)BITS;

    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

    uint32_t k_sub_b = (local_tid >= n_b_int4_1k) ? 1u : 0u;
    uint32_t b_idx = local_tid - k_sub_b * n_b_int4_1k;
    bool do_b = (local_tid < n_b_int4_2k);

    if (lsl < 0 && lr < (uint32_t)(ACTIVE_M16 * 16)) {
        #pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            *reinterpret_cast<int4*>(&a_smem[st][is_up][lr][swiz_chunk * 8u]) = make_int4(0, 0, 0, 0);
        }
    }
    if (tiles_k == 0u) return;

    auto issue_stage = [&](uint32_t st, uint32_t tk_idx) {
        if (lsl >= 0) {
            cp_async_cg_16(&a_smem[st][is_up][lr][swiz_chunk * 8u],
                           xh_ptr + (size_t)lsl * K + (tk_idx << 4) + lc_chunk * 8u);
        }
        if (do_b) {
            size_t woff = ((size_t)(tk_idx + k_sub_b) * tiles_n + n_blk * 8u) * tile_words;
            cp_async_cg_16(reinterpret_cast<int4*>(b_smem[st][is_up]) + local_tid,
                           reinterpret_cast<const int4*>(w_ptr + woff) + b_idx);
        }
        cp_async_commit();
    };

    if constexpr (STAGES == 3) {
        issue_stage(0u, 0u);
        if (2u < tiles_k) {
            issue_stage(1u, 2u);
        } else {
            cp_async_commit();
        }
        cp_async_wait<1>();
        __syncthreads();
        uint32_t stage = 0u;
        for (uint32_t tk = 0u; tk < tiles_k; tk += 2u) {
            uint32_t st_wr = (stage == 0u) ? 2u : (stage - 1u);
            if (tk + 4u < tiles_k) {
                issue_stage(st_wr, tk + 4u);
            } else {
                cp_async_commit();
            }
            #pragma unroll
            for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
                const uint32_t* tptr = b_smem[stage][is_up] + (k_sub * 8u + w_local) * tile_words;
                uint32_t b00, b01, b10, b11;
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);

                #pragma unroll
                for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                    uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                    uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[stage][is_up][a_row][a_col_chunk * 8u]);
                    mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                }
            }
            cp_async_wait<1>();
            __syncthreads();
            stage = (stage == 2u) ? 0u : (stage + 1u);
        }
        cp_async_wait<0>();
        __syncthreads();
    } else if constexpr (STAGES == 2) {
        issue_stage(0u, 0u);
        if (2u < tiles_k) {
            issue_stage(1u, 2u);
        } else {
            cp_async_commit();
        }
        uint32_t stage = 0u;
        for (uint32_t tk = 0u; tk < tiles_k; tk += 2u, stage ^= 1u) {
            cp_async_wait<1>();
            __syncthreads();
            #pragma unroll
            for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
                const uint32_t* tptr = b_smem[stage][is_up] + (k_sub * 8u + w_local) * tile_words;
                uint32_t b00, b01, b10, b11;
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);

                #pragma unroll
                for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                    uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                    uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[stage][is_up][a_row][a_col_chunk * 8u]);
                    mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                }
            }
            __syncthreads();
            if (tk + 4u < tiles_k) {
                issue_stage(stage, tk + 4u);
            } else {
                cp_async_commit();
            }
        }
        cp_async_wait<0>();
        __syncthreads();
    } else {
        for (uint32_t tk = 0u; tk < tiles_k; tk += 2u) {
            issue_stage(0u, tk);
            cp_async_wait<0>();
            __syncthreads();
            #pragma unroll
            for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
                const uint32_t* tptr = b_smem[0][is_up] + (k_sub * 8u + w_local) * tile_words;
                uint32_t b00, b01, b10, b11;
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);

                #pragma unroll
                for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                    uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                    uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[0][is_up][a_row][a_col_chunk * 8u]);
                    mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                }
            }
            __syncthreads();
        }
    }
}
#else
template <int BITS, int ACTIVE_M16>
__device__ __forceinline__ void exl3_moe_gate_up_fat64_kloop(
    const __half* __restrict__ xh_ptr,
    const uint32_t* __restrict__ w_ptr,
    uint16_t (&a_smem)[2][64][32],
    uint32_t (&b_smem)[2][2 * 8 * BITS * 4],
    float (&c)[4][8],
    uint32_t is_up, uint32_t w_local, uint32_t lane, uint32_t local_tid,
    uint32_t lr, uint32_t lc_chunk, uint32_t swiz_chunk, int32_t lsl,
    uint32_t n_blk, uint32_t tiles_n, uint32_t tiles_k, uint32_t K) {
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 8u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 16u * (uint32_t)BITS;

    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

    uint32_t k_sub_b = (local_tid >= n_b_int4_1k) ? 1u : 0u;
    uint32_t b_idx = local_tid - k_sub_b * n_b_int4_1k;
    bool do_b = (local_tid < n_b_int4_2k);

    if (lsl < 0 && lr < (uint32_t)(ACTIVE_M16 * 16)) {
        *reinterpret_cast<int4*>(&a_smem[is_up][lr][swiz_chunk * 8u]) = make_int4(0, 0, 0, 0);
    }

    int4 next_a = make_int4(0, 0, 0, 0);
    int4 next_b{};
    if (tiles_k > 0u) {
        if (lsl >= 0) {
            next_a = *reinterpret_cast<const int4*>(xh_ptr + (size_t)lsl * K + lc_chunk * 8u);
        }
        if (do_b) {
            next_b = reinterpret_cast<const int4*>(
                w_ptr + ((size_t)k_sub_b * tiles_n + n_blk * 8u) * tile_words)[b_idx];
        }
    }

    for (uint32_t tk = 0; tk < tiles_k; tk += 2u) {
        if (lsl >= 0) {
            *reinterpret_cast<int4*>(&a_smem[is_up][lr][swiz_chunk * 8u]) = next_a;
        }
        if (do_b) {
            reinterpret_cast<int4*>(b_smem[is_up])[local_tid] = next_b;
        }
        __syncthreads();
        if (tk + 2u < tiles_k) {
            uint32_t kbase_n = (tk + 2u) << 4;
            if (lsl >= 0) {
                next_a = *reinterpret_cast<const int4*>(xh_ptr + (size_t)lsl * K + kbase_n + lc_chunk * 8u);
            }
            if (do_b) {
                size_t woff = ((size_t)(tk + 2u + k_sub_b) * tiles_n + n_blk * 8u) * tile_words;
                next_b = reinterpret_cast<const int4*>(w_ptr + woff)[b_idx];
            }
        }
        #pragma unroll
        for (uint32_t k_sub = 0; k_sub < 2u; ++k_sub) {
            const uint32_t* tptr = b_smem[is_up] + (k_sub * 8u + w_local) * tile_words;
            uint32_t b00, b01, b10, b11;
            dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
            dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);

            #pragma unroll
            for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                uint32_t a0, a1, a2, a3;
                ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[is_up][a_row][a_col_chunk * 8u]);
                mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
            }
        }
        __syncthreads();
    }
}
#endif

template <int BITS, bool FUSE_DOWN_PRE>
__global__ __launch_bounds__(512, 2) void k_exl3_moe_gate_up_swiglu_fat64(
    const __half* __restrict__ xh_g,
    const __half* __restrict__ xh_u,
    const uint8_t* __restrict__ g_bytes, const uint16_t* __restrict__ g_svh, uint32_t g_stride,
    const uint8_t* __restrict__ u_bytes, const uint16_t* __restrict__ u_svh, uint32_t u_stride,
    const uint16_t* __restrict__ d_suh,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ out_act,
    uint32_t N, uint32_t K, float clamp,
    const uint8_t* __restrict__ g_bytes_odd = nullptr, const uint16_t* __restrict__ g_svh_odd = nullptr, uint32_t g_stride_odd = 0u,
    const uint8_t* __restrict__ u_bytes_odd = nullptr, const uint16_t* __restrict__ u_svh_odd = nullptr, uint32_t u_stride_odd = 0u,
    const uint16_t* __restrict__ d_suh_odd = nullptr, uint32_t odd_N = 0u) {
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    int32_t le = active_exps[a_idx];
    bool is_odd = (odd_N > 0u && ((le & 1) != 0));
    uint32_t e_N = is_odd ? odd_N : N;
    uint32_t out_N = (odd_N > 0u) ? max(N, odd_N) : N;
    uint32_t e_idx = (odd_N > 0u) ? ((uint32_t)le >> 1) : (uint32_t)le;

    uint32_t tiles_n = e_N >> 4;
    uint32_t tiles_k = K >> 4;
    if (n_blk * 8u >= tiles_n) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    int32_t chunk_m = min(64, M_e - m_base);
    if (chunk_m <= 0) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t is_up = warp >> 3;
    uint32_t w_local = warp & 7u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t local_tid = threadIdx.x & 255u;

    const __half* xh_ptr = is_up ? xh_u : xh_g;
    const uint8_t* gb_use = is_odd ? g_bytes_odd : g_bytes;
    const uint8_t* ub_use = is_odd ? u_bytes_odd : u_bytes;
    uint32_t gs_use = is_odd ? g_stride_odd : g_stride;
    uint32_t us_use = is_odd ? u_stride_odd : u_stride;
    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(
        is_up ? (ub_use + (size_t)e_idx * us_use) : (gb_use + (size_t)e_idx * gs_use));

    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;

    __shared__ int32_t sl_smem[64];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kFatStages = (BITS <= 8) ? 3 : ((BITS <= 12) ? 2 : 1);
    __shared__ union {
        struct {
            alignas(16) uint16_t a_smem[kFatStages][2][64][32];
            alignas(16) uint32_t b_smem[kFatStages][2][2 * 8 * BITS * 4];
        } main;
        alignas(16) float epi[2][16][128];
    } smem_u;
#else
    __shared__ union {
        struct {
            alignas(16) uint16_t a_smem[2][64][32];
            alignas(16) uint32_t b_smem[2][2 * 8 * BITS * 4];
        } main;
        alignas(16) float epi[2][16][128];
    } smem_u;
#endif

    if (threadIdx.x < 64u) {
        sl_smem[threadIdx.x] = ((int32_t)threadIdx.x < chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)threadIdx.x] : -1;
    }
    __syncthreads();

    float c[4][8];
    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    uint32_t lr = local_tid >> 2;
    uint32_t lc_chunk = local_tid & 3u;
    uint32_t swiz_chunk = lc_chunk ^ ((lr >> 1) & 3u);
    int32_t pos_base = s_begin + m_base;
    int32_t lsl = ((int32_t)lr < chunk_m) ? (pos_base + (int32_t)lr) : -1;

    int active_m16 = (chunk_m + 15) >> 4;
    if (active_m16 == 1) {
        exl3_moe_gate_up_fat64_kloop<BITS, 1>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                              is_up, w_local, lane, local_tid, lr, lc_chunk, swiz_chunk, lsl,
                                              n_blk, tiles_n, tiles_k, K);
    } else if (active_m16 == 2) {
        exl3_moe_gate_up_fat64_kloop<BITS, 2>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                              is_up, w_local, lane, local_tid, lr, lc_chunk, swiz_chunk, lsl,
                                              n_blk, tiles_n, tiles_k, K);
    } else if (active_m16 == 3) {
        exl3_moe_gate_up_fat64_kloop<BITS, 3>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                              is_up, w_local, lane, local_tid, lr, lc_chunk, swiz_chunk, lsl,
                                              n_blk, tiles_n, tiles_k, K);
    } else {
        exl3_moe_gate_up_fat64_kloop<BITS, 4>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                              is_up, w_local, lane, local_tid, lr, lc_chunk, swiz_chunk, lsl,
                                              n_blk, tiles_n, tiles_k, K);
    }

    uint32_t n_off = w_local * 16u;
    uint32_t idx = lane * 4u;
    uint32_t n0 = n_blk * 128u + idx;
    const uint16_t* gsv_use = is_odd ? g_svh_odd : g_svh;
    const uint16_t* usv_use = is_odd ? u_svh_odd : u_svh;
    uint64_t gbits = *reinterpret_cast<const uint64_t*>(gsv_use + (size_t)e_idx * e_N + n0);
    uint64_t ubits = *reinterpret_cast<const uint64_t*>(usv_use + (size_t)e_idx * e_N + n0);
    float2 gf0 = __half22float2(*reinterpret_cast<const half2*>(&gbits));
    float2 gf1 = __half22float2(*(reinterpret_cast<const half2*>(&gbits) + 1));
    float2 uf0 = __half22float2(*reinterpret_cast<const half2*>(&ubits));
    float2 uf1 = __half22float2(*(reinterpret_cast<const half2*>(&ubits) + 1));
    float gs0 = gf0.x, gs1 = gf0.y, gs2 = gf1.x, gs3 = gf1.y;
    float us0 = uf0.x, us1 = uf0.y, us2 = uf1.x, us3 = uf1.y;
    float dsu0 = 0.0f, dsu1 = 0.0f, dsu2 = 0.0f, dsu3 = 0.0f;
    if constexpr (FUSE_DOWN_PRE) {
        const uint16_t* dsu_use = is_odd ? d_suh_odd : d_suh;
        float4 dsv = load_h4_as_f4(dsu_use + (size_t)e_idx * e_N + n0);
        dsu0 = dsv.x; dsu1 = dsv.y; dsu2 = dsv.z; dsu3 = dsv.w;
    }

    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        int32_t sub_m = min(16, chunk_m - mb * 16);
        if (sub_m > 0) {
            *reinterpret_cast<float2*>(&smem_u.epi[is_up][gid][n_off + tid * 2u]) = make_float2(c[mb][0], c[mb][1]);
            *reinterpret_cast<float2*>(&smem_u.epi[is_up][gid + 8u][n_off + tid * 2u]) = make_float2(c[mb][2], c[mb][3]);
            *reinterpret_cast<float2*>(&smem_u.epi[is_up][gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][4], c[mb][5]);
            *reinterpret_cast<float2*>(&smem_u.epi[is_up][gid + 8u][n_off + 8u + tid * 2u]) = make_float2(c[mb][6], c[mb][7]);
            __syncthreads();
            if ((int32_t)warp < sub_m) {
                float4 gv = *reinterpret_cast<const float4*>(&smem_u.epi[0][warp][idx]);
                warp_fwht128_f4(gv.x, gv.y, gv.z, gv.w, (int)lane);
                float g0 = gv.x * gs0, g1 = gv.y * gs1, g2 = gv.z * gs2, g3 = gv.w * gs3;
                float4 u = *reinterpret_cast<const float4*>(&smem_u.epi[1][warp][idx]);
                warp_fwht128_f4(u.x, u.y, u.z, u.w, (int)lane);
                u.x *= us0; u.y *= us1; u.z *= us2; u.w *= us3;
                if (clamp > 0.0f) {
                    g0 = fminf(g0, clamp); g1 = fminf(g1, clamp); g2 = fminf(g2, clamp); g3 = fminf(g3, clamp);
                    u.x = fminf(fmaxf(u.x, -clamp), clamp); u.y = fminf(fmaxf(u.y, -clamp), clamp);
                    u.z = fminf(fmaxf(u.z, -clamp), clamp); u.w = fminf(fmaxf(u.w, -clamp), clamp);
                }
                float4 out_v;
                out_v.x = (g0 / (1.0f + expf(-g0))) * u.x;
                out_v.y = (g1 / (1.0f + expf(-g1))) * u.y;
                out_v.z = (g2 / (1.0f + expf(-g2))) * u.z;
                out_v.w = (g3 / (1.0f + expf(-g3))) * u.w;
                if constexpr (FUSE_DOWN_PRE) {
                    int32_t out_row = pos_base + mb * 16 + (int32_t)warp;
                    float v0 = out_v.x * dsu0;
                    float v1 = out_v.y * dsu1;
                    float v2 = out_v.z * dsu2;
                    float v3 = out_v.w * dsu3;
                    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
                    store_f4_as_h4(reinterpret_cast<__half*>(out_act) + (size_t)out_row * out_N + n0, v0, v1, v2, v3);
                } else {
                    int32_t sl = sl_smem[mb * 16 + (int32_t)warp];
                    *reinterpret_cast<float4*>(out_act + (size_t)sl * out_N + n0) = out_v;
                }
            }
            if (mb < 3 && (mb + 1) * 16 < chunk_m) {
                __syncthreads();
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t cvt_f16x4_to_e4m3x4_shfl(uint32_t h01, uint32_t h23, uint32_t lane) {
    uint16_t e01, e23;
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e01) : "r"(h01));
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e23) : "r"(h23));
    uint32_t p = (uint32_t)e01 | ((uint32_t)e23 << 16);
    uint32_t tid = lane & 3u;
    uint32_t base = lane & ~3u;
    uint32_t src_lo = base + ((tid & 1u) << 1);
    uint32_t p_lo = __shfl_sync(0xffffffffu, p, src_lo);
    uint32_t p_hi = __shfl_sync(0xffffffffu, p, src_lo + 1u);
    return (tid & 2u) ? __byte_perm(p_lo, p_hi, 0x7632u) : __byte_perm(p_lo, p_hi, 0x5410u);
}

template <int BITS, int M_TILE, int ACTIVE_M16>
__device__ __forceinline__ void exl3_moe_gate_up_fat_fp8_kloop(
    const uint8_t* __restrict__ xh_ptr,
    const uint32_t* __restrict__ w_ptr,
    uint8_t (&a_smem)[3][2][M_TILE][32],
    uint32_t (&b_smem)[3][2][2 * 8 * BITS * 4],
    float (&c)[M_TILE / 16][8],
    uint32_t is_up, uint32_t w_local, uint32_t lane, uint32_t local_tid,
    uint32_t lr, uint32_t lc_half, uint32_t swiz_half, bool do_a, int32_t lsl,
    uint32_t n_blk, uint32_t tiles_n, uint32_t tiles_k, uint32_t K) {
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 8u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 16u * (uint32_t)BITS;
    uint32_t k_sub_b = (local_tid >= n_b_int4_1k) ? 1u : 0u;
    uint32_t b_idx = local_tid - k_sub_b * n_b_int4_1k;
    bool do_b = (local_tid < n_b_int4_2k);

    if (do_a && lsl < 0 && lr < (uint32_t)(ACTIVE_M16 * 16)) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            *reinterpret_cast<int4*>(&a_smem[s][is_up][lr][swiz_half * 16u]) = make_int4(0, 0, 0, 0);
        }
    }

    auto issue_stage = [&](uint32_t tk_i, int st) {
        uint32_t kbase = tk_i << 4;
        if (lsl >= 0) {
            cp_async_cg_16(&a_smem[st][is_up][lr][swiz_half * 16u],
                           xh_ptr + (size_t)lsl * K + kbase + lc_half * 16u);
        }
        if (do_b) {
            size_t woff = ((size_t)(tk_i + k_sub_b) * tiles_n + n_blk * 8u) * tile_words;
            cp_async_cg_16(&reinterpret_cast<int4*>(b_smem[st][is_up])[k_sub_b * n_b_int4_1k + b_idx],
                           &reinterpret_cast<const int4*>(w_ptr + woff)[b_idx]);
        }
        cp_async_commit();
    };

    uint32_t n_iters = tiles_k >> 1;
    uint32_t pref = min(n_iters, 2u);
    for (uint32_t p = 0u; p < pref; ++p) issue_stage(p << 1, (int)p);

    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

    for (uint32_t it = 0u; it < n_iters; ++it) {
        int cur = (int)(it % 3u);
        if (it + 2u < n_iters) {
            issue_stage((it + 2u) << 1, (int)((it + 2u) % 3u));
            cp_async_wait<2>();
        } else if (it + 1u < n_iters) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t* my_b0 = b_smem[cur][is_up] + (size_t)w_local * tile_words;
        const uint32_t* my_b1 = b_smem[cur][is_up] + ((size_t)8u + w_local) * tile_words;
        uint32_t h00, h01, h10, h11, g00, g01, g10, g11;
        dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off0, h00, h01);
        dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off1, h10, h11);
        dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off0, g00, g01);
        dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off1, g10, g11);

        uint32_t b0_lo = cvt_f16x4_to_e4m3x4_shfl(h00, h01, lane);
        uint32_t b0_hi = cvt_f16x4_to_e4m3x4_shfl(g00, g01, lane);
        uint32_t b1_lo = cvt_f16x4_to_e4m3x4_shfl(h10, h11, lane);
        uint32_t b1_hi = cvt_f16x4_to_e4m3x4_shfl(g10, g11, lane);

        uint32_t a_row_lane = lane & 15u;
        uint32_t a_col_blk = (lane >> 4) ^ ((a_row_lane >> 1) & 1u);
        #pragma unroll
        for (int mb = 0; mb < ACTIVE_M16; ++mb) {
            uint32_t a0, a1, a2, a3;
            prefill_dense_ldmatrix_x4(a0, a1, a2, a3,
                                      &a_smem[cur][is_up][mb * 16 + a_row_lane][a_col_blk * 16u]);
            mma_m16n8k32_e4m3_f32(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k32_e4m3_f32(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b1_lo, b1_hi);
        }
        __syncthreads();
    }
}
#endif

template <int BITS, bool FUSE_DOWN_PRE, int M_TILE, int MIN_BLOCKS, bool OUT_FP8 = false>
__global__ __launch_bounds__(512, MIN_BLOCKS) void k_exl3_moe_gate_up_swiglu_fat_fp8(
    const uint8_t* __restrict__ xh_g,
    const uint8_t* __restrict__ xh_u,
    const float* __restrict__ scale_x,
    const uint8_t* __restrict__ g_bytes, const uint16_t* __restrict__ g_svh, uint32_t g_stride,
    const uint8_t* __restrict__ u_bytes, const uint16_t* __restrict__ u_svh, uint32_t u_stride,
    const uint16_t* __restrict__ d_suh,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ out_act,
    uint32_t top_k, uint32_t N, uint32_t K, float clamp,
    const uint8_t* __restrict__ g_bytes_odd = nullptr, const uint16_t* __restrict__ g_svh_odd = nullptr, uint32_t g_stride_odd = 0u,
    const uint8_t* __restrict__ u_bytes_odd = nullptr, const uint16_t* __restrict__ u_svh_odd = nullptr, uint32_t u_stride_odd = 0u,
    const uint16_t* __restrict__ d_suh_odd = nullptr, uint32_t odd_N = 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int M16 = M_TILE / 16;
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    int32_t le = active_exps[a_idx];
    bool is_odd = (odd_N > 0u && ((le & 1) != 0));
    uint32_t e_N = is_odd ? odd_N : N;
    uint32_t out_N = (odd_N > 0u) ? max(N, odd_N) : N;
    uint32_t e_idx = (odd_N > 0u) ? ((uint32_t)le >> 1) : (uint32_t)le;

    uint32_t tiles_n = e_N >> 4;
    uint32_t tiles_k = K >> 4;
    if (n_blk * 8u >= tiles_n) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    int32_t chunk_m = min(M_TILE, M_e - m_base);
    if (chunk_m <= 0) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t is_up = warp >> 3;
    uint32_t w_local = warp & 7u;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t local_tid = threadIdx.x & 255u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;

    const uint8_t* xh_ptr = is_up ? xh_u : xh_g;
    const uint8_t* gb_use = is_odd ? g_bytes_odd : g_bytes;
    const uint8_t* ub_use = is_odd ? u_bytes_odd : u_bytes;
    uint32_t gs_use = is_odd ? g_stride_odd : g_stride;
    uint32_t us_use = is_odd ? u_stride_odd : u_stride;
    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(
        is_up ? (ub_use + (size_t)e_idx * us_use) : (gb_use + (size_t)e_idx * gs_use));

    __shared__ int32_t sl_smem[M_TILE];
    __shared__ union {
        struct {
            alignas(16) uint8_t a_smem[3][2][M_TILE][32];
            alignas(16) uint32_t b_smem[3][2][2 * 8 * BITS * 4];
        } main;
        alignas(16) float epi[2][16][128];
    } smem_u;

    if (threadIdx.x < (uint32_t)M_TILE) {
        sl_smem[threadIdx.x] = ((int32_t)threadIdx.x < chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)threadIdx.x] : -1;
    }
    __syncthreads();

    float c[M16][8];
    #pragma unroll
    for (int mb = 0; mb < M16; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    uint32_t lr = local_tid >> 1;
    uint32_t lc_half = local_tid & 1u;
    uint32_t swiz_half = lc_half ^ ((lr >> 1) & 1u);
    bool do_a = (lr < (uint32_t)M_TILE);
    int32_t pos_base = s_begin + m_base;
    int32_t lsl = (do_a && (int32_t)lr < chunk_m) ? (pos_base + (int32_t)lr) : -1;
    int active_m16 = (chunk_m + 15) >> 4;
    if constexpr (M_TILE == 64) {
        if (active_m16 == 1) {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, 64, 1>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                        is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                        n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 2) {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, 64, 2>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                        is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                        n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 3) {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, 64, 3>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                        is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                        n_blk, tiles_n, tiles_k, K);
        } else {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, 64, 4>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                        is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                        n_blk, tiles_n, tiles_k, K);
        }
    } else {
        if (active_m16 <= 2) {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, M_TILE, 2>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                            is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                            n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 3) {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, M_TILE, 3>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                            is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                            n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 4) {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, M_TILE, 4>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                            is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                            n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 5) {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, M_TILE, 5>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                            is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                            n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 6) {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, M_TILE, 6>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                            is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                            n_blk, tiles_n, tiles_k, K);
        } else {
            exl3_moe_gate_up_fat_fp8_kloop<BITS, M_TILE, 8>(xh_ptr, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                            is_up, w_local, lane, local_tid, lr, lc_half, swiz_half, do_a, lsl,
                                                            n_blk, tiles_n, tiles_k, K);
        }
    }

    uint32_t n_off = w_local * 16u;
    uint32_t idx = lane * 4u;
    uint32_t n0 = n_blk * 128u + idx;
    const uint16_t* gsv_use = is_odd ? g_svh_odd : g_svh;
    const uint16_t* usv_use = is_odd ? u_svh_odd : u_svh;
    uint64_t gbits = *reinterpret_cast<const uint64_t*>(gsv_use + (size_t)e_idx * e_N + n0);
    uint64_t ubits = *reinterpret_cast<const uint64_t*>(usv_use + (size_t)e_idx * e_N + n0);
    float2 gf0 = __half22float2(*reinterpret_cast<const half2*>(&gbits));
    float2 gf1 = __half22float2(*(reinterpret_cast<const half2*>(&gbits) + 1));
    float2 uf0 = __half22float2(*reinterpret_cast<const half2*>(&ubits));
    float2 uf1 = __half22float2(*(reinterpret_cast<const half2*>(&ubits) + 1));
    float gs0 = gf0.x, gs1 = gf0.y, gs2 = gf1.x, gs3 = gf1.y;
    float us0 = uf0.x, us1 = uf0.y, us2 = uf1.x, us3 = uf1.y;
    float dsu0 = 0.0f, dsu1 = 0.0f, dsu2 = 0.0f, dsu3 = 0.0f;
    if constexpr (FUSE_DOWN_PRE) {
        const uint16_t* dsu_use = is_odd ? d_suh_odd : d_suh;
        float4 dsv = load_h4_as_f4(dsu_use + (size_t)e_idx * e_N + n0);
        dsu0 = dsv.x; dsu1 = dsv.y; dsu2 = dsv.z; dsu3 = dsv.w;
    }

    #pragma unroll
    for (int mb = 0; mb < M16; ++mb) {
        int32_t sub_m = min(16, chunk_m - mb * 16);
        if (sub_m > 0) {
            *reinterpret_cast<float2*>(&smem_u.epi[is_up][gid][n_off + tid * 2u]) = make_float2(c[mb][0], c[mb][1]);
            *reinterpret_cast<float2*>(&smem_u.epi[is_up][gid + 8u][n_off + tid * 2u]) = make_float2(c[mb][2], c[mb][3]);
            *reinterpret_cast<float2*>(&smem_u.epi[is_up][gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][4], c[mb][5]);
            *reinterpret_cast<float2*>(&smem_u.epi[is_up][gid + 8u][n_off + 8u + tid * 2u]) = make_float2(c[mb][6], c[mb][7]);
            __syncthreads();
            if ((int32_t)warp < sub_m) {
                int32_t sl = sl_smem[mb * 16 + (int32_t)warp];
                float sx = scale_x[(uint32_t)sl / top_k];
                float4 gv = *reinterpret_cast<const float4*>(&smem_u.epi[0][warp][idx]);
                warp_fwht128_f4(gv.x, gv.y, gv.z, gv.w, (int)lane);
                float g0 = gv.x * (gs0 * sx), g1 = gv.y * (gs1 * sx), g2 = gv.z * (gs2 * sx), g3 = gv.w * (gs3 * sx);
                float4 u = *reinterpret_cast<const float4*>(&smem_u.epi[1][warp][idx]);
                warp_fwht128_f4(u.x, u.y, u.z, u.w, (int)lane);
                u.x *= (us0 * sx); u.y *= (us1 * sx); u.z *= (us2 * sx); u.w *= (us3 * sx);
                if (clamp > 0.0f) {
                    g0 = fminf(g0, clamp); g1 = fminf(g1, clamp); g2 = fminf(g2, clamp); g3 = fminf(g3, clamp);
                    u.x = fminf(fmaxf(u.x, -clamp), clamp); u.y = fminf(fmaxf(u.y, -clamp), clamp);
                    u.z = fminf(fmaxf(u.z, -clamp), clamp); u.w = fminf(fmaxf(u.w, -clamp), clamp);
                }
                float4 out_v;
                out_v.x = (g0 / (1.0f + expf(-g0))) * u.x;
                out_v.y = (g1 / (1.0f + expf(-g1))) * u.y;
                out_v.z = (g2 / (1.0f + expf(-g2))) * u.z;
                out_v.w = (g3 / (1.0f + expf(-g3))) * u.w;
                if constexpr (FUSE_DOWN_PRE) {
                    int32_t out_row = pos_base + mb * 16 + (int32_t)warp;
                    float v0 = out_v.x * dsu0;
                    float v1 = out_v.y * dsu1;
                    float v2 = out_v.z * dsu2;
                    float v3 = out_v.w * dsu3;
                    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
                    if constexpr (OUT_FP8) {
                        constexpr float kDownActFp8Scale = 0.25f;
                        __half2 p01 = __floats2half2_rn(v0 * kDownActFp8Scale, v1 * kDownActFp8Scale);
                        __half2 p23 = __floats2half2_rn(v2 * kDownActFp8Scale, v3 * kDownActFp8Scale);
                        uint32_t h01, h23;
                        memcpy(&h01, &p01, 4);
                        memcpy(&h23, &p23, 4);
                        uint16_t e01, e23;
                        asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e01) : "r"(h01));
                        asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e23) : "r"(h23));
                        uint32_t packed = (uint32_t)e01 | ((uint32_t)e23 << 16);
                        *reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(out_act) + (size_t)out_row * out_N + n0) = packed;
                    } else {
                        store_f4_as_h4(reinterpret_cast<__half*>(out_act) + (size_t)out_row * out_N + n0, v0, v1, v2, v3);
                    }
                } else {
                    *reinterpret_cast<float4*>(out_act + (size_t)sl * out_N + n0) = out_v;
                }
            }
            if (mb + 1 < M16 && (mb + 1) * 16 < chunk_m) {
                __syncthreads();
            }
        }
    }
#else
    (void)xh_g; (void)xh_u; (void)scale_x; (void)g_bytes; (void)g_svh; (void)g_stride;
    (void)u_bytes; (void)u_svh; (void)u_stride; (void)d_suh; (void)num_tiles; (void)tile_a;
    (void)tile_m; (void)active_exps; (void)exp_offsets; (void)sorted_slots; (void)out_act;
    (void)top_k; (void)N; (void)K; (void)clamp; (void)g_bytes_odd; (void)g_svh_odd;
    (void)g_stride_odd; (void)u_bytes_odd; (void)u_svh_odd; (void)u_stride_odd; (void)d_suh_odd; (void)odd_N;
#endif
}

template <int BITS>
__global__ void k_exl3_moe_proj_fat64(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ w_bytes, const uint16_t* __restrict__ w_svh, uint32_t w_stride,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ out_y,
    uint32_t N, uint32_t K) {
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    int32_t le = active_exps[a_idx];
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    int32_t chunk_m = min(64, M_e - m_base);
    if (chunk_m <= 0) return;

    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(w_bytes + (size_t)le * w_stride);
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    __shared__ float smem[16][128];
    __shared__ __half a_smem[64][20];
    __shared__ int32_t sl_smem[64];
    __shared__ uint32_t b_smem[8 * BITS * 4];

    if (threadIdx.x < 64u) {
        sl_smem[threadIdx.x] = ((int32_t)threadIdx.x < chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)threadIdx.x] : -1;
    }
    __syncthreads();

    float c[4][8];
    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    uint32_t lr = threadIdx.x >> 2;
    uint32_t lc = (threadIdx.x & 3u) << 2;
    int32_t lsl = sl_smem[lr];
    constexpr uint32_t n_b_int4 = 8u * (uint32_t)BITS;

    uint64_t next_a = 0ull;
    int4 next_b{};
    if (tiles_k > 0u) {
        if (lsl >= 0) next_a = *reinterpret_cast<const uint64_t*>(xh + (size_t)lsl * K + lc);
        if (threadIdx.x < n_b_int4) {
            const int4* b_src = reinterpret_cast<const int4*>(w_ptr + (size_t)(n_blk * 8u) * tile_words);
            next_b = b_src[threadIdx.x];
        }
    }

    for (uint32_t tk = 0; tk < tiles_k; ++tk) {
        *reinterpret_cast<uint64_t*>(&a_smem[lr][lc]) = next_a;
        if (threadIdx.x < n_b_int4) {
            reinterpret_cast<int4*>(b_smem)[threadIdx.x] = next_b;
        }
        __syncthreads();
        if (tk + 1u < tiles_k) {
            uint32_t kbase_n = (tk + 1u) << 4;
            if (lsl >= 0) next_a = *reinterpret_cast<const uint64_t*>(xh + (size_t)lsl * K + kbase_n + lc);
            if (threadIdx.x < n_b_int4) {
                const int4* b_src = reinterpret_cast<const int4*>(w_ptr + ((size_t)(tk + 1u) * tiles_n + n_blk * 8u) * tile_words);
                next_b = b_src[threadIdx.x];
            }
        }
        const uint32_t* tptr = b_smem + warp * tile_words;
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem<BITS>(tptr, t_off0, b00, b01);
        dq4_mul1_h2_smem<BITS>(tptr, t_off1, b10, b11);

        #pragma unroll
        for (int mb = 0; mb < 4; ++mb) {
            if (mb * 16 >= chunk_m) break;
            uint32_t r0 = (uint32_t)(mb * 16) + gid;
            uint32_t r1 = r0 + 8u;
            uint32_t a0 = *reinterpret_cast<const uint32_t*>(&a_smem[r0][tid * 2u]);
            uint32_t a2 = *reinterpret_cast<const uint32_t*>(&a_smem[r0][tid * 2u + 8u]);
            uint32_t a1 = *reinterpret_cast<const uint32_t*>(&a_smem[r1][tid * 2u]);
            uint32_t a3 = *reinterpret_cast<const uint32_t*>(&a_smem[r1][tid * 2u + 8u]);
            mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
        }
        __syncthreads();
    }

    uint32_t n_off = warp * 16u;
    for (int mb = 0; mb < 4; ++mb) {
        int32_t sub_m = min(16, chunk_m - mb * 16);
        if (sub_m <= 0) break;
        smem[gid][n_off + tid * 2u] = c[mb][0];
        smem[gid][n_off + tid * 2u + 1u] = c[mb][1];
        smem[gid + 8u][n_off + tid * 2u] = c[mb][2];
        smem[gid + 8u][n_off + tid * 2u + 1u] = c[mb][3];
        smem[gid][n_off + 8u + tid * 2u] = c[mb][4];
        smem[gid][n_off + 8u + tid * 2u + 1u] = c[mb][5];
        smem[gid + 8u][n_off + 8u + tid * 2u] = c[mb][6];
        smem[gid + 8u][n_off + 8u + tid * 2u + 1u] = c[mb][7];
        __syncthreads();
        #pragma unroll
        for (uint32_t r = 0; r < 2u; ++r) {
            uint32_t rm = warp + r * 8u;
            if ((int32_t)rm < sub_m) {
                int32_t sl = sl_smem[mb * 16 + (int32_t)rm];
                uint32_t idx = lane * 4u;
                float v0 = smem[rm][idx + 0u], v1 = smem[rm][idx + 1u], v2 = smem[rm][idx + 2u], v3 = smem[rm][idx + 3u];
                warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
                uint32_t n0 = n_blk * 128u + idx;
                const uint16_t* ws = w_svh + (size_t)le * N + n0;
                float* oy = out_y + (size_t)sl * N + n0;
                oy[0] = v0 * half_bits_to_f32(ws[0]);
                oy[1] = v1 * half_bits_to_f32(ws[1]);
                oy[2] = v2 * half_bits_to_f32(ws[2]);
                oy[3] = v3 * half_bits_to_f32(ws[3]);
            }
        }
        __syncthreads();
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int BITS, int ACTIVE_M16, int STAGES>
__device__ __forceinline__ void exl3_moe_down_fat64_kloop(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ d_ptr,
    uint16_t (&a_smem)[STAGES][64][32],
    uint32_t (&b_smem)[STAGES][2 * 16 * BITS * 4],
    float (&c)[4][8],
    uint32_t warp, uint32_t lane, bool valid_warp,
    bool do_a, uint32_t lr, uint32_t lc_chunk, uint32_t swiz_chunk, int32_t lsl,
    uint32_t tn_base, uint32_t tiles_n, uint32_t tiles_k, uint32_t valid_b_int4_1k, uint32_t K) {
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 16u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 32u * (uint32_t)BITS;

    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

    if (do_a && lsl < 0 && lr < (uint32_t)(ACTIVE_M16 * 16)) {
        #pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            *reinterpret_cast<int4*>(&a_smem[st][lr][swiz_chunk * 8u]) = make_int4(0, 0, 0, 0);
        }
    }
    if (tiles_k == 0u) return;

    uint32_t b_tid = (BITS <= 8) ? (threadIdx.x - 256u) : threadIdx.x;
    uint32_t k_sub_b = (b_tid >= n_b_int4_1k) ? 1u : 0u;
    uint32_t b_idx = b_tid - k_sub_b * n_b_int4_1k;
    bool do_b = ((BITS <= 8) ? (!do_a) : true) && (b_tid < n_b_int4_2k) && (b_idx < valid_b_int4_1k);

    auto issue_stage = [&](uint32_t st, uint32_t tk_idx) {
        if (lsl >= 0) {
            cp_async_cg_16(&a_smem[st][lr][swiz_chunk * 8u],
                           xh + (size_t)lsl * K + (tk_idx << 4) + lc_chunk * 8u);
        }
        if (do_b) {
            size_t woff = ((size_t)(tk_idx + k_sub_b) * tiles_n + tn_base) * tile_words;
            cp_async_cg_16(reinterpret_cast<int4*>(b_smem[st]) + b_tid,
                           reinterpret_cast<const int4*>(d_ptr + woff) + b_idx);
        }
        cp_async_commit();
    };

    issue_stage(0u, 0u);
    if (2u < tiles_k) {
        issue_stage(1u, 2u);
    } else {
        cp_async_commit();
    }

    if constexpr (STAGES == 3) {
        cp_async_wait<1>();
        __syncthreads();
        uint32_t stage = 0u;
        for (uint32_t tk = 0u; tk < tiles_k; tk += 2u) {
            uint32_t st_wr = (stage == 0u) ? 2u : (stage - 1u);
            if (tk + 4u < tiles_k) {
                issue_stage(st_wr, tk + 4u);
            } else {
                cp_async_commit();
            }
            if (valid_warp) {
                #pragma unroll
                for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
                    const uint32_t* tptr = b_smem[stage] + (k_sub * 16u + warp) * tile_words;
                    uint32_t b00, b01, b10, b11;
                    dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
                    dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);

                    #pragma unroll
                    for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                        uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                        uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[stage][a_row][a_col_chunk * 8u]);
                        mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
            cp_async_wait<1>();
            __syncthreads();
            stage = (stage == 2u) ? 0u : (stage + 1u);
        }
        cp_async_wait<0>();
        __syncthreads();
    } else {
        uint32_t stage = 0u;
        for (uint32_t tk = 0u; tk < tiles_k; tk += 2u, stage ^= 1u) {
            cp_async_wait<1>();
            __syncthreads();
            if (valid_warp) {
                #pragma unroll
                for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
                    const uint32_t* tptr = b_smem[stage] + (k_sub * 16u + warp) * tile_words;
                    uint32_t b00, b01, b10, b11;
                    dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
                    dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);

                    #pragma unroll
                    for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                        uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                        uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[stage][a_row][a_col_chunk * 8u]);
                        mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
            __syncthreads();
            if (tk + 4u < tiles_k) {
                issue_stage(stage, tk + 4u);
            } else {
                cp_async_commit();
            }
        }
        cp_async_wait<0>();
        __syncthreads();
    }
}
#else
template <int BITS, int ACTIVE_M16>
__device__ __forceinline__ void exl3_moe_down_fat64_kloop(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ d_ptr,
    uint16_t (&a_smem)[64][32],
    uint32_t (&b_smem)[2 * 16 * BITS * 4],
    float (&c)[4][8],
    uint32_t warp, uint32_t lane, bool valid_warp,
    bool do_a, uint32_t lr, uint32_t lc_chunk, uint32_t swiz_chunk, int32_t lsl,
    uint32_t tn_base, uint32_t tiles_n, uint32_t tiles_k, uint32_t valid_b_int4_1k, uint32_t K) {
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 16u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 32u * (uint32_t)BITS;

    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

    if (do_a && lsl < 0 && lr < (uint32_t)(ACTIVE_M16 * 16)) {
        *reinterpret_cast<int4*>(&a_smem[lr][swiz_chunk * 8u]) = make_int4(0, 0, 0, 0);
    }

    if constexpr (BITS <= 8) {
        uint32_t b_tid = threadIdx.x - 256u;
        uint32_t k_sub_b = (b_tid >= n_b_int4_1k) ? 1u : 0u;
        uint32_t b_idx = b_tid - k_sub_b * n_b_int4_1k;
        bool do_b = (!do_a) && (b_tid < n_b_int4_2k) && (b_idx < valid_b_int4_1k);

        int4 next_ab = make_int4(0, 0, 0, 0);
        if (tiles_k > 0u) {
            if (lsl >= 0) {
                next_ab = *reinterpret_cast<const int4*>(xh + (size_t)lsl * K + lc_chunk * 8u);
            } else if (do_b) {
                next_ab = reinterpret_cast<const int4*>(
                    d_ptr + ((size_t)k_sub_b * tiles_n + tn_base) * tile_words)[b_idx];
            }
        }

        for (uint32_t tk = 0; tk < tiles_k; tk += 2u) {
            if (lsl >= 0) {
                *reinterpret_cast<int4*>(&a_smem[lr][swiz_chunk * 8u]) = next_ab;
            } else if (do_b) {
                reinterpret_cast<int4*>(b_smem)[b_tid] = next_ab;
            }
            __syncthreads();
            if (tk + 2u < tiles_k) {
                if (lsl >= 0) {
                    uint32_t kbase_n = (tk + 2u) << 4;
                    next_ab = *reinterpret_cast<const int4*>(xh + (size_t)lsl * K + kbase_n + lc_chunk * 8u);
                } else if (do_b) {
                    size_t woff = ((size_t)(tk + 2u + k_sub_b) * tiles_n + tn_base) * tile_words;
                    next_ab = reinterpret_cast<const int4*>(d_ptr + woff)[b_idx];
                }
            }
            if (valid_warp) {
                #pragma unroll
                for (uint32_t k_sub = 0; k_sub < 2u; ++k_sub) {
                    const uint32_t* tptr = b_smem + (k_sub * 16u + warp) * tile_words;
                    uint32_t b00, b01, b10, b11;
                    dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
                    dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);

                    #pragma unroll
                    for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                        uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                        uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[a_row][a_col_chunk * 8u]);
                        mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
            __syncthreads();
        }
    } else {
        uint32_t b_tid = threadIdx.x;
        uint32_t k_sub_b = (b_tid >= n_b_int4_1k) ? 1u : 0u;
        uint32_t b_idx = b_tid - k_sub_b * n_b_int4_1k;
        bool do_b = (b_tid < n_b_int4_2k) && (b_idx < valid_b_int4_1k);

        int4 next_a = make_int4(0, 0, 0, 0);
        int4 next_b{};
        if (tiles_k > 0u) {
            if (lsl >= 0) next_a = *reinterpret_cast<const int4*>(xh + (size_t)lsl * K + lc_chunk * 8u);
            if (do_b) {
                next_b = reinterpret_cast<const int4*>(
                    d_ptr + ((size_t)k_sub_b * tiles_n + tn_base) * tile_words)[b_idx];
            }
        }

        for (uint32_t tk = 0; tk < tiles_k; tk += 2u) {
            if (lsl >= 0) *reinterpret_cast<int4*>(&a_smem[lr][swiz_chunk * 8u]) = next_a;
            if (do_b) reinterpret_cast<int4*>(b_smem)[b_tid] = next_b;
            __syncthreads();
            if (tk + 2u < tiles_k) {
                if (lsl >= 0) {
                    uint32_t kbase_n = (tk + 2u) << 4;
                    next_a = *reinterpret_cast<const int4*>(xh + (size_t)lsl * K + kbase_n + lc_chunk * 8u);
                }
                if (do_b) {
                    size_t woff = ((size_t)(tk + 2u + k_sub_b) * tiles_n + tn_base) * tile_words;
                    next_b = reinterpret_cast<const int4*>(d_ptr + woff)[b_idx];
                }
            }
            if (valid_warp) {
                #pragma unroll
                for (uint32_t k_sub = 0; k_sub < 2u; ++k_sub) {
                    const uint32_t* tptr = b_smem + (k_sub * 16u + warp) * tile_words;
                    uint32_t b00, b01, b10, b11;
                    dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
                    dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);

                    #pragma unroll
                    for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                        uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                        uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[a_row][a_col_chunk * 8u]);
                        mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                        mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                    }
                }
            }
            __syncthreads();
        }
    }
}
#endif

template <int BITS, bool OUT_BF16 = false, bool SORTED_XH = false>
__global__ __launch_bounds__(512, 2) void k_exl3_moe_down_fat64(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ d_bytes, const uint16_t* __restrict__ d_svh, uint32_t d_stride,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    void* __restrict__ out_hidden_raw,
    uint32_t top_k, uint32_t N, uint32_t K,
    const uint8_t* __restrict__ d_bytes_odd = nullptr, uint32_t d_stride_odd = 0u, uint32_t odd_K = 0u) {
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    int32_t le = active_exps[a_idx];
    bool is_odd = (odd_K > 0u && ((le & 1) != 0));
    uint32_t e_K = is_odd ? odd_K : K;
    uint32_t xh_K = (odd_K > 0u) ? max(K, odd_K) : K;
    uint32_t e_idx = (odd_K > 0u) ? ((uint32_t)le >> 1) : (uint32_t)le;

    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = e_K >> 4;
    uint32_t tn_base = n_blk * 16u;
    if (tn_base >= tiles_n) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    int32_t chunk_m = min(64, M_e - m_base);
    if (chunk_m <= 0) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = tn_base + warp;
    bool valid_warp = (tn < tiles_n);

    const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(
        is_odd ? (d_bytes_odd + (size_t)e_idx * d_stride_odd) : (d_bytes + (size_t)e_idx * d_stride));
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t valid_n_tiles = min(16u, tiles_n - tn_base);
    uint32_t valid_b_int4_1k = valid_n_tiles * (uint32_t)BITS;

    __shared__ int32_t sl_smem[64];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kDownStages = (BITS <= 8) ? 3 : 2;
    __shared__ union {
        struct {
            alignas(16) uint16_t a_smem[kDownStages][64][32];
            alignas(16) uint32_t b_smem[kDownStages][2 * 16 * BITS * 4];
        } main;
        alignas(16) float epi[8][256];
    } smem_u;
#else
    __shared__ union {
        struct {
            alignas(16) uint16_t a_smem[64][32];
            alignas(16) uint32_t b_smem[2 * 16 * BITS * 4];
        } main;
        alignas(16) float epi[8][256];
    } smem_u;
#endif

    if (threadIdx.x < 64u) {
        sl_smem[threadIdx.x] = ((int32_t)threadIdx.x < chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)threadIdx.x] : -1;
    }
    __syncthreads();

    float c[4][8];
    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    bool do_a = (threadIdx.x < 256u);
    uint32_t lr = (threadIdx.x & 255u) >> 2;
    uint32_t lc_chunk = threadIdx.x & 3u;
    uint32_t swiz_chunk = lc_chunk ^ ((lr >> 1) & 3u);
    int32_t lsl = do_a ? (SORTED_XH ? (((int32_t)lr < chunk_m) ? (s_begin + m_base + (int32_t)lr) : -1) : sl_smem[lr]) : -1;

    int active_m16 = (chunk_m + 15) >> 4;
    if (active_m16 == 1) {
        exl3_moe_down_fat64_kloop<BITS, 1>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                           warp, lane, valid_warp, do_a, lr, lc_chunk, swiz_chunk, lsl,
                                           tn_base, tiles_n, tiles_k, valid_b_int4_1k, xh_K);
    } else if (active_m16 == 2) {
        exl3_moe_down_fat64_kloop<BITS, 2>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                           warp, lane, valid_warp, do_a, lr, lc_chunk, swiz_chunk, lsl,
                                           tn_base, tiles_n, tiles_k, valid_b_int4_1k, xh_K);
    } else if (active_m16 == 3) {
        exl3_moe_down_fat64_kloop<BITS, 3>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                           warp, lane, valid_warp, do_a, lr, lc_chunk, swiz_chunk, lsl,
                                           tn_base, tiles_n, tiles_k, valid_b_int4_1k, xh_K);
    } else {
        exl3_moe_down_fat64_kloop<BITS, 4>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                           warp, lane, valid_warp, do_a, lr, lc_chunk, swiz_chunk, lsl,
                                           tn_base, tiles_n, tiles_k, valid_b_int4_1k, xh_K);
    }

    uint32_t half_n = warp >> 3;
    uint32_t w_local = warp & 7u;
    uint32_t n_off = warp * 16u;
    uint32_t idx = lane * 4u;
    uint32_t epi_col = half_n * 128u + idx;
    uint32_t n0 = (n_blk * 2u + half_n) * 128u + idx;
    float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
    if (valid_warp) {
        uint64_t dbits = *reinterpret_cast<const uint64_t*>(d_svh + (size_t)le * N + n0);
        float2 df0 = __half22float2(*reinterpret_cast<const half2*>(&dbits));
        float2 df1 = __half22float2(*(reinterpret_cast<const half2*>(&dbits) + 1));
        ds0 = df0.x; ds1 = df0.y; ds2 = df1.x; ds3 = df1.y;
    }

    auto accum_out = [&](uint32_t tok, float r0, float r1, float r2, float r3) {
        if constexpr (OUT_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(
                reinterpret_cast<__nv_bfloat16*>(out_hidden_raw) + (size_t)tok * N + n0);
            atomicAdd(&oh[0], __floats2bfloat162_rn(r0, r1));
            atomicAdd(&oh[1], __floats2bfloat162_rn(r2, r3));
#else
            uint32_t* oh = reinterpret_cast<uint32_t*>(
                reinterpret_cast<uint16_t*>(out_hidden_raw) + (size_t)tok * N + n0);
            float vals[2][2] = {{r0, r1}, {r2, r3}};
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t old = oh[p], assumed;
                do {
                    assumed = old;
                    __nv_bfloat162 cur = *reinterpret_cast<const __nv_bfloat162*>(&assumed);
                    float2 cf = __bfloat1622float2(cur);
                    __nv_bfloat162 nxt = __floats2bfloat162_rn(cf.x + vals[p][0], cf.y + vals[p][1]);
                    uint32_t nxt_u = *reinterpret_cast<const uint32_t*>(&nxt);
                    old = atomicCAS(&oh[p], assumed, nxt_u);
                } while (assumed != old);
            }
#endif
        } else {
            float* oh = reinterpret_cast<float*>(out_hidden_raw) + (size_t)tok * N + n0;
            atomicAdd(&oh[0], r0);
            atomicAdd(&oh[1], r1);
            atomicAdd(&oh[2], r2);
            atomicAdd(&oh[3], r3);
        }
    };

    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        int32_t sub_m = min(16, chunk_m - mb * 16);
        if (sub_m > 0) {
            if (valid_warp) {
                *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][0], c[mb][1]);
                *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][4], c[mb][5]);
            }
            __syncthreads();
            if (valid_warp && (int32_t)w_local < sub_m) {
                int32_t sl = sl_smem[mb * 16 + (int32_t)w_local];
                uint32_t tok = (uint32_t)sl / top_k;
                float gw = topk_w[sl];
                float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[w_local][epi_col]);
                warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
                accum_out(tok, gw * v.x * ds0, gw * v.y * ds1, gw * v.z * ds2, gw * v.w * ds3);
            }
            if (sub_m > 8 || (mb < 3 && (mb + 1) * 16 < chunk_m)) {
                __syncthreads();
            }
            if (sub_m > 8) {
                if (valid_warp) {
                    *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][2], c[mb][3]);
                    *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][6], c[mb][7]);
                }
                __syncthreads();
                uint32_t rm = w_local + 8u;
                if (valid_warp && (int32_t)rm < sub_m) {
                    int32_t sl = sl_smem[mb * 16 + (int32_t)rm];
                    uint32_t tok = (uint32_t)sl / top_k;
                    float gw = topk_w[sl];
                    float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[w_local][epi_col]);
                    warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
                    accum_out(tok, gw * v.x * ds0, gw * v.y * ds1, gw * v.z * ds2, gw * v.w * ds3);
                }
                if (mb < 3 && (mb + 1) * 16 < chunk_m) {
                    __syncthreads();
                }
            }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <int BITS, int ACTIVE_M16>
__device__ __forceinline__ void exl3_moe_down_fat64_fp8_kloop(
    const uint8_t* __restrict__ xh,
    const uint32_t* __restrict__ d_ptr,
    uint8_t (&a_smem)[(BITS <= 8) ? 3 : 2][64][32],
    uint32_t (&b_smem)[(BITS <= 8) ? 3 : 2][2 * 16 * BITS * 4],
    float (&c)[4][8],
    uint32_t warp, uint32_t lane, bool valid_warp,
    bool do_a, uint32_t lr, uint32_t lc_half, uint32_t swiz_half, int32_t lsl,
    uint32_t tn_base, uint32_t tiles_n, uint32_t tiles_k, uint32_t valid_b_int4_1k, uint32_t xh_K) {
    constexpr int kStages = (BITS <= 8) ? 3 : 2;
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 16u * (uint32_t)BITS;
    bool do_b_role = (threadIdx.x >= 128u);
    uint32_t tid_b = threadIdx.x - 128u;
    uint32_t total_b_int4 = 2u * valid_b_int4_1k;

    if (do_a && lsl < 0 && lr < (uint32_t)(ACTIVE_M16 * 16)) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            *reinterpret_cast<int4*>(&a_smem[s][lr][swiz_half * 16u]) = make_int4(0, 0, 0, 0);
        }
    }

    auto issue_stage = [&](uint32_t tk_i, int st) {
        uint32_t kbase = tk_i << 4;
        if (do_a && lsl >= 0) {
            cp_async_cg_16(&a_smem[st][lr][swiz_half * 16u],
                           xh + (size_t)lsl * xh_K + kbase + lc_half * 16u);
        }
        if (do_b_role) {
            for (uint32_t idx_b = tid_b; idx_b < total_b_int4; idx_b += 384u) {
                uint32_t k_sub_b = (idx_b >= valid_b_int4_1k) ? 1u : 0u;
                uint32_t b_idx = idx_b - k_sub_b * valid_b_int4_1k;
                size_t woff = ((size_t)(tk_i + k_sub_b) * tiles_n + tn_base) * tile_words;
                cp_async_cg_16(&reinterpret_cast<int4*>(b_smem[st])[k_sub_b * n_b_int4_1k + b_idx],
                               &reinterpret_cast<const int4*>(d_ptr + woff)[b_idx]);
            }
        }
        cp_async_commit();
    };

    uint32_t n_iters = tiles_k >> 1;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    uint32_t a_row_lane = lane & 15u;
    uint32_t a_col_blk = (lane >> 4) ^ ((a_row_lane >> 1) & 1u);

    if constexpr (kStages == 3) {
        uint32_t pref = min(n_iters, 2u);
        for (uint32_t p = 0u; p < pref; ++p) issue_stage(p << 1, (int)p);
        for (uint32_t it = 0u; it < n_iters; ++it) {
            int cur = (int)(it % 3u);
            if (it + 2u < n_iters) {
                issue_stage((it + 2u) << 1, (int)((it + 2u) % 3u));
                cp_async_wait<2>();
            } else if (it + 1u < n_iters) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if (valid_warp) {
                const uint32_t* my_b0 = b_smem[cur] + (size_t)warp * tile_words;
                const uint32_t* my_b1 = b_smem[cur] + ((size_t)16u + warp) * tile_words;
                uint32_t h00, h01, h10, h11, g00, g01, g10, g11;
                dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off0, h00, h01);
                dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off1, h10, h11);
                dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off0, g00, g01);
                dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off1, g10, g11);
                uint32_t b0_lo = cvt_f16x4_to_e4m3x4_shfl(h00, h01, lane);
                uint32_t b0_hi = cvt_f16x4_to_e4m3x4_shfl(g00, g01, lane);
                uint32_t b1_lo = cvt_f16x4_to_e4m3x4_shfl(h10, h11, lane);
                uint32_t b1_hi = cvt_f16x4_to_e4m3x4_shfl(g10, g11, lane);
                #pragma unroll
                for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                    uint32_t a0, a1, a2, a3;
                    prefill_dense_ldmatrix_x4(a0, a1, a2, a3, &a_smem[cur][mb * 16 + a_row_lane][a_col_blk * 16u]);
                    mma_m16n8k32_e4m3_f32(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b0_lo, b0_hi);
                    mma_m16n8k32_e4m3_f32(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b1_lo, b1_hi);
                }
            }
            __syncthreads();
        }
    } else {
        if (n_iters > 0u) issue_stage(0u, 0);
        for (uint32_t it = 0u; it < n_iters; ++it) {
            int cur = (int)(it & 1u);
            if (it + 1u < n_iters) {
                issue_stage((it + 1u) << 1, (int)((it + 1u) & 1u));
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            if (valid_warp) {
                const uint32_t* my_b0 = b_smem[cur] + (size_t)warp * tile_words;
                const uint32_t* my_b1 = b_smem[cur] + ((size_t)16u + warp) * tile_words;
                uint32_t h00, h01, h10, h11, g00, g01, g10, g11;
                dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off0, h00, h01);
                dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off1, h10, h11);
                dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off0, g00, g01);
                dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off1, g10, g11);
                uint32_t b0_lo = cvt_f16x4_to_e4m3x4_shfl(h00, h01, lane);
                uint32_t b0_hi = cvt_f16x4_to_e4m3x4_shfl(g00, g01, lane);
                uint32_t b1_lo = cvt_f16x4_to_e4m3x4_shfl(h10, h11, lane);
                uint32_t b1_hi = cvt_f16x4_to_e4m3x4_shfl(g10, g11, lane);
                #pragma unroll
                for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                    uint32_t a0, a1, a2, a3;
                    prefill_dense_ldmatrix_x4(a0, a1, a2, a3, &a_smem[cur][mb * 16 + a_row_lane][a_col_blk * 16u]);
                    mma_m16n8k32_e4m3_f32(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b0_lo, b0_hi);
                    mma_m16n8k32_e4m3_f32(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b1_lo, b1_hi);
                }
            }
            __syncthreads();
        }
    }
}
#endif

template <int BITS, bool OUT_BF16, bool SORTED_XH = true>
__global__ __launch_bounds__(512, 2) void k_exl3_moe_down_fat64_fp8(
    const uint8_t* __restrict__ xh,
    const uint8_t* __restrict__ d_bytes, const uint16_t* __restrict__ d_svh, uint32_t d_stride,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    void* __restrict__ out_hidden_raw,
    uint32_t top_k, uint32_t N, uint32_t K,
    const uint8_t* __restrict__ d_bytes_odd = nullptr, uint32_t d_stride_odd = 0u, uint32_t odd_K = 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    int32_t le = active_exps[a_idx];
    bool is_odd = (odd_K > 0u && ((le & 1) != 0));
    uint32_t e_K = is_odd ? odd_K : K;
    uint32_t xh_K = (odd_K > 0u) ? max(K, odd_K) : K;
    uint32_t e_idx = (odd_K > 0u) ? ((uint32_t)le >> 1) : (uint32_t)le;

    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = e_K >> 4;
    uint32_t tn_base = n_blk * 16u;
    if (tn_base >= tiles_n) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    int32_t chunk_m = min(64, M_e - m_base);
    if (chunk_m <= 0) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = tn_base + warp;
    bool valid_warp = (tn < tiles_n);

    const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(
        is_odd ? (d_bytes_odd + (size_t)e_idx * d_stride_odd) : (d_bytes + (size_t)e_idx * d_stride));
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t valid_n_tiles = min(16u, tiles_n - tn_base);
    uint32_t valid_b_int4_1k = valid_n_tiles * (uint32_t)BITS;

    __shared__ int32_t sl_smem[64];
    constexpr int kDownStages = (BITS <= 8) ? 3 : 2;
    __shared__ union {
        struct {
            alignas(16) uint8_t a_smem[kDownStages][64][32];
            alignas(16) uint32_t b_smem[kDownStages][2 * 16 * BITS * 4];
        } main;
        alignas(16) float epi[8][256];
    } smem_u;

    if (threadIdx.x < 64u) {
        sl_smem[threadIdx.x] = ((int32_t)threadIdx.x < chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)threadIdx.x] : -1;
    }
    __syncthreads();

    float c[4][8];
    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    bool do_a = (threadIdx.x < 128u);
    uint32_t lr = (threadIdx.x & 127u) >> 1;
    uint32_t lc_half = threadIdx.x & 1u;
    uint32_t swiz_half = lc_half ^ ((lr >> 1) & 1u);
    int32_t lsl = do_a ? (SORTED_XH ? (((int32_t)lr < chunk_m) ? (s_begin + m_base + (int32_t)lr) : -1) : sl_smem[lr]) : -1;

    int active_m16 = (chunk_m + 15) >> 4;
    if (active_m16 == 1) {
        exl3_moe_down_fat64_fp8_kloop<BITS, 1>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                               warp, lane, valid_warp, do_a, lr, lc_half, swiz_half, lsl,
                                               tn_base, tiles_n, tiles_k, valid_b_int4_1k, xh_K);
    } else if (active_m16 == 2) {
        exl3_moe_down_fat64_fp8_kloop<BITS, 2>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                               warp, lane, valid_warp, do_a, lr, lc_half, swiz_half, lsl,
                                               tn_base, tiles_n, tiles_k, valid_b_int4_1k, xh_K);
    } else if (active_m16 == 3) {
        exl3_moe_down_fat64_fp8_kloop<BITS, 3>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                               warp, lane, valid_warp, do_a, lr, lc_half, swiz_half, lsl,
                                               tn_base, tiles_n, tiles_k, valid_b_int4_1k, xh_K);
    } else {
        exl3_moe_down_fat64_fp8_kloop<BITS, 4>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                               warp, lane, valid_warp, do_a, lr, lc_half, swiz_half, lsl,
                                               tn_base, tiles_n, tiles_k, valid_b_int4_1k, xh_K);
    }

    uint32_t half_n = warp >> 3;
    uint32_t w_local = warp & 7u;
    uint32_t n_off = warp * 16u;
    uint32_t idx = lane * 4u;
    uint32_t epi_col = half_n * 128u + idx;
    uint32_t n0 = (n_blk * 2u + half_n) * 128u + idx;
    float ds0 = 0.0f, ds1 = 0.0f, ds2 = 0.0f, ds3 = 0.0f;
    if (valid_warp) {
        uint64_t dbits = *reinterpret_cast<const uint64_t*>(d_svh + (size_t)le * N + n0);
        float2 df0 = __half22float2(*reinterpret_cast<const half2*>(&dbits));
        float2 df1 = __half22float2(*(reinterpret_cast<const half2*>(&dbits) + 1));
        constexpr float kDownActFp8InvScale = 4.0f;
        ds0 = df0.x * kDownActFp8InvScale; ds1 = df0.y * kDownActFp8InvScale;
        ds2 = df1.x * kDownActFp8InvScale; ds3 = df1.y * kDownActFp8InvScale;
    }

    auto accum_out = [&](uint32_t tok, float r0, float r1, float r2, float r3) {
        if constexpr (OUT_BF16) {
            __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(
                reinterpret_cast<__nv_bfloat16*>(out_hidden_raw) + (size_t)tok * N + n0);
            atomicAdd(&oh[0], __floats2bfloat162_rn(r0, r1));
            atomicAdd(&oh[1], __floats2bfloat162_rn(r2, r3));
        } else {
            float* oh = reinterpret_cast<float*>(out_hidden_raw) + (size_t)tok * N + n0;
            atomicAdd(&oh[0], r0);
            atomicAdd(&oh[1], r1);
            atomicAdd(&oh[2], r2);
            atomicAdd(&oh[3], r3);
        }
    };

    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        int32_t sub_m = min(16, chunk_m - mb * 16);
        if (sub_m > 0) {
            if (valid_warp) {
                *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][0], c[mb][1]);
                *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][4], c[mb][5]);
            }
            __syncthreads();
            if (valid_warp && (int32_t)w_local < sub_m) {
                int32_t sl = sl_smem[mb * 16 + (int32_t)w_local];
                uint32_t tok = (uint32_t)sl / top_k;
                float gw = topk_w[sl];
                float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[w_local][epi_col]);
                warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
                accum_out(tok, gw * v.x * ds0, gw * v.y * ds1, gw * v.z * ds2, gw * v.w * ds3);
            }
            if (sub_m > 8 || (mb < 3 && (mb + 1) * 16 < chunk_m)) {
                __syncthreads();
            }
            if (sub_m > 8) {
                if (valid_warp) {
                    *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][2], c[mb][3]);
                    *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][6], c[mb][7]);
                }
                __syncthreads();
                uint32_t rm = w_local + 8u;
                if (valid_warp && (int32_t)rm < sub_m) {
                    int32_t sl = sl_smem[mb * 16 + (int32_t)rm];
                    uint32_t tok = (uint32_t)sl / top_k;
                    float gw = topk_w[sl];
                    float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[w_local][epi_col]);
                    warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
                    accum_out(tok, gw * v.x * ds0, gw * v.y * ds1, gw * v.z * ds2, gw * v.w * ds3);
                }
                if (mb < 3 && (mb + 1) * 16 < chunk_m) {
                    __syncthreads();
                }
            }
        }
    }
#else
    (void)xh; (void)d_bytes; (void)d_svh; (void)d_stride; (void)topk_w;
    (void)num_tiles; (void)tile_a; (void)tile_m; (void)active_exps; (void)exp_offsets;
    (void)sorted_slots; (void)out_hidden_raw; (void)top_k; (void)N; (void)K;
    (void)d_bytes_odd; (void)d_stride_odd; (void)odd_K;
#endif
}

template <int BITS, int ACTIVE_M16>
__device__ __forceinline__ void exl3_moe_down_fat128_kloop(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ d_ptr,
    uint16_t (&a_smem)[3][128][32],
    uint32_t (&b_smem)[3][2 * 8 * BITS * 4],
    float (&c)[8][8],
    uint32_t warp, uint32_t lane,
    uint32_t lr0, uint32_t lc_chunk, uint32_t swiz0, uint32_t swiz1,
    int32_t lsl0, int32_t lsl1,
    uint32_t tn_base, uint32_t tiles_n, uint32_t tiles_k, uint32_t xh_K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 8u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 16u * (uint32_t)BITS;
    uint32_t tid_cta = threadIdx.x;
    uint32_t k_sub_b = (tid_cta >= n_b_int4_1k) ? 1u : 0u;
    uint32_t b_idx = tid_cta - k_sub_b * n_b_int4_1k;
    bool do_b = (tid_cta < n_b_int4_2k);
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

    if (lsl0 < 0 && lr0 < (uint32_t)(ACTIVE_M16 * 16)) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) *reinterpret_cast<int4*>(&a_smem[s][lr0][swiz0 * 8u]) = make_int4(0, 0, 0, 0);
    }
    if (lsl1 < 0 && (lr0 + 64u) < (uint32_t)(ACTIVE_M16 * 16)) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) *reinterpret_cast<int4*>(&a_smem[s][lr0 + 64u][swiz1 * 8u]) = make_int4(0, 0, 0, 0);
    }

    auto issue_stage = [&](uint32_t tk_i, int st) {
        uint32_t kbase = tk_i << 4;
        if (lsl0 >= 0) cp_async_cg_16(&a_smem[st][lr0][swiz0 * 8u], xh + (size_t)lsl0 * xh_K + kbase + lc_chunk * 8u);
        if (lsl1 >= 0) cp_async_cg_16(&a_smem[st][lr0 + 64u][swiz1 * 8u], xh + (size_t)lsl1 * xh_K + kbase + lc_chunk * 8u);
        if (do_b) {
            size_t woff = ((size_t)(tk_i + k_sub_b) * tiles_n + tn_base) * tile_words;
            cp_async_cg_16(&reinterpret_cast<int4*>(b_smem[st])[k_sub_b * n_b_int4_1k + b_idx],
                           &reinterpret_cast<const int4*>(d_ptr + woff)[b_idx]);
        }
        cp_async_commit();
    };

    uint32_t n_iters = tiles_k >> 1;
    uint32_t pref = min(n_iters, 2u);
    for (uint32_t p = 0u; p < pref; ++p) issue_stage(p << 1, (int)p);

    for (uint32_t it = 0u; it < n_iters; ++it) {
        int cur = (int)(it % 3u);
        if (it + 2u < n_iters) {
            issue_stage((it + 2u) << 1, (int)((it + 2u) % 3u));
            cp_async_wait<2>();
        } else if (it + 1u < n_iters) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const uint32_t* my_b = b_smem[cur] + ((size_t)ks * 8u + warp) * tile_words;
            uint32_t b00, b01, b10, b11;
            dq4_mul1_h2_smem_shfr<BITS>(my_b, t_off0, b00, b01);
            dq4_mul1_h2_smem_shfr<BITS>(my_b, t_off1, b10, b11);
            uint32_t a_row_lane = lane & 15u;
            uint32_t a_col_blk = ((lane >> 4) + (uint32_t)(ks << 1)) ^ ((a_row_lane >> 1) & 3u);
            #pragma unroll
            for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                uint32_t a0, a1, a2, a3;
                prefill_dense_ldmatrix_x4(a0, a1, a2, a3, &a_smem[cur][mb * 16 + a_row_lane][a_col_blk * 8u]);
                mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
            }
        }
        __syncthreads();
    }
#else
    (void)xh; (void)d_ptr; (void)a_smem; (void)b_smem; (void)c; (void)warp; (void)lane;
    (void)lr0; (void)lc_chunk; (void)swiz0; (void)swiz1; (void)lsl0; (void)lsl1;
    (void)tn_base; (void)tiles_n; (void)tiles_k; (void)xh_K;
#endif
}

template <int BITS, bool OUT_BF16, bool SORTED_XH = false>
__global__ __launch_bounds__(256, 2) void k_exl3_moe_down_fat128(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ d_bytes, const uint16_t* __restrict__ d_svh, uint32_t d_stride,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    void* __restrict__ out_hidden_raw,
    uint32_t top_k, uint32_t N, uint32_t K,
    const uint8_t* __restrict__ d_bytes_odd = nullptr, uint32_t d_stride_odd = 0u, uint32_t odd_K = 0u) {
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    int32_t le = active_exps[a_idx];
    bool is_odd = (odd_K > 0u && ((le & 1) != 0));
    uint32_t e_K = is_odd ? odd_K : K;
    uint32_t xh_K = (odd_K > 0u) ? max(K, odd_K) : K;
    uint32_t e_idx = (odd_K > 0u) ? ((uint32_t)le >> 1) : (uint32_t)le;

    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = e_K >> 4;
    uint32_t tn_base = n_blk * 8u;
    if (tn_base >= tiles_n) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t chunk_m = min(128, (s_end - s_begin) - m_base);
    if (chunk_m <= 0) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;

    const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(
        is_odd ? (d_bytes_odd + (size_t)e_idx * d_stride_odd) : (d_bytes + (size_t)e_idx * d_stride));

    __shared__ int32_t sl_smem[128];
    __shared__ union {
        struct {
            alignas(16) uint16_t a_smem[3][128][32];
            alignas(16) uint32_t b_smem[3][2 * 8 * BITS * 4];
        } main;
        alignas(16) float epi[8][128];
    } smem_u;

    if (threadIdx.x < 128u) {
        sl_smem[threadIdx.x] = ((int32_t)threadIdx.x < chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)threadIdx.x] : -1;
    }
    __syncthreads();

    float c[8][8];
    #pragma unroll
    for (int mb = 0; mb < 8; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    uint32_t lr0 = threadIdx.x >> 2;
    uint32_t lc_chunk = threadIdx.x & 3u;
    uint32_t swiz0 = lc_chunk ^ ((lr0 >> 1) & 3u);
    uint32_t swiz1 = lc_chunk ^ (((lr0 + 64u) >> 1) & 3u);
    int32_t lsl0 = SORTED_XH ? (((int32_t)lr0 < chunk_m) ? (s_begin + m_base + (int32_t)lr0) : -1) : sl_smem[lr0];
    int32_t lsl1 = SORTED_XH ? (((int32_t)(lr0 + 64u) < chunk_m) ? (s_begin + m_base + (int32_t)(lr0 + 64u)) : -1) : sl_smem[lr0 + 64u];

    int active_m16 = (chunk_m + 15) >> 4;
    if (active_m16 <= 2) {
        exl3_moe_down_fat128_kloop<BITS, 2>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                            warp, lane, lr0, lc_chunk, swiz0, swiz1, lsl0, lsl1, tn_base, tiles_n, tiles_k, xh_K);
    } else if (active_m16 <= 4) {
        exl3_moe_down_fat128_kloop<BITS, 4>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                            warp, lane, lr0, lc_chunk, swiz0, swiz1, lsl0, lsl1, tn_base, tiles_n, tiles_k, xh_K);
    } else if (active_m16 <= 6) {
        exl3_moe_down_fat128_kloop<BITS, 6>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                            warp, lane, lr0, lc_chunk, swiz0, swiz1, lsl0, lsl1, tn_base, tiles_n, tiles_k, xh_K);
    } else {
        exl3_moe_down_fat128_kloop<BITS, 8>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                            warp, lane, lr0, lc_chunk, swiz0, swiz1, lsl0, lsl1, tn_base, tiles_n, tiles_k, xh_K);
    }

    uint32_t n_off = warp * 16u;
    uint32_t idx = lane * 4u;
    uint32_t n0 = n_blk * 128u + idx;
    uint64_t dbits = *reinterpret_cast<const uint64_t*>(d_svh + (size_t)le * N + n0);
    float2 df0 = __half22float2(*reinterpret_cast<const half2*>(&dbits));
    float2 df1 = __half22float2(*(reinterpret_cast<const half2*>(&dbits) + 1));
    float ds0 = df0.x, ds1 = df0.y, ds2 = df1.x, ds3 = df1.y;

    auto accum_out = [&](uint32_t tok, float r0, float r1, float r2, float r3) {
        if constexpr (OUT_BF16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(
                reinterpret_cast<__nv_bfloat16*>(out_hidden_raw) + (size_t)tok * N + n0);
            atomicAdd(&oh[0], __floats2bfloat162_rn(r0, r1));
            atomicAdd(&oh[1], __floats2bfloat162_rn(r2, r3));
#endif
        } else {
            float* oh = reinterpret_cast<float*>(out_hidden_raw) + (size_t)tok * N + n0;
            atomicAdd(&oh[0], r0);
            atomicAdd(&oh[1], r1);
            atomicAdd(&oh[2], r2);
            atomicAdd(&oh[3], r3);
        }
    };

    #pragma unroll
    for (int mb = 0; mb < 8; ++mb) {
        int32_t sub_m = min(16, chunk_m - mb * 16);
        if (sub_m <= 0) break;
        *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][0], c[mb][1]);
        *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][4], c[mb][5]);
        __syncthreads();
        if ((int32_t)warp < sub_m) {
            int32_t sl = sl_smem[mb * 16 + (int32_t)warp];
            uint32_t tok = (uint32_t)sl / top_k;
            float gw = topk_w[sl];
            float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[warp][idx]);
            warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
            accum_out(tok, gw * v.x * ds0, gw * v.y * ds1, gw * v.z * ds2, gw * v.w * ds3);
        }
        if (sub_m > 8) {
            __syncthreads();
            *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][2], c[mb][3]);
            *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][6], c[mb][7]);
            __syncthreads();
            uint32_t rm = warp + 8u;
            if ((int32_t)rm < sub_m) {
                int32_t sl = sl_smem[mb * 16 + (int32_t)rm];
                uint32_t tok = (uint32_t)sl / top_k;
                float gw = topk_w[sl];
                float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[warp][idx]);
                warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
                accum_out(tok, gw * v.x * ds0, gw * v.y * ds1, gw * v.z * ds2, gw * v.w * ds3);
            }
        }
        if (mb < 7 && (mb + 1) * 16 < chunk_m) {
            __syncthreads();
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
template <int BITS, int ACTIVE_M16>
__device__ __forceinline__ void exl3_moe_down_fat128_fp8_kloop(
    const uint8_t* __restrict__ xh,
    const uint32_t* __restrict__ d_ptr,
    uint8_t (&a_smem)[(BITS <= 8) ? 3 : 2][128][32],
    uint32_t (&b_smem)[(BITS <= 8) ? 3 : 2][2 * 8 * BITS * 4],
    float (&c)[8][8],
    uint32_t warp, uint32_t lane,
    uint32_t lr, uint32_t lc_half, uint32_t swiz_half, int32_t lsl,
    uint32_t tn_base, uint32_t tiles_n, uint32_t tiles_k, uint32_t xh_K) {
    constexpr int kStages = (BITS <= 8) ? 3 : 2;
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 8u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 16u * (uint32_t)BITS;
    uint32_t tid_cta = threadIdx.x;
    uint32_t k_sub_b = (tid_cta >= n_b_int4_1k) ? 1u : 0u;
    uint32_t b_idx = tid_cta - k_sub_b * n_b_int4_1k;
    bool do_b = (tid_cta < n_b_int4_2k);

    if (lsl < 0 && lr < (uint32_t)(ACTIVE_M16 * 16)) {
        #pragma unroll
        for (int s = 0; s < kStages; ++s) {
            *reinterpret_cast<int4*>(&a_smem[s][lr][swiz_half * 16u]) = make_int4(0, 0, 0, 0);
        }
    }

    auto issue_stage = [&](uint32_t tk_i, int st) {
        uint32_t kbase = tk_i << 4;
        if (lsl >= 0) {
            cp_async_cg_16(&a_smem[st][lr][swiz_half * 16u],
                           xh + (size_t)lsl * xh_K + kbase + lc_half * 16u);
        }
        if (do_b) {
            size_t woff = ((size_t)(tk_i + k_sub_b) * tiles_n + tn_base) * tile_words;
            cp_async_cg_16(&reinterpret_cast<int4*>(b_smem[st])[k_sub_b * n_b_int4_1k + b_idx],
                           &reinterpret_cast<const int4*>(d_ptr + woff)[b_idx]);
        }
        cp_async_commit();
    };

    uint32_t n_iters = tiles_k >> 1;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    uint32_t a_row_lane = lane & 15u;
    uint32_t a_col_blk = (lane >> 4) ^ ((a_row_lane >> 1) & 1u);

    if constexpr (kStages == 3) {
        uint32_t pref = min(n_iters, 2u);
        for (uint32_t p = 0u; p < pref; ++p) issue_stage(p << 1, (int)p);
        for (uint32_t it = 0u; it < n_iters; ++it) {
            int cur = (int)(it % 3u);
            if (it + 2u < n_iters) {
                issue_stage((it + 2u) << 1, (int)((it + 2u) % 3u));
                cp_async_wait<2>();
            } else if (it + 1u < n_iters) {
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            const uint32_t* my_b0 = b_smem[cur] + (size_t)warp * tile_words;
            const uint32_t* my_b1 = b_smem[cur] + ((size_t)8u + warp) * tile_words;
            uint32_t h00, h01, h10, h11, g00, g01, g10, g11;
            dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off0, h00, h01);
            dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off1, h10, h11);
            dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off0, g00, g01);
            dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off1, g10, g11);
            uint32_t b0_lo = cvt_f16x4_to_e4m3x4_shfl(h00, h01, lane);
            uint32_t b0_hi = cvt_f16x4_to_e4m3x4_shfl(g00, g01, lane);
            uint32_t b1_lo = cvt_f16x4_to_e4m3x4_shfl(h10, h11, lane);
            uint32_t b1_hi = cvt_f16x4_to_e4m3x4_shfl(g10, g11, lane);
            #pragma unroll
            for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                uint32_t a0, a1, a2, a3;
                prefill_dense_ldmatrix_x4(a0, a1, a2, a3, &a_smem[cur][mb * 16 + a_row_lane][a_col_blk * 16u]);
                mma_m16n8k32_e4m3_f32(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b0_lo, b0_hi);
                mma_m16n8k32_e4m3_f32(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b1_lo, b1_hi);
            }
            __syncthreads();
        }
    } else {
        if (n_iters > 0u) issue_stage(0u, 0);
        for (uint32_t it = 0u; it < n_iters; ++it) {
            int cur = (int)(it & 1u);
            if (it + 1u < n_iters) {
                issue_stage((it + 1u) << 1, (int)((it + 1u) & 1u));
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();
            const uint32_t* my_b0 = b_smem[cur] + (size_t)warp * tile_words;
            const uint32_t* my_b1 = b_smem[cur] + ((size_t)8u + warp) * tile_words;
            uint32_t h00, h01, h10, h11, g00, g01, g10, g11;
            dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off0, h00, h01);
            dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off1, h10, h11);
            dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off0, g00, g01);
            dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off1, g10, g11);
            uint32_t b0_lo = cvt_f16x4_to_e4m3x4_shfl(h00, h01, lane);
            uint32_t b0_hi = cvt_f16x4_to_e4m3x4_shfl(g00, g01, lane);
            uint32_t b1_lo = cvt_f16x4_to_e4m3x4_shfl(h10, h11, lane);
            uint32_t b1_hi = cvt_f16x4_to_e4m3x4_shfl(g10, g11, lane);
            #pragma unroll
            for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                uint32_t a0, a1, a2, a3;
                prefill_dense_ldmatrix_x4(a0, a1, a2, a3, &a_smem[cur][mb * 16 + a_row_lane][a_col_blk * 16u]);
                mma_m16n8k32_e4m3_f32(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b0_lo, b0_hi);
                mma_m16n8k32_e4m3_f32(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b1_lo, b1_hi);
            }
            __syncthreads();
        }
    }
}
#endif

template <int BITS, bool OUT_BF16, bool SORTED_XH = true>
__global__ __launch_bounds__(256, 2) void k_exl3_moe_down_fat128_fp8(
    const uint8_t* __restrict__ xh,
    const uint8_t* __restrict__ d_bytes, const uint16_t* __restrict__ d_svh, uint32_t d_stride,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    void* __restrict__ out_hidden_raw,
    uint32_t top_k, uint32_t N, uint32_t K,
    const uint8_t* __restrict__ d_bytes_odd = nullptr, uint32_t d_stride_odd = 0u, uint32_t odd_K = 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    int32_t le = active_exps[a_idx];
    bool is_odd = (odd_K > 0u && ((le & 1) != 0));
    uint32_t e_K = is_odd ? odd_K : K;
    uint32_t xh_K = (odd_K > 0u) ? max(K, odd_K) : K;
    uint32_t e_idx = (odd_K > 0u) ? ((uint32_t)le >> 1) : (uint32_t)le;

    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = e_K >> 4;
    uint32_t tn_base = n_blk * 8u;
    if (tn_base >= tiles_n) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t chunk_m = min(128, (s_end - s_begin) - m_base);
    if (chunk_m <= 0) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;

    const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(
        is_odd ? (d_bytes_odd + (size_t)e_idx * d_stride_odd) : (d_bytes + (size_t)e_idx * d_stride));

    __shared__ int32_t sl_smem[128];
    constexpr int kDownStages = (BITS <= 8) ? 3 : 2;
    __shared__ union {
        struct {
            alignas(16) uint8_t a_smem[kDownStages][128][32];
            alignas(16) uint32_t b_smem[kDownStages][2 * 8 * BITS * 4];
        } main;
        alignas(16) float epi[8][128];
    } smem_u;

    if (threadIdx.x < 128u) {
        sl_smem[threadIdx.x] = ((int32_t)threadIdx.x < chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)threadIdx.x] : -1;
    }
    __syncthreads();

    float c[8][8];
    #pragma unroll
    for (int mb = 0; mb < 8; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    uint32_t lr = threadIdx.x >> 1;
    uint32_t lc_half = threadIdx.x & 1u;
    uint32_t swiz_half = lc_half ^ ((lr >> 1) & 1u);
    int32_t lsl = SORTED_XH ? (((int32_t)lr < chunk_m) ? (s_begin + m_base + (int32_t)lr) : -1) : sl_smem[lr];

    int active_m16 = (chunk_m + 15) >> 4;
    if (active_m16 <= 2) {
        exl3_moe_down_fat128_fp8_kloop<BITS, 2>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                warp, lane, lr, lc_half, swiz_half, lsl, tn_base, tiles_n, tiles_k, xh_K);
    } else if (active_m16 == 3) {
        exl3_moe_down_fat128_fp8_kloop<BITS, 3>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                warp, lane, lr, lc_half, swiz_half, lsl, tn_base, tiles_n, tiles_k, xh_K);
    } else if (active_m16 == 4) {
        exl3_moe_down_fat128_fp8_kloop<BITS, 4>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                warp, lane, lr, lc_half, swiz_half, lsl, tn_base, tiles_n, tiles_k, xh_K);
    } else if (active_m16 == 5) {
        exl3_moe_down_fat128_fp8_kloop<BITS, 5>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                warp, lane, lr, lc_half, swiz_half, lsl, tn_base, tiles_n, tiles_k, xh_K);
    } else if (active_m16 == 6) {
        exl3_moe_down_fat128_fp8_kloop<BITS, 6>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                warp, lane, lr, lc_half, swiz_half, lsl, tn_base, tiles_n, tiles_k, xh_K);
    } else {
        exl3_moe_down_fat128_fp8_kloop<BITS, 8>(xh, d_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                                                warp, lane, lr, lc_half, swiz_half, lsl, tn_base, tiles_n, tiles_k, xh_K);
    }

    uint32_t n_off = warp * 16u;
    uint32_t idx = lane * 4u;
    uint32_t n0 = n_blk * 128u + idx;
    uint64_t dbits = *reinterpret_cast<const uint64_t*>(d_svh + (size_t)le * N + n0);
    float2 df0 = __half22float2(*reinterpret_cast<const half2*>(&dbits));
    float2 df1 = __half22float2(*(reinterpret_cast<const half2*>(&dbits) + 1));
    constexpr float kDownActFp8InvScale = 4.0f;
    float ds0 = df0.x * kDownActFp8InvScale, ds1 = df0.y * kDownActFp8InvScale,
          ds2 = df1.x * kDownActFp8InvScale, ds3 = df1.y * kDownActFp8InvScale;

    auto accum_out = [&](uint32_t tok, float r0, float r1, float r2, float r3) {
        if constexpr (OUT_BF16) {
            __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(
                reinterpret_cast<__nv_bfloat16*>(out_hidden_raw) + (size_t)tok * N + n0);
            atomicAdd(&oh[0], __floats2bfloat162_rn(r0, r1));
            atomicAdd(&oh[1], __floats2bfloat162_rn(r2, r3));
        } else {
            float* oh = reinterpret_cast<float*>(out_hidden_raw) + (size_t)tok * N + n0;
            atomicAdd(&oh[0], r0);
            atomicAdd(&oh[1], r1);
            atomicAdd(&oh[2], r2);
            atomicAdd(&oh[3], r3);
        }
    };

    #pragma unroll
    for (int mb = 0; mb < 8; ++mb) {
        int32_t sub_m = min(16, chunk_m - mb * 16);
        if (sub_m <= 0) break;
        *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][0], c[mb][1]);
        *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][4], c[mb][5]);
        __syncthreads();
        if ((int32_t)warp < sub_m) {
            int32_t sl = sl_smem[mb * 16 + (int32_t)warp];
            uint32_t tok = (uint32_t)sl / top_k;
            float gw = topk_w[sl];
            float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[warp][idx]);
            warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
            accum_out(tok, gw * v.x * ds0, gw * v.y * ds1, gw * v.z * ds2, gw * v.w * ds3);
        }
        if (sub_m > 8) {
            __syncthreads();
            *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][2], c[mb][3]);
            *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][6], c[mb][7]);
            __syncthreads();
            uint32_t rm = warp + 8u;
            if ((int32_t)rm < sub_m) {
                int32_t sl = sl_smem[mb * 16 + (int32_t)rm];
                uint32_t tok = (uint32_t)sl / top_k;
                float gw = topk_w[sl];
                float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[warp][idx]);
                warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
                accum_out(tok, gw * v.x * ds0, gw * v.y * ds1, gw * v.z * ds2, gw * v.w * ds3);
            }
        }
        if (mb < 7 && (mb + 1) * 16 < chunk_m) {
            __syncthreads();
        }
    }
#else
    (void)xh; (void)d_bytes; (void)d_svh; (void)d_stride; (void)topk_w;
    (void)num_tiles; (void)tile_a; (void)tile_m; (void)active_exps; (void)exp_offsets;
    (void)sorted_slots; (void)out_hidden_raw; (void)top_k; (void)N; (void)K;
    (void)d_bytes_odd; (void)d_stride_odd; (void)odd_K;
#endif
}

template <int BITS>
void dispatch_moe_proj_grouped(const __half* xh, const uint8_t* w_bytes, const uint16_t* w_svh, uint32_t w_stride,
                               const int32_t* d_na, const int32_t* d_ae, const int32_t* d_off, const int32_t* d_sl,
                               float* out_y, uint32_t max_act, uint32_t N, uint32_t K, uint32_t sk, cudaStream_t stream) {
    dim3 grid(N / 128u, max_act, sk);
    if (sk > 1u) {
        k_exl3_moe_proj_grouped_mma<BITS, true><<<grid, 256, 0, stream>>>(
            xh, w_bytes, w_svh, w_stride, d_na, d_ae, d_off, d_sl, out_y, N, K, sk);
    } else {
        k_exl3_moe_proj_grouped_mma<BITS, false><<<grid, 256, 0, stream>>>(
            xh, w_bytes, w_svh, w_stride, d_na, d_ae, d_off, d_sl, out_y, N, K, 1u);
    }
}

__global__ void k_exl3_moe_splitk_reduce_swiglu(const float* __restrict__ sk_g, const float* __restrict__ sk_u,
                                                float* __restrict__ out_act,
                                                const int32_t* __restrict__ num_active,
                                                const int32_t* __restrict__ exp_offsets,
                                                const int32_t* __restrict__ sorted_slots,
                                                uint32_t N, uint32_t sk, size_t sk_stride_elems, float clamp) {
    uint32_t i = blockIdx.y;
    int32_t total_local = exp_offsets[num_active[0]];
    if ((int32_t)i >= total_local) return;
    uint32_t n4 = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t N4 = N >> 2;
    if (n4 >= N4) return;
    int32_t sl = sorted_slots[i];
    size_t row_off = (size_t)sl * N;
    float4 ag = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 au = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < sk; ++s) {
        size_t off = (size_t)s * sk_stride_elems + row_off;
        float4 vg = reinterpret_cast<const float4*>(sk_g + off)[n4];
        float4 vu = reinterpret_cast<const float4*>(sk_u + off)[n4];
        ag.x += vg.x; ag.y += vg.y; ag.z += vg.z; ag.w += vg.w;
        au.x += vu.x; au.y += vu.y; au.z += vu.z; au.w += vu.w;
    }
    float4 o;
    o.x = swiglu_elem(ag.x, au.x, clamp);
    o.y = swiglu_elem(ag.y, au.y, clamp);
    o.z = swiglu_elem(ag.z, au.z, clamp);
    o.w = swiglu_elem(ag.w, au.w, clamp);
    reinterpret_cast<float4*>(out_act + row_off)[n4] = o;
}

__global__ void k_exl3_moe_splitk_reduce_swiglu_dsuh(const float* __restrict__ sk_g, const float* __restrict__ sk_u,
                                                     __half* __restrict__ out_xh_f16,
                                                     const int32_t* __restrict__ topk_ids,
                                                     const uint16_t* __restrict__ d_suh,
                                                     const int32_t* __restrict__ num_active,
                                                     const int32_t* __restrict__ exp_offsets,
                                                     const int32_t* __restrict__ sorted_slots,
                                                     uint32_t N, uint32_t e_start, uint32_t sk,
                                                     size_t sk_stride_elems, float clamp,
                                                     uint32_t routed_slots = 0u,
                                                     const uint16_t* __restrict__ shexp_d_suh = nullptr,
                                                     float shexp_clamp = 0.0f,
                                                     const uint16_t* __restrict__ d_suh_odd = nullptr,
                                                     uint32_t odd_N = 0u) {
    uint32_t i = blockIdx.y;
    uint32_t n_blk = blockIdx.x;
    uint32_t lane = threadIdx.x;
    uint32_t col = n_blk * 128u + lane * 4u;
    uint32_t n4 = col >> 2;
    uint32_t out_N = (odd_N > 0u) ? max(N, odd_N) : N;
    int32_t sl;
    const uint16_t* d_suh_ptr;
    float use_clamp;
    if (shexp_d_suh != nullptr && i >= routed_slots) {
        if (n_blk * 128u >= N) return;
        sl = (int32_t)i;
        d_suh_ptr = shexp_d_suh + col;
        use_clamp = shexp_clamp;
    } else {
        int32_t total_local = exp_offsets[num_active[0]];
        if ((int32_t)i >= total_local) return;
        sl = sorted_slots[i];
        uint32_t le = (uint32_t)topk_ids[sl] - e_start;
        bool is_odd = (odd_N > 0u && ((le & 1u) != 0u));
        uint32_t e_N = is_odd ? odd_N : N;
        if (n_blk * 128u >= e_N) return;
        uint32_t e_idx = (odd_N > 0u) ? (le >> 1) : le;
        d_suh_ptr = (is_odd ? d_suh_odd : d_suh) + (size_t)e_idx * e_N + col;
        use_clamp = clamp;
    }
    size_t row_off = (size_t)sl * out_N;
    float4 ag = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 au = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0; s < sk; ++s) {
        size_t off = (size_t)s * sk_stride_elems + row_off;
        float4 vg = reinterpret_cast<const float4*>(sk_g + off)[n4];
        float4 vu = reinterpret_cast<const float4*>(sk_u + off)[n4];
        ag.x += vg.x; ag.y += vg.y; ag.z += vg.z; ag.w += vg.w;
        au.x += vu.x; au.y += vu.y; au.z += vu.z; au.w += vu.w;
    }
    float4 ds = load_h4_as_f4(d_suh_ptr);
    float o0 = swiglu_elem(ag.x, au.x, use_clamp) * ds.x;
    float o1 = swiglu_elem(ag.y, au.y, use_clamp) * ds.y;
    float o2 = swiglu_elem(ag.z, au.z, use_clamp) * ds.z;
    float o3 = swiglu_elem(ag.w, au.w, use_clamp) * ds.w;
    warp_fwht128_f4(o0, o1, o2, o3, (int)lane);
    store_f4_as_h4(out_xh_f16 + row_off + col, o0, o1, o2, o3);
}

template <int B>
__device__ __forceinline__ void moe_proj_4w_ksplit_body(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ w_ptr,
    const uint16_t* __restrict__ svh_ptr,
    float* __restrict__ sk_out,
    const int32_t* __restrict__ sorted_slots,
    bool is_shexp, uint32_t routed_slots, int32_t s_begin, int32_t M_e,
    uint32_t n_blk, uint32_t sk_id, uint32_t N, uint32_t K, size_t sk_stride_elems,
    uint32_t w_tk0, uint32_t w_tk1,
    uint32_t* my_w, float (&red_smem)[4][8][128], uint32_t out_N = 0u) {
    if (out_N == 0u) out_N = N;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    uint32_t tiles_n = N >> 4;
    constexpr uint32_t tile_words = (uint32_t)(B * 4);
    constexpr uint32_t blk_int4 = 8u * (uint32_t)B;
    constexpr uint32_t N_PASS = (blk_int4 + 31u) >> 5;
    size_t k_stride_int4 = ((size_t)tiles_n * tile_words) >> 2;
    int4* my_w4 = reinterpret_cast<int4*>(my_w);

    for (int32_t m_base = 0; m_base < M_e; m_base += 8) {
        int32_t chunk_m = min(8, M_e - m_base);
        int32_t sl0 = (gid < (uint32_t)chunk_m)
            ? (is_shexp ? (int32_t)(routed_slots + (uint32_t)m_base + gid) : sorted_slots[s_begin + m_base + (int32_t)gid])
            : -1;

        float c0[8][2];
        float c1[8][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            c0[nt][0] = 0.0f; c0[nt][1] = 0.0f;
            c1[nt][0] = 0.0f; c1[nt][1] = 0.0f;
        }

        if (w_tk0 < w_tk1) {
            const int4* g_ptr = reinterpret_cast<const int4*>(w_ptr + ((size_t)w_tk0 * tiles_n + n_blk * 8u) * tile_words);
            int4 cur[N_PASS];
            #pragma unroll
            for (uint32_t p = 0; p < N_PASS; ++p) {
                uint32_t idx4 = p * 32u + lane;
                if (idx4 < blk_int4) cur[p] = ld_trellis_int4(g_ptr + idx4);
            }
            for (uint32_t tk = w_tk0; tk < w_tk1; ++tk) {
                #pragma unroll
                for (uint32_t p = 0; p < N_PASS; ++p) {
                    uint32_t idx4 = p * 32u + lane;
                    if (idx4 < blk_int4) my_w4[idx4] = cur[p];
                }
                __syncwarp();
                g_ptr += k_stride_int4;
                if (tk + 1u < w_tk1) {
                    #pragma unroll
                    for (uint32_t p = 0; p < N_PASS; ++p) {
                        uint32_t idx4 = p * 32u + lane;
                        if (idx4 < blk_int4) cur[p] = ld_trellis_int4(g_ptr + idx4);
                    }
                }
                uint32_t kbase = tk << 4;
                uint32_t a0 = 0u, a2 = 0u;
                if (sl0 >= 0) {
                    const __half* xp0 = xh + (size_t)sl0 * K + kbase;
                    a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                    a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
                }
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t* tp = my_w + (uint32_t)nt * tile_words;
                    uint32_t b00, b01, b10, b11;
                    dq4_mul1_h2_smem<B>(tp, t_off0, b00, b01);
                    dq4_mul1_h2_smem<B>(tp, t_off1, b10, b11);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    mma_m16n8k16_f32_f16(c0[nt][0], c0[nt][1], d0, d1, a0, 0u, a2, 0u, b00, b01);
                    mma_m16n8k16_f32_f16(c1[nt][0], c1[nt][1], d2, d3, a0, 0u, a2, 0u, b10, b11);
                }
                __syncwarp();
            }
        }

        __syncthreads();
        if (gid < (uint32_t)chunk_m) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t n_off = (uint32_t)nt * 16u;
                red_smem[warp][gid][n_off + tid * 2u + 0u] = c0[nt][0];
                red_smem[warp][gid][n_off + tid * 2u + 1u] = c0[nt][1];
                red_smem[warp][gid][n_off + 8u + tid * 2u + 0u] = c1[nt][0];
                red_smem[warp][gid][n_off + 8u + tid * 2u + 1u] = c1[nt][1];
            }
        }
        __syncthreads();

        uint32_t idx = lane * 4u;
        float4 sv = load_h4_as_f4(svh_ptr);
        for (int32_t r = (int32_t)warp; r < chunk_m; r += 4) {
            int32_t sl = is_shexp ? (int32_t)(routed_slots + (uint32_t)(m_base + r)) : sorted_slots[s_begin + m_base + r];
            float v0 = (red_smem[0][r][idx + 0u] + red_smem[1][r][idx + 0u]) + (red_smem[2][r][idx + 0u] + red_smem[3][r][idx + 0u]);
            float v1 = (red_smem[0][r][idx + 1u] + red_smem[1][r][idx + 1u]) + (red_smem[2][r][idx + 1u] + red_smem[3][r][idx + 1u]);
            float v2 = (red_smem[0][r][idx + 2u] + red_smem[1][r][idx + 2u]) + (red_smem[2][r][idx + 2u] + red_smem[3][r][idx + 2u]);
            float v3 = (red_smem[0][r][idx + 3u] + red_smem[1][r][idx + 3u]) + (red_smem[2][r][idx + 3u] + red_smem[3][r][idx + 3u]);
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            v0 *= sv.x; v1 *= sv.y; v2 *= sv.z; v3 *= sv.w;
            float* dst = sk_out + (size_t)sk_id * sk_stride_elems + (size_t)sl * out_N + n_blk * 128u + idx;
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        }
        if (m_base + 8 < M_e) __syncthreads();
    }
}

template <int BITS, int SHEXP_BITS = 0>
__global__ __launch_bounds__(128, 4) void k_exl3_moe_proj_4w_ksplit(
    const __half* __restrict__ xh_g, const __half* __restrict__ xh_u,
    const uint8_t* __restrict__ g_bytes, const uint16_t* __restrict__ g_svh, uint32_t g_stride,
    const uint8_t* __restrict__ u_bytes, const uint16_t* __restrict__ u_svh, uint32_t u_stride,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ sk_g, float* __restrict__ sk_u,
    uint32_t N, uint32_t K, uint32_t split_k, size_t sk_stride_elems,
    const uint8_t* __restrict__ shexp_g_bytes = nullptr, const uint16_t* __restrict__ shexp_g_svh = nullptr,
    const uint8_t* __restrict__ shexp_u_bytes = nullptr, const uint16_t* __restrict__ shexp_u_svh = nullptr,
    uint32_t T_shexp = 0u, uint32_t routed_slots = 0u,
    const uint8_t* __restrict__ g_bytes_odd = nullptr, const uint16_t* __restrict__ g_svh_odd = nullptr, uint32_t g_stride_odd = 0u,
    const uint8_t* __restrict__ u_bytes_odd = nullptr, const uint16_t* __restrict__ u_svh_odd = nullptr, uint32_t u_stride_odd = 0u,
    uint32_t odd_N = 0u) {
    uint32_t n_blk = blockIdx.x;
    uint32_t a_idx = blockIdx.y >> 1;
    uint32_t mat = blockIdx.y & 1u;
    uint32_t sk_id = blockIdx.z;

    uint32_t tiles_k = K >> 4;
    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t cta_tk0 = sk_id * tk_per;
    uint32_t cta_tk1 = min(tiles_k, cta_tk0 + tk_per);
    if (cta_tk0 >= cta_tk1) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t cta_ntk = cta_tk1 - cta_tk0;
    uint32_t w_per = (cta_ntk + 3u) >> 2;
    uint32_t w_tk0 = cta_tk0 + warp * w_per;
    uint32_t w_tk1 = min(cta_tk1, w_tk0 + w_per);

    constexpr int MAX_B = (SHEXP_BITS > BITS) ? SHEXP_BITS : BITS;
    __shared__ union {
        alignas(16) uint32_t w_smem[4][8 * MAX_B * 4];
        float red_smem[4][8][128];
    } sm;

    const __half* xh = (mat == 0u) ? xh_g : xh_u;
    float* sk_out = (mat == 0u) ? sk_g : sk_u;

    if constexpr (SHEXP_BITS > 0) {
        if (a_idx == 0u) {
            if (T_shexp == 0u) return;
            const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(mat == 0u ? shexp_g_bytes : shexp_u_bytes);
            const uint16_t* svh_ptr = (mat == 0u ? shexp_g_svh : shexp_u_svh) + n_blk * 128u + lane * 4u;
            moe_proj_4w_ksplit_body<SHEXP_BITS>(
                xh, w_ptr, svh_ptr, sk_out, sorted_slots,
                true, routed_slots, 0, (int32_t)T_shexp,
                n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem);
            return;
        }
        a_idx -= 1u;
    }

    if ((int32_t)a_idx >= num_active[0]) return;
    uint32_t le = (uint32_t)active_exps[a_idx];
    bool is_odd = (odd_N > 0u && ((le & 1u) != 0u));
    uint32_t e_N = is_odd ? odd_N : N;
    if (n_blk * 128u >= e_N) return;
    uint32_t out_N = (odd_N > 0u) ? max(N, odd_N) : N;
    uint32_t e_idx = (odd_N > 0u) ? (le >> 1) : le;
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    if (M_e <= 0) return;

    const uint8_t* gb_use = is_odd ? g_bytes_odd : g_bytes;
    const uint8_t* ub_use = is_odd ? u_bytes_odd : u_bytes;
    uint32_t gs_use = is_odd ? g_stride_odd : g_stride;
    uint32_t us_use = is_odd ? u_stride_odd : u_stride;
    const uint16_t* gsv_use = is_odd ? g_svh_odd : g_svh;
    const uint16_t* usv_use = is_odd ? u_svh_odd : u_svh;
    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>((mat == 0u ? gb_use : ub_use) + (size_t)e_idx * (mat == 0u ? gs_use : us_use));
    const uint16_t* svh_ptr = (mat == 0u ? gsv_use : usv_use) + (size_t)e_idx * e_N + n_blk * 128u + lane * 4u;
    moe_proj_4w_ksplit_body<BITS>(
        xh, w_ptr, svh_ptr, sk_out, sorted_slots,
        false, routed_slots, s_begin, M_e,
        n_blk, sk_id, e_N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, out_N);
}

__global__ __launch_bounds__(128, 4) void k_exl3_moe_proj_4w_ksplit_mixed(
    const __half* __restrict__ xh_g, const __half* __restrict__ xh_u,
    const uint8_t* __restrict__ g_bytes, const uint16_t* __restrict__ g_svh,
    const uint8_t* __restrict__ g_exp_bits_x2, const uint64_t* __restrict__ g_exp_offsets_b,
    const uint8_t* __restrict__ u_bytes, const uint16_t* __restrict__ u_svh,
    const uint8_t* __restrict__ u_exp_bits_x2, const uint64_t* __restrict__ u_exp_offsets_b,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ sk_g, float* __restrict__ sk_u,
    uint32_t N, uint32_t K, uint32_t split_k, size_t sk_stride_elems) {
    uint32_t n_blk = blockIdx.x;
    uint32_t a_idx = blockIdx.y >> 1;
    uint32_t mat = blockIdx.y & 1u;
    uint32_t sk_id = blockIdx.z;

    if ((int32_t)a_idx >= num_active[0]) return;
    if (n_blk * 128u >= N) return;

    uint32_t tiles_k = K >> 4;
    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t cta_tk0 = sk_id * tk_per;
    uint32_t cta_tk1 = min(tiles_k, cta_tk0 + tk_per);
    if (cta_tk0 >= cta_tk1) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t cta_ntk = cta_tk1 - cta_tk0;
    uint32_t w_per = (cta_ntk + 3u) >> 2;
    uint32_t w_tk0 = cta_tk0 + warp * w_per;
    uint32_t w_tk1 = min(cta_tk1, w_tk0 + w_per);

    __shared__ union {
        alignas(16) uint32_t w_smem[4][8 * 16 * 4];
        float red_smem[4][8][128];
    } sm;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    if (M_e <= 0) return;

    uint32_t le = (uint32_t)active_exps[a_idx];
    const uint32_t bx2 = (uint32_t)(mat == 0u ? g_exp_bits_x2[le] : u_exp_bits_x2[le]);
    const uint8_t* base_bytes = (mat == 0u ? g_bytes : u_bytes);
    const uint64_t* off_arr = (mat == 0u ? g_exp_offsets_b : u_exp_offsets_b);
    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(base_bytes + (size_t)off_arr[le]);
    const uint16_t* svh_ptr = (mat == 0u ? g_svh : u_svh) + (size_t)le * N + n_blk * 128u + lane * 4u;
    const __half* xh = (mat == 0u) ? xh_g : xh_u;
    float* sk_out = (mat == 0u) ? sk_g : sk_u;
    switch (bx2) {
        case 2u:  moe_proj_4w_ksplit_body<2>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 3u:  moe_proj_4w_ksplit_body<3>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 4u:  moe_proj_4w_ksplit_body<4>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 5u:  moe_proj_4w_ksplit_body<5>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 6u:  moe_proj_4w_ksplit_body<6>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 7u:  moe_proj_4w_ksplit_body<7>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 8u:  moe_proj_4w_ksplit_body<8>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 9u:  moe_proj_4w_ksplit_body<9>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 10u: moe_proj_4w_ksplit_body<10>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 11u: moe_proj_4w_ksplit_body<11>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 12u: moe_proj_4w_ksplit_body<12>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 13u: moe_proj_4w_ksplit_body<13>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 14u: moe_proj_4w_ksplit_body<14>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 15u: moe_proj_4w_ksplit_body<15>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        case 16u: moe_proj_4w_ksplit_body<16>(xh, w_ptr, svh_ptr, sk_out, sorted_slots, false, 0u, s_begin, M_e, n_blk, sk_id, N, K, sk_stride_elems, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, N); break;
        default: break;
    }
}

template <int B>
__device__ __forceinline__ void moe_down_4w_ksplit_body(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ d_ptr,
    const uint16_t* __restrict__ svh_ptr,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ out_hidden,
    bool is_shexp, uint32_t routed_slots, int32_t s_begin, int32_t M_e,
    uint32_t top_k, uint32_t n_blk, uint32_t N, uint32_t K,
    uint32_t w_tk0, uint32_t w_tk1,
    uint32_t* my_w, float (&red_smem)[4][8][128],
    bool sorted_xh = false) {
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    uint32_t tiles_n = N >> 4;
    constexpr uint32_t tile_words = (uint32_t)(B * 4);
    constexpr uint32_t blk_int4 = 8u * (uint32_t)B;
    constexpr uint32_t N_PASS = (blk_int4 + 31u) >> 5;
    size_t k_stride_int4 = ((size_t)tiles_n * tile_words) >> 2;
    int4* my_w4 = reinterpret_cast<int4*>(my_w);

    for (int32_t m_base = 0; m_base < M_e; m_base += 8) {
        int32_t chunk_m = min(8, M_e - m_base);
        int32_t sl0 = (gid < (uint32_t)chunk_m)
            ? (is_shexp ? (int32_t)(routed_slots + (uint32_t)m_base + gid)
                        : (sorted_xh ? (s_begin + m_base + (int32_t)gid)
                                     : sorted_slots[s_begin + m_base + (int32_t)gid]))
            : -1;

        float c0[8][2];
        float c1[8][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            c0[nt][0] = 0.0f; c0[nt][1] = 0.0f;
            c1[nt][0] = 0.0f; c1[nt][1] = 0.0f;
        }

        if (w_tk0 < w_tk1) {
            const int4* g_ptr = reinterpret_cast<const int4*>(d_ptr + ((size_t)w_tk0 * tiles_n + n_blk * 8u) * tile_words);
            int4 cur[N_PASS];
            #pragma unroll
            for (uint32_t p = 0; p < N_PASS; ++p) {
                uint32_t idx4 = p * 32u + lane;
                if (idx4 < blk_int4) cur[p] = ld_trellis_int4(g_ptr + idx4);
            }
            for (uint32_t tk = w_tk0; tk < w_tk1; ++tk) {
                #pragma unroll
                for (uint32_t p = 0; p < N_PASS; ++p) {
                    uint32_t idx4 = p * 32u + lane;
                    if (idx4 < blk_int4) my_w4[idx4] = cur[p];
                }
                __syncwarp();
                g_ptr += k_stride_int4;
                if (tk + 1u < w_tk1) {
                    #pragma unroll
                    for (uint32_t p = 0; p < N_PASS; ++p) {
                        uint32_t idx4 = p * 32u + lane;
                        if (idx4 < blk_int4) cur[p] = ld_trellis_int4(g_ptr + idx4);
                    }
                }
                uint32_t kbase = tk << 4;
                uint32_t a0 = 0u, a2 = 0u;
                if (sl0 >= 0) {
                    const __half* xp0 = xh + (size_t)sl0 * K + kbase;
                    a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                    a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
                }
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t* tp = my_w + (uint32_t)nt * tile_words;
                    uint32_t b00, b01, b10, b11;
                    dq4_mul1_h2_smem<B>(tp, t_off0, b00, b01);
                    dq4_mul1_h2_smem<B>(tp, t_off1, b10, b11);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    mma_m16n8k16_f32_f16(c0[nt][0], c0[nt][1], d0, d1, a0, 0u, a2, 0u, b00, b01);
                    mma_m16n8k16_f32_f16(c1[nt][0], c1[nt][1], d2, d3, a0, 0u, a2, 0u, b10, b11);
                }
                __syncwarp();
            }
        }

        __syncthreads();
        if (gid < (uint32_t)chunk_m) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t n_off = (uint32_t)nt * 16u;
                red_smem[warp][gid][n_off + tid * 2u + 0u] = c0[nt][0];
                red_smem[warp][gid][n_off + tid * 2u + 1u] = c0[nt][1];
                red_smem[warp][gid][n_off + 8u + tid * 2u + 0u] = c1[nt][0];
                red_smem[warp][gid][n_off + 8u + tid * 2u + 1u] = c1[nt][1];
            }
        }
        __syncthreads();

        uint32_t idx = lane * 4u;
        float4 sv = load_h4_as_f4(svh_ptr);
        for (int32_t r = (int32_t)warp; r < chunk_m; r += 4) {
            uint32_t tok;
            float rw;
            if (is_shexp) {
                tok = (uint32_t)(m_base + r);
                rw = 1.0f;
            } else {
                int32_t sl = sorted_slots[s_begin + m_base + r];
                tok = (uint32_t)sl / top_k;
                rw = topk_w[sl];
            }
            float v0 = (red_smem[0][r][idx + 0u] + red_smem[1][r][idx + 0u]) + (red_smem[2][r][idx + 0u] + red_smem[3][r][idx + 0u]);
            float v1 = (red_smem[0][r][idx + 1u] + red_smem[1][r][idx + 1u]) + (red_smem[2][r][idx + 1u] + red_smem[3][r][idx + 1u]);
            float v2 = (red_smem[0][r][idx + 2u] + red_smem[1][r][idx + 2u]) + (red_smem[2][r][idx + 2u] + red_smem[3][r][idx + 2u]);
            float v3 = (red_smem[0][r][idx + 3u] + red_smem[1][r][idx + 3u]) + (red_smem[2][r][idx + 3u] + red_smem[3][r][idx + 3u]);
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            float* dst = out_hidden + (size_t)tok * N + n_blk * 128u + idx;
            atomicAdd(dst + 0u, v0 * sv.x * rw);
            atomicAdd(dst + 1u, v1 * sv.y * rw);
            atomicAdd(dst + 2u, v2 * sv.z * rw);
            atomicAdd(dst + 3u, v3 * sv.w * rw);
        }
        if (m_base + 8 < M_e) __syncthreads();
    }
}

template <int BITS, int SHEXP_BITS = 0>
__global__ __launch_bounds__(128, 4) void k_exl3_moe_down_4w_ksplit(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ d_bytes, const uint16_t* __restrict__ d_svh, uint32_t d_stride,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ out_hidden,
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t split_k,
    const uint8_t* __restrict__ shexp_d_bytes = nullptr, const uint16_t* __restrict__ shexp_d_svh = nullptr,
    uint32_t T_shexp = 0u, uint32_t routed_slots = 0u,
    const uint8_t* __restrict__ d_bytes_odd = nullptr, uint32_t d_stride_odd = 0u, uint32_t odd_K = 0u) {
    uint32_t n_blk = blockIdx.x;
    uint32_t a_idx = blockIdx.y;
    uint32_t sk_id = blockIdx.z;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    constexpr int MAX_B = (SHEXP_BITS > BITS) ? SHEXP_BITS : BITS;
    __shared__ union {
        alignas(16) uint32_t w_smem[4][8 * MAX_B * 4];
        float red_smem[4][8][128];
    } sm;

    if constexpr (SHEXP_BITS > 0) {
        if (a_idx == 0u) {
            if (T_shexp == 0u) return;
            uint32_t tiles_k = K >> 4;
            uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
            uint32_t cta_tk0 = sk_id * tk_per;
            uint32_t cta_tk1 = min(tiles_k, cta_tk0 + tk_per);
            if (cta_tk0 >= cta_tk1) return;
            uint32_t cta_ntk = cta_tk1 - cta_tk0;
            uint32_t w_per = (cta_ntk + 3u) >> 2;
            uint32_t w_tk0 = cta_tk0 + warp * w_per;
            uint32_t w_tk1 = min(cta_tk1, w_tk0 + w_per);
            const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(shexp_d_bytes);
            const uint16_t* svh_ptr = shexp_d_svh + n_blk * 128u + lane * 4u;
            moe_down_4w_ksplit_body<SHEXP_BITS>(
                xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden,
                true, routed_slots, 0, (int32_t)T_shexp,
                top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem);
            return;
        }
        a_idx -= 1u;
    }

    if ((int32_t)a_idx >= num_active[0]) return;
    uint32_t le = (uint32_t)active_exps[a_idx];
    bool is_odd = (odd_K > 0u && ((le & 1u) != 0u));
    uint32_t e_K = is_odd ? odd_K : K;
    uint32_t xh_K = (odd_K > 0u) ? max(K, odd_K) : K;
    uint32_t e_idx = (odd_K > 0u) ? (le >> 1) : le;
    uint32_t tiles_k = e_K >> 4;
    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t cta_tk0 = sk_id * tk_per;
    uint32_t cta_tk1 = min(tiles_k, cta_tk0 + tk_per);
    if (cta_tk0 >= cta_tk1) return;
    uint32_t cta_ntk = cta_tk1 - cta_tk0;
    uint32_t w_per = (cta_ntk + 3u) >> 2;
    uint32_t w_tk0 = cta_tk0 + warp * w_per;
    uint32_t w_tk1 = min(cta_tk1, w_tk0 + w_per);
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    if (M_e <= 0) return;

    const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(
        is_odd ? (d_bytes_odd + (size_t)e_idx * d_stride_odd) : (d_bytes + (size_t)e_idx * d_stride));
    const uint16_t* svh_ptr = d_svh + (size_t)le * N + n_blk * 128u + lane * 4u;
    moe_down_4w_ksplit_body<BITS>(
        xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden,
        false, routed_slots, s_begin, M_e,
        top_k, n_blk, N, xh_K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem);
}

__global__ __launch_bounds__(128, 4) void k_exl3_moe_down_4w_ksplit_mixed(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ d_bytes, const uint16_t* __restrict__ d_svh,
    const uint8_t* __restrict__ exp_bits_x2, const uint64_t* __restrict__ exp_offsets_b,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ out_hidden,
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t split_k,
    bool sorted_xh = false,
    const uint32_t* __restrict__ exp_inter = nullptr) {
    uint32_t n_blk = blockIdx.x;
    uint32_t a_idx = blockIdx.y;
    uint32_t sk_id = blockIdx.z;
    if ((int32_t)a_idx >= num_active[0]) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    __shared__ union {
        alignas(16) uint32_t w_smem[4][8 * 16 * 4];
        float red_smem[4][8][128];
    } sm;

    uint32_t le = (uint32_t)active_exps[a_idx];
    uint32_t K_e = exp_inter ? exp_inter[le] : K;
    uint32_t tiles_k = K_e >> 4;
    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t cta_tk0 = sk_id * tk_per;
    uint32_t cta_tk1 = min(tiles_k, cta_tk0 + tk_per);
    if (cta_tk0 >= cta_tk1) return;
    uint32_t cta_ntk = cta_tk1 - cta_tk0;
    uint32_t w_per = (cta_ntk + 3u) >> 2;
    uint32_t w_tk0 = cta_tk0 + warp * w_per;
    uint32_t w_tk1 = min(cta_tk1, w_tk0 + w_per);
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    if (M_e <= 0) return;

    const uint32_t bx2 = (uint32_t)exp_bits_x2[le];
    const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(d_bytes + (size_t)exp_offsets_b[le]);
    const uint16_t* svh_ptr = d_svh + (size_t)le * N + n_blk * 128u + lane * 4u;
    switch (bx2) {
        case 2u:  moe_down_4w_ksplit_body<2>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 3u:  moe_down_4w_ksplit_body<3>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 4u:  moe_down_4w_ksplit_body<4>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 5u:  moe_down_4w_ksplit_body<5>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 6u:  moe_down_4w_ksplit_body<6>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 7u:  moe_down_4w_ksplit_body<7>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 8u:  moe_down_4w_ksplit_body<8>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 9u:  moe_down_4w_ksplit_body<9>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 10u: moe_down_4w_ksplit_body<10>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 11u: moe_down_4w_ksplit_body<11>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 12u: moe_down_4w_ksplit_body<12>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 13u: moe_down_4w_ksplit_body<13>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 14u: moe_down_4w_ksplit_body<14>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 15u: moe_down_4w_ksplit_body<15>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        case 16u: moe_down_4w_ksplit_body<16>(xh, d_ptr, svh_ptr, topk_w, sorted_slots, out_hidden, false, 0u, s_begin, M_e, top_k, n_blk, N, K, w_tk0, w_tk1, sm.w_smem[warp], sm.red_smem, sorted_xh); break;
        default: break;
    }
}

template <int BITS_G, int BITS_U, bool M_LE_8 = false, bool SPLIT_K = false>
__global__ __launch_bounds__(256, 4) void k_exl3_moe_gate_up_grouped_mma(
    const __half* __restrict__ xh_g, const __half* __restrict__ xh_u,
    const uint8_t* __restrict__ g_bytes, const uint16_t* __restrict__ g_svh, uint32_t g_stride,
    const uint8_t* __restrict__ u_bytes, const uint16_t* __restrict__ u_svh, uint32_t u_stride,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ out_act,
    uint32_t N, uint32_t K, float clamp,
    uint32_t split_k = 1u, float* __restrict__ sk_g = nullptr, float* __restrict__ sk_u = nullptr, size_t sk_stride_elems = 0u,
    const uint16_t* __restrict__ d_suh = nullptr) {
    uint32_t n_blk = blockIdx.x;
    uint32_t a_idx = blockIdx.y;
    if ((int32_t)a_idx >= num_active[0]) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n) return;

    uint32_t tk_start = 0u;
    uint32_t tk_end = tiles_k;
    uint32_t sk_id = 0u;
    if constexpr (SPLIT_K) {
        sk_id = blockIdx.z;
        uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
        tk_start = sk_id * tk_per;
        tk_end = min(tiles_k, tk_start + tk_per);
        if (tk_start >= tk_end) return;
    }

    uint32_t le = (uint32_t)active_exps[a_idx];
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    if (M_e <= 0) return;

    const uint32_t* g_ptr = reinterpret_cast<const uint32_t*>(g_bytes + (size_t)le * g_stride);
    const uint32_t* u_ptr = reinterpret_cast<const uint32_t*>(u_bytes + (size_t)le * u_stride);

    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t g_words = (size_t)BITS_G * 4u;
    constexpr size_t u_words = (size_t)BITS_U * 4u;

    constexpr uint32_t SM_ROWS = M_LE_8 ? 8u : 16u;
    __shared__ float smem[SM_ROWS][128];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (tk_start >= tk_end) return;
    __shared__ alignas(16) uint32_t g_smem[3][8 * BITS_G * 4];
    __shared__ alignas(16) uint32_t u_smem[3][8 * BITS_U * 4];
    constexpr uint32_t total_g_int4 = 8u * (uint32_t)BITS_G;
    constexpr uint32_t total_u_int4 = 8u * (uint32_t)BITS_U;
    size_t gk_stride_int4 = ((size_t)tiles_n * g_words) >> 2;
    size_t uk_stride_int4 = ((size_t)tiles_n * u_words) >> 2;
    const int4* g_base = reinterpret_cast<const int4*>(g_ptr + ((size_t)tk_start * tiles_n + n_blk * 8u) * g_words);
    const int4* u_base = reinterpret_cast<const int4*>(u_ptr + ((size_t)tk_start * tiles_n + n_blk * 8u) * u_words);
    uint32_t tid_lin = threadIdx.x;
    bool do_g_load = (tid_lin < total_g_int4);
    bool do_u_load = (tid_lin >= 128u && (tid_lin - 128u) < total_u_int4);
    uint32_t u_tid = tid_lin - 128u;
#else
    constexpr int max_bits = (BITS_G > BITS_U) ? BITS_G : BITS_U;
    __shared__ uint32_t b_smem[8][max_bits * 4];
    uint32_t* my_b = b_smem[warp];
#endif

    uint32_t n_off = warp * 16u;
    uint32_t idx = lane * 4u;
    uint32_t n0 = n_blk * 128u + idx;
    const uint16_t* gs = g_svh + (size_t)le * N + n0;
    const uint16_t* us = u_svh + (size_t)le * N + n0;

    for (int32_t m_base = 0; m_base < M_e; m_base += (int32_t)SM_ROWS) {
        int32_t chunk_m = min((int32_t)SM_ROWS, M_e - m_base);
        int32_t sl0 = (gid < (uint32_t)chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)gid] : -1;
        int32_t sl1 = (!M_LE_8 && (gid + 8u < (uint32_t)chunk_m)) ? sorted_slots[s_begin + m_base + (int32_t)(gid + 8u)] : -1;

        float gc00 = 0.0f, gc01 = 0.0f, gc02 = 0.0f, gc03 = 0.0f;
        float gc10 = 0.0f, gc11 = 0.0f, gc12 = 0.0f, gc13 = 0.0f;
        float uc00 = 0.0f, uc01 = 0.0f, uc02 = 0.0f, uc03 = 0.0f;
        float uc10 = 0.0f, uc11 = 0.0f, uc12 = 0.0f, uc13 = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (do_g_load) cp_async_cg_16(&g_smem[0][tid_lin * 4u], g_base + tid_lin);
        if (do_u_load) cp_async_cg_16(&u_smem[0][u_tid * 4u], u_base + u_tid);
        cp_async_commit();
        if (tk_start + 1u < tk_end) {
            if (do_g_load) cp_async_cg_16(&g_smem[1][tid_lin * 4u], g_base + gk_stride_int4 + tid_lin);
            if (do_u_load) cp_async_cg_16(&u_smem[1][u_tid * 4u], u_base + uk_stride_int4 + u_tid);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();

        uint32_t stage = 0u;
        uint32_t wr_stage = 2u;
        const int4* g_pref = g_base + 2u * gk_stride_int4;
        const int4* u_pref = u_base + 2u * uk_stride_int4;
        for (uint32_t tk = tk_start; tk < tk_end; ++tk, g_pref += gk_stride_int4, u_pref += uk_stride_int4) {
            if (tk + 2u < tk_end) {
                if (do_g_load) cp_async_cg_16(&g_smem[wr_stage][tid_lin * 4u], g_pref + tid_lin);
                if (do_u_load) cp_async_cg_16(&u_smem[wr_stage][u_tid * 4u], u_pref + u_tid);
            }
            cp_async_commit();

            const uint32_t* my_g = &g_smem[stage][warp * g_words];
            const uint32_t* my_u = &u_smem[stage][warp * u_words];
            uint32_t gb00, gb01, gb10, gb11;
            uint32_t ub00, ub01, ub10, ub11;
            dq4_mul1_h2_smem<BITS_G>(my_g, t_off0, gb00, gb01);
            dq4_mul1_h2_smem<BITS_G>(my_g, t_off1, gb10, gb11);
            dq4_mul1_h2_smem<BITS_U>(my_u, t_off0, ub00, ub01);
            dq4_mul1_h2_smem<BITS_U>(my_u, t_off1, ub10, ub11);

            uint32_t kbase = tk << 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (sl0 >= 0) {
                const __half* xp0 = xh_g + (size_t)sl0 * K + kbase;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
            }
            if constexpr (!M_LE_8) {
                if (sl1 >= 0) {
                    const __half* xp1 = xh_g + (size_t)sl1 * K + kbase;
                    a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                    a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
                }
            }
            mma_m16n8k16_f32_f16(gc00, gc01, gc02, gc03, a0, a1, a2, a3, gb00, gb01);
            mma_m16n8k16_f32_f16(gc10, gc11, gc12, gc13, a0, a1, a2, a3, gb10, gb11);

            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if (sl0 >= 0) {
                const __half* xp0 = xh_u + (size_t)sl0 * K + kbase;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
            }
            if constexpr (!M_LE_8) {
                if (sl1 >= 0) {
                    const __half* xp1 = xh_u + (size_t)sl1 * K + kbase;
                    a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                    a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
                }
            }
            mma_m16n8k16_f32_f16(uc00, uc01, uc02, uc03, a0, a1, a2, a3, ub00, ub01);
            mma_m16n8k16_f32_f16(uc10, uc11, uc12, uc13, a0, a1, a2, a3, ub10, ub11);

            cp_async_wait<1>();
            __syncthreads();
            wr_stage = stage;
            stage = (stage == 2u) ? 0u : (stage + 1u);
        }
        cp_async_wait<0>();
#else
        int4 cur_g{};
        if (tk_start < tk_end && lane < (uint32_t)BITS_G) {
            cur_g = ld_trellis_int4(reinterpret_cast<const int4*>(g_ptr + ((size_t)tk_start * tiles_n + tn) * g_words) + lane);
        }
        for (uint32_t tk = tk_start; tk < tk_end; ++tk) {
            if (tk + 3u < tk_end) {
                size_t pf_idx = (size_t)(tk + 3u) * tiles_n + tn;
                prefetch_exl3_tile_l2<BITS_G>(g_ptr + pf_idx * g_words, lane);
                prefetch_exl3_tile_l2<BITS_U>(u_ptr + pf_idx * u_words, lane);
            }
            size_t tile_idx = (size_t)tk * tiles_n + tn;
            uint32_t kbase = tk << 4;

            if (lane < (uint32_t)BITS_G) {
                reinterpret_cast<int4*>(my_b)[lane] = cur_g;
            }
            __syncwarp();
            int4 cur_u{};
            if (lane < (uint32_t)BITS_U) {
                cur_u = ld_trellis_int4(reinterpret_cast<const int4*>(u_ptr + tile_idx * u_words) + lane);
            }
            uint32_t b00, b01, b10, b11;
            dq4_mul1_h2_smem<BITS_G>(my_b, t_off0, b00, b01);
            dq4_mul1_h2_smem<BITS_G>(my_b, t_off1, b10, b11);
            __syncwarp();

            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (sl0 >= 0) {
                const __half* xp0 = xh_g + (size_t)sl0 * K + kbase;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
            }
            if constexpr (!M_LE_8) {
                if (sl1 >= 0) {
                    const __half* xp1 = xh_g + (size_t)sl1 * K + kbase;
                    a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                    a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
                }
            }
            mma_m16n8k16_f32_f16(gc00, gc01, gc02, gc03, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(gc10, gc11, gc12, gc13, a0, a1, a2, a3, b10, b11);

            if (lane < (uint32_t)BITS_U) {
                reinterpret_cast<int4*>(my_b)[lane] = cur_u;
            }
            __syncwarp();
            if (tk + 1u < tk_end && lane < (uint32_t)BITS_G) {
                size_t nxt_idx = (size_t)(tk + 1u) * tiles_n + tn;
                cur_g = ld_trellis_int4(reinterpret_cast<const int4*>(g_ptr + nxt_idx * g_words) + lane);
            }
            dq4_mul1_h2_smem<BITS_U>(my_b, t_off0, b00, b01);
            dq4_mul1_h2_smem<BITS_U>(my_b, t_off1, b10, b11);
            __syncwarp();

            a0 = 0u; a1 = 0u; a2 = 0u; a3 = 0u;
            if (sl0 >= 0) {
                const __half* xp0 = xh_u + (size_t)sl0 * K + kbase;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
            }
            if constexpr (!M_LE_8) {
                if (sl1 >= 0) {
                    const __half* xp1 = xh_u + (size_t)sl1 * K + kbase;
                    a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                    a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
                }
            }
            mma_m16n8k16_f32_f16(uc00, uc01, uc02, uc03, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(uc10, uc11, uc12, uc13, a0, a1, a2, a3, b10, b11);
        }
#endif

        smem[gid][n_off + tid * 2u] = gc00;
        smem[gid][n_off + tid * 2u + 1u] = gc01;
        smem[gid][n_off + 8u + tid * 2u] = gc10;
        smem[gid][n_off + 8u + tid * 2u + 1u] = gc11;
        if constexpr (!M_LE_8) {
            smem[gid + 8u][n_off + tid * 2u] = gc02;
            smem[gid + 8u][n_off + tid * 2u + 1u] = gc03;
            smem[gid + 8u][n_off + 8u + tid * 2u] = gc12;
            smem[gid + 8u][n_off + 8u + tid * 2u + 1u] = gc13;
        }
        __syncthreads();

        constexpr uint32_t R_MAX = M_LE_8 ? 1u : 2u;
        float gv[R_MAX][4];
        #pragma unroll
        for (uint32_t r = 0; r < R_MAX; ++r) {
            uint32_t rm = warp + r * 8u;
            if ((int32_t)rm < chunk_m) {
                float g0 = smem[rm][idx + 0u], g1 = smem[rm][idx + 1u], g2 = smem[rm][idx + 2u], g3 = smem[rm][idx + 3u];
                warp_fwht128_f4(g0, g1, g2, g3, (int)lane);
                gv[r][0] = g0 * half_bits_to_f32(gs[0]);
                gv[r][1] = g1 * half_bits_to_f32(gs[1]);
                gv[r][2] = g2 * half_bits_to_f32(gs[2]);
                gv[r][3] = g3 * half_bits_to_f32(gs[3]);
            }
        }
        __syncthreads();

        smem[gid][n_off + tid * 2u] = uc00;
        smem[gid][n_off + tid * 2u + 1u] = uc01;
        smem[gid][n_off + 8u + tid * 2u] = uc10;
        smem[gid][n_off + 8u + tid * 2u + 1u] = uc11;
        if constexpr (!M_LE_8) {
            smem[gid + 8u][n_off + tid * 2u] = uc02;
            smem[gid + 8u][n_off + tid * 2u + 1u] = uc03;
            smem[gid + 8u][n_off + 8u + tid * 2u] = uc12;
            smem[gid + 8u][n_off + 8u + tid * 2u + 1u] = uc13;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t r = 0; r < R_MAX; ++r) {
            uint32_t rm = warp + r * 8u;
            if ((int32_t)rm < chunk_m) {
                int32_t sl = sorted_slots[s_begin + m_base + (int32_t)rm];
                float u0 = smem[rm][idx + 0u], u1 = smem[rm][idx + 1u], u2 = smem[rm][idx + 2u], u3 = smem[rm][idx + 3u];
                warp_fwht128_f4(u0, u1, u2, u3, (int)lane);
                if constexpr (SPLIT_K) {
                    size_t off = (size_t)sk_id * sk_stride_elems + (size_t)sl * N + n0;
                    *reinterpret_cast<float4*>(sk_g + off) = make_float4(gv[r][0], gv[r][1], gv[r][2], gv[r][3]);
                    *reinterpret_cast<float4*>(sk_u + off) = make_float4(
                        u0 * half_bits_to_f32(us[0]), u1 * half_bits_to_f32(us[1]),
                        u2 * half_bits_to_f32(us[2]), u3 * half_bits_to_f32(us[3]));
                } else {
                    float o0 = swiglu_elem(gv[r][0], u0 * half_bits_to_f32(us[0]), clamp);
                    float o1 = swiglu_elem(gv[r][1], u1 * half_bits_to_f32(us[1]), clamp);
                    float o2 = swiglu_elem(gv[r][2], u2 * half_bits_to_f32(us[2]), clamp);
                    float o3 = swiglu_elem(gv[r][3], u3 * half_bits_to_f32(us[3]), clamp);
                    if (d_suh != nullptr) {
                        float4 dsv = load_h4_as_f4(d_suh + (size_t)le * N + n0);
                        float v0 = o0 * dsv.x;
                        float v1 = o1 * dsv.y;
                        float v2 = o2 * dsv.z;
                        float v3 = o3 * dsv.w;
                        warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
                        store_f4_as_h4(reinterpret_cast<__half*>(out_act) + (size_t)sl * N + n0, v0, v1, v2, v3);
                    } else {
                        float* oa = out_act + (size_t)sl * N + n0;
                        *reinterpret_cast<float4*>(oa) = make_float4(o0, o1, o2, o3);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int BITS, bool M_LE_8 = false>
__global__ __launch_bounds__(256, 4) void k_exl3_moe_down_grouped_mma(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ d_bytes, const uint16_t* __restrict__ d_svh, uint32_t d_stride,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    float* __restrict__ out_hidden,
    uint32_t top_k, uint32_t N, uint32_t K, uint32_t split_k,
    bool sorted_xh = false) {
    uint32_t n_blk = blockIdx.x;
    uint32_t a_idx = blockIdx.y;
    uint32_t sk_id = blockIdx.z;
    if ((int32_t)a_idx >= num_active[0]) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t tn = n_blk * 8u + warp;
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (tn >= tiles_n) return;

    uint32_t tk_per = (tiles_k + split_k - 1u) / split_k;
    uint32_t tk_start = sk_id * tk_per;
    uint32_t tk_end = min(tiles_k, tk_start + tk_per);
    if (tk_start >= tk_end) return;

    uint32_t le = (uint32_t)active_exps[a_idx];
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    if (M_e <= 0) return;

    const uint32_t* d_ptr = reinterpret_cast<const uint32_t*>(d_bytes + (size_t)le * d_stride);
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    constexpr uint32_t SM_ROWS = M_LE_8 ? 8u : 16u;
    __shared__ float smem[SM_ROWS][128];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint32_t b_smem[3][8 * BITS * 4];
    constexpr uint32_t total_int4 = 8u * (uint32_t)BITS;
    size_t k_stride_int4 = ((size_t)tiles_n * tile_words) >> 2;
    const int4* g_base = reinterpret_cast<const int4*>(d_ptr + ((size_t)tk_start * tiles_n + n_blk * 8u) * tile_words);
    uint32_t tid_lin = threadIdx.x;
#else
    __shared__ uint32_t b_smem[8][BITS * 4];
    uint32_t* my_b = b_smem[warp];
#endif

    for (int32_t m_base = 0; m_base < M_e; m_base += (int32_t)SM_ROWS) {
        int32_t chunk_m = min((int32_t)SM_ROWS, M_e - m_base);
        int32_t sl0 = (gid < (uint32_t)chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)gid] : -1;
        int32_t sl1 = (!M_LE_8 && (gid + 8u < (uint32_t)chunk_m)) ? sorted_slots[s_begin + m_base + (int32_t)(gid + 8u)] : -1;

        float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f;
        float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        if (tid_lin < total_int4) {
            cp_async_cg_16(&b_smem[0][tid_lin * 4u], g_base + tid_lin);
        }
        cp_async_commit();
        if (tk_start + 1u < tk_end && tid_lin < total_int4) {
            cp_async_cg_16(&b_smem[1][tid_lin * 4u], g_base + k_stride_int4 + tid_lin);
        }
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        uint32_t stage = 0u;
        uint32_t wr_stage = 2u;
        const int4* g_pref = g_base + 2u * k_stride_int4;
        for (uint32_t tk = tk_start; tk < tk_end; ++tk, g_pref += k_stride_int4) {
            if (tk + 2u < tk_end && tid_lin < total_int4) {
                cp_async_cg_16(&b_smem[wr_stage][tid_lin * 4u], g_pref + tid_lin);
            }
            cp_async_commit();

            const uint32_t* my_b = &b_smem[stage][warp * tile_words];
            uint32_t b00, b01, b10, b11;
            dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
            dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);

            uint32_t kbase = tk << 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (sl0 >= 0) {
                const __half* xp0 = xh + (size_t)sl0 * K + kbase;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
            }
            if constexpr (!M_LE_8) {
                if (sl1 >= 0) {
                    const __half* xp1 = xh + (size_t)sl1 * K + kbase;
                    a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                    a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
                }
            }
            mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);

            cp_async_wait<1>();
            __syncthreads();
            wr_stage = stage;
            stage = (stage == 2u) ? 0u : (stage + 1u);
        }
        cp_async_wait<0>();
#else
        int4 cur_v{};
        if (lane < (uint32_t)BITS) {
            const uint32_t* t0 = d_ptr + ((size_t)tk_start * tiles_n + tn) * tile_words;
            cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(t0) + lane);
        }
        for (uint32_t tk = tk_start; tk < tk_end; ++tk) {
            if (tk + 3u < tk_end) {
                prefetch_exl3_tile_l2<BITS>(d_ptr + ((size_t)(tk + 3u) * tiles_n + tn) * tile_words, lane);
            }
            if (lane < (uint32_t)BITS) {
                reinterpret_cast<int4*>(my_b)[lane] = cur_v;
            }
            __syncwarp();
            if (tk + 1u < tk_end && lane < (uint32_t)BITS) {
                const uint32_t* tnxt = d_ptr + ((size_t)(tk + 1u) * tiles_n + tn) * tile_words;
                cur_v = ld_trellis_int4(reinterpret_cast<const int4*>(tnxt) + lane);
            }
            uint32_t b00, b01, b10, b11;
            dq4_mul1_h2_smem<BITS>(my_b, t_off0, b00, b01);
            dq4_mul1_h2_smem<BITS>(my_b, t_off1, b10, b11);
            __syncwarp();

            uint32_t kbase = tk << 4;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (sl0 >= 0) {
                const __half* xp0 = xh + (size_t)sl0 * K + kbase;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
            }
            if constexpr (!M_LE_8) {
                if (sl1 >= 0) {
                    const __half* xp1 = xh + (size_t)sl1 * K + kbase;
                    a1 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u));
                    a3 = __ldg(reinterpret_cast<const uint32_t*>(xp1 + tid * 2u + 8u));
                }
            }
            mma_m16n8k16_f32_f16(c00, c01, c02, c03, a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_f32_f16(c10, c11, c12, c13, a0, a1, a2, a3, b10, b11);
        }
#endif

        uint32_t n_off = warp * 16u;
        smem[gid][n_off + tid * 2u] = c00;
        smem[gid][n_off + tid * 2u + 1u] = c01;
        smem[gid][n_off + 8u + tid * 2u] = c10;
        smem[gid][n_off + 8u + tid * 2u + 1u] = c11;
        if constexpr (!M_LE_8) {
            smem[gid + 8u][n_off + tid * 2u] = c02;
            smem[gid + 8u][n_off + tid * 2u + 1u] = c03;
            smem[gid + 8u][n_off + 8u + tid * 2u] = c12;
            smem[gid + 8u][n_off + 8u + tid * 2u + 1u] = c13;
        }
        __syncthreads();

        constexpr uint32_t R_ITERS = M_LE_8 ? 1u : 2u;
        #pragma unroll
        for (uint32_t r = 0; r < R_ITERS; ++r) {
            uint32_t rm = warp + r * 8u;
            if ((int32_t)rm < chunk_m) {
                int32_t sl = sorted_slots[s_begin + m_base + (int32_t)rm];
                uint32_t t = (uint32_t)sl / top_k;
                float rw = topk_w[sl];
                uint32_t idx = lane * 4u;
                float v0 = smem[rm][idx + 0u], v1 = smem[rm][idx + 1u], v2 = smem[rm][idx + 2u], v3 = smem[rm][idx + 3u];
                warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
                uint32_t n0 = n_blk * 128u + idx;
                const uint16_t* ds = d_svh + (size_t)le * N + n0;
                float* oh = out_hidden + (size_t)t * N + n0;
                atomicAdd(&oh[0], rw * v0 * half_bits_to_f32(ds[0]));
                atomicAdd(&oh[1], rw * v1 * half_bits_to_f32(ds[1]));
                atomicAdd(&oh[2], rw * v2 * half_bits_to_f32(ds[2]));
                atomicAdd(&oh[3], rw * v3 * half_bits_to_f32(ds[3]));
            }
        }
        __syncthreads();
    }
}

template <bool FUSE_DOWN_PRE>
void dispatch_moe_gate_up_swiglu_fat64(
    uint32_t bits, dim3 grid, cudaStream_t stream,
    const __half* xh_g, const __half* xh_u,
    const uint8_t* g_bytes, const uint16_t* g_svh, uint32_t g_stride,
    const uint8_t* u_bytes, const uint16_t* u_svh, uint32_t u_stride,
    const uint16_t* d_suh,
    const int32_t* d_nt, const int32_t* d_ta, const int32_t* d_tm,
    const int32_t* d_ae, const int32_t* d_off, const int32_t* d_sl,
    float* out_act, uint32_t N, uint32_t K, float clamp,
    const Exl3ParitySplit* parity = nullptr) {
    const uint8_t* gbo = parity ? parity->gate_trellis_odd : nullptr;
    const uint16_t* gso = parity ? parity->gate_svh_odd : nullptr;
    uint32_t gsto = parity ? parity->gate_stride_odd : 0u;
    const uint8_t* ubo = parity ? parity->up_trellis_odd : nullptr;
    const uint16_t* uso = parity ? parity->up_svh_odd : nullptr;
    uint32_t usto = parity ? parity->up_stride_odd : 0u;
    const uint16_t* dso = (parity && FUSE_DOWN_PRE) ? parity->down_suh_odd : nullptr;
    uint32_t odd_N = parity ? parity->odd_inter : 0u;
    switch (bits) {
        case 2: k_exl3_moe_gate_up_swiglu_fat64<2, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 3: k_exl3_moe_gate_up_swiglu_fat64<3, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 4: k_exl3_moe_gate_up_swiglu_fat64<4, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 5: k_exl3_moe_gate_up_swiglu_fat64<5, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 6: k_exl3_moe_gate_up_swiglu_fat64<6, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 7: k_exl3_moe_gate_up_swiglu_fat64<7, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 8: k_exl3_moe_gate_up_swiglu_fat64<8, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 9: k_exl3_moe_gate_up_swiglu_fat64<9, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 10: k_exl3_moe_gate_up_swiglu_fat64<10, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 11: k_exl3_moe_gate_up_swiglu_fat64<11, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 12: k_exl3_moe_gate_up_swiglu_fat64<12, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 13: k_exl3_moe_gate_up_swiglu_fat64<13, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 14: k_exl3_moe_gate_up_swiglu_fat64<14, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 15: k_exl3_moe_gate_up_swiglu_fat64<15, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 16: k_exl3_moe_gate_up_swiglu_fat64<16, FUSE_DOWN_PRE><<<grid, 512, 0, stream>>>(xh_g, xh_u, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        default: throw std::runtime_error("Unsupported EXL3 MoE bitrate: " + std::to_string(bits));
    }
}

template <bool FUSE_DOWN_PRE, int M_TILE, int MIN_BLOCKS, bool OUT_FP8 = false>
void dispatch_moe_gate_up_swiglu_fat_fp8(
    int bits, dim3 grid, cudaStream_t stream,
    const uint8_t* xh_g, const uint8_t* xh_u, const float* scale_x,
    const uint8_t* g_bytes, const uint16_t* g_svh, uint32_t g_stride,
    const uint8_t* u_bytes, const uint16_t* u_svh, uint32_t u_stride,
    const uint16_t* d_suh,
    const int32_t* d_nt, const int32_t* d_ta, const int32_t* d_tm,
    const int32_t* d_ae, const int32_t* d_off, const int32_t* d_sl,
    float* out_act, uint32_t top_k, uint32_t N, uint32_t K, float clamp,
    const Exl3ParitySplit* parity = nullptr) {
    const uint8_t* gbo = parity ? parity->gate_trellis_odd : nullptr;
    const uint16_t* gso = parity ? parity->gate_svh_odd : nullptr;
    uint32_t gsto = parity ? parity->gate_stride_odd : 0u;
    const uint8_t* ubo = parity ? parity->up_trellis_odd : nullptr;
    const uint16_t* uso = parity ? parity->up_svh_odd : nullptr;
    uint32_t usto = parity ? parity->up_stride_odd : 0u;
    const uint16_t* dso = (parity && FUSE_DOWN_PRE) ? parity->down_suh_odd : nullptr;
    uint32_t odd_N = parity ? parity->odd_inter : 0u;
    switch (bits) {
        case 2: k_exl3_moe_gate_up_swiglu_fat_fp8<2, FUSE_DOWN_PRE, M_TILE, MIN_BLOCKS, OUT_FP8><<<grid, 512, 0, stream>>>(xh_g, xh_u, scale_x, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 3: k_exl3_moe_gate_up_swiglu_fat_fp8<3, FUSE_DOWN_PRE, M_TILE, MIN_BLOCKS, OUT_FP8><<<grid, 512, 0, stream>>>(xh_g, xh_u, scale_x, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 4: k_exl3_moe_gate_up_swiglu_fat_fp8<4, FUSE_DOWN_PRE, M_TILE, MIN_BLOCKS, OUT_FP8><<<grid, 512, 0, stream>>>(xh_g, xh_u, scale_x, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 5: k_exl3_moe_gate_up_swiglu_fat_fp8<5, FUSE_DOWN_PRE, M_TILE, MIN_BLOCKS, OUT_FP8><<<grid, 512, 0, stream>>>(xh_g, xh_u, scale_x, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 6: k_exl3_moe_gate_up_swiglu_fat_fp8<6, FUSE_DOWN_PRE, M_TILE, MIN_BLOCKS, OUT_FP8><<<grid, 512, 0, stream>>>(xh_g, xh_u, scale_x, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 7: k_exl3_moe_gate_up_swiglu_fat_fp8<7, FUSE_DOWN_PRE, M_TILE, MIN_BLOCKS, OUT_FP8><<<grid, 512, 0, stream>>>(xh_g, xh_u, scale_x, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        case 8: k_exl3_moe_gate_up_swiglu_fat_fp8<8, FUSE_DOWN_PRE, M_TILE, MIN_BLOCKS, OUT_FP8><<<grid, 512, 0, stream>>>(xh_g, xh_u, scale_x, g_bytes, g_svh, g_stride, u_bytes, u_svh, u_stride, d_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, gbo, gso, gsto, ubo, uso, usto, dso, odd_N); return;
        default: throw std::runtime_error("Unsupported EXL3 MoE FP8 bitrate: " + std::to_string(bits));
    }
}

}

__device__ __forceinline__ void exl3_router_finalize_topk(
    int32_t* picked_id, float* picked_w, int32_t* ids, float* ws,
    uint32_t top_k, float route_scale, float router_top_p, uint32_t router_min_k) {
    float denom = 1e-20f;
    for (uint32_t k = 0; k < top_k; ++k) denom += picked_w[k];
    if (router_top_p >= 1.0f || top_k <= 1u) {
        for (uint32_t k = 0; k < top_k; ++k) {
            ids[k] = picked_id[k];
            ws[k] = (picked_w[k] / denom) * route_scale;
        }
        return;
    }
    for (uint32_t i = 1u; i < top_k; ++i) {
        float kw = picked_w[i];
        int32_t ki = picked_id[i];
        uint32_t j = i;
        while (j > 0u && (picked_w[j - 1u] < kw || (picked_w[j - 1u] == kw && picked_id[j - 1u] > ki))) {
            picked_w[j] = picked_w[j - 1u];
            picked_id[j] = picked_id[j - 1u];
            --j;
        }
        picked_w[j] = kw;
        picked_id[j] = ki;
    }
    uint32_t min_keep = (router_min_k > 0u) ? (router_min_k < top_k ? router_min_k : top_k) : 1u;
    float kept_w = 0.0f;
    uint32_t keep = 0u;
    for (uint32_t k = 0; k < top_k; ++k) {
        kept_w += picked_w[k];
        keep = k + 1u;
        if (keep >= min_keep && (kept_w / denom) >= router_top_p) break;
    }
    float keep_denom = 1e-20f + kept_w;
    for (uint32_t k = 0; k < top_k; ++k) {
        if (k < keep) {
            ids[k] = picked_id[k];
            ws[k] = (picked_w[k] / keep_denom) * route_scale;
        } else {
            ids[k] = -1;
            ws[k] = 0.0f;
        }
    }
}

__global__ void k_exl3_router_topk_group_slots(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w,
    uint32_t T, uint32_t E, uint32_t top_k,
    uint32_t has_bias, float route_scale,
    float router_top_p, uint32_t router_min_k,
    uint32_t e_start, uint32_t e_count,
    int32_t* __restrict__ out_num_active,
    int32_t* __restrict__ out_active_exps,
    int32_t* __restrict__ out_exp_offsets,
    int32_t* __restrict__ out_sorted_slots,
    const uint8_t* __restrict__ row_active) {
    __shared__ float s_bias[512];
    __shared__ int32_t counts[512];
    __shared__ int32_t write_pos[512];
    __shared__ int32_t chunk_nz[16];
    __shared__ int32_t chunk_sum[16];
    __shared__ int32_t chunk_nz_off[16];
    __shared__ int32_t chunk_sum_off[16];

    uint32_t tid = threadIdx.x;
    uint32_t warp = tid >> 5;
    uint32_t lane = tid & 31u;

    for (uint32_t e = tid; e < e_count; e += 256u) counts[e] = 0;
    if (has_bias) {
        for (uint32_t e = tid; e < E; e += 256u) s_bias[e] = __ldg(bias + e);
    }
    __syncthreads();

    uint32_t n_it = (E + 31u) >> 5;
    for (uint32_t t = warp; t < T; t += 8u) {
        const float* lp = logits + (size_t)t * E;
        int32_t* ids = out_ids + (size_t)t * top_k;
        float* ws = out_w + (size_t)t * top_k;
        if (row_active != nullptr && __ldg(row_active + t) == 0u) {
            if (lane == 0u) {
                for (uint32_t k = 0; k < top_k; ++k) {
                    ids[k] = -1;
                    ws[k] = 0.0f;
                }
            }
            __syncwarp();
            continue;
        }
        float rp[16];
        float rs[16];
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            uint32_t e = lane + (i << 5);
            if (i < n_it && e < E) {
                float x = __ldg(lp + e);
                float sp = (x > 20.0f) ? x : log1pf(__expf(x));
                float p = sqrtf(fmaxf(sp, 0.0f));
                rp[i] = p;
                rs[i] = has_bias ? (p + s_bias[e]) : p;
            } else {
                rp[i] = 0.0f;
                rs[i] = -1e30f;
            }
        }
        float picked_w[16];
        int32_t picked_id[16];
        for (uint32_t k = 0; k < top_k; ++k) {
            float best_s = -1e30f;
            int32_t best_e = -1;
            float best_p = 0.0f;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                if (i < n_it) {
                    float sv = rs[i];
                    int32_t e = (int32_t)(lane + (i << 5));
                    if (sv > best_s || (sv == best_s && (best_e < 0 || e < best_e))) {
                        best_s = sv;
                        best_e = e;
                        best_p = rp[i];
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
                int32_t oe = __shfl_xor_sync(0xFFFFFFFFu, best_e, off);
                float op = __shfl_xor_sync(0xFFFFFFFFu, best_p, off);
                if (os > best_s || (os == best_s && oe >= 0 && (best_e < 0 || oe < best_e))) {
                    best_s = os;
                    best_e = oe;
                    best_p = op;
                }
            }
            if (best_e >= 0 && ((uint32_t)best_e & 31u) == lane) {
                uint32_t target_i = (uint32_t)best_e >> 5;
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    if (i == target_i) rs[i] = -1e30f;
                }
            }
            if (lane == 0u) {
                picked_id[k] = best_e;
                picked_w[k] = (best_e >= 0) ? best_p : 0.0f;
            }
        }
        if (lane == 0u) {
            exl3_router_finalize_topk(picked_id, picked_w, ids, ws, top_k, route_scale, router_top_p, router_min_k);
            for (uint32_t k = 0; k < top_k; ++k) {
                int32_t e = ids[k];
                if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
                    atomicAdd(&counts[(uint32_t)e - e_start], 1);
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // Parallel 16-chunk (512 experts) compaction using warp ballot + warp prefix sum.
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t ch = warp + pass * 8u;
        uint32_t le = ch * 32u + lane;
        int32_t c = (le < e_count) ? counts[le] : 0;
        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, c > 0);
        int32_t s = c;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        if (lane == 0u) {
            chunk_nz[ch] = __popc(nz_mask);
            chunk_sum[ch] = s;
        }
    }
    __syncthreads();

    if (warp == 0u) {
        int32_t nz = (lane < 16u) ? chunk_nz[lane] : 0;
        int32_t sm = (lane < 16u) ? chunk_sum[lane] : 0;
        int32_t nz_inc = nz, sm_inc = sm;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int32_t pn = __shfl_up_sync(0xFFFFFFFFu, nz_inc, off);
            int32_t ps = __shfl_up_sync(0xFFFFFFFFu, sm_inc, off);
            if (lane >= (uint32_t)off) { nz_inc += pn; sm_inc += ps; }
        }
        if (lane < 16u) {
            chunk_nz_off[lane] = nz_inc - nz;
            chunk_sum_off[lane] = sm_inc - sm;
        }
        if (lane == 15u) {
            out_num_active[0] = nz_inc;
            out_exp_offsets[nz_inc] = sm_inc;
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        uint32_t ch = warp + pass * 8u;
        uint32_t le = ch * 32u + lane;
        int32_t c = (le < e_count) ? counts[le] : 0;
        uint32_t nz_mask = __ballot_sync(0xFFFFFFFFu, c > 0);
        int32_t c_inc = c;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int32_t pc = __shfl_up_sync(0xFFFFFFFFu, c_inc, off);
            if (lane >= (uint32_t)off) c_inc += pc;
        }
        if (le < e_count) {
            if (c > 0) {
                uint32_t below_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
                int32_t na = chunk_nz_off[ch] + __popc(nz_mask & below_mask);
                int32_t off = chunk_sum_off[ch] + (c_inc - c);
                out_active_exps[na] = (int32_t)le;
                out_exp_offsets[na] = off;
                write_pos[le] = off;
            } else {
                write_pos[le] = -1;
            }
        }
    }
    __syncthreads();

    uint32_t slots = T * top_k;
    for (uint32_t s = tid; s < slots; s += 256u) {
        int32_t e = out_ids[s];
        if (e >= (int32_t)e_start && e < (int32_t)(e_start + e_count)) {
            int32_t pos = atomicAdd(&write_pos[(uint32_t)e - e_start], 1);
            out_sorted_slots[pos] = (int32_t)s;
        }
    }
}

void launch_exl3_router_topk_group_slots(const float* logits, const float* bias,
                                         int32_t* out_ids, float* out_w,
                                         uint32_t T, uint32_t E, uint32_t top_k,
                                         uint32_t has_bias, float route_scale,
                                         uint32_t e_start, uint32_t e_count,
                                         cudaStream_t stream,
                                         float router_top_p, uint32_t router_min_k,
                                         const uint8_t* row_active) {
    if (T == 0u || E == 0u || top_k == 0u || e_count == 0u) return;
    if (T > 32u || E > 512u || top_k > 16u || e_count > 512u) {
        throw std::runtime_error("launch_exl3_router_topk_group_slots requires T <= 32, E <= 512, top_k <= 16, e_count <= 512");
    }
    uint32_t slots = T * top_k;
    uint32_t max_act = std::min<uint32_t>(slots, e_count);
    uint32_t max_tiles = (slots >> 6) + max_act + 1u;
    size_t need = 1u + (size_t)e_count + ((size_t)e_count + 1u) + (size_t)slots + 1u + 2u * (size_t)max_tiles;
    int32_t* meta = moe_group_scratch().ensure(need);
    int32_t* d_na = meta;
    int32_t* d_ae = d_na + 1;
    int32_t* d_off = d_ae + e_count;
    int32_t* d_sl = d_off + e_count + 1;
    k_exl3_router_topk_group_slots<<<1, 256, 0, stream>>>(
        logits, bias, out_ids, out_w, T, E, top_k, has_bias, route_scale,
        router_top_p, router_min_k, e_start, e_count, d_na, d_ae, d_off, d_sl, row_active);
}

void launch_exl3_moe_gate_up_swiglu(const float* x,
                                    const uint8_t* gate_trellis, const uint16_t* gate_suh, const uint16_t* gate_svh, uint32_t gate_bits, uint32_t gate_stride_bytes,
                                    const uint8_t* up_trellis, const uint16_t* up_suh, const uint16_t* up_svh, uint32_t up_bits, uint32_t up_stride_bytes,
                                    const int32_t* topk_ids,
                                    float* xh_scratch, float* out_act,
                                    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                    uint32_t e_start, uint32_t e_count, float clamp,
                                    cudaStream_t stream,
                                    float* gate_tmp, float* up_tmp,
                                    const uint16_t* down_suh, bool* out_act_is_f16_xh,
                                    bool reuse_group_meta,
                                    bool x_is_bf16,
                                    const Exl3FoldedShexp* folded_shexp,
                                    const Exl3ParitySplit* parity,
                                    const uint8_t* gate_exp_bits_x2,
                                    const uint64_t* gate_exp_offsets,
                                    const uint8_t* up_exp_bits_x2,
                                    const uint64_t* up_exp_offsets) {
    if (out_act_is_f16_xh != nullptr) *out_act_is_f16_xh = false;
    moe_group_scratch().last_out_act_fp8 = false;
    moe_group_scratch().last_out_act_sorted = true;
    if (T == 0u || top_k == 0u || N == 0u || K == 0u || e_count == 0u) return;
    const bool any_mixed = (gate_exp_bits_x2 != nullptr || gate_exp_offsets != nullptr ||
                            up_exp_bits_x2 != nullptr || up_exp_offsets != nullptr);
    const bool mixed = (gate_exp_bits_x2 != nullptr && gate_exp_offsets != nullptr &&
                        up_exp_bits_x2 != nullptr && up_exp_offsets != nullptr);
    if (any_mixed != mixed) {
        throw std::runtime_error("EXL3 MoE gate_up partial mixed-bit inputs are not supported");
    }
    if (mixed && parity != nullptr) {
        throw std::runtime_error("EXL3 MoE mixed-bit experts do not support parity split");
    }
    uint32_t odd_N = (parity && parity->odd_inter > 0u) ? parity->odd_inter : 0u;
    uint32_t N_max = (odd_N > 0u) ? std::max(N, odd_N) : N;
    if ((N & 127u) != 0u || (K & 127u) != 0u || (odd_N & 127u) != 0u) {
        throw std::runtime_error("EXL3 MoE gate_up requires N and K divisible by 128");
    }
    if (mixed && ((N_max / 128u) > 24u || (K / 16u) < 64u || e_count > 512u)) {
        throw std::runtime_error("EXL3 MoE mixed-bit experts require N <= 3072, K >= 1024, and e_count <= 512");
    }
    uint32_t slots = T * top_k;
    bool use_folded = (!mixed && parity == nullptr && folded_shexp != nullptr && T >= 1u && T <= 32u && (N / 128u) <= 24u && (K / 16u) >= 64u &&
                       gate_bits == up_bits && e_count <= 512u &&
                       folded_shexp->gate_bits == folded_shexp->up_bits &&
                       down_suh != nullptr && out_act_is_f16_xh != nullptr);
    uint32_t total_slots = use_folded ? (slots + T) : slots;
    if ((mixed || gate_bits == up_bits) && T >= 1u && e_count <= 512u) {
        __half* xh_g = reinterpret_cast<__half*>(xh_scratch);
        __half* xh_u = xh_g + (size_t)total_slots * K;
        uint32_t wpb = hadamard_warps_per_block(total_slots);
        uint32_t max_act = std::min<uint32_t>(slots, e_count);
        bool want_tiles = (!mixed && T > 32u);
        bool use_fp8_moe = (!mixed && T >= 64u && !use_folded && gate_bits <= 8 && exl3_moe_fp8_enabled());
        uint32_t tile_m_step = (use_fp8_moe && T >= 2048u) ? 128u : 64u;
        uint32_t max_tiles = (tile_m_step == 128u) ? ((slots >> 7) + max_act + 1u) : ((slots >> 6) + max_act + 1u);
        uint32_t max_tiles_alloc = (slots >> 6) + max_act + 1u;
        size_t need = 1u + (size_t)e_count + ((size_t)e_count + 1u) + (size_t)slots + 1u + 2u * (size_t)max_tiles_alloc;
        int32_t* meta = moe_group_scratch().ensure(need);
        int32_t* d_na = meta;
        int32_t* d_ae = d_na + 1;
        int32_t* d_off = d_ae + e_count;
        int32_t* d_sl = d_off + e_count + 1;
        int32_t* d_nt = d_sl + slots;
        int32_t* d_ta = d_nt + 1;
        int32_t* d_tm = d_ta + max_tiles_alloc;
        if (!reuse_group_meta || want_tiles) {
            moe_group_scratch().last_tile_m_step = tile_m_step;
            k_exl3_moe_group_slots<<<1, 256, 0, stream>>>(topk_ids, slots, e_start, e_count, d_na, d_ae, d_off, d_sl,
                                                          want_tiles ? d_nt : nullptr, want_tiles ? d_ta : nullptr, want_tiles ? d_tm : nullptr, tile_m_step);
        }
        if (use_fp8_moe) {
            float* scales = moe_group_scratch().ensure_scales((size_t)T * 2u);
            float* d_sx = scales;
            float* d_isx = scales + T;
            uint8_t* xh_g8 = reinterpret_cast<uint8_t*>(xh_scratch);
            uint8_t* xh_u8 = xh_g8 + (size_t)total_slots * K;
            if (x_is_bf16) {
                k_moe_token_scale_fp8<true><<<(T + 3u) / 4u, 128u, 0, stream>>>(x, d_sx, d_isx, T, K);
                k_hadamard128_pre_moe_gate_up_expert_fp8<true><<<dim3(max_act, K / 128u, 1u), 256u, 0, stream>>>(
                    x, gate_suh, up_suh, d_isx, d_na, d_ae, d_off, d_sl, xh_g8, xh_u8, top_k, K);
            } else {
                k_moe_token_scale_fp8<false><<<(T + 3u) / 4u, 128u, 0, stream>>>(x, d_sx, d_isx, T, K);
                k_hadamard128_pre_moe_gate_up_expert_fp8<false><<<dim3(max_act, K / 128u, 1u), 256u, 0, stream>>>(
                    x, gate_suh, up_suh, d_isx, d_na, d_ae, d_off, d_sl, xh_g8, xh_u8, top_k, K);
            }
            dim3 grid(N_max / 128u, max_tiles, 1u);
            if (down_suh != nullptr && out_act_is_f16_xh != nullptr) {
                const bool use_fp8_down_act = (clamp > 0.0f && clamp <= 12.0f);
                if (use_fp8_down_act) {
                    if (tile_m_step == 128u) {
                        dispatch_moe_gate_up_swiglu_fat_fp8<true, 128, 1, true>(
                            gate_bits, grid, stream, xh_g8, xh_u8, d_sx,
                            gate_trellis, gate_svh, gate_stride_bytes,
                            up_trellis, up_svh, up_stride_bytes,
                            down_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, parity);
                    } else {
                        dispatch_moe_gate_up_swiglu_fat_fp8<true, 64, 2, true>(
                            gate_bits, grid, stream, xh_g8, xh_u8, d_sx,
                            gate_trellis, gate_svh, gate_stride_bytes,
                            up_trellis, up_svh, up_stride_bytes,
                            down_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, parity);
                    }
                    moe_group_scratch().last_out_act_fp8 = true;
                    moe_group_scratch().last_out_act_ptr = out_act;
                    moe_group_scratch().last_out_act_stream = stream;
                } else {
                    if (tile_m_step == 128u) {
                        dispatch_moe_gate_up_swiglu_fat_fp8<true, 128, 1, false>(
                            gate_bits, grid, stream, xh_g8, xh_u8, d_sx,
                            gate_trellis, gate_svh, gate_stride_bytes,
                            up_trellis, up_svh, up_stride_bytes,
                            down_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, parity);
                    } else {
                        dispatch_moe_gate_up_swiglu_fat_fp8<true, 64, 2, false>(
                            gate_bits, grid, stream, xh_g8, xh_u8, d_sx,
                            gate_trellis, gate_svh, gate_stride_bytes,
                            up_trellis, up_svh, up_stride_bytes,
                            down_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, parity);
                    }
                    moe_group_scratch().last_out_act_fp8 = false;
                }
                *out_act_is_f16_xh = true;
                return;
            }
            if (tile_m_step == 128u) {
                dispatch_moe_gate_up_swiglu_fat_fp8<false, 128, 1>(
                    gate_bits, grid, stream, xh_g8, xh_u8, d_sx,
                    gate_trellis, gate_svh, gate_stride_bytes,
                    up_trellis, up_svh, up_stride_bytes,
                    nullptr, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, parity);
            } else {
                dispatch_moe_gate_up_swiglu_fat_fp8<false, 64, 2>(
                    gate_bits, grid, stream, xh_g8, xh_u8, d_sx,
                    gate_trellis, gate_svh, gate_stride_bytes,
                    up_trellis, up_svh, up_stride_bytes,
                    nullptr, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, top_k, N, K, clamp, parity);
            }
            if (out_act_is_f16_xh) *out_act_is_f16_xh = false;
            return;
        }
        if (want_tiles && !use_folded) {
            if (x_is_bf16) {
                k_hadamard128_pre_moe_gate_up_expert_f16<true><<<dim3(max_act, K / 128u, 1u), 256u, 0, stream>>>(
                    x, gate_suh, up_suh, d_na, d_ae, d_off, d_sl, xh_g, xh_u, top_k, K);
            } else {
                k_hadamard128_pre_moe_gate_up_expert_f16<false><<<dim3(max_act, K / 128u, 1u), 256u, 0, stream>>>(
                    x, gate_suh, up_suh, d_na, d_ae, d_off, d_sl, xh_g, xh_u, top_k, K);
            }
        } else if (x_is_bf16) {
            k_hadamard128_pre_moe_gate_up_f16<true><<<dim3((total_slots + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
                x, gate_suh, up_suh, topk_ids, xh_g, xh_u, T, top_k, K, e_start, e_count,
                use_folded ? folded_shexp->gate_suh : nullptr,
                use_folded ? folded_shexp->up_suh : nullptr,
                want_tiles ? d_sl : nullptr,
                want_tiles ? d_na : nullptr,
                want_tiles ? d_off : nullptr);
        } else {
            k_hadamard128_pre_moe_gate_up_f16<false><<<dim3((total_slots + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
                x, gate_suh, up_suh, topk_ids, xh_g, xh_u, T, top_k, K, e_start, e_count,
                use_folded ? folded_shexp->gate_suh : nullptr,
                use_folded ? folded_shexp->up_suh : nullptr,
                want_tiles ? d_sl : nullptr,
                want_tiles ? d_na : nullptr,
                want_tiles ? d_off : nullptr);
        }
        if (want_tiles) {
            dim3 grid(N_max / 128u, max_tiles, 1u);
            if (down_suh != nullptr && out_act_is_f16_xh != nullptr) {
                dispatch_moe_gate_up_swiglu_fat64<true>(
                    gate_bits, grid, stream, xh_g, xh_u,
                    gate_trellis, gate_svh, gate_stride_bytes,
                    up_trellis, up_svh, up_stride_bytes,
                    down_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, parity);
                *out_act_is_f16_xh = true;
                return;
            }
            dispatch_moe_gate_up_swiglu_fat64<false>(
                gate_bits, grid, stream, xh_g, xh_u,
                gate_trellis, gate_svh, gate_stride_bytes,
                up_trellis, up_svh, up_stride_bytes,
                nullptr, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_act, N, K, clamp, parity);
            return;
        }
        if ((mixed || T <= 32u) && (N_max / 128u) <= 24u && (K / 16u) >= 64u) {
            uint32_t sk = (T <= 3u) ? 4u : ((T <= 10u) ? 2u : 1u);
            size_t sk_stride = (size_t)total_slots * N_max;
            float* sk_buf = (T > 32u ? moe_prefill_splitk_scratch() : moe_splitk_scratch()).ensure(2u * (size_t)sk * sk_stride);
            float* sk_g = sk_buf;
            float* sk_u = sk_buf + (size_t)sk * sk_stride;
            dim3 grid_sk(N_max / 128u, (max_act + (use_folded ? 1u : 0u)) * 2u, sk);
            if (mixed) {
                k_exl3_moe_proj_4w_ksplit_mixed<<<grid_sk, 128, 0, stream>>>(
                    xh_g, xh_u,
                    gate_trellis, gate_svh, gate_exp_bits_x2, gate_exp_offsets,
                    up_trellis, up_svh, up_exp_bits_x2, up_exp_offsets,
                    d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride);
            } else if (use_folded) {
                uint32_t sb = folded_shexp->gate_bits;
                #define LAUNCH_FOLDED_PROJ(RB, SB) \
                    k_exl3_moe_proj_4w_ksplit<RB, SB><<<grid_sk, 128, 0, stream>>>( \
                        xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, \
                        d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, \
                        folded_shexp->gate_trellis, folded_shexp->gate_svh, \
                        folded_shexp->up_trellis, folded_shexp->up_svh, T, slots)
                if (gate_bits == 6u && sb == 10u) { LAUNCH_FOLDED_PROJ(6, 10); }
                else if (gate_bits == 6u && sb == 6u) { LAUNCH_FOLDED_PROJ(6, 6); }
                else if (gate_bits == 6u && sb == 8u) { LAUNCH_FOLDED_PROJ(6, 8); }
                else if (gate_bits == 6u && sb == 12u) { LAUNCH_FOLDED_PROJ(6, 12); }
                else if (gate_bits == 8u && sb == 8u) { LAUNCH_FOLDED_PROJ(8, 8); }
                else if (gate_bits == 8u && sb == 10u) { LAUNCH_FOLDED_PROJ(8, 10); }
                else if (gate_bits == 8u && sb == 12u) { LAUNCH_FOLDED_PROJ(8, 12); }
                else if (gate_bits == 4u && sb == 8u) { LAUNCH_FOLDED_PROJ(4, 8); }
                else if (gate_bits == 4u && sb == 10u) { LAUNCH_FOLDED_PROJ(4, 10); }
                else if (gate_bits == 10u && sb == 10u) { LAUNCH_FOLDED_PROJ(10, 10); }
                else if (gate_bits == 12u && sb == 12u) { LAUNCH_FOLDED_PROJ(12, 12); }
                else if (gate_bits == 5u && sb == 5u) { LAUNCH_FOLDED_PROJ(5, 5); }
                else if (gate_bits == 5u && sb == 6u) { LAUNCH_FOLDED_PROJ(5, 6); }
                else if (gate_bits == 5u && sb == 8u) { LAUNCH_FOLDED_PROJ(5, 8); }
                else if (gate_bits == 5u && sb == 10u) { LAUNCH_FOLDED_PROJ(5, 10); }
                else if (gate_bits == 7u && sb == 8u) { LAUNCH_FOLDED_PROJ(7, 8); }
                else if (gate_bits == 7u && sb == 10u) { LAUNCH_FOLDED_PROJ(7, 10); }
                else { throw std::runtime_error("Unsupported folded EXL3 MoE+shexp bitrates: " + std::to_string(gate_bits) + "/" + std::to_string(sb)); }
                #undef LAUNCH_FOLDED_PROJ
            } else {
                const uint8_t* gbo = parity ? parity->gate_trellis_odd : nullptr;
                const uint16_t* gso = parity ? parity->gate_svh_odd : nullptr;
                uint32_t gsto = parity ? parity->gate_stride_odd : 0u;
                const uint8_t* ubo = parity ? parity->up_trellis_odd : nullptr;
                const uint16_t* uso = parity ? parity->up_svh_odd : nullptr;
                uint32_t usto = parity ? parity->up_stride_odd : 0u;
                switch (gate_bits) {
                    case 2: k_exl3_moe_proj_4w_ksplit<2><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 3: k_exl3_moe_proj_4w_ksplit<3><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 4: k_exl3_moe_proj_4w_ksplit<4><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 5: k_exl3_moe_proj_4w_ksplit<5><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 6: k_exl3_moe_proj_4w_ksplit<6><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 7: k_exl3_moe_proj_4w_ksplit<7><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 8: k_exl3_moe_proj_4w_ksplit<8><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 9: k_exl3_moe_proj_4w_ksplit<9><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 10: k_exl3_moe_proj_4w_ksplit<10><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 11: k_exl3_moe_proj_4w_ksplit<11><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 12: k_exl3_moe_proj_4w_ksplit<12><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 13: k_exl3_moe_proj_4w_ksplit<13><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 14: k_exl3_moe_proj_4w_ksplit<14><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 15: k_exl3_moe_proj_4w_ksplit<15><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    case 16: k_exl3_moe_proj_4w_ksplit<16><<<grid_sk, 128, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, sk_g, sk_u, N, K, sk, sk_stride, nullptr, nullptr, nullptr, nullptr, 0u, 0u, gbo, gso, gsto, ubo, uso, usto, odd_N); break;
                    default: throw std::runtime_error("Unsupported EXL3 MoE bitrate: " + std::to_string(gate_bits));
                }
            }
            const uint16_t* fused_dsuh = (down_suh != nullptr && out_act_is_f16_xh != nullptr && (N & 127u) == 0u) ? down_suh : nullptr;
            if (fused_dsuh) {
                *out_act_is_f16_xh = true;
                moe_group_scratch().last_out_act_ptr = out_act;
                moe_group_scratch().last_out_act_stream = stream;
                moe_group_scratch().last_out_act_sorted = false;
                k_exl3_moe_splitk_reduce_swiglu_dsuh<<<dim3(N_max / 128u, total_slots, 1u), 32, 0, stream>>>(
                    sk_g, sk_u, reinterpret_cast<__half*>(out_act), topk_ids, fused_dsuh,
                    d_na, d_off, d_sl, N, e_start, sk, sk_stride, clamp,
                    slots, use_folded ? folded_shexp->down_suh : nullptr,
                    use_folded ? folded_shexp->swiglu_clamp : 0.0f,
                    parity ? parity->down_suh_odd : nullptr, odd_N);
            } else {
                if (parity != nullptr) {
                    throw std::runtime_error("EXL3 MoE parity split requires fused down_suh reduction");
                }
                uint32_t N4 = N >> 2;
                dim3 rgrid((N4 + 127u) / 128u, slots, 1u);
                k_exl3_moe_splitk_reduce_swiglu<<<rgrid, 128, 0, stream>>>(sk_g, sk_u, out_act, d_na, d_off, d_sl, N, sk, sk_stride, clamp);
            }
            return;
        } else {
            if (parity != nullptr) {
                throw std::runtime_error("EXL3 MoE parity split is not supported by grouped fallback path");
            }
            dim3 grid(N / 128u, max_act, 1u);
            const uint16_t* fused_dsuh = (down_suh != nullptr && out_act_is_f16_xh != nullptr && (N & 127u) == 0u) ? down_suh : nullptr;
            if (fused_dsuh) *out_act_is_f16_xh = true;
            switch (gate_bits) {
                case 2: k_exl3_moe_gate_up_grouped_mma<2, 2, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 3: k_exl3_moe_gate_up_grouped_mma<3, 3, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 4: k_exl3_moe_gate_up_grouped_mma<4, 4, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 5: k_exl3_moe_gate_up_grouped_mma<5, 5, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 6: k_exl3_moe_gate_up_grouped_mma<6, 6, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 7: k_exl3_moe_gate_up_grouped_mma<7, 7, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 8: k_exl3_moe_gate_up_grouped_mma<8, 8, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 9: k_exl3_moe_gate_up_grouped_mma<9, 9, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 10: k_exl3_moe_gate_up_grouped_mma<10, 10, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 11: k_exl3_moe_gate_up_grouped_mma<11, 11, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 12: k_exl3_moe_gate_up_grouped_mma<12, 12, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 13: k_exl3_moe_gate_up_grouped_mma<13, 13, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 14: k_exl3_moe_gate_up_grouped_mma<14, 14, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 15: k_exl3_moe_gate_up_grouped_mma<15, 15, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                case 16: k_exl3_moe_gate_up_grouped_mma<16, 16, false, false><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, d_na, d_ae, d_off, d_sl, out_act, N, K, clamp, 1u, nullptr, nullptr, 0u, fused_dsuh); return;
                default: break;
            }
        }
    }

    if (x_is_bf16) {
        throw std::runtime_error("EXL3 MoE gate_up x_is_bf16 requires matching gate/up bits and e_count <= 512");
    }
    float* xh_g = xh_scratch;
    float* xh_u = xh_scratch + (size_t)slots * K;
    uint32_t wpb = hadamard_warps_per_block(slots);
    k_hadamard128_pre_moe<<<dim3((slots + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(x, gate_suh, topk_ids, xh_g, T, top_k, K, e_start, e_count, false);
    k_hadamard128_pre_moe<<<dim3((slots + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(x, up_suh, topk_ids, xh_u, T, top_k, K, e_start, e_count, false);

    if (gate_bits == up_bits && T == 1u && gate_tmp != nullptr && up_tmp != nullptr && (K / 16u) >= 32u) {
        uint32_t sk = 4u;
        size_t tmp_bytes = (size_t)slots * N * sizeof(float);
        cudaMemsetAsync(gate_tmp, 0, tmp_bytes, stream);
        cudaMemsetAsync(up_tmp, 0, tmp_bytes, stream);
        dim3 grid(N / 128u, slots, sk);
        switch (gate_bits) {
            case 2: k_exl3_moe_gate_up_sk_128<2, 2><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 3: k_exl3_moe_gate_up_sk_128<3, 3><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 4: k_exl3_moe_gate_up_sk_128<4, 4><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 5: k_exl3_moe_gate_up_sk_128<5, 5><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 6: k_exl3_moe_gate_up_sk_128<6, 6><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 7: k_exl3_moe_gate_up_sk_128<7, 7><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 8: k_exl3_moe_gate_up_sk_128<8, 8><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 9: k_exl3_moe_gate_up_sk_128<9, 9><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 10: k_exl3_moe_gate_up_sk_128<10, 10><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 11: k_exl3_moe_gate_up_sk_128<11, 11><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 12: k_exl3_moe_gate_up_sk_128<12, 12><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 13: k_exl3_moe_gate_up_sk_128<13, 13><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 14: k_exl3_moe_gate_up_sk_128<14, 14><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 15: k_exl3_moe_gate_up_sk_128<15, 15><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            case 16: k_exl3_moe_gate_up_sk_128<16, 16><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, gate_tmp, up_tmp, T, top_k, N, K, e_start, e_count, sk); break;
            default: throw std::runtime_error("Unsupported EXL3 MoE gate/up bitrate: " + std::to_string(gate_bits));
        }
        uint32_t total = slots * N;
        k_exl3_swiglu_vec<<<(total + 255u) / 256u, 256, 0, stream>>>(gate_tmp, up_tmp, out_act, total, clamp);
        return;
    }

    dim3 grid(N / 128u, slots, 1u);
    if (gate_bits == up_bits) {
        switch (gate_bits) {
            case 2: k_exl3_moe_gate_up_swiglu_128<2, 2><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 3: k_exl3_moe_gate_up_swiglu_128<3, 3><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 4: k_exl3_moe_gate_up_swiglu_128<4, 4><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 5: k_exl3_moe_gate_up_swiglu_128<5, 5><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 6: k_exl3_moe_gate_up_swiglu_128<6, 6><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 7: k_exl3_moe_gate_up_swiglu_128<7, 7><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 8: k_exl3_moe_gate_up_swiglu_128<8, 8><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 9: k_exl3_moe_gate_up_swiglu_128<9, 9><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 10: k_exl3_moe_gate_up_swiglu_128<10, 10><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 11: k_exl3_moe_gate_up_swiglu_128<11, 11><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 12: k_exl3_moe_gate_up_swiglu_128<12, 12><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 13: k_exl3_moe_gate_up_swiglu_128<13, 13><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 14: k_exl3_moe_gate_up_swiglu_128<14, 14><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 15: k_exl3_moe_gate_up_swiglu_128<15, 15><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            case 16: k_exl3_moe_gate_up_swiglu_128<16, 16><<<grid, 256, 0, stream>>>(xh_g, xh_u, gate_trellis, gate_svh, gate_stride_bytes, up_trellis, up_svh, up_stride_bytes, topk_ids, out_act, T, top_k, N, K, e_start, e_count, clamp); return;
            default: break;
        }
    }
    throw std::runtime_error("Unsupported EXL3 MoE gate/up bitrates: " + std::to_string(gate_bits) + "/" + std::to_string(up_bits));
}

__device__ __forceinline__ float exl3_clamped_relu2_elem(float x, float clamp_scale) {
    float c = clamp_scale * tanhf(x / clamp_scale);
    float cb = __bfloat162float(__float2bfloat16(c));
    float r = cb > 0.0f ? cb : 0.0f;
    return r * r;
}

template <int BITS, int ACTIVE_M16, int STAGES>
__device__ __forceinline__ void exl3_moe_w1_fat64_kloop(
    const __half* __restrict__ xh_ptr,
    const uint32_t* __restrict__ w_ptr,
    uint16_t (&a_smem)[STAGES][64][32],
    uint32_t (&b_smem)[STAGES][2 * 8 * BITS * 4],
    float (&c)[4][8],
    uint32_t warp, uint32_t lane, uint32_t tid_all,
    uint32_t lr, uint32_t lc_chunk, uint32_t swiz_chunk, int32_t lsl,
    uint32_t n_blk, uint32_t tiles_n, uint32_t tiles_k, uint32_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 8u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 16u * (uint32_t)BITS;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;
    uint32_t k_sub_b = (tid_all >= n_b_int4_1k) ? 1u : 0u;
    uint32_t b_idx = tid_all - k_sub_b * n_b_int4_1k;
    bool do_b = (tid_all < n_b_int4_2k);

    if (lsl < 0 && lr < (uint32_t)(ACTIVE_M16 * 16)) {
        #pragma unroll
        for (int st = 0; st < STAGES; ++st) {
            *reinterpret_cast<int4*>(&a_smem[st][lr][swiz_chunk * 8u]) = make_int4(0, 0, 0, 0);
        }
    }
    if (tiles_k == 0u) return;

    auto issue_stage = [&](uint32_t st, uint32_t tk_idx) {
        if (lsl >= 0) {
            cp_async_cg_16(&a_smem[st][lr][swiz_chunk * 8u],
                           xh_ptr + (size_t)lsl * K + (tk_idx << 4) + lc_chunk * 8u);
        }
        if (do_b) {
            size_t woff = ((size_t)(tk_idx + k_sub_b) * tiles_n + n_blk * 8u) * tile_words;
            cp_async_cg_16(reinterpret_cast<int4*>(b_smem[st]) + tid_all,
                           reinterpret_cast<const int4*>(w_ptr + woff) + b_idx);
        }
        cp_async_commit();
    };

    if constexpr (STAGES == 3) {
        issue_stage(0u, 0u);
        if (2u < tiles_k) issue_stage(1u, 2u);
        else cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        uint32_t stage = 0u;
        for (uint32_t tk = 0u; tk < tiles_k; tk += 2u) {
            uint32_t st_wr = (stage == 0u) ? 2u : (stage - 1u);
            if (tk + 4u < tiles_k) issue_stage(st_wr, tk + 4u);
            else cp_async_commit();
            #pragma unroll
            for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
                const uint32_t* tptr = b_smem[stage] + (k_sub * 8u + warp) * tile_words;
                uint32_t b00, b01, b10, b11;
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);
                #pragma unroll
                for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                    uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                    uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[stage][a_row][a_col_chunk * 8u]);
                    mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                }
            }
            cp_async_wait<1>();
            __syncthreads();
            stage = (stage == 2u) ? 0u : (stage + 1u);
        }
        cp_async_wait<0>();
        __syncthreads();
    } else {
        issue_stage(0u, 0u);
        if (2u < tiles_k) issue_stage(1u, 2u);
        else cp_async_commit();
        uint32_t stage = 0u;
        for (uint32_t tk = 0u; tk < tiles_k; tk += 2u, stage ^= 1u) {
            cp_async_wait<1>();
            __syncthreads();
            #pragma unroll
            for (uint32_t k_sub = 0u; k_sub < 2u; ++k_sub) {
                const uint32_t* tptr = b_smem[stage] + (k_sub * 8u + warp) * tile_words;
                uint32_t b00, b01, b10, b11;
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off0, b00, b01);
                dq4_mul1_h2_smem_fast<BITS>(tptr, t_off1, b10, b11);
                #pragma unroll
                for (int mb = 0; mb < ACTIVE_M16; ++mb) {
                    uint32_t a_row = (uint32_t)(mb * 16) + (lane & 15u);
                    uint32_t a_col_chunk = (k_sub * 2u + (lane >> 4)) ^ ((a_row >> 1) & 3u);
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_m8n8_x4_b16(a0, a1, a2, a3, &a_smem[stage][a_row][a_col_chunk * 8u]);
                    mma_m16n8k16_f32_f16(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b00, b01);
                    mma_m16n8k16_f32_f16(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b10, b11);
                }
            }
            __syncthreads();
            if (tk + 4u < tiles_k) issue_stage(stage, tk + 4u);
            else cp_async_commit();
        }
        cp_async_wait<0>();
        __syncthreads();
    }
#endif
}

template <int BITS>
__global__ __launch_bounds__(256, 2) void k_exl3_moe_w1_clamped_relu2_fat64(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ w1_bytes,
    const uint16_t* __restrict__ w1_svh,
    uint32_t w1_stride,
    const uint16_t* __restrict__ w2_suh,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    __half* __restrict__ out_xh_f16,
    uint32_t N, uint32_t K, float clamp_scale) {
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    uint32_t le = (uint32_t)active_exps[a_idx];
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (n_blk * 8u >= tiles_n) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    int32_t chunk_m = min(64, M_e - m_base);
    if (chunk_m <= 0) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(w1_bytes + (size_t)le * w1_stride);

    constexpr int kFatStages = (BITS <= 8) ? 3 : 2;
    __shared__ union {
        struct {
            alignas(16) uint16_t a_smem[kFatStages][64][32];
            alignas(16) uint32_t b_smem[kFatStages][2 * 8 * BITS * 4];
        } main;
        alignas(16) float epi[16][128];
    } smem_u;

    float c[4][8];
    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    uint32_t lr = threadIdx.x >> 2;
    uint32_t lc_chunk = threadIdx.x & 3u;
    uint32_t swiz_chunk = lc_chunk ^ ((lr >> 1) & 3u);
    int32_t pos_base = s_begin + m_base;
    int32_t lsl = ((int32_t)lr < chunk_m) ? (pos_base + (int32_t)lr) : -1;

    int active_m16 = (chunk_m + 15) >> 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (active_m16 == 1) {
        exl3_moe_w1_fat64_kloop<BITS, 1, kFatStages>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
            warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K);
    } else if (active_m16 == 2) {
        exl3_moe_w1_fat64_kloop<BITS, 2, kFatStages>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
            warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K);
    } else if (active_m16 == 3) {
        exl3_moe_w1_fat64_kloop<BITS, 3, kFatStages>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
            warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K);
    } else {
        exl3_moe_w1_fat64_kloop<BITS, 4, kFatStages>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
            warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K);
    }
#endif

    uint32_t n_off = warp * 16u;
    uint32_t idx = lane * 4u;
    uint32_t n0 = n_blk * 128u + idx;
    float4 sv = load_h4_as_f4(w1_svh + (size_t)le * N + n0);
    float4 dsu = load_h4_as_f4(w2_suh + (size_t)le * N + n0);

    for (int mb = 0; mb < active_m16; ++mb) {
        int rows = min(16, chunk_m - mb * 16);
        smem_u.epi[gid][n_off + tid * 2u + 0u] = c[mb][0];
        smem_u.epi[gid][n_off + tid * 2u + 1u] = c[mb][1];
        smem_u.epi[gid + 8u][n_off + tid * 2u + 0u] = c[mb][2];
        smem_u.epi[gid + 8u][n_off + tid * 2u + 1u] = c[mb][3];
        smem_u.epi[gid][n_off + 8u + tid * 2u + 0u] = c[mb][4];
        smem_u.epi[gid][n_off + 8u + tid * 2u + 1u] = c[mb][5];
        smem_u.epi[gid + 8u][n_off + 8u + tid * 2u + 0u] = c[mb][6];
        smem_u.epi[gid + 8u][n_off + 8u + tid * 2u + 1u] = c[mb][7];
        __syncthreads();

        for (int r = (int)warp; r < rows; r += 8) {
            float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[r][idx]);
            float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            v0 = exl3_clamped_relu2_elem(v0 * sv.x, clamp_scale) * dsu.x;
            v1 = exl3_clamped_relu2_elem(v1 * sv.y, clamp_scale) * dsu.y;
            v2 = exl3_clamped_relu2_elem(v2 * sv.z, clamp_scale) * dsu.z;
            v3 = exl3_clamped_relu2_elem(v3 * sv.w, clamp_scale) * dsu.w;
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            int32_t dst_row = pos_base + mb * 16 + r;
            store_f4_as_h4(out_xh_f16 + (size_t)dst_row * N + n0, v0, v1, v2, v3);
        }
        if (mb + 1 < active_m16) __syncthreads();
    }
}

template <int BITS>
__device__ __forceinline__ void exl3_moe_w1_fat64_mixed_kloop_dispatch(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ w_ptr,
    uint16_t (&a_smem)[2][64][32],
    uint32_t (&b_smem_raw)[2][2 * 8 * 16 * 4],
    float (&c)[4][8],
    int active_m16,
    uint32_t warp, uint32_t lane, uint32_t tid_all,
    uint32_t lr, uint32_t lc_chunk, uint32_t swiz_chunk, int32_t lsl,
    uint32_t n_blk, uint32_t tiles_n, uint32_t tiles_k, uint32_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    auto& b_smem = *reinterpret_cast<uint32_t (*)[2][2 * 8 * BITS * 4]>(b_smem_raw);
    if (active_m16 == 1) {
        exl3_moe_w1_fat64_kloop<BITS, 1, 2>(xh, w_ptr, a_smem, b_smem, c,
            warp, lane, tid_all, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K);
    } else if (active_m16 == 2) {
        exl3_moe_w1_fat64_kloop<BITS, 2, 2>(xh, w_ptr, a_smem, b_smem, c,
            warp, lane, tid_all, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K);
    } else if (active_m16 == 3) {
        exl3_moe_w1_fat64_kloop<BITS, 3, 2>(xh, w_ptr, a_smem, b_smem, c,
            warp, lane, tid_all, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K);
    } else {
        exl3_moe_w1_fat64_kloop<BITS, 4, 2>(xh, w_ptr, a_smem, b_smem, c,
            warp, lane, tid_all, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K);
    }
#else
    (void)xh; (void)w_ptr; (void)a_smem; (void)b_smem_raw; (void)c; (void)active_m16;
    (void)warp; (void)lane; (void)tid_all; (void)lr; (void)lc_chunk; (void)swiz_chunk;
    (void)lsl; (void)n_blk; (void)tiles_n; (void)tiles_k; (void)K;
#endif
}

__global__ __launch_bounds__(256, 2) void k_exl3_moe_w1_clamped_relu2_fat64_mixed(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ w1_bytes,
    const uint16_t* __restrict__ w1_svh,
    const uint8_t* __restrict__ exp_bits_x2,
    const uint64_t* __restrict__ exp_offsets_b,
    const uint16_t* __restrict__ w2_suh,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    __half* __restrict__ out_xh_f16,
    uint32_t N, uint32_t K, float clamp_scale,
    const uint32_t* __restrict__ exp_inter = nullptr,
    const uint64_t* __restrict__ exp_inter_offsets = nullptr) {
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    uint32_t le = (uint32_t)active_exps[a_idx];
    uint32_t N_e = exp_inter ? exp_inter[le] : N;
    uint32_t tiles_n = N_e >> 4;
    uint32_t tiles_k = K >> 4;
    if (n_blk * 8u >= tiles_n) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    int32_t chunk_m = min(64, M_e - m_base);
    if (chunk_m <= 0) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    const uint32_t bx2 = (uint32_t)exp_bits_x2[le];
    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(w1_bytes + (size_t)exp_offsets_b[le]);

    __shared__ union {
        struct {
            alignas(16) uint16_t a_smem[2][64][32];
            alignas(16) uint32_t b_smem[2][2 * 8 * 16 * 4];
        } main;
        alignas(16) float epi[16][128];
    } smem_u;

    float c[4][8];
    #pragma unroll
    for (int mb = 0; mb < 4; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    uint32_t lr = threadIdx.x >> 2;
    uint32_t lc_chunk = threadIdx.x & 3u;
    uint32_t swiz_chunk = lc_chunk ^ ((lr >> 1) & 3u);
    int32_t pos_base = s_begin + m_base;
    int32_t lsl = ((int32_t)lr < chunk_m) ? (pos_base + (int32_t)lr) : -1;
    int active_m16 = (chunk_m + 15) >> 4;

    switch (bx2) {
        case 2u:  exl3_moe_w1_fat64_mixed_kloop_dispatch<2>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 3u:  exl3_moe_w1_fat64_mixed_kloop_dispatch<3>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 4u:  exl3_moe_w1_fat64_mixed_kloop_dispatch<4>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 5u:  exl3_moe_w1_fat64_mixed_kloop_dispatch<5>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 6u:  exl3_moe_w1_fat64_mixed_kloop_dispatch<6>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 7u:  exl3_moe_w1_fat64_mixed_kloop_dispatch<7>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 8u:  exl3_moe_w1_fat64_mixed_kloop_dispatch<8>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 9u:  exl3_moe_w1_fat64_mixed_kloop_dispatch<9>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 10u: exl3_moe_w1_fat64_mixed_kloop_dispatch<10>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 11u: exl3_moe_w1_fat64_mixed_kloop_dispatch<11>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 12u: exl3_moe_w1_fat64_mixed_kloop_dispatch<12>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 13u: exl3_moe_w1_fat64_mixed_kloop_dispatch<13>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 14u: exl3_moe_w1_fat64_mixed_kloop_dispatch<14>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 15u: exl3_moe_w1_fat64_mixed_kloop_dispatch<15>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        case 16u: exl3_moe_w1_fat64_mixed_kloop_dispatch<16>(xh, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c, active_m16, warp, lane, threadIdx.x, lr, lc_chunk, swiz_chunk, lsl, n_blk, tiles_n, tiles_k, K); break;
        default: return;
    }

    uint32_t n_off = warp * 16u;
    uint32_t idx = lane * 4u;
    uint32_t n0 = n_blk * 128u + idx;
    uint64_t inter_off = exp_inter_offsets ? exp_inter_offsets[le] : ((uint64_t)le * N);
    float4 sv = load_h4_as_f4(w1_svh + (size_t)inter_off + n0);
    float4 dsu = load_h4_as_f4(w2_suh + (size_t)inter_off + n0);

    for (int mb = 0; mb < active_m16; ++mb) {
        int rows = min(16, chunk_m - mb * 16);
        smem_u.epi[gid][n_off + tid * 2u + 0u] = c[mb][0];
        smem_u.epi[gid][n_off + tid * 2u + 1u] = c[mb][1];
        smem_u.epi[gid + 8u][n_off + tid * 2u + 0u] = c[mb][2];
        smem_u.epi[gid + 8u][n_off + tid * 2u + 1u] = c[mb][3];
        smem_u.epi[gid][n_off + 8u + tid * 2u + 0u] = c[mb][4];
        smem_u.epi[gid][n_off + 8u + tid * 2u + 1u] = c[mb][5];
        smem_u.epi[gid + 8u][n_off + 8u + tid * 2u + 0u] = c[mb][6];
        smem_u.epi[gid + 8u][n_off + 8u + tid * 2u + 1u] = c[mb][7];
        __syncthreads();

        for (int r = (int)warp; r < rows; r += 8) {
            float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[r][idx]);
            float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            v0 = exl3_clamped_relu2_elem(v0 * sv.x, clamp_scale) * dsu.x;
            v1 = exl3_clamped_relu2_elem(v1 * sv.y, clamp_scale) * dsu.y;
            v2 = exl3_clamped_relu2_elem(v2 * sv.z, clamp_scale) * dsu.z;
            v3 = exl3_clamped_relu2_elem(v3 * sv.w, clamp_scale) * dsu.w;
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            int32_t dst_row = pos_base + mb * 16 + r;
            store_f4_as_h4(out_xh_f16 + (size_t)dst_row * N + n0, v0, v1, v2, v3);
        }
        if (mb + 1 < active_m16) __syncthreads();
    }
}

template <int BITS, bool TILED>
__device__ __forceinline__ void moe_w1_clamped_relu2_4w_body(
    const __half* __restrict__ xh,
    const uint32_t* __restrict__ w1_ptr,
    const uint16_t* __restrict__ svh_ptr,
    const uint16_t* __restrict__ dsu_ptr,
    const int32_t* __restrict__ sorted_slots,
    __half* __restrict__ out_xh_f16,
    int32_t s_begin, int32_t m_start, int32_t m_end,
    uint32_t n_blk, uint32_t N, uint32_t K, float clamp_scale,
    uint32_t* my_w, float (&red_smem)[4][8][128], uint32_t out_N_stride = 0u) {
    const uint32_t out_stride = (out_N_stride > 0u) ? out_N_stride : N;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    uint32_t w_per = (tiles_k + 3u) >> 2;
    uint32_t w_tk0 = warp * w_per;
    uint32_t w_tk1 = min(tiles_k, w_tk0 + w_per);

    constexpr uint32_t tile_words = (uint32_t)(BITS * 4);
    constexpr uint32_t blk_int4 = 8u * (uint32_t)BITS;
    constexpr uint32_t N_PASS = (blk_int4 + 31u) >> 5;
    size_t k_stride_int4 = ((size_t)tiles_n * tile_words) >> 2;
    int4* my_w4 = reinterpret_cast<int4*>(my_w);

    for (int32_t m_base = m_start; m_base < m_end; m_base += 8) {
        int32_t chunk_m = min(8, m_end - m_base);
        int32_t sl0 = (gid < (uint32_t)chunk_m) ? sorted_slots[s_begin + m_base + (int32_t)gid] : -1;

        float c0[8][2];
        float c1[8][2];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            c0[nt][0] = 0.0f; c0[nt][1] = 0.0f;
            c1[nt][0] = 0.0f; c1[nt][1] = 0.0f;
        }

        if (w_tk0 < w_tk1) {
            const int4* g_ptr = reinterpret_cast<const int4*>(w1_ptr + ((size_t)w_tk0 * tiles_n + n_blk * 8u) * tile_words);
            int4 cur[N_PASS];
            #pragma unroll
            for (uint32_t p = 0; p < N_PASS; ++p) {
                uint32_t idx4 = p * 32u + lane;
                if (idx4 < blk_int4) cur[p] = ld_trellis_int4(g_ptr + idx4);
            }
            for (uint32_t tk = w_tk0; tk < w_tk1; ++tk) {
                #pragma unroll
                for (uint32_t p = 0; p < N_PASS; ++p) {
                    uint32_t idx4 = p * 32u + lane;
                    if (idx4 < blk_int4) my_w4[idx4] = cur[p];
                }
                __syncwarp();
                g_ptr += k_stride_int4;
                if (tk + 1u < w_tk1) {
                    #pragma unroll
                    for (uint32_t p = 0; p < N_PASS; ++p) {
                        uint32_t idx4 = p * 32u + lane;
                        if (idx4 < blk_int4) cur[p] = ld_trellis_int4(g_ptr + idx4);
                    }
                }
                uint32_t kbase = tk << 4;
                uint32_t a0 = 0u, a2 = 0u;
                if (sl0 >= 0) {
                    const __half* xp0 = xh + (size_t)sl0 * K + kbase;
                    a0 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u));
                    a2 = __ldg(reinterpret_cast<const uint32_t*>(xp0 + tid * 2u + 8u));
                }
                #pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const uint32_t* tp = my_w + (uint32_t)nt * tile_words;
                    uint32_t b00, b01, b10, b11;
                    dq4_mul1_h2_smem<BITS>(tp, t_off0, b00, b01);
                    dq4_mul1_h2_smem<BITS>(tp, t_off1, b10, b11);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    mma_m16n8k16_f32_f16(c0[nt][0], c0[nt][1], d0, d1, a0, 0u, a2, 0u, b00, b01);
                    mma_m16n8k16_f32_f16(c1[nt][0], c1[nt][1], d2, d3, a0, 0u, a2, 0u, b10, b11);
                }
                __syncwarp();
            }
        }

        __syncthreads();
        if (gid < (uint32_t)chunk_m) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                uint32_t n_off = (uint32_t)nt * 16u;
                red_smem[warp][gid][n_off + tid * 2u + 0u] = c0[nt][0];
                red_smem[warp][gid][n_off + tid * 2u + 1u] = c0[nt][1];
                red_smem[warp][gid][n_off + 8u + tid * 2u + 0u] = c1[nt][0];
                red_smem[warp][gid][n_off + 8u + tid * 2u + 1u] = c1[nt][1];
            }
        }
        __syncthreads();

        uint32_t idx = lane * 4u;
        float4 sv = load_h4_as_f4(svh_ptr);
        float4 dsu = load_h4_as_f4(dsu_ptr);
        for (int32_t r = (int32_t)warp; r < chunk_m; r += 4) {
            float v0 = (red_smem[0][r][idx + 0u] + red_smem[1][r][idx + 0u]) + (red_smem[2][r][idx + 0u] + red_smem[3][r][idx + 0u]);
            float v1 = (red_smem[0][r][idx + 1u] + red_smem[1][r][idx + 1u]) + (red_smem[2][r][idx + 1u] + red_smem[3][r][idx + 1u]);
            float v2 = (red_smem[0][r][idx + 2u] + red_smem[1][r][idx + 2u]) + (red_smem[2][r][idx + 2u] + red_smem[3][r][idx + 2u]);
            float v3 = (red_smem[0][r][idx + 3u] + red_smem[1][r][idx + 3u]) + (red_smem[2][r][idx + 3u] + red_smem[3][r][idx + 3u]);
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            v0 = exl3_clamped_relu2_elem(v0 * sv.x, clamp_scale) * dsu.x;
            v1 = exl3_clamped_relu2_elem(v1 * sv.y, clamp_scale) * dsu.y;
            v2 = exl3_clamped_relu2_elem(v2 * sv.z, clamp_scale) * dsu.z;
            v3 = exl3_clamped_relu2_elem(v3 * sv.w, clamp_scale) * dsu.w;
            warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
            int32_t dst_row = TILED ? (s_begin + m_base + r) : sorted_slots[s_begin + m_base + r];
            store_f4_as_h4(out_xh_f16 + (size_t)dst_row * out_stride + n_blk * 128u + idx, v0, v1, v2, v3);
        }
        if (m_base + 8 < m_end) __syncthreads();
    }
}

template <int BITS, bool TILED>
__global__ __launch_bounds__(128, 4) void k_exl3_moe_w1_clamped_relu2_4w(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ w1_bytes,
    const uint16_t* __restrict__ w1_svh,
    uint32_t w1_stride,
    const uint16_t* __restrict__ w2_suh,
    const int32_t* __restrict__ num_items,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    __half* __restrict__ out_xh_f16,
    uint32_t N, uint32_t K, float clamp_scale) {
    uint32_t n_blk = blockIdx.x;
    uint32_t item_id = blockIdx.y;
    if ((int32_t)item_id >= num_items[0]) return;

    uint32_t a_idx = TILED ? (uint32_t)tile_a[item_id] : item_id;
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    int32_t m_start = TILED ? tile_m[item_id] : 0;
    int32_t m_end = TILED ? min(M_e, m_start + 64) : M_e;
    if (m_start >= m_end) return;

    uint32_t le = (uint32_t)active_exps[a_idx];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    __shared__ union {
        alignas(16) uint32_t w_smem[4][8 * BITS * 4];
        float red_smem[4][8][128];
    } sm;

    const uint32_t* w1_ptr = reinterpret_cast<const uint32_t*>(w1_bytes + (size_t)le * w1_stride);
    const uint16_t* svh_ptr = w1_svh + (size_t)le * N + n_blk * 128u + lane * 4u;
    const uint16_t* dsu_ptr = w2_suh + (size_t)le * N + n_blk * 128u + lane * 4u;
    moe_w1_clamped_relu2_4w_body<BITS, TILED>(
        xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16,
        s_begin, m_start, m_end, n_blk, N, K, clamp_scale, sm.w_smem[warp], sm.red_smem);
}

__global__ __launch_bounds__(128, 4) void k_exl3_moe_w1_clamped_relu2_4w_mixed(
    const __half* __restrict__ xh,
    const uint8_t* __restrict__ w1_bytes,
    const uint16_t* __restrict__ w1_svh,
    const uint8_t* __restrict__ exp_bits_x2,
    const uint64_t* __restrict__ exp_offsets_b,
    const uint16_t* __restrict__ w2_suh,
    const int32_t* __restrict__ num_items,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    __half* __restrict__ out_xh_f16,
    uint32_t N, uint32_t K, float clamp_scale,
    const uint32_t* __restrict__ exp_inter = nullptr,
    const uint64_t* __restrict__ exp_inter_offsets = nullptr) {
    uint32_t n_blk = blockIdx.x;
    uint32_t a_idx = blockIdx.y;
    if ((int32_t)a_idx >= num_items[0]) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t M_e = s_end - s_begin;
    if (M_e <= 0) return;

    uint32_t le = (uint32_t)active_exps[a_idx];
    uint32_t N_e = exp_inter ? exp_inter[le] : N;
    if (n_blk * 128u >= N_e) return;

    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    __shared__ union {
        alignas(16) uint32_t w_smem[4][8 * 16 * 4];
        float red_smem[4][8][128];
    } sm;

    const uint32_t bx2 = (uint32_t)exp_bits_x2[le];
    const uint64_t inter_off = exp_inter_offsets ? exp_inter_offsets[le] : ((uint64_t)le * N);
    const uint32_t* w1_ptr = reinterpret_cast<const uint32_t*>(w1_bytes + (size_t)exp_offsets_b[le]);
    const uint16_t* svh_ptr = w1_svh + (size_t)inter_off + n_blk * 128u + lane * 4u;
    const uint16_t* dsu_ptr = w2_suh + (size_t)inter_off + n_blk * 128u + lane * 4u;
    switch (bx2) {
        case 2u:  moe_w1_clamped_relu2_4w_body<2, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 3u:  moe_w1_clamped_relu2_4w_body<3, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 4u:  moe_w1_clamped_relu2_4w_body<4, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 5u:  moe_w1_clamped_relu2_4w_body<5, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 6u:  moe_w1_clamped_relu2_4w_body<6, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 7u:  moe_w1_clamped_relu2_4w_body<7, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 8u:  moe_w1_clamped_relu2_4w_body<8, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 9u:  moe_w1_clamped_relu2_4w_body<9, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 10u: moe_w1_clamped_relu2_4w_body<10, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 11u: moe_w1_clamped_relu2_4w_body<11, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 12u: moe_w1_clamped_relu2_4w_body<12, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 13u: moe_w1_clamped_relu2_4w_body<13, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 14u: moe_w1_clamped_relu2_4w_body<14, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 15u: moe_w1_clamped_relu2_4w_body<15, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        case 16u: moe_w1_clamped_relu2_4w_body<16, false>(xh, w1_ptr, svh_ptr, dsu_ptr, sorted_slots, out_xh_f16, s_begin, 0, M_e, n_blk, N_e, K, clamp_scale, sm.w_smem[warp], sm.red_smem, N); break;
        default: break;
    }
}

__global__ void k_hadamard128_pre_moe_bf16_sorted_fp8(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ suh,
    const float* __restrict__ inv_scale_x,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    uint8_t* __restrict__ out_xh_fp8,
    uint32_t top_k, uint32_t K) {
    uint32_t a_idx = blockIdx.x;
    if ((int32_t)a_idx >= num_active[0]) return;
    uint32_t le = (uint32_t)active_exps[a_idx];
    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    uint32_t blk = blockIdx.y;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t k0 = blk * 128u + lane * 4u;
    const uint16_t* esuh = suh + (size_t)le * K + k0;
    float s0 = half_bits_to_f32(esuh[0]);
    float s1 = half_bits_to_f32(esuh[1]);
    float s2 = half_bits_to_f32(esuh[2]);
    float s3 = half_bits_to_f32(esuh[3]);
    for (int32_t pos = s_begin + (int32_t)warp; pos < s_end; pos += 8) {
        int32_t sl = sorted_slots[pos];
        uint32_t tok = (uint32_t)sl / top_k;
        float isx = inv_scale_x[tok];
        const uint16_t* xrow = x_bf16 + (size_t)tok * K + k0;
        float v0 = __uint_as_float((uint32_t)xrow[0] << 16) * s0;
        float v1 = __uint_as_float((uint32_t)xrow[1] << 16) * s1;
        float v2 = __uint_as_float((uint32_t)xrow[2] << 16) * s2;
        float v3 = __uint_as_float((uint32_t)xrow[3] << 16) * s3;
        warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
        uint32_t packed = pack_f4_to_e4m3x4(v0 * isx, v1 * isx, v2 * isx, v3 * isx);
        *reinterpret_cast<uint32_t*>(out_xh_fp8 + (size_t)pos * K + k0) = packed;
    }
}

template <int BITS, int M_TILE, int ACTIVE_M16>
__device__ __forceinline__ void exl3_moe_w1_fat_fp8_kloop(
    const uint8_t* __restrict__ xh_ptr,
    const uint32_t* __restrict__ w_ptr,
    uint8_t (&a_smem)[3][M_TILE][32],
    uint32_t (&b_smem)[3][2 * 8 * BITS * 4],
    float (&c)[M_TILE / 16][8],
    uint32_t warp, uint32_t lane, uint32_t tid_all,
    uint32_t lr, uint32_t lc_half, uint32_t swiz_half, bool do_a, int32_t lsl,
    uint32_t n_blk, uint32_t tiles_n, uint32_t tiles_k, uint32_t K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr size_t tile_words = (size_t)BITS * 4u;
    constexpr uint32_t n_b_int4_1k = 8u * (uint32_t)BITS;
    constexpr uint32_t n_b_int4_2k = 16u * (uint32_t)BITS;
    uint32_t k_sub_b = (tid_all >= n_b_int4_1k) ? 1u : 0u;
    uint32_t b_idx = tid_all - k_sub_b * n_b_int4_1k;
    bool do_b = (tid_all < n_b_int4_2k);

    if (do_a && lsl < 0 && lr < (uint32_t)(ACTIVE_M16 * 16)) {
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            *reinterpret_cast<int4*>(&a_smem[s][lr][swiz_half * 16u]) = make_int4(0, 0, 0, 0);
        }
    }

    auto issue_stage = [&](uint32_t tk_i, int st) {
        uint32_t kbase = tk_i << 4;
        if (lsl >= 0) {
            cp_async_cg_16(&a_smem[st][lr][swiz_half * 16u],
                           xh_ptr + (size_t)lsl * K + kbase + lc_half * 16u);
        }
        if (do_b) {
            size_t woff = ((size_t)(tk_i + k_sub_b) * tiles_n + n_blk * 8u) * tile_words;
            cp_async_cg_16(&reinterpret_cast<int4*>(b_smem[st])[k_sub_b * n_b_int4_1k + b_idx],
                           &reinterpret_cast<const int4*>(w_ptr + woff)[b_idx]);
        }
        cp_async_commit();
    };

    uint32_t n_iters = tiles_k >> 1;
    uint32_t pref = min(n_iters, 2u);
    for (uint32_t p = 0u; p < pref; ++p) issue_stage(p << 1, (int)p);

    int t_off0 = (int)(lane * 8u);
    int t_off1 = t_off0 + 4;

    for (uint32_t it = 0u; it < n_iters; ++it) {
        int cur = (int)(it % 3u);
        if (it + 2u < n_iters) {
            issue_stage((it + 2u) << 1, (int)((it + 2u) % 3u));
            cp_async_wait<2>();
        } else if (it + 1u < n_iters) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint32_t* my_b0 = b_smem[cur] + (size_t)warp * tile_words;
        const uint32_t* my_b1 = b_smem[cur] + ((size_t)8u + warp) * tile_words;
        uint32_t h00, h01, h10, h11, g00, g01, g10, g11;
        dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off0, h00, h01);
        dq4_mul1_h2_smem_shfr<BITS>(my_b0, t_off1, h10, h11);
        dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off0, g00, g01);
        dq4_mul1_h2_smem_shfr<BITS>(my_b1, t_off1, g10, g11);

        uint32_t b0_lo = cvt_f16x4_to_e4m3x4_shfl(h00, h01, lane);
        uint32_t b0_hi = cvt_f16x4_to_e4m3x4_shfl(g00, g01, lane);
        uint32_t b1_lo = cvt_f16x4_to_e4m3x4_shfl(h10, h11, lane);
        uint32_t b1_hi = cvt_f16x4_to_e4m3x4_shfl(g10, g11, lane);

        uint32_t a_row_lane = lane & 15u;
        uint32_t a_col_blk = (lane >> 4) ^ ((a_row_lane >> 1) & 1u);
        #pragma unroll
        for (int mb = 0; mb < ACTIVE_M16; ++mb) {
            uint32_t a0, a1, a2, a3;
            prefill_dense_ldmatrix_x4(a0, a1, a2, a3,
                                      &a_smem[cur][mb * 16 + a_row_lane][a_col_blk * 16u]);
            mma_m16n8k32_e4m3_f32(c[mb][0], c[mb][1], c[mb][2], c[mb][3], a0, a1, a2, a3, b0_lo, b0_hi);
            mma_m16n8k32_e4m3_f32(c[mb][4], c[mb][5], c[mb][6], c[mb][7], a0, a1, a2, a3, b1_lo, b1_hi);
        }
        __syncthreads();
    }
#else
    (void)xh_ptr; (void)w_ptr; (void)a_smem; (void)b_smem; (void)c;
    (void)warp; (void)lane; (void)tid_all; (void)lr; (void)lc_half;
    (void)swiz_half; (void)do_a; (void)lsl; (void)n_blk; (void)tiles_n; (void)tiles_k; (void)K;
#endif
}

template <int BITS, int M_TILE>
__global__ __launch_bounds__(256, 2) void k_exl3_moe_w1_clamped_relu2_fat_fp8(
    const uint8_t* __restrict__ xh_fp8,
    const float* __restrict__ scale_x,
    const uint8_t* __restrict__ w1_bytes,
    const uint16_t* __restrict__ w1_svh,
    uint32_t w1_stride,
    const uint16_t* __restrict__ w2_suh,
    const int32_t* __restrict__ num_tiles,
    const int32_t* __restrict__ tile_a,
    const int32_t* __restrict__ tile_m,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_slots,
    uint8_t* __restrict__ out_xh_fp8,
    uint32_t top_k, uint32_t N, uint32_t K, float clamp_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t n_blk = blockIdx.x;
    uint32_t tile_id = blockIdx.y;
    if ((int32_t)tile_id >= num_tiles[0]) return;

    uint32_t a_idx = (uint32_t)tile_a[tile_id];
    int32_t m_base = tile_m[tile_id];
    uint32_t le = (uint32_t)active_exps[a_idx];
    uint32_t tiles_n = N >> 4;
    uint32_t tiles_k = K >> 4;
    if (n_blk * 8u >= tiles_n) return;

    int32_t s_begin = exp_offsets[a_idx];
    int32_t s_end = exp_offsets[a_idx + 1u];
    int32_t pos_base = s_begin + m_base;
    int32_t chunk_m = min((int32_t)M_TILE, s_end - pos_base);
    if (chunk_m <= 0) return;

    uint32_t tid_all = threadIdx.x;
    uint32_t warp = tid_all >> 5;
    uint32_t lane = tid_all & 31u;

    constexpr int M16 = M_TILE / 16;
    __shared__ union {
        struct {
            uint8_t a_smem[3][M_TILE][32];
            uint32_t b_smem[3][2 * 8 * BITS * 4];
        } main;
        float epi[16][128];
    } smem_u;
    __shared__ int32_t sl_smem[M_TILE];

    for (uint32_t i = tid_all; i < (uint32_t)chunk_m; i += 256u) {
        sl_smem[i] = sorted_slots[pos_base + (int32_t)i];
    }

    float c[M16][8];
    #pragma unroll
    for (int mb = 0; mb < M16; ++mb) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) c[mb][j] = 0.0f;
    }

    const uint32_t* w_ptr = reinterpret_cast<const uint32_t*>(w1_bytes + (size_t)le * w1_stride);
    uint32_t lr = tid_all >> 1;
    uint32_t lc_half = tid_all & 1u;
    uint32_t swiz_half = lc_half ^ ((lr >> 1) & 1u);
    bool do_a = (lr < (uint32_t)M_TILE);
    int32_t lsl = (do_a && (int32_t)lr < chunk_m) ? (pos_base + (int32_t)lr) : -1;

    int active_m16 = (chunk_m + 15) >> 4;
    if constexpr (M_TILE == 64) {
        if (active_m16 == 1) {
            exl3_moe_w1_fat_fp8_kloop<BITS, 64, 1>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 2) {
            exl3_moe_w1_fat_fp8_kloop<BITS, 64, 2>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 3) {
            exl3_moe_w1_fat_fp8_kloop<BITS, 64, 3>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        } else {
            exl3_moe_w1_fat_fp8_kloop<BITS, 64, 4>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        }
    } else {
        if (active_m16 <= 2) {
            exl3_moe_w1_fat_fp8_kloop<BITS, 128, 2>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 3) {
            exl3_moe_w1_fat_fp8_kloop<BITS, 128, 3>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 4) {
            exl3_moe_w1_fat_fp8_kloop<BITS, 128, 4>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 5) {
            exl3_moe_w1_fat_fp8_kloop<BITS, 128, 5>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        } else if (active_m16 == 6) {
            exl3_moe_w1_fat_fp8_kloop<BITS, 128, 6>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        } else {
            exl3_moe_w1_fat_fp8_kloop<BITS, 128, 8>(xh_fp8, w_ptr, smem_u.main.a_smem, smem_u.main.b_smem, c,
                warp, lane, tid_all, lr, lc_half, swiz_half, do_a, lsl, n_blk, tiles_n, tiles_k, K);
        }
    }

    uint32_t idx = lane * 4u;
    uint32_t n0 = n_blk * 128u + idx;
    const uint16_t* w1s = w1_svh + (size_t)le * N + n0;
    float s0 = half_bits_to_f32(w1s[0]);
    float s1 = half_bits_to_f32(w1s[1]);
    float s2 = half_bits_to_f32(w1s[2]);
    float s3 = half_bits_to_f32(w1s[3]);
    const uint16_t* w2s = w2_suh + (size_t)le * N + n0;
    float dsu0 = half_bits_to_f32(w2s[0]);
    float dsu1 = half_bits_to_f32(w2s[1]);
    float dsu2 = half_bits_to_f32(w2s[2]);
    float dsu3 = half_bits_to_f32(w2s[3]);

    uint32_t gid = lane >> 2;
    uint32_t tid = lane & 3u;
    uint32_t n_off = warp * 16u;

    for (int mb = 0; mb < M16; ++mb) {
        int32_t sub_m = min(16, chunk_m - mb * 16);
        if (sub_m <= 0) break;
        *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + tid * 2u]) = make_float2(c[mb][0], c[mb][1]);
        *reinterpret_cast<float2*>(&smem_u.epi[gid + 8u][n_off + tid * 2u]) = make_float2(c[mb][2], c[mb][3]);
        *reinterpret_cast<float2*>(&smem_u.epi[gid][n_off + 8u + tid * 2u]) = make_float2(c[mb][4], c[mb][5]);
        *reinterpret_cast<float2*>(&smem_u.epi[gid + 8u][n_off + 8u + tid * 2u]) = make_float2(c[mb][6], c[mb][7]);
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int32_t r_sub = (int32_t)warp + pass * 8;
            if (r_sub < sub_m) {
                int32_t sl = sl_smem[mb * 16 + r_sub];
                float sx = scale_x[(uint32_t)sl / top_k];
                float4 v = *reinterpret_cast<const float4*>(&smem_u.epi[r_sub][idx]);
                warp_fwht128_f4(v.x, v.y, v.z, v.w, (int)lane);
                float v0 = exl3_clamped_relu2_elem(v.x * (s0 * sx), clamp_scale) * dsu0;
                float v1 = exl3_clamped_relu2_elem(v.y * (s1 * sx), clamp_scale) * dsu1;
                float v2 = exl3_clamped_relu2_elem(v.z * (s2 * sx), clamp_scale) * dsu2;
                float v3 = exl3_clamped_relu2_elem(v.w * (s3 * sx), clamp_scale) * dsu3;
                warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
                constexpr float kDownActFp8Scale = 0.25f;
                __half2 p01 = __floats2half2_rn(v0 * kDownActFp8Scale, v1 * kDownActFp8Scale);
                __half2 p23 = __floats2half2_rn(v2 * kDownActFp8Scale, v3 * kDownActFp8Scale);
                uint32_t h01, h23;
                memcpy(&h01, &p01, 4);
                memcpy(&h23, &p23, 4);
                uint16_t e01, e23;
                asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e01) : "r"(h01));
                asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e23) : "r"(h23));
                uint32_t packed = (uint32_t)e01 | ((uint32_t)e23 << 16);
                int32_t out_row = pos_base + mb * 16 + r_sub;
                *reinterpret_cast<uint32_t*>(out_xh_fp8 + (size_t)out_row * N + n0) = packed;
            }
        }
        if (mb + 1 < M16 && (mb + 1) * 16 < chunk_m) __syncthreads();
    }
#else
    (void)xh_fp8; (void)scale_x; (void)w1_bytes; (void)w1_svh; (void)w1_stride;
    (void)w2_suh; (void)num_tiles; (void)tile_a; (void)tile_m; (void)active_exps;
    (void)exp_offsets; (void)sorted_slots; (void)out_xh_fp8; (void)top_k; (void)N; (void)K; (void)clamp_scale;
#endif
}

void launch_exl3_moe_w1_clamped_relu2(
    const uint16_t* x_bf16,
    const uint8_t* w1_trellis, const uint16_t* w1_suh, const uint16_t* w1_svh,
    uint32_t w1_bits, uint32_t w1_stride_bytes,
    const int32_t* topk_ids,
    float* xh_scratch, uint16_t* out_xh_f16,
    const uint16_t* w2_suh,
    uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
    uint32_t e_start, uint32_t e_count, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* d_exp_bits_x2, const uint64_t* d_exp_offsets,
    const uint32_t* d_exp_inter, const uint64_t* d_exp_inter_offsets) {
    moe_group_scratch().last_out_act_fp8 = false;
    if (T == 0u || top_k == 0u || N == 0u || K == 0u || e_count == 0u) return;
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("EXL3 MoE w1_clamped_relu2 requires N and K divisible by 128");
    }
    if (e_count > 512u) {
        throw std::runtime_error("EXL3 MoE w1_clamped_relu2 requires e_count <= 512");
    }
    const bool var_inter = (d_exp_inter != nullptr && d_exp_inter_offsets != nullptr);
    const bool mixed = (d_exp_bits_x2 != nullptr && d_exp_offsets != nullptr) || var_inter;
    uint32_t slots = T * top_k;
    uint32_t max_act = std::min<uint32_t>(slots, e_count);
    bool want_tiles = (T > 32u);
    moe_group_scratch().last_out_act_sorted = want_tiles;
    moe_group_scratch().last_out_act_ptr = out_xh_f16;
    moe_group_scratch().last_out_act_stream = stream;
    bool use_fp8 = want_tiles && !mixed && exl3_moe_fp8_enabled() && ((K & 31u) == 0u);
    uint32_t tile_m_step = (use_fp8 && T >= 1024u) ? 128u : 64u;
    uint32_t max_tiles = (tile_m_step == 128u) ? ((slots >> 7) + max_act + 1u) : ((slots >> 6) + max_act + 1u);
    uint32_t max_tiles_alloc = (slots >> 6) + max_act + 1u;
    size_t need = 1u + (size_t)e_count + ((size_t)e_count + 1u) + (size_t)slots + 1u + 2u * (size_t)max_tiles_alloc;
    int32_t* meta = moe_group_scratch().ensure(need);
    int32_t* d_na = meta;
    int32_t* d_ae = d_na + 1;
    int32_t* d_off = d_ae + e_count;
    int32_t* d_sl = d_off + e_count + 1;
    int32_t* d_nt = d_sl + slots;
    int32_t* d_ta = d_nt + 1;
    int32_t* d_tm = d_ta + max_tiles_alloc;
    moe_group_scratch().last_tile_m_step = tile_m_step;
    k_exl3_moe_group_slots<<<1, 256, 0, stream>>>(
        topk_ids, slots, e_start, e_count, d_na, d_ae, d_off, d_sl,
        want_tiles ? d_nt : nullptr, want_tiles ? d_ta : nullptr, want_tiles ? d_tm : nullptr, tile_m_step);

    if (use_fp8) {
        float* d_sx = moe_group_scratch().ensure_scales((size_t)T * 2u);
        float* d_isx = d_sx + T;
        k_moe_token_scale_fp8<true><<<(T + 7u) / 8u, 256u, 0, stream>>>(x_bf16, d_sx, d_isx, T, K);
        uint8_t* xh_fp8 = reinterpret_cast<uint8_t*>(xh_scratch);
        uint8_t* out_fp8 = reinterpret_cast<uint8_t*>(out_xh_f16);
        k_hadamard128_pre_moe_bf16_sorted_fp8<<<dim3(max_act, K / 128u, 1u), 256u, 0, stream>>>(
            x_bf16, w1_suh, d_isx, d_na, d_ae, d_off, d_sl, xh_fp8, top_k, K);
        dim3 grid(N / 128u, max_tiles, 1u);
        moe_group_scratch().last_out_act_fp8 = true;
        moe_group_scratch().last_out_act_ptr = out_xh_f16;
        moe_group_scratch().last_out_act_stream = stream;
        if (tile_m_step == 128u) {
            switch (w1_bits) {
                case 2: k_exl3_moe_w1_clamped_relu2_fat_fp8<2, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 3: k_exl3_moe_w1_clamped_relu2_fat_fp8<3, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 4: k_exl3_moe_w1_clamped_relu2_fat_fp8<4, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 5: k_exl3_moe_w1_clamped_relu2_fat_fp8<5, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 6: k_exl3_moe_w1_clamped_relu2_fat_fp8<6, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 7: k_exl3_moe_w1_clamped_relu2_fat_fp8<7, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 8: k_exl3_moe_w1_clamped_relu2_fat_fp8<8, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 9: k_exl3_moe_w1_clamped_relu2_fat_fp8<9, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 10: k_exl3_moe_w1_clamped_relu2_fat_fp8<10, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 11: k_exl3_moe_w1_clamped_relu2_fat_fp8<11, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 12: k_exl3_moe_w1_clamped_relu2_fat_fp8<12, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 13: k_exl3_moe_w1_clamped_relu2_fat_fp8<13, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 14: k_exl3_moe_w1_clamped_relu2_fat_fp8<14, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 15: k_exl3_moe_w1_clamped_relu2_fat_fp8<15, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                case 16: k_exl3_moe_w1_clamped_relu2_fat_fp8<16, 128><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
                default: throw std::runtime_error("Unsupported EXL3 MoE w1 bitrate: " + std::to_string(w1_bits));
            }
        }
        switch (w1_bits) {
            case 2: k_exl3_moe_w1_clamped_relu2_fat_fp8<2, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 3: k_exl3_moe_w1_clamped_relu2_fat_fp8<3, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 4: k_exl3_moe_w1_clamped_relu2_fat_fp8<4, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 5: k_exl3_moe_w1_clamped_relu2_fat_fp8<5, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 6: k_exl3_moe_w1_clamped_relu2_fat_fp8<6, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 7: k_exl3_moe_w1_clamped_relu2_fat_fp8<7, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 8: k_exl3_moe_w1_clamped_relu2_fat_fp8<8, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 9: k_exl3_moe_w1_clamped_relu2_fat_fp8<9, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 10: k_exl3_moe_w1_clamped_relu2_fat_fp8<10, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 11: k_exl3_moe_w1_clamped_relu2_fat_fp8<11, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 12: k_exl3_moe_w1_clamped_relu2_fat_fp8<12, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 13: k_exl3_moe_w1_clamped_relu2_fat_fp8<13, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 14: k_exl3_moe_w1_clamped_relu2_fat_fp8<14, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 15: k_exl3_moe_w1_clamped_relu2_fat_fp8<15, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            case 16: k_exl3_moe_w1_clamped_relu2_fat_fp8<16, 64><<<grid, 256, 0, stream>>>(xh_fp8, d_sx, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_fp8, top_k, N, K, clamp_scale); return;
            default: throw std::runtime_error("Unsupported EXL3 MoE w1 bitrate: " + std::to_string(w1_bits));
        }
    }

    __half* xh_f16 = reinterpret_cast<__half*>(xh_scratch);
    __half* out_h = reinterpret_cast<__half*>(out_xh_f16);
    if (want_tiles) {
        k_hadamard128_pre_moe_bf16_sorted_f16<<<dim3(max_act, K / 128u, 1u), 256u, 0, stream>>>(
            x_bf16, w1_suh, d_na, d_ae, d_off, d_sl, xh_f16, top_k, K);
        dim3 grid(N / 128u, max_tiles, 1u);
        if (mixed) {
            k_exl3_moe_w1_clamped_relu2_fat64_mixed<<<grid, 256, 0, stream>>>(
                xh_f16, w1_trellis, w1_svh, d_exp_bits_x2, d_exp_offsets, w2_suh,
                d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale,
                d_exp_inter, d_exp_inter_offsets);
            return;
        }
        switch (w1_bits) {
            case 2: k_exl3_moe_w1_clamped_relu2_fat64<2><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 3: k_exl3_moe_w1_clamped_relu2_fat64<3><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 4: k_exl3_moe_w1_clamped_relu2_fat64<4><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 5: k_exl3_moe_w1_clamped_relu2_fat64<5><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 6: k_exl3_moe_w1_clamped_relu2_fat64<6><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 7: k_exl3_moe_w1_clamped_relu2_fat64<7><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 8: k_exl3_moe_w1_clamped_relu2_fat64<8><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 9: k_exl3_moe_w1_clamped_relu2_fat64<9><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 10: k_exl3_moe_w1_clamped_relu2_fat64<10><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 11: k_exl3_moe_w1_clamped_relu2_fat64<11><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 12: k_exl3_moe_w1_clamped_relu2_fat64<12><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 13: k_exl3_moe_w1_clamped_relu2_fat64<13><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 14: k_exl3_moe_w1_clamped_relu2_fat64<14><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 15: k_exl3_moe_w1_clamped_relu2_fat64<15><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            case 16: k_exl3_moe_w1_clamped_relu2_fat64<16><<<grid, 256, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_nt, d_ta, d_tm, d_ae, d_off, out_h, N, K, clamp_scale); return;
            default: throw std::runtime_error("Unsupported EXL3 MoE w1 bitrate: " + std::to_string(w1_bits));
        }
    } else {
        uint32_t wpb = hadamard_warps_per_block(slots);
        k_hadamard128_pre_moe_bf16_to_f16<<<dim3((slots + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
            x_bf16, w1_suh, topk_ids, xh_f16, T, top_k, K, e_start, e_count);
        dim3 grid(N / 128u, max_act, 1u);
        if (mixed) {
            k_exl3_moe_w1_clamped_relu2_4w_mixed<<<grid, 128, 0, stream>>>(
                xh_f16, w1_trellis, w1_svh, d_exp_bits_x2, d_exp_offsets, w2_suh, d_na, d_ae, d_off, d_sl, out_h, N, K, clamp_scale,
                d_exp_inter, d_exp_inter_offsets);
            return;
        }
        switch (w1_bits) {
            case 2: k_exl3_moe_w1_clamped_relu2_4w<2, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 3: k_exl3_moe_w1_clamped_relu2_4w<3, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 4: k_exl3_moe_w1_clamped_relu2_4w<4, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 5: k_exl3_moe_w1_clamped_relu2_4w<5, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 6: k_exl3_moe_w1_clamped_relu2_4w<6, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 7: k_exl3_moe_w1_clamped_relu2_4w<7, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 8: k_exl3_moe_w1_clamped_relu2_4w<8, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 9: k_exl3_moe_w1_clamped_relu2_4w<9, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 10: k_exl3_moe_w1_clamped_relu2_4w<10, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 11: k_exl3_moe_w1_clamped_relu2_4w<11, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 12: k_exl3_moe_w1_clamped_relu2_4w<12, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 13: k_exl3_moe_w1_clamped_relu2_4w<13, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 14: k_exl3_moe_w1_clamped_relu2_4w<14, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 15: k_exl3_moe_w1_clamped_relu2_4w<15, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            case 16: k_exl3_moe_w1_clamped_relu2_4w<16, false><<<grid, 128, 0, stream>>>(xh_f16, w1_trellis, w1_svh, w1_stride_bytes, w2_suh, d_na, nullptr, nullptr, d_ae, d_off, d_sl, out_h, N, K, clamp_scale); return;
            default: throw std::runtime_error("Unsupported EXL3 MoE w1 bitrate: " + std::to_string(w1_bits));
        }
    }
}

void preallocate_exl3_scratch(size_t splitk_elems, size_t moe_meta_elems, cudaStream_t stream) {
    if (splitk_elems > 0u) {
        (void)splitk_scratch(stream).ensure(splitk_elems);
    }
    if (moe_meta_elems > 0u) {
        (void)moe_group_scratch().ensure(moe_meta_elems);
        (void)moe_group_scratch().ensure_scales(16384u);
    }
}

void launch_exl3_moe_down_accum(const float* act,
                                const uint8_t* down_trellis, const uint16_t* down_suh, const uint16_t* down_svh,
                                uint32_t down_bits, uint32_t down_stride_bytes,
                                const int32_t* topk_ids, const float* topk_w,
                                float* xh_scratch, float* out_hidden,
                                uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                uint32_t e_start, uint32_t e_count,
                                cudaStream_t stream,
                                bool reuse_group_meta,
                                bool act_is_f16_xh,
                                const Exl3FoldedShexp* folded_shexp,
                                const Exl3ParitySplit* parity,
                                bool unreduced_slots,
                                const uint8_t* d_exp_bits_x2, const uint64_t* d_exp_offsets,
                                const uint32_t* d_exp_inter, const uint64_t* d_exp_inter_offsets) {
    if (T == 0u || top_k == 0u || N == 0u || K == 0u || e_count == 0u) return;
    const bool var_inter = (d_exp_inter != nullptr);
    if ((d_exp_bits_x2 != nullptr) != (d_exp_offsets != nullptr)) {
        throw std::runtime_error("EXL3 MoE down partial mixed-bit inputs are not supported");
    }
    const bool mixed = (d_exp_bits_x2 != nullptr && d_exp_offsets != nullptr) || var_inter;
    if (unreduced_slots && e_count > 512u) {
        throw std::runtime_error("EXL3 MoE down unreduced_slots requires e_count <= 512");
    }
    const uint32_t out_top_k = unreduced_slots ? 1u : top_k;
    uint32_t odd_K = (parity && parity->odd_inter > 0u) ? parity->odd_inter : 0u;
    if ((N & 127u) != 0u || (K & 127u) != 0u || (odd_K & 127u) != 0u) {
        throw std::runtime_error("EXL3 MoE down requires N and K divisible by 128");
    }
    if (act_is_f16_xh && (T < 1u || e_count > 512u)) {
        throw std::runtime_error("EXL3 MoE down act_is_f16_xh requires T >= 1 and e_count <= 512");
    }
    uint32_t slots = T * top_k;
    uint32_t n_blocks = N / 128u;
    if (T >= 1u && e_count <= 512u) {
        const __half* xh_f16 = nullptr;
        if (act_is_f16_xh) {
            xh_f16 = reinterpret_cast<const __half*>(act);
        } else {
            __half* xh_buf = reinterpret_cast<__half*>(xh_scratch);
            uint32_t wpb = hadamard_warps_per_block(slots);
            k_hadamard128_pre_moe_f16<<<dim3((slots + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
                act, down_suh, topk_ids, xh_buf, T, top_k, K, e_start, e_count, true, d_exp_inter, d_exp_inter_offsets);
            xh_f16 = xh_buf;
        }
        uint32_t max_act = std::min<uint32_t>(slots, e_count);
        bool use_fp8_down_act = (act_is_f16_xh && moe_group_scratch().last_out_act_fp8 &&
                                 moe_group_scratch().last_out_act_ptr == act && moe_group_scratch().last_out_act_stream == stream);
        uint32_t tile_m_step = (T > 32u && reuse_group_meta) ? moe_group_scratch().last_tile_m_step
                                                             : ((T > 5120u && down_bits <= 8) ? 128u : 64u);
        bool rebuild_tiles_only = false;
        if (tile_m_step == 128u && down_bits > 8 && !use_fp8_down_act) {
            tile_m_step = 64u;
            rebuild_tiles_only = reuse_group_meta;
        }
        uint32_t max_tiles = (tile_m_step == 128u) ? ((slots >> 7) + max_act + 1u) : ((slots >> 6) + max_act + 1u);
        uint32_t max_tiles_alloc = (slots >> 6) + max_act + 1u;
        size_t need = 1u + (size_t)e_count + ((size_t)e_count + 1u) + (size_t)slots + 1u + 2u * (size_t)max_tiles_alloc;
        int32_t* meta = moe_group_scratch().ensure(need);
        int32_t* d_na = meta;
        int32_t* d_ae = d_na + 1;
        int32_t* d_off = d_ae + e_count;
        int32_t* d_sl = d_off + e_count + 1;
        int32_t* d_nt = d_sl + slots;
        int32_t* d_ta = d_nt + 1;
        int32_t* d_tm = d_ta + max_tiles_alloc;
        const bool act_is_sorted = !(act_is_f16_xh && reuse_group_meta &&
                                     moe_group_scratch().last_out_act_ptr == act &&
                                     moe_group_scratch().last_out_act_stream == stream &&
                                     !moe_group_scratch().last_out_act_sorted);
        if (!reuse_group_meta) {
            moe_group_scratch().last_tile_m_step = tile_m_step;
            k_exl3_moe_group_slots<<<1, 256, 0, stream>>>(topk_ids, slots, e_start, e_count, d_na, d_ae, d_off, d_sl,
                                                          (!mixed && T > 32u) ? d_nt : nullptr, (!mixed && T > 32u) ? d_ta : nullptr, (!mixed && T > 32u) ? d_tm : nullptr, tile_m_step);
        } else if (rebuild_tiles_only && !mixed && act_is_sorted) {
            moe_group_scratch().last_tile_m_step = tile_m_step;
            k_exl3_moe_rebuild_tiles<<<1, 1, 0, stream>>>(d_na, d_off, d_nt, d_ta, d_tm, tile_m_step);
        }
        if (mixed) {
            const bool mixed_xh_sorted = act_is_f16_xh && reuse_group_meta &&
                                         moe_group_scratch().last_out_act_ptr == act &&
                                         moe_group_scratch().last_out_act_stream == stream &&
                                         moe_group_scratch().last_out_act_sorted;
            uint32_t sk = (T <= 4u && (K >> 4) >= 16u) ? 2u : 1u;
            dim3 grid(n_blocks, max_act, sk);
            k_exl3_moe_down_4w_ksplit_mixed<<<grid, 128, 0, stream>>>(
                xh_f16, down_trellis, down_svh, d_exp_bits_x2, d_exp_offsets,
                topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, mixed_xh_sorted, d_exp_inter);
            return;
        }
        if (T > 32u && act_is_sorted) {
            const uint8_t* dbo = parity ? parity->down_trellis_odd : nullptr;
            uint32_t dsto = parity ? parity->down_stride_odd : 0u;
            if (tile_m_step == 128u) {
                dim3 grid128((N + 127u) / 128u, max_tiles, 1u);
                if (use_fp8_down_act) {
                    moe_group_scratch().last_out_act_fp8 = false;
                    const uint8_t* xh_fp8 = reinterpret_cast<const uint8_t*>(act);
                    switch (down_bits) {
                        case 2: k_exl3_moe_down_fat128_fp8<2, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 3: k_exl3_moe_down_fat128_fp8<3, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 4: k_exl3_moe_down_fat128_fp8<4, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 5: k_exl3_moe_down_fat128_fp8<5, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 6: k_exl3_moe_down_fat128_fp8<6, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 7: k_exl3_moe_down_fat128_fp8<7, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 8: k_exl3_moe_down_fat128_fp8<8, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 9: k_exl3_moe_down_fat128_fp8<9, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 10: k_exl3_moe_down_fat128_fp8<10, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 11: k_exl3_moe_down_fat128_fp8<11, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 12: k_exl3_moe_down_fat128_fp8<12, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 13: k_exl3_moe_down_fat128_fp8<13, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 14: k_exl3_moe_down_fat128_fp8<14, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 15: k_exl3_moe_down_fat128_fp8<15, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 16: k_exl3_moe_down_fat128_fp8<16, false, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        default: throw std::runtime_error("Unsupported EXL3 MoE down fat128 FP8 bitrate: " + std::to_string(down_bits));
                    }
                }
                if (act_is_f16_xh) {
                    switch (down_bits) {
                        case 2: k_exl3_moe_down_fat128<2, false, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 3: k_exl3_moe_down_fat128<3, false, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 4: k_exl3_moe_down_fat128<4, false, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 5: k_exl3_moe_down_fat128<5, false, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 6: k_exl3_moe_down_fat128<6, false, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 7: k_exl3_moe_down_fat128<7, false, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        case 8: k_exl3_moe_down_fat128<8, false, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                        default: throw std::runtime_error("Unsupported EXL3 MoE down fat128 bitrate: " + std::to_string(down_bits));
                    }
                }
                switch (down_bits) {
                    case 2: k_exl3_moe_down_fat128<2, false, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 3: k_exl3_moe_down_fat128<3, false, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 4: k_exl3_moe_down_fat128<4, false, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 5: k_exl3_moe_down_fat128<5, false, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 6: k_exl3_moe_down_fat128<6, false, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 7: k_exl3_moe_down_fat128<7, false, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 8: k_exl3_moe_down_fat128<8, false, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    default: throw std::runtime_error("Unsupported EXL3 MoE down fat128 bitrate: " + std::to_string(down_bits));
                }
            }
            dim3 grid((N + 255u) / 256u, max_tiles, 1u);
            if (use_fp8_down_act) {
                moe_group_scratch().last_out_act_fp8 = false;
                const uint8_t* xh_fp8 = reinterpret_cast<const uint8_t*>(act);
                switch (down_bits) {
                    case 2: k_exl3_moe_down_fat64_fp8<2, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 3: k_exl3_moe_down_fat64_fp8<3, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 4: k_exl3_moe_down_fat64_fp8<4, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 5: k_exl3_moe_down_fat64_fp8<5, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 6: k_exl3_moe_down_fat64_fp8<6, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 7: k_exl3_moe_down_fat64_fp8<7, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 8: k_exl3_moe_down_fat64_fp8<8, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 9: k_exl3_moe_down_fat64_fp8<9, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 10: k_exl3_moe_down_fat64_fp8<10, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 11: k_exl3_moe_down_fat64_fp8<11, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 12: k_exl3_moe_down_fat64_fp8<12, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 13: k_exl3_moe_down_fat64_fp8<13, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 14: k_exl3_moe_down_fat64_fp8<14, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 15: k_exl3_moe_down_fat64_fp8<15, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 16: k_exl3_moe_down_fat64_fp8<16, false, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    default: throw std::runtime_error("Unsupported EXL3 MoE down bitrate: " + std::to_string(down_bits));
                }
            }
            if (act_is_f16_xh) {
                switch (down_bits) {
                    case 2: k_exl3_moe_down_fat64<2, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 3: k_exl3_moe_down_fat64<3, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 4: k_exl3_moe_down_fat64<4, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 5: k_exl3_moe_down_fat64<5, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 6: k_exl3_moe_down_fat64<6, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 7: k_exl3_moe_down_fat64<7, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 8: k_exl3_moe_down_fat64<8, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 9: k_exl3_moe_down_fat64<9, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 10: k_exl3_moe_down_fat64<10, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 11: k_exl3_moe_down_fat64<11, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 12: k_exl3_moe_down_fat64<12, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 13: k_exl3_moe_down_fat64<13, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 14: k_exl3_moe_down_fat64<14, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 15: k_exl3_moe_down_fat64<15, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    case 16: k_exl3_moe_down_fat64<16, false, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                    default: throw std::runtime_error("Unsupported EXL3 MoE down bitrate: " + std::to_string(down_bits));
                }
            }
            switch (down_bits) {
                case 2: k_exl3_moe_down_fat64<2, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 3: k_exl3_moe_down_fat64<3, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 4: k_exl3_moe_down_fat64<4, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 5: k_exl3_moe_down_fat64<5, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 6: k_exl3_moe_down_fat64<6, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 7: k_exl3_moe_down_fat64<7, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 8: k_exl3_moe_down_fat64<8, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 9: k_exl3_moe_down_fat64<9, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 10: k_exl3_moe_down_fat64<10, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 11: k_exl3_moe_down_fat64<11, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 12: k_exl3_moe_down_fat64<12, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 13: k_exl3_moe_down_fat64<13, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 14: k_exl3_moe_down_fat64<14, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 15: k_exl3_moe_down_fat64<15, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                case 16: k_exl3_moe_down_fat64<16, false, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, dbo, dsto, odd_K); return;
                default: throw std::runtime_error("Unsupported EXL3 MoE down bitrate: " + std::to_string(down_bits));
            }
        }
        if (T <= 32u) {
            uint32_t sk = (T <= 10u && (K / 16u) >= 64u && (odd_K == 0u || (odd_K / 16u) >= 64u)) ? 2u : 1u;
            bool use_folded = (parity == nullptr && folded_shexp != nullptr && act_is_f16_xh);
            dim3 grid(n_blocks, max_act + (use_folded ? 1u : 0u), sk);
            if (use_folded) {
                uint32_t sb = folded_shexp->down_bits;
                #define LAUNCH_FOLDED_DOWN(RB, SB) \
                    k_exl3_moe_down_4w_ksplit<RB, SB><<<grid, 128, 0, stream>>>( \
                        xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, \
                        out_hidden, out_top_k, N, K, sk, folded_shexp->down_trellis, folded_shexp->down_svh, T, slots); return
                if (down_bits == 6u && sb == 10u) { LAUNCH_FOLDED_DOWN(6, 10); }
                else if (down_bits == 6u && sb == 6u) { LAUNCH_FOLDED_DOWN(6, 6); }
                else if (down_bits == 6u && sb == 8u) { LAUNCH_FOLDED_DOWN(6, 8); }
                else if (down_bits == 6u && sb == 12u) { LAUNCH_FOLDED_DOWN(6, 12); }
                else if (down_bits == 8u && sb == 8u) { LAUNCH_FOLDED_DOWN(8, 8); }
                else if (down_bits == 8u && sb == 10u) { LAUNCH_FOLDED_DOWN(8, 10); }
                else if (down_bits == 8u && sb == 12u) { LAUNCH_FOLDED_DOWN(8, 12); }
                else if (down_bits == 4u && sb == 8u) { LAUNCH_FOLDED_DOWN(4, 8); }
                else if (down_bits == 4u && sb == 10u) { LAUNCH_FOLDED_DOWN(4, 10); }
                else if (down_bits == 10u && sb == 10u) { LAUNCH_FOLDED_DOWN(10, 10); }
                else if (down_bits == 12u && sb == 12u) { LAUNCH_FOLDED_DOWN(12, 12); }
                else if (down_bits == 5u && sb == 5u) { LAUNCH_FOLDED_DOWN(5, 5); }
                else if (down_bits == 5u && sb == 6u) { LAUNCH_FOLDED_DOWN(5, 6); }
                else if (down_bits == 5u && sb == 8u) { LAUNCH_FOLDED_DOWN(5, 8); }
                else if (down_bits == 5u && sb == 10u) { LAUNCH_FOLDED_DOWN(5, 10); }
                else if (down_bits == 7u && sb == 8u) { LAUNCH_FOLDED_DOWN(7, 8); }
                else if (down_bits == 7u && sb == 10u) { LAUNCH_FOLDED_DOWN(7, 10); }
                else { throw std::runtime_error("Unsupported folded EXL3 MoE+shexp down bitrates: " + std::to_string(down_bits) + "/" + std::to_string(sb)); }
                #undef LAUNCH_FOLDED_DOWN
            }
            const uint8_t* dbo = parity ? parity->down_trellis_odd : nullptr;
            uint32_t dsto = parity ? parity->down_stride_odd : 0u;
            switch (down_bits) {
                case 2: k_exl3_moe_down_4w_ksplit<2><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 3: k_exl3_moe_down_4w_ksplit<3><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 4: k_exl3_moe_down_4w_ksplit<4><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 5: k_exl3_moe_down_4w_ksplit<5><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 6: k_exl3_moe_down_4w_ksplit<6><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 7: k_exl3_moe_down_4w_ksplit<7><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 8: k_exl3_moe_down_4w_ksplit<8><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 9: k_exl3_moe_down_4w_ksplit<9><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 10: k_exl3_moe_down_4w_ksplit<10><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 11: k_exl3_moe_down_4w_ksplit<11><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 12: k_exl3_moe_down_4w_ksplit<12><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 13: k_exl3_moe_down_4w_ksplit<13><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 14: k_exl3_moe_down_4w_ksplit<14><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 15: k_exl3_moe_down_4w_ksplit<15><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                case 16: k_exl3_moe_down_4w_ksplit<16><<<grid, 128, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk, nullptr, nullptr, 0u, 0u, dbo, dsto, odd_K); return;
                default: throw std::runtime_error("Unsupported EXL3 MoE down bitrate: " + std::to_string(down_bits));
            }
        } else {
            uint32_t sk = 1u;
            dim3 grid(n_blocks, max_act, sk);
            switch (down_bits) {
                case 2: k_exl3_moe_down_grouped_mma<2, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 3: k_exl3_moe_down_grouped_mma<3, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 4: k_exl3_moe_down_grouped_mma<4, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 5: k_exl3_moe_down_grouped_mma<5, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 6: k_exl3_moe_down_grouped_mma<6, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 7: k_exl3_moe_down_grouped_mma<7, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 8: k_exl3_moe_down_grouped_mma<8, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 9: k_exl3_moe_down_grouped_mma<9, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 10: k_exl3_moe_down_grouped_mma<10, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 11: k_exl3_moe_down_grouped_mma<11, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 12: k_exl3_moe_down_grouped_mma<12, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 13: k_exl3_moe_down_grouped_mma<13, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 14: k_exl3_moe_down_grouped_mma<14, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 15: k_exl3_moe_down_grouped_mma<15, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                case 16: k_exl3_moe_down_grouped_mma<16, false><<<grid, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_na, d_ae, d_off, d_sl, out_hidden, out_top_k, N, K, sk); return;
                default: throw std::runtime_error("Unsupported EXL3 MoE down bitrate: " + std::to_string(down_bits));
            }
        }
    }
    uint32_t wpb = hadamard_warps_per_block(slots);
    k_hadamard128_pre_moe<<<dim3((slots + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(act, down_suh, topk_ids, xh_scratch, T, top_k, K, e_start, e_count, true);
    uint32_t sk = (T == 1u) ? 4u : 1u;
    dim3 grid(n_blocks, slots, sk);
    switch (down_bits) {
        case 2: k_exl3_moe_down_accum_128<2><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 3: k_exl3_moe_down_accum_128<3><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 4: k_exl3_moe_down_accum_128<4><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 5: k_exl3_moe_down_accum_128<5><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 6: k_exl3_moe_down_accum_128<6><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 7: k_exl3_moe_down_accum_128<7><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 8: k_exl3_moe_down_accum_128<8><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 9: k_exl3_moe_down_accum_128<9><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 10: k_exl3_moe_down_accum_128<10><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 11: k_exl3_moe_down_accum_128<11><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 12: k_exl3_moe_down_accum_128<12><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 13: k_exl3_moe_down_accum_128<13><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 14: k_exl3_moe_down_accum_128<14><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 15: k_exl3_moe_down_accum_128<15><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        case 16: k_exl3_moe_down_accum_128<16><<<grid, 256, 0, stream>>>(xh_scratch, down_trellis, down_svh, down_stride_bytes, topk_ids, topk_w, out_hidden, T, top_k, N, K, e_start, e_count, sk); break;
        default: throw std::runtime_error("Unsupported EXL3 MoE down bitrate: " + std::to_string(down_bits));
    }
}

void launch_exl3_moe_down_accum_bf16(const float* act,
                                     const uint8_t* down_trellis, const uint16_t* down_suh, const uint16_t* down_svh,
                                     uint32_t down_bits, uint32_t down_stride_bytes,
                                     const int32_t* topk_ids, const float* topk_w,
                                     float* xh_scratch, uint16_t* out_hidden_bf16,
                                     uint32_t T, uint32_t top_k, uint32_t N, uint32_t K,
                                     uint32_t e_start, uint32_t e_count,
                                     cudaStream_t stream,
                                     bool reuse_group_meta,
                                     bool act_is_f16_xh,
                                     const Exl3ParitySplit* parity) {
    if (T == 0u || top_k == 0u || N == 0u || K == 0u || e_count == 0u) return;
    uint32_t odd_K = (parity && parity->odd_inter > 0u) ? parity->odd_inter : 0u;
    if ((N & 127u) != 0u || (K & 127u) != 0u || (odd_K & 127u) != 0u) {
        throw std::runtime_error("EXL3 MoE down BF16 requires N and K divisible by 128");
    }
    if (T <= 32u || e_count > 512u) {
        throw std::runtime_error("EXL3 MoE down BF16 requires T > 32 and e_count <= 512");
    }
    uint32_t slots = T * top_k;
    const __half* xh_f16 = nullptr;
    if (act_is_f16_xh) {
        xh_f16 = reinterpret_cast<const __half*>(act);
    } else {
        __half* xh_buf = reinterpret_cast<__half*>(xh_scratch);
        uint32_t wpb = hadamard_warps_per_block(slots);
        k_hadamard128_pre_moe_f16<<<dim3((slots + wpb - 1u) / wpb, K / 128u, 1u), wpb * 32u, 0, stream>>>(
            act, down_suh, topk_ids, xh_buf, T, top_k, K, e_start, e_count, true);
        xh_f16 = xh_buf;
    }
    uint32_t max_act = std::min<uint32_t>(slots, e_count);
    bool use_fp8_down_act = (act_is_f16_xh && moe_group_scratch().last_out_act_fp8 &&
                             moe_group_scratch().last_out_act_ptr == act && moe_group_scratch().last_out_act_stream == stream);
    uint32_t tile_m_step = reuse_group_meta ? moe_group_scratch().last_tile_m_step
                                            : ((T > 5120u && down_bits <= 8) ? 128u : 64u);
    bool rebuild_tiles_only = false;
    if (tile_m_step == 128u && down_bits > 8 && !use_fp8_down_act) {
        tile_m_step = 64u;
        rebuild_tiles_only = reuse_group_meta;
    }
    uint32_t max_tiles = (tile_m_step == 128u) ? ((slots >> 7) + max_act + 1u) : ((slots >> 6) + max_act + 1u);
    uint32_t max_tiles_alloc = (slots >> 6) + max_act + 1u;
    size_t need = 1u + (size_t)e_count + ((size_t)e_count + 1u) + (size_t)slots + 1u + 2u * (size_t)max_tiles_alloc;
    int32_t* meta = moe_group_scratch().ensure(need);
    int32_t* d_na = meta;
    int32_t* d_ae = d_na + 1;
    int32_t* d_off = d_ae + e_count;
    int32_t* d_sl = d_off + e_count + 1;
    int32_t* d_nt = d_sl + slots;
    int32_t* d_ta = d_nt + 1;
    int32_t* d_tm = d_ta + max_tiles_alloc;
    if (!reuse_group_meta) {
        moe_group_scratch().last_tile_m_step = tile_m_step;
        k_exl3_moe_group_slots<<<1, 256, 0, stream>>>(topk_ids, slots, e_start, e_count, d_na, d_ae, d_off, d_sl, d_nt, d_ta, d_tm, tile_m_step);
    } else if (rebuild_tiles_only) {
        moe_group_scratch().last_tile_m_step = tile_m_step;
        k_exl3_moe_rebuild_tiles<<<1, 1, 0, stream>>>(d_na, d_off, d_nt, d_ta, d_tm, tile_m_step);
    }
    const uint8_t* dbo = parity ? parity->down_trellis_odd : nullptr;
    uint32_t dsto = parity ? parity->down_stride_odd : 0u;
    if (tile_m_step == 128u) {
        dim3 grid128((N + 127u) / 128u, max_tiles, 1u);
        if (use_fp8_down_act) {
            moe_group_scratch().last_out_act_fp8 = false;
            const uint8_t* xh_fp8 = reinterpret_cast<const uint8_t*>(act);
            switch (down_bits) {
                case 2: k_exl3_moe_down_fat128_fp8<2, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 3: k_exl3_moe_down_fat128_fp8<3, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 4: k_exl3_moe_down_fat128_fp8<4, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 5: k_exl3_moe_down_fat128_fp8<5, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 6: k_exl3_moe_down_fat128_fp8<6, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 7: k_exl3_moe_down_fat128_fp8<7, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 8: k_exl3_moe_down_fat128_fp8<8, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 9: k_exl3_moe_down_fat128_fp8<9, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 10: k_exl3_moe_down_fat128_fp8<10, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 11: k_exl3_moe_down_fat128_fp8<11, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 12: k_exl3_moe_down_fat128_fp8<12, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 13: k_exl3_moe_down_fat128_fp8<13, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 14: k_exl3_moe_down_fat128_fp8<14, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 15: k_exl3_moe_down_fat128_fp8<15, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 16: k_exl3_moe_down_fat128_fp8<16, true, true><<<grid128, 256, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                default: throw std::runtime_error("Unsupported EXL3 MoE down fat128 FP8 bitrate: " + std::to_string(down_bits));
            }
        }
        if (act_is_f16_xh) {
            switch (down_bits) {
                case 2: k_exl3_moe_down_fat128<2, true, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 3: k_exl3_moe_down_fat128<3, true, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 4: k_exl3_moe_down_fat128<4, true, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 5: k_exl3_moe_down_fat128<5, true, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 6: k_exl3_moe_down_fat128<6, true, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 7: k_exl3_moe_down_fat128<7, true, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                case 8: k_exl3_moe_down_fat128<8, true, true><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
                default: throw std::runtime_error("Unsupported EXL3 MoE down fat128 bitrate: " + std::to_string(down_bits));
            }
        }
        switch (down_bits) {
            case 2: k_exl3_moe_down_fat128<2, true, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 3: k_exl3_moe_down_fat128<3, true, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 4: k_exl3_moe_down_fat128<4, true, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 5: k_exl3_moe_down_fat128<5, true, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 6: k_exl3_moe_down_fat128<6, true, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 7: k_exl3_moe_down_fat128<7, true, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 8: k_exl3_moe_down_fat128<8, true, false><<<grid128, 256, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            default: throw std::runtime_error("Unsupported EXL3 MoE down fat128 bitrate: " + std::to_string(down_bits));
        }
    }
    dim3 grid((N + 255u) / 256u, max_tiles, 1u);
    if (use_fp8_down_act) {
        moe_group_scratch().last_out_act_fp8 = false;
        const uint8_t* xh_fp8 = reinterpret_cast<const uint8_t*>(act);
        switch (down_bits) {
            case 2: k_exl3_moe_down_fat64_fp8<2, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 3: k_exl3_moe_down_fat64_fp8<3, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 4: k_exl3_moe_down_fat64_fp8<4, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 5: k_exl3_moe_down_fat64_fp8<5, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 6: k_exl3_moe_down_fat64_fp8<6, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 7: k_exl3_moe_down_fat64_fp8<7, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 8: k_exl3_moe_down_fat64_fp8<8, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 9: k_exl3_moe_down_fat64_fp8<9, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 10: k_exl3_moe_down_fat64_fp8<10, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 11: k_exl3_moe_down_fat64_fp8<11, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 12: k_exl3_moe_down_fat64_fp8<12, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 13: k_exl3_moe_down_fat64_fp8<13, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 14: k_exl3_moe_down_fat64_fp8<14, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 15: k_exl3_moe_down_fat64_fp8<15, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 16: k_exl3_moe_down_fat64_fp8<16, true, true><<<grid, 512, 0, stream>>>(xh_fp8, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            default: throw std::runtime_error("Unsupported EXL3 MoE down bitrate: " + std::to_string(down_bits));
        }
    }
    if (act_is_f16_xh) {
        switch (down_bits) {
            case 2: k_exl3_moe_down_fat64<2, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 3: k_exl3_moe_down_fat64<3, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 4: k_exl3_moe_down_fat64<4, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 5: k_exl3_moe_down_fat64<5, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 6: k_exl3_moe_down_fat64<6, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 7: k_exl3_moe_down_fat64<7, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 8: k_exl3_moe_down_fat64<8, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 9: k_exl3_moe_down_fat64<9, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 10: k_exl3_moe_down_fat64<10, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 11: k_exl3_moe_down_fat64<11, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 12: k_exl3_moe_down_fat64<12, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 13: k_exl3_moe_down_fat64<13, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 14: k_exl3_moe_down_fat64<14, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 15: k_exl3_moe_down_fat64<15, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            case 16: k_exl3_moe_down_fat64<16, true, true><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
            default: throw std::runtime_error("Unsupported EXL3 MoE down bitrate: " + std::to_string(down_bits));
        }
    }
    switch (down_bits) {
        case 2: k_exl3_moe_down_fat64<2, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 3: k_exl3_moe_down_fat64<3, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 4: k_exl3_moe_down_fat64<4, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 5: k_exl3_moe_down_fat64<5, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 6: k_exl3_moe_down_fat64<6, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 7: k_exl3_moe_down_fat64<7, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 8: k_exl3_moe_down_fat64<8, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 9: k_exl3_moe_down_fat64<9, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 10: k_exl3_moe_down_fat64<10, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 11: k_exl3_moe_down_fat64<11, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 12: k_exl3_moe_down_fat64<12, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 13: k_exl3_moe_down_fat64<13, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 14: k_exl3_moe_down_fat64<14, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 15: k_exl3_moe_down_fat64<15, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        case 16: k_exl3_moe_down_fat64<16, true, false><<<grid, 512, 0, stream>>>(xh_f16, down_trellis, down_svh, down_stride_bytes, topk_w, d_nt, d_ta, d_tm, d_ae, d_off, d_sl, out_hidden_bf16, top_k, N, K, dbo, dsto, odd_K); return;
        default: throw std::runtime_error("Unsupported EXL3 MoE down bitrate: " + std::to_string(down_bits));
    }
}

namespace {

template <int BITS>
__global__ void k_exl3_dequant_to_q4_128(const uint32_t* __restrict__ trellis,
                                         uint8_t* __restrict__ out_q4,
                                         uint16_t* __restrict__ out_sc_f16,
                                         uint32_t N, uint32_t K) {
    uint32_t n_blk = blockIdx.x;
    uint32_t k_blk = blockIdx.y;
    uint32_t tiles_n = N >> 4;
    uint32_t n_kblk = K >> 7;
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    constexpr size_t tile_words = (size_t)BITS * 4u;

    __shared__ alignas(16) uint32_t b_smem[8][BITS * 4];
    __shared__ alignas(16) uint32_t out_tile[8][16][12];
    __shared__ alignas(16) __half mat[128][128];

    int t_off0 = (int)(lane * 8u);
    uint32_t r0 = (lane & 3u) << 1;
    uint32_t c0 = lane >> 2;
    uint32_t odd = c0 & 1u;
    uint32_t col_pair = c0 >> 1;
    auto pair_pack = [&](uint32_t v) -> uint32_t {
        uint32_t peer = __shfl_xor_sync(0xffffffffu, v, 4);
        return odd ? __byte_perm(peer, v, 0x7632u) : __byte_perm(v, peer, 0x5410u);
    };

    uint32_t tn = n_blk * 8u + warp;
    for (uint32_t kt = 0u; kt < 8u; ++kt) {
        uint32_t tk = k_blk * 8u + kt;
        const uint32_t* tptr = trellis + ((size_t)tk * tiles_n + tn) * tile_words;
        if (lane < (uint32_t)BITS) {
            reinterpret_cast<int4*>(b_smem[warp])[lane] = reinterpret_cast<const int4*>(tptr)[lane];
        }
        __syncwarp();
        uint32_t b00, b01, b10, b11;
        dq4_mul1_h2_smem_shfr<BITS>(b_smem[warp], t_off0, b00, b01);
        dq4_mul1_h2_smem_shfr<BITS>(b_smem[warp], t_off0 + 4, b10, b11);
        __syncwarp();
        out_tile[warp][r0 + odd][col_pair] = pair_pack(b00);
        out_tile[warp][r0 + 8u + odd][col_pair] = pair_pack(b01);
        out_tile[warp][r0 + odd][col_pair + 4u] = pair_pack(b10);
        out_tile[warp][r0 + 8u + odd][col_pair + 4u] = pair_pack(b11);
        __syncwarp();

        uint32_t out_r = lane >> 1;
        uint32_t out_c_h = (lane & 1u) << 3;
        const __half* src_h = reinterpret_cast<const __half*>(&out_tile[warp][out_r][0]) + out_c_h;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            mat[warp * 16u + out_c_h + j][kt * 16u + out_r] = src_h[j];
        }
    }
    __syncthreads();

    if (threadIdx.x < 128u) {
        uint32_t row = threadIdx.x;
        float amax = 0.0f;
        for (uint32_t k = 0u; k < 128u; ++k) {
            amax = fmaxf(amax, fabsf(__half2float(mat[row][k])));
        }
        float sc = (amax > 0.0f) ? (amax / 7.0f) : 0.0f;
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        size_t blk_id = (size_t)n_blk * n_kblk + k_blk;
        out_sc_f16[blk_id * 128u + row] = __half_as_ushort(__float2half_rn(sc));

        uint32_t r_lane = row >> 2;
        uint32_t r_sub = row & 3u;
        uint4* dst4 = reinterpret_cast<uint4*>(out_q4);
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t k0 = ks * 32u;
            uint32_t words[4];
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t pk = 0u;
                #pragma unroll
                for (uint32_t b = 0u; b < 4u; ++b) {
                    int32_t q_even = max(-7, min(7, __float2int_rn(__half2float(mat[row][k0 + w * 8u + b * 2u + 0u]) * inv_sc))) + 8;
                    int32_t q_odd  = max(-7, min(7, __float2int_rn(__half2float(mat[row][k0 + w * 8u + b * 2u + 1u]) * inv_sc))) + 8;
                    uint32_t byte_v = (uint32_t)(q_even & 0xF) | ((uint32_t)(q_odd & 0xF) << 4);
                    pk |= (byte_v << (b * 8u));
                }
                words[w] = pk;
            }
            size_t u4_idx = ((blk_id * 4u + ks) * 4u + r_sub) * 32u + r_lane;
            dst4[u4_idx] = make_uint4(words[0], words[1], words[2], words[3]);
        }
    }
}

__global__ void k_exl3_hadamard128_pre_i8(const float* __restrict__ x,
                                          const uint16_t* __restrict__ suh_f16,
                                          int32_t* __restrict__ out_x_i8_eo,
                                          float* __restrict__ out_x_sc,
                                          int32_t* __restrict__ out_x_sum,
                                          uint32_t M, uint32_t K) {
    uint32_t m = blockIdx.x;
    uint32_t kb = blockIdx.y;
    uint32_t lane = threadIdx.x;
    if (m >= M) return;
    uint32_t k_off = kb * 128u + lane * 4u;
    float4 xv = *reinterpret_cast<const float4*>(x + (size_t)m * K + k_off);
    float4 sv = load_h4_as_f4(suh_f16 + k_off);
    float v0 = xv.x * sv.x;
    float v1 = xv.y * sv.y;
    float v2 = xv.z * sv.z;
    float v3 = xv.w * sv.w;
    warp_fwht128_f4(v0, v1, v2, v3, (int)lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    int32_t q0 = max(-127, min(127, __float2int_rn(v0 * inv_sc)));
    int32_t q1 = max(-127, min(127, __float2int_rn(v1 * inv_sc)));
    int32_t q2 = max(-127, min(127, __float2int_rn(v2 * inv_sc)));
    int32_t q3 = max(-127, min(127, __float2int_rn(v3 * inv_sc)));

    int32_t p_even = (int32_t)(((uint32_t)(uint8_t)(int8_t)q0) | ((uint32_t)(uint8_t)(int8_t)q2 << 8));
    int32_t p_odd  = (int32_t)(((uint32_t)(uint8_t)(int8_t)q1) | ((uint32_t)(uint8_t)(int8_t)q3 << 8));
    int32_t peer_even = __shfl_xor_sync(0xFFFFFFFFu, p_even, 1);
    int32_t peer_odd  = __shfl_xor_sync(0xFFFFFFFFu, p_odd, 1);
    if ((lane & 1u) == 0u) {
        uint32_t pair_idx = lane >> 1;
        int32_t eo_even = (int32_t)(((uint32_t)p_even & 0xFFFFu) | (((uint32_t)peer_even & 0xFFFFu) << 16));
        int32_t eo_odd  = (int32_t)(((uint32_t)p_odd  & 0xFFFFu) | (((uint32_t)peer_odd  & 0xFFFFu) << 16));
        size_t base = ((size_t)m * (K >> 7) + kb) * 32u;
        out_x_i8_eo[base + pair_idx * 2u + 0u] = eo_even;
        out_x_i8_eo[base + pair_idx * 2u + 1u] = eo_odd;
    }

    int32_t lsum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, off);
    }
    if (lane == 0u) {
        size_t idx = (size_t)m * (K >> 7) + kb;
        out_x_sc[idx] = sc;
        out_x_sum[idx] = lsum;
    }
}

__global__ __launch_bounds__(128, 4) void k_exl3_q4_128_dp4a_gemv(
    const int32_t* __restrict__ x_i8_eo,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    const uint8_t* __restrict__ w_q4,
    const uint16_t* __restrict__ w_sc_f16,
    const uint16_t* __restrict__ svh_f16,
    float* __restrict__ out,
    uint32_t M, uint32_t N, uint32_t K) {
    uint32_t n_blk = blockIdx.x;
    uint32_t m0 = blockIdx.y * 8u;
    uint32_t m_cnt = min(8u, M - m0);
    uint32_t warp = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t n_kblk = K >> 7;

    __shared__ union {
        struct {
            int32_t x_eo[4][8][32];
            float x_sc[4][8];
            int32_t x_sum[4][8];
        } in;
        float red[4][8][128];
    } sm;

    float facc[8][4];
    #pragma unroll
    for (uint32_t m = 0u; m < 8u; ++m) {
        facc[m][0] = 0.0f; facc[m][1] = 0.0f; facc[m][2] = 0.0f; facc[m][3] = 0.0f;
    }

    const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q4);
    for (uint32_t kb = warp; kb < n_kblk; kb += 4u) {
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            size_t x_blk = (size_t)(m0 + m) * n_kblk + kb;
            sm.in.x_eo[warp][m][lane] = __ldg(x_i8_eo + x_blk * 32u + lane);
            if (lane == 0u) {
                sm.in.x_sc[warp][m] = __ldg(x_sc + x_blk);
                sm.in.x_sum[warp][m] = __ldg(x_sum + x_blk);
            }
        }
        __syncwarp();

        size_t blk_id = (size_t)n_blk * n_kblk + kb;
        float4 wsc4 = load_h4_as_f4(w_sc_f16 + blk_id * 128u + lane * 4u);
        float wsc[4] = {wsc4.x, wsc4.y, wsc4.z, wsc4.w};

        int32_t iacc[8][4];
        #pragma unroll
        for (uint32_t m = 0u; m < 8u; ++m) {
            iacc[m][0] = 0; iacc[m][1] = 0; iacc[m][2] = 0; iacc[m][3] = 0;
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t xo = ks * 8u;
            #pragma unroll
            for (uint32_t rs = 0u; rs < 4u; ++rs) {
                size_t u4_idx = ((blk_id * 4u + ks) * 4u + rs) * 32u + lane;
                uint4 wv = __ldg(w_u4 + u4_idx);
                int32_t lo0 = (int32_t)(wv.x & 0x0F0F0F0Fu);
                int32_t hi0 = (int32_t)((wv.x >> 4) & 0x0F0F0F0Fu);
                int32_t lo1 = (int32_t)(wv.y & 0x0F0F0F0Fu);
                int32_t hi1 = (int32_t)((wv.y >> 4) & 0x0F0F0F0Fu);
                int32_t lo2 = (int32_t)(wv.z & 0x0F0F0F0Fu);
                int32_t hi2 = (int32_t)((wv.z >> 4) & 0x0F0F0F0Fu);
                int32_t lo3 = (int32_t)(wv.w & 0x0F0F0F0Fu);
                int32_t hi3 = (int32_t)((wv.w >> 4) & 0x0F0F0F0Fu);
                for (uint32_t m = 0u; m < m_cnt; ++m) {
                    int32_t a = iacc[m][rs];
                    a = __dp4a(lo0, sm.in.x_eo[warp][m][xo + 0u], a);
                    a = __dp4a(hi0, sm.in.x_eo[warp][m][xo + 1u], a);
                    a = __dp4a(lo1, sm.in.x_eo[warp][m][xo + 2u], a);
                    a = __dp4a(hi1, sm.in.x_eo[warp][m][xo + 3u], a);
                    a = __dp4a(lo2, sm.in.x_eo[warp][m][xo + 4u], a);
                    a = __dp4a(hi2, sm.in.x_eo[warp][m][xo + 5u], a);
                    a = __dp4a(lo3, sm.in.x_eo[warp][m][xo + 6u], a);
                    a = __dp4a(hi3, sm.in.x_eo[warp][m][xo + 7u], a);
                    iacc[m][rs] = a;
                }
            }
        }
        for (uint32_t m = 0u; m < m_cnt; ++m) {
            float xsc = sm.in.x_sc[warp][m];
            int32_t bias = 8 * sm.in.x_sum[warp][m];
            facc[m][0] = fmaf((float)(iacc[m][0] - bias), wsc[0] * xsc, facc[m][0]);
            facc[m][1] = fmaf((float)(iacc[m][1] - bias), wsc[1] * xsc, facc[m][1]);
            facc[m][2] = fmaf((float)(iacc[m][2] - bias), wsc[2] * xsc, facc[m][2]);
            facc[m][3] = fmaf((float)(iacc[m][3] - bias), wsc[3] * xsc, facc[m][3]);
        }
        __syncwarp();
    }

    __syncthreads();
    uint32_t idx = lane * 4u;
    for (uint32_t m = 0u; m < m_cnt; ++m) {
        sm.red[warp][m][idx + 0u] = facc[m][0];
        sm.red[warp][m][idx + 1u] = facc[m][1];
        sm.red[warp][m][idx + 2u] = facc[m][2];
        sm.red[warp][m][idx + 3u] = facc[m][3];
    }
    __syncthreads();

    float4 sv = load_h4_as_f4(svh_f16 + n_blk * 128u + idx);
    for (uint32_t m = warp; m < m_cnt; m += 4u) {
        float v0 = (sm.red[0][m][idx + 0u] + sm.red[1][m][idx + 0u]) + (sm.red[2][m][idx + 0u] + sm.red[3][m][idx + 0u]);
        float v1 = (sm.red[0][m][idx + 1u] + sm.red[1][m][idx + 1u]) + (sm.red[2][m][idx + 1u] + sm.red[3][m][idx + 1u]);
        float v2 = (sm.red[0][m][idx + 2u] + sm.red[1][m][idx + 2u]) + (sm.red[2][m][idx + 2u] + sm.red[3][m][idx + 2u]);
        float v3 = (sm.red[0][m][idx + 3u] + sm.red[1][m][idx + 3u]) + (sm.red[2][m][idx + 3u] + sm.red[3][m][idx + 3u]);
        warp_fwht128_f4(v0, v1, v2, v3, (int)lane);
        v0 *= sv.x; v1 *= sv.y; v2 *= sv.z; v3 *= sv.w;
        *reinterpret_cast<float4*>(out + (size_t)(m0 + m) * N + n_blk * 128u + idx) = make_float4(v0, v1, v2, v3);
    }
}

}

void launch_exl3_dequant_to_q4_128(const uint8_t* trellis, uint32_t bits,
                                   uint8_t* out_q4, uint16_t* out_sc_f16,
                                   uint32_t N, uint32_t K, cudaStream_t stream) {
    if (N == 0u || K == 0u) return;
    if ((N & 127u) != 0u || (K & 127u) != 0u) {
        throw std::runtime_error("launch_exl3_dequant_to_q4_128 requires N and K divisible by 128");
    }
    dim3 grid(N >> 7, K >> 7, 1u);
    const uint32_t* tp = reinterpret_cast<const uint32_t*>(trellis);
    switch (bits) {
        case 2: k_exl3_dequant_to_q4_128<2><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 3: k_exl3_dequant_to_q4_128<3><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 4: k_exl3_dequant_to_q4_128<4><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 5: k_exl3_dequant_to_q4_128<5><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 6: k_exl3_dequant_to_q4_128<6><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 7: k_exl3_dequant_to_q4_128<7><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 8: k_exl3_dequant_to_q4_128<8><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 9: k_exl3_dequant_to_q4_128<9><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 10: k_exl3_dequant_to_q4_128<10><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 11: k_exl3_dequant_to_q4_128<11><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 12: k_exl3_dequant_to_q4_128<12><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 13: k_exl3_dequant_to_q4_128<13><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 14: k_exl3_dequant_to_q4_128<14><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 15: k_exl3_dequant_to_q4_128<15><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        case 16: k_exl3_dequant_to_q4_128<16><<<grid, 256, 0, stream>>>(tp, out_q4, out_sc_f16, N, K); break;
        default: throw std::runtime_error("Unsupported EXL3 bitrate in launch_exl3_dequant_to_q4_128: " + std::to_string(bits));
    }
}

void launch_exl3_hadamard128_pre_i8(const float* x, const uint16_t* suh_f16,
                                    int32_t* out_x_i8_eo, float* out_x_sc, int32_t* out_x_sum,
                                    uint32_t M, uint32_t K, cudaStream_t stream) {
    if (M == 0u || K == 0u) return;
    k_exl3_hadamard128_pre_i8<<<dim3(M, K >> 7, 1u), 32, 0, stream>>>(x, suh_f16, out_x_i8_eo, out_x_sc, out_x_sum, M, K);
}

void launch_exl3_q4_128_dp4a_gemv(const int32_t* x_i8_eo, const float* x_sc, const int32_t* x_sum,
                                  const uint8_t* w_q4, const uint16_t* w_sc_f16, const uint16_t* svh_f16,
                                  float* out, uint32_t M, uint32_t N, uint32_t K, cudaStream_t stream) {
    if (M == 0u || N == 0u || K == 0u) return;
    dim3 grid(N >> 7, (M + 7u) / 8u, 1u);
    k_exl3_q4_128_dp4a_gemv<<<grid, 128, 0, stream>>>(x_i8_eo, x_sc, x_sum, w_q4, w_sc_f16, svh_f16, out, M, N, K);
}

int set_exl3_moe_fp8_override(int mode) {
    return g_exl3_moe_fp8_override.exchange(mode, std::memory_order_acq_rel);
}

}
}
