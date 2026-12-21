#include "models/muse_glimmer/rocm/kernels.hpp"
#include "models/muse_glimmer/config.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ink {

namespace {

using mg_f32x2_t = float __attribute__((ext_vector_type(2)));
using mg_u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using mg_u32x2_t = uint32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float mg_bf2f(__hip_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __hip_bfloat16 mg_f2bf(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float2 mg_bf16x2_u32_to_f32x2(uint32_t pair) {
    const uint32_t lo = (pair & 0xFFFFu) << 16;
    const uint32_t hi = pair & 0xFFFF0000u;
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}

__device__ __forceinline__ uint32_t mg_f32x2_to_bf16x2_u32(float a, float b) {
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    ua += 0x7FFFu + ((ua >> 16) & 1u);
    ub += 0x7FFFu + ((ub >> 16) & 1u);
    return (ua >> 16) | (ub & 0xFFFF0000u);
}

__device__ __forceinline__ mg_u32x4_t mg_nt_load_u4(const uint8_t* ptr) {
    return __builtin_nontemporal_load(reinterpret_cast<const mg_u32x4_t*>(ptr));
}

__device__ __forceinline__ uint2 mg_nt_load_u2(const uint8_t* ptr) {
    const mg_u32x2_t v = __builtin_nontemporal_load(reinterpret_cast<const mg_u32x2_t*>(ptr));
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ uint16_t mg_nt_load_u16(const uint8_t* ptr) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(ptr));
}

__device__ __forceinline__ uint8_t mg_nt_load_u8(const uint8_t* ptr) {
    return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ float mg_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

__device__ __forceinline__ float mg_e4m3(uint8_t code) {
    const uint32_t mag = static_cast<uint32_t>(code & 0x7Fu);
    const uint32_t sign = static_cast<uint32_t>(code & 0x80u) << 24;
    const uint32_t sub = __float_as_uint(static_cast<float>(mag) * 0x1p-9f);
    const uint32_t norm = (mag << 20) + (120u << 23);
    const uint32_t bits = (mag == 0x7Fu) ? 0u : (sign | ((mag < 8u) ? sub : norm));
    return __uint_as_float(bits);
}

__device__ __forceinline__ float mg_warp_sum(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_xor(v, off);
    }
    return v;
}

__device__ __forceinline__ float mg_block_sum(float v, float* smem) {
    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;
    const int nwarps = blockDim.x / warpSize;
    v = mg_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0) {
        total = (lane < nwarps) ? smem[lane] : 0.0f;
        total = mg_warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    const float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void mg_unpack16_e2m1_scaled(
    uint32_t w0, uint32_t w1, float sc, float* out) {
#if defined(__gfx950__)
    mg_f32x2_t p0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 0) * sc;
    mg_f32x2_t p1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 1) * sc;
    mg_f32x2_t p2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 2) * sc;
    mg_f32x2_t p3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 3) * sc;
    mg_f32x2_t p4 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 0) * sc;
    mg_f32x2_t p5 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 1) * sc;
    mg_f32x2_t p6 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 2) * sc;
    mg_f32x2_t p7 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 3) * sc;
    out[0] = p0[0]; out[1] = p0[1]; out[2] = p1[0]; out[3] = p1[1];
    out[4] = p2[0]; out[5] = p2[1]; out[6] = p3[0]; out[7] = p3[1];
    out[8] = p4[0]; out[9] = p4[1]; out[10] = p5[0]; out[11] = p5[1];
    out[12] = p6[0]; out[13] = p6[1]; out[14] = p7[0]; out[15] = p7[1];
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    auto unpack8 = [&](uint32_t w, float* dst) {
        const uint32_t even = w & 0x07070707u;
        const uint32_t odd = (w >> 4) & 0x07070707u;
        const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
        const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
        const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        const float2 fe01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x05010400u));
        const float2 fo01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x05010400u));
        const float2 fe23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x07030602u));
        const float2 fo23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x07030602u));
        dst[0] = fe01.x * sc; dst[1] = fo01.x * sc;
        dst[2] = fe01.y * sc; dst[3] = fo01.y * sc;
        dst[4] = fe23.x * sc; dst[5] = fo23.x * sc;
        dst[6] = fe23.y * sc; dst[7] = fo23.y * sc;
    };
    unpack8(w0, out);
    unpack8(w1, out + 8);
#else
    uint32_t w = w0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[2 * i] = mg_e2m1(w & 0xFu) * sc;
        out[2 * i + 1] = mg_e2m1((w >> 4) & 0xFu) * sc;
        w >>= 8;
    }
    w = w1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        out[8 + 2 * i] = mg_e2m1(w & 0xFu) * sc;
        out[8 + 2 * i + 1] = mg_e2m1((w >> 4) & 0xFu) * sc;
        w >>= 8;
    }
#endif
}

__device__ __forceinline__ float mg_dot16_e2m1_vec(
    uint4 xv0, uint4 xv1, uint32_t w0, uint32_t w1, float sc) {
#if defined(__gfx950__)
    auto to_v2 = [](uint32_t p) -> mg_f32x2_t {
        float2 f = mg_bf16x2_u32_to_f32x2(p);
        return mg_f32x2_t{f.x, f.y};
    };
    mg_f32x2_t acc = {0.0f, 0.0f};
    acc += to_v2(xv0.x) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 0);
    acc += to_v2(xv0.y) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 1);
    acc += to_v2(xv0.z) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 2);
    acc += to_v2(xv0.w) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 3);
    acc += to_v2(xv1.x) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 0);
    acc += to_v2(xv1.y) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 1);
    acc += to_v2(xv1.z) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 2);
    acc += to_v2(xv1.w) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 3);
    return (acc[0] + acc[1]) * sc;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    auto dot8 = [&](uint32_t w, uint4 xv, float& a0, float& a1) {
        const uint32_t even = w & 0x07070707u;
        const uint32_t odd = (w >> 4) & 0x07070707u;
        const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
        const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
        const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        const float2 fe01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x05010400u));
        const float2 fo01 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x05010400u));
        const float2 fe23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x07030602u));
        const float2 fo23 = mg_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x07030602u));
        const float2 fx0 = mg_bf16x2_u32_to_f32x2(xv.x);
        const float2 fx1 = mg_bf16x2_u32_to_f32x2(xv.y);
        const float2 fx2 = mg_bf16x2_u32_to_f32x2(xv.z);
        const float2 fx3 = mg_bf16x2_u32_to_f32x2(xv.w);
        a0 = fmaf(fx0.x, fe01.x, a0);
        a1 = fmaf(fx0.y, fo01.x, a1);
        a0 = fmaf(fx1.x, fe01.y, a0);
        a1 = fmaf(fx1.y, fo01.y, a1);
        a0 = fmaf(fx2.x, fe23.x, a0);
        a1 = fmaf(fx2.y, fo23.x, a1);
        a0 = fmaf(fx3.x, fe23.y, a0);
        a1 = fmaf(fx3.y, fo23.y, a1);
    };
    float a0 = 0.0f, a1 = 0.0f;
    dot8(w0, xv0, a0, a1);
    dot8(w1, xv1, a0, a1);
    return (a0 + a1) * sc;
#else
    float wvals[16];
    mg_unpack16_e2m1_scaled(w0, w1, sc, wvals);
    const float2 fx0 = mg_bf16x2_u32_to_f32x2(xv0.x);
    const float2 fx1 = mg_bf16x2_u32_to_f32x2(xv0.y);
    const float2 fx2 = mg_bf16x2_u32_to_f32x2(xv0.z);
    const float2 fx3 = mg_bf16x2_u32_to_f32x2(xv0.w);
    const float2 fx4 = mg_bf16x2_u32_to_f32x2(xv1.x);
    const float2 fx5 = mg_bf16x2_u32_to_f32x2(xv1.y);
    const float2 fx6 = mg_bf16x2_u32_to_f32x2(xv1.z);
    const float2 fx7 = mg_bf16x2_u32_to_f32x2(xv1.w);
    return fx0.x * wvals[0] + fx0.y * wvals[1] + fx1.x * wvals[2] + fx1.y * wvals[3] +
           fx2.x * wvals[4] + fx2.y * wvals[5] + fx3.x * wvals[6] + fx3.y * wvals[7] +
           fx4.x * wvals[8] + fx4.y * wvals[9] + fx5.x * wvals[10] + fx5.y * wvals[11] +
           fx6.x * wvals[12] + fx6.y * wvals[13] + fx7.x * wvals[14] + fx7.y * wvals[15];
#endif
}

__device__ __forceinline__ float mg_dot16_f32_bf16(uint4 xv0, uint4 xv1, const float* wvals) {
    const float2 fx0 = mg_bf16x2_u32_to_f32x2(xv0.x);
    const float2 fx1 = mg_bf16x2_u32_to_f32x2(xv0.y);
    const float2 fx2 = mg_bf16x2_u32_to_f32x2(xv0.z);
    const float2 fx3 = mg_bf16x2_u32_to_f32x2(xv0.w);
    const float2 fx4 = mg_bf16x2_u32_to_f32x2(xv1.x);
    const float2 fx5 = mg_bf16x2_u32_to_f32x2(xv1.y);
    const float2 fx6 = mg_bf16x2_u32_to_f32x2(xv1.z);
    const float2 fx7 = mg_bf16x2_u32_to_f32x2(xv1.w);
    float a0 = fmaf(fx0.x, wvals[0], fmaf(fx1.x, wvals[2], fmaf(fx2.x, wvals[4], fx3.x * wvals[6])));
    float a1 = fmaf(fx0.y, wvals[1], fmaf(fx1.y, wvals[3], fmaf(fx2.y, wvals[5], fx3.y * wvals[7])));
    a0 = fmaf(fx4.x, wvals[8], fmaf(fx5.x, wvals[10], fmaf(fx6.x, wvals[12], fmaf(fx7.x, wvals[14], a0))));
    a1 = fmaf(fx4.y, wvals[9], fmaf(fx5.y, wvals[11], fmaf(fx6.y, wvals[13], fmaf(fx7.y, wvals[15], a1))));
    return a0 + a1;
}

__global__ void mg_embed_norm_nvfp4_kernel(
    const int32_t* __restrict__ d_tokens,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ out,
    int T,
    int D,
    int vocab_size,
    float eps) {
    const int t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = d_tokens[t];
    if (tok < 0 || tok >= vocab_size) tok = 0;

    const uint8_t* row_fp4 = w_fp4 + (size_t)tok * (size_t)(D >> 1);
    const uint8_t* row_sc = w_sc + (size_t)tok * (size_t)(D >> 4);
    __hip_bfloat16* out_row = out + (size_t)t * (size_t)D;

    const int n_blks = D >> 4;
    float ss = 0.0f;
    for (int b = threadIdx.x; b < n_blks; b += blockDim.x) {
        const float sc = mg_e4m3(row_sc[b]) * global_scale;
        const uint2 w8 = *reinterpret_cast<const uint2*>(row_fp4 + (size_t)b * 8u);
        float vals[16];
        mg_unpack16_e2m1_scaled(w8.x, w8.y, sc, vals);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            ss += vals[i] * vals[i];
            out_row[b * 16 + i] = mg_f2bf(vals[i]);
        }
    }
    if (eps < 0.0f) return;

    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        out_row[i] = mg_f2bf(mg_bf2f(out_row[i]) * inv_rms);
    }
}

__global__ void mg_rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int rows,
    int D,
    float eps,
    bool centered) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __hip_bfloat16* xr = x + (size_t)r * (size_t)D;
    __hip_bfloat16* orow = out + (size_t)r * (size_t)D;
    const int n_u4 = D >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(xr);
    uint4* ou4 = reinterpret_cast<uint4*>(orow);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = xu4[i];
        const float2 f0 = mg_bf16x2_u32_to_f32x2(xv.x);
        const float2 f1 = mg_bf16x2_u32_to_f32x2(xv.y);
        const float2 f2 = mg_bf16x2_u32_to_f32x2(xv.z);
        const float2 f3 = mg_bf16x2_u32_to_f32x2(xv.w);
        ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
        ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))));
    }
    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);

    auto pack2 = [](float a, float b) -> uint32_t {
        const __hip_bfloat16 ba = mg_f2bf(a);
        const __hip_bfloat16 bb = mg_f2bf(b);
        uint16_t ua, ub;
        __builtin_memcpy(&ua, &ba, 2);
        __builtin_memcpy(&ub, &bb, 2);
        return (uint32_t)ua | ((uint32_t)ub << 16);
    };

    if (w) {
        const uint4* wu4 = reinterpret_cast<const uint4*>(w);
        const float bias = centered ? 1.0f : 0.0f;
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            const uint4 xv = xu4[i];
            const uint4 wv = wu4[i];
            const float2 x0 = mg_bf16x2_u32_to_f32x2(xv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
            const float2 x1 = mg_bf16x2_u32_to_f32x2(xv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
            const float2 x2 = mg_bf16x2_u32_to_f32x2(xv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
            const float2 x3 = mg_bf16x2_u32_to_f32x2(xv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
            uint4 ov;
            ov.x = pack2(x0.x * inv_rms * (bias + w0.x), x0.y * inv_rms * (bias + w0.y));
            ov.y = pack2(x1.x * inv_rms * (bias + w1.x), x1.y * inv_rms * (bias + w1.y));
            ov.z = pack2(x2.x * inv_rms * (bias + w2.x), x2.y * inv_rms * (bias + w2.y));
            ov.w = pack2(x3.x * inv_rms * (bias + w3.x), x3.y * inv_rms * (bias + w3.y));
            ou4[i] = ov;
        }
    } else {
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            const uint4 xv = xu4[i];
            const float2 x0 = mg_bf16x2_u32_to_f32x2(xv.x);
            const float2 x1 = mg_bf16x2_u32_to_f32x2(xv.y);
            const float2 x2 = mg_bf16x2_u32_to_f32x2(xv.z);
            const float2 x3 = mg_bf16x2_u32_to_f32x2(xv.w);
            uint4 ov;
            ov.x = pack2(x0.x * inv_rms, x0.y * inv_rms);
            ov.y = pack2(x1.x * inv_rms, x1.y * inv_rms);
            ov.z = pack2(x2.x * inv_rms, x2.y * inv_rms);
            ov.w = pack2(x3.x * inv_rms, x3.y * inv_rms);
            ou4[i] = ov;
        }
    }
}

__global__ void mg_centered_rmsnorm_residual_add_kernel(
    const __hip_bfloat16* __restrict__ sub_out,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ residual,
    int rows,
    int D,
    float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int n_u4 = D >> 3;
    const uint4* su4 = reinterpret_cast<const uint4*>(sub_out + (size_t)r * (size_t)D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w);
    uint4* ru4 = reinterpret_cast<uint4*>(residual + (size_t)r * (size_t)D);

    float ss = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i];
        const float2 f0 = mg_bf16x2_u32_to_f32x2(sv.x);
        const float2 f1 = mg_bf16x2_u32_to_f32x2(sv.y);
        const float2 f2 = mg_bf16x2_u32_to_f32x2(sv.z);
        const float2 f3 = mg_bf16x2_u32_to_f32x2(sv.w);
        ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss))));
        ss = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss))));
    }
    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)D + eps);

    auto pack2 = [](float a, float b) -> uint32_t {
        const __hip_bfloat16 ba = mg_f2bf(a);
        const __hip_bfloat16 bb = mg_f2bf(b);
        uint16_t ua, ub;
        __builtin_memcpy(&ua, &ba, 2);
        __builtin_memcpy(&ub, &bb, 2);
        return (uint32_t)ua | ((uint32_t)ub << 16);
    };

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i], wv = wu4[i], rv = ru4[i];
        const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
        const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
        const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
        const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
        uint4 ov;
        ov.x = pack2(r0.x + s0.x * inv_rms * (1.0f + w0.x), r0.y + s0.y * inv_rms * (1.0f + w0.y));
        ov.y = pack2(r1.x + s1.x * inv_rms * (1.0f + w1.x), r1.y + s1.y * inv_rms * (1.0f + w1.y));
        ov.z = pack2(r2.x + s2.x * inv_rms * (1.0f + w2.x), r2.y + s2.y * inv_rms * (1.0f + w2.y));
        ov.w = pack2(r3.x + s3.x * inv_rms * (1.0f + w3.x), r3.y + s3.y * inv_rms * (1.0f + w3.y));
        ru4[i] = ov;
    }
}

__global__ void mg_post_norm_res_pre_norm_kernel(
    const __hip_bfloat16* __restrict__ sub_out,
    const __hip_bfloat16* __restrict__ post_w,
    __hip_bfloat16* __restrict__ residual,
    const __hip_bfloat16* __restrict__ next_w,
    __hip_bfloat16* __restrict__ next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int n_u4 = D >> 3;
    const uint4* su4 = reinterpret_cast<const uint4*>(sub_out + (size_t)r * (size_t)D);
    const uint4* pwu4 = reinterpret_cast<const uint4*>(post_w);
    const uint4* nwu4 = reinterpret_cast<const uint4*>(next_w);
    uint4* ru4 = reinterpret_cast<uint4*>(residual + (size_t)r * (size_t)D);
    uint4* nu4 = reinterpret_cast<uint4*>(next_norm_out + (size_t)r * (size_t)D);

    float ss1 = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i];
        const float2 f0 = mg_bf16x2_u32_to_f32x2(sv.x);
        const float2 f1 = mg_bf16x2_u32_to_f32x2(sv.y);
        const float2 f2 = mg_bf16x2_u32_to_f32x2(sv.z);
        const float2 f3 = mg_bf16x2_u32_to_f32x2(sv.w);
        ss1 = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, fmaf(f1.y, f1.y, ss1))));
        ss1 = fmaf(f2.x, f2.x, fmaf(f2.y, f2.y, fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, ss1))));
    }
    __shared__ float smem[32];
    const float total_ss1 = mg_block_sum(ss1, smem);
    const float inv_rms1 = rsqrtf(total_ss1 / (float)D + post_eps);

    auto pack2 = [](float a, float b) -> uint32_t {
        const __hip_bfloat16 ba = mg_f2bf(a);
        const __hip_bfloat16 bb = mg_f2bf(b);
        uint16_t ua, ub;
        __builtin_memcpy(&ua, &ba, 2);
        __builtin_memcpy(&ub, &bb, 2);
        return (uint32_t)ua | ((uint32_t)ub << 16);
    };

    float ss2 = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i], pwv = pwu4[i], rv = ru4[i];
        const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(pwv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
        const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(pwv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
        const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(pwv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
        const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(pwv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
        uint4 uv;
        uv.x = pack2(r0.x + s0.x * inv_rms1 * (1.0f + w0.x), r0.y + s0.y * inv_rms1 * (1.0f + w0.y));
        uv.y = pack2(r1.x + s1.x * inv_rms1 * (1.0f + w1.x), r1.y + s1.y * inv_rms1 * (1.0f + w1.y));
        uv.z = pack2(r2.x + s2.x * inv_rms1 * (1.0f + w2.x), r2.y + s2.y * inv_rms1 * (1.0f + w2.y));
        uv.w = pack2(r3.x + s3.x * inv_rms1 * (1.0f + w3.x), r3.y + s3.y * inv_rms1 * (1.0f + w3.y));
        ru4[i] = uv;
        const float2 u0 = mg_bf16x2_u32_to_f32x2(uv.x);
        const float2 u1 = mg_bf16x2_u32_to_f32x2(uv.y);
        const float2 u2 = mg_bf16x2_u32_to_f32x2(uv.z);
        const float2 u3 = mg_bf16x2_u32_to_f32x2(uv.w);
        ss2 = fmaf(u0.x, u0.x, fmaf(u0.y, u0.y, fmaf(u1.x, u1.x, fmaf(u1.y, u1.y, ss2))));
        ss2 = fmaf(u2.x, u2.x, fmaf(u2.y, u2.y, fmaf(u3.x, u3.x, fmaf(u3.y, u3.y, ss2))));
    }
    const float total_ss2 = mg_block_sum(ss2, smem);
    const float inv_rms2 = rsqrtf(total_ss2 / (float)D + next_eps);
    const float bias = next_centered ? 1.0f : 0.0f;

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 rv = ru4[i], wv = nwu4[i];
        const float2 x0 = mg_bf16x2_u32_to_f32x2(rv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x);
        const float2 x1 = mg_bf16x2_u32_to_f32x2(rv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y);
        const float2 x2 = mg_bf16x2_u32_to_f32x2(rv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z);
        const float2 x3 = mg_bf16x2_u32_to_f32x2(rv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w);
        uint4 ov;
        ov.x = pack2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
        ov.y = pack2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
        ov.z = pack2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
        ov.w = pack2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
        nu4[i] = ov;
    }
}

static constexpr int kMgTileK = 6656;

__global__ void mg_nvfp4_gemv_t1_splitk_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float* __restrict__ partial,
    int N,
    int K) {
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;
    const int split_id = blockIdx.y;
    const int num_splits = gridDim.y;

    const int n_blks_total = K >> 4;
    const int total_pairs = K >> 5;
    const int pairs_per_split = (total_pairs + num_splits - 1) / num_splits;
    const int p_begin = split_id * pairs_per_split;
    const int p_end = (p_begin + pairs_per_split < total_pairs) ? (p_begin + pairs_per_split) : total_pairs;

    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wr0 = (row0 < N) ? (w_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sr0 = (row0 < N) ? (w_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wr1 = (row1 < N) ? (w_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sr1 = (row1 < N) ? (w_sc + (size_t)row1 * sc_stride) : nullptr;

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    constexpr int kTilePairs = kMgTileK >> 5;

    for (int p0 = p_begin; p0 < p_end; p0 += kTilePairs) {
        const int tile_pairs = (p0 + kTilePairs <= p_end) ? kTilePairs : (p_end - p0);
        const int n_u4 = tile_pairs << 2;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + ((size_t)p0 << 5));
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        if (wr0 && wr1) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p0 + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
                const mg_u32x4_t w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
                const uint16_t s1p = mg_nt_load_u16(sr1 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
                sum1 += mg_dot16_e2m1_vec(xv0, xv1, w1[0], w1[1], mg_e4m3((uint8_t)(s1p & 0xFFu)));
                sum1 += mg_dot16_e2m1_vec(xv2, xv3, w1[2], w1[3], mg_e4m3((uint8_t)(s1p >> 8)));
            }
        } else if (wr0) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p0 + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
            }
        }
        if (p0 + kTilePairs < p_end) __syncthreads();
    }

    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) partial[(size_t)split_id * (size_t)N + (size_t)row0] = sum0;
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) partial[(size_t)split_id * (size_t)N + (size_t)row1] = sum1;
    }
}

__global__ void mg_splitk_reduce_bf16_kernel(
    const float* __restrict__ partial,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int N,
    int num_splits) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N) return;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        acc += partial[(size_t)s * (size_t)N + (size_t)row];
    }
    y[row] = mg_f2bf(acc * global_scale);
}

__global__ void mg_nvfp4_gemv_t1_nr2_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int N,
    int K) {
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;

    const int n_blks_total = K >> 4;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wr0 = (row0 < N) ? (w_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sr0 = (row0 < N) ? (w_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wr1 = (row1 < N) ? (w_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sr1 = (row1 < N) ? (w_sc + (size_t)row1 * sc_stride) : nullptr;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kMgTileK) {
        const int tile_k = (k0 + kMgTileK <= K) ? kMgTileK : (K - k0);
        const int n_u4 = tile_k >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + k0);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        const int tile_pairs = tile_k >> 5;
        const int p_base = k0 >> 5;
        if (wr0 && wr1) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
                const mg_u32x4_t w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
                const uint16_t s1p = mg_nt_load_u16(sr1 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
                sum1 += mg_dot16_e2m1_vec(xv0, xv1, w1[0], w1[1], mg_e4m3((uint8_t)(s1p & 0xFFu)));
                sum1 += mg_dot16_e2m1_vec(xv2, xv3, w1[2], w1[3], mg_e4m3((uint8_t)(s1p >> 8)));
            }
        } else if (wr0) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
            }
        }
        if (k0 + kMgTileK < K) __syncthreads();
    }

    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) y[row0] = mg_f2bf(sum0 * global_scale);
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) y[row1] = mg_f2bf(sum1 * global_scale);
    }
}

template <int BM>
__global__ void mg_nvfp4_gemv_multi_m_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= N) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        sums[m] = mg_warp_sum(sums[m]);
        if (lane == 0) {
            y[(size_t)m * (size_t)N + (size_t)row] = mg_f2bf(sums[m] * global_scale);
        }
    }
}

template <int MAX_M>
__global__ void mg_nvfp4_gemv_multi_m_rt_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ y,
    int M,
    int N,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= N) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    for (int m = 0; m < M; ++m) {
        sums[m] = mg_warp_sum(sums[m]);
        if (lane == 0) {
            y[(size_t)m * (size_t)N + (size_t)row] = mg_f2bf(sums[m] * global_scale);
        }
    }
}

__global__ void mg_nvfp4_gemv_qkvg_t1_nr2_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    int K) {
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int g_row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int g_row1 = g_row0 + 1;
    const int total_N = Nq + Nk + Nv + Ng;

    auto resolve = [&](int gr, const uint8_t*& wf, const uint8_t*& ws, float& gs, __hip_bfloat16*& yd, int& lr) {
        if (gr >= total_N) {
            wf = nullptr; ws = nullptr; gs = 0.0f; yd = nullptr; lr = 0;
            return;
        }
        if (gr < Nq) {
            wf = wq_fp4; ws = wq_sc; gs = gsq; yd = yq; lr = gr;
        } else if (gr < Nq + Nk) {
            wf = wk_fp4; ws = wk_sc; gs = gsk; yd = yk; lr = gr - Nq;
        } else if (gr < Nq + Nk + Nv) {
            wf = wv_fp4; ws = wv_sc; gs = gsv; yd = yv; lr = gr - Nq - Nk;
        } else {
            wf = wg_fp4; ws = wg_sc; gs = gsg; yd = yg; lr = gr - Nq - Nk - Nv;
        }
    };

    const uint8_t *wf0, *ws0, *wf1, *ws1;
    float gs0, gs1;
    __hip_bfloat16 *yd0, *yd1;
    int lr0, lr1;
    resolve(g_row0, wf0, ws0, gs0, yd0, lr0);
    resolve(g_row1, wf1, ws1, gs1, yd1, lr1);

    const int n_blks_total = K >> 4;
    const uint8_t* wr0 = wf0 ? (wf0 + (size_t)lr0 * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sr0 = ws0 ? (ws0 + (size_t)lr0 * (size_t)n_blks_total) : nullptr;
    const uint8_t* wr1 = wf1 ? (wf1 + (size_t)lr1 * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sr1 = ws1 ? (ws1 + (size_t)lr1 * (size_t)n_blks_total) : nullptr;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kMgTileK) {
        const int tile_k = (k0 + kMgTileK <= K) ? kMgTileK : (K - k0);
        const int n_u4 = tile_k >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + k0);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        const int tile_pairs = tile_k >> 5;
        const int p_base = k0 >> 5;
        if (wr0 && wr1) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
                const mg_u32x4_t w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
                const uint16_t s1p = mg_nt_load_u16(sr1 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
                sum1 += mg_dot16_e2m1_vec(xv0, xv1, w1[0], w1[1], mg_e4m3((uint8_t)(s1p & 0xFFu)));
                sum1 += mg_dot16_e2m1_vec(xv2, xv3, w1[2], w1[3], mg_e4m3((uint8_t)(s1p >> 8)));
            }
        } else if (wr0) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
            }
        }
        if (k0 + kMgTileK < K) __syncthreads();
    }

    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) yd0[lr0] = mg_f2bf(sum0 * gs0);
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) yd1[lr1] = mg_f2bf(sum1 * gs1);
    }
}

template <int BM>
__global__ void mg_nvfp4_gemv_qkvg_multi_m_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int g_row = blockIdx.x * warps_per_block + wid;
    const int total_N = Nq + Nk + Nv + Ng;
    if (g_row >= total_N) return;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    float gs;
    __hip_bfloat16* y_dst;
    int l_row;
    int l_N;
    if (g_row < Nq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; gs = gsq; y_dst = yq; l_row = g_row; l_N = Nq;
    } else if (g_row < Nq + Nk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; gs = gsk; y_dst = yk; l_row = g_row - Nq; l_N = Nk;
    } else if (g_row < Nq + Nk + Nv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; gs = gsv; y_dst = yv; l_row = g_row - Nq - Nk; l_N = Nv;
    } else {
        w_fp4 = wg_fp4; w_sc = wg_sc; gs = gsg; y_dst = yg; l_row = g_row - Nq - Nk - Nv; l_N = Ng;
    }

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)l_row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)l_row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        sums[m] = mg_warp_sum(sums[m]);
        if (lane == 0) {
            y_dst[(size_t)m * (size_t)l_N + (size_t)l_row] = mg_f2bf(sums[m] * gs);
        }
    }
}

template <int MAX_M>
__global__ void mg_nvfp4_gemv_qkvg_multi_m_rt_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __hip_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __hip_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __hip_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __hip_bfloat16* __restrict__ yg,
    int M,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int g_row = blockIdx.x * warps_per_block + wid;
    const int total_N = Nq + Nk + Nv + Ng;
    if (g_row >= total_N) return;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    float gs;
    __hip_bfloat16* y_dst;
    int l_row;
    int l_N;
    if (g_row < Nq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; gs = gsq; y_dst = yq; l_row = g_row; l_N = Nq;
    } else if (g_row < Nq + Nk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; gs = gsk; y_dst = yk; l_row = g_row - Nq; l_N = Nk;
    } else if (g_row < Nq + Nk + Nv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; gs = gsv; y_dst = yv; l_row = g_row - Nq - Nk; l_N = Nv;
    } else {
        w_fp4 = wg_fp4; w_sc = wg_sc; gs = gsg; y_dst = yg; l_row = g_row - Nq - Nk - Nv; l_N = Ng;
    }

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)l_row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)l_row * (size_t)n_blks;

    float sums[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    for (int m = 0; m < M; ++m) {
        sums[m] = mg_warp_sum(sums[m]);
        if (lane == 0) {
            y_dst[(size_t)m * (size_t)l_N + (size_t)l_row] = mg_f2bf(sums[m] * gs);
        }
    }
}

__global__ void mg_nvfp4_gate_up_swiglu_t1_lds_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __hip_bfloat16* __restrict__ out,
    int inter,
    int K) {
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;

    const int n_blks_total = K >> 4;
    const uint8_t* wgr = (row < inter) ? (wg_fp4 + (size_t)row * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sgr = (row < inter) ? (wg_sc + (size_t)row * (size_t)n_blks_total) : nullptr;
    const uint8_t* wur = (row < inter) ? (wu_fp4 + (size_t)row * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sur = (row < inter) ? (wu_sc + (size_t)row * (size_t)n_blks_total) : nullptr;

    float g_sum = 0.0f;
    float u_sum = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kMgTileK) {
        const int tile_k = (k0 + kMgTileK <= K) ? kMgTileK : (K - k0);
        const int n_u4 = tile_k >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + k0);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        if (wgr) {
            const int tile_pairs = tile_k >> 5;
            const int p_base = k0 >> 5;
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t wg = mg_nt_load_u4(wgr + (size_t)p * 16u);
                const uint16_t sgp = mg_nt_load_u16(sgr + (size_t)p * 2u);
                const mg_u32x4_t wu = mg_nt_load_u4(wur + (size_t)p * 16u);
                const uint16_t sup = mg_nt_load_u16(sur + (size_t)p * 2u);
                g_sum += mg_dot16_e2m1_vec(xv0, xv1, wg[0], wg[1], mg_e4m3((uint8_t)(sgp & 0xFFu)));
                g_sum += mg_dot16_e2m1_vec(xv2, xv3, wg[2], wg[3], mg_e4m3((uint8_t)(sgp >> 8)));
                u_sum += mg_dot16_e2m1_vec(xv0, xv1, wu[0], wu[1], mg_e4m3((uint8_t)(sup & 0xFFu)));
                u_sum += mg_dot16_e2m1_vec(xv2, xv3, wu[2], wu[3], mg_e4m3((uint8_t)(sup >> 8)));
            }
        }
        if (k0 + kMgTileK < K) __syncthreads();
    }

    if (wgr) {
        g_sum = mg_warp_sum(g_sum) * gsg;
        u_sum = mg_warp_sum(u_sum) * gsu;
        if (lane == 0) {
            const float silu_g = g_sum / (1.0f + expf(-g_sum));
            out[row] = mg_f2bf(silu_g * u_sum);
        }
    }
}

template <int BM>
__global__ void mg_nvfp4_gate_up_swiglu_multi_m_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __hip_bfloat16* __restrict__ out,
    int inter,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= inter) return;

    const int n_blks = K >> 4;
    const uint8_t* wgr = wg_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sgr = wg_sc + (size_t)row * (size_t)n_blks;
    const uint8_t* wur = wu_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sur = wu_sc + (size_t)row * (size_t)n_blks;

    float g_sums[BM];
    float u_sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        g_sums[m] = 0.0f;
        u_sums[m] = 0.0f;
    }

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t wg16 = mg_nt_load_u4(wgr + (size_t)p * 16u);
        const uint16_t sgp = mg_nt_load_u16(sgr + (size_t)p * 2u);
        const mg_u32x4_t wu16 = mg_nt_load_u4(wur + (size_t)p * 16u);
        const uint16_t sup = mg_nt_load_u16(sur + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(wg16[0], wg16[1], mg_e4m3((uint8_t)(sgp & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            g_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wg16[2], wg16[3], mg_e4m3((uint8_t)(sgp >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            g_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wu16[0], wu16[1], mg_e4m3((uint8_t)(sup & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            u_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wu16[2], wu16[3], mg_e4m3((uint8_t)(sup >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            u_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        const float g = mg_warp_sum(g_sums[m]) * gsg;
        const float u = mg_warp_sum(u_sums[m]) * gsu;
        if (lane == 0) {
            out[(size_t)m * (size_t)inter + (size_t)row] = mg_f2bf((g / (1.0f + expf(-g))) * u);
        }
    }
}

template <int MAX_M>
__global__ void mg_nvfp4_gate_up_swiglu_multi_m_rt_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __hip_bfloat16* __restrict__ out,
    int M,
    int inter,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= inter) return;

    const int n_blks = K >> 4;
    const uint8_t* wgr = wg_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sgr = wg_sc + (size_t)row * (size_t)n_blks;
    const uint8_t* wur = wu_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sur = wu_sc + (size_t)row * (size_t)n_blks;

    float g_sums[MAX_M];
    float u_sums[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        g_sums[m] = 0.0f;
        u_sums[m] = 0.0f;
    }

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t wg16 = mg_nt_load_u4(wgr + (size_t)p * 16u);
        const uint16_t sgp = mg_nt_load_u16(sgr + (size_t)p * 2u);
        const mg_u32x4_t wu16 = mg_nt_load_u4(wur + (size_t)p * 16u);
        const uint16_t sup = mg_nt_load_u16(sur + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(wg16[0], wg16[1], mg_e4m3((uint8_t)(sgp & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            g_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wg16[2], wg16[3], mg_e4m3((uint8_t)(sgp >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            g_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wu16[0], wu16[1], mg_e4m3((uint8_t)(sup & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            u_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(wu16[2], wu16[3], mg_e4m3((uint8_t)(sup >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            u_sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                           *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    for (int m = 0; m < M; ++m) {
        const float g = mg_warp_sum(g_sums[m]) * gsg;
        const float u = mg_warp_sum(u_sums[m]) * gsu;
        if (lane == 0) {
            out[(size_t)m * (size_t)inter + (size_t)row] = mg_f2bf((g / (1.0f + expf(-g))) * u);
        }
    }
}

__global__ void mg_swiglu_kernel(
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ up,
    __hip_bfloat16* __restrict__ out,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = mg_bf2f(gate[i]);
    const float u = mg_bf2f(up[i]);
    out[i] = mg_f2bf((g / (1.0f + expf(-g))) * u);
}

__global__ void mg_swiglu_vec8_kernel(
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ up,
    __hip_bfloat16* __restrict__ out,
    int n8) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n8) return;
    const uint4 gv = reinterpret_cast<const uint4*>(gate)[idx];
    const uint4 uv = reinterpret_cast<const uint4*>(up)[idx];
    auto silu_mul2 = [](uint32_t g2, uint32_t u2) -> uint32_t {
        const float2 gf = mg_bf16x2_u32_to_f32x2(g2);
        const float2 uf = mg_bf16x2_u32_to_f32x2(u2);
        const float r0 = (gf.x / (1.0f + expf(-gf.x))) * uf.x;
        const float r1 = (gf.y / (1.0f + expf(-gf.y))) * uf.y;
        return mg_f32x2_to_bf16x2_u32(r0, r1);
    };
    reinterpret_cast<uint4*>(out)[idx] = make_uint4(
        silu_mul2(gv.x, uv.x),
        silu_mul2(gv.y, uv.y),
        silu_mul2(gv.z, uv.z),
        silu_mul2(gv.w, uv.w));
}

__device__ __forceinline__ void mg_head_qk_norm_rope(
    float* vals,
    int HD,
    int pos,
    float rope_theta,
    float eps,
    float scale_factor,
    int tid,
    int bdim) {
    float ss = 0.0f;
    for (int d = tid; d < HD; d += bdim) {
        ss += vals[d] * vals[d];
    }
    __shared__ float smem[32];
    const float total_ss = mg_block_sum(ss, smem);
    const float inv_rms = rsqrtf(total_ss / (float)HD + eps) * scale_factor;
    for (int d = tid; d < HD; d += bdim) {
        vals[d] *= inv_rms;
    }
    __syncthreads();

    if (rope_theta > 0.0f) {
        const int half = HD >> 1;
        for (int d = tid; d < half; d += bdim) {
            const float freq = (float)pos / powf(rope_theta, (float)(2 * d) / (float)HD);
            float s, c;
            sincosf(freq, &s, &c);
            const float v0 = vals[d];
            const float v1 = vals[d + half];
            vals[d] = v0 * c - v1 * s;
            vals[d + half] = v1 * c + v0 * s;
        }
        __syncthreads();
    }
}

__global__ void mg_qk_norm_rope_kv_write_kernel(
    __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor) {
    const int t = blockIdx.y;
    const int h = blockIdx.x;
    if (t >= T) return;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int pos = start_pos + t;

    extern __shared__ float sh_vals[];
    if (h < Hq) {
        __hip_bfloat16* qr = q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __hip_bfloat16* kr = k_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __hip_bfloat16* vr = v_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __hip_bfloat16* kc = k_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __hip_bfloat16* vc = v_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            sh_vals[d] = mg_bf2f(kr[d]);
            vc[d] = vr[d];
        }
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) kc[d] = mg_f2bf(sh_vals[d]);
    }
}

__global__ void mg_qk_norm_rope_kv_write_batch_kernel(
    __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    const int32_t* __restrict__ d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor) {
    const int b = blockIdx.y;
    const int h = blockIdx.x;
    if (b >= B) return;
    const int pos = d_positions[b];

    extern __shared__ float sh_vals[];
    if (h < Hq) {
        __hip_bfloat16* qr = q + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __hip_bfloat16* kr = k_in + ((size_t)b * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __hip_bfloat16* vr = v_in + ((size_t)b * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __hip_bfloat16* kc = d_k_caches[b] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __hip_bfloat16* vc = d_v_caches[b] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) {
            sh_vals[d] = mg_bf2f(kr[d]);
            vc[d] = vr[d];
        }
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, 1.0f, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) kc[d] = mg_f2bf(sh_vals[d]);
    }
}

__device__ __forceinline__ void mg_attn_head_impl(
    const __hip_bfloat16* q_head,
    const __hip_bfloat16* gate_head,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    __hip_bfloat16* out_head,
    int pos,
    int kv_head,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window) {
    const int k_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_end = pos + 1;
    const float scale = rsqrtf((float)HD);

    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;
    const int nwarps = blockDim.x / warpSize;

    extern __shared__ float smem[];
    float* sh_q = smem;
    float* sh_m = sh_q + HD;
    float* sh_l = sh_m + nwarps;
    float* sh_o = sh_l + nwarps;

    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        sh_q[d] = mg_bf2f(q_head[d]);
    }
    __syncthreads();

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int elems_per_lane = (HD + warpSize - 1) / warpSize;

    for (int k = k_start + wid; k < k_end; k += nwarps) {
        const int slot_k = k % kv_cap;
        const __hip_bfloat16* kc = k_cache + ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD;
        const __hip_bfloat16* vc = v_cache + ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD;
        float dot = 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + e * warpSize;
            if (d < HD) dot += sh_q[d] * mg_bf2f(kc[d]);
        }
        dot = mg_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_w, dot);
        const float alpha = expf(m_w - m_new);
        const float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + e * warpSize;
            if (d < HD) o_reg[e] = o_reg[e] * alpha + p * mg_bf2f(vc[d]);
        }
        m_w = m_new;
    }

    if (lane == 0) {
        sh_m[wid] = m_w;
        sh_l[wid] = l_w;
    }
    for (int e = 0; e < elems_per_lane; ++e) {
        const int d = lane + e * warpSize;
        if (d < HD) sh_o[wid * HD + d] = o_reg[e];
    }
    __syncthreads();

    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float m_all = -FLT_MAX;
        for (int w = 0; w < nwarps; ++w) m_all = fmaxf(m_all, sh_m[w]);
        float l_all = 0.0f;
        float o_all = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            if (sh_l[w] > 0.0f) {
                const float fac = expf(sh_m[w] - m_all);
                l_all += sh_l[w] * fac;
                o_all += sh_o[w * HD + d] * fac;
            }
        }
        const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
        const float g = mg_bf2f(gate_head[d]);
        const float sig = 1.0f / (1.0f + expf(-g));
        out_head[d] = mg_f2bf(val * sig);
    }
}

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__)
#define MG_IS_GFX11_RDNA3 1
#else
#define MG_IS_GFX11_RDNA3 0
#endif

using mg_s16x16_t = short __attribute__((ext_vector_type(16)));
using mg_f32x8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ short mg_f32_to_bf16_bits(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (short)(u >> 16);
}

__global__ void mg_attn_gated_prefill_wmma_gfx11_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int start_pos,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window) {
#if MG_IS_GFX11_RDNA3
    constexpr int HD = 128;
    constexpr int BK = 16;
    constexpr int NW = 4;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int ml = lane & 15;
    const int half = lane >> 4;
    const int h = blockIdx.x;
    const int q_block_base = blockIdx.y * (NW * 16);
    const int q_tile = q_block_base + wid * 16;
    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);

    __shared__ __align__(32) short sh_k[BK][HD + 8];
    __shared__ __align__(32) short sh_v[BK][HD + 8];
    __shared__ __align__(32) short sh_p[NW][16][16];

    mg_s16x16_t q_frag[8];
    const int q_row_idx = q_tile + ml;
    if (q_row_idx < T) {
        const short* qr = reinterpret_cast<const short*>(q + ((size_t)q_row_idx * (size_t)Hq + (size_t)h) * (size_t)HD);
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(qr + dc * 16);
            const uint4 v1 = *reinterpret_cast<const uint4*>(qr + dc * 16 + 8);
            const short* s0 = reinterpret_cast<const short*>(&v0);
            const short* s1 = reinterpret_cast<const short*>(&v1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q_frag[dc][i] = s0[i];
                q_frag[dc][i + 8] = s1[i];
            }
        }
    } else {
        #pragma unroll
        for (int dc = 0; dc < 8; ++dc) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) q_frag[dc][i] = 0;
        }
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        m_row[j] = -FLT_MAX;
        l_row[j] = 0.0f;
    }

    mg_f32x8_t o_acc[8];
    #pragma unroll
    for (int dc = 0; dc < 8; ++dc) {
        o_acc[dc] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const int blk_min_pos = start_pos + q_block_base;
    const int blk_max_t = (q_block_base + NW * 16 - 1 < T) ? (q_block_base + NW * 16 - 1) : (T - 1);
    const int blk_max_pos = start_pos + blk_max_t;
    const int k_begin = (sliding_window > 0 && blk_min_pos >= sliding_window) ? (blk_min_pos - sliding_window + 1) : 0;
    const int k_limit = blk_max_pos + 1;

    for (int kb = k_begin; kb < k_limit; kb += BK) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        for (int idx = tid; idx < BK * (HD / 8); idx += NW * 32) {
            const int tk = idx >> 4;
            const int vec = idx & 15;
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)vec * 8u;
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = *reinterpret_cast<const uint4*>(k_cache + base);
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = *reinterpret_cast<const uint4*>(v_cache + base);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = z;
                *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = z;
            }
        }
        __syncthreads();

        const int wave_max_t = (q_tile + 15 < T) ? (q_tile + 15) : (T - 1);
        const int wave_max_pos = start_pos + wave_max_t;
        const int wave_min_pos = start_pos + q_tile;
        const int wave_k_min = (sliding_window > 0 && wave_min_pos >= sliding_window) ? (wave_min_pos - sliding_window + 1) : 0;
        if (q_tile < T && kb <= wave_max_pos && kb + tile_len > wave_k_min) {
            mg_f32x8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const mg_s16x16_t k_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_k[ml][dc * 16]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[dc], k_frag, s_acc);
            }

            const int k_pos = kb + ml;
            const bool k_in_tile = (ml < tile_len);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = 2 * j + half;
                const int q_t = q_tile + r;
                const int q_pos = start_pos + q_t;
                const int r_k_min = (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
                const bool valid = (q_t < T) && k_in_tile && (k_pos <= q_pos) && (k_pos >= r_k_min);
                float sv = valid ? (s_acc[j] * scale) : -FLT_MAX;

                float tmax = sv;
                tmax = fmaxf(tmax, __shfl_xor(tmax, 1));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 2));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 4));
                tmax = fmaxf(tmax, __shfl_xor(tmax, 8));

                if (tmax > -1e30f) {
                    const float m_new = fmaxf(m_row[j], tmax);
                    const float alpha = (m_row[j] > -1e30f) ? expf(m_row[j] - m_new) : 0.0f;
                    const float pv = valid ? expf(sv - m_new) : 0.0f;
                    float psum = pv;
                    psum += __shfl_xor(psum, 1);
                    psum += __shfl_xor(psum, 2);
                    psum += __shfl_xor(psum, 4);
                    psum += __shfl_xor(psum, 8);
                    l_row[j] = l_row[j] * alpha + psum;
                    m_row[j] = m_new;
                    #pragma unroll
                    for (int dc = 0; dc < 8; ++dc) {
                        o_acc[dc][j] *= alpha;
                    }
                    sh_p[wid][r][ml] = mg_f32_to_bf16_bits(pv);
                } else {
                    sh_p[wid][r][ml] = 0;
                }
            }
            __builtin_amdgcn_s_barrier();

            const mg_s16x16_t p_frag = *reinterpret_cast<const mg_s16x16_t*>(&sh_p[wid][ml][0]);
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                mg_s16x16_t v_frag;
                const int d_col = dc * 16 + ml;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    v_frag[k] = sh_v[k][d_col];
                }
                o_acc[dc] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[dc]);
            }
        } else {
            __builtin_amdgcn_s_barrier();
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = 2 * j + half;
        const int q_t = q_tile + r;
        if (q_t < T) {
            const float inv_l = (l_row[j] > 0.0f) ? (1.0f / l_row[j]) : 0.0f;
            const size_t q_off = ((size_t)q_t * (size_t)Hq + (size_t)h) * (size_t)HD;
            const __hip_bfloat16* gr = gate + q_off;
            __hip_bfloat16* orow = out + q_off;
            #pragma unroll
            for (int dc = 0; dc < 8; ++dc) {
                const int d = dc * 16 + ml;
                const float g = mg_bf2f(gr[d]);
                const float sig = 1.0f / (1.0f + expf(-g));
                orow[d] = mg_f2bf((o_acc[dc][j] * inv_l) * sig);
            }
        }
    }
#else
    (void)q; (void)gate; (void)k_cache; (void)v_cache; (void)out;
    (void)start_pos; (void)T; (void)Hq; (void)Hkv; (void)kv_cap; (void)sliding_window;
#endif
}

__global__ void mg_attn_gated_prefill_tiled_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int start_pos,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window) {
    constexpr int HD = 128;
    constexpr int BK = 16;
    const int nwarps = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int h = blockIdx.x;
    const int q_base = blockIdx.y * nwarps;
    const int t = q_base + wid;
    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);

    __shared__ __hip_bfloat16 sh_k[BK][HD];
    __shared__ __hip_bfloat16 sh_v[BK][HD];

    const int pos = start_pos + t;
    const int max_pos = start_pos + ((q_base + nwarps - 1 < T) ? (q_base + nwarps - 1) : (T - 1));
    const int min_pos = start_pos + q_base;
    const int k_begin = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_limit = max_pos + 1;
    const int my_k_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int elems_per_lane = HD / warpSize;
    const int d_base = lane * elems_per_lane;
    if (t < T) {
        const __hip_bfloat16* qr = q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int e = 0; e < elems_per_lane; ++e) {
            q_reg[e] = mg_bf2f(qr[d_base + e]);
        }
    }

    float m_w = -FLT_MAX;
    float l_w = 0.0f;

    for (int kb = k_begin; kb < k_limit; kb += BK) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        for (int idx = threadIdx.x; idx < tile_len * (HD / 8); idx += blockDim.x) {
            const int tk = idx / (HD / 8);
            const int vec = idx % (HD / 8);
            const int slot_k = (kb + tk) % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)vec * 8u;
            *reinterpret_cast<uint4*>(&sh_k[tk][vec * 8]) = *reinterpret_cast<const uint4*>(k_cache + base);
            *reinterpret_cast<uint4*>(&sh_v[tk][vec * 8]) = *reinterpret_cast<const uint4*>(v_cache + base);
        }
        __syncthreads();

        if (t < T && kb <= pos) {
            const int tk_end = (kb + tile_len - 1 <= pos) ? tile_len : (pos - kb + 1);
            const int tk_start = (kb < my_k_start) ? (my_k_start - kb) : 0;
            for (int tk = tk_start; tk < tk_end; ++tk) {
                float dot = 0.0f;
                if (elems_per_lane == 4) {
                    const uint2 kv = *reinterpret_cast<const uint2*>(&sh_k[tk][d_base]);
                    const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
                    const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
                    dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, q_reg[3] * kf1.y)));
                } else {
                    for (int e = 0; e < elems_per_lane; ++e) {
                        dot = fmaf(q_reg[e], mg_bf2f(sh_k[tk][d_base + e]), dot);
                    }
                }
                dot = mg_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_w, dot);
                const float alpha = expf(m_w - m_new);
                const float p = expf(dot - m_new);
                l_w = l_w * alpha + p;
                if (elems_per_lane == 4) {
                    const uint2 vv = *reinterpret_cast<const uint2*>(&sh_v[tk][d_base]);
                    const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
                    const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);
                    o_reg[0] = fmaf(p, vf0.x, o_reg[0] * alpha);
                    o_reg[1] = fmaf(p, vf0.y, o_reg[1] * alpha);
                    o_reg[2] = fmaf(p, vf1.x, o_reg[2] * alpha);
                    o_reg[3] = fmaf(p, vf1.y, o_reg[3] * alpha);
                } else {
                    for (int e = 0; e < elems_per_lane; ++e) {
                        o_reg[e] = fmaf(p, mg_bf2f(sh_v[tk][d_base + e]), o_reg[e] * alpha);
                    }
                }
                m_w = m_new;
            }
        }
        __syncthreads();
    }

    if (t < T) {
        const size_t q_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        const __hip_bfloat16* gr = gate + q_off;
        __hip_bfloat16* orow = out + q_off;
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = d_base + e;
            const float g = mg_bf2f(gr[d]);
            const float sig = 1.0f / (1.0f + expf(-g));
            orow[d] = mg_f2bf((o_reg[e] * inv_l) * sig);
        }
    }
}

__global__ void mg_attn_gated_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (h >= Hq || t >= T) return;
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int pos = start_pos + t;
    const int kv_head = h / (Hq / Hkv);
    const size_t q_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
    mg_attn_head_impl(
        q + q_off, gate + q_off, k_cache, v_cache, out + q_off,
        pos, kv_head, Hkv, HD, kv_cap, sliding_window);
}

__global__ void mg_attn_gated_batch_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    if (h >= Hq || b >= B) return;
    const int pos = d_positions[b];
    const int kv_head = h / (Hq / Hkv);
    const size_t q_off = ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
    mg_attn_head_impl(
        q + q_off, gate + q_off, d_k_caches[b], d_v_caches[b], out + q_off,
        pos, kv_head, Hkv, HD, kv_cap, sliding_window);
}

template <int BT>
__global__ void mg_attn_gated_splitk_part_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_o,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window,
    int num_splits) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int split_id = blockIdx.y;
    const int t_base = blockIdx.z * BT;
    if (h >= Hq || split_id >= num_splits || t_base >= T) return;
    const int t_cnt = (t_base + BT <= T) ? BT : (T - t_base);
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    const int min_pos = start_pos + t_base;
    const int max_pos = start_pos + t_base + t_cnt - 1;
    const int k_all_start = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_all_end = max_pos + 1;
    const int total_k = k_all_end - k_all_start;
    const int chunk = (total_k + num_splits - 1) / num_splits;
    const int k_begin = k_all_start + split_id * chunk;
    const int k_end = (k_begin + chunk < k_all_end) ? (k_begin + chunk) : k_all_end;

    if (k_begin >= k_end) {
        if ((int)threadIdx.x < t_cnt) {
            const int t = t_base + (int)threadIdx.x;
            const size_t ml_idx = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
            partial_m[ml_idx] = -FLT_MAX;
            partial_l[ml_idx] = 0.0f;
        }
        return;
    }

    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);
    const int lane = threadIdx.x & (warpSize - 1);
    const int wid = threadIdx.x / warpSize;
    const int nwarps = blockDim.x / warpSize;
    const int elems_per_lane = HD / warpSize;
    const int d_base = lane * elems_per_lane;

    float q_reg[BT][4];
    float m_w[BT];
    float l_w[BT];
    float o_reg[BT][4];
    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        m_w[bt] = -FLT_MAX;
        l_w[bt] = 0.0f;
        o_reg[bt][0] = 0.0f;
        o_reg[bt][1] = 0.0f;
        o_reg[bt][2] = 0.0f;
        o_reg[bt][3] = 0.0f;
        if (bt < t_cnt) {
            const __hip_bfloat16* qr = q + ((size_t)(t_base + bt) * (size_t)Hq + (size_t)h) * (size_t)HD + d_base;
            if (elems_per_lane == 4) {
                const uint2 qv = *reinterpret_cast<const uint2*>(qr);
                const float2 q0 = mg_bf16x2_u32_to_f32x2(qv.x);
                const float2 q1 = mg_bf16x2_u32_to_f32x2(qv.y);
                q_reg[bt][0] = q0.x; q_reg[bt][1] = q0.y; q_reg[bt][2] = q1.x; q_reg[bt][3] = q1.y;
            } else {
                const uint32_t qv = *reinterpret_cast<const uint32_t*>(qr);
                const float2 q0 = mg_bf16x2_u32_to_f32x2(qv);
                q_reg[bt][0] = q0.x; q_reg[bt][1] = q0.y; q_reg[bt][2] = 0.0f; q_reg[bt][3] = 0.0f;
            }
        } else {
            q_reg[bt][0] = 0.0f; q_reg[bt][1] = 0.0f; q_reg[bt][2] = 0.0f; q_reg[bt][3] = 0.0f;
        }
    }

    for (int k = k_begin + wid; k < k_end; k += nwarps) {
        const int slot_k = k % kv_cap;
        const size_t kv_off = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)d_base;
        float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
        float vv0 = 0.0f, vv1 = 0.0f, vv2 = 0.0f, vv3 = 0.0f;
        if (elems_per_lane == 4) {
            const uint2 k2 = *reinterpret_cast<const uint2*>(k_cache + kv_off);
            const uint2 v2 = *reinterpret_cast<const uint2*>(v_cache + kv_off);
            const float2 kf0 = mg_bf16x2_u32_to_f32x2(k2.x);
            const float2 kf1 = mg_bf16x2_u32_to_f32x2(k2.y);
            const float2 vf0 = mg_bf16x2_u32_to_f32x2(v2.x);
            const float2 vf1 = mg_bf16x2_u32_to_f32x2(v2.y);
            kv0 = kf0.x; kv1 = kf0.y; kv2 = kf1.x; kv3 = kf1.y;
            vv0 = vf0.x; vv1 = vf0.y; vv2 = vf1.x; vv3 = vf1.y;
        } else {
            const uint32_t k1 = *reinterpret_cast<const uint32_t*>(k_cache + kv_off);
            const uint32_t v1 = *reinterpret_cast<const uint32_t*>(v_cache + kv_off);
            const float2 kf0 = mg_bf16x2_u32_to_f32x2(k1);
            const float2 vf0 = mg_bf16x2_u32_to_f32x2(v1);
            kv0 = kf0.x; kv1 = kf0.y;
            vv0 = vf0.x; vv1 = vf0.y;
        }

        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (bt < t_cnt) {
                const int q_pos = start_pos + t_base + bt;
                const int r_k_min = (sliding_window > 0 && q_pos >= sliding_window) ? (q_pos - sliding_window + 1) : 0;
                if (k <= q_pos && k >= r_k_min) {
                    float dot = fmaf(q_reg[bt][0], kv0, q_reg[bt][1] * kv1);
                    if (elems_per_lane == 4) {
                        dot = fmaf(q_reg[bt][2], kv2, fmaf(q_reg[bt][3], kv3, dot));
                    }
                    dot = mg_warp_sum(dot) * scale;
                    const float m_new = fmaxf(m_w[bt], dot);
                    const float alpha = (l_w[bt] > 0.0f) ? expf(m_w[bt] - m_new) : 0.0f;
                    const float p = expf(dot - m_new);
                    l_w[bt] = l_w[bt] * alpha + p;
                    o_reg[bt][0] = fmaf(p, vv0, o_reg[bt][0] * alpha);
                    o_reg[bt][1] = fmaf(p, vv1, o_reg[bt][1] * alpha);
                    if (elems_per_lane == 4) {
                        o_reg[bt][2] = fmaf(p, vv2, o_reg[bt][2] * alpha);
                        o_reg[bt][3] = fmaf(p, vv3, o_reg[bt][3] * alpha);
                    }
                    m_w[bt] = m_new;
                }
            }
        }
    }

    extern __shared__ float smem[];
    float* sh_m = smem;
    float* sh_l = sh_m + BT * nwarps;
    float* sh_o = sh_l + BT * nwarps;

    #pragma unroll
    for (int bt = 0; bt < BT; ++bt) {
        if (bt < t_cnt) {
            if (lane == 0) {
                sh_m[bt * nwarps + wid] = m_w[bt];
                sh_l[bt * nwarps + wid] = l_w[bt];
            }
            float* dst_o = sh_o + (bt * nwarps + wid) * HD + d_base;
            dst_o[0] = o_reg[bt][0];
            dst_o[1] = o_reg[bt][1];
            if (elems_per_lane == 4) {
                dst_o[2] = o_reg[bt][2];
                dst_o[3] = o_reg[bt][3];
            }
        }
    }
    __syncthreads();

    const int d = threadIdx.x;
    if (d < HD) {
        #pragma unroll
        for (int bt = 0; bt < BT; ++bt) {
            if (bt < t_cnt) {
                float m_all = -FLT_MAX;
                for (int w = 0; w < nwarps; ++w) {
                    if (sh_l[bt * nwarps + w] > 0.0f) {
                        m_all = fmaxf(m_all, sh_m[bt * nwarps + w]);
                    }
                }
                float l_all = 0.0f;
                float o_all = 0.0f;
                for (int w = 0; w < nwarps; ++w) {
                    const float lw = sh_l[bt * nwarps + w];
                    if (lw > 0.0f) {
                        const float fac = expf(sh_m[bt * nwarps + w] - m_all);
                        l_all += lw * fac;
                        o_all += sh_o[(bt * nwarps + w) * HD + d] * fac;
                    }
                }
                const int t = t_base + bt;
                const size_t ml_idx = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits + (size_t)split_id;
                partial_o[ml_idx * (size_t)HD + (size_t)d] = o_all;
                if (d == 0) {
                    partial_m[ml_idx] = m_all;
                    partial_l[ml_idx] = l_all;
                }
            }
        }
    }
}

__global__ void mg_attn_gated_splitk_merge_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ out,
    int T,
    int Hq,
    int num_splits) {
    constexpr int HD = 128;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    if (h >= Hq || t >= T || d >= HD) return;

    const size_t base = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)num_splits;
    float m_all = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        if (partial_l[base + (size_t)s] > 0.0f) {
            m_all = fmaxf(m_all, partial_m[base + (size_t)s]);
        }
    }
    float l_all = 0.0f;
    float o_all = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[base + (size_t)s];
        if (ls > 0.0f) {
            const float fac = expf(partial_m[base + (size_t)s] - m_all);
            l_all += ls * fac;
            o_all += partial_o[(base + (size_t)s) * (size_t)HD + (size_t)d] * fac;
        }
    }
    const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    const size_t q_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)d;
    const float g = mg_bf2f(gate[q_off]);
    const float sig = 1.0f / (1.0f + expf(-g));
    out[q_off] = mg_f2bf(val * sig);
}

__global__ void mg_nvfp4_lm_head_softcap_t1_nr2_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int V,
    int K) {
    __shared__ uint4 sh_x[kMgTileK / 8];
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;

    const int n_blks_total = K >> 4;
    const size_t w_stride = (size_t)(K >> 1);
    const size_t sc_stride = (size_t)n_blks_total;
    const uint8_t* wr0 = (row0 < V) ? (w_fp4 + (size_t)row0 * w_stride) : nullptr;
    const uint8_t* sr0 = (row0 < V) ? (w_sc + (size_t)row0 * sc_stride) : nullptr;
    const uint8_t* wr1 = (row1 < V) ? (w_fp4 + (size_t)row1 * w_stride) : nullptr;
    const uint8_t* sr1 = (row1 < V) ? (w_sc + (size_t)row1 * sc_stride) : nullptr;

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kMgTileK) {
        const int tile_k = (k0 + kMgTileK <= K) ? kMgTileK : (K - k0);
        const int n_u4 = tile_k >> 3;
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x + k0);
        for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
            sh_x[i] = x_u4[i];
        }
        __syncthreads();

        const int tile_pairs = tile_k >> 5;
        const int p_base = k0 >> 5;
        if (wr0 && wr1) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
                const mg_u32x4_t w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
                const uint16_t s1p = mg_nt_load_u16(sr1 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
                sum1 += mg_dot16_e2m1_vec(xv0, xv1, w1[0], w1[1], mg_e4m3((uint8_t)(s1p & 0xFFu)));
                sum1 += mg_dot16_e2m1_vec(xv2, xv3, w1[2], w1[3], mg_e4m3((uint8_t)(s1p >> 8)));
            }
        } else if (wr0) {
            for (int tp = lane; tp < tile_pairs; tp += warpSize) {
                const int p = p_base + tp;
                const uint4 xv0 = sh_x[tp * 4];
                const uint4 xv1 = sh_x[tp * 4 + 1];
                const uint4 xv2 = sh_x[tp * 4 + 2];
                const uint4 xv3 = sh_x[tp * 4 + 3];
                const mg_u32x4_t w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
                const uint16_t s0p = mg_nt_load_u16(sr0 + (size_t)p * 2u);
                sum0 += mg_dot16_e2m1_vec(xv0, xv1, w0[0], w0[1], mg_e4m3((uint8_t)(s0p & 0xFFu)));
                sum0 += mg_dot16_e2m1_vec(xv2, xv3, w0[2], w0[3], mg_e4m3((uint8_t)(s0p >> 8)));
            }
        }
        if (k0 + kMgTileK < K) __syncthreads();
    }

    auto finish = [&](float s) {
        float val = s * global_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        return val;
    };

    if (wr0) {
        sum0 = mg_warp_sum(sum0);
        if (lane == 0) logits_out[row0] = finish(sum0);
    }
    if (wr1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) logits_out[row1] = finish(sum1);
    }
}

template <int BM>
__global__ void mg_nvfp4_lm_head_softcap_multi_m_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int V,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= V) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float val = mg_warp_sum(sums[m]) * global_scale;
        if (lane == 0) {
            if (softcap > 0.0f) {
                val = softcap * tanhf(val * (output_multiplier / softcap));
            } else if (output_multiplier != 1.0f) {
                val *= output_multiplier;
            }
            logits_out[(size_t)m * (size_t)V + (size_t)row] = val;
        }
    }
}

template <int MAX_M>
__global__ void mg_nvfp4_lm_head_softcap_multi_m_rt_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M,
    int V,
    int K) {
    const int warps_per_block = blockDim.x / warpSize;
    const int wid = threadIdx.x / warpSize;
    const int lane = threadIdx.x & (warpSize - 1);
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= V) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += warpSize) {
        const mg_u32x4_t w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        float wv[16];
        mg_unpack16_e2m1_scaled(w16[0], w16[1], mg_e4m3((uint8_t)(sp & 0xFFu)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
        mg_unpack16_e2m1_scaled(w16[2], w16[3], mg_e4m3((uint8_t)(sp >> 8)), wv);
        for (int m = 0; m < M; ++m) {
            const __hip_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
            sums[m] += mg_dot16_f32_bf16(*reinterpret_cast<const uint4*>(xm),
                                         *reinterpret_cast<const uint4*>(xm + 8), wv);
        }
    }

    for (int m = 0; m < M; ++m) {
        float val = mg_warp_sum(sums[m]) * global_scale;
        if (lane == 0) {
            if (softcap > 0.0f) {
                val = softcap * tanhf(val * (output_multiplier / softcap));
            } else if (output_multiplier != 1.0f) {
                val *= output_multiplier;
            }
            logits_out[(size_t)m * (size_t)V + (size_t)row] = val;
        }
    }
}

__global__ void mg_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ dst_bf16,
    int64_t total_u32) {
    const int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (idx >= total_u32) return;
    const uint32_t u = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(w_fp4) + idx);
    const uint8_t sb = __builtin_nontemporal_load(w_sc + (idx >> 1));
    const float s = mg_e4m3(sb) * global_scale;
    const uint32_t lo = u & 0x0F0F0F0Fu;
    const uint32_t hi = (u >> 4) & 0x0F0F0F0Fu;
    const float e0 = mg_e2m1(lo & 0xFu) * s;
    const float e1 = mg_e2m1(hi & 0xFu) * s;
    const float e2 = mg_e2m1((lo >> 8) & 0xFu) * s;
    const float e3 = mg_e2m1((hi >> 8) & 0xFu) * s;
    const float e4 = mg_e2m1((lo >> 16) & 0xFu) * s;
    const float e5 = mg_e2m1((hi >> 16) & 0xFu) * s;
    const float e6 = mg_e2m1((lo >> 24) & 0xFu) * s;
    const float e7 = mg_e2m1((hi >> 24) & 0xFu) * s;
    reinterpret_cast<uint4*>(dst_bf16)[idx] = make_uint4(
        mg_f32x2_to_bf16x2_u32(e0, e1),
        mg_f32x2_to_bf16x2_u32(e2, e3),
        mg_f32x2_to_bf16x2_u32(e4, e5),
        mg_f32x2_to_bf16x2_u32(e6, e7));
}

__global__ void mg_argmax_f32_kernel(
    const float* __restrict__ logits,
    int B,
    int V,
    int32_t* __restrict__ d_out_ids) {
    const int b = blockIdx.x;
    if (b >= B) return;
    const float* row = logits + (size_t)b * (size_t)V;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float sm_v[256];
    __shared__ int32_t sm_i[256];
    sm_v[threadIdx.x] = best_v;
    sm_i[threadIdx.x] = best_i;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            if (sm_v[threadIdx.x + s] > sm_v[threadIdx.x] ||
                (sm_v[threadIdx.x + s] == sm_v[threadIdx.x] && sm_i[threadIdx.x + s] < sm_i[threadIdx.x])) {
                sm_v[threadIdx.x] = sm_v[threadIdx.x + s];
                sm_i[threadIdx.x] = sm_i[threadIdx.x + s];
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) d_out_ids[b] = sm_i[0];
}

__global__ void mg_add_inplace_kernel(
    __hip_bfloat16* __restrict__ dst,
    const __hip_bfloat16* __restrict__ src,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = mg_f2bf(mg_bf2f(dst[i]) + mg_bf2f(src[i]));
    }
}

static bool mg_host_is_gfx11_wmma() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, dev);
        cached = (prop.warpSize == 32 && std::strncmp(prop.gcnArchName, "gfx11", 5) == 0) ? 1 : 0;
    }
    return cached != 0;
}

static int mg_device_warp_size() {
    static int ws = 0;
    if (ws == 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, dev);
        ws = prop.warpSize > 0 ? prop.warpSize : 64;
    }
    return ws;
}

static int mg_device_cu_count() {
    static int cus = 0;
    if (cus == 0) {
        int dev = 0;
        (void)hipGetDevice(&dev);
        hipDeviceProp_t prop{};
        (void)hipGetDeviceProperties(&prop, dev);
        cus = prop.multiProcessorCount > 0 ? prop.multiProcessorCount : 40;
    }
    return cus;
}

}

void launch_mg_embed_norm_nvfp4(
    const int32_t* d_tokens,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    float eps,
    hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        mg_embed_norm_nvfp4_kernel, dim3(T), dim3(256), 0, stream,
        d_tokens, w_fp4, w_sc, global_scale, out, T, D, vocab_size, eps);
}

void launch_mg_rmsnorm(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w,
    __hip_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    hipStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        mg_rmsnorm_kernel, dim3(rows), dim3(256), 0, stream,
        x, w, out, rows, D, eps, centered);
}

void launch_mg_centered_rmsnorm_residual_add(
    const __hip_bfloat16* sub_out,
    const __hip_bfloat16* w,
    __hip_bfloat16* residual,
    int rows,
    int D,
    float eps,
    hipStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        mg_centered_rmsnorm_residual_add_kernel, dim3(rows), dim3(256), 0, stream,
        sub_out, w, residual, rows, D, eps);
}

void launch_mg_post_norm_res_pre_norm(
    const __hip_bfloat16* sub_out,
    const __hip_bfloat16* post_w,
    __hip_bfloat16* residual,
    const __hip_bfloat16* next_w,
    __hip_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    hipStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    hipLaunchKernelGGL(
        mg_post_norm_res_pre_norm_kernel, dim3(rows), dim3(256), 0, stream,
        sub_out, post_w, residual, next_w, next_norm_out, rows, D, post_eps, next_eps, next_centered);
}

void launch_mg_nvfp4_gemv(
    const __hip_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* y,
    int M,
    int N,
    int K,
    hipStream_t stream,
    float* splitk_scratch,
    size_t splitk_scratch_floats) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int ws = mg_device_warp_size();
    const int warps_per_block = 4;
    if (M == 1) {
        const int rows_per_block = warps_per_block * 2;
        const int blocks_n = (N + rows_per_block - 1) / rows_per_block;
        const int sk = muse_glimmer_rocm_choose_split_k(N, K, rows_per_block, mg_device_cu_count());
        if (sk > 1 && splitk_scratch && splitk_scratch_floats >= (size_t)sk * (size_t)N) {
            hipLaunchKernelGGL(
                mg_nvfp4_gemv_t1_splitk_kernel, dim3(blocks_n, sk),
                dim3(warps_per_block * ws), 0, stream,
                x, w_fp4, w_sc, splitk_scratch, N, K);
            hipLaunchKernelGGL(
                mg_splitk_reduce_bf16_kernel, dim3((N + 255) / 256), dim3(256), 0, stream,
                splitk_scratch, global_scale, y, N, sk);
            return;
        }
        hipLaunchKernelGGL(
            mg_nvfp4_gemv_t1_nr2_kernel, dim3(blocks_n),
            dim3(warps_per_block * ws), 0, stream,
            x, w_fp4, w_sc, global_scale, y, N, K);
        return;
    }
    const dim3 grid((N + warps_per_block - 1) / warps_per_block);
    const dim3 block(warps_per_block * ws);
    switch (M) {
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<2>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 3: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<3>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 4: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<4>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 5: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<5>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 6: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<6>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 7: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<7>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_kernel<8>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, N, K); return;
        default: break;
    }
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_multi_m_rt_kernel<16>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, y, M, N, K);
        return;
    }
    for (int off = 0; off < M; off += 16) {
        const int bm = (off + 16 <= M) ? 16 : (M - off);
        launch_mg_nvfp4_gemv(x + (size_t)off * (size_t)K, w_fp4, w_sc, global_scale,
                             y + (size_t)off * (size_t)N, bm, N, K, stream);
    }
}

void launch_mg_nvfp4_gemv_qkvg(
    const __hip_bfloat16* x,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Nq, __hip_bfloat16* yq,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int Nk, __hip_bfloat16* yk,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Nv, __hip_bfloat16* yv,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Ng, __hip_bfloat16* yg,
    int M,
    int K,
    hipStream_t stream) {
    const int total_N = Nq + Nk + Nv + Ng;
    if (M <= 0 || total_N <= 0 || K <= 0) return;
    const int ws = mg_device_warp_size();
    const int warps_per_block = 4;
    if (M == 1) {
        const int rows_per_block = warps_per_block * 2;
        hipLaunchKernelGGL(
            mg_nvfp4_gemv_qkvg_t1_nr2_kernel, dim3((total_N + rows_per_block - 1) / rows_per_block),
            dim3(warps_per_block * ws), 0, stream,
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg, K);
        return;
    }
    const dim3 grid((total_N + warps_per_block - 1) / warps_per_block);
    const dim3 block(warps_per_block * ws);
    switch (M) {
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<2>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 3: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<3>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 4: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<4>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 5: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<5>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 6: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<6>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 7: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<7>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_kernel<8>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, K); return;
        default: break;
    }
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gemv_qkvg_multi_m_rt_kernel<16>), grid, block, 0, stream, x, wq_fp4, wq_sc, gsq, Nq, yq, wk_fp4, wk_sc, gsk, Nk, yk, wv_fp4, wv_sc, gsv, Nv, yv, wg_fp4, wg_sc, gsg, Ng, yg, M, K);
        return;
    }
    for (int off = 0; off < M; off += 16) {
        const int bm = (off + 16 <= M) ? 16 : (M - off);
        launch_mg_nvfp4_gemv_qkvg(
            x + (size_t)off * (size_t)K,
            wq_fp4, wq_sc, gsq, Nq, yq ? (yq + (size_t)off * (size_t)Nq) : nullptr,
            wk_fp4, wk_sc, gsk, Nk, yk ? (yk + (size_t)off * (size_t)Nk) : nullptr,
            wv_fp4, wv_sc, gsv, Nv, yv ? (yv + (size_t)off * (size_t)Nv) : nullptr,
            wg_fp4, wg_sc, gsg, Ng, yg ? (yg + (size_t)off * (size_t)Ng) : nullptr,
            bm, K, stream);
    }
}

void launch_mg_nvfp4_gate_up_swiglu(
    const __hip_bfloat16* x,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    __hip_bfloat16* out,
    int M,
    int inter,
    int K,
    hipStream_t stream) {
    if (M <= 0 || inter <= 0 || K <= 0) return;
    const int ws = mg_device_warp_size();
    const int warps_per_block = 4;
    if (M == 1) {
        hipLaunchKernelGGL(
            mg_nvfp4_gate_up_swiglu_t1_lds_kernel, dim3((inter + warps_per_block - 1) / warps_per_block),
            dim3(warps_per_block * ws), 0, stream,
            x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K);
        return;
    }
    const dim3 grid((inter + warps_per_block - 1) / warps_per_block);
    const dim3 block(warps_per_block * ws);
    switch (M) {
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<2>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 3: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<3>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 4: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<4>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 5: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<5>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 6: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<6>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 7: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<7>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_kernel<8>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K); return;
        default: break;
    }
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_gate_up_swiglu_multi_m_rt_kernel<16>), grid, block, 0, stream, x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
        return;
    }
    for (int off = 0; off < M; off += 16) {
        const int bm = (off + 16 <= M) ? 16 : (M - off);
        launch_mg_nvfp4_gate_up_swiglu(
            x + (size_t)off * (size_t)K,
            wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu,
            out + (size_t)off * (size_t)inter, bm, inter, K, stream);
    }
}

void launch_mg_swiglu(
    const __hip_bfloat16* gate,
    const __hip_bfloat16* up,
    __hip_bfloat16* out,
    int n,
    hipStream_t stream) {
    if (n <= 0) return;
    if ((n & 7) == 0) {
        const int n8 = n >> 3;
        hipLaunchKernelGGL(
            mg_swiglu_vec8_kernel, dim3((n8 + 255) / 256), dim3(256), 0, stream,
            gate, up, out, n8);
        return;
    }
    hipLaunchKernelGGL(
        mg_swiglu_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
        gate, up, out, n);
}

void launch_mg_qk_norm_rope_kv_write(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* k_cache,
    __hip_bfloat16* v_cache,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    hipStream_t stream) {
    if (T <= 0) return;
    dim3 grid(Hq + Hkv, T);
    const int threads = 128;
    const size_t shmem = (size_t)HD * sizeof(float);
    hipLaunchKernelGGL(
        mg_qk_norm_rope_kv_write_kernel, grid, dim3(threads), shmem, stream,
        q, k_in, v_in, k_cache, v_cache, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor);
}

void launch_mg_qk_norm_rope_kv_write_batch(
    __hip_bfloat16* q,
    const __hip_bfloat16* k_in,
    const __hip_bfloat16* v_in,
    __hip_bfloat16* const* d_k_caches,
    __hip_bfloat16* const* d_v_caches,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    hipStream_t stream) {
    if (B <= 0) return;
    dim3 grid(Hq + Hkv, B);
    const int threads = 128;
    const size_t shmem = (size_t)HD * sizeof(float);
    hipLaunchKernelGGL(
        mg_qk_norm_rope_kv_write_batch_kernel, grid, dim3(threads), shmem, stream,
        q, k_in, v_in, d_k_caches, d_v_caches, d_positions,
        B, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor);
}

void launch_mg_attn_gated(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache,
    const __hip_bfloat16* v_cache,
    __hip_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    hipStream_t stream,
    const MuseGlimmerAttnSplitkScratch* splitk) {
    if (T <= 0) return;
    const int ws = mg_device_warp_size();
    if (T >= 16 && HD == 128 && !d_start_pos && (!splitk || T > kMgAttnSplitkMaxT)) {
        if (mg_host_is_gfx11_wmma()) {
            dim3 grid(Hq, (T + 63) / 64);
            hipLaunchKernelGGL(
                mg_attn_gated_prefill_wmma_gfx11_kernel, grid, dim3(128), 0, stream,
                q, gate, k_cache, v_cache, out, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window);
            return;
        }
        const int nwarps = (ws == 32) ? 8 : 4;
        dim3 grid(Hq, (T + nwarps - 1) / nwarps);
        hipLaunchKernelGGL(
            mg_attn_gated_prefill_tiled_kernel, grid, dim3(nwarps * ws), 0, stream,
            q, gate, k_cache, v_cache, out, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window);
        return;
    }
    const bool has_scratch = (splitk != nullptr && splitk->m != nullptr && splitk->l != nullptr && splitk->o != nullptr &&
                              splitk->max_T >= T && splitk->max_Hq >= Hq && splitk->max_splits >= 16);
    const int num_splits = (HD == 128)
        ? muse_glimmer_rocm_attn_num_splits(T, start_pos_fallback, sliding_window, d_start_pos != nullptr, has_scratch)
        : 1;
    if (num_splits > 1 && splitk->max_splits >= num_splits) {
        const int nwarps = (ws == 32) ? 4 : 2;
        const int threads = nwarps * ws;
        if (T == 1) {
            const size_t shmem = ((size_t)nwarps * 2u + (size_t)nwarps * 128u) * sizeof(float);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_splitk_part_kernel<1>),
                dim3(Hq, num_splits, 1), dim3(threads), shmem, stream,
                q, k_cache, v_cache, splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window, num_splits);
        } else {
            const size_t shmem = (4u * (size_t)nwarps * 2u + 4u * (size_t)nwarps * 128u) * sizeof(float);
            hipLaunchKernelGGL(
                HIP_KERNEL_NAME(mg_attn_gated_splitk_part_kernel<4>),
                dim3(Hq, num_splits, (T + 3) / 4), dim3(threads), shmem, stream,
                q, k_cache, v_cache, splitk->m, splitk->l, splitk->o,
                d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window, num_splits);
        }
        hipLaunchKernelGGL(
            mg_attn_gated_splitk_merge_kernel,
            dim3(Hq, T), dim3(128), 0, stream,
            splitk->m, splitk->l, splitk->o, gate, out, T, Hq, num_splits);
        return;
    }
    const int nwarps = (ws == 32) ? 4 : 2;
    const int threads = nwarps * ws;
    const size_t shmem = ((size_t)HD + (size_t)nwarps * 2u + (size_t)nwarps * (size_t)HD) * sizeof(float);
    dim3 grid(Hq, T);
    hipLaunchKernelGGL(
        mg_attn_gated_kernel, grid, dim3(threads), shmem, stream,
        q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, sliding_window);
}

void launch_mg_attn_gated_batch(
    const __hip_bfloat16* q,
    const __hip_bfloat16* gate,
    __hip_bfloat16* const* d_k_caches,
    __hip_bfloat16* const* d_v_caches,
    __hip_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    hipStream_t stream) {
    if (B <= 0) return;
    const int ws = mg_device_warp_size();
    const int nwarps = (ws == 32) ? 4 : 2;
    const int threads = nwarps * ws;
    const size_t shmem = ((size_t)HD + (size_t)nwarps * 2u + (size_t)nwarps * (size_t)HD) * sizeof(float);
    dim3 grid(Hq, B);
    hipLaunchKernelGGL(
        mg_attn_gated_batch_kernel, grid, dim3(threads), shmem, stream,
        q, gate, d_k_caches, d_v_caches, out, d_positions,
        B, Hq, Hkv, HD, kv_cap, sliding_window);
}

void launch_mg_nvfp4_lm_head_softcap(
    const __hip_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    hipStream_t stream) {
    if (M <= 0 || V <= 0 || K <= 0) return;
    const int ws = mg_device_warp_size();
    const int warps_per_block = 4;
    if (M == 1) {
        const int rows_per_block = warps_per_block * 2;
        hipLaunchKernelGGL(
            mg_nvfp4_lm_head_softcap_t1_nr2_kernel, dim3((V + rows_per_block - 1) / rows_per_block),
            dim3(warps_per_block * ws), 0, stream,
            x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K);
        return;
    }
    const dim3 grid((V + warps_per_block - 1) / warps_per_block);
    const dim3 block(warps_per_block * ws);
    switch (M) {
        case 2: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<2>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 3: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<3>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 4: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<4>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 5: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<5>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 6: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<6>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 7: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<7>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        case 8: hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_kernel<8>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K); return;
        default: break;
    }
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(mg_nvfp4_lm_head_softcap_multi_m_rt_kernel<16>), grid, block, 0, stream, x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        return;
    }
    for (int off = 0; off < M; off += 16) {
        const int bm = (off + 16 <= M) ? 16 : (M - off);
        launch_mg_nvfp4_lm_head_softcap(
            x + (size_t)off * (size_t)K, w_fp4, w_sc, global_scale, output_multiplier, softcap,
            logits_out + (size_t)off * (size_t)V, bm, V, K, stream);
    }
}

void launch_mg_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __hip_bfloat16* dst_bf16,
    int N,
    int K,
    hipStream_t stream) {
    if (!w_fp4 || !w_sc || !dst_bf16 || N <= 0 || K <= 0 || (K & 31) != 0) return;
    const int64_t total_u32 = (int64_t)N * (int64_t)(K >> 3);
    const int threads = 256;
    const int blocks = (int)((total_u32 + threads - 1) / threads);
    hipLaunchKernelGGL(
        mg_dequant_nvfp4_to_bf16_kernel, dim3(blocks), dim3(threads), 0, stream,
        w_fp4, w_sc, global_scale, dst_bf16, total_u32);
}

void launch_mg_argmax_f32(
    const float* logits,
    int B,
    int V,
    int32_t* d_out_ids,
    hipStream_t stream) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(
        mg_argmax_f32_kernel, dim3(B), dim3(256), 0, stream,
        logits, B, V, d_out_ids);
}

void launch_mg_add_inplace(
    __hip_bfloat16* dst,
    const __hip_bfloat16* src,
    int n,
    hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(
        mg_add_inplace_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
        dst, src, n);
}

}
