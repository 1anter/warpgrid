#include "models/muse_glimmer/cuda/kernels.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace ink {

namespace {

__device__ __forceinline__ float mg_bf2f(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

__device__ __forceinline__ __nv_bfloat16 mg_f2bf(float v) {
    return __float2bfloat16(v);
}

__device__ __forceinline__ float2 mg_bf16x2_u32_to_f32x2(uint32_t pair) {
    const uint32_t lo = (pair & 0xFFFFu) << 16;
    const uint32_t hi = pair & 0xFFFF0000u;
    return make_float2(__uint_as_float(lo), __uint_as_float(hi));
}

__device__ __forceinline__ uint32_t mg_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    uint32_t u;
    __builtin_memcpy(&u, &p, 4);
    return u;
}

__device__ __forceinline__ uint4 mg_nt_load_u4(const uint8_t* ptr) {
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

__device__ __forceinline__ uint2 mg_nt_load_u2(const uint8_t* ptr) {
    return __ldcs(reinterpret_cast<const uint2*>(ptr));
}

__device__ __forceinline__ uint16_t mg_nt_load_u16(const uint8_t* ptr) {
    return __ldcs(reinterpret_cast<const uint16_t*>(ptr));
}

__device__ __forceinline__ uint8_t mg_nt_load_u8(const uint8_t* ptr) {
    return __ldcs(ptr);
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
__device__ __forceinline__ float mg_e2m1(uint32_t nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}
#endif

__device__ __forceinline__ __half2 mg_e2m1x2_to_h2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte_val, __NV_E2M1);
    return *reinterpret_cast<const __half2*>(&hr);
#else
    return __floats2half2_rn(mg_e2m1(byte_val & 0xFu), mg_e2m1((byte_val >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float2 mg_e2m1x2_to_f32x2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    return __half22float2(mg_e2m1x2_to_h2(byte_val));
#else
    return make_float2(mg_e2m1(byte_val & 0xFu), mg_e2m1((byte_val >> 4) & 0xFu));
#endif
}

__device__ __forceinline__ float mg_e4m3(uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3);
    return __half2float(*reinterpret_cast<const __half*>(&hr));
#else
    const uint32_t mag = code & 0x7Fu;
    if (mag == 0x7Fu) return 0.0f;
    const uint32_t sign = (uint32_t)(code & 0x80u) << 24;
    if (mag < 8u) {
        const float v = (float)mag * 0x1p-9f;
        return (code & 0x80u) ? -v : v;
    }
    const uint32_t bits = sign | ((mag << 20) + (120u << 23));
    return __uint_as_float(bits);
#endif
}

__device__ __forceinline__ float2 mg_e4m3x2_to_f32x2(uint16_t s2) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)s2, __NV_E4M3);
    return __half22float2(*reinterpret_cast<const __half2*>(&hr));
#else
    return make_float2(mg_e4m3((uint8_t)(s2 & 0xFFu)), mg_e4m3((uint8_t)(s2 >> 8)));
#endif
}

__device__ __forceinline__ __half2 mg_e4m3_to_h2(uint8_t code) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)code, __NV_E4M3);
    return __half2half2(*reinterpret_cast<const __half*>(&hr));
#else
    return __float2half2_rn(mg_e4m3(code));
#endif
}

__device__ __forceinline__ __half2 mg_bf16x2_u32_to_h2(uint32_t pair, float scale) {
    const float2 f = mg_bf16x2_u32_to_f32x2(pair);
    return __floats2half2_rn(f.x * scale, f.y * scale);
}

__device__ __forceinline__ float mg_dot16_nvfp4_h2(
    uint32_t w0, uint32_t w1, float sc, const __half2* hx) {
    __half2 a0 = __hmul2(mg_e2m1x2_to_h2(w0 & 0xFFu), hx[0]);
    __half2 a1 = __hmul2(mg_e2m1x2_to_h2((w0 >> 8) & 0xFFu), hx[1]);
    a0 = __hfma2(mg_e2m1x2_to_h2((w0 >> 16) & 0xFFu), hx[2], a0);
    a1 = __hfma2(mg_e2m1x2_to_h2((w0 >> 24) & 0xFFu), hx[3], a1);
    a0 = __hfma2(mg_e2m1x2_to_h2(w1 & 0xFFu), hx[4], a0);
    a1 = __hfma2(mg_e2m1x2_to_h2((w1 >> 8) & 0xFFu), hx[5], a1);
    a0 = __hfma2(mg_e2m1x2_to_h2((w1 >> 16) & 0xFFu), hx[6], a0);
    a1 = __hfma2(mg_e2m1x2_to_h2((w1 >> 24) & 0xFFu), hx[7], a1);
    const float2 s0 = __half22float2(a0);
    const float2 s1 = __half22float2(a1);
    return ((s0.x + s0.y) + (s1.x + s1.y)) * sc;
}

__device__ __forceinline__ float mg_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float mg_block_sum(float v, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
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
    const float2 p0 = mg_e2m1x2_to_f32x2(w0 & 0xFFu);
    const float2 p1 = mg_e2m1x2_to_f32x2((w0 >> 8) & 0xFFu);
    const float2 p2 = mg_e2m1x2_to_f32x2((w0 >> 16) & 0xFFu);
    const float2 p3 = mg_e2m1x2_to_f32x2((w0 >> 24) & 0xFFu);
    const float2 p4 = mg_e2m1x2_to_f32x2(w1 & 0xFFu);
    const float2 p5 = mg_e2m1x2_to_f32x2((w1 >> 8) & 0xFFu);
    const float2 p6 = mg_e2m1x2_to_f32x2((w1 >> 16) & 0xFFu);
    const float2 p7 = mg_e2m1x2_to_f32x2((w1 >> 24) & 0xFFu);
    out[0] = p0.x * sc; out[1] = p0.y * sc;
    out[2] = p1.x * sc; out[3] = p1.y * sc;
    out[4] = p2.x * sc; out[5] = p2.y * sc;
    out[6] = p3.x * sc; out[7] = p3.y * sc;
    out[8] = p4.x * sc; out[9] = p4.y * sc;
    out[10] = p5.x * sc; out[11] = p5.y * sc;
    out[12] = p6.x * sc; out[13] = p6.y * sc;
    out[14] = p7.x * sc; out[15] = p7.y * sc;
}

__device__ __forceinline__ void mg_unpack16_e2m1_bf16x2(uint32_t w0, uint32_t w1, __nv_bfloat162* wb) {
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 f0 = mg_e2m1x2_to_f32x2((w0 >> (p * 8)) & 0xFFu);
        wb[p] = __floats2bfloat162_rn(f0.x, f0.y);
        const float2 f1 = mg_e2m1x2_to_f32x2((w1 >> (p * 8)) & 0xFFu);
        wb[4 + p] = __floats2bfloat162_rn(f1.x, f1.y);
    }
}

__device__ __forceinline__ float mg_dot16_bf16x2(uint4 xv0, uint4 xv1, const __nv_bfloat162* wb, float sc) {
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    __nv_bfloat162 s0 = __hmul2(wb[0], p0[0]);
    __nv_bfloat162 s1 = __hmul2(wb[1], p0[1]);
    s0 = __hfma2(wb[2], p0[2], s0);
    s1 = __hfma2(wb[3], p0[3], s1);
    s0 = __hfma2(wb[4], p1[0], s0);
    s1 = __hfma2(wb[5], p1[1], s1);
    s0 = __hfma2(wb[6], p1[2], s0);
    s1 = __hfma2(wb[7], p1[3], s1);
    const float2 f0 = __bfloat1622float2(__hadd2(s0, s1));
    return (f0.x + f0.y) * sc;
}

__global__ void mg_embed_norm_nvfp4_kernel(
    const int32_t* __restrict__ d_tokens,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ out,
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
    __nv_bfloat16* out_row = out + (size_t)t * (size_t)D;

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
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int D,
    float eps,
    bool centered) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* xr = x + (size_t)r * (size_t)D;
    __nv_bfloat16* orow = out + (size_t)r * (size_t)D;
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
            ov.x = mg_pack_bf16x2(x0.x * inv_rms * (bias + w0.x), x0.y * inv_rms * (bias + w0.y));
            ov.y = mg_pack_bf16x2(x1.x * inv_rms * (bias + w1.x), x1.y * inv_rms * (bias + w1.y));
            ov.z = mg_pack_bf16x2(x2.x * inv_rms * (bias + w2.x), x2.y * inv_rms * (bias + w2.y));
            ov.w = mg_pack_bf16x2(x3.x * inv_rms * (bias + w3.x), x3.y * inv_rms * (bias + w3.y));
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
            ov.x = mg_pack_bf16x2(x0.x * inv_rms, x0.y * inv_rms);
            ov.y = mg_pack_bf16x2(x1.x * inv_rms, x1.y * inv_rms);
            ov.z = mg_pack_bf16x2(x2.x * inv_rms, x2.y * inv_rms);
            ov.w = mg_pack_bf16x2(x3.x * inv_rms, x3.y * inv_rms);
            ou4[i] = ov;
        }
    }
}

__global__ void mg_centered_rmsnorm_residual_add_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ residual,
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

    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i], wv = wu4[i], rv = ru4[i];
        const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(wv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
        const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(wv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
        const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(wv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
        const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(wv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
        uint4 ov;
        ov.x = mg_pack_bf16x2(r0.x + s0.x * inv_rms * (1.0f + w0.x), r0.y + s0.y * inv_rms * (1.0f + w0.y));
        ov.y = mg_pack_bf16x2(r1.x + s1.x * inv_rms * (1.0f + w1.x), r1.y + s1.y * inv_rms * (1.0f + w1.y));
        ov.z = mg_pack_bf16x2(r2.x + s2.x * inv_rms * (1.0f + w2.x), r2.y + s2.y * inv_rms * (1.0f + w2.y));
        ov.w = mg_pack_bf16x2(r3.x + s3.x * inv_rms * (1.0f + w3.x), r3.y + s3.y * inv_rms * (1.0f + w3.y));
        ru4[i] = ov;
    }
}

__global__ void mg_post_norm_res_pre_norm_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ post_w,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_w,
    __nv_bfloat16* __restrict__ next_norm_out,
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
    uint4* ru4 = reinterpret_cast<uint4*>(residual + (size_t)r * (size_t)D);
    const uint4* nwu4 = reinterpret_cast<const uint4*>(next_w);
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

    float ss2 = 0.0f;
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 sv = su4[i], pwv = pwu4[i], rv = ru4[i];
        const float2 s0 = mg_bf16x2_u32_to_f32x2(sv.x), w0 = mg_bf16x2_u32_to_f32x2(pwv.x), r0 = mg_bf16x2_u32_to_f32x2(rv.x);
        const float2 s1 = mg_bf16x2_u32_to_f32x2(sv.y), w1 = mg_bf16x2_u32_to_f32x2(pwv.y), r1 = mg_bf16x2_u32_to_f32x2(rv.y);
        const float2 s2 = mg_bf16x2_u32_to_f32x2(sv.z), w2 = mg_bf16x2_u32_to_f32x2(pwv.z), r2 = mg_bf16x2_u32_to_f32x2(rv.z);
        const float2 s3 = mg_bf16x2_u32_to_f32x2(sv.w), w3 = mg_bf16x2_u32_to_f32x2(pwv.w), r3 = mg_bf16x2_u32_to_f32x2(rv.w);
        uint4 uv;
        uv.x = mg_pack_bf16x2(r0.x + s0.x * inv_rms1 * (1.0f + w0.x), r0.y + s0.y * inv_rms1 * (1.0f + w0.y));
        uv.y = mg_pack_bf16x2(r1.x + s1.x * inv_rms1 * (1.0f + w1.x), r1.y + s1.y * inv_rms1 * (1.0f + w1.y));
        uv.z = mg_pack_bf16x2(r2.x + s2.x * inv_rms1 * (1.0f + w2.x), r2.y + s2.y * inv_rms1 * (1.0f + w2.y));
        uv.w = mg_pack_bf16x2(r3.x + s3.x * inv_rms1 * (1.0f + w3.x), r3.y + s3.y * inv_rms1 * (1.0f + w3.y));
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
        ov.x = mg_pack_bf16x2(x0.x * inv_rms2 * (bias + w0.x), x0.y * inv_rms2 * (bias + w0.y));
        ov.y = mg_pack_bf16x2(x1.x * inv_rms2 * (bias + w1.x), x1.y * inv_rms2 * (bias + w1.y));
        ov.z = mg_pack_bf16x2(x2.x * inv_rms2 * (bias + w2.x), x2.y * inv_rms2 * (bias + w2.y));
        ov.w = mg_pack_bf16x2(x3.x * inv_rms2 * (bias + w3.x), x3.y * inv_rms2 * (bias + w3.y));
        nu4[i] = ov;
    }
}

__global__ void mg_nvfp4_gemv_t1_smem_nr4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    extern __shared__ __half2 sh_x[];
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    const int n_u4 = K >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = __ldg(xu4 + i);
        sh_x[i * 4 + 0] = mg_bf16x2_u32_to_h2(xv.x, kXScale);
        sh_x[i * 4 + 1] = mg_bf16x2_u32_to_h2(xv.y, kXScale);
        sh_x[i * 4 + 2] = mg_bf16x2_u32_to_h2(xv.z, kXScale);
        sh_x[i * 4 + 3] = mg_bf16x2_u32_to_h2(xv.w, kXScale);
    }
    __syncthreads();

    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * warps_per_block + wid) * 4;
    if (row0 >= N) return;

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    const size_t fp4_stride = (size_t)(K >> 1);
    const uint8_t* wr[4];
    const uint8_t* sr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = w_fp4 + (size_t)rr * fp4_stride;
        sr[r] = w_sc + (size_t)rr * (size_t)n_blks;
    }

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wv = mg_nt_load_u4(wr[r] + (size_t)p * 16u);
            const float2 sc2 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr[r] + (size_t)p * 2u));
            sums[r] += mg_dot16_nvfp4_h2(wv.x, wv.y, sc2.x, hx0);
            sums[r] += mg_dot16_nvfp4_h2(wv.z, wv.w, sc2.y, hx1);
        }
    }

    const float out_scale = global_scale * kInvXScale;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = mg_warp_sum(sums[r]);
        if (lane == 0 && row0 + r < N) {
            y[row0 + r] = mg_f2bf(s * out_scale);
        }
    }
}

__global__ void mg_nvfp4_gemv_t1_nr2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ y,
    int N,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    const int row1 = row0 + 1;
    if (row0 >= N) return;
    const bool has1 = (row1 < N);

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    const uint8_t* wr0 = w_fp4 + (size_t)row0 * (size_t)(K >> 1);
    const uint8_t* sr0 = w_sc + (size_t)row0 * (size_t)n_blks;
    const uint8_t* wr1 = has1 ? (w_fp4 + (size_t)row1 * (size_t)(K >> 1)) : nullptr;
    const uint8_t* sr1 = has1 ? (w_sc + (size_t)row1 * (size_t)n_blks) : nullptr;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);

    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 xv0 = __ldg(xu4 + p * 4);
        const uint4 xv1 = __ldg(xu4 + p * 4 + 1);
        const uint4 xv2 = __ldg(xu4 + p * 4 + 2);
        const uint4 xv3 = __ldg(xu4 + p * 4 + 3);
        __half2 hx[16];
        hx[0] = mg_bf16x2_u32_to_h2(xv0.x, kXScale); hx[1] = mg_bf16x2_u32_to_h2(xv0.y, kXScale);
        hx[2] = mg_bf16x2_u32_to_h2(xv0.z, kXScale); hx[3] = mg_bf16x2_u32_to_h2(xv0.w, kXScale);
        hx[4] = mg_bf16x2_u32_to_h2(xv1.x, kXScale); hx[5] = mg_bf16x2_u32_to_h2(xv1.y, kXScale);
        hx[6] = mg_bf16x2_u32_to_h2(xv1.z, kXScale); hx[7] = mg_bf16x2_u32_to_h2(xv1.w, kXScale);
        hx[8] = mg_bf16x2_u32_to_h2(xv2.x, kXScale); hx[9] = mg_bf16x2_u32_to_h2(xv2.y, kXScale);
        hx[10] = mg_bf16x2_u32_to_h2(xv2.z, kXScale); hx[11] = mg_bf16x2_u32_to_h2(xv2.w, kXScale);
        hx[12] = mg_bf16x2_u32_to_h2(xv3.x, kXScale); hx[13] = mg_bf16x2_u32_to_h2(xv3.y, kXScale);
        hx[14] = mg_bf16x2_u32_to_h2(xv3.z, kXScale); hx[15] = mg_bf16x2_u32_to_h2(xv3.w, kXScale);
        const uint4 w0 = mg_nt_load_u4(wr0 + (size_t)p * 16u);
        const float2 sc0 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr0 + (size_t)p * 2u));
        sum0 += mg_dot16_nvfp4_h2(w0.x, w0.y, sc0.x, hx);
        sum0 += mg_dot16_nvfp4_h2(w0.z, w0.w, sc0.y, hx + 8);
        if (has1) {
            const uint4 w1 = mg_nt_load_u4(wr1 + (size_t)p * 16u);
            const float2 sc1 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr1 + (size_t)p * 2u));
            sum1 += mg_dot16_nvfp4_h2(w1.x, w1.y, sc1.x, hx);
            sum1 += mg_dot16_nvfp4_h2(w1.z, w1.w, sc1.y, hx + 8);
        }
    }
    if ((n_blks & 1) && lane == 0) {
        const int b = n_blks - 1;
        const uint4 xv0 = __ldg(xu4 + b * 2);
        const uint4 xv1 = __ldg(xu4 + b * 2 + 1);
        __half2 hx[8];
        hx[0] = mg_bf16x2_u32_to_h2(xv0.x, kXScale); hx[1] = mg_bf16x2_u32_to_h2(xv0.y, kXScale);
        hx[2] = mg_bf16x2_u32_to_h2(xv0.z, kXScale); hx[3] = mg_bf16x2_u32_to_h2(xv0.w, kXScale);
        hx[4] = mg_bf16x2_u32_to_h2(xv1.x, kXScale); hx[5] = mg_bf16x2_u32_to_h2(xv1.y, kXScale);
        hx[6] = mg_bf16x2_u32_to_h2(xv1.z, kXScale); hx[7] = mg_bf16x2_u32_to_h2(xv1.w, kXScale);
        const uint2 w0 = mg_nt_load_u2(wr0 + (size_t)b * 8u);
        sum0 += mg_dot16_nvfp4_h2(w0.x, w0.y, mg_e4m3(mg_nt_load_u8(sr0 + b)), hx);
        if (has1) {
            const uint2 w1 = mg_nt_load_u2(wr1 + (size_t)b * 8u);
            sum1 += mg_dot16_nvfp4_h2(w1.x, w1.y, mg_e4m3(mg_nt_load_u8(sr1 + b)), hx);
        }
    }

    const float out_scale = global_scale * kInvXScale;
    sum0 = mg_warp_sum(sum0);
    if (lane == 0) y[row0] = mg_f2bf(sum0 * out_scale);
    if (has1) {
        sum1 = mg_warp_sum(sum1);
        if (lane == 0) y[row1] = mg_f2bf(sum1 * out_scale);
    }
}

template <int BM>
__global__ void mg_nvfp4_gemv_multi_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ y,
    int M_actual,
    int N,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= N) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        const float sc0 = mg_e4m3((uint8_t)(sp & 0xFFu));
        const float sc1 = mg_e4m3((uint8_t)(sp >> 8));
        __nv_bfloat162 wb[8];
        mg_unpack16_e2m1_bf16x2(w16.x, w16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc0);
            }
        }
        mg_unpack16_e2m1_bf16x2(w16.z, w16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc1);
            }
        }
    }
    if ((n_blks & 1) && lane == 0) {
        const int b = n_blks - 1;
        const uint2 w8 = mg_nt_load_u2(wr + (size_t)b * 8u);
        const float sc = mg_e4m3(mg_nt_load_u8(sr + b));
        __nv_bfloat162 wb[8];
        mg_unpack16_e2m1_bf16x2(w8.x, w8.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)b * 16u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M_actual) {
            const float s = mg_warp_sum(sums[m]);
            if (lane == 0) {
                y[(size_t)m * (size_t)N + (size_t)row] = mg_f2bf(s * global_scale);
            }
        }
    }
}

__global__ void mg_nvfp4_gemv_qkvg_t1_nr2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __nv_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __nv_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __nv_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __nv_bfloat16* __restrict__ yg,
    int K) {
    extern __shared__ __half2 sh_x[];
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    const int n_u4 = K >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = __ldg(xu4 + i);
        sh_x[i * 4 + 0] = mg_bf16x2_u32_to_h2(xv.x, kXScale);
        sh_x[i * 4 + 1] = mg_bf16x2_u32_to_h2(xv.y, kXScale);
        sh_x[i * 4 + 2] = mg_bf16x2_u32_to_h2(xv.z, kXScale);
        sh_x[i * 4 + 3] = mg_bf16x2_u32_to_h2(xv.w, kXScale);
    }
    __syncthreads();

    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int total_N = Nq + Nk + Nv + Ng;
    const int g0 = (blockIdx.x * warps_per_block + wid) * 4;
    if (g0 >= total_N) return;

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    auto resolve = [&](int g_row, const uint8_t*& wr, const uint8_t*& sr, float& gs, __nv_bfloat16*& y_out) {
        if (g_row >= total_N) g_row = total_N - 1;
        int l_row;
        const uint8_t* wf;
        const uint8_t* ws;
        if (g_row < Nq) {
            wf = wq_fp4; ws = wq_sc; gs = gsq; y_out = yq + g_row; l_row = g_row;
        } else if (g_row < Nq + Nk) {
            l_row = g_row - Nq;
            wf = wk_fp4; ws = wk_sc; gs = gsk; y_out = yk + l_row;
        } else if (g_row < Nq + Nk + Nv) {
            l_row = g_row - Nq - Nk;
            wf = wv_fp4; ws = wv_sc; gs = gsv; y_out = yv + l_row;
        } else {
            l_row = g_row - Nq - Nk - Nv;
            wf = wg_fp4; ws = wg_sc; gs = gsg; y_out = yg + l_row;
        }
        wr = wf + (size_t)l_row * (size_t)(K >> 1);
        sr = ws + (size_t)l_row * (size_t)n_blks;
    };

    const uint8_t* wr[4];
    const uint8_t* sr[4];
    float gs[4];
    __nv_bfloat16* y_out[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        resolve(g0 + r, wr[r], sr[r], gs[r], y_out[r]);
    }

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wv = mg_nt_load_u4(wr[r] + (size_t)p * 16u);
            const float2 sc2 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr[r] + (size_t)p * 2u));
            sums[r] += mg_dot16_nvfp4_h2(wv.x, wv.y, sc2.x, hx0);
            sums[r] += mg_dot16_nvfp4_h2(wv.z, wv.w, sc2.y, hx1);
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = mg_warp_sum(sums[r]);
        if (lane == 0 && g0 + r < total_N) {
            *y_out[r] = mg_f2bf(s * gs[r] * kInvXScale);
        }
    }
}

template <int BM>
__global__ void mg_nvfp4_gemv_qkvg_multi_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __nv_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __nv_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __nv_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __nv_bfloat16* __restrict__ yg,
    int M_actual,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * warps_per_block + wid;
    const int total_N = Nq + Nk + Nv + Ng;
    if (g_row >= total_N) return;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    float gs;
    __nv_bfloat16* y_dst;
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
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        const float sc0 = mg_e4m3((uint8_t)(sp & 0xFFu));
        const float sc1 = mg_e4m3((uint8_t)(sp >> 8));
        __nv_bfloat162 wb[8];
        mg_unpack16_e2m1_bf16x2(w16.x, w16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc0);
            }
        }
        mg_unpack16_e2m1_bf16x2(w16.z, w16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc1);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M_actual) {
            const float s = mg_warp_sum(sums[m]);
            if (lane == 0) {
                y_dst[(size_t)m * (size_t)l_N + (size_t)l_row] = mg_f2bf(s * gs);
            }
        }
    }
}

__global__ void mg_nvfp4_gate_up_swiglu_t1_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __nv_bfloat16* __restrict__ out,
    int inter,
    int K) {
    extern __shared__ __half2 sh_x[];
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    const int n_u4 = K >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = __ldg(xu4 + i);
        sh_x[i * 4 + 0] = mg_bf16x2_u32_to_h2(xv.x, kXScale);
        sh_x[i * 4 + 1] = mg_bf16x2_u32_to_h2(xv.y, kXScale);
        sh_x[i * 4 + 2] = mg_bf16x2_u32_to_h2(xv.z, kXScale);
        sh_x[i * 4 + 3] = mg_bf16x2_u32_to_h2(xv.w, kXScale);
    }
    __syncthreads();

    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * warps_per_block + wid) * 2;
    if (row0 >= inter) return;
    const int row1 = (row0 + 1 < inter) ? (row0 + 1) : (inter - 1);

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    const size_t fp4_stride = (size_t)(K >> 1);
    const uint8_t* wgr0 = wg_fp4 + (size_t)row0 * fp4_stride;
    const uint8_t* sgr0 = wg_sc + (size_t)row0 * (size_t)n_blks;
    const uint8_t* wur0 = wu_fp4 + (size_t)row0 * fp4_stride;
    const uint8_t* sur0 = wu_sc + (size_t)row0 * (size_t)n_blks;
    const uint8_t* wgr1 = wg_fp4 + (size_t)row1 * fp4_stride;
    const uint8_t* sgr1 = wg_sc + (size_t)row1 * (size_t)n_blks;
    const uint8_t* wur1 = wu_fp4 + (size_t)row1 * fp4_stride;
    const uint8_t* sur1 = wu_sc + (size_t)row1 * (size_t)n_blks;

    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;

        const uint4 wg0 = mg_nt_load_u4(wgr0 + (size_t)p * 16u);
        const float2 sg0 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sgr0 + (size_t)p * 2u));
        g0 += mg_dot16_nvfp4_h2(wg0.x, wg0.y, sg0.x, hx0);
        g0 += mg_dot16_nvfp4_h2(wg0.z, wg0.w, sg0.y, hx1);

        const uint4 wu0 = mg_nt_load_u4(wur0 + (size_t)p * 16u);
        const float2 su0 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sur0 + (size_t)p * 2u));
        u0 += mg_dot16_nvfp4_h2(wu0.x, wu0.y, su0.x, hx0);
        u0 += mg_dot16_nvfp4_h2(wu0.z, wu0.w, su0.y, hx1);

        const uint4 wg1 = mg_nt_load_u4(wgr1 + (size_t)p * 16u);
        const float2 sg1 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sgr1 + (size_t)p * 2u));
        g1 += mg_dot16_nvfp4_h2(wg1.x, wg1.y, sg1.x, hx0);
        g1 += mg_dot16_nvfp4_h2(wg1.z, wg1.w, sg1.y, hx1);

        const uint4 wu1 = mg_nt_load_u4(wur1 + (size_t)p * 16u);
        const float2 su1 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sur1 + (size_t)p * 2u));
        u1 += mg_dot16_nvfp4_h2(wu1.x, wu1.y, su1.x, hx0);
        u1 += mg_dot16_nvfp4_h2(wu1.z, wu1.w, su1.y, hx1);
    }

    const float gsg_s = gsg * kInvXScale;
    const float gsu_s = gsu * kInvXScale;
    g0 = mg_warp_sum(g0) * gsg_s;
    u0 = mg_warp_sum(u0) * gsu_s;
    if (lane == 0) {
        out[row0] = mg_f2bf((g0 / (1.0f + expf(-g0))) * u0);
    }
    g1 = mg_warp_sum(g1) * gsg_s;
    u1 = mg_warp_sum(u1) * gsu_s;
    if (lane == 0 && row0 + 1 < inter) {
        out[row0 + 1] = mg_f2bf((g1 / (1.0f + expf(-g1))) * u1);
    }
}

template <int BM>
__global__ void mg_nvfp4_gate_up_swiglu_multi_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __nv_bfloat16* __restrict__ out,
    int M_actual,
    int inter,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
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
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 wg16 = mg_nt_load_u4(wgr + (size_t)p * 16u);
        const uint16_t sgp = mg_nt_load_u16(sgr + (size_t)p * 2u);
        const uint4 wu16 = mg_nt_load_u4(wur + (size_t)p * 16u);
        const uint16_t sup = mg_nt_load_u16(sur + (size_t)p * 2u);
        __nv_bfloat162 wb[8];
        const float sg0 = mg_e4m3((uint8_t)(sgp & 0xFFu));
        mg_unpack16_e2m1_bf16x2(wg16.x, wg16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                g_sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                             __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sg0);
            }
        }
        const float sg1 = mg_e4m3((uint8_t)(sgp >> 8));
        mg_unpack16_e2m1_bf16x2(wg16.z, wg16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                g_sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                             __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sg1);
            }
        }
        const float su0 = mg_e4m3((uint8_t)(sup & 0xFFu));
        mg_unpack16_e2m1_bf16x2(wu16.x, wu16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                u_sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                             __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, su0);
            }
        }
        const float su1 = mg_e4m3((uint8_t)(sup >> 8));
        mg_unpack16_e2m1_bf16x2(wu16.z, wu16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                u_sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                             __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, su1);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M_actual) {
            const float g = mg_warp_sum(g_sums[m]) * gsg;
            const float u = mg_warp_sum(u_sums[m]) * gsu;
            if (lane == 0) {
                out[(size_t)m * (size_t)inter + (size_t)row] = mg_f2bf((g / (1.0f + expf(-g))) * u);
            }
        }
    }
}

__global__ void mg_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = mg_bf2f(gate[i]);
    const float u = mg_bf2f(up[i]);
    out[i] = mg_f2bf((g / (1.0f + expf(-g))) * u);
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
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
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
        __nv_bfloat16* qr = q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __nv_bfloat16* kr = k_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __nv_bfloat16* vr = v_in + ((size_t)t * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* kc = k_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* vc = v_cache + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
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
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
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
        __nv_bfloat16* qr = q + ((size_t)b * (size_t)Hq + (size_t)h) * (size_t)HD;
        for (int d = threadIdx.x; d < HD; d += blockDim.x) sh_vals[d] = mg_bf2f(qr[d]);
        __syncthreads();
        mg_head_qk_norm_rope(sh_vals, HD, pos, rope_theta, eps, qk_scale_factor, threadIdx.x, blockDim.x);
        for (int d = threadIdx.x; d < HD; d += blockDim.x) qr[d] = mg_f2bf(sh_vals[d]);
    } else if (h < Hq + Hkv) {
        const int kh = h - Hq;
        const int slot_pos = pos % kv_cap;
        const __nv_bfloat16* kr = k_in + ((size_t)b * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        const __nv_bfloat16* vr = v_in + ((size_t)b * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* kc = d_k_caches[b] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
        __nv_bfloat16* vc = d_v_caches[b] + ((size_t)slot_pos * (size_t)Hkv + (size_t)kh) * (size_t)HD;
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
    const __nv_bfloat16* q_head,
    const __nv_bfloat16* gate_head,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out_head,
    int pos,
    int kv_head,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window) {
    const int k_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;
    const int k_end = pos + 1;
    const float scale = rsqrtf((float)HD);

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;

    extern __shared__ float smem[];
    float* sh_q = smem;
    float* sh_m = sh_q + HD;
    float* sh_l = sh_m + nwarps;
    float* sh_o = sh_l + nwarps;

    if (HD == 128) {
        const uint2 qv = reinterpret_cast<const uint2*>(q_head)[lane];
        const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
        const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
        float m_w = -FLT_MAX;
        float l_w = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        for (int k = k_start + wid; k < k_end; k += nwarps) {
            const int slot_k = k % kv_cap;
            const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * 128u;
            const uint2 kv = reinterpret_cast<const uint2*>(k_cache + base)[lane];
            const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
            const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
            float dot = fmaf(qf0.x, kf0.x, fmaf(qf0.y, kf0.y, fmaf(qf1.x, kf1.x, qf1.y * kf1.y)));
            dot = mg_warp_sum(dot) * scale;
            const float m_new = fmaxf(m_w, dot);
            const float alpha = expf(m_w - m_new);
            const float p = expf(dot - m_new);
            l_w = l_w * alpha + p;
            const uint2 vv = reinterpret_cast<const uint2*>(v_cache + base)[lane];
            const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
            const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);
            o0 = fmaf(p, vf0.x, o0 * alpha);
            o1 = fmaf(p, vf0.y, o1 * alpha);
            o2 = fmaf(p, vf1.x, o2 * alpha);
            o3 = fmaf(p, vf1.y, o3 * alpha);
            m_w = m_new;
        }
        if (lane == 0) {
            sh_m[wid] = m_w;
            sh_l[wid] = l_w;
        }
        sh_o[wid * 128 + lane * 4 + 0] = o0;
        sh_o[wid * 128 + lane * 4 + 1] = o1;
        sh_o[wid * 128 + lane * 4 + 2] = o2;
        sh_o[wid * 128 + lane * 4 + 3] = o3;
        __syncthreads();
        for (int d = threadIdx.x; d < 128; d += blockDim.x) {
            float m_all = -FLT_MAX;
            for (int w = 0; w < nwarps; ++w) m_all = fmaxf(m_all, sh_m[w]);
            float l_all = 0.0f;
            float o_all = 0.0f;
            for (int w = 0; w < nwarps; ++w) {
                if (sh_l[w] > 0.0f) {
                    const float fac = expf(sh_m[w] - m_all);
                    l_all += sh_l[w] * fac;
                    o_all += sh_o[w * 128 + d] * fac;
                }
            }
            const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
            const float g = mg_bf2f(gate_head[d]);
            const float sig = 1.0f / (1.0f + expf(-g));
            out_head[d] = mg_f2bf(val * sig);
        }
        return;
    }

    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        sh_q[d] = mg_bf2f(q_head[d]);
    }
    __syncthreads();

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int elems_per_lane = (HD + 31) >> 5;

    for (int k = k_start + wid; k < k_end; k += nwarps) {
        const int slot_k = k % kv_cap;
        const __nv_bfloat16* kc = k_cache + ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD;
        const __nv_bfloat16* vc = v_cache + ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD;
        float dot = 0.0f;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + e * 32;
            if (d < HD) dot = fmaf(sh_q[d], mg_bf2f(kc[d]), dot);
        }
        dot = mg_warp_sum(dot) * scale;
        const float m_new = fmaxf(m_w, dot);
        const float alpha = expf(m_w - m_new);
        const float p = expf(dot - m_new);
        l_w = l_w * alpha + p;
        for (int e = 0; e < elems_per_lane; ++e) {
            const int d = lane + e * 32;
            if (d < HD) o_reg[e] = fmaf(p, mg_bf2f(vc[d]), o_reg[e] * alpha);
        }
        m_w = m_new;
    }

    if (lane == 0) {
        sh_m[wid] = m_w;
        sh_l[wid] = l_w;
    }
    for (int e = 0; e < elems_per_lane; ++e) {
        const int d = lane + e * 32;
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

__global__ void mg_attn_gated_prefill_tiled_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window) {
    const int start_pos = d_start_pos ? *d_start_pos : start_pos_fallback;
    constexpr int HD = 128;
    constexpr int BK = 16;
    const int nwarps = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.x;
    const int q_base = blockIdx.y * nwarps;
    const int t = q_base + wid;
    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);

    __shared__ __nv_bfloat16 sh_k[BK][HD];
    __shared__ __nv_bfloat16 sh_v[BK][HD];

    const int pos = start_pos + t;
    const int max_pos = start_pos + ((q_base + nwarps - 1 < T) ? (q_base + nwarps - 1) : (T - 1));
    const int min_pos = start_pos + q_base;
    const int k_begin = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_limit = max_pos + 1;
    const int my_k_start = (sliding_window > 0 && pos >= sliding_window) ? (pos - sliding_window + 1) : 0;

    float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float o_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int d_base = lane * 4;
    if (t < T) {
        const __nv_bfloat16* qr = q + ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        const uint2 qv = *reinterpret_cast<const uint2*>(qr + d_base);
        const float2 qf0 = mg_bf16x2_u32_to_f32x2(qv.x);
        const float2 qf1 = mg_bf16x2_u32_to_f32x2(qv.y);
        q_reg[0] = qf0.x; q_reg[1] = qf0.y;
        q_reg[2] = qf1.x; q_reg[3] = qf1.y;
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
                const uint2 kv = *reinterpret_cast<const uint2*>(&sh_k[tk][d_base]);
                const float2 kf0 = mg_bf16x2_u32_to_f32x2(kv.x);
                const float2 kf1 = mg_bf16x2_u32_to_f32x2(kv.y);
                float dot = fmaf(q_reg[0], kf0.x, fmaf(q_reg[1], kf0.y, fmaf(q_reg[2], kf1.x, q_reg[3] * kf1.y)));
                dot = mg_warp_sum(dot) * scale;
                const float m_new = fmaxf(m_w, dot);
                const float alpha = expf(m_w - m_new);
                const float p = expf(dot - m_new);
                l_w = l_w * alpha + p;
                const uint2 vv = *reinterpret_cast<const uint2*>(&sh_v[tk][d_base]);
                const float2 vf0 = mg_bf16x2_u32_to_f32x2(vv.x);
                const float2 vf1 = mg_bf16x2_u32_to_f32x2(vv.y);
                o_reg[0] = fmaf(p, vf0.x, o_reg[0] * alpha);
                o_reg[1] = fmaf(p, vf0.y, o_reg[1] * alpha);
                o_reg[2] = fmaf(p, vf1.x, o_reg[2] * alpha);
                o_reg[3] = fmaf(p, vf1.y, o_reg[3] * alpha);
                m_w = m_new;
            }
        }
        __syncthreads();
    }

    if (t < T) {
        const size_t q_off = ((size_t)t * (size_t)Hq + (size_t)h) * (size_t)HD;
        const __nv_bfloat16* gr = gate + q_off;
        __nv_bfloat16* orow = out + q_off;
        const float inv_l = (l_w > 0.0f) ? (1.0f / l_w) : 0.0f;
        const uint2 gv = *reinterpret_cast<const uint2*>(gr + d_base);
        const float2 gf0 = mg_bf16x2_u32_to_f32x2(gv.x);
        const float2 gf1 = mg_bf16x2_u32_to_f32x2(gv.y);
        const float s0 = 1.0f / (1.0f + expf(-gf0.x));
        const float s1 = 1.0f / (1.0f + expf(-gf0.y));
        const float s2 = 1.0f / (1.0f + expf(-gf1.x));
        const float s3 = 1.0f / (1.0f + expf(-gf1.y));
        uint2 ov;
        ov.x = mg_pack_bf16x2((o_reg[0] * inv_l) * s0, (o_reg[1] * inv_l) * s1);
        ov.y = mg_pack_bf16x2((o_reg[2] * inv_l) * s2, (o_reg[3] * inv_l) * s3);
        *reinterpret_cast<uint2*>(orow + d_base) = ov;
    }
}

__global__ void mg_attn_gated_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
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
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* const* __restrict__ d_k_caches,
    __nv_bfloat16* const* __restrict__ d_v_caches,
    __nv_bfloat16* __restrict__ out,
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

__global__ void mg_nvfp4_lm_head_softcap_t1_nr2_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int V,
    int K) {
    extern __shared__ __half2 sh_x[];
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    const int n_u4 = K >> 3;
    const uint4* xu4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < n_u4; i += blockDim.x) {
        const uint4 xv = __ldg(xu4 + i);
        sh_x[i * 4 + 0] = mg_bf16x2_u32_to_h2(xv.x, kXScale);
        sh_x[i * 4 + 1] = mg_bf16x2_u32_to_h2(xv.y, kXScale);
        sh_x[i * 4 + 2] = mg_bf16x2_u32_to_h2(xv.z, kXScale);
        sh_x[i * 4 + 3] = mg_bf16x2_u32_to_h2(xv.w, kXScale);
    }
    __syncthreads();

    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * warps_per_block + wid) * 4;
    if (row0 >= V) return;

    const int n_blks = K >> 4;
    const int n_pairs = K >> 5;
    const size_t fp4_stride = (size_t)(K >> 1);
    const uint8_t* wr[4];
    const uint8_t* sr[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int rr = (row0 + r < V) ? (row0 + r) : (V - 1);
        wr[r] = w_fp4 + (size_t)rr * fp4_stride;
        sr[r] = w_sc + (size_t)rr * (size_t)n_blks;
    }

    float sums[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int p = lane; p < n_pairs; p += 32) {
        const __half2* hx0 = sh_x + (size_t)p * 16u;
        const __half2* hx1 = hx0 + 8;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint4 wv = mg_nt_load_u4(wr[r] + (size_t)p * 16u);
            const float2 sc2 = mg_e4m3x2_to_f32x2(mg_nt_load_u16(sr[r] + (size_t)p * 2u));
            sums[r] += mg_dot16_nvfp4_h2(wv.x, wv.y, sc2.x, hx0);
            sums[r] += mg_dot16_nvfp4_h2(wv.z, wv.w, sc2.y, hx1);
        }
    }

    const float out_scale = global_scale * kInvXScale;
    auto finish = [&](float s) -> float {
        float val = s * out_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        return val;
    };

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float s = mg_warp_sum(sums[r]);
        if (lane == 0 && row0 + r < V) {
            logits_out[row0 + r] = finish(s);
        }
    }
}

template <int BM>
__global__ void mg_nvfp4_lm_head_softcap_multi_m_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M_actual,
    int V,
    int K) {
    const int warps_per_block = blockDim.x >> 5;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * warps_per_block + wid;
    if (row >= V) return;

    const int n_blks = K >> 4;
    const uint8_t* wr = w_fp4 + (size_t)row * (size_t)(K >> 1);
    const uint8_t* sr = w_sc + (size_t)row * (size_t)n_blks;

    float sums[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) sums[m] = 0.0f;

    const int n_pairs = K >> 5;
    for (int p = lane; p < n_pairs; p += 32) {
        const uint4 w16 = mg_nt_load_u4(wr + (size_t)p * 16u);
        const uint16_t sp = mg_nt_load_u16(sr + (size_t)p * 2u);
        const float sc0 = mg_e4m3((uint8_t)(sp & 0xFFu));
        const float sc1 = mg_e4m3((uint8_t)(sp >> 8));
        __nv_bfloat162 wb[8];
        mg_unpack16_e2m1_bf16x2(w16.x, w16.y, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc0);
            }
        }
        mg_unpack16_e2m1_bf16x2(w16.z, w16.w, wb);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M_actual) {
                const __nv_bfloat16* xm = x + (size_t)m * (size_t)K + (size_t)p * 32u + 16u;
                sums[m] += mg_dot16_bf16x2(__ldg(reinterpret_cast<const uint4*>(xm)),
                                           __ldg(reinterpret_cast<const uint4*>(xm + 8)), wb, sc1);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M_actual) {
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
}

__device__ __forceinline__ void mg_mma_m16n8k16_bf16(
    float* d, const uint32_t* a, const uint32_t* b, const float* c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)d; (void)a; (void)b; (void)c;
#endif
}

__device__ __forceinline__ void mg_mma_m16n8k16_f16(
    float* d, const uint32_t* a, const uint32_t* b, const float* c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
#else
    (void)d; (void)a; (void)b; (void)c;
#endif
}

template <int BM, int BN_WARPS, int N_TILES>
__global__ void mg_nvfp4_bf16_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ C,
    int M,
    int N,
    int K) {
    constexpr int BK = 128;
    constexpr int BN = BN_WARPS * N_TILES * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;
    __shared__ __align__(16) __half sh_A[BM][BK];

    const int m0 = blockIdx.y * BM;
    const int n0 = blockIdx.x * BN;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int wy = wid / BN_WARPS;
    const int wx = wid % BN_WARPS;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;

    float acc[N_TILES][4];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int n_base_local = wx * (N_TILES * 8);
    const int my_m0 = wy * 16 + group;
    const int my_m1 = my_m0 + 8;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int total_a_u4 = (BM * BK) >> 3;
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            const int gm = m0 + r;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (gm < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)gm * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int blk0 = k0 >> 4;
        const int k_fp4 = k0 >> 1;

        uint4 wq[N_TILES];
        uint2 sq[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int gn = n0 + n_base_local + nt * 8 + group;
            if (gn < N) {
                wq[nt] = mg_nt_load_u4(w_fp4 + (size_t)gn * (size_t)row_fp4_stride + (size_t)(k_fp4 + tid_g * 16));
                sq[nt] = mg_nt_load_u2(w_sc + (size_t)gn * (size_t)n_blks + (size_t)blk0);
            } else {
                wq[nt] = make_uint4(0u, 0u, 0u, 0u);
                sq[nt] = make_uint2(0u, 0u);
            }
        }

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int ko = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[my_m0][ko + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[my_m1][ko + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[my_m0][ko + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[my_m1][ko + tid_g * 2 + 8]);

            const int src_lane = quad_base | (ks >> 1);
            const int shift = tid_g * 8;
            const int sc_shift = (ks & 3) * 8;

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq[nt].z : wq[nt].x, src_lane);
                const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq[nt].w : wq[nt].y, src_lane);
                const uint8_t sc_u8 = (uint8_t)(((ks < 4) ? sq[nt].x : sq[nt].y) >> sc_shift);
                const __half2 sc2 = mg_e4m3_to_h2(sc_u8);
                const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
                const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
                uint32_t b[2];
                __builtin_memcpy(&b[0], &h0, 4);
                __builtin_memcpy(&b[1], &h1, 4);
                mg_mma_m16n8k16_f16(acc[nt], a, b, acc[nt]);
            }
        }
        __syncthreads();
    }

    const float out_scale = global_scale * kInvXScale;
    const int gm0 = m0 + wy * 16 + group;
    const int gm1 = gm0 + 8;
    const int n_base = n0 + n_base_local;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int gn0 = n_base + nt * 8 + tid_g * 2;
        if (gm0 < M && gn0 + 1 < N) {
            *reinterpret_cast<uint32_t*>(C + (size_t)gm0 * (size_t)N + (size_t)gn0) =
                mg_pack_bf16x2(acc[nt][0] * out_scale, acc[nt][1] * out_scale);
        } else if (gm0 < M && gn0 < N) {
            C[(size_t)gm0 * (size_t)N + (size_t)gn0] = mg_f2bf(acc[nt][0] * out_scale);
        }
        if (gm1 < M && gn0 + 1 < N) {
            *reinterpret_cast<uint32_t*>(C + (size_t)gm1 * (size_t)N + (size_t)gn0) =
                mg_pack_bf16x2(acc[nt][2] * out_scale, acc[nt][3] * out_scale);
        } else if (gm1 < M && gn0 < N) {
            C[(size_t)gm1 * (size_t)N + (size_t)gn0] = mg_f2bf(acc[nt][2] * out_scale);
        }
    }
}

__global__ void mg_nvfp4_qkvg_tc_gemm_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ wq_fp4, const uint8_t* __restrict__ wq_sc, float gsq, int Nq, __nv_bfloat16* __restrict__ yq,
    const uint8_t* __restrict__ wk_fp4, const uint8_t* __restrict__ wk_sc, float gsk, int Nk, __nv_bfloat16* __restrict__ yk,
    const uint8_t* __restrict__ wv_fp4, const uint8_t* __restrict__ wv_sc, float gsv, int Nv, __nv_bfloat16* __restrict__ yv,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg, int Ng, __nv_bfloat16* __restrict__ yg,
    int bq, int bk, int bv,
    int M,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 128;
    constexpr int BN_WARPS = 4;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;

    const uint8_t* w_fp4;
    const uint8_t* w_sc;
    __nv_bfloat16* C;
    float global_scale;
    int N;
    int n0;
    const int bx = blockIdx.x;
    if (bx < bq) {
        w_fp4 = wq_fp4; w_sc = wq_sc; global_scale = gsq; N = Nq; C = yq; n0 = bx * BN;
    } else if (bx < bq + bk) {
        w_fp4 = wk_fp4; w_sc = wk_sc; global_scale = gsk; N = Nk; C = yk; n0 = (bx - bq) * BN;
    } else if (bx < bq + bk + bv) {
        w_fp4 = wv_fp4; w_sc = wv_sc; global_scale = gsv; N = Nv; C = yv; n0 = (bx - bq - bk) * BN;
    } else {
        w_fp4 = wg_fp4; w_sc = wg_sc; global_scale = gsg; N = Ng; C = yg; n0 = (bx - bq - bk - bv) * BN;
    }

    __shared__ __align__(16) __half sh_A[BM][BK];

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int gn = n0 + wid * 8 + group;
    const bool valid_n = (gn < N);
    const uint8_t* w_row = valid_n ? (w_fp4 + (size_t)gn * (size_t)row_fp4_stride) : nullptr;
    const uint8_t* s_row = valid_n ? (w_sc + (size_t)gn * (size_t)n_blks) : nullptr;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int total_a_u4 = (BM * BK) >> 3;
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (r < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint4 wq = valid_n ? mg_nt_load_u4(w_row + (size_t)((k0 >> 1) + tid_g * 16)) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 sq = valid_n ? mg_nt_load_u2(s_row + (size_t)(k0 >> 4)) : make_uint2(0u, 0u);
        const int shift = tid_g * 8;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int ko = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);

            const int src_lane = quad_base | (ks >> 1);
            const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.z : wq.x, src_lane);
            const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.w : wq.y, src_lane);
            const uint8_t sc_u8 = (uint8_t)(((ks < 4) ? sq.x : sq.y) >> ((ks & 3) * 8));
            const __half2 sc2 = mg_e4m3_to_h2(sc_u8);
            const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
            const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
            uint32_t b[2];
            __builtin_memcpy(&b[0], &h0, 4);
            __builtin_memcpy(&b[1], &h1, 4);
            mg_mma_m16n8k16_f16(acc, a, b, acc);
        }
        __syncthreads();
    }

    const float out_scale = global_scale * kInvXScale;
    const int gm0 = group;
    const int gm1 = group + 8;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (gm0 < M && gn0 + 1 < N) {
        *reinterpret_cast<uint32_t*>(C + (size_t)gm0 * (size_t)N + (size_t)gn0) =
            mg_pack_bf16x2(acc[0] * out_scale, acc[1] * out_scale);
    } else if (gm0 < M && gn0 < N) {
        C[(size_t)gm0 * (size_t)N + (size_t)gn0] = mg_f2bf(acc[0] * out_scale);
    }
    if (gm1 < M && gn0 + 1 < N) {
        *reinterpret_cast<uint32_t*>(C + (size_t)gm1 * (size_t)N + (size_t)gn0) =
            mg_pack_bf16x2(acc[2] * out_scale, acc[3] * out_scale);
    } else if (gm1 < M && gn0 < N) {
        C[(size_t)gm1 * (size_t)N + (size_t)gn0] = mg_f2bf(acc[2] * out_scale);
    }
}

__global__ void mg_nvfp4_gate_up_swiglu_tc_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ wg_fp4, const uint8_t* __restrict__ wg_sc, float gsg,
    const uint8_t* __restrict__ wu_fp4, const uint8_t* __restrict__ wu_sc, float gsu,
    __nv_bfloat16* __restrict__ out,
    int M,
    int inter,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 128;
    constexpr int BN_WARPS = 4;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;

    __shared__ __align__(16) __half sh_A[BM][BK];

    const int n0 = blockIdx.x * BN;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;

    float acc_g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_u[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int gn = n0 + wid * 8 + group;
    const bool valid_n = (gn < inter);
    const uint8_t* wgr = valid_n ? (wg_fp4 + (size_t)gn * (size_t)row_fp4_stride) : nullptr;
    const uint8_t* sgr = valid_n ? (wg_sc + (size_t)gn * (size_t)n_blks) : nullptr;
    const uint8_t* wur = valid_n ? (wu_fp4 + (size_t)gn * (size_t)row_fp4_stride) : nullptr;
    const uint8_t* sur = valid_n ? (wu_sc + (size_t)gn * (size_t)n_blks) : nullptr;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int total_a_u4 = (BM * BK) >> 3;
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (r < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const size_t woff = (size_t)((k0 >> 1) + tid_g * 16);
        const size_t soff = (size_t)(k0 >> 4);
        const uint4 wqg = valid_n ? mg_nt_load_u4(wgr + woff) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 sqg = valid_n ? mg_nt_load_u2(sgr + soff) : make_uint2(0u, 0u);
        const uint4 wqu = valid_n ? mg_nt_load_u4(wur + woff) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 squ = valid_n ? mg_nt_load_u2(sur + soff) : make_uint2(0u, 0u);
        const int shift = tid_g * 8;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int ko = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);

            const int src_lane = quad_base | (ks >> 1);
            const int sc_shift = (ks & 3) * 8;

            const uint32_t wg_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqg.z : wqg.x, src_lane);
            const uint32_t wg_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqg.w : wqg.y, src_lane);
            const __half2 sg2 = mg_e4m3_to_h2((uint8_t)(((ks < 4) ? sqg.x : sqg.y) >> sc_shift));
            const __half2 hg0 = __hmul2(mg_e2m1x2_to_h2((wg_lo >> shift) & 0xFFu), sg2);
            const __half2 hg1 = __hmul2(mg_e2m1x2_to_h2((wg_hi >> shift) & 0xFFu), sg2);
            uint32_t bg[2];
            __builtin_memcpy(&bg[0], &hg0, 4);
            __builtin_memcpy(&bg[1], &hg1, 4);
            mg_mma_m16n8k16_f16(acc_g, a, bg, acc_g);

            const uint32_t wu_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqu.z : wqu.x, src_lane);
            const uint32_t wu_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wqu.w : wqu.y, src_lane);
            const __half2 su2 = mg_e4m3_to_h2((uint8_t)(((ks < 4) ? squ.x : squ.y) >> sc_shift));
            const __half2 hu0 = __hmul2(mg_e2m1x2_to_h2((wu_lo >> shift) & 0xFFu), su2);
            const __half2 hu1 = __hmul2(mg_e2m1x2_to_h2((wu_hi >> shift) & 0xFFu), su2);
            uint32_t bu[2];
            __builtin_memcpy(&bu[0], &hu0, 4);
            __builtin_memcpy(&bu[1], &hu1, 4);
            mg_mma_m16n8k16_f16(acc_u, a, bu, acc_u);
        }
        __syncthreads();
    }

    const float gsg_s = gsg * kInvXScale;
    const float gsu_s = gsu * kInvXScale;
    auto swiglu_f = [&](float g_raw, float u_raw) -> float {
        const float g = g_raw * gsg_s;
        return (g / (1.0f + expf(-g))) * (u_raw * gsu_s);
    };

    const int gm0 = group;
    const int gm1 = group + 8;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (gm0 < M && gn0 + 1 < inter) {
        *reinterpret_cast<uint32_t*>(out + (size_t)gm0 * (size_t)inter + (size_t)gn0) =
            mg_pack_bf16x2(swiglu_f(acc_g[0], acc_u[0]), swiglu_f(acc_g[1], acc_u[1]));
    } else if (gm0 < M && gn0 < inter) {
        out[(size_t)gm0 * (size_t)inter + (size_t)gn0] = mg_f2bf(swiglu_f(acc_g[0], acc_u[0]));
    }
    if (gm1 < M && gn0 + 1 < inter) {
        *reinterpret_cast<uint32_t*>(out + (size_t)gm1 * (size_t)inter + (size_t)gn0) =
            mg_pack_bf16x2(swiglu_f(acc_g[2], acc_u[2]), swiglu_f(acc_g[3], acc_u[3]));
    } else if (gm1 < M && gn0 < inter) {
        out[(size_t)gm1 * (size_t)inter + (size_t)gn0] = mg_f2bf(swiglu_f(acc_g[2], acc_u[2]));
    }
}

__global__ void mg_nvfp4_lm_head_softcap_tc_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* __restrict__ logits_out,
    int M,
    int V,
    int K) {
    constexpr int BM = 16;
    constexpr int BK = 128;
    constexpr int BN_WARPS = 4;
    constexpr int BN = BN_WARPS * 8;
    constexpr float kXScale = 0.0625f;
    constexpr float kInvXScale = 16.0f;

    __shared__ __align__(16) __half sh_A[BM][BK];

    const int n0 = blockIdx.x * BN;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int quad_base = group << 2;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int n_blks = K >> 4;
    const int row_fp4_stride = K >> 1;
    const int gn = n0 + wid * 8 + group;
    const bool valid_n = (gn < V);
    const uint8_t* w_row = valid_n ? (w_fp4 + (size_t)gn * (size_t)row_fp4_stride) : nullptr;
    const uint8_t* s_row = valid_n ? (w_sc + (size_t)gn * (size_t)n_blks) : nullptr;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int total_a_u4 = (BM * BK) >> 3;
        for (int idx = threadIdx.x; idx < total_a_u4; idx += blockDim.x) {
            const int r = idx >> 4;
            const int c8 = (idx & 15) << 3;
            __half2* dst = reinterpret_cast<__half2*>(&sh_A[r][c8]);
            if (r < M && k0 + c8 < K) {
                const uint4 v = *reinterpret_cast<const uint4*>(A + (size_t)r * (size_t)K + (size_t)(k0 + c8));
                dst[0] = mg_bf16x2_u32_to_h2(v.x, kXScale);
                dst[1] = mg_bf16x2_u32_to_h2(v.y, kXScale);
                dst[2] = mg_bf16x2_u32_to_h2(v.z, kXScale);
                dst[3] = mg_bf16x2_u32_to_h2(v.w, kXScale);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const uint4 wq = valid_n ? mg_nt_load_u4(w_row + (size_t)((k0 >> 1) + tid_g * 16)) : make_uint4(0u, 0u, 0u, 0u);
        const uint2 sq = valid_n ? mg_nt_load_u2(s_row + (size_t)(k0 >> 4)) : make_uint2(0u, 0u);
        const int shift = tid_g * 8;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int ko = ks * 16;
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh_A[group][ko + tid_g * 2 + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh_A[group + 8][ko + tid_g * 2 + 8]);

            const int src_lane = quad_base | (ks >> 1);
            const uint32_t w_lo = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.z : wq.x, src_lane);
            const uint32_t w_hi = __shfl_sync(0xFFFFFFFFu, (ks & 1) ? wq.w : wq.y, src_lane);
            const uint8_t sc_u8 = (uint8_t)(((ks < 4) ? sq.x : sq.y) >> ((ks & 3) * 8));
            const __half2 sc2 = mg_e4m3_to_h2(sc_u8);
            const __half2 h0 = __hmul2(mg_e2m1x2_to_h2((w_lo >> shift) & 0xFFu), sc2);
            const __half2 h1 = __hmul2(mg_e2m1x2_to_h2((w_hi >> shift) & 0xFFu), sc2);
            uint32_t b[2];
            __builtin_memcpy(&b[0], &h0, 4);
            __builtin_memcpy(&b[1], &h1, 4);
            mg_mma_m16n8k16_f16(acc, a, b, acc);
        }
        __syncthreads();
    }

    const float out_scale = global_scale * kInvXScale;
    auto finish = [&](float s) -> float {
        float val = s * out_scale;
        if (softcap > 0.0f) {
            val = softcap * tanhf(val * (output_multiplier / softcap));
        } else if (output_multiplier != 1.0f) {
            val *= output_multiplier;
        }
        return val;
    };

    const int gm0 = group;
    const int gm1 = group + 8;
    const int gn0 = n0 + wid * 8 + tid_g * 2;
    if (gm0 < M) {
        if (gn0 < V) logits_out[(size_t)gm0 * (size_t)V + (size_t)gn0] = finish(acc[0]);
        if (gn0 + 1 < V) logits_out[(size_t)gm0 * (size_t)V + (size_t)(gn0 + 1)] = finish(acc[1]);
    }
    if (gm1 < M) {
        if (gn0 < V) logits_out[(size_t)gm1 * (size_t)V + (size_t)gn0] = finish(acc[2]);
        if (gn0 + 1 < V) logits_out[(size_t)gm1 * (size_t)V + (size_t)(gn0 + 1)] = finish(acc[3]);
    }
}

__global__ void mg_dequant_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ w_fp4,
    const uint8_t* __restrict__ w_sc,
    float global_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t total_pairs) {
    const int64_t p = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    if (p >= total_pairs) return;
    const uint4 w16 = mg_nt_load_u4(w_fp4 + (size_t)p * 16u);
    const uint16_t sp = mg_nt_load_u16(w_sc + (size_t)p * 2u);
    float v0[16], v1[16];
    mg_unpack16_e2m1_scaled(w16.x, w16.y, mg_e4m3((uint8_t)(sp & 0xFFu)) * global_scale, v0);
    mg_unpack16_e2m1_scaled(w16.z, w16.w, mg_e4m3((uint8_t)(sp >> 8)) * global_scale, v1);

    uint4* out_u4 = reinterpret_cast<uint4*>(dst_bf16 + (size_t)p * 32u);
    out_u4[0] = make_uint4(mg_pack_bf16x2(v0[0], v0[1]), mg_pack_bf16x2(v0[2], v0[3]),
                           mg_pack_bf16x2(v0[4], v0[5]), mg_pack_bf16x2(v0[6], v0[7]));
    out_u4[1] = make_uint4(mg_pack_bf16x2(v0[8], v0[9]), mg_pack_bf16x2(v0[10], v0[11]),
                           mg_pack_bf16x2(v0[12], v0[13]), mg_pack_bf16x2(v0[14], v0[15]));
    out_u4[2] = make_uint4(mg_pack_bf16x2(v1[0], v1[1]), mg_pack_bf16x2(v1[2], v1[3]),
                           mg_pack_bf16x2(v1[4], v1[5]), mg_pack_bf16x2(v1[6], v1[7]));
    out_u4[3] = make_uint4(mg_pack_bf16x2(v1[8], v1[9]), mg_pack_bf16x2(v1[10], v1[11]),
                           mg_pack_bf16x2(v1[12], v1[13]), mg_pack_bf16x2(v1[14], v1[15]));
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

}

void launch_mg_embed_norm_nvfp4(
    const int32_t* d_tokens,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* out,
    int T,
    int D,
    int vocab_size,
    float eps,
    cudaStream_t stream) {
    if (T <= 0 || D <= 0) return;
    mg_embed_norm_nvfp4_kernel<<<dim3(T), dim3(256), 0, stream>>>(
        d_tokens, w_fp4, w_sc, global_scale, out, T, D, vocab_size, eps);
}

void launch_mg_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    int rows,
    int D,
    float eps,
    bool centered,
    cudaStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    mg_rmsnorm_kernel<<<dim3(rows), dim3(256), 0, stream>>>(
        x, w, out, rows, D, eps, centered);
}

void launch_mg_centered_rmsnorm_residual_add(
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* w,
    __nv_bfloat16* residual,
    int rows,
    int D,
    float eps,
    cudaStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    mg_centered_rmsnorm_residual_add_kernel<<<dim3(rows), dim3(256), 0, stream>>>(
        sub_out, w, residual, rows, D, eps);
}

void launch_mg_post_norm_res_pre_norm(
    const __nv_bfloat16* sub_out,
    const __nv_bfloat16* post_w,
    __nv_bfloat16* residual,
    const __nv_bfloat16* next_w,
    __nv_bfloat16* next_norm_out,
    int rows,
    int D,
    float post_eps,
    float next_eps,
    bool next_centered,
    cudaStream_t stream) {
    if (rows <= 0 || D <= 0) return;
    mg_post_norm_res_pre_norm_kernel<<<dim3(rows), dim3(256), 0, stream>>>(
        sub_out, post_w, residual, next_w, next_norm_out, rows, D, post_eps, next_eps, next_centered);
}

void launch_mg_nvfp4_gemv(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) {
        if (K <= 20480 && (K & 31) == 0) {
            const int warps_per_block = 8;
            const int threads = warps_per_block * 32;
            const int rows_per_block = warps_per_block * 4;
            dim3 grid((N + rows_per_block - 1) / rows_per_block);
            const size_t shmem = (size_t)K * sizeof(__half);
            mg_nvfp4_gemv_t1_smem_nr4_kernel<<<grid, dim3(threads), shmem, stream>>>(
                x, w_fp4, w_sc, global_scale, y, N, K);
            return;
        }
        const int warps_per_block = 4;
        const int threads = warps_per_block * 32;
        const int rows_per_block = warps_per_block * 2;
        dim3 grid((N + rows_per_block - 1) / rows_per_block);
        mg_nvfp4_gemv_t1_nr2_kernel<<<grid, dim3(threads), 0, stream>>>(
            x, w_fp4, w_sc, global_scale, y, N, K);
        return;
    }
    if (M <= 16 && (K & 127) == 0) {
        launch_mg_nvfp4_bf16_tc_gemm(x, w_fp4, w_sc, global_scale, y, M, N, K, stream);
        return;
    }
    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    dim3 grid((N + warps_per_block - 1) / warps_per_block);
    if (M <= 2) {
        mg_nvfp4_gemv_multi_m_kernel<2><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else if (M <= 4) {
        mg_nvfp4_gemv_multi_m_kernel<4><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else if (M <= 8) {
        mg_nvfp4_gemv_multi_m_kernel<8><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else if (M <= 16) {
        mg_nvfp4_gemv_multi_m_kernel<16><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else {
        for (int m = 0; m < M; m += 16) {
            const int cur = (m + 16 <= M) ? 16 : (M - m);
            launch_mg_nvfp4_gemv(x + (size_t)m * (size_t)K, w_fp4, w_sc, global_scale,
                                 y + (size_t)m * (size_t)N, cur, N, K, stream);
        }
    }
}

void launch_mg_nvfp4_gemv_qkvg(
    const __nv_bfloat16* x,
    const uint8_t* wq_fp4, const uint8_t* wq_sc, float gsq, int Nq, __nv_bfloat16* yq,
    const uint8_t* wk_fp4, const uint8_t* wk_sc, float gsk, int Nk, __nv_bfloat16* yk,
    const uint8_t* wv_fp4, const uint8_t* wv_sc, float gsv, int Nv, __nv_bfloat16* yv,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg, int Ng, __nv_bfloat16* yg,
    int M,
    int K,
    cudaStream_t stream) {
    const int total_N = Nq + Nk + Nv + Ng;
    if (M <= 0 || total_N <= 0 || K <= 0) return;
    if (M == 1 && K <= 20480 && (K & 31) == 0) {
        const int warps_per_block = 8;
        const int threads = warps_per_block * 32;
        const int rows_per_block = warps_per_block * 4;
        dim3 grid((total_N + rows_per_block - 1) / rows_per_block);
        const size_t shmem = (size_t)K * sizeof(__half);
        mg_nvfp4_gemv_qkvg_t1_nr2_kernel<<<grid, dim3(threads), shmem, stream>>>(
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg, K);
        return;
    }
    if (M >= 2 && M <= 16 && (K & 127) == 0) {
        constexpr int BN = 32;
        const int bq = (Nq + BN - 1) / BN;
        const int bk = (Nk + BN - 1) / BN;
        const int bv = (Nv + BN - 1) / BN;
        const int bg = (Ng + BN - 1) / BN;
        dim3 grid(bq + bk + bv + bg);
        mg_nvfp4_qkvg_tc_gemm_kernel<<<grid, dim3(128), 0, stream>>>(
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg,
            bq, bk, bv, M, K);
        return;
    }
    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    dim3 grid((total_N + warps_per_block - 1) / warps_per_block);
    auto run_multi = [&](auto tag) {
        constexpr int BM = decltype(tag)::value;
        mg_nvfp4_gemv_qkvg_multi_m_kernel<BM><<<grid, dim3(threads), 0, stream>>>(
            x, wq_fp4, wq_sc, gsq, Nq, yq,
            wk_fp4, wk_sc, gsk, Nk, yk,
            wv_fp4, wv_sc, gsv, Nv, yv,
            wg_fp4, wg_sc, gsg, Ng, yg, M, K);
    };
    if (M <= 2) {
        run_multi(std::integral_constant<int, 2>{});
    } else if (M <= 4) {
        run_multi(std::integral_constant<int, 4>{});
    } else if (M <= 8) {
        run_multi(std::integral_constant<int, 8>{});
    } else if (M <= 16) {
        run_multi(std::integral_constant<int, 16>{});
    } else {
        for (int m = 0; m < M; m += 16) {
            const int cur = (m + 16 <= M) ? 16 : (M - m);
            launch_mg_nvfp4_gemv_qkvg(
                x + (size_t)m * (size_t)K,
                wq_fp4, wq_sc, gsq, Nq, yq + (size_t)m * (size_t)Nq,
                wk_fp4, wk_sc, gsk, Nk, yk + (size_t)m * (size_t)Nk,
                wv_fp4, wv_sc, gsv, Nv, yv + (size_t)m * (size_t)Nv,
                wg_fp4, wg_sc, gsg, Ng, yg + (size_t)m * (size_t)Ng,
                cur, K, stream);
        }
    }
}

void launch_mg_nvfp4_gate_up_swiglu(
    const __nv_bfloat16* x,
    const uint8_t* wg_fp4, const uint8_t* wg_sc, float gsg,
    const uint8_t* wu_fp4, const uint8_t* wu_sc, float gsu,
    __nv_bfloat16* out,
    int M,
    int inter,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || inter <= 0 || K <= 0) return;
    if (M == 1 && K <= 20480 && (K & 31) == 0) {
        const int warps_per_block = 8;
        const int threads = warps_per_block * 32;
        const int rows_per_block = warps_per_block * 2;
        dim3 grid((inter + rows_per_block - 1) / rows_per_block);
        const size_t shmem = (size_t)K * sizeof(__half);
        mg_nvfp4_gate_up_swiglu_t1_kernel<<<grid, dim3(threads), shmem, stream>>>(
            x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, inter, K);
        return;
    }
    if (M >= 2 && M <= 16 && (K & 127) == 0) {
        constexpr int BN = 32;
        dim3 grid((inter + BN - 1) / BN);
        mg_nvfp4_gate_up_swiglu_tc_kernel<<<grid, dim3(128), 0, stream>>>(
            x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
        return;
    }
    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    dim3 grid((inter + warps_per_block - 1) / warps_per_block);
    if (M <= 2) {
        mg_nvfp4_gate_up_swiglu_multi_m_kernel<2><<<grid, dim3(threads), 0, stream>>>(x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
    } else if (M <= 4) {
        mg_nvfp4_gate_up_swiglu_multi_m_kernel<4><<<grid, dim3(threads), 0, stream>>>(x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
    } else if (M <= 8) {
        mg_nvfp4_gate_up_swiglu_multi_m_kernel<8><<<grid, dim3(threads), 0, stream>>>(x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
    } else if (M <= 16) {
        mg_nvfp4_gate_up_swiglu_multi_m_kernel<16><<<grid, dim3(threads), 0, stream>>>(x, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu, out, M, inter, K);
    } else {
        for (int m = 0; m < M; m += 16) {
            const int cur = (m + 16 <= M) ? 16 : (M - m);
            launch_mg_nvfp4_gate_up_swiglu(
                x + (size_t)m * (size_t)K, wg_fp4, wg_sc, gsg, wu_fp4, wu_sc, gsu,
                out + (size_t)m * (size_t)inter, cur, inter, K, stream);
        }
    }
}

void launch_mg_swiglu(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    __nv_bfloat16* out,
    int n,
    cudaStream_t stream) {
    if (n <= 0) return;
    mg_swiglu_kernel<<<dim3((n + 255) / 256), dim3(256), 0, stream>>>(
        gate, up, out, n);
}

void launch_mg_qk_norm_rope_kv_write(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_cache,
    __nv_bfloat16* v_cache,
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
    cudaStream_t stream) {
    if (T <= 0) return;
    dim3 grid(Hq + Hkv, T);
    const size_t shmem = (size_t)HD * sizeof(float);
    mg_qk_norm_rope_kv_write_kernel<<<grid, dim3(128), shmem, stream>>>(
        q, k_in, v_in, k_cache, v_cache, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor);
}

void launch_mg_qk_norm_rope_kv_write_batch(
    __nv_bfloat16* q,
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    float rope_theta,
    float eps,
    float qk_scale_factor,
    cudaStream_t stream) {
    if (B <= 0) return;
    dim3 grid(Hq + Hkv, B);
    const size_t shmem = (size_t)HD * sizeof(float);
    mg_qk_norm_rope_kv_write_batch_kernel<<<grid, dim3(128), shmem, stream>>>(
        q, k_in, v_in, d_k_caches, d_v_caches, d_positions,
        B, Hq, Hkv, HD, kv_cap, rope_theta, eps, qk_scale_factor);
}

__global__ void mg_attn_gated_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    __nv_bfloat16* __restrict__ out,
    int start_pos,
    int T,
    int Hq,
    int Hkv,
    int kv_cap,
    int sliding_window) {
    constexpr int HD = 128;
    constexpr int BQ = 64;
    constexpr int BK = 16;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid_g = lane & 3;
    const int h = blockIdx.x;
    const int q_base = blockIdx.y * BQ;
    const int kv_head = h / (Hq / Hkv);
    const float scale = rsqrtf((float)HD);

    __shared__ __align__(16) __nv_bfloat16 sh_q[BQ][HD];
    __shared__ __align__(16) __nv_bfloat16 sh_k[BK][HD];
    __shared__ __align__(16) __nv_bfloat16 sh_v[BK][HD];

    for (int idx = threadIdx.x; idx < BQ * (HD / 8); idx += blockDim.x) {
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const int qt = q_base + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (qt < T) {
            v = *reinterpret_cast<const uint4*>(
                q + ((size_t)qt * (size_t)Hq + (size_t)h) * (size_t)HD + (size_t)c8);
        }
        *reinterpret_cast<uint4*>(&sh_q[r][c8]) = v;
    }

    const int max_t = (q_base + BQ - 1 < T) ? (q_base + BQ - 1) : (T - 1);
    const int min_pos = start_pos + q_base;
    const int max_pos = start_pos + max_t;
    const int k_begin = (sliding_window > 0 && min_pos >= sliding_window) ? (min_pos - sliding_window + 1) : 0;
    const int k_limit = max_pos + 1;

    const int qt0 = q_base + wid * 16 + group;
    const int qt1 = qt0 + 8;
    const int pos0 = start_pos + qt0;
    const int pos1 = start_pos + qt1;
    const int ks0 = (sliding_window > 0 && pos0 >= sliding_window) ? (pos0 - sliding_window + 1) : 0;
    const int ks1 = (sliding_window > 0 && pos1 >= sliding_window) ? (pos1 - sliding_window + 1) : 0;

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    for (int kb = k_begin; kb < k_limit; kb += BK) {
        const int tile_len = (kb + BK <= k_limit) ? BK : (k_limit - kb);
        for (int idx = threadIdx.x; idx < BK * (HD / 8); idx += blockDim.x) {
            const int tk = idx >> 4;
            const int c8 = (idx & 15) << 3;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (tk < tile_len) {
                const int slot_k = (kb + tk) % kv_cap;
                const size_t base = ((size_t)slot_k * (size_t)Hkv + (size_t)kv_head) * (size_t)HD + (size_t)c8;
                kv = *reinterpret_cast<const uint4*>(k_cache + base);
                vv = *reinterpret_cast<const uint4*>(v_cache + base);
            }
            *reinterpret_cast<uint4*>(&sh_k[tk][c8]) = kv;
            *reinterpret_cast<uint4*>(&sh_v[tk][c8]) = vv;
        }
        __syncthreads();

        if (q_base + wid * 16 < T && kb <= start_pos + ((q_base + wid * 16 + 15 < T) ? (q_base + wid * 16 + 15) : (T - 1))) {
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int rq0 = wid * 16 + group;
            const int rq1 = rq0 + 8;

            #pragma unroll
            for (int d0 = 0; d0 < HD; d0 += 16) {
                uint32_t a[4];
                a[0] = *reinterpret_cast<const uint32_t*>(&sh_q[rq0][d0 + tid_g * 2]);
                a[1] = *reinterpret_cast<const uint32_t*>(&sh_q[rq1][d0 + tid_g * 2]);
                a[2] = *reinterpret_cast<const uint32_t*>(&sh_q[rq0][d0 + tid_g * 2 + 8]);
                a[3] = *reinterpret_cast<const uint32_t*>(&sh_q[rq1][d0 + tid_g * 2 + 8]);

                uint32_t bk0[2], bk1[2];
                bk0[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2]);
                bk0[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group][d0 + tid_g * 2 + 8]);
                bk1[0] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2]);
                bk1[1] = *reinterpret_cast<const uint32_t*>(&sh_k[group + 8][d0 + tid_g * 2 + 8]);

                mg_mma_m16n8k16_bf16(s0, a, bk0, s0);
                mg_mma_m16n8k16_bf16(s1, a, bk1, s1);
            }

            const int k_col0 = kb + tid_g * 2;
            const int k_col1 = k_col0 + 1;
            const int k_col2 = k_col0 + 8;
            const int k_col3 = k_col0 + 9;

            s0[0] = (qt0 < T && k_col0 < kb + tile_len && k_col0 <= pos0 && k_col0 >= ks0) ? (s0[0] * scale) : -FLT_MAX;
            s0[1] = (qt0 < T && k_col1 < kb + tile_len && k_col1 <= pos0 && k_col1 >= ks0) ? (s0[1] * scale) : -FLT_MAX;
            s1[0] = (qt0 < T && k_col2 < kb + tile_len && k_col2 <= pos0 && k_col2 >= ks0) ? (s1[0] * scale) : -FLT_MAX;
            s1[1] = (qt0 < T && k_col3 < kb + tile_len && k_col3 <= pos0 && k_col3 >= ks0) ? (s1[1] * scale) : -FLT_MAX;

            s0[2] = (qt1 < T && k_col0 < kb + tile_len && k_col0 <= pos1 && k_col0 >= ks1) ? (s0[2] * scale) : -FLT_MAX;
            s0[3] = (qt1 < T && k_col1 < kb + tile_len && k_col1 <= pos1 && k_col1 >= ks1) ? (s0[3] * scale) : -FLT_MAX;
            s1[2] = (qt1 < T && k_col2 < kb + tile_len && k_col2 <= pos1 && k_col2 >= ks1) ? (s1[2] * scale) : -FLT_MAX;
            s1[3] = (qt1 < T && k_col3 < kb + tile_len && k_col3 <= pos1 && k_col3 >= ks1) ? (s1[3] * scale) : -FLT_MAX;

            float rm0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xFFFFFFFFu, rm0, 2));

            float rm1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xFFFFFFFFu, rm1, 2));

            const float m0_new = fmaxf(m0, rm0);
            const float m1_new = fmaxf(m1, rm1);
            const float alpha0 = (m0_new > -1e30f && m0 > -1e30f) ? expf(m0 - m0_new) : 0.0f;
            const float alpha1 = (m1_new > -1e30f && m1 > -1e30f) ? expf(m1 - m1_new) : 0.0f;

            const float p00 = (s0[0] > -1e30f) ? expf(s0[0] - m0_new) : 0.0f;
            const float p01 = (s0[1] > -1e30f) ? expf(s0[1] - m0_new) : 0.0f;
            const float p02 = (s1[0] > -1e30f) ? expf(s1[0] - m0_new) : 0.0f;
            const float p03 = (s1[1] > -1e30f) ? expf(s1[1] - m0_new) : 0.0f;

            const float p10 = (s0[2] > -1e30f) ? expf(s0[2] - m1_new) : 0.0f;
            const float p11 = (s0[3] > -1e30f) ? expf(s0[3] - m1_new) : 0.0f;
            const float p12 = (s1[2] > -1e30f) ? expf(s1[2] - m1_new) : 0.0f;
            const float p13 = (s1[3] > -1e30f) ? expf(s1[3] - m1_new) : 0.0f;

            float ps0 = p00 + p01 + p02 + p03;
            ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 1);
            ps0 += __shfl_xor_sync(0xFFFFFFFFu, ps0, 2);

            float ps1 = p10 + p11 + p12 + p13;
            ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 1);
            ps1 += __shfl_xor_sync(0xFFFFFFFFu, ps1, 2);

            l0 = l0 * alpha0 + ps0;
            l1 = l1 * alpha1 + ps1;
            m0 = m0_new;
            m1 = m1_new;

            uint32_t pa[4];
            pa[0] = mg_pack_bf16x2(p00, p01);
            pa[1] = mg_pack_bf16x2(p10, p11);
            pa[2] = mg_pack_bf16x2(p02, p03);
            pa[3] = mg_pack_bf16x2(p12, p13);

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0;
                o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1;
                o_acc[dt][3] *= alpha1;
                const int d = dt * 8 + group;
                uint16_t v0, v1, v2, v3;
                __builtin_memcpy(&v0, &sh_v[tid_g * 2][d], 2);
                __builtin_memcpy(&v1, &sh_v[tid_g * 2 + 1][d], 2);
                __builtin_memcpy(&v2, &sh_v[tid_g * 2 + 8][d], 2);
                __builtin_memcpy(&v3, &sh_v[tid_g * 2 + 9][d], 2);
                uint32_t vb[2];
                vb[0] = (uint32_t)v0 | ((uint32_t)v1 << 16);
                vb[1] = (uint32_t)v2 | ((uint32_t)v3 << 16);
                mg_mma_m16n8k16_bf16(o_acc[dt], pa, vb, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const size_t off0 = ((size_t)qt0 * (size_t)Hq + (size_t)h) * (size_t)HD;
    const size_t off1 = ((size_t)qt1 * (size_t)Hq + (size_t)h) * (size_t)HD;

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        const int d0 = dt * 8 + tid_g * 2;
        if (qt0 < T) {
            const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate + off0 + d0);
            const float2 gf = mg_bf16x2_u32_to_f32x2(gv);
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            *reinterpret_cast<uint32_t*>(out + off0 + d0) =
                mg_pack_bf16x2((o_acc[dt][0] * inv_l0) * sig0, (o_acc[dt][1] * inv_l0) * sig1);
        }
        if (qt1 < T) {
            const uint32_t gv = *reinterpret_cast<const uint32_t*>(gate + off1 + d0);
            const float2 gf = mg_bf16x2_u32_to_f32x2(gv);
            const float sig0 = 1.0f / (1.0f + expf(-gf.x));
            const float sig1 = 1.0f / (1.0f + expf(-gf.y));
            *reinterpret_cast<uint32_t*>(out + off1 + d0) =
                mg_pack_bf16x2((o_acc[dt][2] * inv_l1) * sig0, (o_acc[dt][3] * inv_l1) * sig1);
        }
    }
}

void launch_mg_attn_gated(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    const __nv_bfloat16* k_cache,
    const __nv_bfloat16* v_cache,
    __nv_bfloat16* out,
    const int32_t* d_start_pos,
    int start_pos_fallback,
    int T,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream) {
    if (T <= 0) return;
    if (T >= 32 && HD == 128 && d_start_pos == nullptr) {
        dim3 grid(Hq, (T + 63) / 64);
        mg_attn_gated_prefill_tc_kernel<<<grid, dim3(128), 0, stream>>>(
            q, gate, k_cache, v_cache, out, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window);
        return;
    }
    if (T > 16 && HD == 128) {
        const int nwarps = 8;
        dim3 grid(Hq, (T + nwarps - 1) / nwarps);
        mg_attn_gated_prefill_tiled_kernel<<<grid, dim3(nwarps * 32), 0, stream>>>(
            q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback, T, Hq, Hkv, kv_cap, sliding_window);
        return;
    }
    const int nwarps = 8;
    const size_t shmem = ((size_t)HD + (size_t)nwarps * 2u + (size_t)nwarps * (size_t)HD) * sizeof(float);
    dim3 grid(Hq, T);
    mg_attn_gated_kernel<<<grid, dim3(nwarps * 32), shmem, stream>>>(
        q, gate, k_cache, v_cache, out, d_start_pos, start_pos_fallback,
        T, Hq, Hkv, HD, kv_cap, sliding_window);
}

void launch_mg_attn_gated_batch(
    const __nv_bfloat16* q,
    const __nv_bfloat16* gate,
    __nv_bfloat16* const* d_k_caches,
    __nv_bfloat16* const* d_v_caches,
    __nv_bfloat16* out,
    const int32_t* d_positions,
    int B,
    int Hq,
    int Hkv,
    int HD,
    int kv_cap,
    int sliding_window,
    cudaStream_t stream) {
    if (B <= 0) return;
    const int nwarps = 4;
    const size_t shmem = ((size_t)HD + (size_t)nwarps * 2u + (size_t)nwarps * (size_t)HD) * sizeof(float);
    dim3 grid(Hq, B);
    mg_attn_gated_batch_kernel<<<grid, dim3(nwarps * 32), shmem, stream>>>(
        q, gate, d_k_caches, d_v_caches, out, d_positions,
        B, Hq, Hkv, HD, kv_cap, sliding_window);
}

void launch_mg_nvfp4_lm_head_softcap(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    float output_multiplier,
    float softcap,
    float* logits_out,
    int M,
    int V,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || V <= 0 || K <= 0) return;
    if (M == 1 && K <= 20480 && (K & 31) == 0) {
        const int warps_per_block = 8;
        const int threads = warps_per_block * 32;
        const int rows_per_block = warps_per_block * 4;
        dim3 grid((V + rows_per_block - 1) / rows_per_block);
        const size_t shmem = (size_t)K * sizeof(__half);
        mg_nvfp4_lm_head_softcap_t1_nr2_kernel<<<grid, dim3(threads), shmem, stream>>>(
            x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, V, K);
        return;
    }
    if (M >= 2 && M <= 16 && (K & 127) == 0) {
        constexpr int BN = 32;
        dim3 grid((V + BN - 1) / BN);
        mg_nvfp4_lm_head_softcap_tc_kernel<<<grid, dim3(128), 0, stream>>>(
            x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
        return;
    }
    const int warps_per_block = 4;
    const int threads = warps_per_block * 32;
    dim3 grid((V + warps_per_block - 1) / warps_per_block);
    if (M <= 2) {
        mg_nvfp4_lm_head_softcap_multi_m_kernel<2><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
    } else if (M <= 4) {
        mg_nvfp4_lm_head_softcap_multi_m_kernel<4><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
    } else if (M <= 8) {
        mg_nvfp4_lm_head_softcap_multi_m_kernel<8><<<grid, dim3(threads), 0, stream>>>(x, w_fp4, w_sc, global_scale, output_multiplier, softcap, logits_out, M, V, K);
    } else {
        for (int m = 0; m < M; m += 8) {
            const int cur = (m + 8 <= M) ? 8 : (M - m);
            launch_mg_nvfp4_lm_head_softcap(
                x + (size_t)m * (size_t)K, w_fp4, w_sc, global_scale, output_multiplier, softcap,
                logits_out + (size_t)m * (size_t)V, cur, V, K, stream);
        }
    }
}

void launch_mg_dequant_nvfp4_to_bf16(
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* dst_bf16,
    int N,
    int K,
    cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int64_t total_pairs = (int64_t)N * (int64_t)(K >> 5);
    if (total_pairs <= 0) return;
    const int threads = 256;
    const int blocks = (int)((total_pairs + threads - 1) / threads);
    mg_dequant_nvfp4_to_bf16_kernel<<<dim3(blocks), dim3(threads), 0, stream>>>(
        w_fp4, w_sc, global_scale, dst_bf16, total_pairs);
}

void launch_mg_nvfp4_bf16_tc_gemm(
    const __nv_bfloat16* x,
    const uint8_t* w_fp4,
    const uint8_t* w_sc,
    float global_scale,
    __nv_bfloat16* y,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K & 127) != 0) {
        launch_mg_nvfp4_gemv(x, w_fp4, w_sc, global_scale, y, M, N, K, stream);
        return;
    }
    if (M <= 16) {
        constexpr int BM = 16;
        constexpr int BN_WARPS = 4;
        constexpr int N_TILES = 1;
        constexpr int BN = BN_WARPS * N_TILES * 8;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        mg_nvfp4_bf16_tc_gemm_kernel<BM, BN_WARPS, N_TILES><<<grid, dim3(BN_WARPS * 32), 0, stream>>>(
            x, w_fp4, w_sc, global_scale, y, M, N, K);
    } else {
        constexpr int BM = 64;
        constexpr int BN_WARPS = 2;
        constexpr int N_TILES = 4;
        constexpr int BN = BN_WARPS * N_TILES * 8;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        mg_nvfp4_bf16_tc_gemm_kernel<BM, BN_WARPS, N_TILES><<<grid, dim3((BM / 16) * BN_WARPS * 32), 0, stream>>>(
            x, w_fp4, w_sc, global_scale, y, M, N, K);
    }
}

void launch_mg_argmax_f32(
    const float* logits,
    int B,
    int V,
    int32_t* d_out_ids,
    cudaStream_t stream) {
    if (B <= 0 || V <= 0) return;
    mg_argmax_f32_kernel<<<dim3(B), dim3(256), 0, stream>>>(
        logits, B, V, d_out_ids);
}

namespace {

__device__ __forceinline__ size_t mg_nvfp4_swizzle_idx(int row, int col, int K_s_pad) {
    const int tm = row >> 7;
    const int tk = col >> 2;
    const int m_in = row & 127;
    const int k_in = col & 3;
    return ((size_t)tm * (size_t)(K_s_pad >> 2) + (size_t)tk) * 512u
         + (size_t)(m_in & 31) * 16u + (size_t)(m_in >> 5) * 4u + (size_t)k_in;
}

__global__ void mg_swizzle_nvfp4_scales_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N,
    int K_s) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)N * (int64_t)K_s;
    if (idx >= total) return;
    const int row = (int)(idx / K_s);
    const int col = (int)(idx % K_s);
    dst[mg_nvfp4_swizzle_idx(row, col, K_s)] = src[idx];
}

__global__ void mg_quant_bf16_to_nvfp4_swiz_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int K) {
    const int K_s = K >> 4;
    const int m = blockIdx.y;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_s_pad || blk >= K_s) return;

    if (m >= M) {
        if (m < M_pad) {
            uint8_t* dst_u8 = out_fp4 + (size_t)m * (size_t)(K >> 1) + (size_t)blk * 8u;
            *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0u, 0u);
        }
        out_sc_swiz[mg_nvfp4_swizzle_idx(m, blk, K_s)] = 0u;
        return;
    }

    const uint4* row4 = reinterpret_cast<const uint4*>(x + (size_t)m * (size_t)K + (size_t)blk * 16u);
    const uint4 r0 = row4[0];
    const uint4 r1 = row4[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(p0[i]);
        const float2 f1 = __bfloat1622float2(p1[i]);
        vals[2 * i + 0] = f0.x;
        vals[2 * i + 1] = f0.y;
        vals[8 + 2 * i + 0] = f1.x;
        vals[8 + 2 * i + 1] = f1.y;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
    uint8_t s_u8 = 0u;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        const float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
        s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
        if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
        const float s_real = mg_e4m3(s_u8);
        if (s_real > 0.0f) inv_s = 1.0f / s_real;
    }
    out_sc_swiz[mg_nvfp4_swizzle_idx(m, blk, K_s)] = s_u8;
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * p] * inv_s, vals[2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * p] * inv_s, vals[8 + 2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        w0 |= (b0 << (p * 8));
        w1 |= (b1 << (p * 8));
    }
    uint8_t* dst_u8 = out_fp4 + (size_t)m * (size_t)(K >> 1) + (size_t)blk * 8u;
    *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
}

__global__ void mg_swiglu_quant_nvfp4_swiz_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I) {
    const int K_s = I >> 4;
    const int m = blockIdx.y;
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M_s_pad || blk >= K_s) return;

    if (m >= M) {
        if (m < M_pad) {
            uint8_t* dst_u8 = out_fp4 + (size_t)m * (size_t)(I >> 1) + (size_t)blk * 8u;
            *reinterpret_cast<uint2*>(dst_u8) = make_uint2(0u, 0u);
        }
        out_sc_swiz[mg_nvfp4_swizzle_idx(m, blk, K_s)] = 0u;
        return;
    }

    const size_t off = (size_t)m * (size_t)I + (size_t)blk * 16u;
    const uint4* g4 = reinterpret_cast<const uint4*>(gate + off);
    const uint4* u4 = reinterpret_cast<const uint4*>(up + off);
    const uint4 gr0 = g4[0], gr1 = g4[1];
    const uint4 ur0 = u4[0], ur1 = u4[1];
    const __nv_bfloat162* gp0 = reinterpret_cast<const __nv_bfloat162*>(&gr0);
    const __nv_bfloat162* gp1 = reinterpret_cast<const __nv_bfloat162*>(&gr1);
    const __nv_bfloat162* up0 = reinterpret_cast<const __nv_bfloat162*>(&ur0);
    const __nv_bfloat162* up1 = reinterpret_cast<const __nv_bfloat162*>(&ur1);
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 gf0 = __bfloat1622float2(gp0[i]);
        const float2 uf0 = __bfloat1622float2(up0[i]);
        const float2 gf1 = __bfloat1622float2(gp1[i]);
        const float2 uf1 = __bfloat1622float2(up1[i]);
        const float y0 = (gf0.x / (1.0f + __expf(-gf0.x))) * uf0.x;
        const float y1 = (gf0.y / (1.0f + __expf(-gf0.y))) * uf0.y;
        const float y2 = (gf1.x / (1.0f + __expf(-gf1.x))) * uf1.x;
        const float y3 = (gf1.y / (1.0f + __expf(-gf1.y))) * uf1.y;
        vals[2 * i + 0] = y0;
        vals[2 * i + 1] = y1;
        vals[8 + 2 * i + 0] = y2;
        vals[8 + 2 * i + 1] = y3;
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    }
    uint8_t s_u8 = 0u;
    float inv_s = 0.0f;
    if (bmax > 0.0f) {
        const float sc = fminf(448.0f, bmax * (1.0f / 6.0f));
        s_u8 = (uint8_t)__nv_cvt_float_to_fp8(sc, __NV_SATFINITE, __NV_E4M3);
        if (s_u8 == 0u && bmax > 1e-6f) s_u8 = 1u;
        const float s_real = mg_e4m3(s_u8);
        if (s_real > 0.0f) inv_s = 1.0f / s_real;
    }
    out_sc_swiz[mg_nvfp4_swizzle_idx(m, blk, K_s)] = s_u8;
    uint32_t w0 = 0u, w1 = 0u;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[2 * p] * inv_s, vals[2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(
            make_float2(vals[8 + 2 * p] * inv_s, vals[8 + 2 * p + 1] * inv_s), __NV_E2M1, cudaRoundNearest);
        w0 |= (b0 << (p * 8));
        w1 |= (b1 << (p * 8));
    }
    uint8_t* dst_u8 = out_fp4 + (size_t)m * (size_t)(I >> 1) + (size_t)blk * 8u;
    *reinterpret_cast<uint2*>(dst_u8) = make_uint2(w0, w1);
}

}

void launch_mg_swizzle_nvfp4_scales(
    const uint8_t* src,
    uint8_t* dst,
    int N,
    int K_s,
    cudaStream_t stream) {
    if (N <= 0 || K_s <= 0) return;
    const int64_t total = (int64_t)N * (int64_t)K_s;
    mg_swizzle_nvfp4_scales_kernel<<<dim3((unsigned)((total + 255) / 256)), 256, 0, stream>>>(src, dst, N, K_s);
}

void launch_mg_quant_bf16_to_nvfp4_swiz(
    const __nv_bfloat16* x,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int K,
    cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    const int K_s = K >> 4;
    mg_quant_bf16_to_nvfp4_swiz_kernel<<<dim3((unsigned)((K_s + 127) / 128), (unsigned)M_s_pad), 128, 0, stream>>>(
        x, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, K);
}

void launch_mg_swiglu_quant_nvfp4_swiz(
    const __nv_bfloat16* gate,
    const __nv_bfloat16* up,
    uint8_t* out_fp4,
    uint8_t* out_sc_swiz,
    int M,
    int M_pad,
    int M_s_pad,
    int I,
    cudaStream_t stream) {
    if (M <= 0 || I <= 0) return;
    const int K_s = I >> 4;
    mg_swiglu_quant_nvfp4_swiz_kernel<<<dim3((unsigned)((K_s + 127) / 128), (unsigned)M_s_pad), 128, 0, stream>>>(
        gate, up, out_fp4, out_sc_swiz, M, M_pad, M_s_pad, I);
}

}
