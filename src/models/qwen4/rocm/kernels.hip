#include "models/qwen4/rocm/kernels.hpp"
#include "models/qwen4/rocm/nvfp4_gfx11.hpp"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ink {

__device__ __forceinline__ int q4_min(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int q4_max(int a, int b) { return a > b ? a : b; }

__device__ __forceinline__ float2 q4_bf16x2_u32_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t q4_f32x2_to_bf16x2_u32(float a, float b) {
#if defined(__gfx950__)
    uint32_t res;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(res) : "v"(a), "v"(b));
    return res;
#else
    uint32_t ua = __float_as_uint(a);
    uint32_t ub = __float_as_uint(b);
    uint32_t ra = (ua + 0x7FFFu + ((ua >> 16) & 1u)) >> 16;
    uint32_t rb = (ub + 0x7FFFu + ((ub >> 16) & 1u)) & 0xFFFF0000u;
    return ra | rb;
#endif
}

// Pure-register branchless OCP FP8 E4M3 -> FP32 (zero global/constant memory loads!)
__device__ __forceinline__ float q4_fp8_e4m3_to_f32(uint8_t b) {
#if defined(__gfx950__)
    return ((b & 0x7Fu) == 0x7Fu) ? 0.0f : __builtin_amdgcn_cvt_f32_fp8((uint32_t)b, 0);
#else
    uint32_t u = (uint32_t)b;
    uint32_t ab = u & 0x7Fu;
    uint32_t sign = (u & 0x80u) << 24;
    uint32_t norm = (ab << 20) + 0x3C000000u;
    float sub = __uint_as_float((ab << 20) + 0x3C800000u) - 0.015625f;
    uint32_t mag = (ab < 8u) ? __float_as_uint(sub) : norm;
    mag = (ab == 0x7Fu) ? 0u : mag;
    return __uint_as_float(sign | mag);
#endif
}

__device__ __forceinline__ float q4_e2m1_to_f32(uint32_t n) {
    uint32_t mag = n & 7u;
    uint32_t sign = (n & 8u) << 28;
    uint32_t bits = (mag == 0u) ? 0u
                  : (mag == 1u) ? 0x3F000000u
                  : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(sign | bits);
}

// Pure-register branchless E2M1 FP4 unpack (zero global/constant memory loads!)
__device__ __forceinline__ float q4_init_e2m1_lut() {
    return 0.0f;
}

__device__ __forceinline__ float q4_e2m1_shfl(float /*lut*/, uint32_t nibble) {
    return q4_e2m1_to_f32(nibble);
}

typedef short q4_bf16x4_t __attribute__((ext_vector_type(4)));
typedef float q4_f32x4_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ short q4_f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t r = (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    return (short)(uint16_t)r;
}

__device__ __forceinline__ q4_bf16x4_t q4_unpack4_e2m1_bf16(uint16_t packed2, float sc) {
    q4_bf16x4_t out;
    out[0] = q4_f32_to_bf16_bits(q4_e2m1_to_f32((uint32_t)packed2) * sc);
    out[1] = q4_f32_to_bf16_bits(q4_e2m1_to_f32((uint32_t)packed2 >> 4) * sc);
    out[2] = q4_f32_to_bf16_bits(q4_e2m1_to_f32((uint32_t)packed2 >> 8) * sc);
    out[3] = q4_f32_to_bf16_bits(q4_e2m1_to_f32((uint32_t)packed2 >> 12) * sc);
    return out;
}

__device__ __forceinline__ float q4_dot16_e2m1_shfl(
    float lut, uint32_t w0, uint32_t w1, uint4 xv0, uint4 xv1) {
    float acc = 0.0f;
    float2 f0 = q4_bf16x2_u32_to_f32x2(xv0.x);
    acc = fmaf(f0.x, q4_e2m1_shfl(lut, w0), acc);
    acc = fmaf(f0.y, q4_e2m1_shfl(lut, w0 >> 4), acc);
    float2 f1 = q4_bf16x2_u32_to_f32x2(xv0.y);
    acc = fmaf(f1.x, q4_e2m1_shfl(lut, w0 >> 8), acc);
    acc = fmaf(f1.y, q4_e2m1_shfl(lut, w0 >> 12), acc);
    float2 f2 = q4_bf16x2_u32_to_f32x2(xv0.z);
    acc = fmaf(f2.x, q4_e2m1_shfl(lut, w0 >> 16), acc);
    acc = fmaf(f2.y, q4_e2m1_shfl(lut, w0 >> 20), acc);
    float2 f3 = q4_bf16x2_u32_to_f32x2(xv0.w);
    acc = fmaf(f3.x, q4_e2m1_shfl(lut, w0 >> 24), acc);
    acc = fmaf(f3.y, q4_e2m1_shfl(lut, w0 >> 28), acc);

    float2 f4 = q4_bf16x2_u32_to_f32x2(xv1.x);
    acc = fmaf(f4.x, q4_e2m1_shfl(lut, w1), acc);
    acc = fmaf(f4.y, q4_e2m1_shfl(lut, w1 >> 4), acc);
    float2 f5 = q4_bf16x2_u32_to_f32x2(xv1.y);
    acc = fmaf(f5.x, q4_e2m1_shfl(lut, w1 >> 8), acc);
    acc = fmaf(f5.y, q4_e2m1_shfl(lut, w1 >> 12), acc);
    float2 f6 = q4_bf16x2_u32_to_f32x2(xv1.z);
    acc = fmaf(f6.x, q4_e2m1_shfl(lut, w1 >> 16), acc);
    acc = fmaf(f6.y, q4_e2m1_shfl(lut, w1 >> 20), acc);
    float2 f7 = q4_bf16x2_u32_to_f32x2(xv1.w);
    acc = fmaf(f7.x, q4_e2m1_shfl(lut, w1 >> 24), acc);
    acc = fmaf(f7.y, q4_e2m1_shfl(lut, w1 >> 28), acc);
    return acc;
}

typedef float q4_f32x2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float q4_dot16_e2m1_scaled(
    float lut, uint32_t w0, uint32_t w1, float sc, uint4 xv0, uint4 xv1) {
#if defined(__gfx950__)
    q4_f32x2_t acc = {0.0f, 0.0f};
    auto to_f32x2 = [](uint32_t x_u32) -> q4_f32x2_t {
        return {__uint_as_float((x_u32 & 0xFFFFu) << 16), __uint_as_float(x_u32 & 0xFFFF0000u)};
    };
    // Note: v_cvt_scalef32_pk_f32_fp4 applies only the E8M0 exponent of its scale arg; pass 1.0f and multiply by exact FP8 E4M3 scale sc once!
    acc += to_f32x2(xv0.x) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 0);
    acc += to_f32x2(xv0.y) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 1);
    acc += to_f32x2(xv0.z) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 2);
    acc += to_f32x2(xv0.w) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 3);
    acc += to_f32x2(xv1.x) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 0);
    acc += to_f32x2(xv1.y) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 1);
    acc += to_f32x2(xv1.z) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 2);
    acc += to_f32x2(xv1.w) * __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 3);
    return (acc[0] + acc[1]) * sc;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    (void)lut;
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    auto dot8_perm = [&](uint32_t w, uint4 xv, q4_f32x2_t& acc) {
        const uint32_t even = w & 0x07070707u;
        const uint32_t odd  = (w >> 4) & 0x07070707u;
        const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
        const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
        const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        const uint32_t e01 = __builtin_amdgcn_perm(he, le, 0x05010400u);
        const uint32_t e23 = __builtin_amdgcn_perm(he, le, 0x07030602u);
        const uint32_t o01 = __builtin_amdgcn_perm(ho, lo, 0x05010400u);
        const uint32_t o23 = __builtin_amdgcn_perm(ho, lo, 0x07030602u);
        const float2 fx0 = q4_bf16x2_u32_to_f32x2(xv.x);
        const float2 fx1 = q4_bf16x2_u32_to_f32x2(xv.y);
        const float2 fx2 = q4_bf16x2_u32_to_f32x2(xv.z);
        const float2 fx3 = q4_bf16x2_u32_to_f32x2(xv.w);
        const float2 fe01 = q4_bf16x2_u32_to_f32x2(e01);
        const float2 fo01 = q4_bf16x2_u32_to_f32x2(o01);
        const float2 fe23 = q4_bf16x2_u32_to_f32x2(e23);
        const float2 fo23 = q4_bf16x2_u32_to_f32x2(o23);
        acc[0] = fmaf(fx0.x, fe01.x, acc[0]);
        acc[1] = fmaf(fx0.y, fo01.x, acc[1]);
        acc[0] = fmaf(fx1.x, fe01.y, acc[0]);
        acc[1] = fmaf(fx1.y, fo01.y, acc[1]);
        acc[0] = fmaf(fx2.x, fe23.x, acc[0]);
        acc[1] = fmaf(fx2.y, fo23.x, acc[1]);
        acc[0] = fmaf(fx3.x, fe23.y, acc[0]);
        acc[1] = fmaf(fx3.y, fo23.y, acc[1]);
    };
    q4_f32x2_t acc = {0.0f, 0.0f};
    dot8_perm(w0, xv0, acc);
    dot8_perm(w1, xv1, acc);
    return (acc[0] + acc[1]) * sc;
#else
    return q4_dot16_e2m1_shfl(lut, w0, w1, xv0, xv1) * sc;
#endif
}

__device__ __forceinline__ void q4_unpack16_e2m1_scaled(
    uint32_t w0, uint32_t w1, float sc, q4_f32x2_t out[8]) {
#if defined(__gfx950__)
    out[0] = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 0) * sc;
    out[1] = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 1) * sc;
    out[2] = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 2) * sc;
    out[3] = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w0, 1.0f, 3) * sc;
    out[4] = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 0) * sc;
    out[5] = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 1) * sc;
    out[6] = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 2) * sc;
    out[7] = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w1, 1.0f, 3) * sc;
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
      defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
      defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    auto unpack8 = [&](uint32_t w, q4_f32x2_t* dst) {
        const uint32_t even = w & 0x07070707u;
        const uint32_t odd  = (w >> 4) & 0x07070707u;
        const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
        const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
        const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        const float2 fe01 = q4_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x05010400u));
        const float2 fo01 = q4_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x05010400u));
        const float2 fe23 = q4_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(he, le, 0x07030602u));
        const float2 fo23 = q4_bf16x2_u32_to_f32x2(__builtin_amdgcn_perm(ho, lo, 0x07030602u));
        dst[0] = q4_f32x2_t{fe01.x * sc, fo01.x * sc};
        dst[1] = q4_f32x2_t{fe01.y * sc, fo01.y * sc};
        dst[2] = q4_f32x2_t{fe23.x * sc, fo23.x * sc};
        dst[3] = q4_f32x2_t{fe23.y * sc, fo23.y * sc};
    };
    unpack8(w0, out);
    unpack8(w1, out + 4);
#else
    out[0] = q4_f32x2_t{q4_e2m1_to_f32(w0) * sc,        q4_e2m1_to_f32(w0 >> 4) * sc};
    out[1] = q4_f32x2_t{q4_e2m1_to_f32(w0 >> 8) * sc,   q4_e2m1_to_f32(w0 >> 12) * sc};
    out[2] = q4_f32x2_t{q4_e2m1_to_f32(w0 >> 16) * sc,  q4_e2m1_to_f32(w0 >> 20) * sc};
    out[3] = q4_f32x2_t{q4_e2m1_to_f32(w0 >> 24) * sc,  q4_e2m1_to_f32(w0 >> 28) * sc};
    out[4] = q4_f32x2_t{q4_e2m1_to_f32(w1) * sc,        q4_e2m1_to_f32(w1 >> 4) * sc};
    out[5] = q4_f32x2_t{q4_e2m1_to_f32(w1 >> 8) * sc,   q4_e2m1_to_f32(w1 >> 12) * sc};
    out[6] = q4_f32x2_t{q4_e2m1_to_f32(w1 >> 16) * sc,  q4_e2m1_to_f32(w1 >> 20) * sc};
    out[7] = q4_f32x2_t{q4_e2m1_to_f32(w1 >> 24) * sc,  q4_e2m1_to_f32(w1 >> 28) * sc};
#endif
}

__device__ __forceinline__ float q4_dot16_unpacked(const q4_f32x2_t w[8], uint4 xv0, uint4 xv1) {
    auto to_v2 = [](uint32_t u) -> q4_f32x2_t {
        return {__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u)};
    };
    q4_f32x2_t acc = w[0] * to_v2(xv0.x)
                   + w[1] * to_v2(xv0.y)
                   + w[2] * to_v2(xv0.z)
                   + w[3] * to_v2(xv0.w)
                   + w[4] * to_v2(xv1.x)
                   + w[5] * to_v2(xv1.y)
                   + w[6] * to_v2(xv1.z)
                   + w[7] * to_v2(xv1.w);
    return acc[0] + acc[1];
}

__device__ __forceinline__ float q4_dot8_u4(uint4 xv, uint4 wv);

__device__ __forceinline__ void q4_dequant16_e2m1_shfl(
    float lut, uint32_t w0, uint32_t w1, float sc, float* dst) {
    dst[0]  = q4_e2m1_shfl(lut, w0) * sc;
    dst[1]  = q4_e2m1_shfl(lut, w0 >> 4) * sc;
    dst[2]  = q4_e2m1_shfl(lut, w0 >> 8) * sc;
    dst[3]  = q4_e2m1_shfl(lut, w0 >> 12) * sc;
    dst[4]  = q4_e2m1_shfl(lut, w0 >> 16) * sc;
    dst[5]  = q4_e2m1_shfl(lut, w0 >> 20) * sc;
    dst[6]  = q4_e2m1_shfl(lut, w0 >> 24) * sc;
    dst[7]  = q4_e2m1_shfl(lut, w0 >> 28) * sc;
    dst[8]  = q4_e2m1_shfl(lut, w1) * sc;
    dst[9]  = q4_e2m1_shfl(lut, w1 >> 4) * sc;
    dst[10] = q4_e2m1_shfl(lut, w1 >> 8) * sc;
    dst[11] = q4_e2m1_shfl(lut, w1 >> 12) * sc;
    dst[12] = q4_e2m1_shfl(lut, w1 >> 16) * sc;
    dst[13] = q4_e2m1_shfl(lut, w1 >> 20) * sc;
    dst[14] = q4_e2m1_shfl(lut, w1 >> 24) * sc;
    dst[15] = q4_e2m1_shfl(lut, w1 >> 28) * sc;
}

__device__ __forceinline__ float q4_dot16_f32_bf16x16(
    const float* __restrict__ w, uint4 xv0, uint4 xv1) {
    float acc = 0.0f;
    float2 f0 = q4_bf16x2_u32_to_f32x2(xv0.x); acc = fmaf(f0.x, w[0],  acc); acc = fmaf(f0.y, w[1],  acc);
    float2 f1 = q4_bf16x2_u32_to_f32x2(xv0.y); acc = fmaf(f1.x, w[2],  acc); acc = fmaf(f1.y, w[3],  acc);
    float2 f2 = q4_bf16x2_u32_to_f32x2(xv0.z); acc = fmaf(f2.x, w[4],  acc); acc = fmaf(f2.y, w[5],  acc);
    float2 f3 = q4_bf16x2_u32_to_f32x2(xv0.w); acc = fmaf(f3.x, w[6],  acc); acc = fmaf(f3.y, w[7],  acc);
    float2 f4 = q4_bf16x2_u32_to_f32x2(xv1.x); acc = fmaf(f4.x, w[8],  acc); acc = fmaf(f4.y, w[9],  acc);
    float2 f5 = q4_bf16x2_u32_to_f32x2(xv1.y); acc = fmaf(f5.x, w[10], acc); acc = fmaf(f5.y, w[11], acc);
    float2 f6 = q4_bf16x2_u32_to_f32x2(xv1.z); acc = fmaf(f6.x, w[12], acc); acc = fmaf(f6.y, w[13], acc);
    float2 f7 = q4_bf16x2_u32_to_f32x2(xv1.w); acc = fmaf(f7.x, w[14], acc); acc = fmaf(f7.y, w[15], acc);
    return acc;
}

static int q4_host_warp_size() {
    static int cached = 0;
    if (cached == 0) {
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.warpSize > 0) {
            cached = prop.warpSize;
        } else {
            cached = 64;
        }
    }
    return cached;
}

static bool q4_host_supports_mfma16() {
    static int cached = -1;
    if (cached < 0) {
        cached = 0;
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.warpSize == 64) {
            const char* arch = prop.gcnArchName;
            if (arch && (strncmp(arch, "gfx942", 6) == 0 ||
                         strncmp(arch, "gfx950", 6) == 0 ||
                         strncmp(arch, "gfx90a", 6) == 0)) {
                cached = 1;
            }
        }
    }
    return cached == 1;
}

static bool q4_host_is_gfx950() {
    static int cached = -1;
    if (cached < 0) {
        cached = 0;
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.warpSize == 64) {
            const char* arch = prop.gcnArchName;
            if (arch && strncmp(arch, "gfx950", 6) == 0) cached = 1;
        }
    }
    return cached == 1;
}

// RDNA3/RDNA4 wave32 WMMA (v_wmma_f32_16x16x16_bf16) path: explicit allowlist matching
// the device #if guards in moe_wmma_gfx11.hiph and qwen4_qsa_score_groups_gfx1100_kernel.
static bool q4_host_is_gfx11_wmma() {
    static int cached = -1;
    if (cached < 0) {
        cached = 0;
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.warpSize == 32) {
            const char* arch = prop.gcnArchName;
            static const char* kSupported[] = {
                "gfx1100", "gfx1101", "gfx1102", "gfx1103",
                "gfx1150", "gfx1151", "gfx1152", "gfx1153",
                "gfx1200", "gfx1201"
            };
            if (arch) {
                for (const char* s : kSupported) {
                    if (strncmp(arch, s, 7) == 0 && (arch[7] == '\0' || arch[7] == ':')) {
                        cached = 1;
                        break;
                    }
                }
            }
        }
    }
    return cached == 1;
}

static bool q4_gfx1100_enabled(const char* option) {
    if (!q4_host_is_gfx11_wmma()) return false;
    const char* env = std::getenv(option);
    return !env || std::atoi(env) != 0;
}

// Keep the specialized kernels scoped to the validated wave32 target.
// The WMMA prefill allowlist includes other RDNA3 and RDNA4 devices.
static bool q4_host_is_gfx1100() {
    static const bool gfx1100 = [] {
        int dev = 0;
        hipDeviceProp_t prop{};
        return hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess &&
               prop.warpSize == 32 && strncmp(prop.gcnArchName, "gfx1100", 7) == 0 &&
               (!prop.gcnArchName[7] || prop.gcnArchName[7] == ':');
    }();
    return gfx1100;
}

static bool q4_decode_radix_enabled() {
    const char* setting = std::getenv("WARPGRID_Q4_QSA_DECODE_RADIX");
    return q4_host_is_gfx1100() && (!setting || std::atoi(setting) != 0);
}

static bool q4_rocm_force_scalar_moe() {
    const char* env = std::getenv("WARPGRID_Q4_ROCM_MOE_MODE");
    return env && strcmp(env, "scalar") == 0;
}

typedef short q4_bf16x8_t __attribute__((ext_vector_type(8)));
typedef uint32_t q4_u32x4_t __attribute__((ext_vector_type(4)));
// RDNA3/4 wave32 WMMA 16x16x16 fragments: bf16 bits (short x16) in, f32 (x8) accumulator out.
typedef short q4_s16x16_t __attribute__((ext_vector_type(16)));
typedef float q4_f32x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint4 q4_nvfp4_8_to_bf16x8_u4(uint32_t w4b, float sc) {
#if defined(__gfx950__)
    q4_f32x2_t f0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 0) * sc;
    q4_f32x2_t f1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 1) * sc;
    q4_f32x2_t f2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 2) * sc;
    q4_f32x2_t f3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 3) * sc;
    return make_uint4(
        q4_f32x2_to_bf16x2_u32(f0[0], f0[1]),
        q4_f32x2_to_bf16x2_u32(f1[0], f1[1]),
        q4_f32x2_to_bf16x2_u32(f2[0], f2[1]),
        q4_f32x2_to_bf16x2_u32(f3[0], f3[1]));
#else
    uint4 out;
    short* dst = reinterpret_cast<short*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst[i] = q4_f32_to_bf16_bits(q4_e2m1_to_f32(w4b >> (i * 4)) * sc);
    }
    return out;
#endif
}

// OCP FP8 E4M3 (1-4-3, bias 7, max 448.0) conversion helper
__device__ __forceinline__ uint8_t q4_f32_to_fp8_e4m3(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
#if defined(__gfx950__)
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(v, v, 0, false);
    return (uint8_t)(pk & 0xFFu);
#else
    uint32_t bits = __float_as_uint(v);
    uint32_t sign = (bits >> 24) & 0x80u;
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        int shift = 1 - exp;
        if (shift > 4) return (uint8_t)sign;
        uint32_t m = (0x800000u | mant) >> (20 + shift);
        return (uint8_t)(sign | (m & 0x7u));
    }
    if (exp > 15) return (uint8_t)(sign | 0x7Eu);
    uint32_t m = (mant + (1u << 19)) >> 20;
    if (m >= 8u) { m = 0; exp++; }
    if (exp > 15 || (exp == 15 && m >= 7u)) return (uint8_t)(sign | 0x7Eu);
    return (uint8_t)(sign | ((uint32_t)exp << 3) | (m & 0x7u));
#endif
}

__device__ __forceinline__ uint32_t q4_f32x4_to_fp8x4_u32(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
#if defined(__gfx950__)
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    pk = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
    return pk;
#else
    return (uint32_t)q4_f32_to_fp8_e4m3(a) |
           ((uint32_t)q4_f32_to_fp8_e4m3(b) << 8) |
           ((uint32_t)q4_f32_to_fp8_e4m3(c) << 16) |
           ((uint32_t)q4_f32_to_fp8_e4m3(d) << 24);
#endif
}

__device__ __forceinline__ __hip_bfloat162 q4_floats2bf162(float a, float b) {
    return __hip_bfloat162(__float2bfloat16(a), __float2bfloat16(b));
}

__device__ __forceinline__ float q4_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float q4_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q4_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

// Wavefront-portable reductions (wave32 on RDNA / gfx1151, wave64 on CDNA / gfx950)
__device__ __forceinline__ float q4_warp_sum(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v += __shfl_down(v, off);
    }
    return v;
}

// Fixed 16-lane sub-warp sum (works identically on wave32 and wave64)
__device__ __forceinline__ float q4_subwarp16_sum(float v) {
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 16);
    }
    return v;
}

// Fixed 32-lane sub-warp sum (works identically on wave32 and wave64)
__device__ __forceinline__ float q4_subwarp32_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float q4_block_sum(float v, float* smem) {
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = (blockDim.x + warpSize - 1) / warpSize;
    v = q4_warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem[lane] : 0.0f;
        out = q4_warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

// ---------------------------------------------------------------------------
// 1. Gemma-style (1 + w) RMSNorm (supports grouped normalization)
// ---------------------------------------------------------------------------
__global__ void qwen4_rmsnorm_vec8_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    int total_dim, int group_size, float eps) {
    int num_groups = total_dim / group_size;
    int row = blockIdx.x / num_groups;
    int g   = blockIdx.x % num_groups;
    size_t base = (size_t)row * total_dim + (size_t)g * group_size;
    int wbase = g * group_size;
    int g8 = group_size >> 3;

    const uint4* x8 = reinterpret_cast<const uint4*>(x + base);
    const uint4* w8 = reinterpret_cast<const uint4*>(w + wbase);
    uint4* o8       = reinterpret_cast<uint4*>(out + base);

    __shared__ float smem[32];
    if (g8 == (int)blockDim.x) {
        int i = threadIdx.x;
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        const __hip_bfloat162* xb = reinterpret_cast<const __hip_bfloat162*>(&xv);
        const __hip_bfloat162* wb = reinterpret_cast<const __hip_bfloat162*>(&wv);
        float2 xf[4];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            xf[j] = __bfloat1622float2(xb[j]);
            ss += xf[j].x * xf[j].x + xf[j].y * xf[j].y;
        }
        ss = q4_block_sum(ss, smem);
        float inv = rsqrtf(ss / (float)group_size + eps);
        uint4 ov;
        __hip_bfloat162* ob = reinterpret_cast<__hip_bfloat162*>(&ov);
        float r0, r1, r2, r3, r4, r5, r6, r7;
        {
            float2 wf0 = __bfloat1622float2(wb[0]);
            r0 = xf[0].x * inv * (1.0f + wf0.x); r1 = xf[0].y * inv * (1.0f + wf0.y);
            ob[0] = q4_floats2bf162(r0, r1);
            float2 wf1 = __bfloat1622float2(wb[1]);
            r2 = xf[1].x * inv * (1.0f + wf1.x); r3 = xf[1].y * inv * (1.0f + wf1.y);
            ob[1] = q4_floats2bf162(r2, r3);
            float2 wf2 = __bfloat1622float2(wb[2]);
            r4 = xf[2].x * inv * (1.0f + wf2.x); r5 = xf[2].y * inv * (1.0f + wf2.y);
            ob[2] = q4_floats2bf162(r4, r5);
            float2 wf3 = __bfloat1622float2(wb[3]);
            r6 = xf[3].x * inv * (1.0f + wf3.x); r7 = xf[3].y * inv * (1.0f + wf3.y);
            ob[3] = q4_floats2bf162(r6, r7);
        }
        o8[i] = ov;
        if (out_fp8) {
            uint2 fv;
            fv.x = q4_f32x4_to_fp8x4_u32(r0, r1, r2, r3);
            fv.y = q4_f32x4_to_fp8x4_u32(r4, r5, r6, r7);
            reinterpret_cast<uint2*>(out_fp8 + base)[i] = fv;
        }
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < g8; i += blockDim.x) {
        uint4 xv = x8[i];
        const __hip_bfloat162* xb = reinterpret_cast<const __hip_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            ss += xf.x * xf.x + xf.y * xf.y;
        }
    }
    ss = q4_block_sum(ss, smem);
    float inv = rsqrtf(ss / (float)group_size + eps);
    for (int i = threadIdx.x; i < g8; i += blockDim.x) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        const __hip_bfloat162* xb = reinterpret_cast<const __hip_bfloat162*>(&xv);
        const __hip_bfloat162* wb = reinterpret_cast<const __hip_bfloat162*>(&wv);
        uint4 ov;
        __hip_bfloat162* ob = reinterpret_cast<__hip_bfloat162*>(&ov);
        float rf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            rf[j * 2 + 0] = xf.x * inv * (1.0f + wf.x);
            rf[j * 2 + 1] = xf.y * inv * (1.0f + wf.y);
            ob[j] = q4_floats2bf162(rf[j * 2 + 0], rf[j * 2 + 1]);
        }
        o8[i] = ov;
        if (out_fp8) {
            uint2 fv;
            fv.x = q4_f32x4_to_fp8x4_u32(rf[0], rf[1], rf[2], rf[3]);
            fv.y = q4_f32x4_to_fp8x4_u32(rf[4], rf[5], rf[6], rf[7]);
            reinterpret_cast<uint2*>(out_fp8 + base)[i] = fv;
        }
    }
}

__global__ void qwen4_rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int total_dim, int group_size, float eps) {
    int num_groups = total_dim / group_size;
    int row = blockIdx.x / num_groups;
    int g   = blockIdx.x % num_groups;
    size_t base = (size_t)row * total_dim + (size_t)g * group_size;
    int wbase = g * group_size;

    __shared__ float smem[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = __bfloat162float(x[base + i]);
        ss += v * v;
    }
    ss = q4_block_sum(ss, smem);
    float inv = rsqrtf(ss / (float)group_size + eps);
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float v = __bfloat162float(x[base + i]);
        float wi = 1.0f + __bfloat162float(w[wbase + i]);
        out[base + i] = __float2bfloat16(v * inv * wi);
    }
}

void launch_qwen4_rmsnorm(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int rows, int total_dim, int group_size, float eps, hipStream_t stream,
    uint8_t* out_fp8) {
    if (rows <= 0 || total_dim <= 0 || group_size <= 0) return;
    int num_groups = total_dim / group_size;
    int blocks = rows * num_groups;
    if ((group_size & 7) == 0 && (total_dim & 7) == 0) {
        int threads = (group_size >= 2048) ? 256 : 128;
        hipLaunchKernelGGL(qwen4_rmsnorm_vec8_kernel, dim3(blocks), dim3(threads), 0, stream,
                           x, w, out, out_fp8, total_dim, group_size, eps);
    } else {
        int threads = (group_size >= 256) ? 256 : 128;
        hipLaunchKernelGGL(qwen4_rmsnorm_kernel, dim3(blocks), dim3(threads), 0, stream,
                           x, w, out, total_dim, group_size, eps);
    }
}

// ---------------------------------------------------------------------------
// 2. Hyper-Connections helpers
// ---------------------------------------------------------------------------
__global__ void qwen4_hc_silu_scale_kernel(__hip_bfloat16* x, int n, float inv_hc) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = __bfloat162float(x[idx]) * inv_hc;
        x[idx] = __float2bfloat16(q4_silu(v));
    }
}

void launch_qwen4_hc_silu_scale(__hip_bfloat16* x, int n, float inv_hc, hipStream_t stream) {
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_hc_silu_scale_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       x, n, inv_hc);
}

__global__ void qwen4_hc_silu_scale_split_inj_kernel(
    const __hip_bfloat16* __restrict__ down_inj,
    __hip_bfloat16* __restrict__ hc_down,
    __hip_bfloat16* __restrict__ hc_inj,
    int T, int lowrank, int hc_count, int in_stride, float inv_hc) {
    int out_cols = lowrank + hc_count;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * out_cols) return;
    int t = idx / out_cols;
    int c = idx - t * out_cols;
    __hip_bfloat16 raw = down_inj[(size_t)t * in_stride + c];
    if (c < lowrank) {
        float v = __bfloat162float(raw) * inv_hc;
        hc_down[(size_t)t * lowrank + c] = __float2bfloat16(q4_silu(v));
    } else {
        hc_inj[(size_t)t * hc_count + (c - lowrank)] = raw;
    }
}

void launch_qwen4_hc_silu_scale_split_inj(
    const __hip_bfloat16* down_inj, __hip_bfloat16* hc_down, __hip_bfloat16* hc_inj,
    int T, int lowrank, int hc_count, float inv_hc, hipStream_t stream,
    int in_stride) {
    int n = T * (lowrank + hc_count);
    if (n <= 0) return;
    int stride = (in_stride > 0) ? in_stride : (lowrank + hc_count);
    int threads = 256;
    hipLaunchKernelGGL(qwen4_hc_silu_scale_split_inj_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       down_inj, hc_down, hc_inj, T, lowrank, hc_count, stride, inv_hc);
}

__global__ void qwen4_split_4way_vec8_kernel(
    const __hip_bfloat16* __restrict__ src,
    __hip_bfloat16* __restrict__ y0, int N0_8,
    __hip_bfloat16* __restrict__ y1, int N1_8,
    __hip_bfloat16* __restrict__ y2, int N2_8,
    __hip_bfloat16* __restrict__ y3, int N3_8,
    int T, int total8) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * total8) return;
    int t = idx / total8;
    int c = idx - t * total8;
    uint4 v = reinterpret_cast<const uint4*>(src)[idx];
    if (c < N0_8) {
        reinterpret_cast<uint4*>(y0)[(size_t)t * N0_8 + c] = v;
    } else if (c < N0_8 + N1_8) {
        reinterpret_cast<uint4*>(y1)[(size_t)t * N1_8 + (c - N0_8)] = v;
    } else if (c < N0_8 + N1_8 + N2_8) {
        reinterpret_cast<uint4*>(y2)[(size_t)t * N2_8 + (c - N0_8 - N1_8)] = v;
    } else {
        reinterpret_cast<uint4*>(y3)[(size_t)t * N3_8 + (c - N0_8 - N1_8 - N2_8)] = v;
    }
}

void launch_qwen4_split_4way(
    const __hip_bfloat16* src,
    __hip_bfloat16* y0, int N0,
    __hip_bfloat16* y1, int N1,
    __hip_bfloat16* y2, int N2,
    __hip_bfloat16* y3, int N3,
    int T, hipStream_t stream) {
    int total = N0 + N1 + N2 + N3;
    if (T <= 0 || total <= 0) return;
    int total8 = total >> 3;
    int n = T * total8;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_split_4way_vec8_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       src, y0, N0 >> 3, y1, N1 >> 3, y2, N2 >> 3, y3, N3 >> 3, T, total8);
}

// Pre-swizzle BF16 [N, K] -> [N/16, K/32, 64] of uint4 (1024B coalesced per wave64 for 16x16x32 MFMA!)
__global__ void qwen4_swizzle_bf16_mfma_kernel(
    const uint4* __restrict__ w_in, uint4* __restrict__ w_out, int N, int K) {
    int num_k32 = K >> 5;
    int num_u4_row = K >> 3;
    int nt = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k32 * 64;
    if (idx >= total) return;
    int k32 = idx >> 6;
    int lane = idx & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int n = nt * 16 + r;
    w_out[(size_t)nt * total + idx] = w_in[(size_t)n * num_u4_row + (k32 << 2) + kgrp];
}

void launch_qwen4_swizzle_bf16_mfma(
    const __hip_bfloat16* w_in, __hip_bfloat16* w_out, int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    int n_tiles = N >> 4;
    int total = (K >> 5) * 64;
    hipLaunchKernelGGL(qwen4_swizzle_bf16_mfma_kernel, dim3((total + 255) / 256, n_tiles), dim3(256), 0, stream,
                       reinterpret_cast<const uint4*>(w_in), reinterpret_cast<uint4*>(w_out), N, K);
}

// Fused gfx950 16x16x32 MFMA HC_up + sigmoid * hyper_norm + stream mean -> mixed_out
// Grid: (D/16, (T+15)/16), Block: 256 (4 wave64s, 1 wave per HC stream s=0..3!)
__global__ void qwen4_hc_up_mix_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ hc_down,
    const __hip_bfloat16* __restrict__ w_up_swz,
    const __hip_bfloat16* __restrict__ hyper_norm,
    __hip_bfloat16* __restrict__ mixed_out,
    uint8_t* __restrict__ mixed_fp8,
    int T, int D, int lowrank) {
#if defined(__gfx950__)
    int d_tile = blockIdx.x;    // 0..(D/16 - 1)
    int m_tile = blockIdx.y;    // 0..((T+15)/16 - 1)
    int tid = threadIdx.x;      // 0..255
    int s = tid >> 6;           // 0..3 (HC stream index)
    int lane = tid & 63;        // 0..63
    int r = lane & 15;          // 0..15
    int kgrp = lane >> 4;       // 0..3

    int m_row = m_tile * 16 + r;
    const __hip_bfloat16* x_row = (m_row < T) ? (hc_down + (size_t)m_row * lowrank) : nullptr;

    int d_tiles = D >> 4;
    int nt = s * d_tiles + d_tile;
    int num_k32 = lowrank >> 5;
    size_t tile_u4 = (size_t)num_k32 * 64;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_up_swz) + (size_t)nt * tile_u4 + lane;

    q4_f32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    for (int k32 = 0; k32 < num_k32; ++k32) {
        q4_bf16x8_t x_reg;
        if (x_row) {
            x_reg = *reinterpret_cast<const q4_bf16x8_t*>(x_row + (k32 << 5) + (kgrp << 3));
        } else {
            x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        }
        uint4 wv = w_ptr[k32 * 64];
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, *reinterpret_cast<const q4_bf16x8_t*>(&wv), acc, 0, 0, 0);
    }

    __shared__ float s_mix[4][256];
    int m_base = m_tile * 16 + kgrp * 4;
    int d = d_tile * 16 + r;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = m_base + i;
        float val = 0.0f;
        if (t < T) {
            float hn = __bfloat162float(hyper_norm[((size_t)t * 4 + s) * D + d]);
            val = q4_sigmoid(acc[i]) * hn;
        }
        s_mix[s][lane * 4 + i] = val;
    }
    __syncthreads();

    int t = m_tile * 16 + kgrp * 4 + s;
    if (t < T) {
        int idx = lane * 4 + s;
        float avg = 0.25f * (s_mix[0][idx] + s_mix[1][idx] + s_mix[2][idx] + s_mix[3][idx]);
        mixed_out[(size_t)t * D + d] = __float2bfloat16(avg);
        if (mixed_fp8) {
            mixed_fp8[(size_t)t * D + d] = q4_f32_to_fp8_e4m3(avg);
        }
    }
#endif
}

__global__ void qwen4_hc_down_inj_mfma_splitk_gfx950_kernel(
    const __hip_bfloat16* __restrict__ hyper_norm,
    const __hip_bfloat16* __restrict__ w_down_inj_swz,
    float* __restrict__ part_buf, // [split_k, T, n_pad]
    int T, int hc_D, int n_pad, int split_k) {
#if defined(__gfx950__)
    int nt = blockIdx.x;        // 0..(n_pad/16 - 1) = 0..32
    int mt = blockIdx.y;        // 0..((T+15)/16 - 1)
    int sp = blockIdx.z;        // 0..(split_k - 1)
    int tid = threadIdx.x;      // 0..255 (4 wave64s)
    int wid = tid >> 6;         // 0..3
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int m_row = mt * 16 + r;
    const __hip_bfloat16* x_row = (m_row < T) ? (hyper_norm + (size_t)m_row * hc_D) : nullptr;

    int num_k32 = hc_D >> 5;
    size_t tile_u4 = (size_t)num_k32 * 64;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_down_inj_swz) + (size_t)nt * tile_u4 + lane;

    int k_per_sp = num_k32 / split_k;
    int k_per_w  = k_per_sp >> 2;
    int k_start  = sp * k_per_sp + wid * k_per_w;
    int k_end    = k_start + k_per_w;

    q4_f32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    for (int k32 = k_start; k32 < k_end; ++k32) {
        q4_bf16x8_t x_reg;
        if (x_row) {
            x_reg = *reinterpret_cast<const q4_bf16x8_t*>(x_row + (k32 << 5) + (kgrp << 3));
        } else {
            x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        }
        uint4 wv = w_ptr[k32 * 64];
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, *reinterpret_cast<const q4_bf16x8_t*>(&wv), acc, 0, 0, 0);
    }

    __shared__ float s_acc[4][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_acc[wid][lane * 4 + i] = acc[i];
    __syncthreads();

    int t = mt * 16 + kgrp * 4 + wid;
    if (t < T) {
        int n = nt * 16 + r;
        float* dst_sp = part_buf + (size_t)sp * T * n_pad;
        int idx = lane * 4 + wid;
        dst_sp[(size_t)t * n_pad + n] = s_acc[0][idx] + s_acc[1][idx] + s_acc[2][idx] + s_acc[3][idx];
    }
#endif
}

__global__ void qwen4_hc_down_inj_reduce_silu_split_kernel(
    const float* __restrict__ part_buf,
    __hip_bfloat16* __restrict__ hc_down,
    uint8_t* __restrict__ hc_down_fp8,
    __hip_bfloat16* __restrict__ hc_inj,
    int T, int lowrank, int hc_count, int n_pad, float inv_hc, int split_k) {
    int out_cols = lowrank + hc_count;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * out_cols) return;
    int t = idx / out_cols;
    int c = idx - t * out_cols;
    size_t sp_stride = (size_t)T * n_pad;
    size_t off = (size_t)t * n_pad + c;
    float sum = part_buf[off];
    if (split_k >= 4) {
        sum += part_buf[sp_stride + off]
             + part_buf[2 * sp_stride + off] + part_buf[3 * sp_stride + off];
    }
    if (split_k == 8) {
        sum += part_buf[4 * sp_stride + off] + part_buf[5 * sp_stride + off]
             + part_buf[6 * sp_stride + off] + part_buf[7 * sp_stride + off];
    }
    if (c < lowrank) {
        float v = __bfloat162float(__float2bfloat16(sum)) * inv_hc;
        float sv = q4_silu(v);
        hc_down[(size_t)t * lowrank + c] = __float2bfloat16(sv);
        if (hc_down_fp8) {
            hc_down_fp8[(size_t)t * lowrank + c] = q4_f32_to_fp8_e4m3(sv);
        }
    } else {
        hc_inj[(size_t)t * hc_count + (c - lowrank)] = __float2bfloat16(sum);
    }
}

__global__ void qwen4_hc_up_mix_mfma_16w_gfx950_kernel(
    const __hip_bfloat16* __restrict__ hc_down,
    const __hip_bfloat16* __restrict__ w_up_swz,
    const __hip_bfloat16* __restrict__ hyper_norm,
    __hip_bfloat16* __restrict__ mixed_out,
    uint8_t* __restrict__ mixed_fp8,
    int T, int D, int lowrank) {
#if defined(__gfx950__)
    int d_tile = blockIdx.x;
    int m_tile = blockIdx.y;
    int tid = threadIdx.x; // 0..1023 (16 wave64s: 4 streams x 4 K-splits)
    int wid = tid >> 6;
    int s = wid & 3;
    int ks = wid >> 2;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int m_row = m_tile * 16 + r;
    const __hip_bfloat16* x_row = (m_row < T) ? (hc_down + (size_t)m_row * lowrank) : nullptr;
    int d_tiles = D >> 4;
    int nt = s * d_tiles + d_tile;
    int num_k32 = lowrank >> 5;
    int qk = num_k32 >> 2;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_up_swz) + (size_t)nt * ((size_t)num_k32 * 64) + lane;

    q4_f32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    int k0 = ks * qk, k1 = k0 + qk;
    for (int k32 = k0; k32 < k1; ++k32) {
        q4_bf16x8_t x_reg = x_row ? *reinterpret_cast<const q4_bf16x8_t*>(x_row + (k32 << 5) + (kgrp << 3))
                                  : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        uint4 wv = w_ptr[k32 * 64];
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, *reinterpret_cast<const q4_bf16x8_t*>(&wv), acc, 0, 0, 0);
    }
    __shared__ float s_acc[4][4][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_acc[ks][s][lane * 4 + i] = acc[i];
    __syncthreads();
    if (ks == 0) {
        int m_base = m_tile * 16 + kgrp * 4;
        int d = d_tile * 16 + r;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = m_base + i;
            float val = 0.0f;
            if (t < T) {
                int idx = lane * 4 + i;
                float u = s_acc[0][s][idx] + s_acc[1][s][idx] + s_acc[2][s][idx] + s_acc[3][s][idx];
                float hn = __bfloat162float(hyper_norm[((size_t)t * 4 + s) * D + d]);
                val = q4_sigmoid(u) * hn;
            }
            s_acc[0][s][lane * 4 + i] = val;
        }
    }
    __syncthreads();
    if (ks == 0) {
        int t = m_tile * 16 + kgrp * 4 + s;
        if (t < T) {
            int d = d_tile * 16 + r;
            int idx = lane * 4 + s;
            float avg = 0.25f * (s_acc[0][0][idx] + s_acc[0][1][idx] + s_acc[0][2][idx] + s_acc[0][3][idx]);
            mixed_out[(size_t)t * D + d] = __float2bfloat16(avg);
            if (mixed_fp8) {
                mixed_fp8[(size_t)t * D + d] = q4_f32_to_fp8_e4m3(avg);
            }
        }
    }
#endif
}

__global__ void qwen4_hc_down_inj_mfma_splitk_8w_gfx950_kernel(
    const __hip_bfloat16* __restrict__ hyper_norm,
    const __hip_bfloat16* __restrict__ w_down_inj_swz,
    float* __restrict__ part_buf,
    int T, int hc_D, int n_pad, int split_k) {
#if defined(__gfx950__)
    int nt = blockIdx.x, mt = blockIdx.y, sp = blockIdx.z;
    int tid = threadIdx.x; // 0..511 (8 wave64s)
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15, kgrp = lane >> 4;
    int m_row = mt * 16 + r;
    const __hip_bfloat16* x_row = (m_row < T) ? (hyper_norm + (size_t)m_row * hc_D) : nullptr;
    int num_k32 = hc_D >> 5;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(w_down_inj_swz) + (size_t)nt * ((size_t)num_k32 * 64) + lane;
    int k_per_sp = num_k32 / split_k;
    int k_per_w  = k_per_sp >> 3;
    int k_start  = sp * k_per_sp + wid * k_per_w;
    int k_end    = k_start + k_per_w;
    q4_f32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    for (int k32 = k_start; k32 < k_end; ++k32) {
        q4_bf16x8_t x_reg = x_row ? *reinterpret_cast<const q4_bf16x8_t*>(x_row + (k32 << 5) + (kgrp << 3))
                                  : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        uint4 wv = w_ptr[k32 * 64];
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, *reinterpret_cast<const q4_bf16x8_t*>(&wv), acc, 0, 0, 0);
    }
    __shared__ float s_acc[8][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_acc[wid][lane * 4 + i] = acc[i];
    __syncthreads();
    if (wid < 4) {
        int t = mt * 16 + kgrp * 4 + wid;
        if (t < T) {
            int n = nt * 16 + r;
            float* dst_sp = part_buf + (size_t)sp * T * n_pad;
            int idx = lane * 4 + wid;
            dst_sp[(size_t)t * n_pad + n] =
                s_acc[0][idx] + s_acc[1][idx] + s_acc[2][idx] + s_acc[3][idx] +
                s_acc[4][idx] + s_acc[5][idx] + s_acc[6][idx] + s_acc[7][idx];
        }
    }
#endif
}

void launch_qwen4_hc_down_silu_inj_mfma(
    const __hip_bfloat16* hyper_norm, const __hip_bfloat16* w_down_inj_swz,
    float* d_part_buf, __hip_bfloat16* hc_down, __hip_bfloat16* hc_inj,
    int T, int hc_count, int D, int lowrank, float inv_hc, hipStream_t stream) {
    if (T <= 0) return;
    int hc_D = hc_count * D;
    int n_pad = (lowrank + hc_count + 15) & ~15;
    int m_tiles = (T + 15) >> 4;
    int split_k = ((hc_D % 1024) == 0) ? 8 : 4;
    if ((hc_D % (split_k * 256)) == 0) {
        hipLaunchKernelGGL(qwen4_hc_down_inj_mfma_splitk_8w_gfx950_kernel,
                           dim3(n_pad >> 4, m_tiles, split_k), dim3(512), 0, stream,
                           hyper_norm, w_down_inj_swz, d_part_buf, T, hc_D, n_pad, split_k);
    } else {
        hipLaunchKernelGGL(qwen4_hc_down_inj_mfma_splitk_gfx950_kernel,
                           dim3(n_pad >> 4, m_tiles, split_k), dim3(256), 0, stream,
                           hyper_norm, w_down_inj_swz, d_part_buf, T, hc_D, n_pad, split_k);
    }
    int n = T * (lowrank + hc_count);
    hipLaunchKernelGGL(qwen4_hc_down_inj_reduce_silu_split_kernel,
                       dim3((n + 255) / 256), dim3(256), 0, stream,
                       d_part_buf, hc_down, (uint8_t*)nullptr, hc_inj, T, lowrank, hc_count, n_pad, inv_hc, split_k);
}

void launch_qwen4_hc_up_mix_mfma(
    const __hip_bfloat16* hc_down, const __hip_bfloat16* w_up_swz,
    const __hip_bfloat16* hyper_norm, __hip_bfloat16* mixed_out,
    int T, int hc_count, int D, int lowrank, hipStream_t stream,
    uint8_t* mixed_fp8) {
    if (T <= 0 || hc_count != 4) return;
    if ((lowrank % 128) == 0) {
        hipLaunchKernelGGL(qwen4_hc_up_mix_mfma_16w_gfx950_kernel, dim3(D >> 4, (T + 15) >> 4), dim3(1024), 0, stream,
                           hc_down, w_up_swz, hyper_norm, mixed_out, mixed_fp8, T, D, lowrank);
    } else {
        hipLaunchKernelGGL(qwen4_hc_up_mix_mfma_gfx950_kernel, dim3(D >> 4, (T + 15) >> 4), dim3(256), 0, stream,
                           hc_down, w_up_swz, hyper_norm, mixed_out, mixed_fp8, T, D, lowrank);
    }
}

// ---------------------------------------------------------------------------
// gfx950 FP8 E4M3 16x16x128 MFMA HC kernels (--fast-fp8)
// ---------------------------------------------------------------------------
typedef int32_t q4_i32x8_t __attribute__((ext_vector_type(8)));

__global__ void qwen4_swizzle_fp8_mfma_kernel(
    const uint8_t* __restrict__ w_in, uint8_t* __restrict__ w_out, int N, int K) {
    int nt = blockIdx.x;
    int k128 = blockIdx.y;
    int lane = threadIdx.x; // 0..63
    int r = lane & 15;
    int kgrp = lane >> 4;
    int row = nt * 16 + r;
    int col = k128 * 128 + kgrp * 32;
    int num_k128 = K >> 7;
    q4_i32x8_t v = {0, 0, 0, 0, 0, 0, 0, 0};
    if (row < N) {
        v = *reinterpret_cast<const q4_i32x8_t*>(w_in + (size_t)row * K + col);
    }
    q4_i32x8_t* dst = reinterpret_cast<q4_i32x8_t*>(w_out) + ((size_t)nt * num_k128 + k128) * 64 + lane;
    *dst = v;
}

void launch_qwen4_swizzle_fp8_mfma(
    const uint8_t* w_in, uint8_t* w_out, int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0 || (N & 15) || (K & 127)) return;
    hipLaunchKernelGGL(qwen4_swizzle_fp8_mfma_kernel, dim3(N >> 4, K >> 7), dim3(64), 0, stream,
                       w_in, w_out, N, K);
}

__global__ void qwen4_hc_down_inj_fp8_mfma_splitk_gfx950_kernel(
    const uint8_t* __restrict__ hyper_norm_fp8,
    const uint8_t* __restrict__ w_down_inj_fp8_swz,
    const float* __restrict__ d_w_scale,
    float* __restrict__ part_buf,
    int T, int hc_D, int n_pad, int split_k) {
#if defined(__gfx950__)
    int nt = blockIdx.x;
    int mt = blockIdx.y;
    int sp = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int m_row = mt * 16 + r;
    const uint8_t* x_row = (m_row < T) ? (hyper_norm_fp8 + (size_t)m_row * hc_D) : nullptr;

    int num_k128 = hc_D >> 7;
    size_t tile_i32x8 = (size_t)num_k128 * 64;
    const q4_i32x8_t* w_ptr = reinterpret_cast<const q4_i32x8_t*>(w_down_inj_fp8_swz) + (size_t)nt * tile_i32x8 + lane;

    int k_per_sp = num_k128 / split_k;
    int k_per_w  = k_per_sp >> 2;
    int k_start  = sp * k_per_sp + wid * k_per_w;
    int k_end    = k_start + k_per_w;

    q4_f32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    for (int k128 = k_start; k128 < k_end; ++k128) {
        q4_i32x8_t x_reg = x_row ? *reinterpret_cast<const q4_i32x8_t*>(x_row + (k128 << 7) + (kgrp << 5))
                                 : q4_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        q4_i32x8_t w_reg = w_ptr[k128 * 64];
        acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x_reg, w_reg, acc, 0, 0, 0, 127, 0, 127);
    }

    float ws = *d_w_scale;
    __shared__ float s_acc[4][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_acc[wid][lane * 4 + i] = acc[i];
    __syncthreads();

    int t = mt * 16 + kgrp * 4 + wid;
    if (t < T) {
        int n = nt * 16 + r;
        float* dst_sp = part_buf + (size_t)sp * T * n_pad;
        int idx = lane * 4 + wid;
        dst_sp[(size_t)t * n_pad + n] = (s_acc[0][idx] + s_acc[1][idx] + s_acc[2][idx] + s_acc[3][idx]) * ws;
    }
#endif
}

__global__ void qwen4_hc_up_mix_fp8_mfma_gfx950_kernel(
    const uint8_t* __restrict__ hc_down_fp8,
    const uint8_t* __restrict__ w_up_fp8_swz,
    const float* __restrict__ d_w_scale,
    const __hip_bfloat16* __restrict__ hyper_norm,
    __hip_bfloat16* __restrict__ mixed_out,
    uint8_t* __restrict__ mixed_fp8,
    int T, int D, int lowrank) {
#if defined(__gfx950__)
    int d_tile = blockIdx.x;
    int m_tile = blockIdx.y;
    int tid = threadIdx.x;
    int s = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int m_row = m_tile * 16 + r;
    const uint8_t* x_row = (m_row < T) ? (hc_down_fp8 + (size_t)m_row * lowrank) : nullptr;

    int d_tiles = D >> 4;
    int nt = s * d_tiles + d_tile;
    int num_k128 = lowrank >> 7;
    const q4_i32x8_t* w_ptr = reinterpret_cast<const q4_i32x8_t*>(w_up_fp8_swz) + (size_t)nt * ((size_t)num_k128 * 64) + lane;

    q4_f32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    for (int k128 = 0; k128 < num_k128; ++k128) {
        q4_i32x8_t x_reg = x_row ? *reinterpret_cast<const q4_i32x8_t*>(x_row + (k128 << 7) + (kgrp << 5))
                                 : q4_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        q4_i32x8_t w_reg = w_ptr[k128 * 64];
        acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x_reg, w_reg, acc, 0, 0, 0, 127, 0, 127);
    }

    float ws = *d_w_scale;
    __shared__ float s_mix[4][256];
    int m_base = m_tile * 16 + kgrp * 4;
    int d = d_tile * 16 + r;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int t = m_base + i;
        float val = 0.0f;
        if (t < T) {
            float hn = __bfloat162float(hyper_norm[((size_t)t * 4 + s) * D + d]);
            val = q4_sigmoid(acc[i] * ws) * hn;
        }
        s_mix[s][lane * 4 + i] = val;
    }
    __syncthreads();

    int t = m_tile * 16 + kgrp * 4 + s;
    if (t < T) {
        int idx = lane * 4 + s;
        float avg = 0.25f * (s_mix[0][idx] + s_mix[1][idx] + s_mix[2][idx] + s_mix[3][idx]);
        mixed_out[(size_t)t * D + d] = __float2bfloat16(avg);
        if (mixed_fp8) {
            mixed_fp8[(size_t)t * D + d] = q4_f32_to_fp8_e4m3(avg);
        }
    }
#endif
}

void launch_qwen4_hc_down_silu_inj_fp8_mfma(
    const uint8_t* hyper_norm_fp8, const uint8_t* w_down_inj_fp8_swz, const float* d_w_scale,
    float* d_part_buf, __hip_bfloat16* hc_down, uint8_t* hc_down_fp8, __hip_bfloat16* hc_inj,
    int T, int hc_count, int D, int lowrank, float inv_hc, hipStream_t stream) {
    if (T <= 0) return;
    int hc_D = hc_count * D;
    int n_pad = (lowrank + hc_count + 15) & ~15;
    int m_tiles = (T + 15) >> 4;
    int split_k = (m_tiles == 1 && (hc_D % 4096) == 0) ? 8 : (((hc_D % 2048) == 0) ? 4 : 1);
    hipLaunchKernelGGL(qwen4_hc_down_inj_fp8_mfma_splitk_gfx950_kernel,
                       dim3(n_pad >> 4, m_tiles, split_k), dim3(256), 0, stream,
                       hyper_norm_fp8, w_down_inj_fp8_swz, d_w_scale, d_part_buf, T, hc_D, n_pad, split_k);
    int n = T * (lowrank + hc_count);
    hipLaunchKernelGGL(qwen4_hc_down_inj_reduce_silu_split_kernel,
                       dim3((n + 255) / 256), dim3(256), 0, stream,
                       d_part_buf, hc_down, hc_down_fp8, hc_inj, T, lowrank, hc_count, n_pad, inv_hc, split_k);
}

__global__ void qwen4_hc_up_mix_fp8_mfma_8w_gfx950_kernel(
    const uint8_t* __restrict__ hc_down_fp8,
    const uint8_t* __restrict__ w_up_fp8_swz,
    const float* __restrict__ d_w_scale,
    const __hip_bfloat16* __restrict__ hyper_norm,
    __hip_bfloat16* __restrict__ mixed_out,
    uint8_t* __restrict__ mixed_fp8,
    int T, int D, int lowrank) {
#if defined(__gfx950__)
    int d_tile = blockIdx.x;
    int m_tile = blockIdx.y;
    int tid = threadIdx.x; // 0..511 (8 wave64s: 4 streams x 2 K-splits)
    int wid = tid >> 6;
    int s = wid & 3;
    int ks = wid >> 2;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int m_row = m_tile * 16 + r;
    const uint8_t* x_row = (m_row < T) ? (hc_down_fp8 + (size_t)m_row * lowrank) : nullptr;
    int d_tiles = D >> 4;
    int nt = s * d_tiles + d_tile;
    int num_k128 = lowrank >> 7;
    int half_k = num_k128 >> 1;
    const q4_i32x8_t* w_ptr = reinterpret_cast<const q4_i32x8_t*>(w_up_fp8_swz) + (size_t)nt * ((size_t)num_k128 * 64) + lane;

    q4_f32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    int k0 = ks * half_k, k1 = k0 + half_k;
    for (int k128 = k0; k128 < k1; ++k128) {
        q4_i32x8_t x_reg = x_row ? *reinterpret_cast<const q4_i32x8_t*>(x_row + (k128 << 7) + (kgrp << 5))
                                 : q4_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        q4_i32x8_t w_reg = w_ptr[k128 * 64];
        acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x_reg, w_reg, acc, 0, 0, 0, 127, 0, 127);
    }
    __shared__ float s_acc[2][4][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_acc[ks][s][lane * 4 + i] = acc[i];
    __syncthreads();
    if (ks == 0) {
        float ws = *d_w_scale;
        int m_base = m_tile * 16 + kgrp * 4;
        int d = d_tile * 16 + r;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = m_base + i;
            float val = 0.0f;
            if (t < T) {
                float u = (s_acc[0][s][lane * 4 + i] + s_acc[1][s][lane * 4 + i]) * ws;
                float hn = __bfloat162float(hyper_norm[((size_t)t * 4 + s) * D + d]);
                val = q4_sigmoid(u) * hn;
            }
            s_acc[0][s][lane * 4 + i] = val;
        }
    }
    __syncthreads();
    if (ks == 0) {
        int t = m_tile * 16 + kgrp * 4 + s;
        if (t < T) {
            int d = d_tile * 16 + r;
            int idx = lane * 4 + s;
            float avg = 0.25f * (s_acc[0][0][idx] + s_acc[0][1][idx] + s_acc[0][2][idx] + s_acc[0][3][idx]);
            mixed_out[(size_t)t * D + d] = __float2bfloat16(avg);
            if (mixed_fp8) {
                mixed_fp8[(size_t)t * D + d] = q4_f32_to_fp8_e4m3(avg);
            }
        }
    }
#endif
}

void launch_qwen4_hc_up_mix_fp8_mfma(
    const uint8_t* hc_down_fp8, const uint8_t* w_up_fp8_swz, const float* d_w_scale,
    const __hip_bfloat16* hyper_norm, __hip_bfloat16* mixed_out,
    int T, int hc_count, int D, int lowrank, hipStream_t stream,
    uint8_t* mixed_fp8) {
    if (T <= 0 || hc_count != 4) return;
    if (T <= 32 && (lowrank % 256) == 0) {
        hipLaunchKernelGGL(qwen4_hc_up_mix_fp8_mfma_8w_gfx950_kernel, dim3(D >> 4, (T + 15) >> 4), dim3(512), 0, stream,
                           hc_down_fp8, w_up_fp8_swz, d_w_scale, hyper_norm, mixed_out, mixed_fp8, T, D, lowrank);
    } else {
        hipLaunchKernelGGL(qwen4_hc_up_mix_fp8_mfma_gfx950_kernel, dim3(D >> 4, (T + 15) >> 4), dim3(256), 0, stream,
                           hc_down_fp8, w_up_fp8_swz, d_w_scale, hyper_norm, mixed_out, mixed_fp8, T, D, lowrank);
    }
}

__global__ void qwen4_absmax_bf16_kernel(
    const __hip_bfloat16* __restrict__ src, float* __restrict__ d_absmax, size_t n) {
    float mx = 0.0f;
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        float v = fabsf(__bfloat162float(src[i]));
        if (v > mx) mx = v;
    }
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, off));
    }
    __shared__ float s_mx[32];
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    if (lane == 0) s_mx[wid] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nw = blockDim.x / warpSize;
        float bmx = 0.0f;
        for (int i = 0; i < nw; ++i) bmx = fmaxf(bmx, s_mx[i]);
        atomicMax(reinterpret_cast<unsigned int*>(d_absmax), __float_as_uint(bmx));
    }
}

__global__ void qwen4_finalize_fp8_scale_kernel(float* __restrict__ d_scale) {
    float mx = *d_scale;
    float sc = mx / 448.0f;
    if (sc < 1e-12f) sc = 1e-12f;
    *d_scale = sc;
}

__global__ void qwen4_quantize_bf16_to_fp8_kernel(
    const __hip_bfloat16* __restrict__ src, uint8_t* __restrict__ dst,
    const float* __restrict__ d_scale, size_t n) {
    float inv_sc = 1.0f / (*d_scale);
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = tid; i < n; i += stride) {
        dst[i] = q4_f32_to_fp8_e4m3(__bfloat162float(src[i]) * inv_sc);
    }
}

void launch_qwen4_quantize_bf16_to_fp8_pertensor(
    const __hip_bfloat16* src, uint8_t* dst, float* d_scale, size_t n, hipStream_t stream) {
    if (n == 0) return;
    (void)hipMemsetAsync(d_scale, 0, sizeof(float), stream);
    int blocks = (int)((n + 255) / 256);
    if (blocks > 1024) blocks = 1024;
    hipLaunchKernelGGL(qwen4_absmax_bf16_kernel, dim3(blocks), dim3(256), 0, stream, src, d_scale, n);
    hipLaunchKernelGGL(qwen4_finalize_fp8_scale_kernel, dim3(1), dim3(1), 0, stream, d_scale);
    hipLaunchKernelGGL(qwen4_quantize_bf16_to_fp8_kernel, dim3(blocks), dim3(256), 0, stream, src, dst, d_scale, n);
}

__global__ void qwen4_hc_mix_vec8_kernel(
    const __hip_bfloat16* __restrict__ x_norm,
    const __hip_bfloat16* __restrict__ up_logits,
    __hip_bfloat16* __restrict__ mixed_out,
    int T, int hc_count, int D) {
    int D8 = D >> 3;
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx8 >= T * D8) return;
    int t = idx8 / D8;
    int d8 = idx8 - t * D8;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < hc_count; ++s) {
        size_t off = ((size_t)t * hc_count + s) * D + d8 * 8;
        uint4 uv = *reinterpret_cast<const uint4*>(up_logits + off);
        uint4 xv = *reinterpret_cast<const uint4*>(x_norm + off);
        const __hip_bfloat162* ub = reinterpret_cast<const __hip_bfloat162*>(&uv);
        const __hip_bfloat162* xb = reinterpret_cast<const __hip_bfloat162*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 uf = __bfloat1622float2(ub[j]);
            float2 xf = __bfloat1622float2(xb[j]);
            acc[2 * j]     += q4_sigmoid(uf.x) * xf.x;
            acc[2 * j + 1] += q4_sigmoid(uf.y) * xf.y;
        }
    }
    float inv_hc = 1.0f / (float)hc_count;
    uint4 ov;
    __hip_bfloat162* ob = reinterpret_cast<__hip_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        ob[j] = q4_floats2bf162(acc[2 * j] * inv_hc, acc[2 * j + 1] * inv_hc);
    }
    *reinterpret_cast<uint4*>(mixed_out + (size_t)idx8 * 8) = ov;
}

__global__ void qwen4_hc_mix_kernel(
    const __hip_bfloat16* __restrict__ x_norm,
    const __hip_bfloat16* __restrict__ up_logits,
    __hip_bfloat16* __restrict__ mixed_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        size_t off = (size_t)(t * hc_count + s) * D + d;
        float w = q4_sigmoid(__bfloat162float(up_logits[off]));
        acc += w * __bfloat162float(x_norm[off]);
    }
    mixed_out[idx] = __float2bfloat16(acc / (float)hc_count);
}

void launch_qwen4_hc_mix(
    const __hip_bfloat16* x_norm, const __hip_bfloat16* up_logits, __hip_bfloat16* mixed_out,
    int T, int hc_count, int D, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    if ((D & 7) == 0) {
        int n8 = T * (D >> 3);
        int threads = 256;
        hipLaunchKernelGGL(qwen4_hc_mix_vec8_kernel, dim3((n8 + threads - 1) / threads), dim3(threads), 0, stream,
                           x_norm, up_logits, mixed_out, T, hc_count, D);
    } else {
        int n = T * D;
        int threads = 256;
        hipLaunchKernelGGL(qwen4_hc_mix_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                           x_norm, up_logits, mixed_out, T, hc_count, D);
    }
}

__global__ void qwen4_hc_inject_vec8_kernel(
    const __hip_bfloat16* __restrict__ hyper_in,
    const __hip_bfloat16* __restrict__ sub_out,
    const __hip_bfloat16* __restrict__ inj_logits,
    __hip_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int D8 = D >> 3;
    int idx8 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx8 >= T * hc_count * D8) return;
    int d8 = idx8 % D8;
    int ts = idx8 / D8;
    int t = ts / hc_count;
    int s = ts - t * hc_count;
    float w = 2.0f * q4_sigmoid(__bfloat162float(inj_logits[t * hc_count + s]) / (float)hc_count);
    uint4 hv = *reinterpret_cast<const uint4*>(hyper_in + (size_t)idx8 * 8);
    uint4 sv = *reinterpret_cast<const uint4*>(sub_out + (size_t)t * D + d8 * 8);
    const __hip_bfloat162* hb = reinterpret_cast<const __hip_bfloat162*>(&hv);
    const __hip_bfloat162* sb = reinterpret_cast<const __hip_bfloat162*>(&sv);
    uint4 ov;
    __hip_bfloat162* ob = reinterpret_cast<__hip_bfloat162*>(&ov);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 hf = __bfloat1622float2(hb[j]);
        float2 sf = __bfloat1622float2(sb[j]);
        ob[j] = q4_floats2bf162(hf.x + w * sf.x, hf.y + w * sf.y);
    }
    *reinterpret_cast<uint4*>(hyper_out + (size_t)idx8 * 8) = ov;
}

__global__ void qwen4_hc_inject_kernel(
    const __hip_bfloat16* __restrict__ hyper_in,
    const __hip_bfloat16* __restrict__ sub_out,
    const __hip_bfloat16* __restrict__ inj_logits,
    __hip_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * hc_count * D;
    if (idx >= total) return;
    int d = idx % D;
    int ts = idx / D;
    int t = ts / hc_count;
    int s = ts % hc_count;
    float w = 2.0f * q4_sigmoid(__bfloat162float(inj_logits[t * hc_count + s]) / (float)hc_count);
    float val = __bfloat162float(hyper_in[idx]) + w * __bfloat162float(sub_out[(size_t)t * D + d]);
    hyper_out[idx] = __float2bfloat16(val);
}

void launch_qwen4_hc_inject(
    const __hip_bfloat16* hyper_in, const __hip_bfloat16* sub_out,
    const __hip_bfloat16* inj_logits, __hip_bfloat16* hyper_out,
    int T, int hc_count, int D, hipStream_t stream) {
    if (T <= 0 || D <= 0) return;
    if ((D & 7) == 0) {
        int n8 = T * hc_count * (D >> 3);
        int threads = 256;
        hipLaunchKernelGGL(qwen4_hc_inject_vec8_kernel, dim3((n8 + threads - 1) / threads), dim3(threads), 0, stream,
                           hyper_in, sub_out, inj_logits, hyper_out, T, hc_count, D);
    } else {
        int n = T * hc_count * D;
        int threads = 256;
        hipLaunchKernelGGL(qwen4_hc_inject_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                           hyper_in, sub_out, inj_logits, hyper_out, T, hc_count, D);
    }
}

__global__ void qwen4_hc_inject_rmsnorm_vec8_kernel(
    __hip_bfloat16* __restrict__ hyper,
    const __hip_bfloat16* __restrict__ sub_out,
    const __hip_bfloat16* __restrict__ inj_logits,
    const __hip_bfloat16* __restrict__ next_norm_w,
    __hip_bfloat16* __restrict__ hyper_norm_out,
    uint8_t* __restrict__ out_fp8,
    int hc_count, int D, float eps) {
    int t = blockIdx.x / hc_count;
    int s = blockIdx.x % hc_count;
    int D8 = D >> 3;
    float w_inj = 2.0f * q4_sigmoid(__bfloat162float(inj_logits[t * hc_count + s]) / (float)hc_count);
    size_t h_off = ((size_t)t * hc_count + s) * D;
    uint4* h8       = reinterpret_cast<uint4*>(hyper + h_off);
    const uint4* s8 = reinterpret_cast<const uint4*>(sub_out + (size_t)t * D);
    const uint4* w8 = reinterpret_cast<const uint4*>(next_norm_w + (size_t)s * D);
    uint4* o8       = reinterpret_cast<uint4*>(hyper_norm_out + h_off);

    __shared__ float smem[32];
    if (D8 == (int)blockDim.x) {
        int i = threadIdx.x;
        uint4 hv = h8[i];
        uint4 sv = s8[i];
        uint4 wv = w8[i];
        const __hip_bfloat162* hb = reinterpret_cast<const __hip_bfloat162*>(&hv);
        const __hip_bfloat162* sb = reinterpret_cast<const __hip_bfloat162*>(&sv);
        const __hip_bfloat162* wb = reinterpret_cast<const __hip_bfloat162*>(&wv);
        uint4 new_hv;
        __hip_bfloat162* nhb = reinterpret_cast<__hip_bfloat162*>(&new_hv);
        float2 nhf[4];
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hb[j]);
            float2 sf = __bfloat1622float2(sb[j]);
            __hip_bfloat162 nh = q4_floats2bf162(hf.x + w_inj * sf.x, hf.y + w_inj * sf.y);
            nhb[j] = nh;
            nhf[j] = __bfloat1622float2(nh);
            ss += nhf[j].x * nhf[j].x + nhf[j].y * nhf[j].y;
        }
        h8[i] = new_hv;
        ss = q4_block_sum(ss, smem);
        float inv = rsqrtf(ss / (float)D + eps);
        uint4 ov;
        __hip_bfloat162* ob = reinterpret_cast<__hip_bfloat162*>(&ov);
        float r0, r1, r2, r3, r4, r5, r6, r7;
        {
            float2 wf0 = __bfloat1622float2(wb[0]);
            r0 = nhf[0].x * inv * (1.0f + wf0.x); r1 = nhf[0].y * inv * (1.0f + wf0.y);
            ob[0] = q4_floats2bf162(r0, r1);
            float2 wf1 = __bfloat1622float2(wb[1]);
            r2 = nhf[1].x * inv * (1.0f + wf1.x); r3 = nhf[1].y * inv * (1.0f + wf1.y);
            ob[1] = q4_floats2bf162(r2, r3);
            float2 wf2 = __bfloat1622float2(wb[2]);
            r4 = nhf[2].x * inv * (1.0f + wf2.x); r5 = nhf[2].y * inv * (1.0f + wf2.y);
            ob[2] = q4_floats2bf162(r4, r5);
            float2 wf3 = __bfloat1622float2(wb[3]);
            r6 = nhf[3].x * inv * (1.0f + wf3.x); r7 = nhf[3].y * inv * (1.0f + wf3.y);
            ob[3] = q4_floats2bf162(r6, r7);
        }
        o8[i] = ov;
        if (out_fp8) {
            uint2 fv;
            fv.x = q4_f32x4_to_fp8x4_u32(r0, r1, r2, r3);
            fv.y = q4_f32x4_to_fp8x4_u32(r4, r5, r6, r7);
            reinterpret_cast<uint2*>(out_fp8 + h_off)[i] = fv;
        }
        return;
    }
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 hv = h8[i];
        uint4 sv = s8[i];
        const __hip_bfloat162* hb = reinterpret_cast<const __hip_bfloat162*>(&hv);
        const __hip_bfloat162* sb = reinterpret_cast<const __hip_bfloat162*>(&sv);
        uint4 new_hv;
        __hip_bfloat162* nhb = reinterpret_cast<__hip_bfloat162*>(&new_hv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hb[j]);
            float2 sf = __bfloat1622float2(sb[j]);
            __hip_bfloat162 nh = q4_floats2bf162(hf.x + w_inj * sf.x, hf.y + w_inj * sf.y);
            nhb[j] = nh;
            float2 nhf = __bfloat1622float2(nh);
            ss += nhf.x * nhf.x + nhf.y * nhf.y;
        }
        h8[i] = new_hv;
    }
    ss = q4_block_sum(ss, smem);
    float inv = rsqrtf(ss / (float)D + eps);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        uint4 hv = h8[i];
        uint4 wv = w8[i];
        const __hip_bfloat162* hb = reinterpret_cast<const __hip_bfloat162*>(&hv);
        const __hip_bfloat162* wb = reinterpret_cast<const __hip_bfloat162*>(&wv);
        uint4 ov;
        __hip_bfloat162* ob = reinterpret_cast<__hip_bfloat162*>(&ov);
        float rf[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 hf = __bfloat1622float2(hb[j]);
            float2 wf = __bfloat1622float2(wb[j]);
            rf[j * 2 + 0] = hf.x * inv * (1.0f + wf.x);
            rf[j * 2 + 1] = hf.y * inv * (1.0f + wf.y);
            ob[j] = q4_floats2bf162(rf[j * 2 + 0], rf[j * 2 + 1]);
        }
        o8[i] = ov;
        if (out_fp8) {
            uint2 fv;
            fv.x = q4_f32x4_to_fp8x4_u32(rf[0], rf[1], rf[2], rf[3]);
            fv.y = q4_f32x4_to_fp8x4_u32(rf[4], rf[5], rf[6], rf[7]);
            reinterpret_cast<uint2*>(out_fp8 + h_off)[i] = fv;
        }
    }
}

void launch_qwen4_hc_inject_rmsnorm(
    __hip_bfloat16* hyper, const __hip_bfloat16* sub_out,
    const __hip_bfloat16* inj_logits, const __hip_bfloat16* next_norm_w,
    __hip_bfloat16* hyper_norm_out,
    int T, int hc_count, int D, float eps, hipStream_t stream,
    uint8_t* out_fp8) {
    if (T <= 0 || D <= 0) return;
    if ((D & 7) == 0) {
        int threads = (D >= 2048) ? 256 : 128;
        hipLaunchKernelGGL(qwen4_hc_inject_rmsnorm_vec8_kernel, dim3(T * hc_count), dim3(threads), 0, stream,
                           hyper, sub_out, inj_logits, next_norm_w, hyper_norm_out, out_fp8, hc_count, D, eps);
    } else {
        launch_qwen4_hc_inject(hyper, sub_out, inj_logits, hyper, T, hc_count, D, stream);
        launch_qwen4_rmsnorm(hyper, next_norm_w, hyper_norm_out, T, hc_count * D, D, eps, stream, out_fp8);
    }
}

__global__ void qwen4_repeat_hc_kernel(
    const __hip_bfloat16* __restrict__ embed, __hip_bfloat16* __restrict__ hyper_out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * hc_count * D) return;
    int d = idx % D;
    int t = (idx / D) / hc_count;
    hyper_out[idx] = embed[(size_t)t * D + d];
}

void launch_qwen4_repeat_hc(
    const __hip_bfloat16* embed, __hip_bfloat16* hyper_out,
    int T, int hc_count, int D, hipStream_t stream) {
    int n = T * hc_count * D;
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_repeat_hc_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       embed, hyper_out, T, hc_count, D);
}

// ---------------------------------------------------------------------------
// 3. PLE N-gram Embedding Lookup (128-shard FP8) + Gate + Dilated Conv1d
// ---------------------------------------------------------------------------
__global__ void qwen4_ple_ngram_lookup_kernel(
    const int32_t* __restrict__ d_tokens, int T, int32_t eos_token_id,
    int64_t* __restrict__ d_slot_tok_hist,
    const int64_t* __restrict__ d_mult,
    const int64_t* __restrict__ d_head_vs,
    const int64_t* __restrict__ d_head_off,
    const uint8_t* const* __restrict__ d_shard_ptrs,
    int64_t rows_per_shard, float weight_scale,
    __hip_bfloat16* __restrict__ d_out) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;

    auto get_hist = [&](int idx) -> int64_t {
        if (idx < 2) return d_slot_tok_hist[idx];
        return (int64_t)d_tokens[idx - 2];
    };
    int cur_idx = t + 2;
    int64_t s0 = get_hist(cur_idx);
    int64_t prev1 = get_hist(cur_idx - 1);
    int64_t prev2 = get_hist(cur_idx - 2);
    int64_t s1 = (prev1 == (int64_t)eos_token_id) ? (int64_t)eos_token_id : prev1;
    int64_t s2 = (prev1 == (int64_t)eos_token_id || prev2 == (int64_t)eos_token_id)
                     ? (int64_t)eos_token_id
                     : prev2;

    int64_t mixed = (s0 * d_mult[0]) ^ (s1 * d_mult[1]);
    if (h >= 8) {
        mixed ^= (s2 * d_mult[2]);
    }
    int64_t vs = d_head_vs[h];
    int64_t r = mixed % vs;
    if (r < 0) r += vs;
    int64_t global_row = r + d_head_off[h];
    int64_t shard = global_row / rows_per_shard;
    int64_t local_row = global_row % rows_per_shard;

    uint8_t q8 = d_shard_ptrs[shard][local_row * 128 + d];
    float val = q4_fp8_e4m3_to_f32(q8) * weight_scale;
    d_out[(size_t)t * 2048 + h * 128 + d] = __float2bfloat16(val);
}

__global__ void qwen4_ple_update_hist_kernel(
    const int32_t* __restrict__ d_tokens, int T, int64_t* __restrict__ d_slot_tok_hist) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (T >= 2) {
            d_slot_tok_hist[0] = (int64_t)d_tokens[T - 2];
            d_slot_tok_hist[1] = (int64_t)d_tokens[T - 1];
        } else if (T == 1) {
            d_slot_tok_hist[0] = d_slot_tok_hist[1];
            d_slot_tok_hist[1] = (int64_t)d_tokens[0];
        }
    }
}

void launch_qwen4_ple_ngram_lookup(
    const int32_t* d_tokens, int T, int32_t eos_token_id,
    int64_t* d_slot_tok_hist,
    const int64_t* d_layer_multipliers,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_head_offsets,
    const uint8_t* const* d_shard_ptrs,
    int64_t rows_per_shard, float weight_scale,
    __hip_bfloat16* d_out, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_ple_ngram_lookup_kernel, dim3(T, 16), dim3(128), 0, stream,
                       d_tokens, T, eos_token_id, d_slot_tok_hist,
                       d_layer_multipliers, d_head_vocab_sizes, d_head_offsets,
                       d_shard_ptrs, rows_per_shard, weight_scale, d_out);
    hipLaunchKernelGGL(qwen4_ple_update_hist_kernel, dim3(1), dim3(1), 0, stream,
                       d_tokens, T, d_slot_tok_hist);
}

// NVMe-staged PLE dequant: host gathered the FP8 rows into d_staged ([t][h][128]);
// convert to BF16 embeddings. Mirrors Metal qwen4_ple_dequant_staged_kernel
// (models/qwen4/metal/kernels.metal) — same arithmetic as the shard-read path above
// (q4_fp8_e4m3_to_f32 * weight_scale), so resident and staged lookups agree bit-for-bit.
__global__ void qwen4_ple_dequant_staged_kernel(
    const uint8_t* __restrict__ d_staged, int n,
    float weight_scale, __hip_bfloat16* __restrict__ d_out) {
    int gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= n) return;
    float val = q4_fp8_e4m3_to_f32(d_staged[gid]) * weight_scale;
    d_out[gid] = __float2bfloat16(val);
}

void launch_qwen4_ple_dequant_staged(
    const uint8_t* d_staged, int n_rows, float weight_scale,
    __hip_bfloat16* d_out, hipStream_t stream) {
    if (n_rows <= 0) return;
    const int n = n_rows * 128;
    hipLaunchKernelGGL(qwen4_ple_dequant_staged_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
                       d_staged, n, weight_scale, d_out);
}

// Standalone token-history update (already used inside launch_qwen4_ple_ngram_lookup;
// exposed separately so the NVMe staged path can run dequant + update as two launches).
__global__ void qwen4_ple_update_hist_batch_kernel(
    const int32_t* __restrict__ d_tokens, int B, int L,
    int64_t* const* __restrict__ d_slot_tok_hist_ptrs);

void launch_qwen4_ple_update_hist(
    const int32_t* d_tokens, int T, int64_t* d_slot_tok_hist, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_ple_update_hist_kernel, dim3(1), dim3(1), 0, stream,
                       d_tokens, T, d_slot_tok_hist);
}

// Standalone batch token-history update (already used inside
// launch_qwen4_ple_ngram_lookup_batch; exposed for the NVMe staged batch path).
void launch_qwen4_ple_update_hist_batch(
    const int32_t* d_tokens, int B, int L,
    int64_t* const* d_slot_tok_hist_ptrs, hipStream_t stream) {
    if (B <= 0 || L <= 0) return;
    hipLaunchKernelGGL(qwen4_ple_update_hist_batch_kernel, dim3((B + 63) / 64), dim3(64), 0, stream,
                       d_tokens, B, L, d_slot_tok_hist_ptrs);
}

__global__ void qwen4_ple_gate_kernel(
    const __hip_bfloat16* __restrict__ key_norm,
    const __hip_bfloat16* __restrict__ query_norm,
    const __hip_bfloat16* __restrict__ value,
    __hip_bfloat16* __restrict__ gated_out,
    int hc_count, int D) {
    int ts = blockIdx.x;
    int t = ts / hc_count;
    size_t base = (size_t)ts * D;

    __shared__ float smem[32];
    float dot = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        dot += __bfloat162float(key_norm[base + d]) * __bfloat162float(query_norm[base + d]);
    }
    dot = q4_block_sum(dot, smem);
    float g = dot * rsqrtf((float)D);
    float gs = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    float gate = q4_sigmoid(gs);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        gated_out[base + d] = __float2bfloat16(gate * __bfloat162float(value[(size_t)t * D + d]));
    }
}

void launch_qwen4_ple_gate(
    const __hip_bfloat16* key_norm, const __hip_bfloat16* query_norm,
    const __hip_bfloat16* value, __hip_bfloat16* gated_out,
    int T, int hc_count, int D, hipStream_t stream) {
    if (T <= 0 || hc_count <= 0) return;
    hipLaunchKernelGGL(qwen4_ple_gate_kernel, dim3(T * hc_count), dim3(256), 0, stream,
                       key_norm, query_norm, value, gated_out, hc_count, D);
}

__global__ void qwen4_dilated_conv1d_silu_add_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ residual,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* __restrict__ conv_state,
    __hip_bfloat16* __restrict__ out,
    int T, int C, int K, int dilation,
    __hip_bfloat16* __restrict__ snap_states) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int state_len = (K - 1) * dilation;
    float w0 = __bfloat162float(conv_w[(size_t)c * K + 0]);
    float w1 = __bfloat162float(conv_w[(size_t)c * K + 1]);
    float w2 = __bfloat162float(conv_w[(size_t)c * K + 2]);
    float w3 = __bfloat162float(conv_w[(size_t)c * K + 3]);

    float hist[12];
    for (int i = 0; i < state_len; ++i) {
        hist[i] = __bfloat162float(conv_state[(size_t)i * C + c]);
    }
    for (int t = 0; t < T; ++t) {
        float cur = __bfloat162float(x[(size_t)t * C + c]);
        float acc = w0 * hist[0] + w1 * hist[dilation] + w2 * hist[2 * dilation] + w3 * cur;
        float res = __bfloat162float(residual[(size_t)t * C + c]);
        out[(size_t)t * C + c] = __float2bfloat16(res + q4_silu(acc));
        for (int i = 0; i < state_len - 1; ++i) hist[i] = hist[i + 1];
        hist[state_len - 1] = cur;
        if (snap_states) {
            __hip_bfloat16* dst = snap_states + (size_t)t * state_len * C;
            for (int i = 0; i < state_len; ++i) dst[(size_t)i * C + c] = __float2bfloat16(hist[i]);
        }
    }
    for (int i = 0; i < state_len; ++i) {
        conv_state[(size_t)i * C + c] = __float2bfloat16(hist[i]);
    }
}

__global__ void qwen4_ple_ngram_lookup_batch_kernel(
    const int32_t* __restrict__ d_tokens, int L, int32_t eos_token_id,
    int64_t* const* __restrict__ d_slot_tok_hist_ptrs,
    const int64_t* __restrict__ d_mult,
    const int64_t* __restrict__ d_head_vs,
    const int64_t* __restrict__ d_head_off,
    const uint8_t* const* __restrict__ d_shard_ptrs,
    int64_t rows_per_shard, float weight_scale,
    __hip_bfloat16* __restrict__ d_out) {
    int t = blockIdx.x; // 0..L-1
    int h = blockIdx.y; // 0..15
    int b = blockIdx.z; // 0..B-1
    int d = threadIdx.x;
    const int32_t* tok_b = d_tokens + (size_t)b * L;
    const int64_t* hist_b = d_slot_tok_hist_ptrs[b];

    auto get_hist = [&](int idx) -> int64_t {
        if (idx < 2) return hist_b[idx];
        return (int64_t)tok_b[idx - 2];
    };
    int cur_idx = t + 2;
    int64_t s0 = get_hist(cur_idx);
    int64_t prev1 = get_hist(cur_idx - 1);
    int64_t prev2 = get_hist(cur_idx - 2);
    int64_t s1 = (prev1 == (int64_t)eos_token_id) ? (int64_t)eos_token_id : prev1;
    int64_t s2 = (prev1 == (int64_t)eos_token_id || prev2 == (int64_t)eos_token_id)
                     ? (int64_t)eos_token_id
                     : prev2;

    int64_t mixed = (s0 * d_mult[0]) ^ (s1 * d_mult[1]);
    if (h >= 8) mixed ^= (s2 * d_mult[2]);
    int64_t vs = d_head_vs[h];
    int64_t r = mixed % vs;
    if (r < 0) r += vs;
    int64_t global_row = r + d_head_off[h];
    int64_t shard = global_row / rows_per_shard;
    int64_t local_row = global_row % rows_per_shard;

    uint8_t q8 = d_shard_ptrs[shard][local_row * 128 + d];
    float val = q4_fp8_e4m3_to_f32(q8) * weight_scale;
    d_out[(size_t)(b * L + t) * 2048 + h * 128 + d] = __float2bfloat16(val);
}

__global__ void qwen4_ple_update_hist_batch_kernel(
    const int32_t* __restrict__ d_tokens, int B, int L,
    int64_t* const* __restrict__ d_slot_tok_hist_ptrs) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const int32_t* tok_b = d_tokens + (size_t)b * L;
    int64_t* hist_b = d_slot_tok_hist_ptrs[b];
    if (L >= 2) {
        hist_b[0] = (int64_t)tok_b[L - 2];
        hist_b[1] = (int64_t)tok_b[L - 1];
    } else if (L == 1) {
        hist_b[0] = hist_b[1];
        hist_b[1] = (int64_t)tok_b[0];
    }
}

void launch_qwen4_ple_ngram_lookup_batch(
    const int32_t* d_tokens, int B, int L, int32_t eos_token_id,
    int64_t* const* d_slot_tok_hist_ptrs,
    const int64_t* d_layer_multipliers,
    const int64_t* d_head_vocab_sizes,
    const int64_t* d_head_offsets,
    const uint8_t* const* d_shard_ptrs,
    int64_t rows_per_shard, float ngram_weight_scale,
    __hip_bfloat16* d_out, hipStream_t stream) {
    if (B <= 0 || L <= 0) return;
    hipLaunchKernelGGL(qwen4_ple_ngram_lookup_batch_kernel, dim3(L, 16, B), dim3(128), 0, stream,
                       d_tokens, L, eos_token_id, d_slot_tok_hist_ptrs,
                       d_layer_multipliers, d_head_vocab_sizes, d_head_offsets,
                       d_shard_ptrs, rows_per_shard, ngram_weight_scale, d_out);
    hipLaunchKernelGGL(qwen4_ple_update_hist_batch_kernel, dim3((B + 63) / 64), dim3(64), 0, stream,
                       d_tokens, B, L, d_slot_tok_hist_ptrs);
}

__global__ void qwen4_dilated_conv1d_silu_add_batch_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ residual,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* const* __restrict__ d_conv_state_ptrs,
    __hip_bfloat16* __restrict__ out,
    int L, int C, int K, int dilation,
    __hip_bfloat16* const* __restrict__ d_snap_state_ptrs) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C) return;
    int state_len = (K - 1) * dilation;
    float w0 = __bfloat162float(conv_w[(size_t)c * K + 0]);
    float w1 = __bfloat162float(conv_w[(size_t)c * K + 1]);
    float w2 = __bfloat162float(conv_w[(size_t)c * K + 2]);
    float w3 = __bfloat162float(conv_w[(size_t)c * K + 3]);

    __hip_bfloat16* conv_state = d_conv_state_ptrs[b];
    __hip_bfloat16* snap_states = d_snap_state_ptrs ? d_snap_state_ptrs[b] : nullptr;
    float hist[12];
    for (int i = 0; i < state_len; ++i) {
        hist[i] = __bfloat162float(conv_state[(size_t)i * C + c]);
    }
    size_t tok_base = (size_t)b * L;
    for (int t = 0; t < L; ++t) {
        size_t gt = tok_base + t;
        float cur = __bfloat162float(x[gt * C + c]);
        float acc = w0 * hist[0] + w1 * hist[dilation] + w2 * hist[2 * dilation] + w3 * cur;
        float res = __bfloat162float(residual[gt * C + c]);
        out[gt * C + c] = __float2bfloat16(res + q4_silu(acc));
        for (int i = 0; i < state_len - 1; ++i) hist[i] = hist[i + 1];
        hist[state_len - 1] = cur;
        if (snap_states) {
            __hip_bfloat16* dst = snap_states + (size_t)t * state_len * C;
            for (int i = 0; i < state_len; ++i) dst[(size_t)i * C + c] = __float2bfloat16(hist[i]);
        }
    }
    for (int i = 0; i < state_len; ++i) {
        conv_state[(size_t)i * C + c] = __float2bfloat16(hist[i]);
    }
}

void launch_qwen4_dilated_conv1d_silu_add_batch(
    const __hip_bfloat16* x, const __hip_bfloat16* residual,
    const __hip_bfloat16* conv_w, __hip_bfloat16* const* d_conv_state_ptrs,
    __hip_bfloat16* out, int B, int L, int C, int K, int dilation, hipStream_t stream,
    __hip_bfloat16* const* d_snap_state_ptrs) {
    if (B <= 0 || L <= 0 || C <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_dilated_conv1d_silu_add_batch_kernel, dim3((C + threads - 1) / threads, B), dim3(threads), 0, stream,
                       x, residual, conv_w, d_conv_state_ptrs, out, L, C, K, dilation, d_snap_state_ptrs);
}

void launch_qwen4_dilated_conv1d_silu_add(
    const __hip_bfloat16* x, const __hip_bfloat16* residual,
    const __hip_bfloat16* conv_w, __hip_bfloat16* conv_state,
    __hip_bfloat16* out, int T, int C, int K, int dilation, hipStream_t stream,
    __hip_bfloat16* snap_states) {
    if (T <= 0 || C <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_dilated_conv1d_silu_add_kernel, dim3((C + threads - 1) / threads), dim3(threads), 0, stream,
                       x, residual, conv_w, conv_state, out, T, C, K, dilation, snap_states);
}

// ---------------------------------------------------------------------------
// 4. Linear Attention (Gated DeltaNet)
// ---------------------------------------------------------------------------
__global__ void qwen4_causal_conv1d_silu_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* __restrict__ conv_state,
    __hip_bfloat16* __restrict__ out,
    int T, int C, int K,
    __hip_bfloat16* __restrict__ snap_states) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = __bfloat162float(conv_w[(size_t)c * K + 0]);
    float w1 = __bfloat162float(conv_w[(size_t)c * K + 1]);
    float w2 = __bfloat162float(conv_w[(size_t)c * K + 2]);
    float w3 = __bfloat162float(conv_w[(size_t)c * K + 3]);
    float s0 = __bfloat162float(conv_state[0 * (size_t)C + c]);
    float s1 = __bfloat162float(conv_state[1 * (size_t)C + c]);
    float s2 = __bfloat162float(conv_state[2 * (size_t)C + c]);
    for (int t = 0; t < T; ++t) {
        float cur = __bfloat162float(x[(size_t)t * C + c]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[(size_t)t * C + c] = __float2bfloat16(q4_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (snap_states) {
            __hip_bfloat16* dst = snap_states + (size_t)t * 3 * C;
            dst[0 * (size_t)C + c] = __float2bfloat16(s0);
            dst[1 * (size_t)C + c] = __float2bfloat16(s1);
            dst[2 * (size_t)C + c] = __float2bfloat16(s2);
        }
    }
    conv_state[0 * (size_t)C + c] = __float2bfloat16(s0);
    conv_state[1 * (size_t)C + c] = __float2bfloat16(s1);
    conv_state[2 * (size_t)C + c] = __float2bfloat16(s2);
}

// 2D-tiled parallel causal depthwise conv1d (K=4) + SiLU for prefill (snap_states == nullptr)
__global__ void qwen4_causal_conv1d_silu_tiled_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ conv_w,
    const __hip_bfloat16* __restrict__ conv_state,
    __hip_bfloat16* __restrict__ out,
    int T, int C, int stride) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int t_start = blockIdx.y * 32;
    int t_end = (t_start + 32 < T) ? (t_start + 32) : T;

    float w0 = __bfloat162float(conv_w[(size_t)c * 4 + 0]);
    float w1 = __bfloat162float(conv_w[(size_t)c * 4 + 1]);
    float w2 = __bfloat162float(conv_w[(size_t)c * 4 + 2]);
    float w3 = __bfloat162float(conv_w[(size_t)c * 4 + 3]);

    auto load_x = [&](int t_idx) -> float {
        if (t_idx < 0) return __bfloat162float(conv_state[(size_t)(t_idx + 3) * C + c]);
        return __bfloat162float(x[(size_t)t_idx * stride + c]);
    };

    float s0 = load_x(t_start - 3);
    float s1 = load_x(t_start - 2);
    float s2 = load_x(t_start - 1);
    for (int t = t_start; t < t_end; ++t) {
        float cur = __bfloat162float(x[(size_t)t * stride + c]);
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[(size_t)t * C + c] = __float2bfloat16(q4_silu(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }
}

// Consume QKV directly in the tiled convolution. Only the final three rows
// survive in convolution state. This launch follows *all* readers of old state.
__global__ void qwen4_unpack_linear_gfx1100_kernel(
    const uint4* __restrict__ packed, uint4* __restrict__ state,
    uint4* __restrict__ z, uint4* __restrict__ a, uint4* __restrict__ b, int T) {
    constexpr int C = 8192 / 8, Z = 4096 / 8, H = 32 / 8;
    constexpr int tail = Z + 2 * H, stride = C + tail;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 3 * C) {
        state[idx] = packed[(size_t)(T - 3 + idx / C) * stride + idx % C];
        return;
    }
    idx -= 3 * C;
    if (idx >= T * tail) return;
    const int row = idx / tail, col = idx % tail;
    const uint4 v = packed[(size_t)row * stride + C + col];
    if (col < Z) z[row * Z + col] = v;
    else if (col < Z + H) a[row * H + col - Z] = v;
    else b[row * H + col - Z - H] = v;
}

bool try_qwen4_projected_conv_gfx1100(
    const __hip_bfloat16* packed, const __hip_bfloat16* weights, __hip_bfloat16* state,
    __hip_bfloat16* out, __hip_bfloat16* z, __hip_bfloat16* a, __hip_bfloat16* b,
    int T, hipStream_t stream) {
    if (T < 32 || !q4_host_is_gfx1100() || !q4_gfx1100_enabled("WARPGRID_Q4_PROJECTED_CONV"))
        return false;
    constexpr int C = 8192, tail = 4096 + 2 * 32;
    hipLaunchKernelGGL(qwen4_causal_conv1d_silu_tiled_kernel, dim3(C / 256, (T + 31) / 32), 256, 0, stream,
                       packed, weights, state, out, T, C, C + tail);
    const int n = (T * tail + 3 * C) / 8;
    hipLaunchKernelGGL(qwen4_unpack_linear_gfx1100_kernel, dim3((n + 255) / 256), 256, 0, stream,
                       reinterpret_cast<const uint4*>(packed), reinterpret_cast<uint4*>(state),
                       reinterpret_cast<uint4*>(z), reinterpret_cast<uint4*>(a), reinterpret_cast<uint4*>(b), T);
    return true;
}

__global__ void qwen4_causal_conv1d_state_update_kernel(
    const __hip_bfloat16* __restrict__ x,
    __hip_bfloat16* __restrict__ conv_state,
    int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    // T >= 3 guaranteed by caller
    conv_state[0 * (size_t)C + c] = x[(size_t)(T - 3) * C + c];
    conv_state[1 * (size_t)C + c] = x[(size_t)(T - 2) * C + c];
    conv_state[2 * (size_t)C + c] = x[(size_t)(T - 1) * C + c];
}

void launch_qwen4_causal_conv1d_silu(
    const __hip_bfloat16* x, const __hip_bfloat16* conv_w, __hip_bfloat16* conv_state,
    __hip_bfloat16* out, int T, int C, int K, hipStream_t stream,
    __hip_bfloat16* snap_states) {
    if (T <= 0 || C <= 0) return;
    int threads = 256;
    if (snap_states == nullptr && K == 4 && T >= 32) {
        dim3 grid((C + threads - 1) / threads, (T + 31) / 32);
        hipLaunchKernelGGL(qwen4_causal_conv1d_silu_tiled_kernel, grid, dim3(threads), 0, stream,
                           x, conv_w, conv_state, out, T, C, C);
        hipLaunchKernelGGL(qwen4_causal_conv1d_state_update_kernel, dim3((C + threads - 1) / threads), dim3(threads), 0, stream,
                           x, conv_state, T, C);
        return;
    }
    hipLaunchKernelGGL(qwen4_causal_conv1d_silu_kernel, dim3((C + threads - 1) / threads), dim3(threads), 0, stream,
                       x, conv_w, conv_state, out, T, C, K, snap_states);
}

// 8 blocks per V-head (16 cols/block, 8 sub-groups of 16 rows each, 100% coalesced 64B loads/stores)
__global__ void qwen4_gated_delta_rule_kernel(
    const __hip_bfloat16* __restrict__ qkv_conv,
    const __hip_bfloat16* __restrict__ a_in,
    const __hip_bfloat16* __restrict__ b_in,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    int T, int num_k_heads, int num_v_heads, int head_dim,
    float* __restrict__ snap_states) {
    int hv = blockIdx.x;
    int col_blk = blockIdx.y; // 0..7
    int hk = hv / (num_v_heads / num_k_heads);
    int tid = threadIdx.x;    // 0..127
    int col_local = tid & 15; // 0..15 (contiguous threads -> contiguous columns j!)
    int sub = tid >> 4;       // 0..7  (owns rows sub*16 .. sub*16+15)
    int j = col_blk * 16 + col_local;
    int i_base = sub * 16;

    int key_dim = num_k_heads * head_dim;
    int val_dim = num_v_heads * head_dim;
    int qkv_stride = key_dim * 2 + val_dim;

    float* S_head = state + (size_t)hv * head_dim * head_dim;
    float s_reg[16];
    #pragma unroll 4
    for (int r = 0; r < 16; ++r) {
        s_reg[r] = S_head[(i_base + r) * 128 + j];
    }
    // Save S_pre once before the loop (7x less HBM traffic than per-step snapshots!)
    if (snap_states) {
        float* S_pre = snap_states + (size_t)hv * head_dim * head_dim;
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            S_pre[(i_base + r) * 128 + j] = s_reg[r];
        }
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float smem[32];
    __shared__ float s_red[4][16];

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float q_scale = rsqrtf((float)head_dim);

    auto reduce_col = [&](float val) -> float {
        // Reduce across sub = 0..7 for each col_local = 0..15
        val += __shfl_xor(val, 16);
        if (warpSize == 64) {
            val += __shfl_xor(val, 32);
            int wid = tid >> 6; // 0..1
            if ((sub & 3) == 0) s_red[wid][col_local] = val;
            __syncthreads();
            float res = s_red[0][col_local] + s_red[1][col_local];
            __syncthreads();
            return res;
        } else {
            int wid = tid >> 5; // 0..3
            if ((sub & 1) == 0) s_red[wid][col_local] = val;
            __syncthreads();
            float res = s_red[0][col_local] + s_red[1][col_local] + s_red[2][col_local] + s_red[3][col_local];
            __syncthreads();
            return res;
        }
    };

    for (int t = 0; t < T; ++t) {
        const __hip_bfloat16* row = qkv_conv + (size_t)t * qkv_stride;
        float q_val = __bfloat162float(row[hk * 128 + tid]);
        float k_val = __bfloat162float(row[key_dim + hk * 128 + tid]);
        float v_val = __bfloat162float(row[2 * key_dim + hv * 128 + j]);

        float q_ss = q4_block_sum(q_val * q_val, smem);
        s_q[tid] = q_val * rsqrtf(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_block_sum(k_val * k_val, smem);
        s_k[tid] = k_val * rsqrtf(k_ss + 1e-6f);
        __syncthreads();

        float a_val = __bfloat162float(a_in[(size_t)t * num_v_heads + hv]);
        float b_val = __bfloat162float(b_in[(size_t)t * num_v_heads + hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            float s_ij = s_reg[r] * decay;
            s_reg[r] = s_ij;
            kv_mem = fmaf(s_ij, s_k[i_base + r], kv_mem);
        }
        kv_mem = reduce_col(kv_mem);

        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            float s_ij = fmaf(s_k[i_base + r], delta, s_reg[r]);
            s_reg[r] = s_ij;
            o_j = fmaf(s_ij, s_q[i_base + r], o_j);
        }
        o_j = reduce_col(o_j);

        if (sub == 0) {
            out[(size_t)t * val_dim + hv * 128 + j] = __float2bfloat16(o_j);
        }
    }

    #pragma unroll 4
    for (int r = 0; r < 16; ++r) {
        S_head[(i_base + r) * 128 + j] = s_reg[r];
    }
}

#include "delta_prefill_gfx1100.hiph"

void launch_qwen4_gated_delta_rule(
    const __hip_bfloat16* qkv_conv, const __hip_bfloat16* a, const __hip_bfloat16* b,
    const __hip_bfloat16* A_log, const __hip_bfloat16* dt_bias,
    float* state, __hip_bfloat16* out,
    int T, int num_k_heads, int num_v_heads, int head_dim, hipStream_t stream,
    float* snap_states, std::span<__hip_bfloat16> scratch) {
    if (T <= 0 || num_v_heads <= 0) return;
    if (!snap_states && T >= 16 && num_k_heads == 16 && num_v_heads == 32 && head_dim == 128 &&
        scratch.size_bytes() >= sizeof(gfx1100_gdn::Tile) * 16 * ((T + 15) / 16) &&
        reinterpret_cast<uintptr_t>(scratch.data()) % alignof(gfx1100_gdn::Tile) == 0 && q4_host_is_gfx1100()) {
        gfx1100_gdn::launch(qkv_conv, a, b, A_log, dt_bias, state, out, T, scratch.data(), stream);
        return;
    }
    hipLaunchKernelGGL(qwen4_gated_delta_rule_kernel, dim3(num_v_heads, 8), dim3(128), 0, stream,
                       qkv_conv, a, b, A_log, dt_bias, state, out, T, num_k_heads, num_v_heads, head_dim, snap_states);
}

// ---------------------------------------------------------------------------
// 4b. Chunked WY-representation Gated DeltaNet Prefill (C=64, HD=128, CDNA 4 gfx950)
// ---------------------------------------------------------------------------
bool qwen4_rocm_supports_chunked_deltanet() {
    return q4_host_is_gfx950();
}

bool qwen4_rocm_supports_chunked_deltanet_prefill() {
    return q4_host_is_gfx950() || q4_host_is_gfx11_wmma();
}

__global__ void qwen4_deltanet_chunk_prep_kernel(
    const __hip_bfloat16* __restrict__ qkv_conv,
    const __hip_bfloat16* __restrict__ a_in,
    const __hip_bfloat16* __restrict__ b_in,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    __hip_bfloat16* __restrict__ Q_buf,
    __hip_bfloat16* __restrict__ K_buf,
    __hip_bfloat16* __restrict__ Q_scaled,
    __hip_bfloat16* __restrict__ K_scaled,
    __hip_bfloat16* __restrict__ K_beta_g,
    __hip_bfloat16* __restrict__ V_beta,
    float* __restrict__ G_buf,
    float* __restrict__ G_last,
    float* __restrict__ beta_buf,
    int num_k_heads, int num_v_heads, int num_chunks) {
    constexpr int C = 64;
    constexpr int D = 128;
    int hv = blockIdx.x;
    int c  = blockIdx.y;
    int tid = threadIdx.x; // 0..127
    int hk = hv / (num_v_heads / num_k_heads);

    int key_dim = num_k_heads * D;
    int val_dim = num_v_heads * D;
    int qkv_stride = key_dim * 2 + val_dim;
    int t0 = c * C;

    __shared__ float s_g[C];
    __shared__ float s_beta[C];
    __shared__ float smem[32];

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float q_scale = rsqrtf((float)D);

    if (tid < C) {
        int t = t0 + tid;
        float a_val = __bfloat162float(a_in[(size_t)t * num_v_heads + hv]);
        float b_val = __bfloat162float(b_in[(size_t)t * num_v_heads + hv]);
        s_g[tid] = neg_exp_A * q4_softplus(a_val + dt_b);
        s_beta[tid] = q4_sigmoid(b_val);
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < C; ++i) {
            acc += s_g[i];
            s_g[i] = acc;
        }
        G_last[(size_t)hv * num_chunks + c] = acc;
    }
    __syncthreads();

    size_t hc_idx = (size_t)hv * num_chunks + c;
    if (tid < C) {
        G_buf[hc_idx * C + tid] = s_g[tid];
        beta_buf[hc_idx * C + tid] = s_beta[tid];
    }

    float G_end = s_g[C - 1];
    size_t base_hc = hc_idx * (size_t)C * D;
    for (int i = 0; i < C; ++i) {
        const __hip_bfloat16* row = qkv_conv + (size_t)(t0 + i) * qkv_stride;
        float q_val = __bfloat162float(row[hk * D + tid]);
        float k_val = __bfloat162float(row[key_dim + hk * D + tid]);
        float v_val = __bfloat162float(row[2 * key_dim + hv * D + tid]);

        float q_ss = q4_block_sum(q_val * q_val, smem);
        float k_ss = q4_block_sum(k_val * k_val, smem);

        float qn = q_val * rsqrtf(q_ss + 1e-6f) * q_scale;
        float kn = k_val * rsqrtf(k_ss + 1e-6f);

        float Gt = s_g[i];
        float bt = s_beta[i];
        float exp_Gt = expf(Gt);
        float exp_end_m_Gt = expf(G_end - Gt);

        size_t off = base_hc + (size_t)i * D + tid;
        Q_buf[off]    = __float2bfloat16(qn);
        K_buf[off]    = __float2bfloat16(kn);
        Q_scaled[off] = __float2bfloat16(qn * exp_Gt);
        K_scaled[off] = __float2bfloat16(kn * exp_end_m_Gt);
        K_beta_g[off] = __float2bfloat16(kn * (bt * exp_Gt));
        V_beta[off]   = __float2bfloat16(v_val * bt);
    }
}

__global__ void qwen4_deltanet_chunk_wy_solve_kernel(
    const float* __restrict__ A_raw,
    const float* __restrict__ M_raw,
    __hip_bfloat16* __restrict__ T_wy_out,
    __hip_bfloat16* __restrict__ M_out,
    const float* __restrict__ G_buf,
    const float* __restrict__ beta_buf,
    int num_chunks) {
    constexpr int C = 64;
    int hv = blockIdx.x;
    int c  = blockIdx.y;
    int j  = threadIdx.x; // 0..63
    size_t hc_idx = (size_t)hv * num_chunks + c;

    __shared__ float s_G[C];
    __shared__ float s_beta[C];
    __shared__ float s_A[C][C + 1];
    __shared__ float s_T[C][C + 1];

    s_G[j] = G_buf[hc_idx * C + j];
    s_beta[j] = beta_buf[hc_idx * C + j];
    __syncthreads();

    size_t base = hc_idx * (size_t)C * C;
    float Gj = s_G[j];
    for (int i = 0; i < C; ++i) {
        float g_diff = s_G[i] - Gj;
        float m_val = (i >= j) ? (M_raw[base + i * C + j] * expf(g_diff)) : 0.0f;
        M_out[base + i * C + j] = __float2bfloat16(m_val);
        float a_val = (i > j) ? (A_raw[base + i * C + j] * s_beta[i] * expf(g_diff)) : 0.0f;
        s_A[i][j] = a_val;
        s_T[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (int i = 1; i < C; ++i) {
        if (j < i) {
            float sum = -s_A[i][j];
            #pragma unroll 4
            for (int k = j + 1; k < i; ++k) {
                sum -= s_A[i][k] * s_T[k][j];
            }
            s_T[i][j] = sum;
        }
        __syncthreads();
    }

    for (int i = 0; i < C; ++i) {
        T_wy_out[base + i * C + j] = __float2bfloat16(s_T[i][j]);
    }
}

// Fused inter-chunk DeltaNet recurrence on CDNA 4 (gfx950):
// Keeps S[128, 32] FP32 in VGPRs across ALL nc chunks using mfma_f32_16x16x32_bf16!
// Grid: (num_v_heads, 4), Block: 256 (4 wave64s)
__global__ void qwen4_deltanet_recurrence_gfx950_kernel(
    float* __restrict__ state,                // [H, 128, 128] FP32
    __hip_bfloat16* __restrict__ U_buf,       // [H, nc, 64, 128] BF16 (in/out)
    __hip_bfloat16* __restrict__ O_buf,       // [H, nc, 64, 128] BF16 (out)
    const __hip_bfloat16* __restrict__ W_buf, // [H, nc, 64, 128] BF16
    const __hip_bfloat16* __restrict__ Qs_buf,// [H, nc, 64, 128] BF16
    const __hip_bfloat16* __restrict__ Ks_buf,// [H, nc, 64, 128] BF16
    const float* __restrict__ G_last,         // [H, nc] FP32
    int num_chunks) {
#if defined(__gfx950__)
    const int hv = blockIdx.x;
    const int col_start = blockIdx.y * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;   // 0..3
    const int lane = tid & 63;
    const int r    = lane & 15;  // 0..15
    const int kgrp = lane >> 4;  // 0..3

    float* S_head = state + (size_t)hv * 128 * 128;
    q4_f32x4_t S_reg[2][2];
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int r_base = wid * 32 + ri * 16 + kgrp * 4;
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            int c_g = col_start + ci * 16 + r;
            S_reg[ri][ci][0] = S_head[(r_base + 0) * 128 + c_g];
            S_reg[ri][ci][1] = S_head[(r_base + 1) * 128 + c_g];
            S_reg[ri][ci][2] = S_head[(r_base + 2) * 128 + c_g];
            S_reg[ri][ci][3] = S_head[(r_base + 3) * 128 + c_g];
        }
    }

    __shared__ short s_X[64][128];   // 16 KB: W_c, Qs_c, Ks_c
    __shared__ short s_ST[32][128];  //  8 KB: S_bf16 transposed [lc][row]
    __shared__ short s_UT[32][64];   //  4 KB: updated U_c transposed [lc][t]

    const size_t h_base = (size_t)hv * num_chunks * 64 * 128;

    auto load_64x128 = [&](const __hip_bfloat16* src) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int u = step * 256 + tid;
            int row = u >> 4;
            int d8 = u & 15;
            *reinterpret_cast<uint4*>(&s_X[row][d8 * 8]) =
                *reinterpret_cast<const uint4*>(src + (size_t)row * 128 + d8 * 8);
        }
    };

    for (int c = 0; c < num_chunks; ++c) {
        const size_t c_base = h_base + (size_t)c * 64 * 128;
        const float decay = expf(G_last[(size_t)hv * num_chunks + c]);

        // 1. Snapshot S_reg -> s_ST (BF16) and scale S_reg *= decay
        #pragma unroll
        for (int ri = 0; ri < 2; ++ri) {
            int r_base = wid * 32 + ri * 16 + kgrp * 4;
            #pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                int lc = ci * 16 + r;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s_ST[lc][r_base + i] = q4_f32_to_bf16_bits(S_reg[ri][ci][i]);
                    S_reg[ri][ci][i] *= decay;
                }
            }
        }

        // 2. U_c[64, 32] -= W_c[64, 128] @ S[128, 32]
        load_64x128(W_buf + c_base);
        __syncthreads();
        {
            q4_f32x4_t acc[2] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            int t_base = wid * 16;
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                int k_off = k + kgrp * 8;
                q4_bf16x8_t a  = *reinterpret_cast<const q4_bf16x8_t*>(&s_X[t_base + r][k_off]);
                q4_bf16x8_t b0 = *reinterpret_cast<const q4_bf16x8_t*>(&s_ST[0  + r][k_off]);
                q4_bf16x8_t b1 = *reinterpret_cast<const q4_bf16x8_t*>(&s_ST[16 + r][k_off]);
                acc[0] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b0, acc[0], 0, 0, 0);
                acc[1] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b1, acc[1], 0, 0, 0);
            }
            __hip_bfloat16* U_c = U_buf + c_base;
            #pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                int lc = ci * 16 + r;
                int gc = col_start + lc;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int t = t_base + kgrp * 4 + i;
                    float u_old = __bfloat162float(U_c[(size_t)t * 128 + gc]);
                    short u_bits = q4_f32_to_bf16_bits(u_old - acc[ci][i]);
                    *reinterpret_cast<short*>(&U_c[(size_t)t * 128 + gc]) = u_bits;
                    s_UT[lc][t] = u_bits;
                }
            }
        }
        __syncthreads();

        // 3. O_c[64, 32] = Qs_c[64, 128] @ S[128, 32]
        load_64x128(Qs_buf + c_base);
        __syncthreads();
        {
            q4_f32x4_t acc[2] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
            int t_base = wid * 16;
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                int k_off = k + kgrp * 8;
                q4_bf16x8_t a  = *reinterpret_cast<const q4_bf16x8_t*>(&s_X[t_base + r][k_off]);
                q4_bf16x8_t b0 = *reinterpret_cast<const q4_bf16x8_t*>(&s_ST[0  + r][k_off]);
                q4_bf16x8_t b1 = *reinterpret_cast<const q4_bf16x8_t*>(&s_ST[16 + r][k_off]);
                acc[0] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b0, acc[0], 0, 0, 0);
                acc[1] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b1, acc[1], 0, 0, 0);
            }
            __hip_bfloat16* O_c = O_buf + c_base;
            #pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                int gc = col_start + ci * 16 + r;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int t = t_base + kgrp * 4 + i;
                    O_c[(size_t)t * 128 + gc] = __float2bfloat16(acc[ci][i]);
                }
            }
        }
        __syncthreads();

        // 4. S_reg[128, 32] += Ks_c^T[128, 64] @ U_c[64, 32]
        load_64x128(Ks_buf + c_base);
        __syncthreads();
        {
            #pragma unroll
            for (int k = 0; k < 64; k += 32) {
                int k_off = k + kgrp * 8;
                q4_bf16x8_t b0 = *reinterpret_cast<const q4_bf16x8_t*>(&s_UT[0  + r][k_off]);
                q4_bf16x8_t b1 = *reinterpret_cast<const q4_bf16x8_t*>(&s_UT[16 + r][k_off]);
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    int dr = wid * 32 + ri * 16 + r;
                    q4_bf16x8_t a;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        a[j] = s_X[k_off + j][dr];
                    }
                    S_reg[ri][0] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b0, S_reg[ri][0], 0, 0, 0);
                    S_reg[ri][1] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b1, S_reg[ri][1], 0, 0, 0);
                }
            }
        }
        __syncthreads();
    }

    // Store final S_reg back to global FP32 state
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int r_base = wid * 32 + ri * 16 + kgrp * 4;
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            int c_g = col_start + ci * 16 + r;
            S_head[(r_base + 0) * 128 + c_g] = S_reg[ri][ci][0];
            S_head[(r_base + 1) * 128 + c_g] = S_reg[ri][ci][1];
            S_head[(r_base + 2) * 128 + c_g] = S_reg[ri][ci][2];
            S_head[(r_base + 3) * 128 + c_g] = S_reg[ri][ci][3];
        }
    }
#endif
}

// Fused transpose [H, T_chunks, 128] -> [T_chunks, H, 128] + 1-centered RMSNorm * gate(z)
// 1 wave64 per row (64 lanes x 2 elems = 128), 4 waves/block = 4 rows/block, zero __syncthreads()!
__global__ void qwen4_deltanet_chunk_out_rmsnorm_gated_w64_kernel(
    const __hip_bfloat16* __restrict__ O_buf,
    const __hip_bfloat16* __restrict__ z,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int T_chunks, int num_v_heads, float eps, bool use_sigmoid) {
    int wid  = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int row  = blockIdx.x * 4 + wid;
    if (row >= T_chunks * num_v_heads) return;
    int t  = row / num_v_heads;
    int hv = row - t * num_v_heads;

    size_t src_off = ((size_t)hv * T_chunks + t) * 128 + lane * 2;
    size_t dst_off = (size_t)row * 128 + lane * 2;

    __hip_bfloat162 ov = *reinterpret_cast<const __hip_bfloat162*>(O_buf + src_off);
    float2 f0 = __bfloat1622float2(ov);
    float ss = f0.x * f0.x + f0.y * f0.y;
    ss = __shfl(q4_warp_sum(ss), 0);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    float2 w0 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(w + lane * 2));
    float2 z0 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(z + dst_off));

    auto apply = [&](float v, float wi, float zi) -> float {
        float vn = __bfloat162float(__float2bfloat16(v * inv)) * wi;
        float g = use_sigmoid ? q4_sigmoid(zi) : q4_silu(zi);
        return vn * g;
    };
    *reinterpret_cast<__hip_bfloat162*>(out + dst_off) =
        q4_floats2bf162(apply(f0.x, w0.x, z0.x), apply(f0.y, w0.y, z0.y));
}

void launch_qwen4_deltanet_chunk_prep(
    const __hip_bfloat16* qkv_conv, const __hip_bfloat16* a, const __hip_bfloat16* b,
    const __hip_bfloat16* A_log, const __hip_bfloat16* dt_bias,
    __hip_bfloat16* Q_buf, __hip_bfloat16* K_buf, __hip_bfloat16* Q_scaled, __hip_bfloat16* K_scaled,
    __hip_bfloat16* K_beta_g, __hip_bfloat16* V_beta, float* G_buf, float* G_last, float* beta_buf,
    int T_chunks, int num_k_heads, int num_v_heads, int head_dim, int chunk_size, hipStream_t stream) {
    (void)head_dim;
    int num_chunks = T_chunks / chunk_size;
    if (num_chunks <= 0) return;
    hipLaunchKernelGGL(qwen4_deltanet_chunk_prep_kernel, dim3(num_v_heads, num_chunks), dim3(128), 0, stream,
                       qkv_conv, a, b, A_log, dt_bias,
                       Q_buf, K_buf, Q_scaled, K_scaled, K_beta_g, V_beta, G_buf, G_last, beta_buf,
                       num_k_heads, num_v_heads, num_chunks);
}

void launch_qwen4_deltanet_chunk_wy_solve(
    const float* A_raw, const float* M_raw,
    __hip_bfloat16* T_wy_out, __hip_bfloat16* M_out,
    const float* G_buf, const float* beta_buf,
    int num_v_heads, int num_chunks, int chunk_size, hipStream_t stream) {
    (void)chunk_size;
    if (num_chunks <= 0) return;
    hipLaunchKernelGGL(qwen4_deltanet_chunk_wy_solve_kernel, dim3(num_v_heads, num_chunks), dim3(64), 0, stream,
                       A_raw, M_raw, T_wy_out, M_out, G_buf, beta_buf, num_chunks);
}

__global__ void qwen4_deltanet_recurrence_gfx11_kernel(
    float* __restrict__ state,
    __hip_bfloat16* __restrict__ U_buf,
    __hip_bfloat16* __restrict__ O_buf,
    const __hip_bfloat16* __restrict__ W_buf,
    const __hip_bfloat16* __restrict__ Qs_buf,
    const __hip_bfloat16* __restrict__ Ks_buf,
    const float* __restrict__ G_last,
    int num_chunks) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__)
    const int hv = blockIdx.x;
    const int col_start = blockIdx.y * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int ml   = lane & 15;
    const int half = lane >> 4;

    float* S_head = state + (size_t)hv * 128 * 128;
    q4_f32x8_t S_reg[2];
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c_g = col_start + ci * 16 + ml;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = wid * 16 + 2 * j + half;
            S_reg[ci][j] = S_head[(size_t)row * 128 + c_g];
        }
    }

    __shared__ __align__(32) short s_X[64][128];
    __shared__ __align__(32) short s_ST[32][128];
    __shared__ __align__(32) short s_UT[32][64];

    const size_t h_base = (size_t)hv * num_chunks * 64 * 128;

    auto load_64x128 = [&](const __hip_bfloat16* src) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int u = step * 256 + tid;
            int row = u >> 4;
            int d8 = u & 15;
            *reinterpret_cast<uint4*>(&s_X[row][d8 * 8]) =
                *reinterpret_cast<const uint4*>(src + (size_t)row * 128 + d8 * 8);
        }
    };

    const int wt = wid >> 1;
    const int wci = wid & 1;
    const int t_base = wt * 16;
    const int lc_w = wci * 16 + ml;
    const int gc_w = col_start + lc_w;

    for (int c = 0; c < num_chunks; ++c) {
        const size_t c_base = h_base + (size_t)c * 64 * 128;
        const float decay = expf(G_last[(size_t)hv * num_chunks + c]);

        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            int lc = ci * 16 + ml;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = wid * 16 + 2 * j + half;
                s_ST[lc][row] = q4_f32_to_bf16_bits(S_reg[ci][j]);
                S_reg[ci][j] *= decay;
            }
        }

        load_64x128(W_buf + c_base);
        __syncthreads();
        {
            q4_f32x8_t acc0 = {0,0,0,0,0,0,0,0};
            q4_f32x8_t acc1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                q4_s16x16_t a0 = *reinterpret_cast<const q4_s16x16_t*>(&s_X[t_base + ml][k]);
                q4_s16x16_t b0 = *reinterpret_cast<const q4_s16x16_t*>(&s_ST[lc_w][k]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc0);
                q4_s16x16_t a1 = *reinterpret_cast<const q4_s16x16_t*>(&s_X[t_base + ml][k + 16]);
                q4_s16x16_t b1 = *reinterpret_cast<const q4_s16x16_t*>(&s_ST[lc_w][k + 16]);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc1);
            }
            q4_f32x8_t acc = acc0 + acc1;
            __hip_bfloat16* U_c = U_buf + c_base;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int t = t_base + 2 * j + half;
                float u_old = __bfloat162float(U_c[(size_t)t * 128 + gc_w]);
                short u_bits = q4_f32_to_bf16_bits(u_old - acc[j]);
                *reinterpret_cast<short*>(&U_c[(size_t)t * 128 + gc_w]) = u_bits;
                s_UT[lc_w][t] = u_bits;
            }
        }
        __syncthreads();

        load_64x128(Qs_buf + c_base);
        __syncthreads();
        {
            q4_f32x8_t acc0 = {0,0,0,0,0,0,0,0};
            q4_f32x8_t acc1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                q4_s16x16_t a0 = *reinterpret_cast<const q4_s16x16_t*>(&s_X[t_base + ml][k]);
                q4_s16x16_t b0 = *reinterpret_cast<const q4_s16x16_t*>(&s_ST[lc_w][k]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, b0, acc0);
                q4_s16x16_t a1 = *reinterpret_cast<const q4_s16x16_t*>(&s_X[t_base + ml][k + 16]);
                q4_s16x16_t b1 = *reinterpret_cast<const q4_s16x16_t*>(&s_ST[lc_w][k + 16]);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, b1, acc1);
            }
            q4_f32x8_t acc = acc0 + acc1;
            __hip_bfloat16* O_c = O_buf + c_base;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int t = t_base + 2 * j + half;
                O_c[(size_t)t * 128 + gc_w] = __float2bfloat16(acc[j]);
            }
        }
        __syncthreads();

        load_64x128(Ks_buf + c_base);
        __syncthreads();
        {
            const int dr = wid * 16 + ml;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                q4_s16x16_t a;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    a[j] = s_X[k + j][dr];
                }
                q4_s16x16_t b0 = *reinterpret_cast<const q4_s16x16_t*>(&s_UT[0  + ml][k]);
                q4_s16x16_t b1 = *reinterpret_cast<const q4_s16x16_t*>(&s_UT[16 + ml][k]);
                S_reg[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b0, S_reg[0]);
                S_reg[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b1, S_reg[1]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c_g = col_start + ci * 16 + ml;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = wid * 16 + 2 * j + half;
            S_head[(size_t)row * 128 + c_g] = S_reg[ci][j];
        }
    }
#elif defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    const int hv = blockIdx.x;
    const int col_start = blockIdx.y * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int ml   = lane & 15;
    const int half = lane >> 4;

    float* S_head = state + (size_t)hv * 128 * 128;
    q4_f32x8_t S_reg[2];
    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c_g = col_start + ci * 16 + ml;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = wid * 16 + half * 8 + j;
            S_reg[ci][j] = S_head[(size_t)row * 128 + c_g];
        }
    }

    __shared__ __align__(32) short s_X[64][128];
    __shared__ __align__(32) short s_ST[32][128];
    __shared__ __align__(32) short s_UT[32][64];

    const size_t h_base = (size_t)hv * num_chunks * 64 * 128;

    auto load_64x128 = [&](const __hip_bfloat16* src) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int u = step * 256 + tid;
            int row = u >> 4;
            int d8 = u & 15;
            *reinterpret_cast<uint4*>(&s_X[row][d8 * 8]) =
                *reinterpret_cast<const uint4*>(src + (size_t)row * 128 + d8 * 8);
        }
    };

    const int wt = wid >> 1;
    const int wci = wid & 1;
    const int t_base = wt * 16;
    const int lc_w = wci * 16 + ml;
    const int gc_w = col_start + lc_w;

    for (int c = 0; c < num_chunks; ++c) {
        const size_t c_base = h_base + (size_t)c * 64 * 128;
        const float decay = expf(G_last[(size_t)hv * num_chunks + c]);

        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            int lc = ci * 16 + ml;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int row = wid * 16 + half * 8 + j;
                s_ST[lc][row] = q4_f32_to_bf16_bits(S_reg[ci][j]);
                S_reg[ci][j] *= decay;
            }
        }

        load_64x128(W_buf + c_base);
        __syncthreads();
        {
            q4_f32x8_t acc0 = {0,0,0,0,0,0,0,0};
            q4_f32x8_t acc1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                q4_bf16x8_t a0 = *reinterpret_cast<const q4_bf16x8_t*>(&s_X[t_base + ml][k + half * 8]);
                q4_bf16x8_t b0 = *reinterpret_cast<const q4_bf16x8_t*>(&s_ST[lc_w][k + half * 8]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc0);
                q4_bf16x8_t a1 = *reinterpret_cast<const q4_bf16x8_t*>(&s_X[t_base + ml][k + 16 + half * 8]);
                q4_bf16x8_t b1 = *reinterpret_cast<const q4_bf16x8_t*>(&s_ST[lc_w][k + 16 + half * 8]);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc1);
            }
            q4_f32x8_t acc = acc0 + acc1;
            __hip_bfloat16* U_c = U_buf + c_base;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int t = t_base + half * 8 + j;
                float u_old = __bfloat162float(U_c[(size_t)t * 128 + gc_w]);
                short u_bits = q4_f32_to_bf16_bits(u_old - acc[j]);
                *reinterpret_cast<short*>(&U_c[(size_t)t * 128 + gc_w]) = u_bits;
                s_UT[lc_w][t] = u_bits;
            }
        }
        __syncthreads();

        load_64x128(Qs_buf + c_base);
        __syncthreads();
        {
            q4_f32x8_t acc0 = {0,0,0,0,0,0,0,0};
            q4_f32x8_t acc1 = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int k = 0; k < 128; k += 32) {
                q4_bf16x8_t a0 = *reinterpret_cast<const q4_bf16x8_t*>(&s_X[t_base + ml][k + half * 8]);
                q4_bf16x8_t b0 = *reinterpret_cast<const q4_bf16x8_t*>(&s_ST[lc_w][k + half * 8]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a0, b0, acc0);
                q4_bf16x8_t a1 = *reinterpret_cast<const q4_bf16x8_t*>(&s_X[t_base + ml][k + 16 + half * 8]);
                q4_bf16x8_t b1 = *reinterpret_cast<const q4_bf16x8_t*>(&s_ST[lc_w][k + 16 + half * 8]);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a1, b1, acc1);
            }
            q4_f32x8_t acc = acc0 + acc1;
            __hip_bfloat16* O_c = O_buf + c_base;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int t = t_base + half * 8 + j;
                O_c[(size_t)t * 128 + gc_w] = __float2bfloat16(acc[j]);
            }
        }
        __syncthreads();

        load_64x128(Ks_buf + c_base);
        __syncthreads();
        {
            const int dr = wid * 16 + ml;
            #pragma unroll
            for (int k = 0; k < 64; k += 16) {
                q4_bf16x8_t a;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    a[j] = s_X[k + half * 8 + j][dr];
                }
                q4_bf16x8_t b0 = *reinterpret_cast<const q4_bf16x8_t*>(&s_UT[0  + ml][k + half * 8]);
                q4_bf16x8_t b1 = *reinterpret_cast<const q4_bf16x8_t*>(&s_UT[16 + ml][k + half * 8]);
                S_reg[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b0, S_reg[0]);
                S_reg[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b1, S_reg[1]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c_g = col_start + ci * 16 + ml;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int row = wid * 16 + half * 8 + j;
            S_head[(size_t)row * 128 + c_g] = S_reg[ci][j];
        }
    }
#else
    (void)state; (void)U_buf; (void)O_buf; (void)W_buf; (void)Qs_buf; (void)Ks_buf; (void)G_last; (void)num_chunks;
#endif
}

__global__ void qwen4_deltanet_chunk_out_rmsnorm_gated_w32_kernel(
    const __hip_bfloat16* __restrict__ O_buf,
    const __hip_bfloat16* __restrict__ z,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int T_chunks, int num_v_heads, float eps, bool use_sigmoid) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 8 + wid;
    if (row >= T_chunks * num_v_heads) return;
    int t  = row / num_v_heads;
    int hv = row - t * num_v_heads;

    size_t src_off = ((size_t)hv * T_chunks + t) * 128 + lane * 4;
    size_t dst_off = (size_t)row * 128 + lane * 4;

    uint2 ov = *reinterpret_cast<const uint2*>(O_buf + src_off);
    float2 f0 = q4_bf16x2_u32_to_f32x2(ov.x);
    float2 f1 = q4_bf16x2_u32_to_f32x2(ov.y);
    float ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    ss = __shfl(q4_warp_sum(ss), 0);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);

    uint2 wv = *reinterpret_cast<const uint2*>(w + lane * 4);
    uint2 zv = *reinterpret_cast<const uint2*>(z + dst_off);
    float2 w0 = q4_bf16x2_u32_to_f32x2(wv.x);
    float2 w1 = q4_bf16x2_u32_to_f32x2(wv.y);
    float2 z0 = q4_bf16x2_u32_to_f32x2(zv.x);
    float2 z1 = q4_bf16x2_u32_to_f32x2(zv.y);

    auto apply = [&](float v, float wi, float zi) -> float {
        float vn = __bfloat162float(__float2bfloat16(v * inv)) * wi;
        float g = use_sigmoid ? q4_sigmoid(zi) : q4_silu(zi);
        return vn * g;
    };
    uint2 out_v;
    out_v.x = q4_f32x2_to_bf16x2_u32(apply(f0.x, w0.x, z0.x), apply(f0.y, w0.y, z0.y));
    out_v.y = q4_f32x2_to_bf16x2_u32(apply(f1.x, w1.x, z1.x), apply(f1.y, w1.y, z1.y));
    *reinterpret_cast<uint2*>(out + dst_off) = out_v;
}

void launch_qwen4_deltanet_recurrence_gfx950(
    float* state, __hip_bfloat16* U_buf, __hip_bfloat16* O_buf,
    const __hip_bfloat16* W_buf, const __hip_bfloat16* Qs_buf, const __hip_bfloat16* Ks_buf,
    const float* G_last, int num_v_heads, int num_chunks, hipStream_t stream) {
    if (num_chunks <= 0) return;
    if (q4_host_is_gfx11_wmma()) {
        hipLaunchKernelGGL(qwen4_deltanet_recurrence_gfx11_kernel, dim3(num_v_heads, 4), dim3(256), 0, stream,
                           state, U_buf, O_buf, W_buf, Qs_buf, Ks_buf, G_last, num_chunks);
        return;
    }
    hipLaunchKernelGGL(qwen4_deltanet_recurrence_gfx950_kernel, dim3(num_v_heads, 4), dim3(256), 0, stream,
                       state, U_buf, O_buf, W_buf, Qs_buf, Ks_buf, G_last, num_chunks);
}

void launch_qwen4_deltanet_chunk_out_rmsnorm_gated(
    const __hip_bfloat16* O_buf, const __hip_bfloat16* z, const __hip_bfloat16* w,
    __hip_bfloat16* out, int T_chunks, int num_v_heads, int head_dim, float eps, bool use_sigmoid,
    hipStream_t stream) {
    if (T_chunks <= 0 || num_v_heads <= 0) return;
    if (head_dim == 128 && q4_host_warp_size() == 64) {
        int rows = T_chunks * num_v_heads;
        hipLaunchKernelGGL(qwen4_deltanet_chunk_out_rmsnorm_gated_w64_kernel,
                           dim3((rows + 3) / 4), dim3(256), 0, stream,
                           O_buf, z, w, out, T_chunks, num_v_heads, eps, use_sigmoid);
    } else if (head_dim == 128 && q4_host_warp_size() == 32) {
        int rows = T_chunks * num_v_heads;
        hipLaunchKernelGGL(qwen4_deltanet_chunk_out_rmsnorm_gated_w32_kernel,
                           dim3((rows + 7) / 8), dim3(256), 0, stream,
                           O_buf, z, w, out, T_chunks, num_v_heads, eps, use_sigmoid);
    }
}

__global__ void qwen4_bf16_to_f32_bulk_kernel(const __hip_bfloat16* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

void launch_qwen4_bf16_to_f32(const __hip_bfloat16* src, float* dst, int n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_bf16_to_f32_bulk_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, src, dst, n);
}

__global__ void qwen4_bf16_add_inplace_kernel(__hip_bfloat16* __restrict__ dst, const __hip_bfloat16* __restrict__ src, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

void launch_qwen4_bf16_add_inplace(__hip_bfloat16* dst, const __hip_bfloat16* src, int n, hipStream_t stream) {
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_bf16_add_inplace_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, dst, src, n);
}

__global__ void qwen4_hc_mean_kernel(
    const __hip_bfloat16* __restrict__ hyper, __hip_bfloat16* __restrict__ out,
    int T, int hc_count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    float acc = 0.0f;
    for (int s = 0; s < hc_count; ++s) {
        acc += __bfloat162float(hyper[(size_t)(t * hc_count + s) * D + d]);
    }
    out[idx] = __float2bfloat16(acc / (float)hc_count);
}

void launch_qwen4_hc_mean(
    const __hip_bfloat16* hyper, __hip_bfloat16* out, int T, int hc_count, int D, hipStream_t stream) {
    int n = T * D;
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_hc_mean_kernel, dim3((n + 255) / 256), dim3(256), 0, stream, hyper, out, T, hc_count, D);
}

__global__ void qwen4_rmsnorm_gated_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ z,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int head_dim, float eps, bool use_sigmoid,
    int z_tok_stride, int num_heads) {
    int row = blockIdx.x;
    size_t base = (size_t)row * head_dim;
    size_t z_base = base;
    if (z_tok_stride > 0 && num_heads > 0) {
        int t = row / num_heads;
        int h = row - t * num_heads;
        z_base = (size_t)t * z_tok_stride + (size_t)h * head_dim;
    }
    __shared__ float smem[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(x[base + i]);
        ss += v * v;
    }
    ss = q4_block_sum(ss, smem);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(x[base + i]) * inv;
        // 1-centered weight (NO 1+w)
        float vn = __bfloat162float(__float2bfloat16(v)) * __bfloat162float(w[i]);
        float gv = __bfloat162float(z[z_base + i]);
        float g = use_sigmoid ? q4_sigmoid(gv) : q4_silu(gv);
        out[base + i] = __float2bfloat16(vn * g);
    }
}

void launch_qwen4_rmsnorm_gated(
    const __hip_bfloat16* x, const __hip_bfloat16* z, const __hip_bfloat16* w,
    __hip_bfloat16* out, int rows, int head_dim, float eps, bool use_sigmoid, hipStream_t stream,
    int z_tok_stride, int num_heads) {
    if (rows <= 0) return;
    hipLaunchKernelGGL(qwen4_rmsnorm_gated_kernel, dim3(rows), dim3(128), 0, stream,
                       x, z, w, out, head_dim, eps, use_sigmoid, z_tok_stride, num_heads);
}

// ---------------------------------------------------------------------------
// 5. Full Attention Q/K Prep + Partial RoPE + KV Cache + QSA Indexer
// ---------------------------------------------------------------------------
__device__ __forceinline__ void q4_apply_rope_pair(
    float& x0, float& x1, int pair_idx, int pos, int rotary_dim, float rope_theta) {
    float freq = powf(rope_theta, -2.0f * (float)pair_idx / (float)rotary_dim);
    float ang = (float)pos * freq;
    float c = cosf(ang);
    float s = sinf(ang);
    float r0 = x0 * c - x1 * s;
    float r1 = x1 * c + x0 * s;
    x0 = r0;
    x1 = r1;
}

__global__ void qwen4_attn_qk_prep_kernel(
    const __hip_bfloat16* __restrict__ q_proj_out,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];

    if (h < Hq) {
        size_t in_base = ((size_t)t * Hq + h) * (2 * head_dim);
        size_t out_base = ((size_t)t * Hq + h) * head_dim;
        float qv = __bfloat162float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + head_dim + d];
        float ss = q4_block_sum(qv * qv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            q_out[out_base + d] = __float2bfloat16(x0);
            q_out[out_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            q_out[out_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else {
        int kh = h - Hq;
        size_t in_base = ((size_t)t * Hkv + kh) * head_dim;
        size_t cache_base = ((size_t)pos * Hkv + kh) * head_dim;
        v_cache[cache_base + d] = v_in[in_base + d];
        float kv = __bfloat162float(k_in[in_base + d]);
        float ss = q4_block_sum(kv * kv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = kv * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            k_cache[cache_base + d] = __float2bfloat16(x0);
            k_cache[cache_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            k_cache[cache_base + d] = __float2bfloat16(s_buf[d]);
        }
    }
}

void launch_qwen4_attn_qk_prep_and_cache(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int T, int start_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_attn_qk_prep_kernel, dim3(T, Hq + Hkv), dim3(head_dim), 0, stream,
                       q_proj_out, k_in, v_in, q_norm_w, k_norm_w,
                       q_out, gate_out, k_cache, v_cache,
                       T, start_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_q_prep_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    const __hip_bfloat16* __restrict__ q_norm_w,
    __hip_bfloat16* __restrict__ idx_q_out,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[128];

    size_t in_base = (size_t)t * (n_heads + 1) * head_dim + (size_t)h * head_dim;
    size_t out_base = ((size_t)t * n_heads + h) * head_dim;
    float qv = __bfloat162float(idx_qk[in_base + d]);
    float ss = q4_block_sum(qv * qv, smem);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
    __syncthreads();
    int half_r = rotary_dim / 2;
    if (d < half_r) {
        float x0 = s_buf[d];
        float x1 = s_buf[d + half_r];
        q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
        idx_q_out[out_base + d] = __float2bfloat16(x0);
        idx_q_out[out_base + d + half_r] = __float2bfloat16(x1);
    } else if (d >= rotary_dim) {
        idx_q_out[out_base + d] = __float2bfloat16(s_buf[d]);
    }
}

__global__ void qwen4_qsa_k_compress_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ k_tail,
    __hip_bfloat16* __restrict__ comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps,
    __hip_bfloat16* __restrict__ snap_tail) {
    int d = threadIdx.x;
    __shared__ float smem[32];
    __shared__ float s_buf[128];

    int k_offset = n_heads * head_dim;
    int stride = (n_heads + 1) * head_dim;

    for (int t = 0; t < T; ++t) {
        int pos = start_pos + t;
        int slot_in_grp = pos % compress_ratio;
        k_tail[slot_in_grp * head_dim + d] = idx_qk[(size_t)t * stride + k_offset + d];
        __syncthreads();
        if (slot_in_grp == compress_ratio - 1) {
            float sum = 0.0f;
            for (int r = 0; r < compress_ratio; ++r) {
                sum += __bfloat162float(k_tail[r * head_dim + d]);
            }
            float mean_v = __bfloat162float(__float2bfloat16(sum / (float)compress_ratio));
            float ss = q4_block_sum(mean_v * mean_v, smem);
            float inv = rsqrtf(ss / (float)head_dim + eps);
            s_buf[d] = mean_v * inv * (1.0f + __bfloat162float(k_norm_w[d]));
            __syncthreads();
            int grp_idx = pos / compress_ratio;
            int grp_start_pos = grp_idx * compress_ratio;
            int half_r = rotary_dim / 2;
            if (d < half_r) {
                float x0 = s_buf[d];
                float x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, rotary_dim, rope_theta);
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(x0);
                comp_k_cache[(size_t)grp_idx * head_dim + d + half_r] = __float2bfloat16(x1);
            } else if (d >= rotary_dim) {
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(s_buf[d]);
            }
            __syncthreads();
        }
        if (snap_tail && t < T - 1) {
            __hip_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

// Parallel QSA Indexer K compression for completed groups when snap_tail == nullptr
__global__ void qwen4_qsa_k_compress_parallel_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    const __hip_bfloat16* __restrict__ k_norm_w,
    const __hip_bfloat16* __restrict__ k_tail,
    __hip_bfloat16* __restrict__ comp_k_cache,
    int first_grp, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps) {
    int grp_idx = first_grp + blockIdx.x;
    int grp_start_pos = grp_idx * compress_ratio;
    int d = threadIdx.x;
    __shared__ float smem[32];
    __shared__ float s_buf[128];

    int k_offset = n_heads * head_dim;
    int stride = (n_heads + 1) * head_dim;

    float sum = 0.0f;
    for (int r = 0; r < compress_ratio; ++r) {
        int pos = grp_start_pos + r;
        __hip_bfloat16 v = (pos < start_pos)
            ? k_tail[r * head_dim + d]
            : idx_qk[(size_t)(pos - start_pos) * stride + k_offset + d];
        sum += __bfloat162float(v);
    }
    float mean_v = __bfloat162float(__float2bfloat16(sum / (float)compress_ratio));
    float ss = q4_block_sum(mean_v * mean_v, smem);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    s_buf[d] = mean_v * inv * (1.0f + __bfloat162float(k_norm_w[d]));
    __syncthreads();
    int half_r = rotary_dim / 2;
    if (d < half_r) {
        float x0 = s_buf[d];
        float x1 = s_buf[d + half_r];
        q4_apply_rope_pair(x0, x1, d, grp_start_pos, rotary_dim, rope_theta);
        comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(x0);
        comp_k_cache[(size_t)grp_idx * head_dim + d + half_r] = __float2bfloat16(x1);
    } else if (d >= rotary_dim) {
        comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(s_buf[d]);
    }
}

__global__ void qwen4_qsa_k_tail_update_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    __hip_bfloat16* __restrict__ k_tail,
    int T, int start_pos, int n_heads, int head_dim, int compress_ratio) {
    int d = threadIdx.x;
    int end_pos = start_pos + T;
    int tail_cnt = end_pos % compress_ratio;
    int tail_start = end_pos - tail_cnt;
    int k_offset = n_heads * head_dim;
    int stride = (n_heads + 1) * head_dim;
    for (int r = 0; r < tail_cnt; ++r) {
        int pos = tail_start + r;
        if (pos >= start_pos) {
            k_tail[r * head_dim + d] = idx_qk[(size_t)(pos - start_pos) * stride + k_offset + d];
        }
    }
}

void launch_qwen4_qsa_prep_and_compress(
    const __hip_bfloat16* idx_qk,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* idx_q_out, __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    int T, int start_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* snap_tail) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_qsa_q_prep_kernel, dim3(T, n_heads), dim3(head_dim), 0, stream,
                       idx_qk, q_norm_w, idx_q_out, T, start_pos, n_heads, head_dim, rotary_dim, rope_theta, eps);
    int first_grp = start_pos / compress_ratio;
    int end_grp = (start_pos + T) / compress_ratio;
    int num_grps = end_grp - first_grp;
    if (snap_tail == nullptr && num_grps > 0 && head_dim <= 128) {
        hipLaunchKernelGGL(qwen4_qsa_k_compress_parallel_kernel, dim3(num_grps), dim3(head_dim), 0, stream,
                           idx_qk, k_norm_w, k_tail, comp_k_cache,
                           first_grp, start_pos, n_heads, head_dim, rotary_dim, compress_ratio, rope_theta, eps);
        if ((start_pos + T) % compress_ratio != 0) {
            hipLaunchKernelGGL(qwen4_qsa_k_tail_update_kernel, dim3(1), dim3(head_dim), 0, stream,
                               idx_qk, k_tail, T, start_pos, n_heads, head_dim, compress_ratio);
        }
    } else {
        hipLaunchKernelGGL(qwen4_qsa_k_compress_kernel, dim3(1), dim3(head_dim), 0, stream,
                           idx_qk, k_norm_w, k_tail, comp_k_cache, T, start_pos, n_heads, head_dim, rotary_dim,
                           compress_ratio, rope_theta, eps, snap_tail);
    }
}

// Keep the same FP32 reduction order in both score kernels. Even a small
// difference at the cutoff can change which groups reach sparse attention.
__device__ __forceinline__ float q4_qsa_dot8(uint4 qv, uint4 kv) {
    float2 q0 = q4_bf16x2_u32_to_f32x2(qv.x); float2 k0 = q4_bf16x2_u32_to_f32x2(kv.x);
    float2 q1 = q4_bf16x2_u32_to_f32x2(qv.y); float2 k1 = q4_bf16x2_u32_to_f32x2(kv.y);
    float2 q2 = q4_bf16x2_u32_to_f32x2(qv.z); float2 k2 = q4_bf16x2_u32_to_f32x2(kv.z);
    float2 q3 = q4_bf16x2_u32_to_f32x2(qv.w); float2 k3 = q4_bf16x2_u32_to_f32x2(kv.w);
    return q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y
         + q2.x * k2.x + q2.y * k2.y + q3.x * k3.x + q3.y * k3.y;
}

__global__ void qwen4_qsa_score_groups_kernel(
    const __hip_bfloat16* __restrict__ idx_q,
    const __hip_bfloat16* __restrict__ comp_k_cache,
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
            dot += q4_qsa_dot8(iq4[i], ck4[i]);
        }
        if (dot > 0.0f) total += dot;
    }
    scores[(size_t)t * num_groups_stride + g] = total * rsqrtf((float)idx_dim);
}

// Prefill only. Stage 64 compressed keys once per 16 queries instead of
// fetching a strided key independently for every (query, head, group).
// Two wave32s score 64 groups for the same four queries. Each wave reads
// uniform query addresses, and the extra LDS column pads the key stride.
__global__ void qwen4_qsa_score_groups_gfx1100_kernel(
    const __hip_bfloat16* __restrict__ idx_q, const __hip_bfloat16* __restrict__ comp_k,
    float* __restrict__ scores, int T, int start_pos, int groups, int idx_dim) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
    defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    __shared__ uint4 keys[64][17];
    const int tid = threadIdx.x;
    const int first_g = blockIdx.x * 64;
    const auto* k4 = reinterpret_cast<const uint4*>(comp_k);
    #pragma unroll
    for (int j = tid; j < 64 * 16; j += 256) {
        if (first_g + (j >> 4) < groups)
            keys[j >> 4][j & 15] = k4[first_g * 16 + j];
    }
    __syncthreads();
    const int g = first_g + (tid & 63);
    const int t = blockIdx.y * 16 + __builtin_amdgcn_readfirstlane(tid >> 6) * 4;
    if (g >= groups || t >= T) return;

    const auto* q4 = reinterpret_cast<const uint4*>(idx_q);
    float total[4] = {};
    #pragma unroll 1
    for (int h = 0; h < 4; ++h) {
        float dot[4] = {};
        #pragma unroll 2
        for (int i = 0; i < 16; ++i) {
            const uint4 key = keys[tid & 63][i];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int query = q4_min(t + r, T - 1);
                dot[r] += q4_qsa_dot8(q4[(query * 4 + h) * 16 + i], key);
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            if (dot[r] > 0.f) total[r] += dot[r];
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (t + r < T) {
            const int complete = (start_pos + t + r + 1) / 4;
            scores[(size_t)(t + r) * groups + g] = g < complete ? total[r] * rsqrtf((float)idx_dim) : -FLT_MAX;
        }
    }
#endif
}

// Scores are non-negative sums of ReLUs. Their unsigned FP32 bit patterns
// have the same order as the scores. Each pass refines one byte of the
// K-th largest score. Use one LDS histogram per wave to limit contention.
__device__ __forceinline__ float q4_qsa_kth_gfx1100(
    const float* row, int begin, int end, int k) {
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    __shared__ int hist[8][256];
    __shared__ int totals[8];
    __shared__ int next_k;
    __shared__ uint32_t next_prefix;
    uint32_t prefix = 0, mask = 0;
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        #pragma unroll
        for (int w = 0; w < 8; ++w) hist[w][tid] = 0;
        __syncthreads();
        for (int g = begin + tid; g < end; g += 256) {
            const uint32_t bits = __float_as_uint(row[g]);
            if ((bits & mask) == prefix)
                atomicAdd(&hist[wave][(bits >> shift) & 255], 1);
        }
        __syncthreads();
        const int bin = 255 - tid;
        int n = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) n += hist[w][bin];
        int through = n;
        #pragma unroll
        for (int delta = 1; delta < 32; delta <<= 1) {
            int prev = __shfl_up(through, delta, 32);
            if (lane >= delta) through += prev;
        }
        if (lane == 31) totals[wave] = through;
        __syncthreads();
        #pragma unroll
        for (int w = 0; w < 7; ++w)
            if (w < wave) through += totals[w];
        if (through - n < k && k <= through) {
            next_prefix = prefix | (uint32_t(bin) << shift);
            next_k = k - (through - n);
        }
        __syncthreads();
        prefix = next_prefix;
        k = next_k;
        mask |= 255u << shift;
    }
    return __uint_as_float(prefix);
}

// Wavefront-portable deterministic top-K group selection with recency-first tie-breaking
template<bool Radix = false>
__device__ __forceinline__ void qwen4_qsa_topk_groups_impl(
    const float* __restrict__ row,
    int32_t* __restrict__ out,
    int complete_groups, int group_budget) {
    const int tid = threadIdx.x;
    if (complete_groups <= group_budget) {
        for (int i = tid; i < group_budget; i += blockDim.x) {
            out[i] = (i < complete_groups) ? i : -1;
        }
        return;
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    const int sink_groups = q4_min(4, complete_groups);
    const int local_start = q4_max(sink_groups, complete_groups - 16);
    const int reserved = sink_groups + (complete_groups - local_start);
    const int rem_budget = q4_max(0, group_budget - reserved);

    float thresh = 0.0f;
    if (rem_budget > 0 && local_start > sink_groups) {
        float local_min = FLT_MAX, local_max = -FLT_MAX;
        for (int g = sink_groups + tid; g < local_start; g += blockDim.x) {
            float v = row[g];
            if (v < local_min) local_min = v;
            if (v > local_max) local_max = v;
        }
        s_val[tid] = local_min;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_val[tid + s] < s_val[tid]) s_val[tid] = s_val[tid + s];
            __syncthreads();
        }
        float lo = s_val[0];
        __syncthreads();
        s_val[tid] = local_max;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_val[tid + s] > s_val[tid]) s_val[tid] = s_val[tid + s];
            __syncthreads();
        }
        float hi = s_val[0];

        // Reproduce the original rounded cutoff, including near ties. At
        // least K scores reach mid exactly when the K-th largest reaches it.
        // This replaces 24 scans of the score row with four radix passes.
        float kth = 0.0f;
        if constexpr (Radix)
            kth = q4_qsa_kth_gfx1100(row, sink_groups, local_start, rem_budget);
        for (int it = 0; it < 24; ++it) {
            const float mid = 0.5f * (lo + hi);
            bool enough;
            if constexpr (Radix) {
                enough = kth >= mid;
            } else {
                int cnt = 0;
                for (int g = sink_groups + tid; g < local_start; g += blockDim.x) {
                    if (row[g] >= mid) ++cnt;
                }
                s_idx[tid] = cnt;
                __syncthreads();
                for (int s = 128; s > 0; s >>= 1) {
                    if (tid < s) s_idx[tid] += s_idx[tid + s];
                    __syncthreads();
                }
                enough = s_idx[0] >= rem_budget;
                __syncthreads();
            }
            if (enough) lo = mid;
            else hi = mid;
        }
        thresh = lo;
    }

    __shared__ int32_t s_wp;
    __shared__ int32_t s_warp_cnt[8];
    __shared__ int32_t s_warp_off[8];
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int nwarps = blockDim.x / warpSize; // 8 on wave32, 4 on wave64

    for (int g = tid; g < sink_groups; g += blockDim.x) {
        if (g < group_budget) out[g] = g;
    }
    const int local_cnt = complete_groups - local_start;
    for (int i = tid; i < local_cnt; i += blockDim.x) {
        int dst = sink_groups + i;
        if (dst < group_budget) out[dst] = local_start + i;
    }
    if (tid == 0) s_wp = q4_min(group_budget, reserved);
    __syncthreads();

    auto select_pass = [&](bool gt_mode) {
        if (s_wp >= group_budget) return;
        for (int chunk_hi = local_start - 1; chunk_hi >= sink_groups; chunk_hi -= 256) {
            int g = chunk_hi - tid;
            bool hit = (g >= sink_groups) && (gt_mode ? (row[g] > thresh) : (row[g] == thresh));
            uint64_t mask = __ballot(hit);
            uint64_t lower_mask = (lane == 0) ? 0ull : ((1ull << lane) - 1ull);
            int in_warp_off = __popcll(mask & lower_mask);
            if (lane == 0) s_warp_cnt[wid] = __popcll(mask);
            __syncthreads();
            if (tid == 0) {
                int sum = 0;
                for (int w = 0; w < nwarps; ++w) {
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
            if (tid == 0) s_wp = q4_min(group_budget, base_wp + s_warp_cnt[0]);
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

template<bool Radix>
__global__ void qwen4_qsa_topk_groups_kernel(
    const float* __restrict__ scores,
    int32_t* __restrict__ selected_groups,
    int T, int start_pos, int num_groups_stride, int compress_ratio, int group_budget) {
    int t = blockIdx.x;
    int pos = start_pos + t;
    int complete_groups = (pos + 1) / compress_ratio;
    const float* row = scores + (size_t)t * num_groups_stride;
    int32_t* out = selected_groups + (size_t)t * group_budget;
    qwen4_qsa_topk_groups_impl<Radix>(row, out, complete_groups, group_budget);
}

// GQA-8 Warp-Vectorized Sparse Attention (head_dim=256, compress_ratio=4, Hq == Hkv * 8)
// Grid: (T, Hkv), Block: 256 threads (8 sub-warps of 32 lanes = 8 Q heads sharing 1 KV head via 4 KB LDS)
// Portable across wave32 (RDNA) and wave64 (CDNA) via 32-lane __shfl_xor(..., 32).
template<bool FullTiles>
__global__ void qwen4_sparse_attn_gqa8_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    __hip_bfloat16* __restrict__ out,
    int start_pos, int Hq, int Hkv, int compress_ratio, int group_budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;     // 0..7 Q head within GQA-8 group
    const int lane = tid & 31;    // 0..31 -> 8 elements/lane = 256 head_dim
    const int hq = hkv * 8 + wid;
    const int pos = start_pos + t;
    const float scale = 0.0625f;  // 1 / sqrt(256)

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    float2 q0 = q4_bf16x2_u32_to_f32x2(qv.x);
    float2 q1 = q4_bf16x2_u32_to_f32x2(qv.y);
    float2 q2 = q4_bf16x2_u32_to_f32x2(qv.z);
    float2 q3 = q4_bf16x2_u32_to_f32x2(qv.w);
    float qr[8] = {
        q0.x * scale, q0.y * scale, q1.x * scale, q1.y * scale,
        q2.x * scale, q2.y * scale, q3.x * scale, q3.y * scale
    };

    __shared__ uint4 s_K[4][32];
    __shared__ uint4 s_V[4][32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_group = [&]<bool Full = false>(int base_p, int valid_cnt) {
        if (wid < 4) {
            if (Full || wid < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + wid) * Hkv + hkv) * 256 + lane * 8;
                s_K[wid][lane] = *reinterpret_cast<const uint4*>(k_cache + kv_base);
            }
        } else {
            int r = wid - 4;
            if (Full || r < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + r) * Hkv + hkv) * 256 + lane * 8;
                s_V[r][lane] = *reinterpret_cast<const uint4*>(v_cache + kv_base);
            }
        }
        __syncthreads();

        for (int r = 0; r < (Full ? 4 : valid_cnt); ++r) {
            uint4 kv = s_K[r][lane];
            float2 k0 = q4_bf16x2_u32_to_f32x2(kv.x);
            float2 k1 = q4_bf16x2_u32_to_f32x2(kv.y);
            float2 k2 = q4_bf16x2_u32_to_f32x2(kv.z);
            float2 k3 = q4_bf16x2_u32_to_f32x2(kv.w);
            float dot = qr[0] * k0.x;
            dot = fmaf(qr[1], k0.y, dot);
            dot = fmaf(qr[2], k1.x, dot); dot = fmaf(qr[3], k1.y, dot);
            dot = fmaf(qr[4], k2.x, dot); dot = fmaf(qr[5], k2.y, dot);
            dot = fmaf(qr[6], k3.x, dot); dot = fmaf(qr[7], k3.y, dot);
#if defined(__gfx1100__)
            if constexpr (FullTiles) {
                // XOR 8 rotates each 16-lane row. XOR 2 and 1 are quad
                // permutes. Keep the original FP32 butterfly order.
                dot += __shfl_xor(dot, 16, 32);
                dot += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                    __builtin_bit_cast(int, dot), 0x128, 15, 15, false));
                dot += __shfl_xor(dot, 4, 32);
                dot += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                    __builtin_bit_cast(int, dot), 0x4e, 15, 15, false));
                dot += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
                    __builtin_bit_cast(int, dot), 0xb1, 15, 15, false));
            } else
#endif
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor(dot, off, 32);
            }
            float m_new = fmaxf(m_i, dot);
            float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            uint4 vv = s_V[r][lane];
            float2 v0 = q4_bf16x2_u32_to_f32x2(vv.x);
            float2 v1 = q4_bf16x2_u32_to_f32x2(vv.y);
            float2 v2 = q4_bf16x2_u32_to_f32x2(vv.z);
            float2 v3 = q4_bf16x2_u32_to_f32x2(vv.w);
            acc[0] = fmaf(p, v0.x, acc[0] * alpha); acc[1] = fmaf(p, v0.y, acc[1] * alpha);
            acc[2] = fmaf(p, v1.x, acc[2] * alpha); acc[3] = fmaf(p, v1.y, acc[3] * alpha);
            acc[4] = fmaf(p, v2.x, acc[4] * alpha); acc[5] = fmaf(p, v2.y, acc[5] * alpha);
            acc[6] = fmaf(p, v3.x, acc[6] * alpha); acc[7] = fmaf(p, v3.y, acc[7] * alpha);
        }
        __syncthreads();
    };

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        int n_blks = (pos + 4) >> 2;
        for (int b = 0; b < n_blks; ++b) {
            int base_p = b << 2;
            process_group(base_p, q4_min(4, pos + 1 - base_p));
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = q4_min(4, pos + 1 - base_p);
            if constexpr (FullTiles) {
                if (valid_cnt == 4) {
                    process_group.template operator()<true>(base_p, 4);
                    continue;
                }
            }
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        int tail_cnt = pos + 1 - tail_start;
        if (tail_cnt > 0) process_group(tail_start, tail_cnt);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 gv = *reinterpret_cast<const uint4*>(gate + q_base);
    float2 g0 = q4_bf16x2_u32_to_f32x2(gv.x);
    float2 g1 = q4_bf16x2_u32_to_f32x2(gv.y);
    float2 g2 = q4_bf16x2_u32_to_f32x2(gv.z);
    float2 g3 = q4_bf16x2_u32_to_f32x2(gv.w);
    float r0 = acc[0] * inv_l * q4_sigmoid(g0.x), r1 = acc[1] * inv_l * q4_sigmoid(g0.y);
    float r2 = acc[2] * inv_l * q4_sigmoid(g1.x), r3 = acc[3] * inv_l * q4_sigmoid(g1.y);
    float r4 = acc[4] * inv_l * q4_sigmoid(g2.x), r5 = acc[5] * inv_l * q4_sigmoid(g2.y);
    float r6 = acc[6] * inv_l * q4_sigmoid(g3.x), r7 = acc[7] * inv_l * q4_sigmoid(g3.y);
    uint4 ov;
    ov.x = q4_f32x2_to_bf16x2_u32(r0, r1);
    ov.y = q4_f32x2_to_bf16x2_u32(r2, r3);
    ov.z = q4_f32x2_to_bf16x2_u32(r4, r5);
    ov.w = q4_f32x2_to_bf16x2_u32(r6, r7);
    *reinterpret_cast<uint4*>(out + q_base) = ov;
}

__global__ void qwen4_sparse_attn_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    __hip_bfloat16* __restrict__ out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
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
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * head_dim;
        float k_val = __bfloat162float(k_cache[kv_base + d]);
        float score = q4_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __bfloat162float(v_cache[kv_base + d]);
        m_i = m_new;
    };

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
            attend_token(kv_pos);
        }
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
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) {
            attend_token(kv_pos);
        }
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// CDNA 4 (gfx950) MFMA (16x16x32_bf16) QSA group scoring: 16 Q tokens x 64 K groups per block (4 wave64s)
// idx_heads=4, idx_dim=128 -> 4 k32 steps per head, ReLU per head, sum * rsqrt(128)
__global__ void qwen4_qsa_score_groups_gfx950_kernel(
    const __hip_bfloat16* __restrict__ idx_q,
    const __hip_bfloat16* __restrict__ comp_k_cache,
    float* __restrict__ scores,
    int T, int start_pos, int num_groups_stride, int idx_heads, int compress_ratio) {
#if defined(__gfx950__)
    int g_block = blockIdx.x * 64;
    int t_block = blockIdx.y * 16;
    int tid = threadIdx.x;
    int wid = tid >> 6;     // 0..3 -> 16 K-groups per wave
    int lane = tid & 63;
    int r = lane & 15;      // 0..15
    int kgrp = lane >> 4;   // 0..3

    __shared__ short s_K[64][128]; // 16 KB: 64 K-groups x 128
    __shared__ short s_Q[16][128]; //  4 KB: 16 Q tokens x 128 for current head

    // Load 64 K-groups x 128 BF16 (1024 uint4 / 256 threads = 4 uint4/thread)
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int u = step * 256 + tid;
        int gr = u >> 4;    // 0..63
        int d8 = u & 15;    // 0..15
        int g = g_block + gr;
        if (g < num_groups_stride) {
            *reinterpret_cast<uint4*>(&s_K[gr][d8 * 8]) =
                *reinterpret_cast<const uint4*>(comp_k_cache + (size_t)g * 128 + d8 * 8);
        } else {
            *reinterpret_cast<uint4*>(&s_K[gr][d8 * 8]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    // Preload wave's K[16, 128] into 4 x bf16x8_t registers (reused across all 4 heads!)
    q4_bf16x8_t k_reg[4];
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        k_reg[kt] = *reinterpret_cast<const q4_bf16x8_t*>(&s_K[wid * 16 + r][kt * 32 + kgrp * 8]);
    }

    float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int h = 0; h < idx_heads; ++h) {
        // 256 threads load 16 x 128 BF16 = 256 uint4s (1 uint4/thread!)
        int tr = tid >> 4;  // 0..15
        int d8 = tid & 15;  // 0..15
        int t = t_block + tr;
        if (t < T) {
            *reinterpret_cast<uint4*>(&s_Q[tr][d8 * 8]) =
                *reinterpret_cast<const uint4*>(idx_q + ((size_t)t * idx_heads + h) * 128 + d8 * 8);
        } else {
            *reinterpret_cast<uint4*>(&s_Q[tr][d8 * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        // mfma(Q, K, acc): acc[i] = dot(Q[kgrp*4 + i], K[wid*16 + r])
        q4_f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            q4_bf16x8_t q_reg = *reinterpret_cast<const q4_bf16x8_t*>(&s_Q[r][kt * 32 + kgrp * 8]);
            acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(q_reg, k_reg[kt], acc, 0, 0, 0);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (acc[i] > 0.0f) total[i] += acc[i];
        }
        __syncthreads();
    }

    int g = g_block + wid * 16 + r;
    if (g < num_groups_stride) {
        const float inv_sqrt = 0.08838834764831845f; // rsqrt(128)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = t_block + kgrp * 4 + i;
            if (t < T) {
                int complete_groups = (start_pos + t + 1) / compress_ratio;
                scores[(size_t)t * num_groups_stride + g] = (g < complete_groups) ? (total[i] * inv_sqrt) : -FLT_MAX;
            }
        }
    }
#endif
}

// CDNA 4 (gfx950) 4-wave64 MFMA (16x16x32_bf16) GQA-8 sparse/dense attention kernel (head_dim=256)
// Grid: (T, Hkv), Block: 256 (4 wave64s, each owning 64 head_dims -> low VGPRs, high occupancy, zero scratch spill!)
__global__ void qwen4_sparse_attn_gqa8_gfx950_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    __hip_bfloat16* __restrict__ out,
    int start_pos, int Hq, int Hkv, int compress_ratio, int group_budget) {
#if defined(__gfx950__)
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;  // 0..255
    const int wid = tid >> 6;     // 0..3 -> 64 dims per wave (d_base = wid * 64)
    const int lane = tid & 63;    // 0..63
    const int r = lane & 15;      // 0..15 (0..7 = Q head within GQA-8)
    const int kgrp = lane >> 4;   // 0..3
    const int pos = start_pos + t;
    const float scale = 0.0625f;  // 1 / sqrt(256)
    const int d_base = wid * 64;

    // Each wave only holds 64 dims of Q (2 x bf16x8_t = 8 VGPRs!)
    q4_bf16x8_t q_reg[2];
    if (r < 8) {
        const __hip_bfloat16* q_ptr = q + ((size_t)t * Hq + (hkv * 8 + r)) * 256 + d_base;
        uint4 qv0 = *reinterpret_cast<const uint4*>(q_ptr + kgrp * 8);
        uint4 qv1 = *reinterpret_cast<const uint4*>(q_ptr + 32 + kgrp * 8);
        q_reg[0] = *reinterpret_cast<const q4_bf16x8_t*>(&qv0);
        q_reg[1] = *reinterpret_cast<const q4_bf16x8_t*>(&qv1);
    } else {
        q_reg[0] = {0, 0, 0, 0, 0, 0, 0, 0};
        q_reg[1] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    __shared__ short s_KV[32][256];      // 16 KB (reused for K then V)
    __shared__ float s_S[4][8][32];      //  4 KB (partial Q@K^T from 4 waves)
    __shared__ short s_P[16][32];        //  1 KB (P_bf16 [8_hq, 32_kv])
    __shared__ int   s_kv_pos[32];       // 128 B (zero register spill!)
    if (wid == 0 && r >= 8) {
        *reinterpret_cast<uint4*>(&s_P[r][kgrp * 8]) = make_uint4(0, 0, 0, 0);
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    q4_f32x4_t o_acc[4]; // Only 16 VGPRs per wave!
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int l_row0 = tid >> 5;  // 0..7 (8 rows per step x 4 steps = 32 rows)
    int l_d8   = tid & 31;  // 0..31 (x8 BF16 = 256)

    auto process_32_kv = [&]() {
        // 1. Coalesced load of K[32, 256] by all 256 threads (only 4 uint4/thread!)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int row = step * 8 + l_row0;
            int p = s_kv_pos[row];
            if (p >= 0) {
                size_t kb = ((size_t)p * Hkv + hkv) * 256 + l_d8 * 8;
                *reinterpret_cast<uint4*>(&s_KV[row][l_d8 * 8]) = *reinterpret_cast<const uint4*>(k_cache + kb);
            } else {
                *reinterpret_cast<uint4*>(&s_KV[row][l_d8 * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 2. Partial S0, S1 over wave's 64 dims (only 4 MFMAs/wave!)
        q4_f32x4_t s0 = {0.0f, 0.0f, 0.0f, 0.0f};
        q4_f32x4_t s1 = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int k_off = d_base + kt * 32 + kgrp * 8;
            q4_bf16x8_t k0 = *reinterpret_cast<const q4_bf16x8_t*>(&s_KV[r][k_off]);
            q4_bf16x8_t k1 = *reinterpret_cast<const q4_bf16x8_t*>(&s_KV[16 + r][k_off]);
            s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0, q_reg[kt], s0, 0, 0, 0);
            s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1, q_reg[kt], s1, 0, 0, 0);
        }
        if (r < 8) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_S[wid][r][kgrp * 4 + i]      = s0[i];
                s_S[wid][r][16 + kgrp * 4 + i] = s1[i];
            }
        }
        __syncthreads();

        // 3. Reduce across 4 waves + online softmax (all 4 waves compute identical m_i, l_i, alpha for their o_acc!)
        float row_max = -FLT_MAX;
        float sc0[4], sc1[4];
        if (r < 8) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int kv0 = kgrp * 4 + i;
                int kv1 = 16 + kv0;
                float v0 = s_S[0][r][kv0] + s_S[1][r][kv0] + s_S[2][r][kv0] + s_S[3][r][kv0];
                float v1 = s_S[0][r][kv1] + s_S[1][r][kv1] + s_S[2][r][kv1] + s_S[3][r][kv1];
                sc0[i] = (s_kv_pos[kv0] >= 0) ? (v0 * scale) : -FLT_MAX;
                sc1[i] = (s_kv_pos[kv1] >= 0) ? (v1 * scale) : -FLT_MAX;
                row_max = fmaxf(row_max, fmaxf(sc0[i], sc1[i]));
            }
        }
        row_max = fmaxf(row_max, __shfl_xor(row_max, 16));
        row_max = fmaxf(row_max, __shfl_xor(row_max, 32));

        float m_new = fmaxf(m_i, row_max);
        float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
        float p_sum = 0.0f;
        if (r < 8) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int kv0 = kgrp * 4 + i;
                int kv1 = 16 + kv0;
                float p0 = (s_kv_pos[kv0] >= 0) ? expf(sc0[i] - m_new) : 0.0f;
                float p1 = (s_kv_pos[kv1] >= 0) ? expf(sc1[i] - m_new) : 0.0f;
                p_sum += p0 + p1;
                if (wid == 0) {
                    s_P[r][kv0] = q4_f32_to_bf16_bits(p0);
                    s_P[r][kv1] = q4_f32_to_bf16_bits(p1);
                }
            }
        }
        p_sum += __shfl_xor(p_sum, 16);
        p_sum += __shfl_xor(p_sum, 32);
        l_i = l_i * alpha + p_sum;
        m_i = m_new;

        if (alpha != 1.0f) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                o_acc[dt][0] *= alpha;
                o_acc[dt][1] *= alpha;
                o_acc[dt][2] *= alpha;
                o_acc[dt][3] *= alpha;
            }
        }

        // 4. Coalesced load of V[32, 256] by all 256 threads (4 uint4/thread!)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int row = step * 8 + l_row0;
            int p = s_kv_pos[row];
            if (p >= 0) {
                size_t vb = ((size_t)p * Hkv + hkv) * 256 + l_d8 * 8;
                *reinterpret_cast<uint4*>(&s_KV[row][l_d8 * 8]) = *reinterpret_cast<const uint4*>(v_cache + vb);
            } else {
                *reinterpret_cast<uint4*>(&s_KV[row][l_d8 * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 5. O_w[8, 64] += P[8, 32] @ V[32, 64] (only 4 MFMAs/wave!)
        q4_bf16x8_t p_reg = *reinterpret_cast<const q4_bf16x8_t*>(&s_P[r][kgrp * 8]);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            int d_idx = d_base + dt * 16 + r;
            q4_bf16x8_t v_reg;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v_reg[j] = s_KV[kgrp * 8 + j][d_idx];
            }
            o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[dt], 0, 0, 0);
        }
        __syncthreads();
    };

    if (selected_groups == nullptr || (pos + 1) <= group_budget * compress_ratio) {
        int total_kv = pos + 1;
        for (int base_p = 0; base_p < total_kv; base_p += 32) {
            if (tid < 32) {
                int p = base_p + tid;
                s_kv_pos[tid] = (p < total_kv) ? p : -1;
            }
            __syncthreads();
            process_32_kv();
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        // Process 8 QSA groups (= 32 tokens) at a time directly into s_kv_pos[32] in parallel!
        for (int gi0 = 0; gi0 < group_budget; gi0 += 8) {
            if (tid < 32) {
                int g_local = tid >> 2; // 0..7
                int c_local = tid & 3;  // 0..3
                int gi = gi0 + g_local;
                int p = -1;
                if (gi < group_budget) {
                    int32_t g = grps[gi];
                    if (g >= 0) {
                        int cand = g * compress_ratio + c_local;
                        if (cand <= pos) p = cand;
                    }
                }
                s_kv_pos[tid] = p;
            }
            __syncthreads();
            process_32_kv();
        }
        int num_full = (pos + 1) / compress_ratio;
        int tail_start = num_full * compress_ratio;
        if (tail_start <= pos) {
            if (tid < 32) {
                int p = tail_start + tid;
                s_kv_pos[tid] = (p <= pos) ? p : -1;
            }
            __syncthreads();
            process_32_kv();
        }
    }

    if (r < 8) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        int hq = hkv * 8 + r;
        size_t o_base = ((size_t)t * Hq + hq) * 256 + d_base;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            int d0 = dt * 16 + kgrp * 4;
            uint2 gv = *reinterpret_cast<const uint2*>(gate + o_base + d0);
            float2 g0 = q4_bf16x2_u32_to_f32x2(gv.x);
            float2 g1 = q4_bf16x2_u32_to_f32x2(gv.y);
            __hip_bfloat162 r0 = q4_floats2bf162(
                o_acc[dt][0] * inv_l * q4_sigmoid(g0.x),
                o_acc[dt][1] * inv_l * q4_sigmoid(g0.y));
            __hip_bfloat162 r1 = q4_floats2bf162(
                o_acc[dt][2] * inv_l * q4_sigmoid(g1.x),
                o_acc[dt][3] * inv_l * q4_sigmoid(g1.y));
            uint2 res;
            res.x = *reinterpret_cast<const uint32_t*>(&r0);
            res.y = *reinterpret_cast<const uint32_t*>(&r1);
            *reinterpret_cast<uint2*>(out + o_base + d0) = res;
        }
    }
#endif
}

#include "attn_decode_gfx1100.hiph"

// One block per selected four-token group. Fetch both BF16 planes directly
// from mapped RAM, keeping the absolute offsets expected by sparse attention.
// The last group can include the token just written by QK prep. Never read
// that token from the mirror or overwrite it in the device stage.
__global__ void qwen4_gather_kv_gfx1100_kernel(
    const int32_t* __restrict__ selected, int group_budget, int pos,
    const uint4* __restrict__ host_k, const uint4* __restrict__ host_v,
    uint4* __restrict__ stage_k, uint4* __restrict__ stage_v) {
    constexpr int vectors_per_row = 2 * 256 / 8;
    const int i = blockIdx.x;
    const int group = i < group_budget ? selected[i] : pos / 4;
    if (group < 0) return;
    const int row = group * 4 + threadIdx.x / vectors_per_row;
    if (row >= pos) return;
    const size_t j = (size_t)row * vectors_per_row + threadIdx.x % vectors_per_row;
    const uint4 k = host_k[j], v = host_v[j];
    stage_k[j] = k;
    stage_v[j] = v;
}

#include "qsa_wmma_gfx1100.hiph"

void launch_qwen4_sparse_attn(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    const __hip_bfloat16* idx_q, const __hip_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __hip_bfloat16* out,
    int T, int start_pos, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    hipStream_t stream, const Qwen4MappedKV* history, std::span<float> decode_scratch) {
    if (T <= 0) return;
    int max_pos = start_pos + T - 1;
    int group_budget = budget / compress_ratio;
    const int32_t* sel_ptr = nullptr;
    if (max_pos + 1 > budget) {
        int max_groups = (max_pos + 1) / compress_ratio;
        const bool tiled = T >= 16 && idx_heads == 4 && idx_dim == 128 && compress_ratio == 4 &&
                           q4_gfx1100_enabled("WARPGRID_Q4_QSA_TILED");
        if (q4_host_is_gfx950() && idx_dim == 128 && T >= 16) {
            dim3 sgrid((max_groups + 63) / 64, (T + 15) / 16);
            hipLaunchKernelGGL(qwen4_qsa_score_groups_gfx950_kernel, sgrid, dim3(256), 0, stream,
                               idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups, idx_heads, compress_ratio);
        } else if (tiled) {
            hipLaunchKernelGGL(qwen4_qsa_score_groups_gfx1100_kernel,
                               dim3((max_groups + 63) / 64, (T + 15) / 16), dim3(256), 0, stream,
                               idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups, idx_dim);
        } else {
            int threads = 128;
            hipLaunchKernelGGL(qwen4_qsa_score_groups_kernel, dim3((max_groups + threads - 1) / threads, T), dim3(threads), 0, stream,
                               idx_q, comp_k_cache, d_group_scores, T, start_pos, max_groups, idx_heads, idx_dim, compress_ratio);
        }
        // One query still uses the scalar score kernel. Its nonnegative
        // scores can use the same exact radix cutoff as tiled prefill.
        const bool decode = T == 1 && idx_heads == 4 && idx_dim == 128 && compress_ratio == 4;
        if (max_groups >= 4096 && (tiled || (decode && q4_decode_radix_enabled()))) {
            hipLaunchKernelGGL(qwen4_qsa_topk_groups_kernel<true>, dim3(T), dim3(256), 0, stream,
                               d_group_scores, d_selected_groups, T, start_pos, max_groups, compress_ratio, group_budget);
        } else {
            hipLaunchKernelGGL(qwen4_qsa_topk_groups_kernel<false>, dim3(T), dim3(256), 0, stream,
                               d_group_scores, d_selected_groups, T, start_pos, max_groups, compress_ratio, group_budget);
        }
        sel_ptr = d_selected_groups;
    }
    if (history) {
        if (T != 1 || !sel_ptr || !history->k || !history->v ||
            Hkv != 2 || head_dim != 256 || compress_ratio != 4)
            throw std::invalid_argument("Qwen4 mapped KV requires sparse single-token decode with 2x256 KV and four-token groups");
        // A tail of one contains only the current token. A full group is
        // already handled by the selector, including when pos % 4 == 3.
        const int tail = (start_pos + 1) % 4;
        hipLaunchKernelGGL(qwen4_gather_kv_gfx1100_kernel,
                           dim3(group_budget + (tail > 1)), dim3(256), 0, stream,
                           sel_ptr, group_budget, start_pos,
                           reinterpret_cast<const uint4*>(history->k), reinterpret_cast<const uint4*>(history->v),
                           reinterpret_cast<uint4*>(k_cache), reinterpret_cast<uint4*>(v_cache));
    }
    // A packed map entry uses nine bits for the list index and 22 for
    // the group id. Keep dense, decode and verification on their own paths.
    if (T >= 256 && start_pos >= budget && max_pos < (1 << 24) && sel_ptr && !history &&
        Hq == 16 && Hkv == 2 && head_dim == 256 && compress_ratio == 4 && budget == 2048 &&
        q4_host_is_gfx1100()) {
        hipLaunchKernelGGL(gfx1100_qsa::paired, dim3((T + 1) / 2, 2), dim3(128), 0, stream,
                           q, gate, k_cache, v_cache, sel_ptr, out, T, start_pos);
        return;
    }
    if (head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8 && q4_host_is_gfx950() && T >= 16) {
        hipLaunchKernelGGL(qwen4_sparse_attn_gqa8_gfx950_kernel, dim3(T, Hkv), dim3(256), 0, stream,
                           q, gate, k_cache, v_cache, sel_ptr, out,
                           start_pos, Hq, Hkv, compress_ratio, group_budget);
    } else if (T == 1 && start_pos >= 31 && Hq == gfx1100_attn::heads && Hkv == gfx1100_attn::kv_heads &&
               head_dim == gfx1100_attn::dim && compress_ratio == 4 && budget == gfx1100_attn::budget &&
               decode_scratch.size() >= gfx1100_attn::scratch_floats &&
               reinterpret_cast<uintptr_t>(decode_scratch.data()) % alignof(uint4) == 0 &&
               q4_host_is_gfx1100() && q4_gfx1100_enabled("WARPGRID_Q4_ATTN_DECODE")) {
        gfx1100_attn::launch(q, gate, k_cache, v_cache, sel_ptr, out,
                             start_pos + 1, decode_scratch.data(), stream);
    } else if (head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        auto launch = [&]<bool FullTiles>() {
            hipLaunchKernelGGL(qwen4_sparse_attn_gqa8_kernel<FullTiles>, dim3(T, Hkv), dim3(256), 0, stream,
                               q, gate, k_cache, v_cache, sel_ptr, out,
                               start_pos, Hq, Hkv, compress_ratio, group_budget);
        };
        if (T >= 256 && start_pos >= budget && q4_host_is_gfx1100())
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    } else {
        hipLaunchKernelGGL(qwen4_sparse_attn_kernel, dim3(T, Hq), dim3(head_dim), 0, stream,
                           q, gate, k_cache, v_cache, sel_ptr, out, T, start_pos, Hq, Hkv, head_dim, compress_ratio, group_budget);
    }
}

// HIP-Graph-safe T=1 decode kernels reading pos from device pointer d_pos
__global__ void qwen4_attn_qk_prep_decode_dpos_kernel(
    const __hip_bfloat16* __restrict__ q_proj_out,
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    int pos = *d_pos;
    __shared__ float smem[32];
    __shared__ float s_buf[256];

    if (h < Hq) {
        size_t in_base = (size_t)h * (2 * head_dim);
        size_t out_base = (size_t)h * head_dim;
        float qv = __bfloat162float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + head_dim + d];
        float ss = q4_block_sum(qv * qv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            q_out[out_base + d] = __float2bfloat16(x0);
            q_out[out_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            q_out[out_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else {
        int kh = h - Hq;
        size_t in_base = (size_t)kh * head_dim;
        size_t cache_base = ((size_t)pos * Hkv + kh) * head_dim;
        v_cache[cache_base + d] = v_in[in_base + d];
        float kv = __bfloat162float(k_in[in_base + d]);
        float ss = q4_block_sum(kv * kv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = kv * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            k_cache[cache_base + d] = __float2bfloat16(x0);
            k_cache[cache_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            k_cache[cache_base + d] = __float2bfloat16(s_buf[d]);
        }
    }
}

void launch_qwen4_attn_qk_prep_decode_dpos(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(qwen4_attn_qk_prep_decode_dpos_kernel, dim3(Hq + Hkv), dim3(head_dim), 0, stream,
                       q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, k_cache, v_cache,
                       d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_decode_dpos_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ k_tail,
    __hip_bfloat16* __restrict__ comp_k_cache,
    const int32_t* __restrict__ d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps) {
    int d = threadIdx.x;
    int pos = *d_pos;
    int slot_in_grp = pos % compress_ratio;
    int k_offset = n_heads * head_dim;
    k_tail[slot_in_grp * head_dim + d] = idx_qk[k_offset + d];
    __syncthreads();
    if (slot_in_grp == compress_ratio - 1) {
        __shared__ float smem[32];
        __shared__ float s_buf[128];
        float sum = 0.0f;
        for (int r = 0; r < compress_ratio; ++r) {
            sum += __bfloat162float(k_tail[r * head_dim + d]);
        }
        float mean_v = __bfloat162float(__float2bfloat16(sum / (float)compress_ratio));
        float ss = q4_block_sum(mean_v * mean_v, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = mean_v * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int grp_idx = pos / compress_ratio;
        int grp_start_pos = grp_idx * compress_ratio;
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d];
            float x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, grp_start_pos, rotary_dim, rope_theta);
            comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(x0);
            comp_k_cache[(size_t)grp_idx * head_dim + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(s_buf[d]);
        }
    }
}

void launch_qwen4_qsa_prep_decode_dpos(
    const __hip_bfloat16* idx_qk,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* idx_q_out, __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, hipStream_t stream) {
    (void)q_norm_w; (void)idx_q_out;
    hipLaunchKernelGGL(qwen4_qsa_k_compress_decode_dpos_kernel, dim3(1), dim3(head_dim), 0, stream,
                       idx_qk, k_norm_w, k_tail, comp_k_cache, d_pos, n_heads, head_dim, rotary_dim,
                       compress_ratio, rope_theta, eps);
}

__global__ void qwen4_dense_attn_decode_dpos_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim) {
    int hq = blockIdx.x;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = *d_pos;
    float scale = rsqrtf((float)head_dim);

    size_t q_base = (size_t)hq * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc = 0.0f;
    for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * head_dim;
        float k_val = __bfloat162float(k_cache[kv_base + d]);
        float score = q4_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __bfloat162float(v_cache[kv_base + d]);
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

void launch_qwen4_dense_attn_decode_dpos(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    __hip_bfloat16* out, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    hipStream_t stream) {
    hipLaunchKernelGGL(qwen4_dense_attn_decode_dpos_kernel, dim3(Hq), dim3(head_dim), 0, stream,
                       q, gate, k_cache, v_cache, out, d_pos, Hq, Hkv, head_dim);
}

// General T>=1 HIP-Graph-safe kernels reading start_pos from d_pos
__global__ void qwen4_attn_qk_prep_dpos_kernel(
    const __hip_bfloat16* __restrict__ q_proj_out, const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in, const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w, __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ gate_out, __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = (*d_pos) + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    if (h < Hq) {
        size_t in_base = ((size_t)t * Hq + h) * (2 * head_dim);
        size_t out_base = ((size_t)t * Hq + h) * head_dim;
        float qv = __bfloat162float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + head_dim + d];
        float ss = q4_block_sum(qv * qv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            q_out[out_base + d] = __float2bfloat16(x0);
            q_out[out_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            q_out[out_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else {
        int kh = h - Hq;
        size_t in_base = ((size_t)t * Hkv + kh) * head_dim;
        size_t cache_base = ((size_t)pos * Hkv + kh) * head_dim;
        v_cache[cache_base + d] = v_in[in_base + d];
        float kv = __bfloat162float(k_in[in_base + d]);
        float ss = q4_block_sum(kv * kv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = kv * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            k_cache[cache_base + d] = __float2bfloat16(x0);
            k_cache[cache_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            k_cache[cache_base + d] = __float2bfloat16(s_buf[d]);
        }
    }
}

void launch_qwen4_attn_qk_prep_dpos(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim, int rotary_dim,
    float rope_theta, float eps, hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_attn_qk_prep_dpos_kernel, dim3(T, Hq + Hkv), dim3(head_dim), 0, stream,
                       q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, k_cache, v_cache,
                       d_pos, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps);
}

__global__ void qwen4_qsa_k_compress_dpos_kernel(
    const __hip_bfloat16* __restrict__ idx_qk, const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ k_tail, __hip_bfloat16* __restrict__ comp_k_cache,
    int T, const int32_t* __restrict__ d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps,
    __hip_bfloat16* __restrict__ snap_tail) {
    int d = threadIdx.x;
    int start_pos = *d_pos;
    __shared__ float smem[32];
    __shared__ float s_buf[128];
    int k_offset = n_heads * head_dim;
    int stride = (n_heads + 1) * head_dim;
    for (int t = 0; t < T; ++t) {
        int pos = start_pos + t;
        int slot_in_grp = pos % compress_ratio;
        k_tail[slot_in_grp * head_dim + d] = idx_qk[(size_t)t * stride + k_offset + d];
        __syncthreads();
        if (slot_in_grp == compress_ratio - 1) {
            float sum = 0.0f;
            for (int r = 0; r < compress_ratio; ++r) sum += __bfloat162float(k_tail[r * head_dim + d]);
            float mean_v = __bfloat162float(__float2bfloat16(sum / (float)compress_ratio));
            float ss = q4_block_sum(mean_v * mean_v, smem);
            float inv = rsqrtf(ss / (float)head_dim + eps);
            s_buf[d] = mean_v * inv * (1.0f + __bfloat162float(k_norm_w[d]));
            __syncthreads();
            int grp_idx = pos / compress_ratio;
            int grp_start_pos = grp_idx * compress_ratio;
            int half_r = rotary_dim / 2;
            if (d < half_r) {
                float x0 = s_buf[d], x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, rotary_dim, rope_theta);
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(x0);
                comp_k_cache[(size_t)grp_idx * head_dim + d + half_r] = __float2bfloat16(x1);
            } else if (d >= rotary_dim) {
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(s_buf[d]);
            }
            __syncthreads();
        }
        if (snap_tail && t < T - 1) {
            __hip_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_k_compress_dpos(
    const __hip_bfloat16* idx_qk, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* snap_tail) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_qsa_k_compress_dpos_kernel, dim3(1), dim3(head_dim), 0, stream,
                       idx_qk, k_norm_w, k_tail, comp_k_cache, T, d_pos, n_heads, head_dim, rotary_dim,
                       compress_ratio, rope_theta, eps, snap_tail);
}

__global__ void qwen4_dense_attn_dpos_kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache, const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out, const int32_t* __restrict__ d_pos,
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
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * head_dim;
        float score = q4_block_sum(q_val * __bfloat162float(k_cache[kv_base + d]), smem);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __bfloat162float(v_cache[kv_base + d]);
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

void launch_qwen4_dense_attn_dpos(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    __hip_bfloat16* out, int T, const int32_t* d_pos, int Hq, int Hkv, int head_dim,
    hipStream_t stream) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_dense_attn_dpos_kernel, dim3(T, Hq), dim3(head_dim), 0, stream,
                       q, gate, k_cache, v_cache, out, d_pos, Hq, Hkv, head_dim);
}

__global__ void qwen4_qsa_q_prep_dpos_kernel(
    const __hip_bfloat16* __restrict__ idx_qk,
    const __hip_bfloat16* __restrict__ q_norm_w,
    __hip_bfloat16* __restrict__ idx_q_out,
    int T, const int32_t* __restrict__ d_pos, int n_heads, int head_dim, int rotary_dim,
    int budget, float rope_theta, float eps) {
    int start_pos = *d_pos;
    if (start_pos + T <= budget) return;
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = start_pos + t;
    __shared__ float smem[32];
    __shared__ float s_buf[128];

    size_t in_base = (size_t)t * (n_heads + 1) * head_dim + (size_t)h * head_dim;
    size_t out_base = ((size_t)t * n_heads + h) * head_dim;
    float qv = __bfloat162float(idx_qk[in_base + d]);
    float ss = q4_block_sum(qv * qv, smem);
    float inv = rsqrtf(ss / (float)head_dim + eps);
    s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
    __syncthreads();
    int half_r = rotary_dim / 2;
    if (d < half_r) {
        float x0 = s_buf[d];
        float x1 = s_buf[d + half_r];
        q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
        idx_q_out[out_base + d] = __float2bfloat16(x0);
        idx_q_out[out_base + d + half_r] = __float2bfloat16(x1);
    } else if (d >= rotary_dim) {
        idx_q_out[out_base + d] = __float2bfloat16(s_buf[d]);
    }
}

void launch_qwen4_qsa_prep_and_compress_dpos(
    const __hip_bfloat16* idx_qk,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* idx_q_out, __hip_bfloat16* k_tail, __hip_bfloat16* comp_k_cache,
    int T, const int32_t* d_pos, int n_heads, int head_dim, int rotary_dim,
    int compress_ratio, int budget, float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* snap_tail) {
    if (T <= 0) return;
    hipLaunchKernelGGL(qwen4_qsa_q_prep_dpos_kernel, dim3(T, n_heads), dim3(head_dim), 0, stream,
                       idx_qk, q_norm_w, idx_q_out, T, d_pos, n_heads, head_dim, rotary_dim, budget, rope_theta, eps);
    hipLaunchKernelGGL(qwen4_qsa_k_compress_dpos_kernel, dim3(1), dim3(head_dim), 0, stream,
                       idx_qk, k_norm_w, k_tail, comp_k_cache, T, d_pos, n_heads, head_dim, rotary_dim,
                       compress_ratio, rope_theta, eps, snap_tail);
}

__global__ void qwen4_qsa_score_groups_dpos_kernel(
    const __hip_bfloat16* __restrict__ idx_q,
    const __hip_bfloat16* __restrict__ comp_k_cache,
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
                float2 q0 = q4_bf16x2_u32_to_f32x2(qv.x); float2 k0 = q4_bf16x2_u32_to_f32x2(kv.x);
                float2 q1 = q4_bf16x2_u32_to_f32x2(qv.y); float2 k1 = q4_bf16x2_u32_to_f32x2(kv.y);
                float2 q2 = q4_bf16x2_u32_to_f32x2(qv.z); float2 k2 = q4_bf16x2_u32_to_f32x2(kv.z);
                float2 q3 = q4_bf16x2_u32_to_f32x2(qv.w); float2 k3 = q4_bf16x2_u32_to_f32x2(kv.w);
                dot += q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y
                     + q2.x * k2.x + q2.y * k2.y + q3.x * k3.x + q3.y * k3.y;
            }
            if (dot > 0.0f) total += dot;
        }
        scores[(size_t)t * max_groups_stride + g] = total * inv_sqrt;
    }
}

__global__ void qwen4_qsa_topk_groups_dpos_kernel(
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
    const float* row = scores + (size_t)t * max_groups_stride;
    int32_t* out = selected_groups + (size_t)t * group_budget;
    qwen4_qsa_topk_groups_impl(row, out, complete_groups, group_budget);
}

// GQA-8 Warp-Vectorized Sparse Attention with device-side d_pos (HIP-Graph safe)
__global__ void qwen4_sparse_attn_dpos_gqa8_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + wid;
    const int pos = (*d_pos) + t;
    const float scale = 0.0625f;

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    float2 q0 = q4_bf16x2_u32_to_f32x2(qv.x);
    float2 q1 = q4_bf16x2_u32_to_f32x2(qv.y);
    float2 q2 = q4_bf16x2_u32_to_f32x2(qv.z);
    float2 q3 = q4_bf16x2_u32_to_f32x2(qv.w);
    float qr[8] = {
        q0.x * scale, q0.y * scale, q1.x * scale, q1.y * scale,
        q2.x * scale, q2.y * scale, q3.x * scale, q3.y * scale
    };

    __shared__ uint4 s_K[4][32];
    __shared__ uint4 s_V[4][32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_group = [&](int base_p, int valid_cnt) {
        if (wid < 4) {
            if (wid < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + wid) * Hkv + hkv) * 256 + lane * 8;
                s_K[wid][lane] = *reinterpret_cast<const uint4*>(k_cache + kv_base);
            }
        } else {
            int r = wid - 4;
            if (r < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + r) * Hkv + hkv) * 256 + lane * 8;
                s_V[r][lane] = *reinterpret_cast<const uint4*>(v_cache + kv_base);
            }
        }
        __syncthreads();

        for (int r = 0; r < valid_cnt; ++r) {
            uint4 kv = s_K[r][lane];
            float2 k0 = q4_bf16x2_u32_to_f32x2(kv.x);
            float2 k1 = q4_bf16x2_u32_to_f32x2(kv.y);
            float2 k2 = q4_bf16x2_u32_to_f32x2(kv.z);
            float2 k3 = q4_bf16x2_u32_to_f32x2(kv.w);
            float dot = qr[0] * k0.x;
            dot = fmaf(qr[1], k0.y, dot);
            dot = fmaf(qr[2], k1.x, dot); dot = fmaf(qr[3], k1.y, dot);
            dot = fmaf(qr[4], k2.x, dot); dot = fmaf(qr[5], k2.y, dot);
            dot = fmaf(qr[6], k3.x, dot); dot = fmaf(qr[7], k3.y, dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor(dot, off, 32);
            }
            float m_new = fmaxf(m_i, dot);
            float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            uint4 vv = s_V[r][lane];
            float2 v0 = q4_bf16x2_u32_to_f32x2(vv.x);
            float2 v1 = q4_bf16x2_u32_to_f32x2(vv.y);
            float2 v2 = q4_bf16x2_u32_to_f32x2(vv.z);
            float2 v3 = q4_bf16x2_u32_to_f32x2(vv.w);
            acc[0] = fmaf(p, v0.x, acc[0] * alpha); acc[1] = fmaf(p, v0.y, acc[1] * alpha);
            acc[2] = fmaf(p, v1.x, acc[2] * alpha); acc[3] = fmaf(p, v1.y, acc[3] * alpha);
            acc[4] = fmaf(p, v2.x, acc[4] * alpha); acc[5] = fmaf(p, v2.y, acc[5] * alpha);
            acc[6] = fmaf(p, v3.x, acc[6] * alpha); acc[7] = fmaf(p, v3.y, acc[7] * alpha);
        }
        __syncthreads();
    };

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 4) >> 2;
        for (int b = 0; b < n_blks; ++b) {
            int base_p = b << 2;
            process_group(base_p, q4_min(4, pos + 1 - base_p));
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = 0; gi < group_budget; ++gi) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = q4_min(4, pos + 1 - base_p);
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        int complete_groups = (pos + 1) / compress_ratio;
        int tail_start = complete_groups * compress_ratio;
        int tail_cnt = pos + 1 - tail_start;
        if (tail_cnt > 0) process_group(tail_start, tail_cnt);
    }

    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    uint4 gv = *reinterpret_cast<const uint4*>(gate + q_base);
    float2 g0 = q4_bf16x2_u32_to_f32x2(gv.x);
    float2 g1 = q4_bf16x2_u32_to_f32x2(gv.y);
    float2 g2 = q4_bf16x2_u32_to_f32x2(gv.z);
    float2 g3 = q4_bf16x2_u32_to_f32x2(gv.w);
    float r0 = acc[0] * inv_l * q4_sigmoid(g0.x), r1 = acc[1] * inv_l * q4_sigmoid(g0.y);
    float r2 = acc[2] * inv_l * q4_sigmoid(g1.x), r3 = acc[3] * inv_l * q4_sigmoid(g1.y);
    float r4 = acc[4] * inv_l * q4_sigmoid(g2.x), r5 = acc[5] * inv_l * q4_sigmoid(g2.y);
    float r6 = acc[6] * inv_l * q4_sigmoid(g3.x), r7 = acc[7] * inv_l * q4_sigmoid(g3.y);
    uint4 ov;
    ov.x = q4_f32x2_to_bf16x2_u32(r0, r1);
    ov.y = q4_f32x2_to_bf16x2_u32(r2, r3);
    ov.z = q4_f32x2_to_bf16x2_u32(r4, r5);
    ov.w = q4_f32x2_to_bf16x2_u32(r6, r7);
    *reinterpret_cast<uint4*>(out + q_base) = ov;
}

__global__ void qwen4_sparse_attn_dpos_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    __hip_bfloat16* __restrict__ out,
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
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * head_dim;
        float k_val = __bfloat162float(k_cache[kv_base + d]);
        float score = q4_block_sum(q_val * k_val, smem);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __bfloat162float(v_cache[kv_base + d]);
        m_i = m_new;
    };

    if ((pos + 1) <= budget) {
        for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
            attend_token(kv_pos);
        }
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
        for (int kv_pos = tail_start; kv_pos <= pos; ++kv_pos) {
            attend_token(kv_pos);
        }
    }

    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// FlashDecoding split-KV GQA8 full/sparse attention (N_SPLITS=16, 100% HIP-Graph safe!)
// Eliminates the 2-block-on-256-CU bottleneck at seq_len >= 128 (~16x faster at 1K-32K ctx!)
static constexpr int kQ4AttnSplits = 16;

__global__ void qwen4_sparse_attn_dpos_gqa8_split_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ split_buf, // [T, Hq, kQ4AttnSplits, 258] (acc[256], m, l)
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget) {
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int sp = blockIdx.z; // 0..kQ4AttnSplits-1
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + wid;
    const int pos = (*d_pos) + t;
    const float scale = 0.0625f;

    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    float2 q0 = q4_bf16x2_u32_to_f32x2(qv.x);
    float2 q1 = q4_bf16x2_u32_to_f32x2(qv.y);
    float2 q2 = q4_bf16x2_u32_to_f32x2(qv.z);
    float2 q3 = q4_bf16x2_u32_to_f32x2(qv.w);
    float qr[8] = {
        q0.x * scale, q0.y * scale, q1.x * scale, q1.y * scale,
        q2.x * scale, q2.y * scale, q3.x * scale, q3.y * scale
    };

    __shared__ uint4 s_K[4][32];
    __shared__ uint4 s_V[4][32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    auto process_group = [&](int base_p, int valid_cnt) {
        if (wid < 4) {
            if (wid < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + wid) * Hkv + hkv) * 256 + lane * 8;
                s_K[wid][lane] = *reinterpret_cast<const uint4*>(k_cache + kv_base);
            }
        } else {
            int r = wid - 4;
            if (r < valid_cnt) {
                size_t kv_base = ((size_t)(base_p + r) * Hkv + hkv) * 256 + lane * 8;
                s_V[r][lane] = *reinterpret_cast<const uint4*>(v_cache + kv_base);
            }
        }
        __syncthreads();

        for (int r = 0; r < valid_cnt; ++r) {
            uint4 kv = s_K[r][lane];
            float2 k0 = q4_bf16x2_u32_to_f32x2(kv.x);
            float2 k1 = q4_bf16x2_u32_to_f32x2(kv.y);
            float2 k2 = q4_bf16x2_u32_to_f32x2(kv.z);
            float2 k3 = q4_bf16x2_u32_to_f32x2(kv.w);
            float dot = qr[0] * k0.x;
            dot = fmaf(qr[1], k0.y, dot);
            dot = fmaf(qr[2], k1.x, dot); dot = fmaf(qr[3], k1.y, dot);
            dot = fmaf(qr[4], k2.x, dot); dot = fmaf(qr[5], k2.y, dot);
            dot = fmaf(qr[6], k3.x, dot); dot = fmaf(qr[7], k3.y, dot);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor(dot, off, 32);
            }
            float m_new = fmaxf(m_i, dot);
            float alpha = (m_i > -1e30f) ? expf(m_i - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            uint4 vv = s_V[r][lane];
            float2 v0 = q4_bf16x2_u32_to_f32x2(vv.x);
            float2 v1 = q4_bf16x2_u32_to_f32x2(vv.y);
            float2 v2 = q4_bf16x2_u32_to_f32x2(vv.z);
            float2 v3 = q4_bf16x2_u32_to_f32x2(vv.w);
            acc[0] = fmaf(p, v0.x, acc[0] * alpha); acc[1] = fmaf(p, v0.y, acc[1] * alpha);
            acc[2] = fmaf(p, v1.x, acc[2] * alpha); acc[3] = fmaf(p, v1.y, acc[3] * alpha);
            acc[4] = fmaf(p, v2.x, acc[4] * alpha); acc[5] = fmaf(p, v2.y, acc[5] * alpha);
            acc[6] = fmaf(p, v3.x, acc[6] * alpha); acc[7] = fmaf(p, v3.y, acc[7] * alpha);
        }
        __syncthreads();
    };

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 4) >> 2;
        for (int b = sp; b < n_blks; b += kQ4AttnSplits) {
            int base_p = b << 2;
            process_group(base_p, q4_min(4, pos + 1 - base_p));
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        for (int gi = sp; gi < group_budget; gi += kQ4AttnSplits) {
            int32_t g = grps[gi];
            if (g < 0) continue;
            int base_p = g * compress_ratio;
            int valid_cnt = q4_min(4, pos + 1 - base_p);
            if (valid_cnt > 0) process_group(base_p, valid_cnt);
        }
        if (sp == 0) {
            int complete_groups = (pos + 1) / compress_ratio;
            int tail_start = complete_groups * compress_ratio;
            int tail_cnt = pos + 1 - tail_start;
            if (tail_cnt > 0) process_group(tail_start, tail_cnt);
        }
    }

    size_t sb_off = (((size_t)t * Hq + hq) * kQ4AttnSplits + sp) * 258;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        split_buf[sb_off + lane * 8 + i] = acc[i];
    }
    if (lane == 0) {
        split_buf[sb_off + 256] = m_i;
        split_buf[sb_off + 257] = l_i;
    }
}

__global__ void qwen4_sparse_attn_dpos_gqa8_combine_kernel(
    const float* __restrict__ split_buf,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ out,
    int Hq) {
    int t = blockIdx.x;
    int hq = blockIdx.y;
    int lane = threadIdx.x; // 0..31 (8 dims per lane = 256)
    size_t head_base = ((size_t)t * Hq + hq) * kQ4AttnSplits * 258;

    float m_tot = -FLT_MAX;
    float l_tot = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int sp = 0; sp < kQ4AttnSplits; ++sp) {
        size_t off = head_base + (size_t)sp * 258;
        float l_sp = split_buf[off + 257];
        if (l_sp <= 0.0f) continue;
        float m_sp = split_buf[off + 256];
        float m_new = fmaxf(m_tot, m_sp);
        float a_old = (m_tot > -1e30f) ? expf(m_tot - m_new) : 0.0f;
        float a_new = expf(m_sp - m_new);
        l_tot = l_tot * a_old + l_sp * a_new;
        m_tot = m_new;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(a_new, split_buf[off + lane * 8 + i], acc[i] * a_old);
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    size_t q_base = ((size_t)t * Hq + hq) * 256 + lane * 8;
    uint4 gv = *reinterpret_cast<const uint4*>(gate + q_base);
    float2 g0 = q4_bf16x2_u32_to_f32x2(gv.x);
    float2 g1 = q4_bf16x2_u32_to_f32x2(gv.y);
    float2 g2 = q4_bf16x2_u32_to_f32x2(gv.z);
    float2 g3 = q4_bf16x2_u32_to_f32x2(gv.w);
    float r0 = acc[0] * inv_l * q4_sigmoid(g0.x), r1 = acc[1] * inv_l * q4_sigmoid(g0.y);
    float r2 = acc[2] * inv_l * q4_sigmoid(g1.x), r3 = acc[3] * inv_l * q4_sigmoid(g1.y);
    float r4 = acc[4] * inv_l * q4_sigmoid(g2.x), r5 = acc[5] * inv_l * q4_sigmoid(g2.y);
    float r6 = acc[6] * inv_l * q4_sigmoid(g3.x), r7 = acc[7] * inv_l * q4_sigmoid(g3.y);
    uint4 ov;
    ov.x = q4_f32x2_to_bf16x2_u32(r0, r1);
    ov.y = q4_f32x2_to_bf16x2_u32(r2, r3);
    ov.z = q4_f32x2_to_bf16x2_u32(r4, r5);
    ov.w = q4_f32x2_to_bf16x2_u32(r6, r7);
    *reinterpret_cast<uint4*>(out + q_base) = ov;
}

// gfx950 4-wave64 MFMA GQA8 sparse/dense attention split kernel for c=1..8 (exp2f, 32 KV tokens/step!)
__global__ void qwen4_sparse_attn_dpos_gqa8_4w_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ selected_groups,
    float* __restrict__ split_buf, // [T, Hq, n_splits, 258]
    const int32_t* __restrict__ d_pos,
    int Hq, int Hkv, int compress_ratio, int group_budget, int budget, int n_splits) {
#if defined(__gfx950__)
    const int t = blockIdx.x;
    const int hkv = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x; // 0..255 (4 wave64s)
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int r = lane & 15;
    const int kgrp = lane >> 4;
    const int pos = d_pos[0] + t;
    const float scale = 0.0625f * 1.4426950408889634f;

    q4_bf16x8_t q_reg[2];
    if (r < 8) {
        const __hip_bfloat16* qp = q + ((size_t)t * Hq + hkv * 8 + r) * 256 + wid * 64 + kgrp * 8;
        q_reg[0] = *reinterpret_cast<const q4_bf16x8_t*>(qp);
        q_reg[1] = *reinterpret_cast<const q4_bf16x8_t*>(qp + 32);
    } else {
        q_reg[0] = {0, 0, 0, 0, 0, 0, 0, 0};
        q_reg[1] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    q4_f32x4_t o_acc[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    __shared__ uint4 s_kv[32][33];
    __shared__ float s_S[4][2][128];
    __shared__ uint32_t s_P[8][16];
    __shared__ int32_t s_pos[32];

    const int ld_row = tid >> 5; // 0..7
    const int ld_col = tid & 31; // 0..31

    auto process_32 = [&](int valid_cnt) {
        #pragma unroll
        for (int p8 = 0; p8 < 32; p8 += 8) {
            int p = p8 + ld_row;
            int kp = (p < valid_cnt) ? s_pos[p] : -1;
            if (kp >= 0) {
                size_t off = ((size_t)kp * Hkv + hkv) * 256 + ld_col * 8;
                q4_u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4_t*>(k_cache + off));
                s_kv[p][ld_col] = make_uint4(v[0], v[1], v[2], v[3]);
            } else {
                s_kv[p][ld_col] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        q4_f32x4_t s0 = {0,0,0,0}, s1 = {0,0,0,0};
        int c_base = wid * 8 + kgrp;
        uint4 k00 = s_kv[r][c_base],      k01 = s_kv[r][c_base + 4];
        uint4 k10 = s_kv[16 + r][c_base], k11 = s_kv[16 + r][c_base + 4];
        s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(*reinterpret_cast<const q4_bf16x8_t*>(&k00), q_reg[0], s0, 0, 0, 0);
        s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(*reinterpret_cast<const q4_bf16x8_t*>(&k01), q_reg[1], s0, 0, 0, 0);
        s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(*reinterpret_cast<const q4_bf16x8_t*>(&k10), q_reg[0], s1, 0, 0, 0);
        s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(*reinterpret_cast<const q4_bf16x8_t*>(&k11), q_reg[1], s1, 0, 0, 0);

        if (r < 8) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = (kgrp * 4 + i) * 8 + r;
                s_S[wid][0][idx] = s0[i];
                s_S[wid][1][idx] = s1[i];
            }
        }
        __syncthreads();

        q4_u32x4_t v_pf[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int p = s * 8 + ld_row;
            int kp = (p < valid_cnt) ? s_pos[p] : -1;
            if (kp >= 0) {
                size_t off = ((size_t)kp * Hkv + hkv) * 256 + ld_col * 8;
                v_pf[s] = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4_t*>(v_cache + off));
            } else {
                v_pf[s] = {0, 0, 0, 0};
            }
        }

        if (r < 8) {
            float local_max = -FLT_MAX;
            float sc0[4], sc1[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int p0 = kgrp * 4 + i;
                int p1 = 16 + p0;
                int idx = p0 * 8 + r;
                float v0 = s_S[0][0][idx] + s_S[1][0][idx] + s_S[2][0][idx] + s_S[3][0][idx];
                float v1 = s_S[0][1][idx] + s_S[1][1][idx] + s_S[2][1][idx] + s_S[3][1][idx];
                bool ok0 = (p0 < valid_cnt && s_pos[p0] >= 0);
                bool ok1 = (p1 < valid_cnt && s_pos[p1] >= 0);
                sc0[i] = ok0 ? (v0 * scale) : -FLT_MAX;
                sc1[i] = ok1 ? (v1 * scale) : -FLT_MAX;
                local_max = fmaxf(local_max, fmaxf(sc0[i], sc1[i]));
            }
            local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
            local_max = fmaxf(local_max, __shfl_xor(local_max, 32));
            float m_new = fmaxf(m_i, local_max);
            float alpha = (m_i > -1e30f) ? exp2f(m_i - m_new) : 0.0f;

            float p0_0 = (sc0[0] > -1e30f) ? exp2f(sc0[0] - m_new) : 0.0f;
            float p0_1 = (sc0[1] > -1e30f) ? exp2f(sc0[1] - m_new) : 0.0f;
            float p0_2 = (sc0[2] > -1e30f) ? exp2f(sc0[2] - m_new) : 0.0f;
            float p0_3 = (sc0[3] > -1e30f) ? exp2f(sc0[3] - m_new) : 0.0f;
            float p1_0 = (sc1[0] > -1e30f) ? exp2f(sc1[0] - m_new) : 0.0f;
            float p1_1 = (sc1[1] > -1e30f) ? exp2f(sc1[1] - m_new) : 0.0f;
            float p1_2 = (sc1[2] > -1e30f) ? exp2f(sc1[2] - m_new) : 0.0f;
            float p1_3 = (sc1[3] > -1e30f) ? exp2f(sc1[3] - m_new) : 0.0f;
            float local_sum = (p0_0 + p0_1 + p0_2 + p0_3) + (p1_0 + p1_1 + p1_2 + p1_3);
            local_sum += __shfl_xor(local_sum, 16);
            local_sum += __shfl_xor(local_sum, 32);
            l_i = l_i * alpha + local_sum;
            m_i = m_new;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int d16 = 0; d16 < 4; ++d16) o_acc[d16] *= alpha;
            }
            if (wid == 0) {
                s_P[r][kgrp * 2 + 0]     = q4_f32x2_to_bf16x2_u32(p0_0, p0_1);
                s_P[r][kgrp * 2 + 1]     = q4_f32x2_to_bf16x2_u32(p0_2, p0_3);
                s_P[r][8 + kgrp * 2 + 0] = q4_f32x2_to_bf16x2_u32(p1_0, p1_1);
                s_P[r][8 + kgrp * 2 + 1] = q4_f32x2_to_bf16x2_u32(p1_2, p1_3);
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            s_kv[s * 8 + ld_row][ld_col] = make_uint4(v_pf[s][0], v_pf[s][1], v_pf[s][2], v_pf[s][3]);
        }
        __syncthreads();

        q4_bf16x8_t p_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r < 8) {
            uint4 p_u4 = make_uint4(s_P[r][kgrp * 4 + 0], s_P[r][kgrp * 4 + 1],
                                    s_P[r][kgrp * 4 + 2], s_P[r][kgrp * 4 + 3]);
            p_reg = *reinterpret_cast<const q4_bf16x8_t*>(&p_u4);
        }
        const short* s_vb = reinterpret_cast<const short*>(s_kv);
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            int d_col = wid * 64 + d16 * 16 + r;
            int kv_base = kgrp * 8;
            q4_bf16x8_t v_reg;
            #pragma unroll
            for (int j = 0; j < 8; ++j) v_reg[j] = s_vb[(kv_base + j) * 264 + d_col];
            o_acc[d16] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[d16], 0, 0, 0);
        }
        __syncthreads();
    };

    if ((pos + 1) <= budget) {
        int n_blks = (pos + 32) >> 5;
        for (int blk = sp; blk < n_blks; blk += n_splits) {
            int base_p = blk << 5;
            int valid_cnt = q4_min(32, pos + 1 - base_p);
            if (tid < 32) s_pos[tid] = (tid < valid_cnt) ? (base_p + tid) : -1;
            __syncthreads();
            process_32(valid_cnt);
        }
    } else {
        const int32_t* grps = selected_groups + (size_t)t * group_budget;
        int n_gblks = (group_budget + 7) >> 3; // 8 groups x 4 tokens = 32 KV tokens!
        for (int gb = sp; gb < n_gblks; gb += n_splits) {
            if (tid < 32) {
                int gi = gb * 8 + (tid >> 2);
                int sub = tid & 3;
                int kp = -1;
                if (gi < group_budget) {
                    int32_t g = grps[gi];
                    if (g >= 0) {
                        int cand = g * compress_ratio + sub;
                        if (cand <= pos) kp = cand;
                    }
                }
                s_pos[tid] = kp;
            }
            __syncthreads();
            process_32(32);
        }
        if (sp == 0) {
            int complete_groups = (pos + 1) / compress_ratio;
            int tail_start = complete_groups * compress_ratio;
            int tail_cnt = pos + 1 - tail_start;
            if (tail_cnt > 0) {
                if (tid < 32) s_pos[tid] = (tid < tail_cnt) ? (tail_start + tid) : -1;
                __syncthreads();
                process_32(tail_cnt);
            }
        }
    }

    if (r < 8) {
        int hq = hkv * 8 + r;
        size_t sb_off = (((size_t)t * Hq + hq) * n_splits + sp) * 258;
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            int d_base = wid * 64 + d16 * 16 + kgrp * 4;
            split_buf[sb_off + d_base + 0] = o_acc[d16][0];
            split_buf[sb_off + d_base + 1] = o_acc[d16][1];
            split_buf[sb_off + d_base + 2] = o_acc[d16][2];
            split_buf[sb_off + d_base + 3] = o_acc[d16][3];
        }
        if (wid == 0 && kgrp == 0) {
            split_buf[sb_off + 256] = m_i;
            split_buf[sb_off + 257] = l_i;
        }
    }
#endif
}

__global__ void qwen4_dense_attn_batch_gqa8_combine_kernel(
    const float* __restrict__ split_buf,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    int Hq, int n_splits);

void launch_qwen4_sparse_attn_dpos(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    const __hip_bfloat16* idx_q, const __hip_bfloat16* comp_k_cache,
    float* d_group_scores, int32_t* d_selected_groups,
    __hip_bfloat16* out,
    int T, const int32_t* d_pos, int max_groups_stride, int Hq, int Hkv, int head_dim,
    int idx_heads, int idx_dim, int compress_ratio, int budget,
    hipStream_t stream, float* d_split_buf) {
    if (T <= 0) return;
    int group_budget = budget / compress_ratio;
    hipLaunchKernelGGL(qwen4_qsa_score_groups_dpos_kernel, dim3(64, T), dim3(128), 0, stream,
                       idx_q, comp_k_cache, d_group_scores, T, d_pos, max_groups_stride,
                       idx_heads, idx_dim, compress_ratio, budget);
    hipLaunchKernelGGL(qwen4_qsa_topk_groups_dpos_kernel, dim3(T), dim3(256), 0, stream,
                       d_group_scores, d_selected_groups, T, d_pos, max_groups_stride,
                       compress_ratio, group_budget, budget);
    if (head_dim == 256 && compress_ratio == 4 && Hq == Hkv * 8) {
        if (d_split_buf && T <= 8) {
            if (qwen4_rocm_supports_chunked_deltanet()) {
                int n_splits = (T == 1) ? 32 : 16;
                hipLaunchKernelGGL(qwen4_sparse_attn_dpos_gqa8_4w_mfma_gfx950_kernel,
                                   dim3(T, Hkv, n_splits), dim3(256), 0, stream,
                                   q, k_cache, v_cache, d_selected_groups, d_split_buf, d_pos,
                                   Hq, Hkv, compress_ratio, group_budget, budget, n_splits);
                hipLaunchKernelGGL(qwen4_dense_attn_batch_gqa8_combine_kernel,
                                   dim3(T, (Hq + 7) / 8), dim3(256), 0, stream,
                                   d_split_buf, gate, out, (uint8_t*)nullptr, Hq, n_splits);
                return;
            }
            hipLaunchKernelGGL(qwen4_sparse_attn_dpos_gqa8_split_kernel, dim3(T, Hkv, kQ4AttnSplits), dim3(256), 0, stream,
                               q, k_cache, v_cache, d_selected_groups, d_split_buf, d_pos,
                               Hq, Hkv, compress_ratio, group_budget, budget);
            hipLaunchKernelGGL(qwen4_sparse_attn_dpos_gqa8_combine_kernel, dim3(T, Hq), dim3(32), 0, stream,
                               d_split_buf, gate, out, Hq);
        } else {
            hipLaunchKernelGGL(qwen4_sparse_attn_dpos_gqa8_kernel, dim3(T, Hkv), dim3(256), 0, stream,
                               q, gate, k_cache, v_cache, d_selected_groups, out, d_pos,
                               Hq, Hkv, compress_ratio, group_budget, budget);
        }
    } else {
        hipLaunchKernelGGL(qwen4_sparse_attn_dpos_kernel, dim3(T, Hq), dim3(head_dim), 0, stream,
                           q, gate, k_cache, v_cache, d_selected_groups, out, d_pos,
                           Hq, Hkv, head_dim, compress_ratio, group_budget, budget);
    }
}

// ---------------------------------------------------------------------------
// 6. MoE Router (E=256, top-8, softmax + norm_topk_prob) — warp-parallel register top-K
// ---------------------------------------------------------------------------
__device__ __forceinline__ float q4_warp_max(float v) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down(v, off));
    }
    return __shfl(v, 0);
}

__device__ __forceinline__ void q4_warp_argmax(float& val, int32_t& idx) {
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        float ov = __shfl_down(val, off);
        int32_t oi = __shfl_down(idx, off);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__global__ void qwen4_moe_router_kernel(
    const __hip_bfloat16* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int E, int K, bool norm_topk_prob) {
    int t = blockIdx.x;
    int lane = threadIdx.x; // 1 wavefront (64 on CDNA, 32 on RDNA)
    const __hip_bfloat16* row = logits + (size_t)t * E;

    // Each lane holds up to 8 elements (supports E <= 512 on wave64, E <= 256 on wave32)
    float vals[8];
    int32_t idxs[8];
    int n_items = 0;
    float local_max = -FLT_MAX;
    for (int e = lane; e < E; e += warpSize) {
        float v = __bfloat162float(row[e]);
        vals[n_items] = v;
        idxs[n_items] = e;
        local_max = fmaxf(local_max, v);
        n_items++;
    }
    float max_v = q4_warp_max(local_max);

    float local_sum = 0.0f;
    for (int i = 0; i < n_items; ++i) {
        vals[i] = expf(vals[i] - max_v);
        local_sum += vals[i];
    }
    float sum_ex = __shfl(q4_warp_sum(local_sum), 0);
    float inv_sum = (sum_ex > 0.0f) ? (1.0f / sum_ex) : 0.0f;
    for (int i = 0; i < n_items; ++i) {
        vals[i] *= inv_sum;
    }

    float wsum = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bv = -1.0f;
        int32_t bi = E;
        int best_slot = -1;
        for (int i = 0; i < n_items; ++i) {
            if (vals[i] > bv || (vals[i] == bv && idxs[i] < bi)) {
                bv = vals[i];
                bi = idxs[i];
                best_slot = i;
            }
        }
        float wv = bv;
        int32_t wi = bi;
        q4_warp_argmax(wv, wi);
        int32_t win_i = __shfl(wi, 0);
        float win_v = __shfl(wv, 0);
        if (best_slot >= 0 && bi == win_i) {
            vals[best_slot] = -2.0f;
        }
        if (lane == 0) {
            topk_ids[(size_t)t * K + k] = win_i;
            topk_weights[(size_t)t * K + k] = win_v;
            wsum += win_v;
        }
    }
    if (lane == 0 && norm_topk_prob && wsum > 0.0f) {
        float inv_w = 1.0f / wsum;
        for (int k = 0; k < K; ++k) {
            topk_weights[(size_t)t * K + k] *= inv_w;
        }
    }
}

// One grid per batch of up to eight missing experts, including warm prefill.
// The down projection is transposed but has the same packed size.
__global__ void qwen4_expert_gather_gfx1100_kernel(
    Qwen4ExpertBatch batch, Qwen4ExpertPool pool, int weights, int scales) {
    const auto entry = batch.entries[blockIdx.z];
    const int proj = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int span = weights + scales;
    if (j >= span) return;
    const auto* src = reinterpret_cast<const uint4*>(entry.src);
    const uint4 data = src[proj * span + j];
    if (j < weights)
        reinterpret_cast<uint4*>(pool.weights[proj])[(size_t)entry.slot * weights + j] = data;
    else
        reinterpret_cast<uint4*>(pool.scales[proj])[(size_t)entry.slot * scales + j - weights] = data;
    if (j == 0)
        pool.globals[proj][entry.slot] = reinterpret_cast<const float*>(src + 3 * span)[proj];
}

void launch_qwen4_expert_gather(Qwen4ExpertBatch batch, int count, Qwen4ExpertPool pool,
                                size_t weight_bytes, size_t scale_bytes, hipStream_t stream) {
    if (!count) return;
    if (count < 0 || count > Qwen4ExpertBatch::capacity || !weight_bytes || !scale_bytes ||
        (weight_bytes | scale_bytes) % sizeof(uint4))
        throw std::invalid_argument("invalid Qwen4 expert gather batch or vector alignment");
    const int weights = weight_bytes / sizeof(uint4), scales = scale_bytes / sizeof(uint4);
    hipLaunchKernelGGL(qwen4_expert_gather_gfx1100_kernel,
                       dim3((weights + scales + 255) / 256, 3, count), dim3(256), 0, stream,
                       batch, pool, weights, scales);
}

void launch_qwen4_moe_router(
    const __hip_bfloat16* logits, int32_t* topk_ids, float* topk_weights,
    int T, int E, int K, bool norm_topk_prob, hipStream_t stream) {
    if (T <= 0) return;
    int ws = q4_host_warp_size();
    hipLaunchKernelGGL(qwen4_moe_router_kernel, dim3(T), dim3(ws), 0, stream,
                       logits, topk_ids, topk_weights, E, K, norm_topk_prob);
}

// ---------------------------------------------------------------------------
// 7. ModelOpt NVFP4 MoE (group_size=16, wave64/wave32 vectorized + __shfl LUT)
// ---------------------------------------------------------------------------
__global__ void qwen4_moe_nvfp4_gate_up_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __hip_bfloat16* __restrict__ act_buf,
    int D, int inter, int K, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk / K;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;

    float lut = q4_init_e2m1_lut();
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    const uint4* x4_g = reinterpret_cast<const uint4*>(x + (size_t)t * D);
    size_t w_stride_row = (size_t)D / 2;
    size_t sc_stride_row = (size_t)D / 16;
    float g_gs = w_gate_gs[e];
    float u_gs = w_up_gs[e];

    if ((D & 31) == 0 && (D >> 5) <= warpSize) {
        // Fast path: 2 output rows per wave, x loaded ONCE into registers (zero LDS, zero __syncthreads!)
        int row0 = (blockIdx.y * nwarps + wid) * 2;
        if (row0 >= inter) return;
        int row1 = row0 + 1;
        bool has1 = (row1 < inter);
        int num_pairs = D >> 5;
        uint4 xv0 = make_uint4(0, 0, 0, 0), xv1 = xv0, xv2 = xv0, xv3 = xv0;
        if (lane < num_pairs) {
            xv0 = x4_g[lane * 4];
            xv1 = x4_g[lane * 4 + 1];
            xv2 = x4_g[lane * 4 + 2];
            xv3 = x4_g[lane * 4 + 3];
        }
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        if (lane < num_pairs) {
            int g0 = lane << 1;
            size_t e_w0 = ((size_t)e * inter + row0) * w_stride_row;
            size_t e_sc0 = ((size_t)e * inter + row0) * sc_stride_row;
            uint4 bg0 = reinterpret_cast<const uint4*>(w_gate + e_w0)[lane];
            uint4 bu0 = reinterpret_cast<const uint4*>(w_up + e_w0)[lane];
            float sg00 = q4_fp8_e4m3_to_f32(w_gate_sc[e_sc0 + g0]);
            float sg01 = q4_fp8_e4m3_to_f32(w_gate_sc[e_sc0 + g0 + 1]);
            float su00 = q4_fp8_e4m3_to_f32(w_up_sc[e_sc0 + g0]);
            float su01 = q4_fp8_e4m3_to_f32(w_up_sc[e_sc0 + g0 + 1]);
            ag0 = q4_dot16_e2m1_scaled(lut, bg0.x, bg0.y, sg00, xv0, xv1)
                + q4_dot16_e2m1_scaled(lut, bg0.z, bg0.w, sg01, xv2, xv3);
            au0 = q4_dot16_e2m1_scaled(lut, bu0.x, bu0.y, su00, xv0, xv1)
                + q4_dot16_e2m1_scaled(lut, bu0.z, bu0.w, su01, xv2, xv3);
            if (has1) {
                size_t e_w1 = e_w0 + w_stride_row;
                size_t e_sc1 = e_sc0 + sc_stride_row;
                uint4 bg1 = reinterpret_cast<const uint4*>(w_gate + e_w1)[lane];
                uint4 bu1 = reinterpret_cast<const uint4*>(w_up + e_w1)[lane];
                float sg10 = q4_fp8_e4m3_to_f32(w_gate_sc[e_sc1 + g0]);
                float sg11 = q4_fp8_e4m3_to_f32(w_gate_sc[e_sc1 + g0 + 1]);
                float su10 = q4_fp8_e4m3_to_f32(w_up_sc[e_sc1 + g0]);
                float su11 = q4_fp8_e4m3_to_f32(w_up_sc[e_sc1 + g0 + 1]);
                ag1 = q4_dot16_e2m1_scaled(lut, bg1.x, bg1.y, sg10, xv0, xv1)
                    + q4_dot16_e2m1_scaled(lut, bg1.z, bg1.w, sg11, xv2, xv3);
                au1 = q4_dot16_e2m1_scaled(lut, bu1.x, bu1.y, su10, xv0, xv1)
                    + q4_dot16_e2m1_scaled(lut, bu1.z, bu1.w, su11, xv2, xv3);
            }
        }
        ag0 = q4_warp_sum(ag0) * g_gs;
        au0 = q4_warp_sum(au0) * u_gs;
        if (lane == 0) act_buf[(size_t)tk * inter + row0] = __float2bfloat16(q4_silu(ag0) * au0);
        if (has1) {
            ag1 = q4_warp_sum(ag1) * g_gs;
            au1 = q4_warp_sum(au1) * u_gs;
            if (lane == 0) act_buf[(size_t)tk * inter + row1] = __float2bfloat16(q4_silu(ag1) * au1);
        }
        return;
    }

    int row = blockIdx.y * nwarps + wid;
    if (row >= inter) return;

    size_t e_w_off = ((size_t)e * inter + row) * w_stride_row;
    size_t e_sc_off = ((size_t)e * inter + row) * sc_stride_row;

    const uint8_t* wg_sc = w_gate_sc + e_sc_off;
    const uint8_t* wu_sc = w_up_sc + e_sc_off;
    float acc_g = 0.0f;
    float acc_u = 0.0f;

    if ((D & 31) == 0) {
        const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + e_w_off);
        const uint4* wu4 = reinterpret_cast<const uint4*>(w_up + e_w_off);
        int num_pairs = D >> 5;
        for (int p = lane; p < num_pairs; p += warpSize) {
            uint4 bg4 = wg4[p];
            uint4 bu4 = wu4[p];
            int g0 = p << 1;
            float sg0 = q4_fp8_e4m3_to_f32(wg_sc[g0]);
            float sg1 = q4_fp8_e4m3_to_f32(wg_sc[g0 + 1]);
            float su0 = q4_fp8_e4m3_to_f32(wu_sc[g0]);
            float su1 = q4_fp8_e4m3_to_f32(wu_sc[g0 + 1]);

            uint4 xv0 = x4_g[p * 4];
            uint4 xv1 = x4_g[p * 4 + 1];
            uint4 xv2 = x4_g[p * 4 + 2];
            uint4 xv3 = x4_g[p * 4 + 3];

            acc_g += q4_dot16_e2m1_scaled(lut, bg4.x, bg4.y, sg0, xv0, xv1);
            acc_u += q4_dot16_e2m1_scaled(lut, bu4.x, bu4.y, su0, xv0, xv1);
            acc_g += q4_dot16_e2m1_scaled(lut, bg4.z, bg4.w, sg1, xv2, xv3);
            acc_u += q4_dot16_e2m1_scaled(lut, bu4.z, bu4.w, su1, xv2, xv3);
        }
    } else {
        const uint2* wg2 = reinterpret_cast<const uint2*>(w_gate + e_w_off);
        const uint2* wu2 = reinterpret_cast<const uint2*>(w_up + e_w_off);
        int num_groups = D >> 4;
        for (int g = lane; g < num_groups; g += warpSize) {
            float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
            float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
            uint2 bg2 = wg2[g];
            uint2 bu2 = wu2[g];
            uint4 xv0 = x4_g[g * 2];
            uint4 xv1 = x4_g[g * 2 + 1];
            acc_g += q4_dot16_e2m1_scaled(lut, bg2.x, bg2.y, sg, xv0, xv1);
            acc_u += q4_dot16_e2m1_scaled(lut, bu2.x, bu2.y, su, xv0, xv1);
        }
    }
    acc_g = q4_warp_sum(acc_g) * g_gs;
    acc_u = q4_warp_sum(acc_u) * u_gs;
    if (lane == 0) {
        act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(acc_g) * acc_u);
    }
}

__global__ void qwen4_moe_nvfp4_down_kernel(
    const __hip_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __hip_bfloat16* __restrict__ out,
    int D, int inter, int K, int e_start, int e_count) {
    int t = blockIdx.x;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int d = blockIdx.y * nwarps + wid;
    if (d >= D) return;

    float lut = q4_init_e2m1_lut();
    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;

    // Fast path: zero LDS, zero __syncthreads()! Direct L1 cache reads of act_buf,
    // split K across 16-lane sub-warps, ONE warp reduction at the end!
    if ((inter & 31) == 0) {
        int num_pairs = inter >> 5;
        int inter_u4 = inter >> 3;
        int k_stride = warpSize >> 4; // 4 on wave64, 2 on wave32
        int k_lane = lane >> 4;
        int p_lane = lane & 15;
        const uint4* act4_t = reinterpret_cast<const uint4*>(act_buf + (size_t)t * K * inter);
        float acc = 0.0f;
        for (int k = k_lane; k < K; k += k_stride) {
            int tk = t * K + k;
            int e = topk_ids[tk] - e_start;
            if (e < 0 || e >= e_count) continue;
            float gs_rw = w_down_gs[e] * topk_weights[tk];
            size_t e_w_off = ((size_t)e * D + d) * w_stride_row;
            size_t e_sc_off = ((size_t)e * D + d) * sc_stride_row;
            const uint4* wd4 = reinterpret_cast<const uint4*>(w_down + e_w_off);
            const uint8_t* wd_sc = w_down_sc + e_sc_off;
            const uint4* a4 = act4_t + k * inter_u4;
            float local_acc = 0.0f;
            for (int p = p_lane; p < num_pairs; p += 16) {
                uint4 bd4 = wd4[p];
                int g0 = p << 1;
                float sd0 = q4_fp8_e4m3_to_f32(wd_sc[g0]);
                float sd1 = q4_fp8_e4m3_to_f32(wd_sc[g0 + 1]);
                uint4 av0 = a4[p * 4];
                uint4 av1 = a4[p * 4 + 1];
                uint4 av2 = a4[p * 4 + 2];
                uint4 av3 = a4[p * 4 + 3];
                local_acc += q4_dot16_e2m1_scaled(lut, bd4.x, bd4.y, sd0, av0, av1);
                local_acc += q4_dot16_e2m1_scaled(lut, bd4.z, bd4.w, sd1, av2, av3);
            }
            acc = fmaf(local_acc, gs_rw, acc);
        }
        float total = q4_warp_sum(acc);
        if (lane == 0) {
            out[(size_t)t * D + d] = __float2bfloat16(total);
        }
        return;
    }

    int num_groups = inter >> 4;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int e = topk_ids[tk] - e_start;
        if (e < 0 || e >= e_count) continue;
        float gs_rw = w_down_gs[e] * topk_weights[tk];
        const uint4* a4 = reinterpret_cast<const uint4*>(act_buf + (size_t)tk * inter);
        size_t e_w_off = ((size_t)e * D + d) * w_stride_row;
        size_t e_sc_off = ((size_t)e * D + d) * sc_stride_row;
        const uint2* wd2 = reinterpret_cast<const uint2*>(w_down + e_w_off);
        const uint8_t* wd_sc = w_down_sc + e_sc_off;

        float acc = 0.0f;
        for (int g = lane; g < num_groups; g += warpSize) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = wd2[g];
            uint4 av0 = a4[g * 2];
            uint4 av1 = a4[g * 2 + 1];
            acc += q4_dot16_e2m1_scaled(lut, bd2.x, bd2.y, sd, av0, av1);
        }
        total = fmaf(acc, gs_rw, total);
    }
    total = q4_warp_sum(total);
    if (lane == 0) {
        out[(size_t)t * D + d] = __float2bfloat16(total);
    }
}

// Keep the common V_PERM unpack and even/odd FP32 accumulators. Only
// specialize dimensions and the number of rows assigned to a wave.
namespace gfx1100_moe {
constexpr int hidden = 2048;
constexpr int intermediate = 512;
constexpr int top_k = 8;
constexpr int hc_count = 4;
} // namespace gfx1100_moe

template<bool Packed>
__global__ void qwen4_moe_shared_gate_up_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    const __hip_bfloat16* __restrict__ sh_w_gate,
    const __hip_bfloat16* __restrict__ sh_w_up,
    const __hip_bfloat16* __restrict__ sh_w_glogit,
    __hip_bfloat16* __restrict__ act_buf,
    __hip_bfloat16* __restrict__ sh_act_buf,
    __hip_bfloat16* __restrict__ sh_glogit_buf,
    int T, int D, int inter, int sh_inter, int K, int e_start, int e_count,
    const uint8_t* __restrict__ sh_w_gate_fp4, const uint8_t* __restrict__ sh_w_gate_sc, float sh_w_gate_gs,
    const uint8_t* __restrict__ sh_w_up_fp4, const uint8_t* __restrict__ sh_w_up_sc, float sh_w_up_gs) {
    if constexpr (Packed) {
        T = 1;
        D = gfx1100_moe::hidden;
        inter = sh_inter = gfx1100_moe::intermediate;
        K = gfx1100_moe::top_k;
        e_start = 0;
    }
    constexpr int rows_per_wave = Packed ? 1 : 2;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int tk = blockIdx.x;
    const int tok_idx = (tk >= T * K) ? (tk - T * K) : (tk / K);
    __shared__ uint4 s_x[512];
    const int D8 = D >> 3;
    const uint4* x4_tok = reinterpret_cast<const uint4*>(x + (size_t)tok_idx * D);
    if (D8 <= 512) {
        for (int i = threadIdx.x; i < D8; i += blockDim.x) {
            s_x[i] = x4_tok[i];
        }
        __syncthreads();
    }
    const uint4* x4_g = (D8 <= 512) ? s_x : x4_tok;

    if (tk >= T * K) {
        int t = tk - T * K;
        if (blockIdx.y == 0 && wid == 0) {
            const uint4* wg4 = reinterpret_cast<const uint4*>(sh_w_glogit);
            float gl = 0.0f;
            for (int i = lane; i < D8; i += warpSize) {
                gl += q4_dot8_u4(x4_g[i], wg4[i]);
            }
            gl = q4_warp_sum(gl);
            if (lane == 0) sh_glogit_buf[t] = __float2bfloat16(gl);
        }
        int row0 = (blockIdx.y * nwarps + wid) * rows_per_wave;
        if (row0 >= sh_inter) return;
        int row1 = row0 + 1;
        bool has1 = !Packed && (row1 < sh_inter);
        if (sh_w_gate_fp4 && sh_w_up_fp4 && (D & 31) == 0) {
            float lut = q4_init_e2m1_lut();
            size_t w_stride_row = (size_t)D >> 1;
            size_t sc_stride_row = (size_t)D >> 4;
            int num_pairs = D >> 5;
            const uint4* wg0p = reinterpret_cast<const uint4*>(sh_w_gate_fp4 + (size_t)row0 * w_stride_row);
            const uint4* wu0p = reinterpret_cast<const uint4*>(sh_w_up_fp4 + (size_t)row0 * w_stride_row);
            const uint16_t* sg0p = reinterpret_cast<const uint16_t*>(sh_w_gate_sc + (size_t)row0 * sc_stride_row);
            const uint16_t* su0p = reinterpret_cast<const uint16_t*>(sh_w_up_sc + (size_t)row0 * sc_stride_row);
            const uint4* wg1p = has1 ? reinterpret_cast<const uint4*>(sh_w_gate_fp4 + (size_t)row1 * w_stride_row) : nullptr;
            const uint4* wu1p = has1 ? reinterpret_cast<const uint4*>(sh_w_up_fp4 + (size_t)row1 * w_stride_row) : nullptr;
            const uint16_t* sg1p = has1 ? reinterpret_cast<const uint16_t*>(sh_w_gate_sc + (size_t)row1 * sc_stride_row) : nullptr;
            const uint16_t* su1p = has1 ? reinterpret_cast<const uint16_t*>(sh_w_up_sc + (size_t)row1 * sc_stride_row) : nullptr;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            for (int p = lane; p < num_pairs; p += warpSize) {
                uint4 xv0 = x4_g[p * 4];
                uint4 xv1 = x4_g[p * 4 + 1];
                uint4 xv2 = x4_g[p * 4 + 2];
                uint4 xv3 = x4_g[p * 4 + 3];
                uint4 bg0 = wg0p[p];
                uint4 bu0 = wu0p[p];
                uint16_t sg0_pk = sg0p[p];
                uint16_t su0_pk = su0p[p];
                ag0 += q4_dot16_e2m1_scaled(lut, bg0.x, bg0.y, q4_fp8_e4m3_to_f32(sg0_pk & 0xFFu), xv0, xv1)
                     + q4_dot16_e2m1_scaled(lut, bg0.z, bg0.w, q4_fp8_e4m3_to_f32(sg0_pk >> 8), xv2, xv3);
                au0 += q4_dot16_e2m1_scaled(lut, bu0.x, bu0.y, q4_fp8_e4m3_to_f32(su0_pk & 0xFFu), xv0, xv1)
                     + q4_dot16_e2m1_scaled(lut, bu0.z, bu0.w, q4_fp8_e4m3_to_f32(su0_pk >> 8), xv2, xv3);
                if (has1) {
                    uint4 bg1 = wg1p[p];
                    uint4 bu1 = wu1p[p];
                    uint16_t sg1_pk = sg1p[p];
                    uint16_t su1_pk = su1p[p];
                    ag1 += q4_dot16_e2m1_scaled(lut, bg1.x, bg1.y, q4_fp8_e4m3_to_f32(sg1_pk & 0xFFu), xv0, xv1)
                         + q4_dot16_e2m1_scaled(lut, bg1.z, bg1.w, q4_fp8_e4m3_to_f32(sg1_pk >> 8), xv2, xv3);
                    au1 += q4_dot16_e2m1_scaled(lut, bu1.x, bu1.y, q4_fp8_e4m3_to_f32(su1_pk & 0xFFu), xv0, xv1)
                         + q4_dot16_e2m1_scaled(lut, bu1.z, bu1.w, q4_fp8_e4m3_to_f32(su1_pk >> 8), xv2, xv3);
                }
            }
            ag0 = q4_warp_sum(ag0) * sh_w_gate_gs;
            au0 = q4_warp_sum(au0) * sh_w_up_gs;
            if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row0] = __float2bfloat16(q4_silu(ag0) * au0);
            if (has1) {
                ag1 = q4_warp_sum(ag1) * sh_w_gate_gs;
                au1 = q4_warp_sum(au1) * sh_w_up_gs;
                if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row1] = __float2bfloat16(q4_silu(ag1) * au1);
            }
            return;
        }
        const uint4* wg0 = reinterpret_cast<const uint4*>(sh_w_gate + (size_t)row0 * D);
        const uint4* wu0 = reinterpret_cast<const uint4*>(sh_w_up + (size_t)row0 * D);
        const uint4* wg1 = has1 ? reinterpret_cast<const uint4*>(sh_w_gate + (size_t)row1 * D) : nullptr;
        const uint4* wu1 = has1 ? reinterpret_cast<const uint4*>(sh_w_up + (size_t)row1 * D) : nullptr;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int i = lane; i < D8; i += warpSize) {
            uint4 xv = x4_g[i];
            ag0 += q4_dot8_u4(xv, wg0[i]);
            au0 += q4_dot8_u4(xv, wu0[i]);
            if (has1) {
                ag1 += q4_dot8_u4(xv, wg1[i]);
                au1 += q4_dot8_u4(xv, wu1[i]);
            }
        }
        ag0 = q4_warp_sum(ag0);
        au0 = q4_warp_sum(au0);
        if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row0] = __float2bfloat16(q4_silu(ag0) * au0);
        if (has1) {
            ag1 = q4_warp_sum(ag1);
            au1 = q4_warp_sum(au1);
            if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row1] = __float2bfloat16(q4_silu(ag1) * au1);
        }
        return;
    }

    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;
    int row0 = (blockIdx.y * nwarps + wid) * rows_per_wave;
    if (row0 >= inter) return;
    int row1 = row0 + 1;
    bool has1 = !Packed && (row1 < inter);

    float lut = q4_init_e2m1_lut();
    size_t w_stride_row = (size_t)D / 2;
    size_t sc_stride_row = (size_t)D / 16;
    float g_gs = w_gate_gs[e];
    float u_gs = w_up_gs[e];
    int num_pairs = D >> 5;
    size_t e_w0 = ((size_t)e * inter + row0) * w_stride_row;
    size_t e_sc0 = ((size_t)e * inter + row0) * sc_stride_row;
    const uint4* wg0p = reinterpret_cast<const uint4*>(w_gate + e_w0);
    const uint4* wu0p = reinterpret_cast<const uint4*>(w_up + e_w0);
    const uint16_t* sg0p = reinterpret_cast<const uint16_t*>(w_gate_sc + e_sc0);
    const uint16_t* su0p = reinterpret_cast<const uint16_t*>(w_up_sc + e_sc0);
    const uint4* wg1p = has1 ? reinterpret_cast<const uint4*>(w_gate + e_w0 + w_stride_row) : nullptr;
    const uint4* wu1p = has1 ? reinterpret_cast<const uint4*>(w_up + e_w0 + w_stride_row) : nullptr;
    const uint16_t* sg1p = has1 ? reinterpret_cast<const uint16_t*>(w_gate_sc + e_sc0 + sc_stride_row) : nullptr;
    const uint16_t* su1p = has1 ? reinterpret_cast<const uint16_t*>(w_up_sc + e_sc0 + sc_stride_row) : nullptr;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int p = lane; p < num_pairs; p += warpSize) {
        uint4 xv0 = x4_g[p * 4];
        uint4 xv1 = x4_g[p * 4 + 1];
        uint4 xv2 = x4_g[p * 4 + 2];
        uint4 xv3 = x4_g[p * 4 + 3];

        uint4 bg0 = wg0p[p];
        uint4 bu0 = wu0p[p];
        uint16_t sg0_pk = sg0p[p];
        uint16_t su0_pk = su0p[p];

        uint4 bg1 = make_uint4(0, 0, 0, 0), bu1 = bg1;
        uint16_t sg1_pk = 0, su1_pk = 0;
        if (has1) {
            bg1 = wg1p[p];
            bu1 = wu1p[p];
            sg1_pk = sg1p[p];
            su1_pk = su1p[p];
        }

        ag0 += q4_dot16_e2m1_scaled(lut, bg0.x, bg0.y, q4_fp8_e4m3_to_f32(sg0_pk & 0xFFu), xv0, xv1)
             + q4_dot16_e2m1_scaled(lut, bg0.z, bg0.w, q4_fp8_e4m3_to_f32(sg0_pk >> 8), xv2, xv3);
        au0 += q4_dot16_e2m1_scaled(lut, bu0.x, bu0.y, q4_fp8_e4m3_to_f32(su0_pk & 0xFFu), xv0, xv1)
             + q4_dot16_e2m1_scaled(lut, bu0.z, bu0.w, q4_fp8_e4m3_to_f32(su0_pk >> 8), xv2, xv3);

        if (has1) {
            ag1 += q4_dot16_e2m1_scaled(lut, bg1.x, bg1.y, q4_fp8_e4m3_to_f32(sg1_pk & 0xFFu), xv0, xv1)
                 + q4_dot16_e2m1_scaled(lut, bg1.z, bg1.w, q4_fp8_e4m3_to_f32(sg1_pk >> 8), xv2, xv3);
            au1 += q4_dot16_e2m1_scaled(lut, bu1.x, bu1.y, q4_fp8_e4m3_to_f32(su1_pk & 0xFFu), xv0, xv1)
                 + q4_dot16_e2m1_scaled(lut, bu1.z, bu1.w, q4_fp8_e4m3_to_f32(su1_pk >> 8), xv2, xv3);
        }
    }
    ag0 = q4_warp_sum(ag0) * g_gs;
    au0 = q4_warp_sum(au0) * u_gs;
    if (lane == 0) act_buf[(size_t)tk * inter + row0] = __float2bfloat16(q4_silu(ag0) * au0);
    if (has1) {
        ag1 = q4_warp_sum(ag1) * g_gs;
        au1 = q4_warp_sum(au1) * u_gs;
        if (lane == 0) act_buf[(size_t)tk * inter + row1] = __float2bfloat16(q4_silu(ag1) * au1);
    }
}

template<bool Packed>
__global__ void qwen4_moe_shared_down_hc_inject_kernel(
    const __hip_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    const __hip_bfloat16* __restrict__ sh_act_buf,
    const __hip_bfloat16* __restrict__ sh_w_down,
    const __hip_bfloat16* __restrict__ sh_glogit_buf,
    __hip_bfloat16* __restrict__ out_or_null,
    __hip_bfloat16* __restrict__ hyper_inout,
    const __hip_bfloat16* __restrict__ hc_inj_logits,
    int hc_count, int D, int inter, int sh_inter, int K, int e_start, int e_count,
    const uint8_t* __restrict__ sh_w_down_fp4, const uint8_t* __restrict__ sh_w_down_sc, float sh_w_down_gs) {
    if constexpr (Packed) {
        hc_count = gfx1100_moe::hc_count;
        D = gfx1100_moe::hidden;
        inter = sh_inter = gfx1100_moe::intermediate;
        K = gfx1100_moe::top_k;
        e_start = 0;
    }
    int t = Packed ? 0 : blockIdx.x;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int d = blockIdx.y * nwarps + wid;
    if (d >= D) return;

    float lut = q4_init_e2m1_lut();
    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;
    int num_pairs = inter >> 5;
    int inter_u4 = inter >> 3;
    int k_stride = warpSize >> 4;
    int k_lane = lane >> 4;
    int p_lane = lane & 15;
    const uint4* act4_t = reinterpret_cast<const uint4*>(act_buf + (size_t)t * K * inter);

    float acc = 0.0f;
    for (int k = k_lane; k < K; k += k_stride) {
        int tk = t * K + k;
        int e = topk_ids[tk] - e_start;
        if (e < 0 || e >= e_count) continue;
        float gs_rw = w_down_gs[e] * topk_weights[tk];
        size_t e_w_off = ((size_t)e * D + d) * w_stride_row;
        size_t e_sc_off = ((size_t)e * D + d) * sc_stride_row;
        const uint4* wd4 = reinterpret_cast<const uint4*>(w_down + e_w_off);
        const uint16_t* wd_sc = reinterpret_cast<const uint16_t*>(w_down_sc + e_sc_off);
        const uint4* a4 = act4_t + k * inter_u4;
        float local_acc = 0.0f;
        for (int p = p_lane; p < num_pairs; p += 16) {
            uint4 bd4 = wd4[p];
            uint16_t sd_pk = wd_sc[p];
            uint4 av0 = a4[p * 4];
            uint4 av1 = a4[p * 4 + 1];
            uint4 av2 = a4[p * 4 + 2];
            uint4 av3 = a4[p * 4 + 3];
            local_acc += q4_dot16_e2m1_scaled(lut, bd4.x, bd4.y, q4_fp8_e4m3_to_f32(sd_pk & 0xFFu), av0, av1);
            local_acc += q4_dot16_e2m1_scaled(lut, bd4.z, bd4.w, q4_fp8_e4m3_to_f32(sd_pk >> 8), av2, av3);
        }
        acc = fmaf(local_acc, gs_rw, acc);
    }

    float sh_acc = 0.0f;
    if (sh_w_down_fp4 && sh_w_down_sc && (sh_inter & 31) == 0) {
        int sh_pairs = sh_inter >> 5;
        const uint4* sh_a4 = reinterpret_cast<const uint4*>(sh_act_buf + (size_t)t * sh_inter);
        const uint4* sh_wd4 = reinterpret_cast<const uint4*>(sh_w_down_fp4 + (size_t)d * (sh_inter >> 1));
        const uint16_t* sh_sc2 = reinterpret_cast<const uint16_t*>(sh_w_down_sc + (size_t)d * (sh_inter >> 4));
        for (int p = lane; p < sh_pairs; p += warpSize) {
            uint4 bd4 = sh_wd4[p];
            uint16_t sd_pk = sh_sc2[p];
            sh_acc += q4_dot16_e2m1_scaled(lut, bd4.x, bd4.y, q4_fp8_e4m3_to_f32(sd_pk & 0xFFu), sh_a4[p * 4], sh_a4[p * 4 + 1]);
            sh_acc += q4_dot16_e2m1_scaled(lut, bd4.z, bd4.w, q4_fp8_e4m3_to_f32(sd_pk >> 8), sh_a4[p * 4 + 2], sh_a4[p * 4 + 3]);
        }
        sh_acc *= sh_w_down_gs;
    } else {
        int sh8 = sh_inter >> 3;
        const uint4* sh_a4 = reinterpret_cast<const uint4*>(sh_act_buf + (size_t)t * sh_inter);
        const uint4* sh_w4 = reinterpret_cast<const uint4*>(sh_w_down + (size_t)d * sh_inter);
        for (int i = lane; i < sh8; i += warpSize) {
            sh_acc += q4_dot8_u4(sh_a4[i], sh_w4[i]);
        }
    }
    float moe_tot = q4_warp_sum(acc);
    float sh_tot = q4_warp_sum(sh_acc);

    if (lane == 0) {
        float g = q4_sigmoid(__bfloat162float(sh_glogit_buf[t]));
        float sub_val = __bfloat162float(__float2bfloat16(moe_tot + g * sh_tot));
        if (out_or_null) {
            out_or_null[(size_t)t * D + d] = __float2bfloat16(sub_val);
        }
        if (hyper_inout && hc_inj_logits && hc_count > 0) {
            for (int s = 0; s < hc_count; ++s) {
                float w_inj = 2.0f * q4_sigmoid(__bfloat162float(hc_inj_logits[(size_t)t * hc_count + s]) * 0.25f);
                size_t idx = (size_t)(t * hc_count + s) * D + d;
                float h = __bfloat162float(hyper_inout[idx]);
                hyper_inout[idx] = __float2bfloat16(fmaf(w_inj, sub_val, h));
            }
        }
    }
}

void launch_qwen4_moe_shared_nvfp4(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    const __hip_bfloat16* sh_w_gate, const __hip_bfloat16* sh_w_up,
    const __hip_bfloat16* sh_w_down, const __hip_bfloat16* sh_w_glogit,
    __hip_bfloat16* act_buf, __hip_bfloat16* sh_act_buf, __hip_bfloat16* sh_glogit_buf,
    __hip_bfloat16* out_or_null,
    __hip_bfloat16* hyper_inout, const __hip_bfloat16* hc_inj_logits, int hc_count,
    int T, int D, int inter, int sh_inter, int K, hipStream_t stream,
    int e_start, int e_count,
    const uint8_t* sh_w_gate_fp4, const uint8_t* sh_w_gate_sc, float sh_w_gate_gs,
    const uint8_t* sh_w_up_fp4, const uint8_t* sh_w_up_sc, float sh_w_up_gs,
    const uint8_t* sh_w_down_fp4, const uint8_t* sh_w_down_sc, float sh_w_down_gs) {
    if (T <= 0) return;
    int ws = q4_host_warp_size();
    int nwarps = 256 / ws;
    const auto launch = [&]<bool Packed>() {
        int rows_per_blk = nwarps * (Packed ? 1 : 2);
        int max_inter = (inter > sh_inter) ? inter : sh_inter;
        hipLaunchKernelGGL((qwen4_moe_shared_gate_up_kernel<Packed>),
                           dim3(T * (K + 1), (max_inter + rows_per_blk - 1) / rows_per_blk), dim3(256), 0, stream,
                           x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                           sh_w_gate, sh_w_up, sh_w_glogit, act_buf, sh_act_buf, sh_glogit_buf,
                           T, D, inter, sh_inter, K, e_start, e_count,
                           sh_w_gate_fp4, sh_w_gate_sc, sh_w_gate_gs,
                           sh_w_up_fp4, sh_w_up_sc, sh_w_up_gs);
        hipLaunchKernelGGL((qwen4_moe_shared_down_hc_inject_kernel<Packed>),
                           dim3(T, (D + nwarps - 1) / nwarps), dim3(256), 0, stream,
                           act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs,
                           sh_act_buf, sh_w_down, sh_glogit_buf, out_or_null,
                           hyper_inout, hc_inj_logits, hc_count, D, inter, sh_inter, K, e_start, e_count,
                           sh_w_down_fp4, sh_w_down_sc, sh_w_down_gs);
    };
    if (T == 1 && D == gfx1100_moe::hidden && inter == gfx1100_moe::intermediate &&
        sh_inter == inter && K == gfx1100_moe::top_k && hc_count == gfx1100_moe::hc_count &&
        !sh_w_gate_fp4 && !sh_w_up_fp4 && !sh_w_down_fp4 && e_start == 0 && q4_host_is_gfx1100()) {
        const char* setting = std::getenv("WARPGRID_Q4_MOE_DECODE_PACKED");
        if (!setting || std::atoi(setting) != 0) return launch.template operator()<true>();
    }
    launch.template operator()<false>();
}

void launch_qwen4_moe_nvfp4(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    __hip_bfloat16* act_buf, __hip_bfloat16* out,
    int T, int D, int inter, int K, hipStream_t stream,
    int e_start, int e_count) {
    if (T <= 0) return;
    int ws = q4_host_warp_size();
    int nwarps = 256 / ws;
    int rows_per_blk = ((D & 31) == 0 && (D >> 5) <= ws) ? (nwarps * 2) : nwarps;
    hipLaunchKernelGGL(qwen4_moe_nvfp4_gate_up_kernel, dim3(T * K, (inter + rows_per_blk - 1) / rows_per_blk), dim3(256), 0, stream,
                       x, topk_ids, w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                       act_buf, D, inter, K, e_start, e_count);
    hipLaunchKernelGGL(qwen4_moe_nvfp4_down_kernel, dim3(T, (D + nwarps - 1) / nwarps), dim3(256), 0, stream,
                       act_buf, topk_ids, topk_weights, w_down, w_down_sc, w_down_gs,
                       out, D, inter, K, e_start, e_count);
}

// ---------------------------------------------------------------------------
// 7b. Grouped Register-Tiled NVFP4 MoE for Prefill (portable across CDNA & RDNA)
// ---------------------------------------------------------------------------
__global__ void qwen4_moe_count_experts_kernel(
    const int32_t* __restrict__ topk_ids, int TK, int e_start, int e_count, int32_t* __restrict__ counts) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < TK) {
        int el = topk_ids[i] - e_start;
        if (el >= 0 && el < e_count) atomicAdd(&counts[el], 1);
    }
}

__global__ void qwen4_moe_prefix_sum_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets, int32_t* __restrict__ cursors, int E) {
    if (threadIdx.x != 0) return;
    int sum = 0;
    for (int e = 0; e < E; ++e) {
        offsets[e] = sum;
        cursors[e] = sum;
        sum += counts[e];
    }
    offsets[E] = sum;
}

__global__ void qwen4_moe_scatter_route_kernel(
    const int32_t* __restrict__ topk_ids, int TK, int e_start, int e_count,
    int32_t* __restrict__ cursors, int32_t* __restrict__ sorted_tk, int32_t* __restrict__ tk_to_sorted) {
    int tk = blockIdx.x * blockDim.x + threadIdx.x;
    if (tk < TK) {
        int el = topk_ids[tk] - e_start;
        if (el >= 0 && el < e_count) {
            int pos = atomicAdd(&cursors[el], 1);
            sorted_tk[pos] = tk;
            tk_to_sorted[tk] = pos;
        } else {
            tk_to_sorted[tk] = -1;
        }
    }
}

__global__ void qwen4_moe_gather_x_kernel(
    const __hip_bfloat16* __restrict__ x, const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ offsets, int e_count,
    __hip_bfloat16* __restrict__ x_sorted, int D, int K) {
    int s = blockIdx.x;
    if (s >= offsets[e_count]) return;
    int t = sorted_tk[s] / K;
    int D8 = D / 8;
    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)t * D);
    uint4* dst = reinterpret_cast<uint4*>(x_sorted + (size_t)s * D);
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        dst[i] = src[i];
    }
}

__global__ void qwen4_moe_nvfp4_gate_up_grouped_kernel(
    const __hip_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __hip_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
    int e = blockIdx.x;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    float lut = q4_init_e2m1_lut();
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int row = blockIdx.y * nwarps + wid;
    if (row >= inter) return;

    size_t w_stride_row = (size_t)D / 2;
    size_t sc_stride_row = (size_t)D / 16;
    size_t e_w_off = ((size_t)e * inter + row) * w_stride_row;
    size_t e_sc_off = ((size_t)e * inter + row) * sc_stride_row;
    const uint8_t* wg_sc = w_gate_sc + e_sc_off;
    const uint8_t* wu_sc = w_up_sc + e_sc_off;
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];

    // Weight-stationary 1-pass path when entire row fits in 1 uint4/lane (D <= 32*warpSize, e.g. D=2048 on wave64)
    // Keep packed uint4 weights + 4 FP32 scales in registers (only 12 VGPRs -> ZERO register spills!)
    if ((D & 31) == 0 && (D >> 5) <= warpSize) {
        int num_pairs = D >> 5;
        uint4 bg4 = make_uint4(0, 0, 0, 0);
        uint4 bu4 = make_uint4(0, 0, 0, 0);
        float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
        if (lane < num_pairs) {
            const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + e_w_off);
            const uint4* wu4 = reinterpret_cast<const uint4*>(w_up + e_w_off);
            bg4 = wg4[lane];
            bu4 = wu4[lane];
            int g0 = lane << 1;
            sg0 = q4_fp8_e4m3_to_f32(wg_sc[g0]);
            sg1 = q4_fp8_e4m3_to_f32(wg_sc[g0 + 1]);
            su0 = q4_fp8_e4m3_to_f32(wu_sc[g0]);
            su1 = q4_fp8_e4m3_to_f32(wu_sc[g0 + 1]);
        }
        for (int m = 0; m < cnt; ++m) {
            float ag = 0.0f, au = 0.0f;
            if (lane < num_pairs) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x_sorted + (size_t)(start + m) * D);
                uint4 xv0 = x4[lane * 4];
                uint4 xv1 = x4[lane * 4 + 1];
                uint4 xv2 = x4[lane * 4 + 2];
                uint4 xv3 = x4[lane * 4 + 3];
                ag = fmaf(q4_dot16_e2m1_shfl(lut, bg4.x, bg4.y, xv0, xv1), sg0,
                          q4_dot16_e2m1_shfl(lut, bg4.z, bg4.w, xv2, xv3) * sg1);
                au = fmaf(q4_dot16_e2m1_shfl(lut, bu4.x, bu4.y, xv0, xv1), su0,
                          q4_dot16_e2m1_shfl(lut, bu4.z, bu4.w, xv2, xv3) * su1);
            }
            ag = q4_warp_sum(ag) * gs_g;
            au = q4_warp_sum(au) * gs_u;
            if (lane == 0) {
                act_sorted[(size_t)(start + m) * inter + row] = __float2bfloat16(q4_silu(ag) * au);
            }
        }
        return;
    }

    const uint2* wg2 = reinterpret_cast<const uint2*>(w_gate + e_w_off);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w_up + e_w_off);
    int num_groups = D / 16;
    // M-tile 64: amortize the per-group weight load/dequant over more tokens
    // (radiance/carnelian pattern). Measured +7% prefill at 3072 tok.
    constexpr int kMTile = 64;
    for (int m0 = 0; m0 < cnt; m0 += kMTile) {
        int m_valid = q4_min(kMTile, cnt - m0);
        float acc_g[kMTile] = {};
        float acc_u[kMTile] = {};
        for (int g = lane; g < num_groups; g += warpSize) {
            float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
            float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
            uint2 bg2 = wg2[g];
            uint2 bu2 = wu2[g];
            float gw[16], uw[16];
            q4_dequant16_e2m1_shfl(lut, bg2.x, bg2.y, sg, gw);
            q4_dequant16_e2m1_shfl(lut, bu2.x, bu2.y, su, uw);
            // Token-level pipeline: next token's x chunk preloaded before the
            // current token's FMAs (x_sorted is L2-hot; the preload hides the
            // L2 latency behind the FMA chain).
            const uint4* x4_0 = reinterpret_cast<const uint4*>(x_sorted + (size_t)(start + m0) * D);
            uint4 xv0 = x4_0[g * 2];
            uint4 xv1 = x4_0[g * 2 + 1];
            for (int m = 0; m < m_valid; ++m) {
                uint4 xn0 = {0, 0, 0, 0}, xn1 = {0, 0, 0, 0};
                if (m + 1 < m_valid) {
                    const uint4* x4n = reinterpret_cast<const uint4*>(x_sorted + (size_t)(start + m0 + m + 1) * D);
                    xn0 = x4n[g * 2];
                    xn1 = x4n[g * 2 + 1];
                }
                acc_g[m] += q4_dot16_f32_bf16x16(gw, xv0, xv1);
                acc_u[m] += q4_dot16_f32_bf16x16(uw, xv0, xv1);
                xv0 = xn0; xv1 = xn1;
            }
        }
        for (int m = 0; m < m_valid; ++m) {
            float ag = q4_warp_sum(acc_g[m]) * gs_g;
            float au = q4_warp_sum(acc_u[m]) * gs_u;
            if (lane == 0) {
                act_sorted[(size_t)(start + m0 + m) * inter + row] = __float2bfloat16(q4_silu(ag) * au);
            }
        }
    }
}

__global__ void qwen4_moe_nvfp4_down_grouped_kernel(
    const __hip_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __hip_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
    int e = blockIdx.x;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    if (cnt <= 0) return;

    float lut = q4_init_e2m1_lut();
    // 16 lanes per row -> 16 rows per 256-thread block
    int sub_wid = threadIdx.x >> 4;
    int sub_lane = threadIdx.x & 15;
    int d = blockIdx.y * 16 + sub_wid;
    if (d >= D) return;

    size_t w_stride_row = (size_t)inter / 2;
    size_t sc_stride_row = (size_t)inter / 16;
    size_t e_w_off = ((size_t)e * D + d) * w_stride_row;
    size_t e_sc_off = ((size_t)e * D + d) * sc_stride_row;
    const uint8_t* wd_sc = w_down_sc + e_sc_off;
    float gs_d = w_down_gs[e];

    // Weight-stationary 1-pass path when inter <= 512 (inter/32 <= 16)
    if ((inter & 31) == 0 && (inter >> 5) <= 16) {
        int num_pairs = inter >> 5;
        float dw[32];
        if (sub_lane < num_pairs) {
            const uint4* wd4 = reinterpret_cast<const uint4*>(w_down + e_w_off);
            uint4 bd4 = wd4[sub_lane];
            int g0 = sub_lane << 1;
            float sd0 = q4_fp8_e4m3_to_f32(wd_sc[g0]);
            float sd1 = q4_fp8_e4m3_to_f32(wd_sc[g0 + 1]);
            q4_dequant16_e2m1_shfl(lut, bd4.x, bd4.y, sd0, dw);
            q4_dequant16_e2m1_shfl(lut, bd4.z, bd4.w, sd1, dw + 16);
        } else {
            #pragma unroll
            for (int i = 0; i < 32; ++i) dw[i] = 0.0f;
        }
        for (int m = 0; m < cnt; ++m) {
            float acc = 0.0f;
            if (sub_lane < num_pairs) {
                const uint4* a4 = reinterpret_cast<const uint4*>(act_sorted + (size_t)(start + m) * inter);
                uint4 av0 = a4[sub_lane * 4];
                uint4 av1 = a4[sub_lane * 4 + 1];
                uint4 av2 = a4[sub_lane * 4 + 2];
                uint4 av3 = a4[sub_lane * 4 + 3];
                acc = q4_dot16_f32_bf16x16(dw, av0, av1) + q4_dot16_f32_bf16x16(dw + 16, av2, av3);
            }
            float val = q4_subwarp16_sum(acc) * gs_d;
            if (sub_lane == 0) {
                down_sorted[(size_t)(start + m) * D + d] = __float2bfloat16(val);
            }
        }
        return;
    }

    const uint2* wd2 = reinterpret_cast<const uint2*>(w_down + e_w_off);
    int num_groups = inter / 16;
    constexpr int kMTile = 64;  // see gate_up
    for (int m0 = 0; m0 < cnt; m0 += kMTile) {
        int m_valid = q4_min(kMTile, cnt - m0);
        float acc[kMTile] = {};
        for (int g = sub_lane; g < num_groups; g += 16) {
            float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
            uint2 bd2 = wd2[g];
            float dw[16];
            q4_dequant16_e2m1_shfl(lut, bd2.x, bd2.y, sd, dw);
            for (int m = 0; m < m_valid; ++m) {
                const uint4* a4 = reinterpret_cast<const uint4*>(act_sorted + (size_t)(start + m0 + m) * inter);
                uint4 av0 = a4[g * 2];
                uint4 av1 = a4[g * 2 + 1];
                acc[m] += q4_dot16_f32_bf16x16(dw, av0, av1);
            }
        }
        for (int m = 0; m < m_valid; ++m) {
            float val = q4_subwarp16_sum(acc[m]) * gs_d;
            if (sub_lane == 0) {
                down_sorted[(size_t)(start + m0 + m) * D + d] = __float2bfloat16(val);
            }
        }
    }
}

// CDNA MFMA 16x16x16 BF16 grouped NVFP4 MoE kernels with coalesced K=64 LDS staging!
// Each wave64 computes 16 output rows x 16 tokens per m-tile; 4 waves/block = 64 output rows/block.
// Coalesced loads: 4 lanes/row load 4 consecutive groups (32 bytes = 64 FP4 weights) into LDS,
// then execute 4 back-to-back MFMA16 instructions with zero global weight re-reads!
__global__ void qwen4_moe_nvfp4_gate_up_grouped_mfma16_kernel(
    const __hip_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __hip_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
#if defined(__gfx942__) || defined(__gfx950__) || defined(__gfx90a__)
    int e = blockIdx.x;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    int m0_start = (int)blockIdx.z * 16;
    if (m0_start >= cnt) return;

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int r = lane & 15;
    int k_grp = lane >> 4; // 0..3 -> 4 elements per lane

    // LDS staging for 4 waves x 16 rows x 64 BF16 (8 KB for gate + 8 KB for up + 2 KB for X = 18 KB)
    __shared__ short s_wg[4][16][64];
    __shared__ short s_wu[4][16][64];
    __shared__ short s_x[16][64];

    int row_base = blockIdx.y * 64 + wid * 16;
    int row = row_base + r;
    bool row_valid = (row < inter);

    // Coalesced weight load indexing: 16 rows x 4 groups (uint2 = 8 bytes = 16 FP4 weights per lane)
    int lr = lane >> 2;  // 0..15 row within wave's 16-row tile
    int lg = lane & 3;   // 0..3 group within 4-group (64-element) K-tile
    int lrow = row_base + lr;
    bool lrow_valid = (lrow < inter);

    size_t w_stride_row = (size_t)D >> 1;
    size_t sc_stride_row = (size_t)D >> 4;
    size_t l_w_off = ((size_t)e * inter + (lrow_valid ? lrow : 0)) * w_stride_row;
    size_t l_sc_off = ((size_t)e * inter + (lrow_valid ? lrow : 0)) * sc_stride_row;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w_gate + l_w_off);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w_up + l_w_off);
    const uint8_t* wg_sc = w_gate_sc + l_sc_off;
    const uint8_t* wu_sc = w_up_sc + l_sc_off;
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];
    int num_groups = D >> 4;

    // Coalesced X load indexing across all 256 threads: 16 tokens x 64 BF16 = 128 uint4s (128 threads load)
    int x_tok_id = threadIdx.x >> 3;    // 0..31 (use 0..15)
    int x_u4_id  = threadIdx.x & 7;     // 0..7 (8 uint4s = 64 BF16s per token)

    int m0_step = (int)gridDim.z * 16;
    for (int m0 = m0_start; m0 < cnt; m0 += m0_step) {
        q4_f32x4_t acc_g = {0.0f, 0.0f, 0.0f, 0.0f};
        q4_f32x4_t acc_u = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int g0 = 0; g0 < num_groups; g0 += 4) {
            // 1. Coalesced load of X tile [16, 64] into s_x
            if (x_tok_id < 16) {
                int m_tok = m0 + x_tok_id;
                if (m_tok < cnt && (g0 * 16 + x_u4_id * 8) < D) {
                    uint4 xv = *reinterpret_cast<const uint4*>(
                        x_sorted + (size_t)(start + m_tok) * D + g0 * 16 + x_u4_id * 8);
                    *reinterpret_cast<uint4*>(&s_x[x_tok_id][x_u4_id * 8]) = xv;
                } else {
                    *reinterpret_cast<uint4*>(&s_x[x_tok_id][x_u4_id * 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            // 2. Coalesced load & dequant of W_gate and W_up tile [16, 64] per wave into s_wg / s_wu
            int g = g0 + lg;
            if (lrow_valid && g < num_groups) {
                uint2 bg2 = wg2[g];
                uint2 bu2 = wu2[g];
                float sg = q4_fp8_e4m3_to_f32(wg_sc[g]);
                float su = q4_fp8_e4m3_to_f32(wu_sc[g]);
                short* dg = &s_wg[wid][lr][lg * 16];
                short* du = &s_wu[wid][lr][lg * 16];
                uint32_t gw0 = bg2.x, gw1 = bg2.y;
                uint32_t uw0 = bu2.x, uw1 = bu2.y;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dg[i]     = q4_f32_to_bf16_bits(q4_e2m1_to_f32(gw0 >> (i * 4)) * sg);
                    dg[8 + i] = q4_f32_to_bf16_bits(q4_e2m1_to_f32(gw1 >> (i * 4)) * sg);
                    du[i]     = q4_f32_to_bf16_bits(q4_e2m1_to_f32(uw0 >> (i * 4)) * su);
                    du[8 + i] = q4_f32_to_bf16_bits(q4_e2m1_to_f32(uw1 >> (i * 4)) * su);
                }
            } else {
                *reinterpret_cast<uint4*>(&s_wg[wid][lr][lg * 16])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_wg[wid][lr][lg * 16 + 8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_wu[wid][lr][lg * 16])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_wu[wid][lr][lg * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            // 3. 4 back-to-back 16x16x16 MFMAs from LDS!
            #pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
                int k_off = gg * 16 + k_grp * 4;
                q4_bf16x4_t a_x = *reinterpret_cast<const q4_bf16x4_t*>(&s_x[r][k_off]);
                q4_bf16x4_t b_g = *reinterpret_cast<const q4_bf16x4_t*>(&s_wg[wid][r][k_off]);
                q4_bf16x4_t b_u = *reinterpret_cast<const q4_bf16x4_t*>(&s_wu[wid][r][k_off]);
                acc_g = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_g, acc_g, 0, 0, 0);
                acc_u = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_u, acc_u, 0, 0, 0);
            }
            __syncthreads();
        }

        if (row_valid) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int m_out = m0 + k_grp * 4 + i;
                if (m_out < cnt) {
                    float ag = acc_g[i] * gs_g;
                    float au = acc_u[i] * gs_u;
                    act_sorted[(size_t)(start + m_out) * inter + row] = __float2bfloat16(q4_silu(ag) * au);
                }
            }
        }
    }
#endif
}

__global__ void qwen4_moe_nvfp4_down_grouped_mfma16_kernel(
    const __hip_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __hip_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
#if defined(__gfx942__) || defined(__gfx950__) || defined(__gfx90a__)
    int e = blockIdx.x;
    int start = offsets[e];
    int cnt = offsets[e + 1] - start;
    int m0_start = (int)blockIdx.z * 16;
    if (m0_start >= cnt) return;

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int r = lane & 15;
    int k_grp = lane >> 4;

    __shared__ short s_wd[4][16][64]; // 8 KB
    __shared__ short s_a[16][64];     // 2 KB

    int d_base = blockIdx.y * 64 + wid * 16;
    int d = d_base + r;
    bool d_valid = (d < D);

    int lr = lane >> 2;
    int lg = lane & 3;
    int ld = d_base + lr;
    bool ld_valid = (ld < D);

    size_t w_stride_row = (size_t)inter >> 1;
    size_t sc_stride_row = (size_t)inter >> 4;
    size_t l_w_off = ((size_t)e * D + (ld_valid ? ld : 0)) * w_stride_row;
    size_t l_sc_off = ((size_t)e * D + (ld_valid ? ld : 0)) * sc_stride_row;
    const uint2* wd2 = reinterpret_cast<const uint2*>(w_down + l_w_off);
    const uint8_t* wd_sc = w_down_sc + l_sc_off;
    float gs_d = w_down_gs[e];
    int num_groups = inter >> 4;

    int a_tok_id = threadIdx.x >> 3;
    int a_u4_id  = threadIdx.x & 7;

    int m0_step = (int)gridDim.z * 16;
    for (int m0 = m0_start; m0 < cnt; m0 += m0_step) {
        q4_f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int g0 = 0; g0 < num_groups; g0 += 4) {
            if (a_tok_id < 16) {
                int m_tok = m0 + a_tok_id;
                if (m_tok < cnt && (g0 * 16 + a_u4_id * 8) < inter) {
                    uint4 av = *reinterpret_cast<const uint4*>(
                        act_sorted + (size_t)(start + m_tok) * inter + g0 * 16 + a_u4_id * 8);
                    *reinterpret_cast<uint4*>(&s_a[a_tok_id][a_u4_id * 8]) = av;
                } else {
                    *reinterpret_cast<uint4*>(&s_a[a_tok_id][a_u4_id * 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            int g = g0 + lg;
            if (ld_valid && g < num_groups) {
                uint2 bd2 = wd2[g];
                float sd = q4_fp8_e4m3_to_f32(wd_sc[g]);
                short* dd = &s_wd[wid][lr][lg * 16];
                uint32_t dw0 = bd2.x, dw1 = bd2.y;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    dd[i]     = q4_f32_to_bf16_bits(q4_e2m1_to_f32(dw0 >> (i * 4)) * sd);
                    dd[8 + i] = q4_f32_to_bf16_bits(q4_e2m1_to_f32(dw1 >> (i * 4)) * sd);
                }
            } else {
                *reinterpret_cast<uint4*>(&s_wd[wid][lr][lg * 16])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_wd[wid][lr][lg * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();

            #pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
                int k_off = gg * 16 + k_grp * 4;
                q4_bf16x4_t a_x = *reinterpret_cast<const q4_bf16x4_t*>(&s_a[r][k_off]);
                q4_bf16x4_t b_d = *reinterpret_cast<const q4_bf16x4_t*>(&s_wd[wid][r][k_off]);
                acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(a_x, b_d, acc, 0, 0, 0);
            }
            __syncthreads();
        }

        if (d_valid) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int m_out = m0 + k_grp * 4 + i;
                if (m_out < cnt) {
                    down_sorted[(size_t)(start + m_out) * D + d] = __float2bfloat16(acc[i] * gs_d);
                }
            }
        }
    }
#endif
}

__global__ void qwen4_moe_scatter_add_kernel(
    const __hip_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ tk_to_sorted,
    const float* __restrict__ topk_weights,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int K) {
    int t = blockIdx.x;
    int d = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int pos = tk_to_sorted[tk];
        if (pos < 0) continue;
        sum += __bfloat162float(down_sorted[(size_t)pos * D + d]) * topk_weights[tk];
    }
    out[(size_t)t * D + d] = __float2bfloat16(sum);
}

// Compact active-tile builder for BM=64 grouped MoE prefill (zero wasted empty blocks)
__global__ void qwen4_moe_build_tiles_kernel(
    const int32_t* __restrict__ offsets,
    int e_count, int BM,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_off,
    int32_t* __restrict__ tile_m_len) {
    if (threadIdx.x != 0) return;
    int nt = 0;
    for (int e = 0; e < e_count; ++e) {
        int s = offsets[e];
        int cnt = offsets[e + 1] - s;
        for (int m = 0; m < cnt; m += BM) {
            tile_expert[nt] = e;
            tile_m_off[nt]  = s + m;
            tile_m_len[nt]  = (m + BM <= cnt) ? BM : (cnt - m);
            ++nt;
        }
    }
    *d_num_tiles = nt;
}

// CDNA 4 (gfx950) BM=64, BN=64, BK=32 BF16 MFMA (16x16x32) grouped NVFP4 gate+up+SiLU kernel
// Grid: ((inter + 63)/64, max_tiles), Block: 256 (4 wave64: 2x2 over 64x64)
__global__ void qwen4_moe_nvfp4_gate_up_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_gate_sc, const float* __restrict__ w_gate_gs,
    const uint8_t* __restrict__ w_up,   const uint8_t* __restrict__ w_up_sc,   const float* __restrict__ w_up_gs,
    __hip_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int e     = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid  = threadIdx.x;
    int wid  = tid >> 6;        // 0..3
    int w_m  = wid >> 1;        // 0..1 (32 M-rows per wave)
    int w_n  = wid & 1;         // 0..1 (32 N-rows per wave)
    int lane = tid & 63;
    int r    = lane & 15;       // 0..15
    int kgrp = lane >> 4;       // 0..3 (8 BF16 per lane -> 32 K total)

    __shared__ short s_X[64][32];
    __shared__ short s_Wg[64][32];
    __shared__ short s_Wu[64][32];

    int n_base = blockIdx.x * 64;
    size_t w_row_bytes = (size_t)D >> 1;
    size_t sc_row_elems = (size_t)D >> 4;
    const uint8_t* wg_e    = w_gate    + (size_t)e * inter * w_row_bytes;
    const uint8_t* wg_sc_e = w_gate_sc + (size_t)e * inter * sc_row_elems;
    const uint8_t* wu_e    = w_up      + (size_t)e * inter * w_row_bytes;
    const uint8_t* wu_sc_e = w_up_sc   + (size_t)e * inter * sc_row_elems;
    float gs_g = w_gate_gs[e];
    float gs_u = w_up_gs[e];

    int xm = tid >> 2;          // 0..63
    int xq = tid & 3;           // 0..3 (x8 BF16)
    bool is_up = (tid >= 128);
    int wtid = tid & 127;
    int lr = wtid >> 1;         // 0..63 row in BN=64
    int lg = wtid & 1;          // 0..1 group in BK=32
    int lrow = n_base + lr;
    bool lrow_valid = (lrow < inter);

    const uint2*   w2_ptr  = reinterpret_cast<const uint2*>((is_up ? wu_e : wg_e) + (size_t)(lrow_valid ? lrow : 0) * w_row_bytes);
    const uint8_t* wsc_ptr = (is_up ? wu_sc_e : wg_sc_e) + (size_t)(lrow_valid ? lrow : 0) * sc_row_elems;

    q4_f32x4_t acc_g[2][2], acc_u[2][2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc_g[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
            acc_u[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    int num_k32 = D >> 5;
    for (int k32 = 0; k32 < num_k32; ++k32) {
        int k0 = k32 << 5;
        if (xm < m_len) {
            *reinterpret_cast<uint4*>(&s_X[xm][xq * 8]) =
                *reinterpret_cast<const uint4*>(x_sorted + (size_t)(m_off + xm) * D + k0 + xq * 8);
        } else {
            *reinterpret_cast<uint4*>(&s_X[xm][xq * 8]) = make_uint4(0, 0, 0, 0);
        }

        int g = (k32 << 1) + lg;
        short* s_dst = is_up ? &s_Wu[lr][lg * 16] : &s_Wg[lr][lg * 16];
        if (lrow_valid) {
            uint2 b2 = w2_ptr[g];
            float sc = q4_fp8_e4m3_to_f32(wsc_ptr[g]);
            *reinterpret_cast<uint4*>(s_dst)     = q4_nvfp4_8_to_bf16x8_u4(b2.x, sc);
            *reinterpret_cast<uint4*>(s_dst + 8) = q4_nvfp4_8_to_bf16x8_u4(b2.y, sc);
        } else {
            *reinterpret_cast<uint4*>(s_dst)     = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(s_dst + 8) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int k_off = kgrp * 8;
        q4_bf16x8_t wg_reg[2], wu_reg[2];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int n_idx = (w_n * 2 + nt) * 16 + r;
            wg_reg[nt] = *reinterpret_cast<const q4_bf16x8_t*>(&s_Wg[n_idx][k_off]);
            wu_reg[nt] = *reinterpret_cast<const q4_bf16x8_t*>(&s_Wu[n_idx][k_off]);
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int m_idx = (w_m * 2 + mt) * 16 + r;
            q4_bf16x8_t x_reg = *reinterpret_cast<const q4_bf16x8_t*>(&s_X[m_idx][k_off]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc_g[mt][nt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, wg_reg[nt], acc_g[mt][nt], 0, 0, 0);
                acc_u[mt][nt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, wu_reg[nt], acc_u[mt][nt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_base = (w_m * 2 + mt) * 16 + kgrp * 4;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            int n_out = n_base + (w_n * 2 + nt) * 16 + r;
            if (n_out < inter) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int m_loc = m_base + i;
                    if (m_loc < m_len) {
                        float ag = acc_g[mt][nt][i] * gs_g;
                        float au = acc_u[mt][nt][i] * gs_u;
                        act_sorted[(size_t)(m_off + m_loc) * inter + n_out] = __float2bfloat16(q4_silu(ag) * au);
                    }
                }
            }
        }
    }
#endif
}

// CDNA 4 (gfx950) BM=64, BN=128, BK=32 BF16 MFMA (16x16x32) grouped NVFP4 down kernel
// Grid: ((D + 127)/128, max_tiles), Block: 256 (4 wave64: 2x2 over 64x128)
__global__ void qwen4_moe_nvfp4_down_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const uint8_t* __restrict__ w_down, const uint8_t* __restrict__ w_down_sc, const float* __restrict__ w_down_gs,
    __hip_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int e     = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid  = threadIdx.x;
    int wid  = tid >> 6;        // 0..3
    int w_m  = wid >> 1;        // 0..1 (32 M-rows per wave)
    int w_n  = wid & 1;         // 0..1 (64 N-rows per wave)
    int lane = tid & 63;
    int r    = lane & 15;       // 0..15
    int kgrp = lane >> 4;       // 0..3

    __shared__ short s_A[64][32];
    __shared__ short s_Wd[128][32];

    int n_base = blockIdx.x * 128;
    size_t w_row_bytes = (size_t)inter >> 1;
    size_t sc_row_elems = (size_t)inter >> 4;
    const uint8_t* wd_e    = w_down    + (size_t)e * D * w_row_bytes;
    const uint8_t* wd_sc_e = w_down_sc + (size_t)e * D * sc_row_elems;
    float gs_d = w_down_gs[e];

    int am = tid >> 2;          // 0..63
    int aq = tid & 3;           // 0..3
    int lr = tid >> 1;          // 0..127 row in BN=128
    int lg = tid & 1;           // 0..1 group in BK=32
    int lrow = n_base + lr;
    bool lrow_valid = (lrow < D);

    const uint2*   wd2_ptr  = reinterpret_cast<const uint2*>(wd_e + (size_t)(lrow_valid ? lrow : 0) * w_row_bytes);
    const uint8_t* wdsc_ptr = wd_sc_e + (size_t)(lrow_valid ? lrow : 0) * sc_row_elems;

    q4_f32x4_t acc[2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt] = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    }

    int num_k32 = inter >> 5;
    for (int k32 = 0; k32 < num_k32; ++k32) {
        int k0 = k32 << 5;
        if (am < m_len) {
            *reinterpret_cast<uint4*>(&s_A[am][aq * 8]) =
                *reinterpret_cast<const uint4*>(act_sorted + (size_t)(m_off + am) * inter + k0 + aq * 8);
        } else {
            *reinterpret_cast<uint4*>(&s_A[am][aq * 8]) = make_uint4(0, 0, 0, 0);
        }

        int g = (k32 << 1) + lg;
        if (lrow_valid) {
            uint2 b2 = wd2_ptr[g];
            float sc = q4_fp8_e4m3_to_f32(wdsc_ptr[g]);
            *reinterpret_cast<uint4*>(&s_Wd[lr][lg * 16])     = q4_nvfp4_8_to_bf16x8_u4(b2.x, sc);
            *reinterpret_cast<uint4*>(&s_Wd[lr][lg * 16 + 8]) = q4_nvfp4_8_to_bf16x8_u4(b2.y, sc);
        } else {
            *reinterpret_cast<uint4*>(&s_Wd[lr][lg * 16])     = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_Wd[lr][lg * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int k_off = kgrp * 8;
        q4_bf16x8_t wd_reg[4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int n_idx = (w_n * 4 + nt) * 16 + r;
            wd_reg[nt] = *reinterpret_cast<const q4_bf16x8_t*>(&s_Wd[n_idx][k_off]);
        }
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int m_idx = (w_m * 2 + mt) * 16 + r;
            q4_bf16x8_t a_reg = *reinterpret_cast<const q4_bf16x8_t*>(&s_A[m_idx][k_off]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mt][nt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_reg, wd_reg[nt], acc[mt][nt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_base = (w_m * 2 + mt) * 16 + kgrp * 4;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int n_out = n_base + (w_n * 4 + nt) * 16 + r;
            if (n_out < D) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int m_loc = m_base + i;
                    if (m_loc < m_len) {
                        down_sorted[(size_t)(m_off + m_loc) * D + n_out] = __float2bfloat16(acc[mt][nt][i] * gs_d);
                    }
                }
            }
        }
    }
#endif
}

// RDNA3/RDNA4 wave32 WMMA MoE expert GEMM kernels (per-arch file; bodies self-guard
// on gfx11/gfx12, dispatched when q4_host_is_gfx11_wmma()). Included here so the
// __global__ symbols are visible to the host launch pass below.
#include "moe_wmma_gfx11.hiph"
#include "moe_prefill_gfx1100.hiph"

void launch_qwen4_moe_nvfp4_prefill(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const uint8_t* w_gate_sc, const float* w_gate_gs,
    const uint8_t* w_up,   const uint8_t* w_up_sc,   const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __hip_bfloat16* d_x_sorted, __hip_bfloat16* act_buf, __hip_bfloat16* d_down_sorted,
    __hip_bfloat16* out, int T, int E, int D, int inter, int K, hipStream_t stream,
    int e_start, int e_count, int32_t* d_tile_buf, int active_experts) {
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    int TK = T * K;
    const bool packed = d_tile_buf && D % 128 == 0 && inter % 128 == 0 &&
                        q4_gfx1100_enabled("WARPGRID_Q4_WMMA_FAST") && !q4_rocm_force_scalar_moe();
    const bool cold_plan = packed && active_experts > 0 && q4_host_is_gfx1100();
    // Keep small batches on BM32 and honor explicit BM32/BM64 comparisons.
    int bm = packed ? 32 : 16;
    if (cold_plan && TK >= active_experts * 64) {
        const char* bm64 = std::getenv("WARPGRID_Q4_MOE_BM64");
        bm = bm64 ? (std::atoi(bm64) ? 64 : 32) : gfx1100_moe::prefill_rows;
    }
    const int max_tiles = (TK + bm - 1) / bm + e_count;
    (void)hipMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
    hipLaunchKernelGGL(qwen4_moe_count_experts_kernel, dim3((TK + 255) / 256), dim3(256), 0, stream,
                       topk_ids, TK, e_start, e_count, d_exp_counts);
    if (cold_plan) {
        hipLaunchKernelGGL(qwen4_moe_plan_gfx1100_kernel, dim3(1), dim3(256), 0, stream,
                           d_exp_counts, d_exp_offsets, d_exp_cursors, e_count, d_tile_buf, max_tiles, bm);
    } else {
        hipLaunchKernelGGL(qwen4_moe_prefix_sum_kernel, dim3(1), dim3(1), 0, stream,
                           d_exp_counts, d_exp_offsets, d_exp_cursors, e_count);
    }
    hipLaunchKernelGGL(qwen4_moe_scatter_route_kernel, dim3((TK + 255) / 256), dim3(256), 0, stream,
                       topk_ids, TK, e_start, e_count, d_exp_cursors, d_sorted_tk, d_tk_to_sorted);
    hipLaunchKernelGGL(qwen4_moe_gather_x_kernel, dim3(TK), dim3(256), 0, stream,
                       x, d_sorted_tk, d_exp_offsets, e_count, d_x_sorted, D, K);

    int ws = q4_host_warp_size();
    if (d_tile_buf && q4_host_is_gfx950() && (D & 31) == 0 && (inter & 31) == 0) {
        constexpr int kBM = 64;
        int max_tiles = (TK + kBM - 1) / kBM + e_count;
        int32_t* d_num_tiles = d_tile_buf;
        int32_t* tile_expert = d_tile_buf + 1;
        int32_t* tile_m_off  = d_tile_buf + 1 + max_tiles;
        int32_t* tile_m_len  = d_tile_buf + 1 + 2 * max_tiles;
        hipLaunchKernelGGL(qwen4_moe_build_tiles_kernel, dim3(1), dim3(1), 0, stream,
                           d_exp_offsets, e_count, kBM, d_num_tiles, tile_expert, tile_m_off, tile_m_len);
        hipLaunchKernelGGL(qwen4_moe_nvfp4_gate_up_gfx950_kernel,
                           dim3((inter + 63) / 64, max_tiles), dim3(256), 0, stream,
                           d_x_sorted, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                           w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                           act_buf, D, inter);
        hipLaunchKernelGGL(qwen4_moe_nvfp4_down_gfx950_kernel,
                           dim3((D + 127) / 128, max_tiles), dim3(256), 0, stream,
                           act_buf, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                           w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);
    } else if (q4_host_supports_mfma16() && (D & 15) == 0 && (inter & 15) == 0) {
        int mz = (T + 15) / 16;
        if (mz < 1) mz = 1;
        if (mz > 32) mz = 32;
        hipLaunchKernelGGL(qwen4_moe_nvfp4_gate_up_grouped_mfma16_kernel, dim3(e_count, (inter + 63) / 64, mz), dim3(256), 0, stream,
                           d_x_sorted, d_exp_offsets,
                           w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                           act_buf, D, inter);
        hipLaunchKernelGGL(qwen4_moe_nvfp4_down_grouped_mfma16_kernel, dim3(e_count, (D + 63) / 64, mz), dim3(256), 0, stream,
                           act_buf, d_exp_offsets, w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);
    } else if (d_tile_buf && q4_host_is_gfx11_wmma() && !q4_rocm_force_scalar_moe() && (D & 15) == 0 && (inter & 15) == 0) {
        // RDNA3/4 wave32 WMMA path: gate+up and down via WMMA 16x16x16, NW=8 waves/block.
        constexpr int kNW = 8;
        int32_t* d_num_tiles = d_tile_buf;
        int32_t* tile_expert = d_tile_buf + 1;
        int32_t* tile_m_off  = d_tile_buf + 1 + max_tiles;
        int32_t* tile_m_len  = d_tile_buf + 1 + 2 * max_tiles;
        if (!cold_plan)
            hipLaunchKernelGGL(qwen4_moe_build_tiles_kernel, dim3(1), dim3(1), 0, stream,
                               d_exp_offsets, e_count, bm, d_num_tiles, tile_expert, tile_m_off, tile_m_len);
        if (packed) {
            // Each nonempty slot can add at most one partial tile. Keep the
            // full buffer stride so high slot IDs and scratch sizing are unchanged.
            const int grid_y = cold_plan ? (TK + bm - 1) / bm + active_experts - 1 : max_tiles;
            const Q4WmmaWeights gate{w_gate, w_gate_sc, w_gate_gs};
            const Q4WmmaWeights up{w_up, w_up_sc, w_up_gs};
            const Q4WmmaWeights down{w_down, w_down_sc, w_down_gs};
            auto run = [&]<int BM>() {
                hipLaunchKernelGGL((qwen4_moe_packed_wmma_gfx1100_kernel<true, BM>),
                                   dim3(inter / 128, grid_y), dim3(256), 0, stream,
                                   d_x_sorted, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                                   gate, up, act_buf, D, inter);
                hipLaunchKernelGGL((qwen4_moe_packed_wmma_gfx1100_kernel<false, BM>),
                                   dim3(D / 128, grid_y), dim3(256), 0, stream,
                                   act_buf, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                                   down, Q4WmmaWeights{}, d_down_sorted, inter, D);
            };
            if (bm == gfx1100_moe::prefill_rows) {
                hipLaunchKernelGGL(gfx1100_moe::prefill<true>, dim3(inter / 64, grid_y), dim3(256), 0, stream,
                                   d_x_sorted, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                                   gate, up, act_buf, D, inter);
                hipLaunchKernelGGL(gfx1100_moe::prefill<false>, dim3(D / 128, grid_y), dim3(256), 0, stream,
                                   act_buf, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                                   down, Q4WmmaWeights{}, d_down_sorted, inter, D);
            } else if (bm == 64) {
                run.template operator()<64>();
            } else {
                run.template operator()<32>();
            }
        } else {
            hipLaunchKernelGGL(qwen4_moe_nvfp4_gate_up_grouped_wmma_gfx11_kernel,
                               dim3((inter + 16 * kNW - 1) / (16 * kNW), max_tiles), dim3(32 * kNW), 0, stream,
                               d_x_sorted, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                               w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                               act_buf, D, inter);
            hipLaunchKernelGGL(qwen4_moe_nvfp4_down_grouped_wmma_gfx11_kernel,
                               dim3((D + 16 * kNW - 1) / (16 * kNW), max_tiles), dim3(32 * kNW), 0, stream,
                               act_buf, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                               w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);
        }
    } else {
        int nwarps = 256 / ws;
        hipLaunchKernelGGL(qwen4_moe_nvfp4_gate_up_grouped_kernel, dim3(e_count, (inter + nwarps - 1) / nwarps), dim3(256), 0, stream,
                           d_x_sorted, d_exp_offsets,
                           w_gate, w_gate_sc, w_gate_gs, w_up, w_up_sc, w_up_gs,
                           act_buf, D, inter);

        hipLaunchKernelGGL(qwen4_moe_nvfp4_down_grouped_kernel, dim3(e_count, (D + 15) / 16), dim3(256), 0, stream,
                           act_buf, d_exp_offsets, w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);
    }

    hipLaunchKernelGGL(qwen4_moe_scatter_add_kernel, dim3(T, (D + 255) / 256), dim3(256), 0, stream,
                       d_down_sorted, d_tk_to_sorted, topk_weights, out, T, D, K);
}

__device__ __forceinline__ float q4_dot4_fp8(uint32_t w4, uint32_t x01, uint32_t x23) {
    float2 f0 = q4_bf16x2_u32_to_f32x2(x01);
    float2 f1 = q4_bf16x2_u32_to_f32x2(x23);
    float acc = f0.x * q4_fp8_e4m3_to_f32((uint8_t)(w4 & 0xFFu));
    acc = fmaf(f0.y, q4_fp8_e4m3_to_f32((uint8_t)((w4 >> 8) & 0xFFu)), acc);
    acc = fmaf(f1.x, q4_fp8_e4m3_to_f32((uint8_t)((w4 >> 16) & 0xFFu)), acc);
    acc = fmaf(f1.y, q4_fp8_e4m3_to_f32((uint8_t)(w4 >> 24)), acc);
    return acc;
}

__device__ __forceinline__ float q4_dot16_fp8(uint4 w16, uint4 xv0, uint4 xv1) {
    return q4_dot4_fp8(w16.x, xv0.x, xv0.y)
         + q4_dot4_fp8(w16.y, xv0.z, xv0.w)
         + q4_dot4_fp8(w16.z, xv1.x, xv1.y)
         + q4_dot4_fp8(w16.w, xv1.z, xv1.w);
}

__global__ void qwen4_moe_fp8_gate_up_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const float* __restrict__ w_gate_sc,
    const uint8_t* __restrict__ w_up,   const float* __restrict__ w_up_sc,
    __hip_bfloat16* __restrict__ act_buf,
    int D, int inter, int K, int e_start, int e_count) {
    int tk = blockIdx.x;
    int t = tk / K;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;

    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int row0 = (blockIdx.y * nwarps + wid) * 2;
    if (row0 >= inter) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < inter);

    int nb_i = (inter + 127) >> 7;
    int nb_d = (D + 127) >> 7;
    int num_u4 = D >> 4;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)t * D);
    const uint4* wg0 = reinterpret_cast<const uint4*>(w_gate + ((size_t)e * inter + row0) * D);
    const uint4* wu0 = reinterpret_cast<const uint4*>(w_up   + ((size_t)e * inter + row0) * D);
    const uint4* wg1 = has1 ? reinterpret_cast<const uint4*>(w_gate + ((size_t)e * inter + row1) * D) : nullptr;
    const uint4* wu1 = has1 ? reinterpret_cast<const uint4*>(w_up   + ((size_t)e * inter + row1) * D) : nullptr;
    const float* sg_blk = w_gate_sc + ((size_t)e * nb_i + (row0 >> 7)) * nb_d;
    const float* su_blk = w_up_sc   + ((size_t)e * nb_i + (row0 >> 7)) * nb_d;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int p = lane; p < num_u4; p += warpSize) {
        uint4 xv0 = x4[p * 2];
        uint4 xv1 = x4[p * 2 + 1];
        int kb = p >> 3;
        float sg = sg_blk[kb];
        float su = su_blk[kb];
        ag0 = fmaf(q4_dot16_fp8(wg0[p], xv0, xv1), sg, ag0);
        au0 = fmaf(q4_dot16_fp8(wu0[p], xv0, xv1), su, au0);
        if (has1) {
            ag1 = fmaf(q4_dot16_fp8(wg1[p], xv0, xv1), sg, ag1);
            au1 = fmaf(q4_dot16_fp8(wu1[p], xv0, xv1), su, au1);
        }
    }
    ag0 = q4_warp_sum(ag0);
    au0 = q4_warp_sum(au0);
    if (lane == 0) act_buf[(size_t)tk * inter + row0] = __float2bfloat16(q4_silu(ag0) * au0);
    if (has1) {
        ag1 = q4_warp_sum(ag1);
        au1 = q4_warp_sum(au1);
        if (lane == 0) act_buf[(size_t)tk * inter + row1] = __float2bfloat16(q4_silu(ag1) * au1);
    }
}

__global__ void qwen4_moe_fp8_down_kernel(
    const __hip_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const float* __restrict__ w_down_sc,
    __hip_bfloat16* __restrict__ out,
    int D, int inter, int K, int e_start, int e_count) {
    int t = blockIdx.x;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int d = blockIdx.y * nwarps + wid;
    if (d >= D) return;

    int nb_d = (D + 127) >> 7;
    int nb_i = (inter + 127) >> 7;
    int num_u4 = inter >> 4;
    int inter_u4 = inter >> 3;
    int k_stride = (warpSize >= 64) ? 2 : 1;
    int k_lane = (warpSize >= 64) ? (lane >> 5) : 0;
    int p_lane = (warpSize >= 64) ? (lane & 31) : lane;
    int p_step = (warpSize >= 64) ? 32 : warpSize;
    const uint4* act4_t = reinterpret_cast<const uint4*>(act_buf + (size_t)t * K * inter);

    float acc = 0.0f;
    for (int k = k_lane; k < K; k += k_stride) {
        int tk = t * K + k;
        int e = topk_ids[tk] - e_start;
        if (e < 0 || e >= e_count) continue;
        float rw = topk_weights[tk];
        const uint4* wd4 = reinterpret_cast<const uint4*>(w_down + ((size_t)e * D + d) * inter);
        const float* sd_blk = w_down_sc + ((size_t)e * nb_d + (d >> 7)) * nb_i;
        const uint4* a4 = act4_t + k * inter_u4;
        float local_acc = 0.0f;
        for (int p = p_lane; p < num_u4; p += p_step) {
            local_acc = fmaf(q4_dot16_fp8(wd4[p], a4[p * 2], a4[p * 2 + 1]), sd_blk[p >> 3], local_acc);
        }
        acc = fmaf(local_acc, rw, acc);
    }
    float tot = q4_warp_sum(acc);
    if (lane == 0) out[(size_t)t * D + d] = __float2bfloat16(tot);
}

__global__ void qwen4_moe_shared_fp8_gate_up_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const float* __restrict__ w_gate_sc,
    const uint8_t* __restrict__ w_up,   const float* __restrict__ w_up_sc,
    const __hip_bfloat16* __restrict__ sh_w_gate,
    const __hip_bfloat16* __restrict__ sh_w_up,
    const __hip_bfloat16* __restrict__ sh_w_glogit,
    __hip_bfloat16* __restrict__ act_buf,
    __hip_bfloat16* __restrict__ sh_act_buf,
    __hip_bfloat16* __restrict__ sh_glogit_buf,
    int T, int D, int inter, int sh_inter, int K, int e_start, int e_count,
    const uint8_t* __restrict__ sh_w_gate_fp4, const uint8_t* __restrict__ sh_w_gate_sc, float sh_w_gate_gs,
    const uint8_t* __restrict__ sh_w_up_fp4, const uint8_t* __restrict__ sh_w_up_sc, float sh_w_up_gs) {
    int tk = blockIdx.x;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int t_tok = (tk >= T * K) ? (tk - T * K) : (tk / K);
    const uint4* x4_g = reinterpret_cast<const uint4*>(x + (size_t)t_tok * D);
    int D8 = D >> 3;

    if (tk >= T * K) {
        int t = tk - T * K;
        if (blockIdx.y == 0 && wid == 0) {
            const uint4* wg4 = reinterpret_cast<const uint4*>(sh_w_glogit);
            float gl = 0.0f;
            for (int i = lane; i < D8; i += warpSize) {
                gl += q4_dot8_u4(x4_g[i], wg4[i]);
            }
            gl = q4_warp_sum(gl);
            if (lane == 0) sh_glogit_buf[t] = __float2bfloat16(gl);
        }
        int row0 = (blockIdx.y * nwarps + wid) * 2;
        if (row0 >= sh_inter) return;
        int row1 = row0 + 1;
        bool has1 = (row1 < sh_inter);
        if (sh_w_gate_fp4 && sh_w_up_fp4 && (D & 31) == 0) {
            float lut = q4_init_e2m1_lut();
            size_t w_stride_row = (size_t)D >> 1;
            size_t sc_stride_row = (size_t)D >> 4;
            int num_pairs = D >> 5;
            const uint4* wg0p = reinterpret_cast<const uint4*>(sh_w_gate_fp4 + (size_t)row0 * w_stride_row);
            const uint4* wu0p = reinterpret_cast<const uint4*>(sh_w_up_fp4 + (size_t)row0 * w_stride_row);
            const uint16_t* sg0p = reinterpret_cast<const uint16_t*>(sh_w_gate_sc + (size_t)row0 * sc_stride_row);
            const uint16_t* su0p = reinterpret_cast<const uint16_t*>(sh_w_up_sc + (size_t)row0 * sc_stride_row);
            const uint4* wg1p = has1 ? reinterpret_cast<const uint4*>(sh_w_gate_fp4 + (size_t)row1 * w_stride_row) : nullptr;
            const uint4* wu1p = has1 ? reinterpret_cast<const uint4*>(sh_w_up_fp4 + (size_t)row1 * w_stride_row) : nullptr;
            const uint16_t* sg1p = has1 ? reinterpret_cast<const uint16_t*>(sh_w_gate_sc + (size_t)row1 * sc_stride_row) : nullptr;
            const uint16_t* su1p = has1 ? reinterpret_cast<const uint16_t*>(sh_w_up_sc + (size_t)row1 * sc_stride_row) : nullptr;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            for (int p = lane; p < num_pairs; p += warpSize) {
                uint4 xv0 = x4_g[p * 4];
                uint4 xv1 = x4_g[p * 4 + 1];
                uint4 xv2 = x4_g[p * 4 + 2];
                uint4 xv3 = x4_g[p * 4 + 3];
                uint4 bg0 = wg0p[p];
                uint4 bu0 = wu0p[p];
                uint16_t sg0_pk = sg0p[p];
                uint16_t su0_pk = su0p[p];
                ag0 += q4_dot16_e2m1_scaled(lut, bg0.x, bg0.y, q4_fp8_e4m3_to_f32(sg0_pk & 0xFFu), xv0, xv1)
                     + q4_dot16_e2m1_scaled(lut, bg0.z, bg0.w, q4_fp8_e4m3_to_f32(sg0_pk >> 8), xv2, xv3);
                au0 += q4_dot16_e2m1_scaled(lut, bu0.x, bu0.y, q4_fp8_e4m3_to_f32(su0_pk & 0xFFu), xv0, xv1)
                     + q4_dot16_e2m1_scaled(lut, bu0.z, bu0.w, q4_fp8_e4m3_to_f32(su0_pk >> 8), xv2, xv3);
                if (has1) {
                    uint4 bg1 = wg1p[p];
                    uint4 bu1 = wu1p[p];
                    uint16_t sg1_pk = sg1p[p];
                    uint16_t su1_pk = su1p[p];
                    ag1 += q4_dot16_e2m1_scaled(lut, bg1.x, bg1.y, q4_fp8_e4m3_to_f32(sg1_pk & 0xFFu), xv0, xv1)
                         + q4_dot16_e2m1_scaled(lut, bg1.z, bg1.w, q4_fp8_e4m3_to_f32(sg1_pk >> 8), xv2, xv3);
                    au1 += q4_dot16_e2m1_scaled(lut, bu1.x, bu1.y, q4_fp8_e4m3_to_f32(su1_pk & 0xFFu), xv0, xv1)
                         + q4_dot16_e2m1_scaled(lut, bu1.z, bu1.w, q4_fp8_e4m3_to_f32(su1_pk >> 8), xv2, xv3);
                }
            }
            ag0 = q4_warp_sum(ag0) * sh_w_gate_gs;
            au0 = q4_warp_sum(au0) * sh_w_up_gs;
            if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row0] = __float2bfloat16(q4_silu(ag0) * au0);
            if (has1) {
                ag1 = q4_warp_sum(ag1) * sh_w_gate_gs;
                au1 = q4_warp_sum(au1) * sh_w_up_gs;
                if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row1] = __float2bfloat16(q4_silu(ag1) * au1);
            }
            return;
        }
        const uint4* wg0 = reinterpret_cast<const uint4*>(sh_w_gate + (size_t)row0 * D);
        const uint4* wu0 = reinterpret_cast<const uint4*>(sh_w_up + (size_t)row0 * D);
        const uint4* wg1 = has1 ? reinterpret_cast<const uint4*>(sh_w_gate + (size_t)row1 * D) : nullptr;
        const uint4* wu1 = has1 ? reinterpret_cast<const uint4*>(sh_w_up + (size_t)row1 * D) : nullptr;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int i = lane; i < D8; i += warpSize) {
            uint4 xv = x4_g[i];
            ag0 += q4_dot8_u4(xv, wg0[i]);
            au0 += q4_dot8_u4(xv, wu0[i]);
            if (has1) {
                ag1 += q4_dot8_u4(xv, wg1[i]);
                au1 += q4_dot8_u4(xv, wu1[i]);
            }
        }
        ag0 = q4_warp_sum(ag0);
        au0 = q4_warp_sum(au0);
        if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row0] = __float2bfloat16(q4_silu(ag0) * au0);
        if (has1) {
            ag1 = q4_warp_sum(ag1);
            au1 = q4_warp_sum(au1);
            if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row1] = __float2bfloat16(q4_silu(ag1) * au1);
        }
        return;
    }

    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count) return;
    int row0 = (blockIdx.y * nwarps + wid) * 2;
    if (row0 >= inter) return;
    int row1 = row0 + 1;
    bool has1 = (row1 < inter);

    int nb_i = (inter + 127) >> 7;
    int nb_d = (D + 127) >> 7;
    int num_u4 = D >> 4;
    const uint4* wg0 = reinterpret_cast<const uint4*>(w_gate + ((size_t)e * inter + row0) * D);
    const uint4* wu0 = reinterpret_cast<const uint4*>(w_up   + ((size_t)e * inter + row0) * D);
    const uint4* wg1 = has1 ? reinterpret_cast<const uint4*>(w_gate + ((size_t)e * inter + row1) * D) : nullptr;
    const uint4* wu1 = has1 ? reinterpret_cast<const uint4*>(w_up   + ((size_t)e * inter + row1) * D) : nullptr;
    const float* sg_blk = w_gate_sc + ((size_t)e * nb_i + (row0 >> 7)) * nb_d;
    const float* su_blk = w_up_sc   + ((size_t)e * nb_i + (row0 >> 7)) * nb_d;

    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (int p = lane; p < num_u4; p += warpSize) {
        uint4 xv0 = x4_g[p * 2];
        uint4 xv1 = x4_g[p * 2 + 1];
        int kb = p >> 3;
        float sg = sg_blk[kb];
        float su = su_blk[kb];
        ag0 = fmaf(q4_dot16_fp8(wg0[p], xv0, xv1), sg, ag0);
        au0 = fmaf(q4_dot16_fp8(wu0[p], xv0, xv1), su, au0);
        if (has1) {
            ag1 = fmaf(q4_dot16_fp8(wg1[p], xv0, xv1), sg, ag1);
            au1 = fmaf(q4_dot16_fp8(wu1[p], xv0, xv1), su, au1);
        }
    }
    ag0 = q4_warp_sum(ag0);
    au0 = q4_warp_sum(au0);
    if (lane == 0) act_buf[(size_t)tk * inter + row0] = __float2bfloat16(q4_silu(ag0) * au0);
    if (has1) {
        ag1 = q4_warp_sum(ag1);
        au1 = q4_warp_sum(au1);
        if (lane == 0) act_buf[(size_t)tk * inter + row1] = __float2bfloat16(q4_silu(ag1) * au1);
    }
}

__global__ void qwen4_moe_shared_fp8_down_hc_inject_kernel(
    const __hip_bfloat16* __restrict__ act_buf,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w_down, const float* __restrict__ w_down_sc,
    const __hip_bfloat16* __restrict__ sh_act_buf,
    const __hip_bfloat16* __restrict__ sh_w_down,
    const __hip_bfloat16* __restrict__ sh_glogit_buf,
    __hip_bfloat16* __restrict__ out_or_null,
    __hip_bfloat16* __restrict__ hyper_inout,
    const __hip_bfloat16* __restrict__ hc_inj_logits,
    int hc_count, int D, int inter, int sh_inter, int K, int e_start, int e_count,
    const uint8_t* __restrict__ sh_w_down_fp4, const uint8_t* __restrict__ sh_w_down_sc, float sh_w_down_gs) {
    int t = blockIdx.x;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int d = blockIdx.y * nwarps + wid;
    if (d >= D) return;

    int nb_d = (D + 127) >> 7;
    int nb_i = (inter + 127) >> 7;
    int num_u4 = inter >> 4;
    int inter_u4 = inter >> 3;
    int k_stride = (warpSize >= 64) ? 2 : 1;
    int k_lane = (warpSize >= 64) ? (lane >> 5) : 0;
    int p_lane = (warpSize >= 64) ? (lane & 31) : lane;
    int p_step = (warpSize >= 64) ? 32 : warpSize;
    const uint4* act4_t = reinterpret_cast<const uint4*>(act_buf + (size_t)t * K * inter);

    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    float acc = 0.0f;
    for (int k = k_lane; k < K; k += k_stride) {
        int tk = t * K + k;
        int e = topk_ids[tk] - e_start;
        if (e < 0 || e >= e_count) continue;
        float rw = topk_weights[tk];
        const u32x4_t* wd4 = reinterpret_cast<const u32x4_t*>(w_down + ((size_t)e * D + d) * inter);
        const float* sd_blk = w_down_sc + ((size_t)e * nb_d + (d >> 7)) * nb_i;
        const uint4* a4 = act4_t + k * inter_u4;
        float local_acc = 0.0f;
        for (int p = p_lane; p < num_u4; p += p_step) {
            u32x4_t vd = __builtin_nontemporal_load(wd4 + p);
            local_acc = fmaf(q4_dot16_fp8(make_uint4(vd[0], vd[1], vd[2], vd[3]), a4[p * 2], a4[p * 2 + 1]), sd_blk[p >> 3], local_acc);
        }
        acc = fmaf(local_acc, rw, acc);
    }

    float sh_acc = 0.0f;
    if (sh_w_down_fp4 && sh_w_down_sc && (sh_inter & 31) == 0) {
        float lut = q4_init_e2m1_lut();
        int sh_pairs = sh_inter >> 5;
        const uint4* sh_a4 = reinterpret_cast<const uint4*>(sh_act_buf + (size_t)t * sh_inter);
        const uint4* sh_wd4 = reinterpret_cast<const uint4*>(sh_w_down_fp4 + (size_t)d * (sh_inter >> 1));
        const uint16_t* sh_sc2 = reinterpret_cast<const uint16_t*>(sh_w_down_sc + (size_t)d * (sh_inter >> 4));
        for (int p = lane; p < sh_pairs; p += warpSize) {
            uint4 bd4 = sh_wd4[p];
            uint16_t sd_pk = sh_sc2[p];
            sh_acc += q4_dot16_e2m1_scaled(lut, bd4.x, bd4.y, q4_fp8_e4m3_to_f32(sd_pk & 0xFFu), sh_a4[p * 4], sh_a4[p * 4 + 1]);
            sh_acc += q4_dot16_e2m1_scaled(lut, bd4.z, bd4.w, q4_fp8_e4m3_to_f32(sd_pk >> 8), sh_a4[p * 4 + 2], sh_a4[p * 4 + 3]);
        }
        sh_acc *= sh_w_down_gs;
    } else {
        int sh8 = sh_inter >> 3;
        const uint4* sh_a4 = reinterpret_cast<const uint4*>(sh_act_buf + (size_t)t * sh_inter);
        const u32x4_t* sh_w4 = reinterpret_cast<const u32x4_t*>(sh_w_down + (size_t)d * sh_inter);
        for (int i = lane; i < sh8; i += warpSize) {
            u32x4_t vw = __builtin_nontemporal_load(sh_w4 + i);
            sh_acc += q4_dot8_u4(sh_a4[i], make_uint4(vw[0], vw[1], vw[2], vw[3]));
        }
    }
    float moe_tot = q4_warp_sum(acc);
    float sh_tot = q4_warp_sum(sh_acc);

    if (lane == 0) {
        float g = q4_sigmoid(__bfloat162float(sh_glogit_buf[t]));
        float sub_val = __bfloat162float(__float2bfloat16(moe_tot + g * sh_tot));
        if (out_or_null) {
            out_or_null[(size_t)t * D + d] = __float2bfloat16(sub_val);
        }
        if (hyper_inout && hc_inj_logits && hc_count > 0) {
            for (int s = 0; s < hc_count; ++s) {
                float w_inj = 2.0f * q4_sigmoid(__bfloat162float(hc_inj_logits[(size_t)t * hc_count + s]) * 0.25f);
                size_t idx = (size_t)(t * hc_count + s) * D + d;
                float h = __bfloat162float(hyper_inout[idx]);
                hyper_inout[idx] = __float2bfloat16(fmaf(w_inj, sub_val, h));
            }
        }
    }
}

__global__ void qwen4_moe_fp8_gate_up_grouped_kernel(
    const __hip_bfloat16* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_gate, const float* __restrict__ w_gate_sc,
    const uint8_t* __restrict__ w_up,   const float* __restrict__ w_up_sc,
    __hip_bfloat16* __restrict__ act_sorted,
    int D, int inter) {
    int e = blockIdx.x;
    int m_start = offsets[e];
    int m_end = offsets[e + 1];
    if (m_start >= m_end) return;

    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int row = blockIdx.y * nwarps + wid;
    if (row >= inter) return;

    int nb_i = (inter + 127) >> 7;
    int nb_d = (D + 127) >> 7;
    int num_u4 = D >> 4;
    const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + ((size_t)e * inter + row) * D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w_up   + ((size_t)e * inter + row) * D);
    const float* sg_blk = w_gate_sc + ((size_t)e * nb_i + (row >> 7)) * nb_d;
    const float* su_blk = w_up_sc   + ((size_t)e * nb_i + (row >> 7)) * nb_d;

    for (int m0 = m_start; m0 < m_end; m0 += 4) {
        int cnt = m_end - m0;
        if (cnt > 4) cnt = 4;
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int p = lane; p < num_u4; p += warpSize) {
            uint4 bg = wg4[p];
            uint4 bu = wu4[p];
            int kb = p >> 3;
            float sg = sg_blk[kb];
            float su = su_blk[kb];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi < cnt) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(x_sorted + (size_t)(m0 + mi) * D);
                    uint4 xv0 = x4[p * 2];
                    uint4 xv1 = x4[p * 2 + 1];
                    ag[mi] = fmaf(q4_dot16_fp8(bg, xv0, xv1), sg, ag[mi]);
                    au[mi] = fmaf(q4_dot16_fp8(bu, xv0, xv1), su, au[mi]);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (mi < cnt) {
                float gv = q4_warp_sum(ag[mi]);
                float uv = q4_warp_sum(au[mi]);
                if (lane == 0) act_sorted[(size_t)(m0 + mi) * inter + row] = __float2bfloat16(q4_silu(gv) * uv);
            }
        }
    }
}

__global__ void qwen4_moe_fp8_down_grouped_kernel(
    const __hip_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ offsets,
    const uint8_t* __restrict__ w_down, const float* __restrict__ w_down_sc,
    __hip_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
    int e = blockIdx.x;
    int m_start = offsets[e];
    int m_end = offsets[e + 1];
    if (m_start >= m_end) return;

    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int row = blockIdx.y * nwarps + wid;
    if (row >= D) return;

    int nb_d = (D + 127) >> 7;
    int nb_i = (inter + 127) >> 7;
    int num_u4 = inter >> 4;
    const uint4* wd4 = reinterpret_cast<const uint4*>(w_down + ((size_t)e * D + row) * inter);
    const float* sd_blk = w_down_sc + ((size_t)e * nb_d + (row >> 7)) * nb_i;

    for (int m0 = m_start; m0 < m_end; m0 += 4) {
        int cnt = m_end - m0;
        if (cnt > 4) cnt = 4;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int p = lane; p < num_u4; p += warpSize) {
            uint4 bd = wd4[p];
            float sd = sd_blk[p >> 3];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                if (mi < cnt) {
                    const uint4* a4 = reinterpret_cast<const uint4*>(act_sorted + (size_t)(m0 + mi) * inter);
                    acc[mi] = fmaf(q4_dot16_fp8(bd, a4[p * 2], a4[p * 2 + 1]), sd, acc[mi]);
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            if (mi < cnt) {
                float dv = q4_warp_sum(acc[mi]);
                if (lane == 0) down_sorted[(size_t)(m0 + mi) * D + row] = __float2bfloat16(dv);
            }
        }
    }
}

template <int BLK>
__global__ void qwen4_moe_fp8_gate_up_rpb_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const float* __restrict__ w_gate_sc,
    const uint8_t* __restrict__ w_up,   const float* __restrict__ w_up_sc,
    __hip_bfloat16* __restrict__ act_buf,
    int D, int inter, int K, int e_start, int e_count) {
    int tk = blockIdx.x;
    int row = blockIdx.y;
    int t = tk / K;
    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count || row >= inter) return;

    int nb_i = (inter + 127) >> 7;
    int nb_d = (D + 127) >> 7;
    int num_u4 = D >> 4;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)t * D);
    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    const u32x4_t* wg = reinterpret_cast<const u32x4_t*>(w_gate + ((size_t)e * inter + row) * D);
    const u32x4_t* wu = reinterpret_cast<const u32x4_t*>(w_up   + ((size_t)e * inter + row) * D);
    const float* sg_blk = w_gate_sc + ((size_t)e * nb_i + (row >> 7)) * nb_d;
    const float* su_blk = w_up_sc   + ((size_t)e * nb_i + (row >> 7)) * nb_d;

    float ag = 0.0f, au = 0.0f;
    for (int p = threadIdx.x; p < num_u4; p += BLK) {
        uint4 xv0 = x4[p * 2];
        uint4 xv1 = x4[p * 2 + 1];
        int kb = p >> 3;
        u32x4_t vg = __builtin_nontemporal_load(wg + p);
        u32x4_t vu = __builtin_nontemporal_load(wu + p);
        ag = fmaf(q4_dot16_fp8(make_uint4(vg[0], vg[1], vg[2], vg[3]), xv0, xv1), sg_blk[kb], ag);
        au = fmaf(q4_dot16_fp8(make_uint4(vu[0], vu[1], vu[2], vu[3]), xv0, xv1), su_blk[kb], au);
    }
    ag = q4_warp_sum(ag);
    au = q4_warp_sum(au);
    __shared__ float smg[BLK >> 5];
    __shared__ float smu[BLK >> 5];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { smg[wid] = ag; smu[wid] = au; }
    __syncthreads();
    if (wid == 0) {
        float g = (lane < (BLK >> 5)) ? smg[lane] : 0.0f;
        float u = (lane < (BLK >> 5)) ? smu[lane] : 0.0f;
        g = q4_warp_sum(g);
        u = q4_warp_sum(u);
        if (lane == 0) act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(g) * u);
    }
}

template <int BLK>
__global__ void qwen4_moe_shared_fp8_gate_up_rpb_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w_gate, const float* __restrict__ w_gate_sc,
    const uint8_t* __restrict__ w_up,   const float* __restrict__ w_up_sc,
    const __hip_bfloat16* __restrict__ sh_w_gate,
    const __hip_bfloat16* __restrict__ sh_w_up,
    const __hip_bfloat16* __restrict__ sh_w_glogit,
    __hip_bfloat16* __restrict__ act_buf,
    __hip_bfloat16* __restrict__ sh_act_buf,
    __hip_bfloat16* __restrict__ sh_glogit_buf,
    int T, int D, int inter, int sh_inter, int K, int e_start, int e_count,
    const uint8_t* __restrict__ sh_w_gate_fp4, const uint8_t* __restrict__ sh_w_gate_sc, float sh_w_gate_gs,
    const uint8_t* __restrict__ sh_w_up_fp4, const uint8_t* __restrict__ sh_w_up_sc, float sh_w_up_gs) {
    int tk = blockIdx.x;
    int row = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t_tok = (tk >= T * K) ? (tk - T * K) : (tk / K);
    const uint4* x4_g = reinterpret_cast<const uint4*>(x + (size_t)t_tok * D);
    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    __shared__ float smg[BLK >> 5];
    __shared__ float smu[BLK >> 5];

    if (tk >= T * K) {
        int t = tk - T * K;
        int D8 = D >> 3;
        if (row == 0) {
            const uint4* wg4 = reinterpret_cast<const uint4*>(sh_w_glogit);
            float gl = 0.0f;
            for (int i = threadIdx.x; i < D8; i += BLK) {
                gl += q4_dot8_u4(x4_g[i], wg4[i]);
            }
            gl = q4_warp_sum(gl);
            if (lane == 0) smg[wid] = gl;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < (BLK >> 5)) ? smg[lane] : 0.0f;
                s = q4_warp_sum(s);
                if (lane == 0) sh_glogit_buf[t] = __float2bfloat16(s);
            }
            __syncthreads();
        }
        if (row >= sh_inter) return;
        float ag = 0.0f, au = 0.0f;
        if (sh_w_gate_fp4 && sh_w_up_fp4 && (D & 31) == 0) {
            float lut = q4_init_e2m1_lut();
            int num_pairs = D >> 5;
            const uint4* wg0p = reinterpret_cast<const uint4*>(sh_w_gate_fp4 + (size_t)row * ((size_t)D >> 1));
            const uint4* wu0p = reinterpret_cast<const uint4*>(sh_w_up_fp4 + (size_t)row * ((size_t)D >> 1));
            const uint16_t* sg0p = reinterpret_cast<const uint16_t*>(sh_w_gate_sc + (size_t)row * ((size_t)D >> 4));
            const uint16_t* su0p = reinterpret_cast<const uint16_t*>(sh_w_up_sc + (size_t)row * ((size_t)D >> 4));
            for (int p = threadIdx.x; p < num_pairs; p += BLK) {
                uint4 xv0 = x4_g[p * 4];
                uint4 xv1 = x4_g[p * 4 + 1];
                uint4 xv2 = x4_g[p * 4 + 2];
                uint4 xv3 = x4_g[p * 4 + 3];
                uint4 bg0 = wg0p[p];
                uint4 bu0 = wu0p[p];
                uint16_t sg0_pk = sg0p[p];
                uint16_t su0_pk = su0p[p];
                ag += q4_dot16_e2m1_scaled(lut, bg0.x, bg0.y, q4_fp8_e4m3_to_f32(sg0_pk & 0xFFu), xv0, xv1)
                    + q4_dot16_e2m1_scaled(lut, bg0.z, bg0.w, q4_fp8_e4m3_to_f32(sg0_pk >> 8), xv2, xv3);
                au += q4_dot16_e2m1_scaled(lut, bu0.x, bu0.y, q4_fp8_e4m3_to_f32(su0_pk & 0xFFu), xv0, xv1)
                    + q4_dot16_e2m1_scaled(lut, bu0.z, bu0.w, q4_fp8_e4m3_to_f32(su0_pk >> 8), xv2, xv3);
            }
            ag = q4_warp_sum(ag);
            au = q4_warp_sum(au);
            if (lane == 0) { smg[wid] = ag; smu[wid] = au; }
            __syncthreads();
            if (wid == 0) {
                float g = (lane < (BLK >> 5)) ? smg[lane] : 0.0f;
                float u = (lane < (BLK >> 5)) ? smu[lane] : 0.0f;
                g = q4_warp_sum(g) * sh_w_gate_gs;
                u = q4_warp_sum(u) * sh_w_up_gs;
                if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row] = __float2bfloat16(q4_silu(g) * u);
            }
            return;
        }
        const u32x4_t* wg0 = reinterpret_cast<const u32x4_t*>(sh_w_gate + (size_t)row * D);
        const u32x4_t* wu0 = reinterpret_cast<const u32x4_t*>(sh_w_up + (size_t)row * D);
        for (int i = threadIdx.x; i < D8; i += BLK) {
            uint4 xv = x4_g[i];
            u32x4_t vg = __builtin_nontemporal_load(wg0 + i);
            u32x4_t vu = __builtin_nontemporal_load(wu0 + i);
            ag += q4_dot8_u4(xv, make_uint4(vg[0], vg[1], vg[2], vg[3]));
            au += q4_dot8_u4(xv, make_uint4(vu[0], vu[1], vu[2], vu[3]));
        }
        ag = q4_warp_sum(ag);
        au = q4_warp_sum(au);
        if (lane == 0) { smg[wid] = ag; smu[wid] = au; }
        __syncthreads();
        if (wid == 0) {
            float g = (lane < (BLK >> 5)) ? smg[lane] : 0.0f;
            float u = (lane < (BLK >> 5)) ? smu[lane] : 0.0f;
            g = q4_warp_sum(g);
            u = q4_warp_sum(u);
            if (lane == 0) sh_act_buf[(size_t)t * sh_inter + row] = __float2bfloat16(q4_silu(g) * u);
        }
        return;
    }

    int e = topk_ids[tk] - e_start;
    if (e < 0 || e >= e_count || row >= inter) return;
    int nb_i = (inter + 127) >> 7;
    int nb_d = (D + 127) >> 7;
    int num_u4 = D >> 4;
    const u32x4_t* wg = reinterpret_cast<const u32x4_t*>(w_gate + ((size_t)e * inter + row) * D);
    const u32x4_t* wu = reinterpret_cast<const u32x4_t*>(w_up   + ((size_t)e * inter + row) * D);
    const float* sg_blk = w_gate_sc + ((size_t)e * nb_i + (row >> 7)) * nb_d;
    const float* su_blk = w_up_sc   + ((size_t)e * nb_i + (row >> 7)) * nb_d;

    float ag = 0.0f, au = 0.0f;
    for (int p = threadIdx.x; p < num_u4; p += BLK) {
        uint4 xv0 = x4_g[p * 2];
        uint4 xv1 = x4_g[p * 2 + 1];
        int kb = p >> 3;
        u32x4_t vg = __builtin_nontemporal_load(wg + p);
        u32x4_t vu = __builtin_nontemporal_load(wu + p);
        ag = fmaf(q4_dot16_fp8(make_uint4(vg[0], vg[1], vg[2], vg[3]), xv0, xv1), sg_blk[kb], ag);
        au = fmaf(q4_dot16_fp8(make_uint4(vu[0], vu[1], vu[2], vu[3]), xv0, xv1), su_blk[kb], au);
    }
    ag = q4_warp_sum(ag);
    au = q4_warp_sum(au);
    if (lane == 0) { smg[wid] = ag; smu[wid] = au; }
    __syncthreads();
    if (wid == 0) {
        float g = (lane < (BLK >> 5)) ? smg[lane] : 0.0f;
        float u = (lane < (BLK >> 5)) ? smu[lane] : 0.0f;
        g = q4_warp_sum(g);
        u = q4_warp_sum(u);
        if (lane == 0) act_buf[(size_t)tk * inter + row] = __float2bfloat16(q4_silu(g) * u);
    }
}

void launch_qwen4_moe_fp8(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    __hip_bfloat16* act_buf, __hip_bfloat16* out,
    int T, int D, int inter, int K, hipStream_t stream,
    int e_start, int e_count) {
    if (T <= 0) return;
    int ws = q4_host_warp_size();
    int nwarps = 256 / ws;
    if (ws == 32 && T <= 8 && (D & 15) == 0 && D >= 1024) {
        hipLaunchKernelGGL((qwen4_moe_fp8_gate_up_rpb_kernel<128>), dim3(T * K, inter), dim3(128), 0, stream,
                           x, topk_ids, w_gate, w_gate_sc, w_up, w_up_sc,
                           act_buf, D, inter, K, e_start, e_count);
    } else {
        int rows_per_blk = nwarps * 2;
        hipLaunchKernelGGL(qwen4_moe_fp8_gate_up_kernel, dim3(T * K, (inter + rows_per_blk - 1) / rows_per_blk), dim3(256), 0, stream,
                           x, topk_ids, w_gate, w_gate_sc, w_up, w_up_sc,
                           act_buf, D, inter, K, e_start, e_count);
    }
    hipLaunchKernelGGL(qwen4_moe_fp8_down_kernel, dim3(T, (D + nwarps - 1) / nwarps), dim3(256), 0, stream,
                       act_buf, topk_ids, topk_weights, w_down, w_down_sc,
                       out, D, inter, K, e_start, e_count);
}

void launch_qwen4_moe_shared_fp8(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    const __hip_bfloat16* sh_w_gate, const __hip_bfloat16* sh_w_up,
    const __hip_bfloat16* sh_w_down, const __hip_bfloat16* sh_w_glogit,
    __hip_bfloat16* act_buf, __hip_bfloat16* sh_act_buf, __hip_bfloat16* sh_glogit_buf,
    __hip_bfloat16* out_or_null,
    __hip_bfloat16* hyper_inout, const __hip_bfloat16* hc_inj_logits, int hc_count,
    int T, int D, int inter, int sh_inter, int K, hipStream_t stream,
    int e_start, int e_count,
    const uint8_t* sh_w_gate_fp4, const uint8_t* sh_w_gate_sc, float sh_w_gate_gs,
    const uint8_t* sh_w_up_fp4, const uint8_t* sh_w_up_sc, float sh_w_up_gs,
    const uint8_t* sh_w_down_fp4, const uint8_t* sh_w_down_sc, float sh_w_down_gs) {
    if (T <= 0) return;
    int ws = q4_host_warp_size();
    int nwarps = 256 / ws;
    int max_inter = (inter > sh_inter) ? inter : sh_inter;
    if (ws == 32 && T <= 8 && (D & 15) == 0 && D >= 1024) {
        hipLaunchKernelGGL((qwen4_moe_shared_fp8_gate_up_rpb_kernel<128>),
                           dim3(T * (K + 1), max_inter), dim3(128), 0, stream,
                           x, topk_ids, w_gate, w_gate_sc, w_up, w_up_sc,
                           sh_w_gate, sh_w_up, sh_w_glogit, act_buf, sh_act_buf, sh_glogit_buf,
                           T, D, inter, sh_inter, K, e_start, e_count,
                           sh_w_gate_fp4, sh_w_gate_sc, sh_w_gate_gs,
                           sh_w_up_fp4, sh_w_up_sc, sh_w_up_gs);
    } else {
        int rows_per_blk = nwarps * 2;
        hipLaunchKernelGGL(qwen4_moe_shared_fp8_gate_up_kernel,
                           dim3(T * (K + 1), (max_inter + rows_per_blk - 1) / rows_per_blk), dim3(256), 0, stream,
                           x, topk_ids, w_gate, w_gate_sc, w_up, w_up_sc,
                           sh_w_gate, sh_w_up, sh_w_glogit, act_buf, sh_act_buf, sh_glogit_buf,
                           T, D, inter, sh_inter, K, e_start, e_count,
                           sh_w_gate_fp4, sh_w_gate_sc, sh_w_gate_gs,
                           sh_w_up_fp4, sh_w_up_sc, sh_w_up_gs);
    }
    hipLaunchKernelGGL(qwen4_moe_shared_fp8_down_hc_inject_kernel,
                       dim3(T, (D + nwarps - 1) / nwarps), dim3(256), 0, stream,
                       act_buf, topk_ids, topk_weights, w_down, w_down_sc,
                       sh_act_buf, sh_w_down, sh_glogit_buf, out_or_null,
                       hyper_inout, hc_inj_logits, hc_count, D, inter, sh_inter, K, e_start, e_count,
                       sh_w_down_fp4, sh_w_down_sc, sh_w_down_gs);
}

void launch_qwen4_moe_fp8_prefill(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gate, const float* w_gate_sc,
    const uint8_t* w_up,   const float* w_up_sc,
    const uint8_t* w_down, const float* w_down_sc,
    int32_t* d_exp_counts, int32_t* d_exp_offsets, int32_t* d_exp_cursors,
    int32_t* d_sorted_tk, int32_t* d_tk_to_sorted,
    __hip_bfloat16* d_x_sorted, __hip_bfloat16* act_buf, __hip_bfloat16* d_down_sorted,
    __hip_bfloat16* out, int T, int E, int D, int inter, int K, hipStream_t stream,
    int e_start, int e_count, int32_t* d_tile_buf) {
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    int TK = T * K;
    (void)hipMemsetAsync(d_exp_counts, 0, sizeof(int32_t) * e_count, stream);
    hipLaunchKernelGGL(qwen4_moe_count_experts_kernel, dim3((TK + 255) / 256), dim3(256), 0, stream,
                       topk_ids, TK, e_start, e_count, d_exp_counts);
    hipLaunchKernelGGL(qwen4_moe_prefix_sum_kernel, dim3(1), dim3(1), 0, stream,
                       d_exp_counts, d_exp_offsets, d_exp_cursors, e_count);
    hipLaunchKernelGGL(qwen4_moe_scatter_route_kernel, dim3((TK + 255) / 256), dim3(256), 0, stream,
                       topk_ids, TK, e_start, e_count, d_exp_cursors, d_sorted_tk, d_tk_to_sorted);
    hipLaunchKernelGGL(qwen4_moe_gather_x_kernel, dim3(TK), dim3(256), 0, stream,
                       x, d_sorted_tk, d_exp_offsets, e_count, d_x_sorted, D, K);

    int ws = q4_host_warp_size();
    if (d_tile_buf && q4_host_is_gfx11_wmma() && !q4_rocm_force_scalar_moe() && (D & 15) == 0 && (inter & 15) == 0) {
        const bool packed = (D % 128) == 0 && (inter % 128) == 0 && q4_gfx1100_enabled("WARPGRID_Q4_WMMA_FAST");
        constexpr int kNW = 8;
        const int bm = packed ? 32 : 16;
        const int max_tiles = (TK + bm - 1) / bm + e_count;
        int32_t* d_num_tiles = d_tile_buf;
        int32_t* tile_expert = d_tile_buf + 1;
        int32_t* tile_m_off  = d_tile_buf + 1 + max_tiles;
        int32_t* tile_m_len  = d_tile_buf + 1 + 2 * max_tiles;
        hipLaunchKernelGGL(qwen4_moe_build_tiles_kernel, dim3(1), dim3(1), 0, stream,
                           d_exp_offsets, e_count, bm, d_num_tiles, tile_expert, tile_m_off, tile_m_len);
        if (packed) {
            hipLaunchKernelGGL(qwen4_moe_fp8_packed_wmma_gfx1100_kernel<true>,
                               dim3(inter / 128, max_tiles), dim3(256), 0, stream,
                               d_x_sorted, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                               w_gate, w_gate_sc, w_up, w_up_sc, act_buf, D, inter);
            hipLaunchKernelGGL(qwen4_moe_fp8_packed_wmma_gfx1100_kernel<false>,
                               dim3(D / 128, max_tiles), dim3(256), 0, stream,
                               act_buf, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                               w_down, w_down_sc, nullptr, nullptr, d_down_sorted, inter, D);
        } else {
            hipLaunchKernelGGL(qwen4_moe_fp8_gate_up_grouped_wmma_gfx11_kernel,
                               dim3((inter + 16 * kNW - 1) / (16 * kNW), max_tiles), dim3(32 * kNW), 0, stream,
                               d_x_sorted, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                               w_gate, w_gate_sc, w_up, w_up_sc, act_buf, D, inter);
            hipLaunchKernelGGL(qwen4_moe_fp8_down_grouped_wmma_gfx11_kernel,
                               dim3((D + 16 * kNW - 1) / (16 * kNW), max_tiles), dim3(32 * kNW), 0, stream,
                               act_buf, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                               w_down, w_down_sc, d_down_sorted, D, inter);
        }
    } else {
        int nwarps = 256 / ws;
        hipLaunchKernelGGL(qwen4_moe_fp8_gate_up_grouped_kernel, dim3(e_count, (inter + nwarps - 1) / nwarps), dim3(256), 0, stream,
                           d_x_sorted, d_exp_offsets, w_gate, w_gate_sc, w_up, w_up_sc, act_buf, D, inter);
        hipLaunchKernelGGL(qwen4_moe_fp8_down_grouped_kernel, dim3(e_count, (D + nwarps - 1) / nwarps), dim3(256), 0, stream,
                           act_buf, d_exp_offsets, w_down, w_down_sc, d_down_sorted, D, inter);
    }

    hipLaunchKernelGGL(qwen4_moe_scatter_add_kernel, dim3(T, (D + 255) / 256), dim3(256), 0, stream,
                       d_down_sorted, d_tk_to_sorted, topk_weights, out, T, D, K);
}

// ---------------------------------------------------------------------------
// 7c. Lean BM=4 Grouped Register-Tiled NVFP4 MoE for Batched Decode (T=8..128)
// ---------------------------------------------------------------------------
// Pre-swizzle NVFP4 weights [E, N, K/2] & scales [E, N, K/16] into wave64 16x16x32 MFMA paired-N layout:
// Interleaves N-tile pairs (2*p, 2*p+1) into uint2 (512B/wave64!) & uint16_t scales! (Requires N % 32 == 0)
__global__ void qwen4_swizzle_nvfp4_w_kernel(
    const uint32_t* __restrict__ w_in, uint4* __restrict__ w_out,
    int E, int N, int K) {
    int n_pairs = N >> 5;
    int num_k64 = K >> 6;
    int num_u32_row = K >> 3;
    int e = blockIdx.z;
    int np = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k64 * 64;
    if (idx >= total) return;
    int k64 = idx >> 6;
    int lane = idx & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int n0 = np * 32 + r;
    int n1 = n0 + 16;
    size_t col0 = (k64 << 3) + kgrp;
    size_t col1 = col0 + 4;
    size_t row0 = ((size_t)e * N + n0) * num_u32_row;
    size_t row1 = ((size_t)e * N + n1) * num_u32_row;
    w_out[((size_t)e * n_pairs + np) * total + idx] =
        make_uint4(w_in[row0 + col0], w_in[row1 + col0], w_in[row0 + col1], w_in[row1 + col1]);
}

__global__ void qwen4_swizzle_nvfp4_sc_kernel(
    const uint8_t* __restrict__ sc_in, uint32_t* __restrict__ sc_out,
    int E, int N, int K) {
    int n_pairs = N >> 5;
    int num_k64 = K >> 6;
    int num_k16 = K >> 4;
    int e = blockIdx.z;
    int np = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k64 * 32;
    if (idx >= total) return;
    int k64 = idx >> 5;
    int half = (idx >> 4) & 1; // kgrp >> 1 (0 or 1)
    int r = idx & 15;
    int n0 = np * 32 + r;
    int n1 = n0 + 16;
    int k16_0 = (k64 << 2) + half;
    int k16_1 = k16_0 + 2;
    uint8_t b00 = sc_in[((size_t)e * N + n0) * num_k16 + k16_0];
    uint8_t b10 = sc_in[((size_t)e * N + n1) * num_k16 + k16_0];
    uint8_t b01 = sc_in[((size_t)e * N + n0) * num_k16 + k16_1];
    uint8_t b11 = sc_in[((size_t)e * N + n1) * num_k16 + k16_1];
    if ((b00 & 0x7Fu) == 0x7Fu) b00 = 0;
    if ((b10 & 0x7Fu) == 0x7Fu) b10 = 0;
    if ((b01 & 0x7Fu) == 0x7Fu) b01 = 0;
    if ((b11 & 0x7Fu) == 0x7Fu) b11 = 0;
    uint32_t p0 = (uint32_t)b00 | ((uint32_t)b10 << 8);
    uint32_t p1 = (uint32_t)b01 | ((uint32_t)b11 << 8);
    sc_out[((size_t)e * n_pairs + np) * total + idx] = p0 | (p1 << 16);
}

void launch_qwen4_swizzle_nvfp4_mfma(
    const uint8_t* w_in, const uint8_t* sc_in,
    uint8_t* w_out, uint8_t* sc_out,
    int E, int N, int K, hipStream_t stream) {
    if (E <= 0 || N <= 0 || K <= 0 || (N & 31) != 0 || (K & 63) != 0) return;
    int n_pairs = N >> 5;
    int total_w = (K >> 6) * 64;
    int total_sc = (K >> 6) * 32;
    hipLaunchKernelGGL(qwen4_swizzle_nvfp4_w_kernel, dim3((total_w + 255) / 256, n_pairs, E), dim3(256), 0, stream,
                       reinterpret_cast<const uint32_t*>(w_in), reinterpret_cast<uint4*>(w_out), E, N, K);
    hipLaunchKernelGGL(qwen4_swizzle_nvfp4_sc_kernel, dim3((total_sc + 255) / 256, n_pairs, E), dim3(256), 0, stream,
                       sc_in, reinterpret_cast<uint32_t*>(sc_out), E, N, K);
}

__global__ void qwen4_swizzle_nvfp4_wgu_kernel(
    const uint32_t* __restrict__ wg_in, const uint32_t* __restrict__ wu_in,
    uint4* __restrict__ wgu_out, int E, int N, int K) {
    int n_tiles = N >> 4;
    int num_k64 = K >> 6;
    int num_u32_row = K >> 3;
    int e = blockIdx.z;
    int nt = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k64 * 64;
    if (idx >= total) return;
    int k64 = idx >> 6;
    int lane = idx & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int n = nt * 16 + r;
    size_t src0 = ((size_t)e * N + n) * num_u32_row + (k64 << 3) + kgrp;
    size_t src1 = src0 + 4;
    wgu_out[((size_t)e * n_tiles + nt) * total + idx] =
        make_uint4(wg_in[src0], wu_in[src0], wg_in[src1], wu_in[src1]);
}

__global__ void qwen4_swizzle_nvfp4_sgu_kernel(
    const uint8_t* __restrict__ sg_in, const uint8_t* __restrict__ su_in,
    uint32_t* __restrict__ sgu_out, int E, int N, int K) {
    int n_tiles = N >> 4;
    int num_k64 = K >> 6;
    int num_k16 = K >> 4;
    int e = blockIdx.z;
    int nt = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k64 * 32;
    if (idx >= total) return;
    int k64 = idx >> 5;
    int half = (idx >> 4) & 1;
    int r = idx & 15;
    int n = nt * 16 + r;
    size_t src0 = ((size_t)e * N + n) * num_k16 + (k64 << 2) + half;
    size_t src1 = src0 + 2;
    uint8_t bg0 = sg_in[src0], bu0 = su_in[src0];
    uint8_t bg1 = sg_in[src1], bu1 = su_in[src1];
    if ((bg0 & 0x7Fu) == 0x7Fu) bg0 = 0;
    if ((bu0 & 0x7Fu) == 0x7Fu) bu0 = 0;
    if ((bg1 & 0x7Fu) == 0x7Fu) bg1 = 0;
    if ((bu1 & 0x7Fu) == 0x7Fu) bu1 = 0;
    uint32_t p0 = (uint32_t)bg0 | ((uint32_t)bu0 << 8);
    uint32_t p1 = (uint32_t)bg1 | ((uint32_t)bu1 << 8);
    sgu_out[((size_t)e * n_tiles + nt) * total + idx] = p0 | (p1 << 16);
}

void launch_qwen4_swizzle_nvfp4_gu_mfma(
    const uint8_t* wg_in, const uint8_t* sg_in,
    const uint8_t* wu_in, const uint8_t* su_in,
    uint8_t* wgu_out, uint8_t* sgu_out,
    int E, int N, int K, hipStream_t stream) {
    if (E <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return;
    int n_tiles = N >> 4;
    int total_w = (K >> 6) * 64;
    int total_sc = (K >> 6) * 32;
    hipLaunchKernelGGL(qwen4_swizzle_nvfp4_wgu_kernel, dim3((total_w + 255) / 256, n_tiles, E), dim3(256), 0, stream,
                       reinterpret_cast<const uint32_t*>(wg_in), reinterpret_cast<const uint32_t*>(wu_in),
                       reinterpret_cast<uint4*>(wgu_out), E, N, K);
    hipLaunchKernelGGL(qwen4_swizzle_nvfp4_sgu_kernel, dim3((total_sc + 255) / 256, n_tiles, E), dim3(256), 0, stream,
                       sg_in, su_in, reinterpret_cast<uint32_t*>(sgu_out), E, N, K);
}

// Single-block fused count + prefix-sum + scatter + BM=16 tile builder (zero hipMemset, zero gather_x!)
__global__ void qwen4_moe_route_and_tiles_bm16_kernel(
    const int32_t* __restrict__ topk_ids,
    int TK, int e_start, int e_count,
    int32_t* __restrict__ offsets,
    int32_t* __restrict__ sorted_tk,
    int32_t* __restrict__ tk_to_sorted,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_off,
    int32_t* __restrict__ tile_m_len) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[257];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_toff[256];

    int tid = threadIdx.x;
    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < TK; i += 256) {
        int el = topk_ids[i] - e_start;
        if (el >= 0 && el < e_count) atomicAdd(&s_cnt[el], 1);
    }
    __syncthreads();

    // Parallel 4-wave64 prefix sum over 256 experts (replaces 256-iter serial tid==0 loop!)
    int c_val = (tid < e_count) ? s_cnt[tid] : 0;
    int t_val = (c_val + 15) >> 4;
    int wid = tid >> 6;
    int lane = tid & 63;
    int c_scan = c_val;
    int t_scan = t_val;
    #pragma unroll
    for (int d = 1; d < 64; d <<= 1) {
        int nc = __shfl_up(c_scan, d, 64);
        int nt = __shfl_up(t_scan, d, 64);
        if (lane >= d) { c_scan += nc; t_scan += nt; }
    }
    __shared__ int32_t s_wsum_c[4];
    __shared__ int32_t s_wsum_t[4];
    if (lane == 63) {
        s_wsum_c[wid] = c_scan;
        s_wsum_t[wid] = t_scan;
    }
    __syncthreads();
    int c_base = 0, t_base = 0;
    if (wid >= 1) { c_base += s_wsum_c[0]; t_base += s_wsum_t[0]; }
    if (wid >= 2) { c_base += s_wsum_c[1]; t_base += s_wsum_t[1]; }
    if (wid >= 3) { c_base += s_wsum_c[2]; t_base += s_wsum_t[2]; }
    int c_excl = c_base + c_scan - c_val;
    int t_excl = t_base + t_scan - t_val;
    if (tid < e_count) {
        s_off[tid] = c_excl;
        s_cur[tid] = c_excl;
        offsets[tid] = c_excl;
        s_toff[tid] = t_excl;
    }
    if (tid == e_count - 1) {
        int tot_c = c_base + c_scan;
        int tot_t = t_base + t_scan;
        s_off[e_count] = tot_c;
        offsets[e_count] = tot_c;
        *d_num_tiles = tot_t;
    }
    __syncthreads();

    for (int tk = tid; tk < TK; tk += 256) {
        int el = topk_ids[tk] - e_start;
        if (el >= 0 && el < e_count) {
            int pos = atomicAdd(&s_cur[el], 1);
            sorted_tk[pos] = tk;
            tk_to_sorted[tk] = pos;
        } else {
            tk_to_sorted[tk] = -1;
        }
    }

    if (tid < e_count) {
        int c = s_cnt[tid];
        if (c > 0) {
            int base_off = s_off[tid];
            int tbase = s_toff[tid];
            int nt = (c + 15) >> 4;
            for (int k = 0; k < nt; ++k) {
                int m_off = base_off + (k << 4);
                int m_len = c - (k << 4);
                if (m_len > 16) m_len = 16;
                tile_expert[tbase + k] = tid;
                tile_m_off[tbase + k] = m_off;
                tile_m_len[tbase + k] = m_len;
            }
        }
    }
}

// ZERO-LOOP-BARRIER, 100%-COALESCED gfx950 Direct-Register 16x16x32 BF16 MFMA grouped NVFP4 gate+up kernel!
// Reads interleaved uint2 {wg, wu} (512B/wave64!) & uint16_t {sg, su}, 4-wave split-K, 1 N-tile (16 rows)/block!
__global__ void qwen4_moe_nvfp4_gate_up_direct_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const uint8_t* __restrict__ w_gu_swz, const uint8_t* __restrict__ w_gu_sc_swz,
    const float* __restrict__ w_gate_gs, const float* __restrict__ w_up_gs,
    __hip_bfloat16* __restrict__ act_sorted,
    int D, int inter, int K) {
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int e     = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid  = threadIdx.x;     // 0..255 (4 wave64s splitting K)
    int wid  = tid >> 6;        // 0..3
    int lane = tid & 63;        // 0..63
    int r    = lane & 15;       // 0..15
    int kgrp = lane >> 4;       // 0..3

    int tok = (r < m_len) ? (sorted_tk[m_off + r] / K) : -1;
    const __hip_bfloat16* x_row = (tok >= 0) ? (x + (size_t)tok * D) : nullptr;

    int n_tiles_tot = inter >> 4;
    int nt = blockIdx.x;
    if (nt >= n_tiles_tot) return;

    int num_k64 = D >> 6;
    size_t w_tile_u4 = (size_t)num_k64 * 64;
    size_t sc_tile_u32 = (size_t)num_k64 * 32;

    const q4_u32x4_t* wgu = reinterpret_cast<const q4_u32x4_t*>(w_gu_swz) + ((size_t)e * n_tiles_tot + nt) * w_tile_u4 + lane;
    const uint32_t* sgu = reinterpret_cast<const uint32_t*>(w_gu_sc_swz) + ((size_t)e * n_tiles_tot + nt) * sc_tile_u32 + ((kgrp >> 1) * 16 + r);

    q4_f32x4_t acc_g = {0.f, 0.f, 0.f, 0.f}, acc_u = {0.f, 0.f, 0.f, 0.f};

    int k_per_w = (num_k64 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k64) k_end = num_k64;
    if (k_start < k_end) {
        int k_elem0 = (k_start << 6) + (kgrp << 3);
        q4_bf16x8_t x0_cur = x_row ? *reinterpret_cast<const q4_bf16x8_t*>(x_row + k_elem0)
                                   : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        q4_bf16x8_t x1_cur = x_row ? *reinterpret_cast<const q4_bf16x8_t*>(x_row + k_elem0 + 32)
                                   : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        q4_u32x4_t w128_cur = __builtin_nontemporal_load(wgu + k_start * 64);
        uint32_t spk_cur = __builtin_nontemporal_load(sgu + k_start * 32);

        for (int k64 = k_start; k64 < k_end; ++k64) {
            q4_bf16x8_t x0_nxt = {0, 0, 0, 0, 0, 0, 0, 0};
            q4_bf16x8_t x1_nxt = {0, 0, 0, 0, 0, 0, 0, 0};
            q4_u32x4_t w128_nxt = {0, 0, 0, 0};
            uint32_t spk_nxt = 0;
            if (k64 + 1 < k_end) {
                int k_elem_n = ((k64 + 1) << 6) + (kgrp << 3);
                x0_nxt = x_row ? *reinterpret_cast<const q4_bf16x8_t*>(x_row + k_elem_n)
                               : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                x1_nxt = x_row ? *reinterpret_cast<const q4_bf16x8_t*>(x_row + k_elem_n + 32)
                               : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                w128_nxt = __builtin_nontemporal_load(wgu + (k64 + 1) * 64);
                spk_nxt = __builtin_nontemporal_load(sgu + (k64 + 1) * 32);
            }
            uint4 bg0 = q4_nvfp4_8_to_bf16x8_u4(w128_cur[0], __builtin_amdgcn_cvt_f32_fp8(spk_cur & 0xFFu, 0));
            uint4 bu0 = q4_nvfp4_8_to_bf16x8_u4(w128_cur[1], __builtin_amdgcn_cvt_f32_fp8((spk_cur >> 8) & 0xFFu, 0));
            acc_g = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x0_cur, *reinterpret_cast<const q4_bf16x8_t*>(&bg0), acc_g, 0, 0, 0);
            acc_u = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x0_cur, *reinterpret_cast<const q4_bf16x8_t*>(&bu0), acc_u, 0, 0, 0);
            uint4 bg1 = q4_nvfp4_8_to_bf16x8_u4(w128_cur[2], __builtin_amdgcn_cvt_f32_fp8((spk_cur >> 16) & 0xFFu, 0));
            uint4 bu1 = q4_nvfp4_8_to_bf16x8_u4(w128_cur[3], __builtin_amdgcn_cvt_f32_fp8(spk_cur >> 24, 0));
            acc_g = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x1_cur, *reinterpret_cast<const q4_bf16x8_t*>(&bg1), acc_g, 0, 0, 0);
            acc_u = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x1_cur, *reinterpret_cast<const q4_bf16x8_t*>(&bu1), acc_u, 0, 0, 0);
            x0_cur = x0_nxt; x1_cur = x1_nxt;
            w128_cur = w128_nxt;
            spk_cur = spk_nxt;
        }
    }

    __shared__ float s_g[4][256];
    __shared__ float s_u[4][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_g[wid][lane * 4 + i] = acc_g[i];
        s_u[wid][lane * 4 + i] = acc_u[i];
    }
    __syncthreads();
    int m_loc = kgrp * 4 + wid;
    if (m_loc < m_len) {
        float gs_g = w_gate_gs[e];
        float gs_u = w_up_gs[e];
        int n0 = nt * 16 + r;
        int idx = lane * 4 + wid;
        float ag = (s_g[0][idx] + s_g[1][idx] + s_g[2][idx] + s_g[3][idx]) * gs_g;
        float au = (s_u[0][idx] + s_u[1][idx] + s_u[2][idx] + s_u[3][idx]) * gs_u;
        act_sorted[(size_t)(m_off + m_loc) * inter + n0] = __float2bfloat16(q4_silu(ag) * au);
    }
#endif
}

// ZERO-LOOP-BARRIER, 100%-COALESCED gfx950 Direct-Register 16x16x32 BF16 MFMA grouped NVFP4 down kernel!
// Reads interleaved uint2 {wd0, wd1} (512B/wave64!) & uint16_t {sc0, sc1}, 4-wave split-K + 4-wave parallel epilogue!
__global__ void qwen4_moe_nvfp4_down_direct_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_sorted,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const uint8_t* __restrict__ w_down_swz, const uint8_t* __restrict__ w_down_sc_swz, const float* __restrict__ w_down_gs,
    __hip_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int e     = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid  = threadIdx.x;     // 0..255 (4 wave64s splitting K)
    int wid  = tid >> 6;        // 0..3
    int lane = tid & 63;        // 0..63
    int r    = lane & 15;       // 0..15
    int kgrp = lane >> 4;       // 0..3

    int n_pairs = D >> 5;
    int np = blockIdx.x;
    if (np >= n_pairs) return;

    const __hip_bfloat16* a_row = (r < m_len) ? (act_sorted + (size_t)(m_off + r) * inter) : nullptr;

    int num_k64 = inter >> 6;
    size_t w_tile_u4 = (size_t)num_k64 * 64;
    size_t sc_tile_u32 = (size_t)num_k64 * 32;

    const q4_u32x4_t* wd = reinterpret_cast<const q4_u32x4_t*>(w_down_swz) + ((size_t)e * n_pairs + np) * w_tile_u4 + lane;
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(w_down_sc_swz) + ((size_t)e * n_pairs + np) * sc_tile_u32 + ((kgrp >> 1) * 16 + r);

    q4_f32x4_t acc0 = {0.f, 0.f, 0.f, 0.f};
    q4_f32x4_t acc1 = {0.f, 0.f, 0.f, 0.f};

    int k_per_w = (num_k64 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k64) k_end = num_k64;
    if (k_start < k_end) {
        int k_elem0 = (k_start << 6) + (kgrp << 3);
        q4_bf16x8_t a0_cur = a_row ? *reinterpret_cast<const q4_bf16x8_t*>(a_row + k_elem0)
                                   : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        q4_bf16x8_t a1_cur = a_row ? *reinterpret_cast<const q4_bf16x8_t*>(a_row + k_elem0 + 32)
                                   : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        q4_u32x4_t w128_cur = __builtin_nontemporal_load(wd + k_start * 64);
        uint32_t spk_cur = __builtin_nontemporal_load(sc + k_start * 32);

        for (int k64 = k_start; k64 < k_end; ++k64) {
            q4_bf16x8_t a0_nxt = {0, 0, 0, 0, 0, 0, 0, 0};
            q4_bf16x8_t a1_nxt = {0, 0, 0, 0, 0, 0, 0, 0};
            q4_u32x4_t w128_nxt = {0, 0, 0, 0};
            uint32_t spk_nxt = 0;
            if (k64 + 1 < k_end) {
                int k_elem_n = ((k64 + 1) << 6) + (kgrp << 3);
                a0_nxt = a_row ? *reinterpret_cast<const q4_bf16x8_t*>(a_row + k_elem_n)
                               : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                a1_nxt = a_row ? *reinterpret_cast<const q4_bf16x8_t*>(a_row + k_elem_n + 32)
                               : q4_bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                w128_nxt = __builtin_nontemporal_load(wd + (k64 + 1) * 64);
                spk_nxt = __builtin_nontemporal_load(sc + (k64 + 1) * 32);
            }
            uint4 bd0 = q4_nvfp4_8_to_bf16x8_u4(w128_cur[0], __builtin_amdgcn_cvt_f32_fp8(spk_cur & 0xFFu, 0));
            uint4 bd1 = q4_nvfp4_8_to_bf16x8_u4(w128_cur[1], __builtin_amdgcn_cvt_f32_fp8((spk_cur >> 8) & 0xFFu, 0));
            acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a0_cur, *reinterpret_cast<const q4_bf16x8_t*>(&bd0), acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a0_cur, *reinterpret_cast<const q4_bf16x8_t*>(&bd1), acc1, 0, 0, 0);
            uint4 bd2 = q4_nvfp4_8_to_bf16x8_u4(w128_cur[2], __builtin_amdgcn_cvt_f32_fp8((spk_cur >> 16) & 0xFFu, 0));
            uint4 bd3 = q4_nvfp4_8_to_bf16x8_u4(w128_cur[3], __builtin_amdgcn_cvt_f32_fp8(spk_cur >> 24, 0));
            acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a1_cur, *reinterpret_cast<const q4_bf16x8_t*>(&bd2), acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a1_cur, *reinterpret_cast<const q4_bf16x8_t*>(&bd3), acc1, 0, 0, 0);
            a0_cur = a0_nxt; a1_cur = a1_nxt;
            w128_cur = w128_nxt;
            spk_cur = spk_nxt;
        }
    }

    __shared__ float s_d0[4][256];
    __shared__ float s_d1[4][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_d0[wid][lane * 4 + i] = acc0[i];
        s_d1[wid][lane * 4 + i] = acc1[i];
    }
    __syncthreads();

    int m_loc = kgrp * 4 + wid;
    if (m_loc < m_len) {
        float gs_d = w_down_gs[e];
        int n0 = np * 32 + r;
        int n1 = n0 + 16;
        int idx = lane * 4 + wid;
        down_sorted[(size_t)(m_off + m_loc) * D + n0] =
            __float2bfloat16((s_d0[0][idx] + s_d0[1][idx] + s_d0[2][idx] + s_d0[3][idx]) * gs_d);
        down_sorted[(size_t)(m_off + m_loc) * D + n1] =
            __float2bfloat16((s_d1[0][idx] + s_d1[1][idx] + s_d1[2][idx] + s_d1[3][idx]) * gs_d);
    }
#endif
}

// Fused gfx950 MFMA shared_down + sigmoid(shared_glogit) + routed down_sorted scatter + HC inject!
__global__ void qwen4_moe_scatter_shared_down_hc_inject_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ tk_to_sorted,
    const float* __restrict__ topk_weights,
    const __hip_bfloat16* __restrict__ shared_act,
    const __hip_bfloat16* __restrict__ shared_down_swz,
    const __hip_bfloat16* __restrict__ shared_glogit,
    __hip_bfloat16* __restrict__ out_or_null,
    __hip_bfloat16* __restrict__ hyper_inout,
    const __hip_bfloat16* __restrict__ hc_inj_logits,
    int hc_count, int T, int D, int sh_inter, int K) {
#if defined(__gfx950__)
    int nt = blockIdx.x;
    int mt = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int m_row = mt * 16 + r;
    const __hip_bfloat16* a_row = (m_row < T) ? (shared_act + (size_t)m_row * sh_inter) : nullptr;

    int num_k32 = sh_inter >> 5;
    size_t tile_u4 = (size_t)num_k32 * 64;
    const uint4* w_ptr = reinterpret_cast<const uint4*>(shared_down_swz) + (size_t)nt * tile_u4 + lane;

    int k_per_w = (num_k32 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k32) k_end = num_k32;

    q4_f32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    for (int k32 = k_start; k32 < k_end; ++k32) {
        q4_bf16x8_t a_reg;
        if (a_row) {
            a_reg = *reinterpret_cast<const q4_bf16x8_t*>(a_row + (k32 << 5) + (kgrp << 3));
        } else {
            a_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        }
        uint4 wv = w_ptr[k32 * 64];
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_reg, *reinterpret_cast<const q4_bf16x8_t*>(&wv), acc, 0, 0, 0);
    }

    __shared__ float s_sh[4][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_sh[wid][lane * 4 + i] = acc[i];
    __syncthreads();

    int t = mt * 16 + kgrp * 4 + wid;
    if (t < T) {
        int d = nt * 16 + r;
        int idx = lane * 4 + wid;
        float sh_val = s_sh[0][idx] + s_sh[1][idx] + s_sh[2][idx] + s_sh[3][idx];
        float sh_bf = __bfloat162float(__float2bfloat16(sh_val));
        float g = q4_sigmoid(__bfloat162float(shared_glogit[t]));
        float sum = g * sh_bf;
        for (int k = 0; k < K; ++k) {
            int tk = t * K + k;
            int s = tk_to_sorted[tk];
            if (s >= 0) {
                sum = fmaf(topk_weights[tk], __bfloat162float(down_sorted[(size_t)s * D + d]), sum);
            }
        }
        __hip_bfloat16 sub_bf16 = __float2bfloat16(sum);
        float sub_val = __bfloat162float(sub_bf16);
        if (out_or_null) {
            out_or_null[(size_t)t * D + d] = sub_bf16;
        }
        if (hyper_inout && hc_inj_logits && hc_count > 0) {
            float inv_hc = 1.0f / (float)hc_count;
            for (int s = 0; s < hc_count; ++s) {
                float w_inj = 2.0f * q4_sigmoid(__bfloat162float(hc_inj_logits[(size_t)t * hc_count + s]) * inv_hc);
                size_t h_idx = (size_t)(t * hc_count + s) * D + d;
                float h = __bfloat162float(hyper_inout[h_idx]);
                hyper_inout[h_idx] = __float2bfloat16(fmaf(w_inj, sub_val, h));
            }
        }
    }
#endif
}

__global__ void qwen4_moe_scatter_shared_hc_inject_kernel(
    const __hip_bfloat16* __restrict__ down_sorted,
    const int32_t* __restrict__ tk_to_sorted,
    const float* __restrict__ topk_weights,
    const __hip_bfloat16* __restrict__ shared_out,
    const __hip_bfloat16* __restrict__ shared_glogit,
    __hip_bfloat16* __restrict__ out_or_null,
    __hip_bfloat16* __restrict__ hyper_inout,
    const __hip_bfloat16* __restrict__ hc_inj_logits,
    int hc_count, int T, int D, int K) {
    int t = blockIdx.x;
    int d8 = (blockIdx.y * blockDim.x + threadIdx.x) * 8;
    if (t >= T || d8 >= D) return;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int s = tk_to_sorted[tk];
        if (s >= 0) {
            float w = topk_weights[tk];
            uint4 dv = *reinterpret_cast<const uint4*>(down_sorted + (size_t)s * D + d8);
            float2 d0 = q4_bf16x2_u32_to_f32x2(dv.x);
            float2 d1 = q4_bf16x2_u32_to_f32x2(dv.y);
            float2 d2 = q4_bf16x2_u32_to_f32x2(dv.z);
            float2 d3 = q4_bf16x2_u32_to_f32x2(dv.w);
            acc[0] = fmaf(w, d0.x, acc[0]); acc[1] = fmaf(w, d0.y, acc[1]);
            acc[2] = fmaf(w, d1.x, acc[2]); acc[3] = fmaf(w, d1.y, acc[3]);
            acc[4] = fmaf(w, d2.x, acc[4]); acc[5] = fmaf(w, d2.y, acc[5]);
            acc[6] = fmaf(w, d3.x, acc[6]); acc[7] = fmaf(w, d3.y, acc[7]);
        }
    }
    if (shared_out && shared_glogit) {
        float g = q4_sigmoid(__bfloat162float(shared_glogit[t]));
        uint4 sv = *reinterpret_cast<const uint4*>(shared_out + (size_t)t * D + d8);
        float2 s0 = q4_bf16x2_u32_to_f32x2(sv.x);
        float2 s1 = q4_bf16x2_u32_to_f32x2(sv.y);
        float2 s2 = q4_bf16x2_u32_to_f32x2(sv.z);
        float2 s3 = q4_bf16x2_u32_to_f32x2(sv.w);
        acc[0] = fmaf(g, s0.x, acc[0]); acc[1] = fmaf(g, s0.y, acc[1]);
        acc[2] = fmaf(g, s1.x, acc[2]); acc[3] = fmaf(g, s1.y, acc[3]);
        acc[4] = fmaf(g, s2.x, acc[4]); acc[5] = fmaf(g, s2.y, acc[5]);
        acc[6] = fmaf(g, s3.x, acc[6]); acc[7] = fmaf(g, s3.y, acc[7]);
    }
    uint4 sub_u4;
    sub_u4.x = q4_f32x2_to_bf16x2_u32(acc[0], acc[1]);
    sub_u4.y = q4_f32x2_to_bf16x2_u32(acc[2], acc[3]);
    sub_u4.z = q4_f32x2_to_bf16x2_u32(acc[4], acc[5]);
    sub_u4.w = q4_f32x2_to_bf16x2_u32(acc[6], acc[7]);
    if (out_or_null) {
        *reinterpret_cast<uint4*>(out_or_null + (size_t)t * D + d8) = sub_u4;
    }
    if (hyper_inout && hc_inj_logits && hc_count > 0) {
        float2 b0 = q4_bf16x2_u32_to_f32x2(sub_u4.x);
        float2 b1 = q4_bf16x2_u32_to_f32x2(sub_u4.y);
        float2 b2 = q4_bf16x2_u32_to_f32x2(sub_u4.z);
        float2 b3 = q4_bf16x2_u32_to_f32x2(sub_u4.w);
        float inv_hc = 1.0f / (float)hc_count;
        for (int s = 0; s < hc_count; ++s) {
            float w_inj = 2.0f * q4_sigmoid(__bfloat162float(hc_inj_logits[(size_t)t * hc_count + s]) * inv_hc);
            __hip_bfloat16* hp = hyper_inout + (size_t)(t * hc_count + s) * D + d8;
            uint4 hv = *reinterpret_cast<const uint4*>(hp);
            float2 h0 = q4_bf16x2_u32_to_f32x2(hv.x);
            float2 h1 = q4_bf16x2_u32_to_f32x2(hv.y);
            float2 h2 = q4_bf16x2_u32_to_f32x2(hv.z);
            float2 h3 = q4_bf16x2_u32_to_f32x2(hv.w);
            uint4 ov;
            ov.x = q4_f32x2_to_bf16x2_u32(fmaf(w_inj, b0.x, h0.x), fmaf(w_inj, b0.y, h0.y));
            ov.y = q4_f32x2_to_bf16x2_u32(fmaf(w_inj, b1.x, h1.x), fmaf(w_inj, b1.y, h1.y));
            ov.z = q4_f32x2_to_bf16x2_u32(fmaf(w_inj, b2.x, h2.x), fmaf(w_inj, b2.y, h2.y));
            ov.w = q4_f32x2_to_bf16x2_u32(fmaf(w_inj, b3.x, h3.x), fmaf(w_inj, b3.y, h3.y));
            *reinterpret_cast<uint4*>(hp) = ov;
        }
    }
}

void launch_qwen4_moe_nvfp4_grouped_bm16(
    const __hip_bfloat16* x,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gu_swz, const uint8_t* w_gu_sc_swz, const float* w_gate_gs, const float* w_up_gs,
    const uint8_t* w_down, const uint8_t* w_down_sc, const float* w_down_gs,
    int32_t* d_exp_offsets, int32_t* d_sorted_tk, int32_t* d_tk_to_sorted, int32_t* d_tile_buf,
    __hip_bfloat16* act_buf, __hip_bfloat16* d_down_sorted, __hip_bfloat16* out_or_null,
    const __hip_bfloat16* shared_out, const __hip_bfloat16* shared_glogit,
    __hip_bfloat16* hyper_inout, const __hip_bfloat16* hc_inj_logits, int hc_count,
    int T, int E, int D, int inter, int K, hipStream_t stream,
    int e_start, int e_count,
    const __hip_bfloat16* shared_act, const __hip_bfloat16* shared_down_swz, int sh_inter) {
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    int TK = T * K;
    int max_tiles = (TK < e_count + (TK >> 4)) ? TK : (e_count + (TK >> 4));
    int32_t* d_num_tiles = d_tile_buf;
    int32_t* tile_expert = d_tile_buf + 1;
    int32_t* tile_m_off  = d_tile_buf + 1 + max_tiles;
    int32_t* tile_m_len  = d_tile_buf + 1 + 2 * max_tiles;

    // Defense in depth: the *_gfx950_kernel bodies are #if __gfx950__
    // (empty on other archs -> silent no-write). Callers must gate on
    // swizzled weights, but never trust that alone.
    if (!q4_host_is_gfx950()) {
        throw std::runtime_error("launch_qwen4_moe_nvfp4_grouped_bm16: gfx950-only MFMA kernels, unsupported on this architecture");
    }

    hipLaunchKernelGGL(qwen4_moe_route_and_tiles_bm16_kernel, dim3(1), dim3(256), 0, stream,
                       topk_ids, TK, e_start, e_count, d_exp_offsets, d_sorted_tk, d_tk_to_sorted,
                       d_num_tiles, tile_expert, tile_m_off, tile_m_len);
    hipLaunchKernelGGL(qwen4_moe_nvfp4_gate_up_direct_mfma_gfx950_kernel,
                       dim3((inter + 15) / 16, max_tiles), dim3(256), 0, stream,
                       x, d_sorted_tk, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                       w_gu_swz, w_gu_sc_swz, w_gate_gs, w_up_gs,
                       act_buf, D, inter, K);
    hipLaunchKernelGGL(qwen4_moe_nvfp4_down_direct_mfma_gfx950_kernel,
                       dim3((D + 31) / 32, max_tiles), dim3(256), 0, stream,
                       act_buf, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                       w_down, w_down_sc, w_down_gs, d_down_sorted, D, inter);
    if (shared_act && shared_down_swz && shared_glogit && (D % 16) == 0 && (sh_inter % 32) == 0) {
        hipLaunchKernelGGL(qwen4_moe_scatter_shared_down_hc_inject_mfma_gfx950_kernel,
                           dim3(D >> 4, (T + 15) >> 4), dim3(256), 0, stream,
                           d_down_sorted, d_tk_to_sorted, topk_weights,
                           shared_act, shared_down_swz, shared_glogit, out_or_null,
                           hyper_inout, hc_inj_logits, hc_count, T, D, sh_inter, K);
    } else {
        hipLaunchKernelGGL(qwen4_moe_scatter_shared_hc_inject_kernel,
                           dim3(T, (D + 2047) / 2048), dim3(256), 0, stream,
                           d_down_sorted, d_tk_to_sorted, topk_weights,
                           shared_out, shared_glogit, out_or_null,
                           hyper_inout, hc_inj_logits, hc_count, T, D, K);
    }
}

// ---------------------------------------------------------------------------
// gfx950 FP8xNVFP4 16x16x128 MFMA Grouped MoE (--fast-fp8, 1.5x faster!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint8_t q4_f32_to_ue8m0_ceil(float v) {
    if (v <= 0.0f) return 127u;
    uint32_t u = __float_as_uint(v);
    uint32_t exp = (u >> 23) & 0xFFu;
    if (u & 0x7FFFFFu) exp += 1u;
    return (exp > 254u) ? 254u : (uint8_t)exp;
}
__device__ __forceinline__ float q4_ue8m0_inv_f32(uint8_t e) {
    uint32_t inv_e = (e >= 254u) ? 1u : (254u - (uint32_t)e);
    return __uint_as_float(inv_e << 23);
}
__device__ __forceinline__ uint2 q4_nvfp4_8_to_fp8x8_u2(uint32_t w8, float sc) {
#if defined(__gfx950__)
    typedef float f32x2_t __attribute__((ext_vector_type(2)));
    f32x2_t a0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w8, 1.0f, 0);
    f32x2_t a1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w8, 1.0f, 1);
    f32x2_t a2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w8, 1.0f, 2);
    f32x2_t a3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w8, 1.0f, 3);
    uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(a0[0] * sc, a0[1] * sc, 0, false);
    p0 = __builtin_amdgcn_cvt_pk_fp8_f32(a1[0] * sc, a1[1] * sc, p0, true);
    uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(a2[0] * sc, a2[1] * sc, 0, false);
    p1 = __builtin_amdgcn_cvt_pk_fp8_f32(a3[0] * sc, a3[1] * sc, p1, true);
    return make_uint2(p0, p1);
#else
    (void)w8; (void)sc;
    return make_uint2(0, 0);
#endif
}

__global__ void qwen4_cast_bf16_to_fp8_e4m3_kernel(
    const __hip_bfloat16* __restrict__ src, uint8_t* __restrict__ dst, size_t n) {
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 8 <= n) {
        uint4 v = *reinterpret_cast<const uint4*>(src + idx);
        float2 f0 = q4_bf16x2_u32_to_f32x2(v.x);
        float2 f1 = q4_bf16x2_u32_to_f32x2(v.y);
        float2 f2 = q4_bf16x2_u32_to_f32x2(v.z);
        float2 f3 = q4_bf16x2_u32_to_f32x2(v.w);
        uint2 o;
        o.x = q4_f32x4_to_fp8x4_u32(f0.x, f0.y, f1.x, f1.y);
        o.y = q4_f32x4_to_fp8x4_u32(f2.x, f2.y, f3.x, f3.y);
        *reinterpret_cast<uint2*>(dst + idx) = o;
    } else {
        for (size_t i = idx; i < n; ++i) {
            dst[i] = q4_f32_to_fp8_e4m3(__bfloat162float(src[i]));
        }
    }
}

__global__ void qwen4_swizzle_nvfp4_gu_k128_mfma_kernel(
    const uint8_t* __restrict__ wg_in, const uint8_t* __restrict__ sg_in,
    const uint8_t* __restrict__ wu_in, const uint8_t* __restrict__ su_in,
    uint8_t* __restrict__ wgu_out, uint8_t* __restrict__ sgu_out,
    int N, int K) {
    int nt = blockIdx.x;
    int k128 = blockIdx.y;
    int e = blockIdx.z;
    int lane = threadIdx.x; // 0..63
    int r = lane & 15;
    int kgrp = lane >> 4;
    int row = nt * 16 + r;
    int n_tiles = N >> 4;
    int num_k128 = K >> 7;
    size_t w_off = ((size_t)e * N + row) * (K >> 1) + (size_t)k128 * 64 + (size_t)kgrp * 16;
    size_t s_off = ((size_t)e * N + row) * (K >> 4) + (size_t)k128 * 8 + (size_t)kgrp * 2;
    q4_u32x4_t wg = *reinterpret_cast<const q4_u32x4_t*>(wg_in + w_off);
    q4_u32x4_t wu = *reinterpret_cast<const q4_u32x4_t*>(wu_in + w_off);
    uint32_t spk = (uint32_t)sg_in[s_off]
                 | ((uint32_t)sg_in[s_off + 1] << 8)
                 | ((uint32_t)su_in[s_off] << 16)
                 | ((uint32_t)su_in[s_off + 1] << 24);
    size_t tile_idx = ((size_t)e * n_tiles + nt) * num_k128 + k128;
    q4_u32x4_t* wdst = reinterpret_cast<q4_u32x4_t*>(wgu_out) + tile_idx * 128 + lane;
    wdst[0]  = wg;
    wdst[64] = wu;
    reinterpret_cast<uint32_t*>(sgu_out)[tile_idx * 64 + lane] = spk;
}

__global__ void qwen4_swizzle_nvfp4_dn_k128_mfma_kernel(
    const uint8_t* __restrict__ w_in, const uint8_t* __restrict__ sc_in,
    uint8_t* __restrict__ w_out, uint8_t* __restrict__ sc_out,
    int N, int K) {
    int np = blockIdx.x;
    int k128 = blockIdx.y;
    int e = blockIdx.z;
    int lane = threadIdx.x; // 0..63
    int r = lane & 15;
    int kgrp = lane >> 4;
    int row0 = np * 32 + r;
    int row1 = row0 + 16;
    int n_pairs = N >> 5;
    int num_k128 = K >> 7;
    size_t w_off0 = ((size_t)e * N + row0) * (K >> 1) + (size_t)k128 * 64 + (size_t)kgrp * 16;
    size_t w_off1 = ((size_t)e * N + row1) * (K >> 1) + (size_t)k128 * 64 + (size_t)kgrp * 16;
    size_t s_off0 = ((size_t)e * N + row0) * (K >> 4) + (size_t)k128 * 8 + (size_t)kgrp * 2;
    size_t s_off1 = ((size_t)e * N + row1) * (K >> 4) + (size_t)k128 * 8 + (size_t)kgrp * 2;
    q4_u32x4_t w0 = *reinterpret_cast<const q4_u32x4_t*>(w_in + w_off0);
    q4_u32x4_t w1 = *reinterpret_cast<const q4_u32x4_t*>(w_in + w_off1);
    uint32_t spk = (uint32_t)sc_in[s_off0]
                 | ((uint32_t)sc_in[s_off0 + 1] << 8)
                 | ((uint32_t)sc_in[s_off1] << 16)
                 | ((uint32_t)sc_in[s_off1 + 1] << 24);
    size_t tile_idx = ((size_t)e * n_pairs + np) * num_k128 + k128;
    q4_u32x4_t* wdst = reinterpret_cast<q4_u32x4_t*>(w_out) + tile_idx * 128 + lane;
    wdst[0]  = w0;
    wdst[64] = w1;
    reinterpret_cast<uint32_t*>(sc_out)[tile_idx * 64 + lane] = spk;
}

void launch_qwen4_swizzle_nvfp4_gu_k128_mfma(
    const uint8_t* wg_in, const uint8_t* sg_in,
    const uint8_t* wu_in, const uint8_t* su_in,
    uint8_t* wgu_out, uint8_t* sgu_out,
    int E, int N, int K, hipStream_t stream) {
    if (E <= 0 || N <= 0 || K <= 0 || (N & 15) || (K & 127)) return;
    hipLaunchKernelGGL(qwen4_swizzle_nvfp4_gu_k128_mfma_kernel, dim3(N >> 4, K >> 7, E), dim3(64), 0, stream,
                       wg_in, sg_in, wu_in, su_in, wgu_out, sgu_out, N, K);
}

void launch_qwen4_swizzle_nvfp4_dn_k128_mfma(
    const uint8_t* w_in, const uint8_t* sc_in,
    uint8_t* w_out, uint8_t* sc_out,
    int E, int N, int K, hipStream_t stream) {
    if (E <= 0 || N <= 0 || K <= 0 || (N & 31) || (K & 127)) return;
    hipLaunchKernelGGL(qwen4_swizzle_nvfp4_dn_k128_mfma_kernel, dim3(N >> 5, K >> 7, E), dim3(64), 0, stream,
                       w_in, sc_in, w_out, sc_out, N, K);
}

__global__ void qwen4_moe_nvfp4_gate_up_fp8_mfma_k128_gfx950_kernel(
    const uint8_t* __restrict__ x_fp8,
    const int32_t* __restrict__ sorted_tk,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const uint8_t* __restrict__ w_gu_k128, const uint8_t* __restrict__ s_gu_k128,
    const float* __restrict__ w_gate_gs, const float* __restrict__ w_up_gs,
    uint8_t* __restrict__ act_fp8,
    int D, int inter, int K) {
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int e     = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid  = threadIdx.x;
    int wid  = tid >> 6;
    int lane = tid & 63;
    int r    = lane & 15;
    int kgrp = lane >> 4;

    int tok = (r < m_len) ? (sorted_tk[m_off + r] / K) : -1;
    const uint8_t* x_row = (tok >= 0) ? (x_fp8 + (size_t)tok * D) : nullptr;

    int n_tiles_tot = inter >> 4;
    int nt = blockIdx.x;
    if (nt >= n_tiles_tot) return;

    int num_k128 = D >> 7;
    const q4_u32x4_t* wgu = reinterpret_cast<const q4_u32x4_t*>(w_gu_k128) + ((size_t)e * n_tiles_tot + nt) * ((size_t)num_k128 * 128) + lane;
    const uint32_t* sgu = reinterpret_cast<const uint32_t*>(s_gu_k128) + ((size_t)e * n_tiles_tot + nt) * ((size_t)num_k128 * 64) + lane;

    q4_f32x4_t acc_g = {0.f, 0.f, 0.f, 0.f}, acc_u = {0.f, 0.f, 0.f, 0.f};
    int k_per_w = (num_k128 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k128) k_end = num_k128;

    for (int k128 = k_start; k128 < k_end; ++k128) {
        q4_i32x8_t x_reg = x_row ? *reinterpret_cast<const q4_i32x8_t*>(x_row + (k128 << 7) + (kgrp << 5))
                                 : q4_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        q4_u32x4_t wg = __builtin_nontemporal_load(wgu + k128 * 128);
        q4_u32x4_t wu = __builtin_nontemporal_load(wgu + k128 * 128 + 64);
        uint32_t spk = __builtin_nontemporal_load(sgu + k128 * 64);

        float sg0 = __builtin_amdgcn_cvt_f32_fp8(spk & 0xFFu, 0);
        float sg1 = __builtin_amdgcn_cvt_f32_fp8((spk >> 8) & 0xFFu, 0);
        float su0 = __builtin_amdgcn_cvt_f32_fp8((spk >> 16) & 0xFFu, 0);
        float su1 = __builtin_amdgcn_cvt_f32_fp8(spk >> 24, 0);

        float rmg = fmaxf(sg0, sg1);
        rmg = fmaxf(rmg, __shfl_xor(rmg, 16));
        rmg = fmaxf(rmg, __shfl_xor(rmg, 32));
        uint8_t swg = q4_f32_to_ue8m0_ceil(rmg * (6.0f / 256.0f));
        float inv_swg = q4_ue8m0_inv_f32(swg);

        float rmu = fmaxf(su0, su1);
        rmu = fmaxf(rmu, __shfl_xor(rmu, 16));
        rmu = fmaxf(rmu, __shfl_xor(rmu, 32));
        uint8_t swu = q4_f32_to_ue8m0_ceil(rmu * (6.0f / 256.0f));
        float inv_swu = q4_ue8m0_inv_f32(swu);

        uint2 g0 = q4_nvfp4_8_to_fp8x8_u2(wg[0], sg0 * inv_swg);
        uint2 g1 = q4_nvfp4_8_to_fp8x8_u2(wg[1], sg0 * inv_swg);
        uint2 g2 = q4_nvfp4_8_to_fp8x8_u2(wg[2], sg1 * inv_swg);
        uint2 g3 = q4_nvfp4_8_to_fp8x8_u2(wg[3], sg1 * inv_swg);
        q4_i32x8_t g_reg = {(int32_t)g0.x, (int32_t)g0.y, (int32_t)g1.x, (int32_t)g1.y,
                            (int32_t)g2.x, (int32_t)g2.y, (int32_t)g3.x, (int32_t)g3.y};
        acc_g = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x_reg, g_reg, acc_g, 0, 0, 0, 127, 0, swg);

        uint2 u0 = q4_nvfp4_8_to_fp8x8_u2(wu[0], su0 * inv_swu);
        uint2 u1 = q4_nvfp4_8_to_fp8x8_u2(wu[1], su0 * inv_swu);
        uint2 u2 = q4_nvfp4_8_to_fp8x8_u2(wu[2], su1 * inv_swu);
        uint2 u3 = q4_nvfp4_8_to_fp8x8_u2(wu[3], su1 * inv_swu);
        q4_i32x8_t u_reg = {(int32_t)u0.x, (int32_t)u0.y, (int32_t)u1.x, (int32_t)u1.y,
                            (int32_t)u2.x, (int32_t)u2.y, (int32_t)u3.x, (int32_t)u3.y};
        acc_u = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x_reg, u_reg, acc_u, 0, 0, 0, 127, 0, swu);
    }

    __shared__ float s_g[4][256];
    __shared__ float s_u[4][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_g[wid][lane * 4 + i] = acc_g[i];
        s_u[wid][lane * 4 + i] = acc_u[i];
    }
    __syncthreads();
    int m_loc = kgrp * 4 + wid;
    if (m_loc < m_len) {
        float gs_g = w_gate_gs[e];
        float gs_u = w_up_gs[e];
        int n0 = nt * 16 + r;
        int idx = lane * 4 + wid;
        float ag = (s_g[0][idx] + s_g[1][idx] + s_g[2][idx] + s_g[3][idx]) * gs_g;
        float au = (s_u[0][idx] + s_u[1][idx] + s_u[2][idx] + s_u[3][idx]) * gs_u;
        act_fp8[(size_t)(m_off + m_loc) * inter + n0] = q4_f32_to_fp8_e4m3(q4_silu(ag) * au);
    }
#endif
}

__global__ void qwen4_moe_nvfp4_down_fp8_mfma_k128_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const int32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const uint8_t* __restrict__ w_dn_k128, const uint8_t* __restrict__ s_dn_k128, const float* __restrict__ w_down_gs,
    __hip_bfloat16* __restrict__ down_sorted,
    int D, int inter) {
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int e     = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid  = threadIdx.x;
    int wid  = tid >> 6;
    int lane = tid & 63;
    int r    = lane & 15;
    int kgrp = lane >> 4;

    int n_pairs = D >> 5;
    int np = blockIdx.x;
    if (np >= n_pairs) return;

    const uint8_t* a_row = (r < m_len) ? (act_fp8 + (size_t)(m_off + r) * inter) : nullptr;
    int num_k128 = inter >> 7;
    const q4_u32x4_t* wd = reinterpret_cast<const q4_u32x4_t*>(w_dn_k128) + ((size_t)e * n_pairs + np) * ((size_t)num_k128 * 128) + lane;
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(s_dn_k128) + ((size_t)e * n_pairs + np) * ((size_t)num_k128 * 64) + lane;

    q4_f32x4_t acc0 = {0.f, 0.f, 0.f, 0.f}, acc1 = {0.f, 0.f, 0.f, 0.f};
    int k_per_w = (num_k128 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k128) k_end = num_k128;

    for (int k128 = k_start; k128 < k_end; ++k128) {
        q4_i32x8_t a_reg = a_row ? *reinterpret_cast<const q4_i32x8_t*>(a_row + (k128 << 7) + (kgrp << 5))
                                 : q4_i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        q4_u32x4_t w0 = __builtin_nontemporal_load(wd + k128 * 128);
        q4_u32x4_t w1 = __builtin_nontemporal_load(wd + k128 * 128 + 64);
        uint32_t spk = __builtin_nontemporal_load(sc + k128 * 64);

        float s00 = __builtin_amdgcn_cvt_f32_fp8(spk & 0xFFu, 0);
        float s01 = __builtin_amdgcn_cvt_f32_fp8((spk >> 8) & 0xFFu, 0);
        float s10 = __builtin_amdgcn_cvt_f32_fp8((spk >> 16) & 0xFFu, 0);
        float s11 = __builtin_amdgcn_cvt_f32_fp8(spk >> 24, 0);

        float rm0 = fmaxf(s00, s01);
        rm0 = fmaxf(rm0, __shfl_xor(rm0, 16));
        rm0 = fmaxf(rm0, __shfl_xor(rm0, 32));
        uint8_t sw0 = q4_f32_to_ue8m0_ceil(rm0 * (6.0f / 256.0f));
        float inv0 = q4_ue8m0_inv_f32(sw0);

        float rm1 = fmaxf(s10, s11);
        rm1 = fmaxf(rm1, __shfl_xor(rm1, 16));
        rm1 = fmaxf(rm1, __shfl_xor(rm1, 32));
        uint8_t sw1 = q4_f32_to_ue8m0_ceil(rm1 * (6.0f / 256.0f));
        float inv1 = q4_ue8m0_inv_f32(sw1);

        uint2 d00 = q4_nvfp4_8_to_fp8x8_u2(w0[0], s00 * inv0);
        uint2 d01 = q4_nvfp4_8_to_fp8x8_u2(w0[1], s00 * inv0);
        uint2 d02 = q4_nvfp4_8_to_fp8x8_u2(w0[2], s01 * inv0);
        uint2 d03 = q4_nvfp4_8_to_fp8x8_u2(w0[3], s01 * inv0);
        q4_i32x8_t r0 = {(int32_t)d00.x, (int32_t)d00.y, (int32_t)d01.x, (int32_t)d01.y,
                         (int32_t)d02.x, (int32_t)d02.y, (int32_t)d03.x, (int32_t)d03.y};
        acc0 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a_reg, r0, acc0, 0, 0, 0, 127, 0, sw0);

        uint2 d10 = q4_nvfp4_8_to_fp8x8_u2(w1[0], s10 * inv1);
        uint2 d11 = q4_nvfp4_8_to_fp8x8_u2(w1[1], s10 * inv1);
        uint2 d12 = q4_nvfp4_8_to_fp8x8_u2(w1[2], s11 * inv1);
        uint2 d13 = q4_nvfp4_8_to_fp8x8_u2(w1[3], s11 * inv1);
        q4_i32x8_t r1 = {(int32_t)d10.x, (int32_t)d10.y, (int32_t)d11.x, (int32_t)d11.y,
                         (int32_t)d12.x, (int32_t)d12.y, (int32_t)d13.x, (int32_t)d13.y};
        acc1 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a_reg, r1, acc1, 0, 0, 0, 127, 0, sw1);
    }

    __shared__ float s_d0[4][256];
    __shared__ float s_d1[4][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_d0[wid][lane * 4 + i] = acc0[i];
        s_d1[wid][lane * 4 + i] = acc1[i];
    }
    __syncthreads();
    int m_loc = kgrp * 4 + wid;
    if (m_loc < m_len) {
        float gs_d = w_down_gs[e];
        int n0 = np * 32 + r;
        int n1 = n0 + 16;
        int idx = lane * 4 + wid;
        down_sorted[(size_t)(m_off + m_loc) * D + n0] =
            __float2bfloat16((s_d0[0][idx] + s_d0[1][idx] + s_d0[2][idx] + s_d0[3][idx]) * gs_d);
        down_sorted[(size_t)(m_off + m_loc) * D + n1] =
            __float2bfloat16((s_d1[0][idx] + s_d1[1][idx] + s_d1[2][idx] + s_d1[3][idx]) * gs_d);
    }
#endif
}

void launch_qwen4_moe_nvfp4_grouped_bm16_fp8(
    const __hip_bfloat16* x_bf16,
    const uint8_t* x_fp8,
    uint8_t* x_fp8_scratch,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w_gu_k128, const uint8_t* s_gu_k128, const float* w_gate_gs, const float* w_up_gs,
    const uint8_t* w_dn_k128, const uint8_t* s_dn_k128, const float* w_down_gs,
    int32_t* d_exp_offsets, int32_t* d_sorted_tk, int32_t* d_tk_to_sorted, int32_t* d_tile_buf,
    uint8_t* act_fp8_buf, __hip_bfloat16* d_down_sorted, __hip_bfloat16* out_or_null,
    const __hip_bfloat16* shared_out, const __hip_bfloat16* shared_glogit,
    __hip_bfloat16* hyper_inout, const __hip_bfloat16* hc_inj_logits, int hc_count,
    int T, int E, int D, int inter, int K, hipStream_t stream,
    int e_start, int e_count,
    const __hip_bfloat16* shared_act, const __hip_bfloat16* shared_down_swz, int sh_inter) {
    if (T <= 0) return;
    if (e_count < 0) e_count = E;
    const uint8_t* x_in_fp8 = x_fp8;
    if (!x_in_fp8 && x_bf16 && x_fp8_scratch) {
        size_t n = (size_t)T * D;
        hipLaunchKernelGGL(qwen4_cast_bf16_to_fp8_e4m3_kernel, dim3((n + 2047) / 2048), dim3(256), 0, stream,
                           x_bf16, x_fp8_scratch, n);
        x_in_fp8 = x_fp8_scratch;
    }
    int TK = T * K;
    int max_tiles = (TK < e_count + (TK >> 4)) ? TK : (e_count + (TK >> 4));
    int32_t* d_num_tiles = d_tile_buf;
    int32_t* tile_expert = d_tile_buf + 1;
    int32_t* tile_m_off  = d_tile_buf + 1 + max_tiles;
    int32_t* tile_m_len  = d_tile_buf + 1 + 2 * max_tiles;

    // Defense in depth: the *_gfx950_kernel bodies are #if __gfx950__
    // (empty on other archs -> silent no-write). Callers must gate on
    // swizzled weights, but never trust that alone.
    if (!q4_host_is_gfx950()) {
        throw std::runtime_error("launch_qwen4_moe_nvfp4_grouped_bm16_fp8: gfx950-only MFMA kernels, unsupported on this architecture");
    }

    hipLaunchKernelGGL(qwen4_moe_route_and_tiles_bm16_kernel, dim3(1), dim3(256), 0, stream,
                       topk_ids, TK, e_start, e_count, d_exp_offsets, d_sorted_tk, d_tk_to_sorted,
                       d_num_tiles, tile_expert, tile_m_off, tile_m_len);
    hipLaunchKernelGGL(qwen4_moe_nvfp4_gate_up_fp8_mfma_k128_gfx950_kernel,
                       dim3((inter + 15) / 16, max_tiles), dim3(256), 0, stream,
                       x_in_fp8, d_sorted_tk, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                       w_gu_k128, s_gu_k128, w_gate_gs, w_up_gs,
                       act_fp8_buf, D, inter, K);
    hipLaunchKernelGGL(qwen4_moe_nvfp4_down_fp8_mfma_k128_gfx950_kernel,
                       dim3((D + 31) / 32, max_tiles), dim3(256), 0, stream,
                       act_fp8_buf, d_num_tiles, tile_expert, tile_m_off, tile_m_len,
                       w_dn_k128, s_dn_k128, w_down_gs, d_down_sorted, D, inter);
    if (shared_act && shared_down_swz && shared_glogit && (D % 16) == 0 && (sh_inter % 32) == 0) {
        hipLaunchKernelGGL(qwen4_moe_scatter_shared_down_hc_inject_mfma_gfx950_kernel,
                           dim3(D >> 4, (T + 15) >> 4), dim3(256), 0, stream,
                           d_down_sorted, d_tk_to_sorted, topk_weights,
                           shared_act, shared_down_swz, shared_glogit, out_or_null,
                           hyper_inout, hc_inj_logits, hc_count, T, D, sh_inter, K);
    } else {
        hipLaunchKernelGGL(qwen4_moe_scatter_shared_hc_inject_kernel,
                           dim3(T, (D + 2047) / 2048), dim3(256), 0, stream,
                           d_down_sorted, d_tk_to_sorted, topk_weights,
                           shared_out, shared_glogit, out_or_null,
                           hyper_inout, hc_inj_logits, hc_count, T, D, K);
    }
}

// ---------------------------------------------------------------------------
// 8. Shared Expert, Embed, BF16 GEMV, Argmax
// ---------------------------------------------------------------------------
__global__ void qwen4_swiglu_kernel(
    const __hip_bfloat16* __restrict__ gate, const __hip_bfloat16* __restrict__ up,
    __hip_bfloat16* __restrict__ out, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2bfloat16(q4_silu(__bfloat162float(gate[idx])) * __bfloat162float(up[idx]));
    }
}

void launch_qwen4_swiglu(
    const __hip_bfloat16* gate, const __hip_bfloat16* up, __hip_bfloat16* out,
    int n, hipStream_t stream) {
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_swiglu_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream, gate, up, out, n);
}

__global__ void qwen4_shared_swiglu_split_kernel(
    const __hip_bfloat16* __restrict__ stacked,
    __hip_bfloat16* __restrict__ sh_act,
    __hip_bfloat16* __restrict__ sh_glogit,
    int T, int sh_inter, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * sh_inter) return;
    int t = idx / sh_inter;
    int c = idx - t * sh_inter;
    const __hip_bfloat16* row = stacked + (size_t)t * stride;
    float g = __bfloat162float(row[c]);
    float u = __bfloat162float(row[sh_inter + c]);
    sh_act[idx] = __float2bfloat16(q4_silu(g) * u);
    if (c == 0) {
        sh_glogit[t] = row[2 * sh_inter];
    }
}

void launch_qwen4_shared_swiglu_split(
    const __hip_bfloat16* stacked, __hip_bfloat16* sh_act, __hip_bfloat16* sh_glogit,
    int T, int sh_inter, int stride, hipStream_t stream) {
    int n = T * sh_inter;
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_shared_swiglu_split_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       stacked, sh_act, sh_glogit, T, sh_inter, stride);
}

// Fused MoE router (softmax + top-K) + shared expert SwiGLU + glogit split from stacked [T, E + 2*sh_inter + 16]!
// BlockIdx.x = token t (0..T-1), BlockDim.x = 256 (wave 0 does router top-K; all 256 threads do SwiGLU + glogit!)
__global__ void qwen4_router_and_shared_swiglu_kernel(
    const __hip_bfloat16* __restrict__ stacked,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    __hip_bfloat16* __restrict__ sh_act,
    __hip_bfloat16* __restrict__ sh_glogit,
    int E, int K, bool norm_topk_prob, int sh_inter, int stride) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    const __hip_bfloat16* row = stacked + (size_t)t * stride;

    // All 256 threads compute shared SwiGLU (sh_inter=512 -> 2 elems/thread!) + glogit
    const __hip_bfloat16* sh_g = row + E;
    const __hip_bfloat16* sh_u = row + E + sh_inter;
    for (int c = tid; c < sh_inter; c += blockDim.x) {
        float g = __bfloat162float(sh_g[c]);
        float u = __bfloat162float(sh_u[c]);
        sh_act[(size_t)t * sh_inter + c] = __float2bfloat16(q4_silu(g) * u);
    }
    if (tid == 0) {
        sh_glogit[t] = row[E + 2 * sh_inter];
    }

    // Wave 0 (tid < warpSize) computes exact MoE router top-K + softmax
    // Fast zero-scratch-spill register path for E==256, wave64, norm_topk_prob==true!
    if (tid < warpSize) {
        int lane = tid;
        if (norm_topk_prob && E == 256 && warpSize == 64 && K <= 16) {
            float v0 = __bfloat162float(row[lane]);
            float v1 = __bfloat162float(row[lane + 64]);
            float v2 = __bfloat162float(row[lane + 128]);
            float v3 = __bfloat162float(row[lane + 192]);
            __shared__ float s_tv[16];
            float max_top = -FLT_MAX;
            for (int k = 0; k < K; ++k) {
                float bv = v0; int32_t bi = lane;
                if (v1 > bv) { bv = v1; bi = lane + 64; }
                if (v2 > bv) { bv = v2; bi = lane + 128; }
                if (v3 > bv) { bv = v3; bi = lane + 192; }
                float wv = bv;
                int32_t wi = bi;
                q4_warp_argmax(wv, wi);
                int32_t win_i = __shfl(wi, 0);
                float win_v = __shfl(wv, 0);
                if (lane == (win_i & 63)) {
                    int slot = win_i >> 6;
                    if (slot == 0) v0 = -FLT_MAX;
                    else if (slot == 1) v1 = -FLT_MAX;
                    else if (slot == 2) v2 = -FLT_MAX;
                    else v3 = -FLT_MAX;
                }
                if (lane == 0) {
                    topk_ids[(size_t)t * K + k] = win_i;
                    s_tv[k] = win_v;
                    if (win_v > max_top) max_top = win_v;
                }
            }
            if (lane == 0) {
                float wsum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    float ev = expf(s_tv[k] - max_top);
                    s_tv[k] = ev;
                    wsum += ev;
                }
                float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
                for (int k = 0; k < K; ++k) {
                    topk_weights[(size_t)t * K + k] = s_tv[k] * inv_w;
                }
            }
            return;
        }
        float vals[8];
        int32_t idxs[8];
        int n_items = 0;
        for (int e = lane; e < E; e += warpSize) {
            vals[n_items] = __bfloat162float(row[e]);
            idxs[n_items] = e;
            n_items++;
        }
        if (norm_topk_prob) {
            // Mathematically identical: softmax(logits)[topK] / sum(softmax(logits)[topK]) == softmax(logits[topK])!
            // Skips global max, 256 expf(), and global sum!
            float top_v[16];
            int32_t top_i[16];
            float max_top = -FLT_MAX;
            for (int k = 0; k < K; ++k) {
                float bv = -FLT_MAX;
                int32_t bi = E;
                int best_slot = -1;
                for (int i = 0; i < n_items; ++i) {
                    if (vals[i] > bv || (vals[i] == bv && idxs[i] < bi)) {
                        bv = vals[i];
                        bi = idxs[i];
                        best_slot = i;
                    }
                }
                float wv = bv;
                int32_t wi = bi;
                q4_warp_argmax(wv, wi);
                int32_t win_i = __shfl(wi, 0);
                float win_v = __shfl(wv, 0);
                if (best_slot >= 0 && bi == win_i) vals[best_slot] = -FLT_MAX;
                if (lane == 0) {
                    top_i[k] = win_i;
                    top_v[k] = win_v;
                    if (win_v > max_top) max_top = win_v;
                }
            }
            if (lane == 0) {
                float wsum = 0.0f;
                for (int k = 0; k < K; ++k) {
                    top_v[k] = expf(top_v[k] - max_top);
                    wsum += top_v[k];
                }
                float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
                for (int k = 0; k < K; ++k) {
                    topk_ids[(size_t)t * K + k] = top_i[k];
                    topk_weights[(size_t)t * K + k] = top_v[k] * inv_w;
                }
            }
        } else {
            float local_max = -FLT_MAX;
            for (int i = 0; i < n_items; ++i) local_max = fmaxf(local_max, vals[i]);
            float max_v = q4_warp_max(local_max);
            float local_sum = 0.0f;
            for (int i = 0; i < n_items; ++i) {
                vals[i] = expf(vals[i] - max_v);
                local_sum += vals[i];
            }
            float sum_ex = __shfl(q4_warp_sum(local_sum), 0);
            float inv_sum = (sum_ex > 0.0f) ? (1.0f / sum_ex) : 0.0f;
            for (int i = 0; i < n_items; ++i) vals[i] *= inv_sum;

            for (int k = 0; k < K; ++k) {
                float bv = -1.0f;
                int32_t bi = E;
                int best_slot = -1;
                for (int i = 0; i < n_items; ++i) {
                    if (vals[i] > bv || (vals[i] == bv && idxs[i] < bi)) {
                        bv = vals[i];
                        bi = idxs[i];
                        best_slot = i;
                    }
                }
                float wv = bv;
                int32_t wi = bi;
                q4_warp_argmax(wv, wi);
                int32_t win_i = __shfl(wi, 0);
                float win_v = __shfl(wv, 0);
                if (best_slot >= 0 && bi == win_i) vals[best_slot] = -2.0f;
                if (lane == 0) {
                    topk_ids[(size_t)t * K + k] = win_i;
                    topk_weights[(size_t)t * K + k] = win_v;
                }
            }
        }
    }
}

// Zero-scratch-spill 1-wave64 fast path for E==256, wave64, norm_topk_prob==true!
__global__ void qwen4_router_and_shared_swiglu_e256_kernel(
    const __hip_bfloat16* __restrict__ stacked,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    __hip_bfloat16* __restrict__ sh_act,
    __hip_bfloat16* __restrict__ sh_glogit,
    int K, int sh_inter, int stride) {
    int t = blockIdx.x;
    int lane = threadIdx.x; // 0..63 (1 wave64)
    const __hip_bfloat16* row = stacked + (size_t)t * stride;

    const __hip_bfloat16* sh_g = row + 256;
    const __hip_bfloat16* sh_u = row + 256 + sh_inter;
    __hip_bfloat16* dst_sh = sh_act + (size_t)t * sh_inter;
    int sh8 = sh_inter >> 3;
    for (int c8 = lane; c8 < sh8; c8 += 64) {
        uint4 gv = reinterpret_cast<const uint4*>(sh_g)[c8];
        uint4 uv = reinterpret_cast<const uint4*>(sh_u)[c8];
        float2 g0 = q4_bf16x2_u32_to_f32x2(gv.x), u0 = q4_bf16x2_u32_to_f32x2(uv.x);
        float2 g1 = q4_bf16x2_u32_to_f32x2(gv.y), u1 = q4_bf16x2_u32_to_f32x2(uv.y);
        float2 g2 = q4_bf16x2_u32_to_f32x2(gv.z), u2 = q4_bf16x2_u32_to_f32x2(uv.z);
        float2 g3 = q4_bf16x2_u32_to_f32x2(gv.w), u3 = q4_bf16x2_u32_to_f32x2(uv.w);
        uint4 ov;
        ov.x = q4_f32x2_to_bf16x2_u32(q4_silu(g0.x) * u0.x, q4_silu(g0.y) * u0.y);
        ov.y = q4_f32x2_to_bf16x2_u32(q4_silu(g1.x) * u1.x, q4_silu(g1.y) * u1.y);
        ov.z = q4_f32x2_to_bf16x2_u32(q4_silu(g2.x) * u2.x, q4_silu(g2.y) * u2.y);
        ov.w = q4_f32x2_to_bf16x2_u32(q4_silu(g3.x) * u3.x, q4_silu(g3.y) * u3.y);
        reinterpret_cast<uint4*>(dst_sh)[c8] = ov;
    }
    if (lane == 0) {
        sh_glogit[t] = row[256 + 2 * sh_inter];
    }

    float v0 = __bfloat162float(row[lane]);
    float v1 = __bfloat162float(row[lane + 64]);
    float v2 = __bfloat162float(row[lane + 128]);
    float v3 = __bfloat162float(row[lane + 192]);
    __shared__ float s_tv[16];
    float max_top = -FLT_MAX;
    for (int k = 0; k < K; ++k) {
        float bv = v0; int32_t bi = lane;
        if (v1 > bv) { bv = v1; bi = lane + 64; }
        if (v2 > bv) { bv = v2; bi = lane + 128; }
        if (v3 > bv) { bv = v3; bi = lane + 192; }
        float wv = bv;
        int32_t wi = bi;
        q4_warp_argmax(wv, wi);
        int32_t win_i = __shfl(wi, 0);
        float win_v = __shfl(wv, 0);
        if (lane == (win_i & 63)) {
            int slot = win_i >> 6;
            if (slot == 0) v0 = -FLT_MAX;
            else if (slot == 1) v1 = -FLT_MAX;
            else if (slot == 2) v2 = -FLT_MAX;
            else v3 = -FLT_MAX;
        }
        if (lane == 0) {
            topk_ids[(size_t)t * K + k] = win_i;
            s_tv[k] = win_v;
            if (win_v > max_top) max_top = win_v;
        }
    }
    if (lane == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float ev = expf(s_tv[k] - max_top);
            s_tv[k] = ev;
            wsum += ev;
        }
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
        for (int k = 0; k < K; ++k) {
            topk_weights[(size_t)t * K + k] = s_tv[k] * inv_w;
        }
    }
}

void launch_qwen4_router_and_shared_swiglu(
    const __hip_bfloat16* stacked,
    int32_t* topk_ids, float* topk_weights,
    __hip_bfloat16* sh_act, __hip_bfloat16* sh_glogit,
    int T, int E, int K, bool norm_topk_prob, int sh_inter, int stride, hipStream_t stream) {
    if (T <= 0) return;
    if (norm_topk_prob && E == 256 && K <= 16 && (sh_inter & 7) == 0 && q4_host_warp_size() == 64) {
        hipLaunchKernelGGL(qwen4_router_and_shared_swiglu_e256_kernel, dim3(T), dim3(64), 0, stream,
                           stacked, topk_ids, topk_weights, sh_act, sh_glogit,
                           K, sh_inter, stride);
        return;
    }
    hipLaunchKernelGGL(qwen4_router_and_shared_swiglu_kernel, dim3(T), dim3(256), 0, stream,
                       stacked, topk_ids, topk_weights, sh_act, sh_glogit,
                       E, K, norm_topk_prob, sh_inter, stride);
}

__global__ void qwen4_add_gated_shared_kernel(
    __hip_bfloat16* __restrict__ moe_out,
    const __hip_bfloat16* __restrict__ shared_out,
    const __hip_bfloat16* __restrict__ shared_gate_logit,
    int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    float g = q4_sigmoid(__bfloat162float(shared_gate_logit[t]));
    float v = __bfloat162float(moe_out[idx]) + g * __bfloat162float(shared_out[idx]);
    moe_out[idx] = __float2bfloat16(v);
}

void launch_qwen4_add_gated_shared(
    __hip_bfloat16* moe_out, const __hip_bfloat16* shared_out,
    const __hip_bfloat16* shared_gate_logit, int T, int D, hipStream_t stream) {
    int n = T * D;
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_add_gated_shared_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       moe_out, shared_out, shared_gate_logit, T, D);
}

__global__ void qwen4_embed_kernel(
    const __hip_bfloat16* __restrict__ embed_w, const int32_t* __restrict__ d_tokens,
    __hip_bfloat16* __restrict__ out, int T, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * D) return;
    int t = idx / D;
    int d = idx % D;
    int tok = d_tokens[t];
    out[idx] = embed_w[(size_t)tok * D + d];
}

void launch_qwen4_embed(
    const __hip_bfloat16* embed_w, const int32_t* d_tokens, __hip_bfloat16* out,
    int T, int D, hipStream_t stream) {
    int n = T * D;
    if (n <= 0) return;
    int threads = 256;
    hipLaunchKernelGGL(qwen4_embed_kernel, dim3((n + threads - 1) / threads), dim3(threads), 0, stream,
                       embed_w, d_tokens, out, T, D);
}

__global__ void qwen4_bf16_gemv_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int N, int K) {
    int row = blockIdx.x;
    if (row >= N) return;
    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        uint4 xv = x4[i];
        uint4 wv = w4[i];
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 w0 = q4_bf16x2_u32_to_f32x2(wv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 w1 = q4_bf16x2_u32_to_f32x2(wv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 w2 = q4_bf16x2_u32_to_f32x2(wv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 w3 = q4_bf16x2_u32_to_f32x2(wv.w);
        acc = fmaf(x0.x, w0.x, acc); acc = fmaf(x0.y, w0.y, acc);
        acc = fmaf(x1.x, w1.x, acc); acc = fmaf(x1.y, w1.y, acc);
        acc = fmaf(x2.x, w2.x, acc); acc = fmaf(x2.y, w2.y, acc);
        acc = fmaf(x3.x, w3.x, acc); acc = fmaf(x3.y, w3.y, acc);
    }
    if (blockDim.x <= warpSize) {
        acc = q4_warp_sum(acc);
        if (threadIdx.x == 0) out[row] = __float2bfloat16(acc);
    } else {
        __shared__ float smem[32];
        acc = q4_block_sum(acc, smem);
        if (threadIdx.x == 0) out[row] = __float2bfloat16(acc);
    }
}

void launch_qwen4_bf16_gemv(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int N, int K, hipStream_t stream) {
    if (N <= 0 || K <= 0) return;
    int ws = q4_host_warp_size();
    int threads = (K >= 2048) ? 256 : ((N >= 64) ? ws : 128);
    hipLaunchKernelGGL(qwen4_bf16_gemv_kernel, dim3(N), dim3(threads), 0, stream, x, w, out, N, K);
}

// ---------------------------------------------------------------------------
// 8b. Lever 2: Fused HC + Shared Expert + 4-way Dense BF16 GEMV kernels
// ---------------------------------------------------------------------------
__device__ __forceinline__ float q4_dot8_u4(uint4 xv, uint4 wv) {
    q4_f32x2_t x0 = {__uint_as_float((xv.x & 0xFFFFu) << 16), __uint_as_float(xv.x & 0xFFFF0000u)};
    q4_f32x2_t w0 = {__uint_as_float((wv.x & 0xFFFFu) << 16), __uint_as_float(wv.x & 0xFFFF0000u)};
    q4_f32x2_t x1 = {__uint_as_float((xv.y & 0xFFFFu) << 16), __uint_as_float(xv.y & 0xFFFF0000u)};
    q4_f32x2_t w1 = {__uint_as_float((wv.y & 0xFFFFu) << 16), __uint_as_float(wv.y & 0xFFFF0000u)};
    q4_f32x2_t x2 = {__uint_as_float((xv.z & 0xFFFFu) << 16), __uint_as_float(xv.z & 0xFFFF0000u)};
    q4_f32x2_t w2 = {__uint_as_float((wv.z & 0xFFFFu) << 16), __uint_as_float(wv.z & 0xFFFF0000u)};
    q4_f32x2_t x3 = {__uint_as_float((xv.w & 0xFFFFu) << 16), __uint_as_float(xv.w & 0xFFFF0000u)};
    q4_f32x2_t w3 = {__uint_as_float((wv.w & 0xFFFFu) << 16), __uint_as_float(wv.w & 0xFFFF0000u)};
    q4_f32x2_t acc = x0 * w0;
    acc += x1 * w1;
    acc += x2 * w2;
    acc += x3 * w3;
    return acc[0] + acc[1];
}

// Fused [optional prev hc_inject] + HC grouped RMSNorm + block_inject_weight dot product for hc=4, D%8==0
// Grid: dim3(T), Block: dim3(1024) -> 4 stream groups of 256 threads each
__global__ void qwen4_hc_rmsnorm_and_inj_kernel(
    __hip_bfloat16* __restrict__ hyper,
    const __hip_bfloat16* __restrict__ hc_norm_w,
    const __hip_bfloat16* __restrict__ block_inject_w,
    __hip_bfloat16* __restrict__ hyper_norm_out,
    __hip_bfloat16* __restrict__ hc_inj_out,
    const __hip_bfloat16* __restrict__ prev_sub_out,
    const __hip_bfloat16* __restrict__ prev_inj_logits,
    int D, float eps) {
    int t = blockIdx.x;
    int s = threadIdx.x >> 8;       // 0..3 stream
    int tid_s = threadIdx.x & 255;  // 0..255 within stream
    int lane = threadIdx.x & (warpSize - 1);
    int wid_s = tid_s / warpSize;
    int nwarps_s = 256 / warpSize;
    int D8 = D >> 3;
    int hc_D = 4 * D;
    size_t row_off = (size_t)t * hc_D + (size_t)s * D;
    size_t w_off = (size_t)s * D;

    uint4* x4 = reinterpret_cast<uint4*>(hyper + row_off);
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_norm_w + w_off);
    uint4* out4 = reinterpret_cast<uint4*>(hyper_norm_out + row_off);
    const uint4* sub4 = prev_sub_out ? reinterpret_cast<const uint4*>(prev_sub_out + (size_t)t * D) : nullptr;
    float prev_w = (prev_sub_out && prev_inj_logits)
                       ? (2.0f * q4_sigmoid(__bfloat162float(prev_inj_logits[t * 4 + s]) * 0.25f))
                       : 0.0f;

    auto inject_u4 = [&](int i) -> uint4 {
        uint4 xv = x4[i];
        if (!sub4) return xv;
        uint4 sv = sub4[i];
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 s0 = q4_bf16x2_u32_to_f32x2(sv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 s1 = q4_bf16x2_u32_to_f32x2(sv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 s2 = q4_bf16x2_u32_to_f32x2(sv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 s3 = q4_bf16x2_u32_to_f32x2(sv.w);
        uint4 res;
        res.x = q4_f32x2_to_bf16x2_u32(fmaf(prev_w, s0.x, x0.x), fmaf(prev_w, s0.y, x0.y));
        res.y = q4_f32x2_to_bf16x2_u32(fmaf(prev_w, s1.x, x1.x), fmaf(prev_w, s1.y, x1.y));
        res.z = q4_f32x2_to_bf16x2_u32(fmaf(prev_w, s2.x, x2.x), fmaf(prev_w, s2.y, x2.y));
        res.w = q4_f32x2_to_bf16x2_u32(fmaf(prev_w, s3.x, x3.x), fmaf(prev_w, s3.y, x3.y));
        x4[i] = res;
        return res;
    };

    float ss = 0.0f;
    uint4 xv_cached = make_uint4(0, 0, 0, 0);
    if (D8 == 256) {
        xv_cached = inject_u4(tid_s);
        ss = q4_dot8_u4(xv_cached, xv_cached);
    } else {
        for (int i = tid_s; i < D8; i += 256) {
            uint4 xv = inject_u4(i);
            ss += q4_dot8_u4(xv, xv);
        }
    }
    ss = q4_warp_sum(ss);
    __shared__ float s_ss[4][8];
    if (lane == 0) s_ss[s][wid_s] = ss;
    __syncthreads();

    float sum_ss = 0.0f;
    for (int w = 0; w < nwarps_s; ++w) sum_ss += s_ss[s][w];
    float inv = rsqrtf(sum_ss / (float)D + eps);

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    const uint4* b0 = block_inject_w ? reinterpret_cast<const uint4*>(block_inject_w + 0 * (size_t)hc_D + w_off) : nullptr;
    const uint4* b1 = block_inject_w ? reinterpret_cast<const uint4*>(block_inject_w + 1 * (size_t)hc_D + w_off) : nullptr;
    const uint4* b2 = block_inject_w ? reinterpret_cast<const uint4*>(block_inject_w + 2 * (size_t)hc_D + w_off) : nullptr;
    const uint4* b3 = block_inject_w ? reinterpret_cast<const uint4*>(block_inject_w + 3 * (size_t)hc_D + w_off) : nullptr;

    auto norm_and_accum = [&](int i, uint4 xv) {
        uint4 wv = w4[i];
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 nw0 = q4_bf16x2_u32_to_f32x2(wv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 nw1 = q4_bf16x2_u32_to_f32x2(wv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 nw2 = q4_bf16x2_u32_to_f32x2(wv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 nw3 = q4_bf16x2_u32_to_f32x2(wv.w);

        uint4 nv;
        nv.x = q4_f32x2_to_bf16x2_u32(x0.x * inv * (1.0f + nw0.x), x0.y * inv * (1.0f + nw0.y));
        nv.y = q4_f32x2_to_bf16x2_u32(x1.x * inv * (1.0f + nw1.x), x1.y * inv * (1.0f + nw1.y));
        nv.z = q4_f32x2_to_bf16x2_u32(x2.x * inv * (1.0f + nw2.x), x2.y * inv * (1.0f + nw2.y));
        nv.w = q4_f32x2_to_bf16x2_u32(x3.x * inv * (1.0f + nw3.x), x3.y * inv * (1.0f + nw3.y));
        out4[i] = nv;
        if (block_inject_w) {
            inj0 += q4_dot8_u4(nv, b0[i]);
            inj1 += q4_dot8_u4(nv, b1[i]);
            inj2 += q4_dot8_u4(nv, b2[i]);
            inj3 += q4_dot8_u4(nv, b3[i]);
        }
    };

    if (D8 == 256) {
        norm_and_accum(tid_s, xv_cached);
    } else {
        for (int i = tid_s; i < D8; i += 256) {
            norm_and_accum(i, x4[i]);
        }
    }

    if (block_inject_w) {
        int wid_all = threadIdx.x / warpSize;
        int nwarps_all = 1024 / warpSize;
        inj0 = q4_warp_sum(inj0);
        inj1 = q4_warp_sum(inj1);
        inj2 = q4_warp_sum(inj2);
        inj3 = q4_warp_sum(inj3);
        __shared__ float s_inj[4][32];
        if (lane == 0) {
            s_inj[0][wid_all] = inj0;
            s_inj[1][wid_all] = inj1;
            s_inj[2][wid_all] = inj2;
            s_inj[3][wid_all] = inj3;
        }
        __syncthreads();
        if (threadIdx.x < 4) {
            float sum = 0.0f;
            for (int w = 0; w < nwarps_all; ++w) sum += s_inj[threadIdx.x][w];
            hc_inj_out[(size_t)t * 4 + threadIdx.x] = __float2bfloat16(sum);
        }
    }
}

// 4-block-per-token parallel HC RMSNorm (+ optional prev_sub_out inject) when block_inject_w is fused into hc_down_silu!
__global__ void qwen4_hc_rmsnorm_4blk_kernel(
    __hip_bfloat16* __restrict__ hyper,
    const __hip_bfloat16* __restrict__ hc_norm_w,
    __hip_bfloat16* __restrict__ hyper_norm_out,
    const __hip_bfloat16* __restrict__ prev_sub_out,
    const __hip_bfloat16* __restrict__ prev_inj_logits,
    int D, float eps) {
    int s = blockIdx.x; // 0..3
    int t = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int lane = tid & (warpSize - 1);
    int wid = tid / warpSize;
    int nwarps = 256 / warpSize;
    int D8 = D >> 3;
    int hc_D = 4 * D;
    size_t row_off = (size_t)t * hc_D + (size_t)s * D;
    size_t w_off = (size_t)s * D;

    uint4* x4 = reinterpret_cast<uint4*>(hyper + row_off);
    const uint4* w4 = reinterpret_cast<const uint4*>(hc_norm_w + w_off);
    uint4* out4 = reinterpret_cast<uint4*>(hyper_norm_out + row_off);
    const uint4* sub4 = prev_sub_out ? reinterpret_cast<const uint4*>(prev_sub_out + (size_t)t * D) : nullptr;
    float prev_w = (prev_sub_out && prev_inj_logits)
                       ? (2.0f * q4_sigmoid(__bfloat162float(prev_inj_logits[t * 4 + s]) * 0.25f))
                       : 0.0f;

    auto inject_u4 = [&](int i) -> uint4 {
        uint4 xv = x4[i];
        if (!sub4) return xv;
        uint4 sv = sub4[i];
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 s0 = q4_bf16x2_u32_to_f32x2(sv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 s1 = q4_bf16x2_u32_to_f32x2(sv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 s2 = q4_bf16x2_u32_to_f32x2(sv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 s3 = q4_bf16x2_u32_to_f32x2(sv.w);
        uint4 res;
        res.x = q4_f32x2_to_bf16x2_u32(fmaf(prev_w, s0.x, x0.x), fmaf(prev_w, s0.y, x0.y));
        res.y = q4_f32x2_to_bf16x2_u32(fmaf(prev_w, s1.x, x1.x), fmaf(prev_w, s1.y, x1.y));
        res.z = q4_f32x2_to_bf16x2_u32(fmaf(prev_w, s2.x, x2.x), fmaf(prev_w, s2.y, x2.y));
        res.w = q4_f32x2_to_bf16x2_u32(fmaf(prev_w, s3.x, x3.x), fmaf(prev_w, s3.y, x3.y));
        x4[i] = res;
        return res;
    };

    float ss = 0.0f;
    uint4 xv_cached = make_uint4(0, 0, 0, 0);
    if (D8 == 256) {
        xv_cached = inject_u4(tid);
        ss = q4_dot8_u4(xv_cached, xv_cached);
    } else {
        for (int i = tid; i < D8; i += 256) {
            uint4 xv = inject_u4(i);
            ss += q4_dot8_u4(xv, xv);
        }
    }
    ss = q4_warp_sum(ss);
    __shared__ float s_ss[8];
    if (lane == 0) s_ss[wid] = ss;
    __syncthreads();
    float sum_ss = 0.0f;
    for (int w = 0; w < nwarps; ++w) sum_ss += s_ss[w];
    float inv = rsqrtf(sum_ss / (float)D + eps);

    auto norm_store = [&](int i, uint4 xv) {
        uint4 wv = w4[i];
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 nw0 = q4_bf16x2_u32_to_f32x2(wv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 nw1 = q4_bf16x2_u32_to_f32x2(wv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 nw2 = q4_bf16x2_u32_to_f32x2(wv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 nw3 = q4_bf16x2_u32_to_f32x2(wv.w);
        uint4 nv;
        nv.x = q4_f32x2_to_bf16x2_u32(x0.x * inv * (1.0f + nw0.x), x0.y * inv * (1.0f + nw0.y));
        nv.y = q4_f32x2_to_bf16x2_u32(x1.x * inv * (1.0f + nw1.x), x1.y * inv * (1.0f + nw1.y));
        nv.z = q4_f32x2_to_bf16x2_u32(x2.x * inv * (1.0f + nw2.x), x2.y * inv * (1.0f + nw2.y));
        nv.w = q4_f32x2_to_bf16x2_u32(x3.x * inv * (1.0f + nw3.x), x3.y * inv * (1.0f + nw3.y));
        out4[i] = nv;
    };

    if (D8 == 256) {
        norm_store(tid, xv_cached);
    } else {
        for (int i = tid; i < D8; i += 256) {
            norm_store(i, x4[i]);
        }
    }
}

void launch_qwen4_hc_rmsnorm_and_inj(
    __hip_bfloat16* hyper, const __hip_bfloat16* hc_norm_w,
    const __hip_bfloat16* block_inject_w,
    __hip_bfloat16* hyper_norm_out, __hip_bfloat16* hc_inj_out,
    int T, int hc_count, int D, float eps, hipStream_t stream,
    const __hip_bfloat16* prev_sub_out,
    const __hip_bfloat16* prev_inj_logits) {
    if (T <= 0 || hc_count <= 0 || D <= 0) return;
    if (hc_count == 4 && (D & 7) == 0) {
        if (!block_inject_w) {
            hipLaunchKernelGGL(qwen4_hc_rmsnorm_4blk_kernel, dim3(4, T), dim3(256), 0, stream,
                               hyper, hc_norm_w, hyper_norm_out, prev_sub_out, prev_inj_logits, D, eps);
        } else {
            hipLaunchKernelGGL(qwen4_hc_rmsnorm_and_inj_kernel, dim3(T), dim3(1024), 0, stream,
                               hyper, hc_norm_w, block_inject_w, hyper_norm_out, hc_inj_out,
                               prev_sub_out, prev_inj_logits, D, eps);
        }
    } else {
        if (prev_sub_out && prev_inj_logits) {
            launch_qwen4_hc_inject(hyper, prev_sub_out, prev_inj_logits, hyper, T, hc_count, D, stream);
        }
        launch_qwen4_rmsnorm(hyper, hc_norm_w, hyper_norm_out, T, hc_count * D, D, eps, stream);
        if (block_inject_w) {
            for (int t = 0; t < T; ++t) {
                launch_qwen4_bf16_gemv(hyper_norm_out + (size_t)t * hc_count * D, block_inject_w,
                                       hc_inj_out + (size_t)t * hc_count, hc_count, hc_count * D, stream);
            }
        }
    }
}

template <int BM>
__global__ void qwen4_hc_down_silu_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int M, int N, int K, float inv_hc) {
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int row = blockIdx.x * nwarps + wid;
    if (row >= N) return;

    int K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w + (size_t)row * K);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int i = lane; i < K8; i += warpSize) {
        uint4 wv = w4[i];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * K)[i];
                acc[m] += q4_dot8_u4(xv, wv);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]) * inv_hc;
            if (lane == 0) out[(size_t)m * N + row] = __float2bfloat16(q4_silu(v));
        }
    }
}

template <int BM>
__global__ void qwen4_hc_down_silu_blk_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    const __hip_bfloat16* __restrict__ w_inj,
    __hip_bfloat16* __restrict__ out_inj,
    int M, int N, int hc_count, int K, float inv_hc) {
    int brow = blockIdx.x;
    bool is_inj = (brow >= N);
    if (brow >= N + hc_count) return;
    int row = is_inj ? (brow - N) : brow;
    int tid = threadIdx.x;
    int wid = tid / warpSize;
    int lane = tid & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;

    int K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_inj ? w_inj : w) + (size_t)row * K);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int i = tid; i < K8; i += blockDim.x) {
        uint4 wv = w4[i];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * K)[i];
                acc[m] += q4_dot8_u4(xv, wv);
            }
        }
    }
    __shared__ float s_red[BM][16];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]);
            if (lane == 0) s_red[m][wid] = v;
        }
    }
    __syncthreads();
    if (tid < M) {
        float sum = 0.0f;
        for (int ww = 0; ww < nwarps; ++ww) sum += s_red[tid][ww];
        if (is_inj) {
            out_inj[(size_t)tid * hc_count + row] = __float2bfloat16(sum);
        } else {
            out[(size_t)tid * N + row] = __float2bfloat16(q4_silu(sum * inv_hc));
        }
    }
}

// Fused [optional prev_sub_out inject -> hyper_out] + HC grouped RMSNorm (-> hyper_norm_out) + HC down*SiLU + HC block_inject_w
// Grid: dim3(lowrank + eff_hc), Block: dim3(512) -> 4 stream groups of 128 threads each (2 waves/stream on wave64).
// Race-free: hyper_in is read-only; ONLY blockIdx.x == 0 writes hyper_norm_out (and distinct hyper_out if prev_sub_out != nullptr).
template <int BM>
__global__ void qwen4_hc_rmsnorm_down_silu_inj_kernel(
    const __hip_bfloat16* __restrict__ hyper_in,
    __hip_bfloat16* __restrict__ hyper_out,
    const __hip_bfloat16* __restrict__ hc_norm_w,
    const __hip_bfloat16* __restrict__ w_down,
    const __hip_bfloat16* __restrict__ w_inj,
    __hip_bfloat16* __restrict__ hyper_norm_out,
    __hip_bfloat16* __restrict__ out_down,
    __hip_bfloat16* __restrict__ out_inj,
    const __hip_bfloat16* __restrict__ prev_sub_out,
    const __hip_bfloat16* __restrict__ prev_inj_logits,
    int M, int N, int eff_hc, int D, float eps, float inv_hc) {
    int brow = blockIdx.x;
    if (brow >= N + eff_hc) return;
    bool is_inj = (brow >= N);
    int row = is_inj ? (brow - N) : brow;

    int tid = threadIdx.x;      // 0..511
    int s = tid >> 7;           // 0..3 stream
    int tid_s = tid & 127;      // 0..127 within stream
    int wid_all = tid / warpSize;
    int lane = tid & (warpSize - 1);
    int wid_s = tid_s / warpSize;
    int nwarps_s = 128 / warpSize;
    int nwarps_all = 512 / warpSize;

    int hc_D = 4 * D;
    const uint4* norm_w4 = reinterpret_cast<const uint4*>(hc_norm_w + (size_t)s * D);
    const uint4* w_row4 = reinterpret_cast<const uint4*>((is_inj ? w_inj : w_down) + ((size_t)row * 4 + s) * D);

    __shared__ float s_ss[4][4];
    __shared__ float s_red[BM][16];

    // Preload norm weights & row weights for D8 == 256 (exact 2 uint4s per thread!)
    uint4 nw0 = norm_w4[tid_s];
    uint4 nw1 = norm_w4[tid_s + 128];
    uint4 wr0 = w_row4[tid_s];
    uint4 wr1 = w_row4[tid_s + 128];

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    auto inject_u4 = [](uint4 xv, uint4 sv, float pw) -> uint4 {
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 s0 = q4_bf16x2_u32_to_f32x2(sv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 s1 = q4_bf16x2_u32_to_f32x2(sv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 s2 = q4_bf16x2_u32_to_f32x2(sv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 s3 = q4_bf16x2_u32_to_f32x2(sv.w);
        uint4 res;
        res.x = q4_f32x2_to_bf16x2_u32(fmaf(pw, s0.x, x0.x), fmaf(pw, s0.y, x0.y));
        res.y = q4_f32x2_to_bf16x2_u32(fmaf(pw, s1.x, x1.x), fmaf(pw, s1.y, x1.y));
        res.z = q4_f32x2_to_bf16x2_u32(fmaf(pw, s2.x, x2.x), fmaf(pw, s2.y, x2.y));
        res.w = q4_f32x2_to_bf16x2_u32(fmaf(pw, s3.x, x3.x), fmaf(pw, s3.y, x3.y));
        return res;
    };

    auto apply_norm_u4 = [](uint4 xv, uint4 wv, float inv) -> uint4 {
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 n0 = q4_bf16x2_u32_to_f32x2(wv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 n1 = q4_bf16x2_u32_to_f32x2(wv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 n2 = q4_bf16x2_u32_to_f32x2(wv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 n3 = q4_bf16x2_u32_to_f32x2(wv.w);
        uint4 nv;
        nv.x = q4_f32x2_to_bf16x2_u32(x0.x * inv * (1.0f + n0.x), x0.y * inv * (1.0f + n0.y));
        nv.y = q4_f32x2_to_bf16x2_u32(x1.x * inv * (1.0f + n1.x), x1.y * inv * (1.0f + n1.y));
        nv.z = q4_f32x2_to_bf16x2_u32(x2.x * inv * (1.0f + n2.x), x2.y * inv * (1.0f + n2.y));
        nv.w = q4_f32x2_to_bf16x2_u32(x3.x * inv * (1.0f + n3.x), x3.y * inv * (1.0f + n3.y));
        return nv;
    };

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            size_t row_off = (size_t)m * hc_D + (size_t)s * D;
            const uint4* x4 = reinterpret_cast<const uint4*>(hyper_in + row_off);
            uint4 xv0 = x4[tid_s];
            uint4 xv1 = x4[tid_s + 128];
            if (prev_sub_out && prev_inj_logits) {
                float pw = 2.0f * q4_sigmoid(__bfloat162float(prev_inj_logits[m * 4 + s]) * 0.25f);
                const uint4* sub4 = reinterpret_cast<const uint4*>(prev_sub_out + (size_t)m * D);
                xv0 = inject_u4(xv0, sub4[tid_s], pw);
                xv1 = inject_u4(xv1, sub4[tid_s + 128], pw);
                if (brow == 0 && hyper_out) {
                    uint4* ho4 = reinterpret_cast<uint4*>(hyper_out + row_off);
                    ho4[tid_s] = xv0;
                    ho4[tid_s + 128] = xv1;
                }
            }
            float ss = q4_dot8_u4(xv0, xv0) + q4_dot8_u4(xv1, xv1);
            ss = q4_warp_sum(ss);
            if (lane == 0) s_ss[s][wid_s] = ss;
            __syncthreads();
            float sum_ss = 0.0f;
            for (int w = 0; w < nwarps_s; ++w) sum_ss += s_ss[s][w];
            float inv = rsqrtf(sum_ss / (float)D + eps);

            uint4 nv0 = apply_norm_u4(xv0, nw0, inv);
            uint4 nv1 = apply_norm_u4(xv1, nw1, inv);
            if (brow == 0) {
                uint4* hn4 = reinterpret_cast<uint4*>(hyper_norm_out + row_off);
                hn4[tid_s] = nv0;
                hn4[tid_s + 128] = nv1;
            }
            acc[m] = q4_dot8_u4(nv0, wr0) + q4_dot8_u4(nv1, wr1);
            if constexpr (BM > 1) __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]);
            if (lane == 0) s_red[m][wid_all] = v;
        }
    }
    __syncthreads();
    if (tid < M) {
        float sum = 0.0f;
        for (int w = 0; w < nwarps_all; ++w) sum += s_red[tid][w];
        if (is_inj) {
            out_inj[(size_t)tid * eff_hc + row] = __float2bfloat16(sum);
        } else {
            out_down[(size_t)tid * N + row] = __float2bfloat16(q4_silu(sum * inv_hc));
        }
    }
}

// Fused NVFP4 HC RMSNorm + Down*SiLU + BlockInject (--fast-fp8)
template <int BM>
__global__ void qwen4_hc_rmsnorm_down_silu_inj_nvfp4_kernel(
    const __hip_bfloat16* __restrict__ hyper_in,
    __hip_bfloat16* __restrict__ hyper_out,
    const __hip_bfloat16* __restrict__ hc_norm_w,
    const uint8_t* __restrict__ w_down_fp4,
    const uint8_t* __restrict__ w_down_sc,
    const __hip_bfloat16* __restrict__ w_inj,
    __hip_bfloat16* __restrict__ hyper_norm_out,
    __hip_bfloat16* __restrict__ out_down,
    __hip_bfloat16* __restrict__ out_inj,
    const __hip_bfloat16* __restrict__ prev_sub_out,
    const __hip_bfloat16* __restrict__ prev_inj_logits,
    int M, int N, int eff_hc, int D, float eps, float inv_hc,
    float w_down_gs) {
    int brow = blockIdx.x;
    if (brow >= N + eff_hc) return;
    bool is_inj = (brow >= N);
    int row = is_inj ? (brow - N) : brow;

    int tid = threadIdx.x;      // 0..511
    int s = tid >> 7;           // 0..3 stream
    int tid_s = tid & 127;      // 0..127 -> exact NVFP4 block index within D=2048!
    int wid_all = tid / warpSize;
    int lane = tid & (warpSize - 1);
    int wid_s = tid_s / warpSize;
    int nwarps_s = 128 / warpSize;
    int nwarps_all = 512 / warpSize;
    int hc_D = 4 * D;

    const uint4* norm_w4 = reinterpret_cast<const uint4*>(hc_norm_w + (size_t)s * D);
    uint4 nw0 = norm_w4[tid_s * 2];
    uint4 nw1 = norm_w4[tid_s * 2 + 1];

    uint2 wfp4_v = make_uint2(0, 0);
    float wfp4_sc = 0.0f;
    uint4 winj0 = make_uint4(0, 0, 0, 0), winj1 = winj0;
    if (is_inj) {
        const uint4* wi4 = reinterpret_cast<const uint4*>(w_inj + ((size_t)row * 4 + s) * D);
        winj0 = wi4[tid_s * 2];
        winj1 = wi4[tid_s * 2 + 1];
    } else {
        size_t blk_idx = ((size_t)row * 4 + s) * (D >> 4) + tid_s;
        wfp4_v = reinterpret_cast<const uint2*>(w_down_fp4)[blk_idx];
        wfp4_sc = q4_fp8_e4m3_to_f32(w_down_sc[blk_idx]);
    }

    __shared__ float s_ss[4][4];
    __shared__ float s_red[BM][16];

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    auto inject_u4 = [](uint4 xv, uint4 sv, float pw) -> uint4 {
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 s0 = q4_bf16x2_u32_to_f32x2(sv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 s1 = q4_bf16x2_u32_to_f32x2(sv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 s2 = q4_bf16x2_u32_to_f32x2(sv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 s3 = q4_bf16x2_u32_to_f32x2(sv.w);
        uint4 res;
        res.x = q4_f32x2_to_bf16x2_u32(fmaf(pw, s0.x, x0.x), fmaf(pw, s0.y, x0.y));
        res.y = q4_f32x2_to_bf16x2_u32(fmaf(pw, s1.x, x1.x), fmaf(pw, s1.y, x1.y));
        res.z = q4_f32x2_to_bf16x2_u32(fmaf(pw, s2.x, x2.x), fmaf(pw, s2.y, x2.y));
        res.w = q4_f32x2_to_bf16x2_u32(fmaf(pw, s3.x, x3.x), fmaf(pw, s3.y, x3.y));
        return res;
    };
    auto apply_norm_u4 = [](uint4 xv, uint4 wv, float inv) -> uint4 {
        float2 x0 = q4_bf16x2_u32_to_f32x2(xv.x); float2 n0 = q4_bf16x2_u32_to_f32x2(wv.x);
        float2 x1 = q4_bf16x2_u32_to_f32x2(xv.y); float2 n1 = q4_bf16x2_u32_to_f32x2(wv.y);
        float2 x2 = q4_bf16x2_u32_to_f32x2(xv.z); float2 n2 = q4_bf16x2_u32_to_f32x2(wv.z);
        float2 x3 = q4_bf16x2_u32_to_f32x2(xv.w); float2 n3 = q4_bf16x2_u32_to_f32x2(wv.w);
        uint4 nv;
        nv.x = q4_f32x2_to_bf16x2_u32(x0.x * inv * (1.0f + n0.x), x0.y * inv * (1.0f + n0.y));
        nv.y = q4_f32x2_to_bf16x2_u32(x1.x * inv * (1.0f + n1.x), x1.y * inv * (1.0f + n1.y));
        nv.z = q4_f32x2_to_bf16x2_u32(x2.x * inv * (1.0f + n2.x), x2.y * inv * (1.0f + n2.y));
        nv.w = q4_f32x2_to_bf16x2_u32(x3.x * inv * (1.0f + n3.x), x3.y * inv * (1.0f + n3.y));
        return nv;
    };

    q4_f32x2_t w_unp[8];
    if (!is_inj) {
        q4_unpack16_e2m1_scaled(wfp4_v.x, wfp4_v.y, wfp4_sc, w_unp);
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            size_t row_off = (size_t)m * hc_D + (size_t)s * D;
            const uint4* x4 = reinterpret_cast<const uint4*>(hyper_in + row_off);
            uint4 xv0 = x4[tid_s * 2];
            uint4 xv1 = x4[tid_s * 2 + 1];
            if (prev_sub_out && prev_inj_logits) {
                float pw = 2.0f * q4_sigmoid(__bfloat162float(prev_inj_logits[m * 4 + s]) * 0.25f);
                const uint4* sub4 = reinterpret_cast<const uint4*>(prev_sub_out + (size_t)m * D);
                xv0 = inject_u4(xv0, sub4[tid_s * 2], pw);
                xv1 = inject_u4(xv1, sub4[tid_s * 2 + 1], pw);
                if (brow == 0 && hyper_out) {
                    uint4* ho4 = reinterpret_cast<uint4*>(hyper_out + row_off);
                    ho4[tid_s * 2] = xv0;
                    ho4[tid_s * 2 + 1] = xv1;
                }
            }
            float ss = q4_dot8_u4(xv0, xv0) + q4_dot8_u4(xv1, xv1);
            ss = q4_warp_sum(ss);
            if (lane == 0) s_ss[s][wid_s] = ss;
            __syncthreads();
            float sum_ss = 0.0f;
            for (int w = 0; w < nwarps_s; ++w) sum_ss += s_ss[s][w];
            float inv = rsqrtf(sum_ss / (float)D + eps);

            uint4 nv0 = apply_norm_u4(xv0, nw0, inv);
            uint4 nv1 = apply_norm_u4(xv1, nw1, inv);
            if (brow == 0) {
                uint4* hn4 = reinterpret_cast<uint4*>(hyper_norm_out + row_off);
                hn4[tid_s * 2] = nv0;
                hn4[tid_s * 2 + 1] = nv1;
            }
            if (is_inj) {
                acc[m] = q4_dot8_u4(nv0, winj0) + q4_dot8_u4(nv1, winj1);
            } else {
                acc[m] = q4_dot16_unpacked(w_unp, nv0, nv1);
            }
            if constexpr (BM > 1) __syncthreads();
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]);
            if (lane == 0) s_red[m][wid_all] = v;
        }
    }
    __syncthreads();
    if (tid < M) {
        float sum = 0.0f;
        for (int w = 0; w < nwarps_all; ++w) sum += s_red[tid][w];
        if (is_inj) {
            out_inj[(size_t)tid * eff_hc + row] = __float2bfloat16(sum);
        } else {
            out_down[(size_t)tid * N + row] = __float2bfloat16(q4_silu(sum * w_down_gs * inv_hc));
        }
    }
}

void launch_qwen4_hc_rmsnorm_down_silu_inj_nvfp4(
    const __hip_bfloat16* hyper_in, __hip_bfloat16* hyper_out,
    const __hip_bfloat16* hc_norm_w,
    const uint8_t* w_down_fp4, const uint8_t* w_down_sc,
    const __hip_bfloat16* w_inj,
    __hip_bfloat16* hyper_norm_out, __hip_bfloat16* out_down, __hip_bfloat16* out_inj,
    int M, int hc_count, int D, int lowrank, float eps, float inv_hc, hipStream_t stream,
    const __hip_bfloat16* prev_sub_out, const __hip_bfloat16* prev_inj_logits,
    float w_down_gs) {
    if (M <= 0 || lowrank <= 0 || D <= 0) return;
    int eff_hc = (w_inj && out_inj && hc_count > 0) ? hc_count : 0;
    dim3 grid(lowrank + eff_hc);
    dim3 block(512);
    if (M == 1) {
        hipLaunchKernelGGL((qwen4_hc_rmsnorm_down_silu_inj_nvfp4_kernel<1>), grid, block, 0, stream,
                           hyper_in, hyper_out, hc_norm_w, w_down_fp4, w_down_sc, w_inj, hyper_norm_out, out_down, out_inj,
                           prev_sub_out, prev_inj_logits, 1, lowrank, eff_hc, D, eps, inv_hc, w_down_gs);
    } else if (M <= 4) {
        hipLaunchKernelGGL((qwen4_hc_rmsnorm_down_silu_inj_nvfp4_kernel<4>), grid, block, 0, stream,
                           hyper_in, hyper_out, hc_norm_w, w_down_fp4, w_down_sc, w_inj, hyper_norm_out, out_down, out_inj,
                           prev_sub_out, prev_inj_logits, M, lowrank, eff_hc, D, eps, inv_hc, w_down_gs);
    } else {
        hipLaunchKernelGGL((qwen4_hc_rmsnorm_down_silu_inj_nvfp4_kernel<8>), grid, block, 0, stream,
                           hyper_in, hyper_out, hc_norm_w, w_down_fp4, w_down_sc, w_inj, hyper_norm_out, out_down, out_inj,
                           prev_sub_out, prev_inj_logits, M, lowrank, eff_hc, D, eps, inv_hc, w_down_gs);
    }
}

// Fused NVFP4 HC Up+Mix (--fast-fp8): 16-lane sub-warps for lowrank<=256 (0 idle lanes!), 32-lane for lowrank<=512!
template <int BM, int SUBW>
__global__ void qwen4_hc_up_mix_nvfp4_kernel(
    const __hip_bfloat16* __restrict__ hc_down,
    const uint8_t* __restrict__ w_up_fp4,
    const uint8_t* __restrict__ w_up_sc,
    const __hip_bfloat16* __restrict__ hyper_norm,
    __hip_bfloat16* __restrict__ mixed_out,
    int M, int hc_count, int D, int lowrank,
    float w_up_gs) {
    int sub_id = threadIdx.x / SUBW;
    int lane_s = threadIdx.x & (SUBW - 1);
    int nsub = blockDim.x / SUBW;
    int d = blockIdx.x * nsub + sub_id;
    if (d >= D) return;

    int num_blks = lowrank >> 4;
    uint4 xv0[BM], xv1[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M && lane_s < num_blks) {
            const uint4* x4 = reinterpret_cast<const uint4*>(hc_down + (size_t)m * lowrank);
            xv0[m] = x4[lane_s * 2];
            xv1[m] = x4[lane_s * 2 + 1];
        } else {
            xv0[m] = make_uint4(0, 0, 0, 0);
            xv1[m] = make_uint4(0, 0, 0, 0);
        }
    }

    float mix[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) mix[m] = 0.0f;

    if (hc_count == 4 && num_blks <= SUBW) {
        size_t b0 = (size_t)(0 * D + d) * num_blks + lane_s;
        size_t b1 = (size_t)(1 * D + d) * num_blks + lane_s;
        size_t b2 = (size_t)(2 * D + d) * num_blks + lane_s;
        size_t b3 = (size_t)(3 * D + d) * num_blks + lane_s;
        const uint2* wp2 = reinterpret_cast<const uint2*>(w_up_fp4);
        uint2 w0 = (lane_s < num_blks) ? wp2[b0] : make_uint2(0, 0);
        uint2 w1 = (lane_s < num_blks) ? wp2[b1] : make_uint2(0, 0);
        uint2 w2 = (lane_s < num_blks) ? wp2[b2] : make_uint2(0, 0);
        uint2 w3 = (lane_s < num_blks) ? wp2[b3] : make_uint2(0, 0);
        float s0 = (lane_s < num_blks) ? q4_fp8_e4m3_to_f32(w_up_sc[b0]) : 0.0f;
        float s1 = (lane_s < num_blks) ? q4_fp8_e4m3_to_f32(w_up_sc[b1]) : 0.0f;
        float s2 = (lane_s < num_blks) ? q4_fp8_e4m3_to_f32(w_up_sc[b2]) : 0.0f;
        float s3 = (lane_s < num_blks) ? q4_fp8_e4m3_to_f32(w_up_sc[b3]) : 0.0f;
        auto sub_sum = [](float v) -> float {
            if constexpr (SUBW == 16) return q4_subwarp16_sum(v);
            else return q4_subwarp32_sum(v);
        };
        auto accum_stream = [&](int st_idx, uint2 wv, float sc) {
            q4_f32x2_t wu[8];
            q4_unpack16_e2m1_scaled(wv.x, wv.y, sc, wu);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    float dm = sub_sum(q4_dot16_unpacked(wu, xv0[m], xv1[m])) * w_up_gs;
                    if (lane_s == 0) {
                        size_t base = (size_t)(m * 4 + st_idx) * D + d;
                        mix[m] += q4_sigmoid(dm) * __bfloat162float(hyper_norm[base]);
                    }
                }
            }
        };
        accum_stream(0, w0, s0);
        accum_stream(1, w1, s1);
        accum_stream(2, w2, s2);
        accum_stream(3, w3, s3);
    }
    if (lane_s == 0) {
        float inv_hc = 1.0f / (float)hc_count;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) mixed_out[(size_t)m * D + d] = __float2bfloat16(mix[m] * inv_hc);
        }
    }
}

void launch_qwen4_hc_up_mix_nvfp4(
    const __hip_bfloat16* hc_down,
    const uint8_t* w_up_fp4, const uint8_t* w_up_sc,
    const __hip_bfloat16* hyper_norm, __hip_bfloat16* mixed_out,
    int M, int hc_count, int D, int lowrank, hipStream_t stream,
    float w_up_gs) {
    if (M <= 0 || D <= 0 || lowrank <= 0) return;
    if ((lowrank >> 4) <= 16) {
        int nsub = 16;
        dim3 grid((D + nsub - 1) / nsub);
        dim3 block(256);
        if (M == 1) {
            hipLaunchKernelGGL((qwen4_hc_up_mix_nvfp4_kernel<1, 16>), grid, block, 0, stream, hc_down, w_up_fp4, w_up_sc, hyper_norm, mixed_out, 1, hc_count, D, lowrank, w_up_gs);
        } else if (M <= 4) {
            hipLaunchKernelGGL((qwen4_hc_up_mix_nvfp4_kernel<4, 16>), grid, block, 0, stream, hc_down, w_up_fp4, w_up_sc, hyper_norm, mixed_out, M, hc_count, D, lowrank, w_up_gs);
        } else {
            hipLaunchKernelGGL((qwen4_hc_up_mix_nvfp4_kernel<8, 16>), grid, block, 0, stream, hc_down, w_up_fp4, w_up_sc, hyper_norm, mixed_out, M, hc_count, D, lowrank, w_up_gs);
        }
        return;
    }
    int nsub = 8;
    dim3 grid((D + nsub - 1) / nsub);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((qwen4_hc_up_mix_nvfp4_kernel<1, 32>), grid, block, 0, stream, hc_down, w_up_fp4, w_up_sc, hyper_norm, mixed_out, 1, hc_count, D, lowrank, w_up_gs);
    } else if (M <= 4) {
        hipLaunchKernelGGL((qwen4_hc_up_mix_nvfp4_kernel<4, 32>), grid, block, 0, stream, hc_down, w_up_fp4, w_up_sc, hyper_norm, mixed_out, M, hc_count, D, lowrank, w_up_gs);
    } else {
        hipLaunchKernelGGL((qwen4_hc_up_mix_nvfp4_kernel<8, 32>), grid, block, 0, stream, hc_down, w_up_fp4, w_up_sc, hyper_norm, mixed_out, M, hc_count, D, lowrank, w_up_gs);
    }
}

// Fused 4-way NVFP4/BF16 GEMV (--fast-fp8): w0, w1 are NVFP4; w2, w3 are NVFP4 if w*_fp4 != nullptr else BF16
template <int BM>
__global__ void qwen4_nvfp4_gemv_4way_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w0_fp4, const uint8_t* __restrict__ w0_sc, int N0, __hip_bfloat16* __restrict__ y0,
    const uint8_t* __restrict__ w1_fp4, const uint8_t* __restrict__ w1_sc, int N1, __hip_bfloat16* __restrict__ y1,
    const uint8_t* __restrict__ w2_fp4, const uint8_t* __restrict__ w2_sc, const __hip_bfloat16* __restrict__ w2_bf16, int N2, __hip_bfloat16* __restrict__ y2,
    const uint8_t* __restrict__ w3_fp4, const uint8_t* __restrict__ w3_sc, const __hip_bfloat16* __restrict__ w3_bf16, int N3, __hip_bfloat16* __restrict__ y3,
    int M, int K,
    float gs0, float gs1, float gs2, float gs3) {
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int row = blockIdx.x * nwarps + wid;
    int N_tot = N0 + N1 + N2 + N3;
    if (row >= N_tot) return;

    const uint8_t* wf = nullptr;
    const uint8_t* ws = nullptr;
    const __hip_bfloat16* wb = nullptr;
    __hip_bfloat16* y_ptr = nullptr;
    int lrow = 0, lN = 0;
    float lgs = 1.0f;
    if (row < N0) {
        wf = w0_fp4; ws = w0_sc; y_ptr = y0; lrow = row; lN = N0; lgs = gs0;
    } else if (row < N0 + N1) {
        wf = w1_fp4; ws = w1_sc; y_ptr = y1; lrow = row - N0; lN = N1; lgs = gs1;
    } else if (row < N0 + N1 + N2) {
        wf = w2_fp4; ws = w2_sc; wb = w2_bf16; y_ptr = y2; lrow = row - N0 - N1; lN = N2; lgs = gs2;
    } else {
        wf = w3_fp4; ws = w3_sc; wb = w3_bf16; y_ptr = y3; lrow = row - N0 - N1 - N2; lN = N3; lgs = gs3;
    }

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    if (wf) {
        typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
        int num_pairs = K >> 5;
        const u32x4_t* wp4 = reinterpret_cast<const u32x4_t*>(wf + (size_t)lrow * (K >> 1));
        const uint16_t* sp2 = reinterpret_cast<const uint16_t*>(ws + (size_t)lrow * (K >> 4));
        for (int p = lane; p < num_pairs; p += warpSize) {
            u32x4_t bv = __builtin_nontemporal_load(wp4 + p);
            uint16_t sc_pk = __builtin_nontemporal_load(sp2 + p);
            float s0 = q4_fp8_e4m3_to_f32(sc_pk & 0xFFu);
            float s1 = q4_fp8_e4m3_to_f32(sc_pk >> 8);
            if constexpr (BM == 1) {
                const uint4* x4 = reinterpret_cast<const uint4*>(x);
                float lut = q4_init_e2m1_lut();
                acc[0] += q4_dot16_e2m1_scaled(lut, bv[0], bv[1], s0, x4[p * 4], x4[p * 4 + 1])
                        + q4_dot16_e2m1_scaled(lut, bv[2], bv[3], s1, x4[p * 4 + 2], x4[p * 4 + 3]);
            } else {
                q4_f32x2_t wa[8], wb_u[8];
                q4_unpack16_e2m1_scaled(bv[0], bv[1], s0, wa);
                q4_unpack16_e2m1_scaled(bv[2], bv[3], s1, wb_u);
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < M) {
                        const uint4* x4 = reinterpret_cast<const uint4*>(x + (size_t)m * K);
                        acc[m] += q4_dot16_unpacked(wa, x4[p * 4], x4[p * 4 + 1])
                                + q4_dot16_unpacked(wb_u, x4[p * 4 + 2], x4[p * 4 + 3]);
                    }
                }
            }
        }
    } else {
        int K8 = K >> 3;
        const uint4* w4 = reinterpret_cast<const uint4*>(wb + (size_t)lrow * K);
        for (int i = lane; i < K8; i += warpSize) {
            uint4 wv = w4[i];
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * K)[i];
                    acc[m] += q4_dot8_u4(xv, wv);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]) * lgs;
            if (lane == 0) y_ptr[(size_t)m * lN + lrow] = __float2bfloat16(v);
        }
    }
}

void launch_qwen4_nvfp4_gemv_4way(
    const __hip_bfloat16* x,
    const uint8_t* w0_fp4, const uint8_t* w0_sc, int N0, __hip_bfloat16* y0,
    const uint8_t* w1_fp4, const uint8_t* w1_sc, int N1, __hip_bfloat16* y1,
    const uint8_t* w2_fp4, const uint8_t* w2_sc, const __hip_bfloat16* w2_bf16, int N2, __hip_bfloat16* y2,
    const uint8_t* w3_fp4, const uint8_t* w3_sc, const __hip_bfloat16* w3_bf16, int N3, __hip_bfloat16* y3,
    int M, int K, hipStream_t stream,
    float gs0, float gs1, float gs2, float gs3) {
    int N_tot = N0 + N1 + N2 + N3;
    if (M <= 0 || N_tot <= 0 || K <= 0) return;
    int ws = q4_host_warp_size();
    int nwarps = 256 / ws;
    dim3 grid((N_tot + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((qwen4_nvfp4_gemv_4way_kernel<1>), grid, block, 0, stream,
                           x, w0_fp4, w0_sc, N0, y0, w1_fp4, w1_sc, N1, y1, w2_fp4, w2_sc, w2_bf16, N2, y2, w3_fp4, w3_sc, w3_bf16, N3, y3, 1, K,
                           gs0, gs1, gs2, gs3);
    } else if (M <= 4) {
        hipLaunchKernelGGL((qwen4_nvfp4_gemv_4way_kernel<4>), grid, block, 0, stream,
                           x, w0_fp4, w0_sc, N0, y0, w1_fp4, w1_sc, N1, y1, w2_fp4, w2_sc, w2_bf16, N2, y2, w3_fp4, w3_sc, w3_bf16, N3, y3, M, K,
                           gs0, gs1, gs2, gs3);
    } else {
        hipLaunchKernelGGL((qwen4_nvfp4_gemv_4way_kernel<8>), grid, block, 0, stream,
                           x, w0_fp4, w0_sc, N0, y0, w1_fp4, w1_sc, N1, y1, w2_fp4, w2_sc, w2_bf16, N2, y2, w3_fp4, w3_sc, w3_bf16, N3, y3, M, K,
                           gs0, gs1, gs2, gs3);
    }
}

void launch_qwen4_hc_rmsnorm_down_silu_inj(
    const __hip_bfloat16* hyper_in,
    __hip_bfloat16* hyper_out,
    const __hip_bfloat16* hc_norm_w,
    const __hip_bfloat16* w_down,
    const __hip_bfloat16* w_inj,
    __hip_bfloat16* hyper_norm_out,
    __hip_bfloat16* out_down,
    __hip_bfloat16* out_inj,
    int M, int hc_count, int D, int lowrank, float eps, float inv_hc, hipStream_t stream,
    const __hip_bfloat16* prev_sub_out,
    const __hip_bfloat16* prev_inj_logits) {
    if (M <= 0 || lowrank <= 0 || D <= 0) return;
    int eff_hc = (w_inj && out_inj && hc_count > 0) ? hc_count : 0;
    if (hc_count == 4 && D == 2048 && M <= 8 && (!prev_sub_out || (hyper_out && hyper_out != hyper_in))) {
        dim3 grid(lowrank + eff_hc);
        dim3 block(512);
        if (M == 1) {
            hipLaunchKernelGGL((qwen4_hc_rmsnorm_down_silu_inj_kernel<1>), grid, block, 0, stream,
                               hyper_in, hyper_out, hc_norm_w, w_down, w_inj, hyper_norm_out, out_down, out_inj,
                               prev_sub_out, prev_inj_logits, 1, lowrank, eff_hc, D, eps, inv_hc);
        } else if (M <= 4) {
            hipLaunchKernelGGL((qwen4_hc_rmsnorm_down_silu_inj_kernel<4>), grid, block, 0, stream,
                               hyper_in, hyper_out, hc_norm_w, w_down, w_inj, hyper_norm_out, out_down, out_inj,
                               prev_sub_out, prev_inj_logits, M, lowrank, eff_hc, D, eps, inv_hc);
        } else {
            hipLaunchKernelGGL((qwen4_hc_rmsnorm_down_silu_inj_kernel<8>), grid, block, 0, stream,
                               hyper_in, hyper_out, hc_norm_w, w_down, w_inj, hyper_norm_out, out_down, out_inj,
                               prev_sub_out, prev_inj_logits, M, lowrank, eff_hc, D, eps, inv_hc);
        }
        return;
    }
    // Generic fallback
    __hip_bfloat16* h_dst = (prev_sub_out && hyper_out) ? hyper_out : const_cast<__hip_bfloat16*>(hyper_in);
    if (prev_sub_out && hyper_out && hyper_out != hyper_in) {
        (void)hipMemcpyAsync(hyper_out, hyper_in, sizeof(__hip_bfloat16) * (size_t)M * hc_count * D, hipMemcpyDeviceToDevice, stream);
    }
    launch_qwen4_hc_rmsnorm_and_inj(h_dst, hc_norm_w, nullptr, hyper_norm_out, nullptr, M, hc_count, D, eps, stream, prev_sub_out, prev_inj_logits);
    launch_qwen4_hc_down_silu(hyper_norm_out, w_down, out_down, M, lowrank, hc_count * D, inv_hc, stream, w_inj, out_inj, eff_hc);
}

void launch_qwen4_hc_down_silu(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int M, int N, int K, float inv_hc, hipStream_t stream,
    const __hip_bfloat16* w_inj, __hip_bfloat16* out_inj, int hc_count) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    int eff_hc = (w_inj && out_inj && hc_count > 0) ? hc_count : 0;
    if (N <= 1024 && K >= 2048) {
        int threads = (K >= 4096) ? 512 : 256;
        dim3 grid(N + eff_hc);
        dim3 block(threads);
        if (M == 1) {
            hipLaunchKernelGGL((qwen4_hc_down_silu_blk_kernel<1>), grid, block, 0, stream, x, w, out, w_inj, out_inj, 1, N, eff_hc, K, inv_hc);
        } else if (M <= 4) {
            hipLaunchKernelGGL((qwen4_hc_down_silu_blk_kernel<4>), grid, block, 0, stream, x, w, out, w_inj, out_inj, M, N, eff_hc, K, inv_hc);
        } else {
            hipLaunchKernelGGL((qwen4_hc_down_silu_blk_kernel<8>), grid, block, 0, stream, x, w, out, w_inj, out_inj, M, N, eff_hc, K, inv_hc);
        }
        return;
    }
    int ws = q4_host_warp_size();
    int nwarps = (N <= 512) ? 2 : (256 / ws);
    dim3 grid((N + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((qwen4_hc_down_silu_kernel<1>), grid, block, 0, stream, x, w, out, 1, N, K, inv_hc);
    } else if (M <= 4) {
        hipLaunchKernelGGL((qwen4_hc_down_silu_kernel<4>), grid, block, 0, stream, x, w, out, M, N, K, inv_hc);
    } else {
        hipLaunchKernelGGL((qwen4_hc_down_silu_kernel<8>), grid, block, 0, stream, x, w, out, M, N, K, inv_hc);
    }
    if (eff_hc > 0) {
        for (int m = 0; m < M; ++m) {
            launch_qwen4_bf16_gemv(x + (size_t)m * K, w_inj, out_inj + (size_t)m * eff_hc, eff_hc, K, stream);
        }
    }
}

template <int BM>
__global__ void qwen4_hc_up_mix_kernel(
    const __hip_bfloat16* __restrict__ hc_down,
    const __hip_bfloat16* __restrict__ w_up,
    const __hip_bfloat16* __restrict__ hyper_norm,
    __hip_bfloat16* __restrict__ mixed_out,
    int M, int hc_count, int D, int lowrank) {
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int d = blockIdx.x * nwarps + wid;
    if (d >= D) return;

    int K8 = lowrank >> 3;
    float mix[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) mix[m] = 0.0f;

    if (K8 <= warpSize && hc_count == 4) {
        // Overlap all 4 stream weight loads in flight (4x HBM MLP!)
        uint4 xv[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            xv[m] = (m < M && lane < K8)
                        ? reinterpret_cast<const uint4*>(hc_down + (size_t)m * lowrank)[lane]
                        : make_uint4(0, 0, 0, 0);
        }
        uint4 wv0 = (lane < K8) ? reinterpret_cast<const uint4*>(w_up + (size_t)(0 * D + d) * lowrank)[lane] : make_uint4(0, 0, 0, 0);
        uint4 wv1 = (lane < K8) ? reinterpret_cast<const uint4*>(w_up + (size_t)(1 * D + d) * lowrank)[lane] : make_uint4(0, 0, 0, 0);
        uint4 wv2 = (lane < K8) ? reinterpret_cast<const uint4*>(w_up + (size_t)(2 * D + d) * lowrank)[lane] : make_uint4(0, 0, 0, 0);
        uint4 wv3 = (lane < K8) ? reinterpret_cast<const uint4*>(w_up + (size_t)(3 * D + d) * lowrank)[lane] : make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float d0 = q4_warp_sum((lane < K8) ? q4_dot8_u4(xv[m], wv0) : 0.0f);
                float d1 = q4_warp_sum((lane < K8) ? q4_dot8_u4(xv[m], wv1) : 0.0f);
                float d2 = q4_warp_sum((lane < K8) ? q4_dot8_u4(xv[m], wv2) : 0.0f);
                float d3 = q4_warp_sum((lane < K8) ? q4_dot8_u4(xv[m], wv3) : 0.0f);
                if (lane == 0) {
                    size_t base = (size_t)(m * 4) * D + d;
                    mix[m] = q4_sigmoid(d0) * __bfloat162float(hyper_norm[base + 0 * D])
                           + q4_sigmoid(d1) * __bfloat162float(hyper_norm[base + 1 * D])
                           + q4_sigmoid(d2) * __bfloat162float(hyper_norm[base + 2 * D])
                           + q4_sigmoid(d3) * __bfloat162float(hyper_norm[base + 3 * D]);
                }
            }
        }
    } else if (K8 <= warpSize) {
        // Entire hc_down[m] fits in 1 uint4/lane (e.g., lowrank=512 -> K8=64 == wave64!)
        uint4 xv[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            xv[m] = (m < M && lane < K8)
                        ? reinterpret_cast<const uint4*>(hc_down + (size_t)m * lowrank)[lane]
                        : make_uint4(0, 0, 0, 0);
        }
        for (int s = 0; s < hc_count; ++s) {
            uint4 wv = (lane < K8)
                           ? reinterpret_cast<const uint4*>(w_up + (size_t)(s * D + d) * lowrank)[lane]
                           : make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    float dot = q4_warp_sum((lane < K8) ? q4_dot8_u4(xv[m], wv) : 0.0f);
                    if (lane == 0) {
                        float hn = __bfloat162float(hyper_norm[(size_t)(m * hc_count + s) * D + d]);
                        mix[m] += q4_sigmoid(dot) * hn;
                    }
                }
            }
        }
    } else {
        for (int s = 0; s < hc_count; ++s) {
            const uint4* w4 = reinterpret_cast<const uint4*>(w_up + (size_t)(s * D + d) * lowrank);
            float acc[BM];
            #pragma unroll
            for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
            for (int i = lane; i < K8; i += warpSize) {
                uint4 wv = w4[i];
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < M) {
                        uint4 xv = reinterpret_cast<const uint4*>(hc_down + (size_t)m * lowrank)[i];
                        acc[m] += q4_dot8_u4(xv, wv);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    float dot = q4_warp_sum(acc[m]);
                    if (lane == 0) {
                        float hn = __bfloat162float(hyper_norm[(size_t)(m * hc_count + s) * D + d]);
                        mix[m] += q4_sigmoid(dot) * hn;
                    }
                }
            }
        }
    }

    if (lane == 0) {
        float inv_hc = 1.0f / (float)hc_count;
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) mixed_out[(size_t)m * D + d] = __float2bfloat16(mix[m] * inv_hc);
        }
    }
}

// 32-lane sub-warp BF16 HC Up+Mix for lowrank<=256 (K8<=32): 0 idle lanes on wave64!
template <int BM>
__global__ void qwen4_hc_up_mix_sub32_kernel(
    const __hip_bfloat16* __restrict__ hc_down,
    const __hip_bfloat16* __restrict__ w_up,
    const __hip_bfloat16* __restrict__ hyper_norm,
    __hip_bfloat16* __restrict__ mixed_out,
    int M, int hc_count, int D, int lowrank) {
    int sub_id = threadIdx.x >> 5;
    int lane32 = threadIdx.x & 31;
    int nsub = blockDim.x >> 5;
    int d = blockIdx.x * nsub + sub_id;
    if (d >= D) return;

    int K8 = lowrank >> 3;
    uint4 xv[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        xv[m] = (m < M && lane32 < K8)
                    ? reinterpret_cast<const uint4*>(hc_down + (size_t)m * lowrank)[lane32]
                    : make_uint4(0, 0, 0, 0);
    }
    uint4 wv0 = (lane32 < K8) ? reinterpret_cast<const uint4*>(w_up + (size_t)(0 * D + d) * lowrank)[lane32] : make_uint4(0, 0, 0, 0);
    uint4 wv1 = (lane32 < K8) ? reinterpret_cast<const uint4*>(w_up + (size_t)(1 * D + d) * lowrank)[lane32] : make_uint4(0, 0, 0, 0);
    uint4 wv2 = (lane32 < K8) ? reinterpret_cast<const uint4*>(w_up + (size_t)(2 * D + d) * lowrank)[lane32] : make_uint4(0, 0, 0, 0);
    uint4 wv3 = (lane32 < K8) ? reinterpret_cast<const uint4*>(w_up + (size_t)(3 * D + d) * lowrank)[lane32] : make_uint4(0, 0, 0, 0);
    float inv_hc = 1.0f / (float)hc_count;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float d0 = q4_subwarp32_sum((lane32 < K8) ? q4_dot8_u4(xv[m], wv0) : 0.0f);
            float d1 = q4_subwarp32_sum((lane32 < K8) ? q4_dot8_u4(xv[m], wv1) : 0.0f);
            float d2 = q4_subwarp32_sum((lane32 < K8) ? q4_dot8_u4(xv[m], wv2) : 0.0f);
            float d3 = q4_subwarp32_sum((lane32 < K8) ? q4_dot8_u4(xv[m], wv3) : 0.0f);
            if (lane32 == 0) {
                size_t base = (size_t)(m * 4) * D + d;
                float mix = q4_sigmoid(d0) * __bfloat162float(hyper_norm[base + 0 * D])
                          + q4_sigmoid(d1) * __bfloat162float(hyper_norm[base + 1 * D])
                          + q4_sigmoid(d2) * __bfloat162float(hyper_norm[base + 2 * D])
                          + q4_sigmoid(d3) * __bfloat162float(hyper_norm[base + 3 * D]);
                mixed_out[(size_t)m * D + d] = __float2bfloat16(mix * inv_hc);
            }
        }
    }
}

void launch_qwen4_hc_up_mix(
    const __hip_bfloat16* hc_down, const __hip_bfloat16* w_up,
    const __hip_bfloat16* hyper_norm, __hip_bfloat16* mixed_out,
    int M, int hc_count, int D, int lowrank, hipStream_t stream) {
    if (M <= 0 || D <= 0 || lowrank <= 0) return;
    if (hc_count == 4 && (lowrank & 7) == 0 && (lowrank >> 3) <= 32) {
        int nsub = 8;
        dim3 grid((D + nsub - 1) / nsub);
        dim3 block(256);
        if (M == 1) {
            hipLaunchKernelGGL((qwen4_hc_up_mix_sub32_kernel<1>), grid, block, 0, stream, hc_down, w_up, hyper_norm, mixed_out, 1, hc_count, D, lowrank);
        } else if (M <= 4) {
            hipLaunchKernelGGL((qwen4_hc_up_mix_sub32_kernel<4>), grid, block, 0, stream, hc_down, w_up, hyper_norm, mixed_out, M, hc_count, D, lowrank);
        } else {
            hipLaunchKernelGGL((qwen4_hc_up_mix_sub32_kernel<8>), grid, block, 0, stream, hc_down, w_up, hyper_norm, mixed_out, M, hc_count, D, lowrank);
        }
        return;
    }
    int ws = q4_host_warp_size();
    int nwarps = 256 / ws;
    dim3 grid((D + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((qwen4_hc_up_mix_kernel<1>), grid, block, 0, stream, hc_down, w_up, hyper_norm, mixed_out, 1, hc_count, D, lowrank);
    } else if (M <= 4) {
        hipLaunchKernelGGL((qwen4_hc_up_mix_kernel<4>), grid, block, 0, stream, hc_down, w_up, hyper_norm, mixed_out, M, hc_count, D, lowrank);
    } else {
        hipLaunchKernelGGL((qwen4_hc_up_mix_kernel<8>), grid, block, 0, stream, hc_down, w_up, hyper_norm, mixed_out, M, hc_count, D, lowrank);
    }
}

template <int BM>
__global__ void qwen4_shared_gate_up_swiglu_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w_gate,
    const __hip_bfloat16* __restrict__ w_up,
    const __hip_bfloat16* __restrict__ w_glogit,
    __hip_bfloat16* __restrict__ act_out,
    __hip_bfloat16* __restrict__ glogit_out,
    int M, int sh_inter, int D) {
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int row = blockIdx.x * nwarps + wid;
    if (row > sh_inter) return;

    int D8 = D >> 3;
    if (row == sh_inter) {
        // Compute shared_expert_gate scalar logit for each m
        const uint4* wg4 = reinterpret_cast<const uint4*>(w_glogit);
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
        for (int i = lane; i < D8; i += warpSize) {
            uint4 wv = wg4[i];
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * D)[i];
                    acc[m] += q4_dot8_u4(xv, wv);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float v = q4_warp_sum(acc[m]);
                if (lane == 0) glogit_out[m] = __float2bfloat16(v);
            }
        }
        return;
    }

    const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + (size_t)row * D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w_up + (size_t)row * D);
    float ag[BM], au[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int i = lane; i < D8; i += warpSize) {
        uint4 wgv = wg4[i];
        uint4 wuv = wu4[i];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * D)[i];
                ag[m] += q4_dot8_u4(xv, wgv);
                au[m] += q4_dot8_u4(xv, wuv);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float vg = q4_warp_sum(ag[m]);
            float vu = q4_warp_sum(au[m]);
            if (lane == 0) act_out[(size_t)m * sh_inter + row] = __float2bfloat16(q4_silu(vg) * vu);
        }
    }
}

template <int BM>
__global__ void qwen4_shared_gate_up_swiglu_blk_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w_gate,
    const __hip_bfloat16* __restrict__ w_up,
    const __hip_bfloat16* __restrict__ w_glogit,
    __hip_bfloat16* __restrict__ act_out,
    __hip_bfloat16* __restrict__ glogit_out,
    int M, int sh_inter, int D) {
    int row = blockIdx.x;
    if (row > sh_inter) return;
    int tid = threadIdx.x;
    int wid = tid / warpSize;
    int lane = tid & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int D8 = D >> 3;

    if (row == sh_inter) {
        const uint4* wg4 = reinterpret_cast<const uint4*>(w_glogit);
        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
        for (int i = tid; i < D8; i += blockDim.x) {
            uint4 wv = wg4[i];
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * D)[i];
                    acc[m] += q4_dot8_u4(xv, wv);
                }
            }
        }
        __shared__ float s_g[BM][8];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float v = q4_warp_sum(acc[m]);
                if (lane == 0) s_g[m][wid] = v;
            }
        }
        __syncthreads();
        if (tid < M) {
            float sum = 0.0f;
            for (int ww = 0; ww < nwarps; ++ww) sum += s_g[tid][ww];
            glogit_out[tid] = __float2bfloat16(sum);
        }
        return;
    }

    const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate + (size_t)row * D);
    const uint4* wu4 = reinterpret_cast<const uint4*>(w_up + (size_t)row * D);
    float ag[BM], au[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int i = tid; i < D8; i += blockDim.x) {
        uint4 wgv = wg4[i];
        uint4 wuv = wu4[i];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * D)[i];
                ag[m] += q4_dot8_u4(xv, wgv);
                au[m] += q4_dot8_u4(xv, wuv);
            }
        }
    }
    __shared__ float s_ag[BM][8];
    __shared__ float s_au[BM][8];
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float vg = q4_warp_sum(ag[m]);
            float vu = q4_warp_sum(au[m]);
            if (lane == 0) { s_ag[m][wid] = vg; s_au[m][wid] = vu; }
        }
    }
    __syncthreads();
    if (tid < M) {
        float vg = 0.0f, vu = 0.0f;
        for (int ww = 0; ww < nwarps; ++ww) { vg += s_ag[tid][ww]; vu += s_au[tid][ww]; }
        act_out[(size_t)tid * sh_inter + row] = __float2bfloat16(q4_silu(vg) * vu);
    }
}

void launch_qwen4_shared_gate_up_swiglu(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w_gate, const __hip_bfloat16* w_up,
    const __hip_bfloat16* w_glogit,
    __hip_bfloat16* act_out, __hip_bfloat16* glogit_out,
    int M, int sh_inter, int D, hipStream_t stream) {
    if (M <= 0 || sh_inter <= 0 || D <= 0) return;
    if (sh_inter <= 1024 && D >= 1024) {
        dim3 grid(sh_inter + 1);
        dim3 block(256);
        if (M == 1) {
            hipLaunchKernelGGL((qwen4_shared_gate_up_swiglu_blk_kernel<1>), grid, block, 0, stream, x, w_gate, w_up, w_glogit, act_out, glogit_out, 1, sh_inter, D);
        } else if (M <= 4) {
            hipLaunchKernelGGL((qwen4_shared_gate_up_swiglu_blk_kernel<4>), grid, block, 0, stream, x, w_gate, w_up, w_glogit, act_out, glogit_out, M, sh_inter, D);
        } else {
            hipLaunchKernelGGL((qwen4_shared_gate_up_swiglu_blk_kernel<8>), grid, block, 0, stream, x, w_gate, w_up, w_glogit, act_out, glogit_out, M, sh_inter, D);
        }
        return;
    }
    int ws = q4_host_warp_size();
    int nwarps = 2;
    dim3 grid((sh_inter + 1 + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((qwen4_shared_gate_up_swiglu_kernel<1>), grid, block, 0, stream, x, w_gate, w_up, w_glogit, act_out, glogit_out, 1, sh_inter, D);
    } else if (M <= 4) {
        hipLaunchKernelGGL((qwen4_shared_gate_up_swiglu_kernel<4>), grid, block, 0, stream, x, w_gate, w_up, w_glogit, act_out, glogit_out, M, sh_inter, D);
    } else {
        hipLaunchKernelGGL((qwen4_shared_gate_up_swiglu_kernel<8>), grid, block, 0, stream, x, w_gate, w_up, w_glogit, act_out, glogit_out, M, sh_inter, D);
    }
}

template <int BM>
__global__ void qwen4_shared_down_add_kernel(
    const __hip_bfloat16* __restrict__ act,
    const __hip_bfloat16* __restrict__ w_down,
    const __hip_bfloat16* __restrict__ glogit,
    __hip_bfloat16* __restrict__ moe_inout,
    int M, int D, int sh_inter) {
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int d = blockIdx.x * nwarps + wid;
    if (d >= D) return;

    int K8 = sh_inter >> 3;
    const uint4* wd4 = reinterpret_cast<const uint4*>(w_down + (size_t)d * sh_inter);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int i = lane; i < K8; i += warpSize) {
        uint4 wv = wd4[i];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(act + (size_t)m * sh_inter)[i];
                acc[m] += q4_dot8_u4(xv, wv);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]);
            if (lane == 0) {
                float g = q4_sigmoid(__bfloat162float(glogit[m]));
                float cur = __bfloat162float(moe_inout[(size_t)m * D + d]);
                moe_inout[(size_t)m * D + d] = __float2bfloat16(cur + g * v);
            }
        }
    }
}

void launch_qwen4_shared_down_add(
    const __hip_bfloat16* act, const __hip_bfloat16* w_down,
    const __hip_bfloat16* glogit, __hip_bfloat16* moe_inout,
    int M, int D, int sh_inter, hipStream_t stream) {
    if (M <= 0 || D <= 0 || sh_inter <= 0) return;
    int ws = q4_host_warp_size();
    int nwarps = 256 / ws;
    dim3 grid((D + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((qwen4_shared_down_add_kernel<1>), grid, block, 0, stream, act, w_down, glogit, moe_inout, 1, D, sh_inter);
    } else if (M <= 4) {
        hipLaunchKernelGGL((qwen4_shared_down_add_kernel<4>), grid, block, 0, stream, act, w_down, glogit, moe_inout, M, D, sh_inter);
    } else {
        hipLaunchKernelGGL((qwen4_shared_down_add_kernel<8>), grid, block, 0, stream, act, w_down, glogit, moe_inout, M, D, sh_inter);
    }
}

template <int BM>
__global__ void qwen4_bf16_gemv_4way_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w0, int N0, __hip_bfloat16* __restrict__ y0,
    const __hip_bfloat16* __restrict__ w1, int N1, __hip_bfloat16* __restrict__ y1,
    const __hip_bfloat16* __restrict__ w2, int N2, __hip_bfloat16* __restrict__ y2,
    const __hip_bfloat16* __restrict__ w3, int N3, __hip_bfloat16* __restrict__ y3,
    int M, int K) {
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int row = blockIdx.x * nwarps + wid;
    int N_tot = N0 + N1 + N2 + N3;
    if (row >= N_tot) return;

    const __hip_bfloat16* w_ptr;
    __hip_bfloat16* y_ptr;
    int lrow, lN;
    if (row < N0) {
        w_ptr = w0; y_ptr = y0; lrow = row; lN = N0;
    } else if (row < N0 + N1) {
        w_ptr = w1; y_ptr = y1; lrow = row - N0; lN = N1;
    } else if (row < N0 + N1 + N2) {
        w_ptr = w2; y_ptr = y2; lrow = row - N0 - N1; lN = N2;
    } else {
        w_ptr = w3; y_ptr = y3; lrow = row - N0 - N1 - N2; lN = N3;
    }

    int K8 = K >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_ptr + (size_t)lrow * K);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int i = lane; i < K8; i += warpSize) {
        uint4 wv = w4[i];
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(x + (size_t)m * K)[i];
                acc[m] += q4_dot8_u4(xv, wv);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]);
            if (lane == 0) y_ptr[(size_t)m * lN + lrow] = __float2bfloat16(v);
        }
    }
}

template <int BM>
__global__ void qwen4_bf16_gemv_4way_mb_lds_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w0, int N0, __hip_bfloat16* __restrict__ y0,
    const __hip_bfloat16* __restrict__ w1, int N1, __hip_bfloat16* __restrict__ y1,
    const __hip_bfloat16* __restrict__ w2, int N2, __hip_bfloat16* __restrict__ y2,
    const __hip_bfloat16* __restrict__ w3, int N3, __hip_bfloat16* __restrict__ y3,
    int M, int K) {
    __shared__ uint4 s_x[2048];
    int K8 = K >> 3;
    int total_x = M * K8;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < total_x; i += blockDim.x) {
        s_x[i] = x4[i];
    }
    __syncthreads();

    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int row = blockIdx.x * nwarps + wid;
    int N_tot = N0 + N1 + N2 + N3;
    if (row >= N_tot) return;

    const __hip_bfloat16* w_ptr;
    __hip_bfloat16* y_ptr;
    int lrow, lN;
    if (row < N0) {
        w_ptr = w0; y_ptr = y0; lrow = row; lN = N0;
    } else if (row < N0 + N1) {
        w_ptr = w1; y_ptr = y1; lrow = row - N0; lN = N1;
    } else if (row < N0 + N1 + N2) {
        w_ptr = w2; y_ptr = y2; lrow = row - N0 - N1; lN = N2;
    } else {
        w_ptr = w3; y_ptr = y3; lrow = row - N0 - N1 - N2; lN = N3;
    }

    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    const u32x4_t* w4 = reinterpret_cast<const u32x4_t*>(w_ptr + (size_t)lrow * K);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int i = lane; i < K8; i += warpSize) {
        u32x4_t wv = __builtin_nontemporal_load(w4 + i);
        uint4 wv4 = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = s_x[m * K8 + i];
                acc[m] += q4_dot8_u4(xv, wv4);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]);
            if (lane == 0) y_ptr[(size_t)m * lN + lrow] = __float2bfloat16(v);
        }
    }
}

template <int NR>
__global__ void qwen4_bf16_gemv_4way_m1_lds_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w0, int N0, __hip_bfloat16* __restrict__ y0,
    const __hip_bfloat16* __restrict__ w1, int N1, __hip_bfloat16* __restrict__ y1,
    const __hip_bfloat16* __restrict__ w2, int N2, __hip_bfloat16* __restrict__ y2,
    const __hip_bfloat16* __restrict__ w3, int N3, __hip_bfloat16* __restrict__ y3,
    int K) {
    __shared__ uint4 s_x[512];
    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        s_x[i] = x4[i];
    }
    __syncthreads();

    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int nwarps = blockDim.x / warpSize;
    int base_row = (blockIdx.x * nwarps + wid) * NR;
    int N_tot = N0 + N1 + N2 + N3;
    if (base_row >= N_tot) return;

    const uint4* w_rows[NR];
    __hip_bfloat16* y_ptrs[NR];
    int lrows[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = base_row + r;
        if (row < N0) {
            w_rows[r] = reinterpret_cast<const uint4*>(w0 + (size_t)row * K);
            y_ptrs[r] = y0; lrows[r] = row;
        } else if (row < N0 + N1) {
            int lr = row - N0;
            w_rows[r] = reinterpret_cast<const uint4*>(w1 + (size_t)lr * K);
            y_ptrs[r] = y1; lrows[r] = lr;
        } else if (row < N0 + N1 + N2) {
            int lr = row - N0 - N1;
            w_rows[r] = reinterpret_cast<const uint4*>(w2 + (size_t)lr * K);
            y_ptrs[r] = y2; lrows[r] = lr;
        } else if (row < N_tot) {
            int lr = row - N0 - N1 - N2;
            w_rows[r] = reinterpret_cast<const uint4*>(w3 + (size_t)lr * K);
            y_ptrs[r] = y3; lrows[r] = lr;
        } else {
            w_rows[r] = nullptr; y_ptrs[r] = nullptr; lrows[r] = 0;
        }
    }

    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    for (int i = lane; i < K8; i += warpSize) {
        uint4 xv = s_x[i];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            if (w_rows[r]) {
                u32x4_t wv = __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(w_rows[r]) + i);
                acc[r] += q4_dot8_u4(xv, make_uint4(wv[0], wv[1], wv[2], wv[3]));
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        if (y_ptrs[r]) {
            float v = q4_warp_sum(acc[r]);
            if (lane == 0) y_ptrs[r][lrows[r]] = __float2bfloat16(v);
        }
    }
}

template <int BLK>
__global__ void qwen4_bf16_gemv_4way_m1_rpb_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w0, int N0, __hip_bfloat16* __restrict__ y0,
    const __hip_bfloat16* __restrict__ w1, int N1, __hip_bfloat16* __restrict__ y1,
    const __hip_bfloat16* __restrict__ w2, int N2, __hip_bfloat16* __restrict__ y2,
    const __hip_bfloat16* __restrict__ w3, int N3, __hip_bfloat16* __restrict__ y3,
    int K) {
    int row = blockIdx.x;
    int N_tot = N0 + N1 + N2 + N3;
    if (row >= N_tot) return;

    const __hip_bfloat16* w_row = nullptr;
    __hip_bfloat16* y_ptr = nullptr;
    int lrow = 0;
    if (row < N0) {
        w_row = w0 + (size_t)row * K; y_ptr = y0; lrow = row;
    } else if (row < N0 + N1) {
        lrow = row - N0; w_row = w1 + (size_t)lrow * K; y_ptr = y1;
    } else if (row < N0 + N1 + N2) {
        lrow = row - N0 - N1; w_row = w2 + (size_t)lrow * K; y_ptr = y2;
    } else {
        lrow = row - N0 - N1 - N2; w_row = w3 + (size_t)lrow * K; y_ptr = y3;
    }

    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    const u32x4_t* w8 = reinterpret_cast<const u32x4_t*>(w_row);
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K8; i += BLK) {
        uint4 xv = x4[i];
        u32x4_t wv = __builtin_nontemporal_load(w8 + i);
        acc += q4_dot8_u4(xv, make_uint4(wv[0], wv[1], wv[2], wv[3]));
    }
    acc = q4_warp_sum(acc);
    __shared__ float sm[BLK >> 5];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < (BLK >> 5)) ? sm[lane] : 0.0f;
        s = q4_warp_sum(s);
        if (lane == 0) y_ptr[lrow] = __float2bfloat16(s);
    }
}

template <int BM, int BLK>
__global__ void qwen4_bf16_gemv_4way_mb_rpb_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w0, int N0, __hip_bfloat16* __restrict__ y0,
    const __hip_bfloat16* __restrict__ w1, int N1, __hip_bfloat16* __restrict__ y1,
    const __hip_bfloat16* __restrict__ w2, int N2, __hip_bfloat16* __restrict__ y2,
    const __hip_bfloat16* __restrict__ w3, int N3, __hip_bfloat16* __restrict__ y3,
    int M, int K) {
    int row = blockIdx.x;
    int N_tot = N0 + N1 + N2 + N3;
    if (row >= N_tot) return;

    const __hip_bfloat16* w_row = nullptr;
    __hip_bfloat16* y_ptr = nullptr;
    int lrow = 0, stride_y = 0;
    if (row < N0) {
        w_row = w0 + (size_t)row * K; y_ptr = y0; lrow = row; stride_y = N0;
    } else if (row < N0 + N1) {
        lrow = row - N0; w_row = w1 + (size_t)lrow * K; y_ptr = y1; stride_y = N1;
    } else if (row < N0 + N1 + N2) {
        lrow = row - N0 - N1; w_row = w2 + (size_t)lrow * K; y_ptr = y2; stride_y = N2;
    } else {
        lrow = row - N0 - N1 - N2; w_row = w3 + (size_t)lrow * K; y_ptr = y3; stride_y = N3;
    }

    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));
    const u32x4_t* w8 = reinterpret_cast<const u32x4_t*>(w_row);
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;
    for (int i = threadIdx.x; i < K8; i += BLK) {
        u32x4_t wv = __builtin_nontemporal_load(w8 + i);
        uint4 wu = make_uint4(wv[0], wv[1], wv[2], wv[3]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                acc[m] += q4_dot8_u4(x4[(size_t)m * K8 + i], wu);
            }
        }
    }
    __shared__ float sm[BM][BLK >> 5];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = q4_warp_sum(acc[m]);
            if (lane == 0) sm[m][wid] = v;
        }
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float s = (lane < (BLK >> 5)) ? sm[m][lane] : 0.0f;
                s = q4_warp_sum(s);
                if (lane == 0) y_ptr[(size_t)m * stride_y + lrow] = __float2bfloat16(s);
            }
        }
    }
}

void launch_qwen4_bf16_gemv_4way(
    const __hip_bfloat16* x,
    const __hip_bfloat16* w0, int N0, __hip_bfloat16* y0,
    const __hip_bfloat16* w1, int N1, __hip_bfloat16* y1,
    const __hip_bfloat16* w2, int N2, __hip_bfloat16* y2,
    const __hip_bfloat16* w3, int N3, __hip_bfloat16* y3,
    int M, int K, hipStream_t stream) {
    int N_tot = N0 + N1 + N2 + N3;
    if (M <= 0 || N_tot <= 0 || K <= 0) return;
    int ws = q4_host_warp_size();
    int nwarps = 256 / ws;
    if (ws == 32) {
        if (M == 1 && (K & 7) == 0 && K >= 1024) {
            hipLaunchKernelGGL((qwen4_bf16_gemv_4way_m1_rpb_kernel<256>), dim3(N_tot), dim3(256), 0, stream,
                               x, w0, N0, y0, w1, N1, y1, w2, N2, y2, w3, N3, y3, K);
            return;
        }
        if (M >= 2 && M <= 8 && (K & 7) == 0 && K >= 1024) {
            if (M <= 4) {
                hipLaunchKernelGGL((qwen4_bf16_gemv_4way_mb_rpb_kernel<4, 256>), dim3(N_tot), dim3(256), 0, stream,
                                   x, w0, N0, y0, w1, N1, y1, w2, N2, y2, w3, N3, y3, M, K);
            } else {
                hipLaunchKernelGGL((qwen4_bf16_gemv_4way_mb_rpb_kernel<8, 256>), dim3(N_tot), dim3(256), 0, stream,
                                   x, w0, N0, y0, w1, N1, y1, w2, N2, y2, w3, N3, y3, M, K);
            }
            return;
        }
        if (M == 1 && K <= 4096) {
            dim3 grid((N_tot + 2 * nwarps - 1) / (2 * nwarps));
            hipLaunchKernelGGL((qwen4_bf16_gemv_4way_m1_lds_kernel<2>), grid, dim3(256), 0, stream,
                               x, w0, N0, y0, w1, N1, y1, w2, N2, y2, w3, N3, y3, K);
            return;
        }
        if (M >= 2 && M <= 8 && M * (K >> 3) <= 2048) {
            dim3 grid((N_tot + nwarps - 1) / nwarps);
            if (M <= 4) {
                hipLaunchKernelGGL((qwen4_bf16_gemv_4way_mb_lds_kernel<4>), grid, dim3(256), 0, stream,
                                   x, w0, N0, y0, w1, N1, y1, w2, N2, y2, w3, N3, y3, M, K);
            } else {
                hipLaunchKernelGGL((qwen4_bf16_gemv_4way_mb_lds_kernel<8>), grid, dim3(256), 0, stream,
                                   x, w0, N0, y0, w1, N1, y1, w2, N2, y2, w3, N3, y3, M, K);
            }
            return;
        }
    }
    dim3 grid((N_tot + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((qwen4_bf16_gemv_4way_kernel<1>), grid, block, 0, stream,
                           x, w0, N0, y0, w1, N1, y1, w2, N2, y2, w3, N3, y3, 1, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((qwen4_bf16_gemv_4way_kernel<4>), grid, block, 0, stream,
                           x, w0, N0, y0, w1, N1, y1, w2, N2, y2, w3, N3, y3, M, K);
    } else {
        hipLaunchKernelGGL((qwen4_bf16_gemv_4way_kernel<8>), grid, block, 0, stream,
                           x, w0, N0, y0, w1, N1, y1, w2, N2, y2, w3, N3, y3, M, K);
    }
}

__global__ void qwen4_argmax_batch_kernel(
    const __hip_bfloat16* __restrict__ logits, int V, int32_t* __restrict__ d_out_ids) {
    int b = blockIdx.x;
    const __hip_bfloat16* row = logits + (size_t)b * V;
    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];

    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    if ((((uintptr_t)row) & 15u) == 0u) {
        int V8 = V >> 3;
        const uint4* row4 = reinterpret_cast<const uint4*>(row);
        for (int i = threadIdx.x; i < V8; i += blockDim.x) {
            uint4 v4 = row4[i];
            int base = i << 3;
            float2 f0 = q4_bf16x2_u32_to_f32x2(v4.x);
            if (f0.x > best_v) { best_v = f0.x; best_i = base; }
            if (f0.y > best_v) { best_v = f0.y; best_i = base + 1; }
            float2 f1 = q4_bf16x2_u32_to_f32x2(v4.y);
            if (f1.x > best_v) { best_v = f1.x; best_i = base + 2; }
            if (f1.y > best_v) { best_v = f1.y; best_i = base + 3; }
            float2 f2 = q4_bf16x2_u32_to_f32x2(v4.z);
            if (f2.x > best_v) { best_v = f2.x; best_i = base + 4; }
            if (f2.y > best_v) { best_v = f2.y; best_i = base + 5; }
            float2 f3 = q4_bf16x2_u32_to_f32x2(v4.w);
            if (f3.x > best_v) { best_v = f3.x; best_i = base + 6; }
            if (f3.y > best_v) { best_v = f3.y; best_i = base + 7; }
        }
        int rem = V8 << 3;
        for (int i = rem + threadIdx.x; i < V; i += blockDim.x) {
            float v = __bfloat162float(row[i]);
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else {
        for (int i = threadIdx.x; i < V; i += blockDim.x) {
            float v = __bfloat162float(row[i]);
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    q4_warp_argmax(best_v, best_i);
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = blockDim.x / warpSize;
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < nwarps) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < nwarps) ? s_idx[lane] : V;
        q4_warp_argmax(wv, wi);
        if (lane == 0) d_out_ids[b] = wi;
    }
}

void launch_qwen4_argmax_batch(
    const __hip_bfloat16* logits, int B, int V, int32_t* d_out_ids, hipStream_t stream) {
    if (B <= 0 || V <= 0) return;
    hipLaunchKernelGGL(qwen4_argmax_batch_kernel, dim3(B), dim3(1024), 0, stream, logits, V, d_out_ids);
}

void launch_qwen4_argmax(
    const __hip_bfloat16* logits, int V, int32_t* d_out_id, hipStream_t stream) {
    launch_qwen4_argmax_batch(logits, 1, V, d_out_id, stream);
}

// ---------------------------------------------------------------------------
// 9. Batched multi-slot kernels (B concurrent slots, L tokens/slot, T = B * L)
// ---------------------------------------------------------------------------
__global__ void qwen4_causal_conv1d_silu_batch_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* const* __restrict__ d_states,
    __hip_bfloat16* __restrict__ out,
    int L, int C, int ksize,
    __hip_bfloat16* const* __restrict__ d_snap_states,
    int x_stride) {
    int b = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int S = ksize - 1;
    __hip_bfloat16* conv_state = d_states[b];
    __hip_bfloat16* snap_state = d_snap_states ? d_snap_states[b] : nullptr;

    float h[4] = {};
    for (int i = 0; i < S; ++i) h[i] = __bfloat162float(conv_state[(size_t)i * C + c]);
    float wk[4] = {};
    for (int k = 0; k < ksize; ++k) wk[k] = __bfloat162float(w[(size_t)c * ksize + k]);

    int tok_base = b * L;
    for (int t = 0; t < L; ++t) {
        float xt = __bfloat162float(x[(size_t)(tok_base + t) * x_stride + c]);
        float acc = xt * wk[ksize - 1];
        for (int i = 0; i < S; ++i) acc += h[i] * wk[i];
        out[(size_t)(tok_base + t) * C + c] = __float2bfloat16(q4_silu(acc));
        for (int i = 0; i < S - 1; ++i) h[i] = h[i + 1];
        if (S > 0) h[S - 1] = xt;
        if (snap_state) {
            for (int i = 0; i < S; ++i) {
                snap_state[(size_t)(t * S + i) * C + c] = __float2bfloat16(h[i]);
            }
        }
    }
    for (int i = 0; i < S; ++i) conv_state[(size_t)i * C + c] = __float2bfloat16(h[i]);
}

void launch_qwen4_causal_conv1d_silu_batch(
    const __hip_bfloat16* x, const __hip_bfloat16* w,
    __hip_bfloat16* const* d_states, __hip_bfloat16* out,
    int B, int L, int C, int ksize, hipStream_t stream,
    __hip_bfloat16* const* d_snap_states, int x_stride) {
    if (B <= 0 || L <= 0 || C <= 0) return;
    int xs = (x_stride > 0) ? x_stride : C;
    hipLaunchKernelGGL(qwen4_causal_conv1d_silu_batch_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, w, d_states, out, L, C, ksize, d_snap_states, xs);
}

__global__ void qwen4_gated_delta_rule_batch_kernel(
    const __hip_bfloat16* __restrict__ qkv_conv,
    const __hip_bfloat16* __restrict__ a_in,
    const __hip_bfloat16* __restrict__ b_in,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    float* const* __restrict__ d_states,
    __hip_bfloat16* __restrict__ out,
    int L, int num_k_heads, int num_v_heads, int head_dim,
    float* const* __restrict__ d_snap_states,
    int ab_stride) {
    int hv = blockIdx.x;
    int col_blk = blockIdx.y; // 0..7
    int b = blockIdx.z;
    int hk = hv / (num_v_heads / num_k_heads);
    int tid = threadIdx.x;    // 0..127
    int col_local = tid & 15; // 0..15 (coalesced columns!)
    int sub = tid >> 4;       // 0..7
    int j = col_blk * 16 + col_local;
    int i_base = sub * 16;

    int key_dim = num_k_heads * head_dim;
    int val_dim = num_v_heads * head_dim;
    int qkv_stride = key_dim * 2 + val_dim;

    float* S_head = d_states[b] + (size_t)hv * head_dim * head_dim;
    float* snap_states = d_snap_states ? d_snap_states[b] : nullptr;

    float s_reg[16];
    #pragma unroll 4
    for (int r = 0; r < 16; ++r) s_reg[r] = S_head[(i_base + r) * 128 + j];
    if (snap_states) {
        float* S_pre = snap_states + (size_t)hv * head_dim * head_dim;
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) S_pre[(i_base + r) * 128 + j] = s_reg[r];
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float smem[32];
    __shared__ float s_red[4][16];

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float q_scale = rsqrtf((float)head_dim);

    auto reduce_col = [&](float val) -> float {
        val += __shfl_xor(val, 16);
        if (warpSize == 64) {
            val += __shfl_xor(val, 32);
            int wid = tid >> 6;
            if ((sub & 3) == 0) s_red[wid][col_local] = val;
            __syncthreads();
            float res = s_red[0][col_local] + s_red[1][col_local];
            __syncthreads();
            return res;
        } else {
            int wid = tid >> 5;
            if ((sub & 1) == 0) s_red[wid][col_local] = val;
            __syncthreads();
            float res = s_red[0][col_local] + s_red[1][col_local] + s_red[2][col_local] + s_red[3][col_local];
            __syncthreads();
            return res;
        }
    };

    int tok_base = b * L;
    for (int t = 0; t < L; ++t) {
        int gt = tok_base + t;
        const __hip_bfloat16* row = qkv_conv + (size_t)gt * qkv_stride;
        float q_val = __bfloat162float(row[hk * 128 + tid]);
        float k_val = __bfloat162float(row[key_dim + hk * 128 + tid]);
        float v_val = __bfloat162float(row[2 * key_dim + hv * 128 + j]);

        float q_ss = q4_block_sum(q_val * q_val, smem);
        s_q[tid] = q_val * rsqrtf(q_ss + 1e-6f) * q_scale;
        float k_ss = q4_block_sum(k_val * k_val, smem);
        s_k[tid] = k_val * rsqrtf(k_ss + 1e-6f);
        __syncthreads();

        float a_val = __bfloat162float(a_in[(size_t)gt * ab_stride + hv]);
        float b_val = __bfloat162float(b_in[(size_t)gt * ab_stride + hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        float kv_mem = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            float s_ij = s_reg[r] * decay;
            s_reg[r] = s_ij;
            kv_mem = fmaf(s_ij, s_k[i_base + r], kv_mem);
        }
        kv_mem = reduce_col(kv_mem);

        float delta = (v_val - kv_mem) * beta;
        float o_j = 0.0f;
        #pragma unroll 4
        for (int r = 0; r < 16; ++r) {
            float s_ij = fmaf(s_k[i_base + r], delta, s_reg[r]);
            s_reg[r] = s_ij;
            o_j = fmaf(s_ij, s_q[i_base + r], o_j);
        }
        o_j = reduce_col(o_j);

        if (sub == 0) out[(size_t)gt * val_dim + hv * 128 + j] = __float2bfloat16(o_j);
    }

    #pragma unroll 4
    for (int r = 0; r < 16; ++r) S_head[(i_base + r) * 128 + j] = s_reg[r];
}

// Vectorized float4 L=1 batched Gated DeltaNet decode kernel (wave64, 128-byte coalesced state R/W)
__global__ void qwen4_gated_delta_rule_batch_l1_vec4_kernel(
    const __hip_bfloat16* __restrict__ qkv_conv,
    const __hip_bfloat16* __restrict__ a_in,
    const __hip_bfloat16* __restrict__ b_in,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    float* const* __restrict__ d_states,
    __hip_bfloat16* __restrict__ out,
    int num_k_heads, int num_v_heads, int ab_stride) {
    const int hv = blockIdx.x;
    const int col_blk = blockIdx.y; // 0..3 (32 cols = 8 float4s per block)
    const int b = blockIdx.z;
    const int hk = hv / (num_v_heads / num_k_heads);
    const int tid = threadIdx.x;    // 0..127 (2 wave64s)
    const int col4 = tid & 7;       // 0..7 (8 consecutive float4s = 128B coalesced!)
    const int sub = tid >> 3;       // 0..15 (8 rows per thread)
    const int j4 = col_blk * 8 + col4;
    const int i_base = sub * 8;

    const int key_dim = num_k_heads * 128;
    const int val_dim = num_v_heads * 128;
    const int qkv_stride = key_dim * 2 + val_dim;

    float4* S_head4 = reinterpret_cast<float4*>(d_states[b] + (size_t)hv * 128 * 128);
    float4 s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = S_head4[(i_base + r) * 32 + j4];
    }

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_qss[4];
    __shared__ float s_kss[4];
    __shared__ float4 s_red_kv[2][8];
    __shared__ float4 s_red_o[2][8];

    const __hip_bfloat16* row = qkv_conv + (size_t)b * qkv_stride;
    float q_val = __bfloat162float(row[hk * 128 + tid]);
    float k_val = __bfloat162float(row[key_dim + hk * 128 + tid]);

    // Single-barrier dual block sum for q_ss and k_ss (2 wave64s)
    float q2 = q4_warp_sum(q_val * q_val);
    float k2 = q4_warp_sum(k_val * k_val);
    int wid = tid >> 6;
    if ((tid & 63) == 0) {
        s_qss[wid] = q2;
        s_kss[wid] = k2;
    }
    __syncthreads();
    float q_ss = s_qss[0] + s_qss[1];
    float k_ss = s_kss[0] + s_kss[1];
    s_q[tid] = q_val * rsqrtf(q_ss + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
    s_k[tid] = k_val * rsqrtf(k_ss + 1e-6f);
    __syncthreads();

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float a_val = __bfloat162float(a_in[(size_t)b * ab_stride + hv]);
    float b_val = __bfloat162float(b_in[(size_t)b * ab_stride + hv]);
    float beta = q4_sigmoid(b_val);
    float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

    const uint2 v_pk = *reinterpret_cast<const uint2*>(row + 2 * key_dim + hv * 128 + j4 * 4);
    float2 v01 = q4_bf16x2_u32_to_f32x2(v_pk.x);
    float2 v23 = q4_bf16x2_u32_to_f32x2(v_pk.y);

    float4 kv_mem = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float sk = s_k[i_base + r];
        s_reg[r].x *= decay; s_reg[r].y *= decay;
        s_reg[r].z *= decay; s_reg[r].w *= decay;
        kv_mem.x = fmaf(s_reg[r].x, sk, kv_mem.x);
        kv_mem.y = fmaf(s_reg[r].y, sk, kv_mem.y);
        kv_mem.z = fmaf(s_reg[r].z, sk, kv_mem.z);
        kv_mem.w = fmaf(s_reg[r].w, sk, kv_mem.w);
    }

    auto wave_sum_col4 = [](float4 v) -> float4 {
        #pragma unroll
        for (int off = 8; off < 64; off <<= 1) {
            v.x += __shfl_xor(v.x, off);
            v.y += __shfl_xor(v.y, off);
            v.z += __shfl_xor(v.z, off);
            v.w += __shfl_xor(v.w, off);
        }
        return v;
    };

    kv_mem = wave_sum_col4(kv_mem);
    if ((sub & 7) == 0) s_red_kv[wid][col4] = kv_mem;
    __syncthreads();
    kv_mem.x = s_red_kv[0][col4].x + s_red_kv[1][col4].x;
    kv_mem.y = s_red_kv[0][col4].y + s_red_kv[1][col4].y;
    kv_mem.z = s_red_kv[0][col4].z + s_red_kv[1][col4].z;
    kv_mem.w = s_red_kv[0][col4].w + s_red_kv[1][col4].w;

    float4 delta = make_float4(
        (v01.x - kv_mem.x) * beta,
        (v01.y - kv_mem.y) * beta,
        (v23.x - kv_mem.z) * beta,
        (v23.y - kv_mem.w) * beta);

    float4 o_j = make_float4(0.f, 0.f, 0.f, 0.f);
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float sk = s_k[i_base + r];
        float sq = s_q[i_base + r];
        s_reg[r].x = fmaf(sk, delta.x, s_reg[r].x);
        s_reg[r].y = fmaf(sk, delta.y, s_reg[r].y);
        s_reg[r].z = fmaf(sk, delta.z, s_reg[r].z);
        s_reg[r].w = fmaf(sk, delta.w, s_reg[r].w);
        o_j.x = fmaf(s_reg[r].x, sq, o_j.x);
        o_j.y = fmaf(s_reg[r].y, sq, o_j.y);
        o_j.z = fmaf(s_reg[r].z, sq, o_j.z);
        o_j.w = fmaf(s_reg[r].w, sq, o_j.w);
        S_head4[(i_base + r) * 32 + j4] = s_reg[r];
    }

    o_j = wave_sum_col4(o_j);
    if ((sub & 7) == 0) s_red_o[wid][col4] = o_j;
    __syncthreads();
    if (sub == 0) {
        float ox = s_red_o[0][col4].x + s_red_o[1][col4].x;
        float oy = s_red_o[0][col4].y + s_red_o[1][col4].y;
        float oz = s_red_o[0][col4].z + s_red_o[1][col4].z;
        float ow = s_red_o[0][col4].w + s_red_o[1][col4].w;
        uint2 ov;
        ov.x = q4_f32x2_to_bf16x2_u32(ox, oy);
        ov.y = q4_f32x2_to_bf16x2_u32(oz, ow);
        *reinterpret_cast<uint2*>(out + (size_t)b * val_dim + hv * 128 + j4 * 4) = ov;
    }
}

void launch_qwen4_gated_delta_rule_batch(
    const __hip_bfloat16* qkv_conv, const __hip_bfloat16* a, const __hip_bfloat16* b,
    const __hip_bfloat16* A_log, const __hip_bfloat16* dt_bias,
    float* const* d_states, __hip_bfloat16* out,
    int B, int L, int num_k_heads, int num_v_heads, int head_dim, hipStream_t stream,
    float* const* d_snap_states, int ab_stride) {
    if (B <= 0 || L <= 0 || num_v_heads <= 0) return;
    int abs = (ab_stride > 0) ? ab_stride : num_v_heads;
    if (L == 1 && !d_snap_states && head_dim == 128 && q4_host_warp_size() == 64) {
        hipLaunchKernelGGL(qwen4_gated_delta_rule_batch_l1_vec4_kernel, dim3(num_v_heads, 4, B), dim3(128), 0, stream,
                           qkv_conv, a, b, A_log, dt_bias, d_states, out, num_k_heads, num_v_heads, abs);
        return;
    }
    hipLaunchKernelGGL(qwen4_gated_delta_rule_batch_kernel, dim3(num_v_heads, 8, B), dim3(128), 0, stream,
                       qkv_conv, a, b, A_log, dt_bias, d_states, out, L, num_k_heads, num_v_heads, head_dim, d_snap_states, abs);
}

// Fully fused L=1 batched DeltaNet: causal_conv1d_silu + gated_delta_rule (vec4) + rmsnorm_gated!
// Grid: (num_k_heads, B), Block: 512 (8 wave64s).
// Cuts 60 kernel launches/step + eliminates d_lin_qkv_conv & d_lin_out HBM round-trips!
// 2-kernel high-occupancy DeltaNet for small B (B <= 16): splits num_v_heads (32) across CUs!
__global__ void qwen4_deltanet_conv_qk_l1_batch_kernel(
    const __hip_bfloat16* __restrict__ qkvzab,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* const* __restrict__ d_conv_states,
    float* __restrict__ qk_norm, // [B, 2, key_dim]
    int num_k_heads, int qkv_dim, int in_stride) {
    const int hk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..255
    const int key_dim = num_k_heads * 128;
    const int is_k = tid >> 7;
    const int d = tid & 127;
    const int c = is_k * key_dim + hk * 128 + d;
    const __hip_bfloat16* row = qkvzab + (size_t)b * in_stride;
    __hip_bfloat16* cs = d_conv_states[b];
    float h0 = __bfloat162float(cs[c]);
    float h1 = __bfloat162float(cs[(size_t)qkv_dim + c]);
    float h2 = __bfloat162float(cs[(size_t)2 * qkv_dim + c]);
    float xt = __bfloat162float(row[c]);
    const __hip_bfloat16* wp = conv_w + (size_t)c * 4;
    float acc = fmaf(h0, __bfloat162float(wp[0]),
                fmaf(h1, __bfloat162float(wp[1]),
                fmaf(h2, __bfloat162float(wp[2]),
                     xt * __bfloat162float(wp[3]))));
    float val = __bfloat162float(__float2bfloat16(q4_silu(acc)));
    cs[c] = __float2bfloat16(h1);
    cs[(size_t)qkv_dim + c] = __float2bfloat16(h2);
    cs[(size_t)2 * qkv_dim + c] = __float2bfloat16(xt);

    __shared__ float s_ss[4];
    float ws = q4_warp_sum(val * val);
    if ((tid & 63) == 0) s_ss[tid >> 6] = ws;
    __syncthreads();
    float ss = is_k ? (s_ss[2] + s_ss[3]) : (s_ss[0] + s_ss[1]);
    float scale = is_k ? rsqrtf(ss + 1e-6f) : (rsqrtf(ss + 1e-6f) * 0.08838834764831845f);
    qk_norm[((size_t)b * 2 + is_k) * key_dim + hk * 128 + d] = val * scale;
}

__global__ void qwen4_deltanet_v_ssm_rmsnorm_l1_batch_kernel(
    const __hip_bfloat16* __restrict__ qkvzab,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* const* __restrict__ d_conv_states,
    const float* __restrict__ qk_norm,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    float* const* __restrict__ d_ssm_states,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    int num_k_heads, int num_v_heads, float eps, bool use_sigmoid, int in_stride) {
    const int hv = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..511
    const int v_per_k = num_v_heads / num_k_heads;
    const int hk = hv / v_per_k;
    const int key_dim = num_k_heads * 128;
    const int val_dim = num_v_heads * 128;
    const int qkv_dim = 2 * key_dim + val_dim;

    const __hip_bfloat16* row = qkvzab + (size_t)b * in_stride;
    const __hip_bfloat16* z_row = row + qkv_dim;
    const __hip_bfloat16* a_row = z_row + val_dim;
    const __hip_bfloat16* b_row = a_row + num_v_heads;

    __shared__ float s_q[128], s_k[128], s_v[128], s_o[128], s_oss[2];
    __shared__ q4_f32x4_t s_red[8][32];

    if (tid < 128) {
        s_q[tid] = qk_norm[((size_t)b * 2 + 0) * key_dim + hk * 128 + tid];
    } else if (tid < 256) {
        s_k[tid - 128] = qk_norm[((size_t)b * 2 + 1) * key_dim + hk * 128 + (tid - 128)];
    } else if (tid < 384) {
        int d = tid - 256;
        int c = 2 * key_dim + hv * 128 + d;
        __hip_bfloat16* cs = d_conv_states[b];
        float h0 = __bfloat162float(cs[c]);
        float h1 = __bfloat162float(cs[(size_t)qkv_dim + c]);
        float h2 = __bfloat162float(cs[(size_t)2 * qkv_dim + c]);
        float xt = __bfloat162float(row[c]);
        const __hip_bfloat16* wp = conv_w + (size_t)c * 4;
        float acc = fmaf(h0, __bfloat162float(wp[0]),
                    fmaf(h1, __bfloat162float(wp[1]),
                    fmaf(h2, __bfloat162float(wp[2]),
                         xt * __bfloat162float(wp[3]))));
        s_v[d] = __bfloat162float(__float2bfloat16(q4_silu(acc)));
        cs[c] = __float2bfloat16(h1);
        cs[(size_t)qkv_dim + c] = __float2bfloat16(h2);
        cs[(size_t)2 * qkv_dim + c] = __float2bfloat16(xt);
    }

    const int j4 = tid & 31;
    const int row_g = tid >> 5;
    const int wid = tid >> 6;
    q4_f32x4_t* S4 = reinterpret_cast<q4_f32x4_t*>(d_ssm_states[b] + (size_t)hv * 128 * 128);
    q4_f32x4_t s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = __builtin_nontemporal_load(S4 + (r * 16 + row_g) * 32 + j4);
    }
    __syncthreads();

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float a_val = __bfloat162float(a_row[hv]);
    float b_val = __bfloat162float(b_row[hv]);
    float beta = q4_sigmoid(b_val);
    float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

    q4_f32x4_t kv_mem = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float sk = s_k[r * 16 + row_g];
        s_reg[r] *= decay;
        kv_mem += s_reg[r] * sk;
    }
    kv_mem[0] += __shfl_xor(kv_mem[0], 32);
    kv_mem[1] += __shfl_xor(kv_mem[1], 32);
    kv_mem[2] += __shfl_xor(kv_mem[2], 32);
    kv_mem[3] += __shfl_xor(kv_mem[3], 32);
    if ((tid & 32) == 0) s_red[wid][j4] = kv_mem;
    __syncthreads();

    q4_f32x4_t kv_tot = s_red[0][j4] + s_red[1][j4] + s_red[2][j4] + s_red[3][j4]
                      + s_red[4][j4] + s_red[5][j4] + s_red[6][j4] + s_red[7][j4];
    q4_f32x4_t v4 = {s_v[j4 * 4 + 0], s_v[j4 * 4 + 1], s_v[j4 * 4 + 2], s_v[j4 * 4 + 3]};
    q4_f32x4_t delta = (v4 - kv_tot) * beta;

    q4_f32x4_t o_j = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int row_i = r * 16 + row_g;
        float sk = s_k[row_i];
        float sq = s_q[row_i];
        s_reg[r] += delta * sk;
        o_j += s_reg[r] * sq;
        __builtin_nontemporal_store(s_reg[r], S4 + row_i * 32 + j4);
    }
    o_j[0] += __shfl_xor(o_j[0], 32);
    o_j[1] += __shfl_xor(o_j[1], 32);
    o_j[2] += __shfl_xor(o_j[2], 32);
    o_j[3] += __shfl_xor(o_j[3], 32);
    if ((tid & 32) == 0) s_red[wid][j4] = o_j;
    __syncthreads();

    if (tid < 32) {
        q4_f32x4_t ot = s_red[0][j4] + s_red[1][j4] + s_red[2][j4] + s_red[3][j4]
                      + s_red[4][j4] + s_red[5][j4] + s_red[6][j4] + s_red[7][j4];
        s_o[j4 * 4 + 0] = __bfloat162float(__float2bfloat16(ot[0]));
        s_o[j4 * 4 + 1] = __bfloat162float(__float2bfloat16(ot[1]));
        s_o[j4 * 4 + 2] = __bfloat162float(__float2bfloat16(ot[2]));
        s_o[j4 * 4 + 3] = __bfloat162float(__float2bfloat16(ot[3]));
    }
    __syncthreads();

    if (tid < 128) {
        float ov = s_o[tid];
        float ws = q4_warp_sum(ov * ov);
        if ((tid & 63) == 0) s_oss[tid >> 6] = ws;
    }
    __syncthreads();
    if (tid < 128) {
        float inv = rsqrtf((s_oss[0] + s_oss[1]) * (1.0f / 128.0f) + eps);
        float vn = __bfloat162float(__float2bfloat16(s_o[tid] * inv)) * __bfloat162float(norm_w[tid]);
        float gv = __bfloat162float(z_row[hv * 128 + tid]);
        float g = use_sigmoid ? q4_sigmoid(gv) : q4_silu(gv);
        float res = vn * g;
        out[(size_t)b * val_dim + hv * 128 + tid] = __float2bfloat16(res);
        if (out_fp8) {
            out_fp8[(size_t)b * val_dim + hv * 128 + tid] = q4_f32_to_fp8_e4m3(res);
        }
    }
}

__global__ void qwen4_deltanet_fused_l1_vec4_kernel(
    const __hip_bfloat16* __restrict__ qkvzab,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* const* __restrict__ d_conv_states,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    float* const* __restrict__ d_ssm_states,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    int num_k_heads, int num_v_heads, float eps, bool use_sigmoid, int in_stride) {
    const int hk = blockIdx.x;
    const int b = blockIdx.y;
    const int tid = threadIdx.x; // 0..511 (8 wave64s)

    const int key_dim = num_k_heads * 128;
    const int val_dim = num_v_heads * 128;
    const int qkv_dim = 2 * key_dim + val_dim;
    const int v_per_k = num_v_heads / num_k_heads;

    const __hip_bfloat16* row = qkvzab + (size_t)b * in_stride;
    const __hip_bfloat16* z_row = row + qkv_dim;
    const __hip_bfloat16* a_row = z_row + val_dim;
    const __hip_bfloat16* b_row = a_row + num_v_heads;
    __hip_bfloat16* conv_state = d_conv_states[b];

    __shared__ float s_q[128], s_k[128], s_v[128], s_o[128];
    __shared__ float s_qss[2], s_kss[2], s_oss[2];
    __shared__ q4_f32x4_t s_red[8][32];

    // Step 1: Fused conv1d_silu (ksize=4) + L2-norm for q[hk] (threads 0..127) and k[hk] (threads 128..255)
    float qk_val = 0.0f;
    if (tid < 256) {
        int is_k = tid >> 7;
        int d = tid & 127;
        int c = is_k * key_dim + hk * 128 + d;
        float h0 = __bfloat162float(conv_state[c]);
        float h1 = __bfloat162float(conv_state[(size_t)qkv_dim + c]);
        float h2 = __bfloat162float(conv_state[(size_t)2 * qkv_dim + c]);
        float xt = __bfloat162float(row[c]);
        const __hip_bfloat16* wp = conv_w + (size_t)c * 4;
        float acc = fmaf(h0, __bfloat162float(wp[0]),
                    fmaf(h1, __bfloat162float(wp[1]),
                    fmaf(h2, __bfloat162float(wp[2]),
                         xt * __bfloat162float(wp[3]))));
        qk_val = __bfloat162float(__float2bfloat16(q4_silu(acc)));
        conv_state[c] = __float2bfloat16(h1);
        conv_state[(size_t)qkv_dim + c] = __float2bfloat16(h2);
        conv_state[(size_t)2 * qkv_dim + c] = __float2bfloat16(xt);
        float wsum = q4_warp_sum(qk_val * qk_val);
        int wid = tid >> 6;
        if ((tid & 63) == 0) {
            if (wid < 2) s_qss[wid] = wsum;
            else s_kss[wid - 2] = wsum;
        }
    }
    __syncthreads();
    if (tid < 128) {
        float q_ss = s_qss[0] + s_qss[1];
        s_q[tid] = qk_val * rsqrtf(q_ss + 1e-6f) * 0.08838834764831845f;
    } else if (tid < 256) {
        float k_ss = s_kss[0] + s_kss[1];
        s_k[tid - 128] = qk_val * rsqrtf(k_ss + 1e-6f);
    }

    // Contiguous 1024B/wave64 row layout + NT load/store (5,025 GB/s on MI350X!)
    const int j4 = tid & 31;
    const int row_g = tid >> 5;
    const int wid = tid >> 6;

    for (int sv = 0; sv < v_per_k; ++sv) {
        const int hv = hk * v_per_k + sv;
        if (tid < 128) {
            int c = 2 * key_dim + hv * 128 + tid;
            float h0 = __bfloat162float(conv_state[c]);
            float h1 = __bfloat162float(conv_state[(size_t)qkv_dim + c]);
            float h2 = __bfloat162float(conv_state[(size_t)2 * qkv_dim + c]);
            float xt = __bfloat162float(row[c]);
            const __hip_bfloat16* wp = conv_w + (size_t)c * 4;
            float acc = fmaf(h0, __bfloat162float(wp[0]),
                        fmaf(h1, __bfloat162float(wp[1]),
                        fmaf(h2, __bfloat162float(wp[2]),
                             xt * __bfloat162float(wp[3]))));
            s_v[tid] = __bfloat162float(__float2bfloat16(q4_silu(acc)));
            conv_state[c] = __float2bfloat16(h1);
            conv_state[(size_t)qkv_dim + c] = __float2bfloat16(h2);
            conv_state[(size_t)2 * qkv_dim + c] = __float2bfloat16(xt);
        }

        q4_f32x4_t* S4 = reinterpret_cast<q4_f32x4_t*>(d_ssm_states[b] + (size_t)hv * 128 * 128);
        q4_f32x4_t s_reg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r] = __builtin_nontemporal_load(S4 + (r * 16 + row_g) * 32 + j4);
        }
        __syncthreads();

        float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
        float dt_b = __bfloat162float(dt_bias[hv]);
        float a_val = __bfloat162float(a_row[hv]);
        float b_val = __bfloat162float(b_row[hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        q4_f32x4_t kv_mem = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sk = s_k[r * 16 + row_g];
            s_reg[r] *= decay;
            kv_mem += s_reg[r] * sk;
        }
        kv_mem[0] += __shfl_xor(kv_mem[0], 32);
        kv_mem[1] += __shfl_xor(kv_mem[1], 32);
        kv_mem[2] += __shfl_xor(kv_mem[2], 32);
        kv_mem[3] += __shfl_xor(kv_mem[3], 32);
        if ((tid & 32) == 0) s_red[wid][j4] = kv_mem;
        __syncthreads();

        q4_f32x4_t kv_tot = s_red[0][j4] + s_red[1][j4] + s_red[2][j4] + s_red[3][j4]
                          + s_red[4][j4] + s_red[5][j4] + s_red[6][j4] + s_red[7][j4];
        q4_f32x4_t v4 = {s_v[j4 * 4 + 0], s_v[j4 * 4 + 1], s_v[j4 * 4 + 2], s_v[j4 * 4 + 3]};
        q4_f32x4_t delta = (v4 - kv_tot) * beta;

        q4_f32x4_t o_j = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int row_i = r * 16 + row_g;
            float sk = s_k[row_i];
            float sq = s_q[row_i];
            s_reg[r] += delta * sk;
            o_j += s_reg[r] * sq;
            __builtin_nontemporal_store(s_reg[r], S4 + row_i * 32 + j4);
        }
        o_j[0] += __shfl_xor(o_j[0], 32);
        o_j[1] += __shfl_xor(o_j[1], 32);
        o_j[2] += __shfl_xor(o_j[2], 32);
        o_j[3] += __shfl_xor(o_j[3], 32);
        if ((tid & 32) == 0) s_red[wid][j4] = o_j;
        __syncthreads();

        if (tid < 32) {
            q4_f32x4_t ot = s_red[0][j4] + s_red[1][j4] + s_red[2][j4] + s_red[3][j4]
                          + s_red[4][j4] + s_red[5][j4] + s_red[6][j4] + s_red[7][j4];
            s_o[j4 * 4 + 0] = __bfloat162float(__float2bfloat16(ot[0]));
            s_o[j4 * 4 + 1] = __bfloat162float(__float2bfloat16(ot[1]));
            s_o[j4 * 4 + 2] = __bfloat162float(__float2bfloat16(ot[2]));
            s_o[j4 * 4 + 3] = __bfloat162float(__float2bfloat16(ot[3]));
        }
        __syncthreads();

        if (tid < 128) {
            float ov = s_o[tid];
            float ws = q4_warp_sum(ov * ov);
            if ((tid & 63) == 0) s_oss[tid >> 6] = ws;
        }
        __syncthreads();
        if (tid < 128) {
            float inv = rsqrtf((s_oss[0] + s_oss[1]) * (1.0f / 128.0f) + eps);
            float vn = __bfloat162float(__float2bfloat16(s_o[tid] * inv)) * __bfloat162float(norm_w[tid]);
            float gv = __bfloat162float(z_row[hv * 128 + tid]);
            float g = use_sigmoid ? q4_sigmoid(gv) : q4_silu(gv);
            float res = vn * g;
            out[(size_t)b * val_dim + hv * 128 + tid] = __float2bfloat16(res);
            if (out_fp8) {
                out_fp8[(size_t)b * val_dim + hv * 128 + tid] = q4_f32_to_fp8_e4m3(res);
            }
        }
        __syncthreads();
    }
}

void launch_qwen4_deltanet_fused_l1_batch(
    const __hip_bfloat16* qkvzab, const __hip_bfloat16* conv_w,
    __hip_bfloat16* const* d_conv_states,
    const __hip_bfloat16* A_log, const __hip_bfloat16* dt_bias,
    float* const* d_ssm_states, const __hip_bfloat16* norm_w,
    __hip_bfloat16* out,
    int B, int num_k_heads, int num_v_heads, int head_dim, int ksize,
    float eps, bool use_sigmoid, int in_stride, hipStream_t stream,
    uint8_t* out_fp8,
    float* qk_scratch) {
    if (B <= 0 || num_k_heads <= 0 || num_v_heads <= 0) return;
    if (B <= 16 && qk_scratch) {
        int qkv_dim = 2 * num_k_heads * 128 + num_v_heads * 128;
        hipLaunchKernelGGL(qwen4_deltanet_conv_qk_l1_batch_kernel, dim3(num_k_heads, B), dim3(256), 0, stream,
                           qkvzab, conv_w, d_conv_states, qk_scratch, num_k_heads, qkv_dim, in_stride);
        hipLaunchKernelGGL(qwen4_deltanet_v_ssm_rmsnorm_l1_batch_kernel, dim3(num_v_heads, B), dim3(512), 0, stream,
                           qkvzab, conv_w, d_conv_states, qk_scratch, A_log, dt_bias, d_ssm_states, norm_w,
                           out, out_fp8, num_k_heads, num_v_heads, eps, use_sigmoid, in_stride);
        return;
    }
    hipLaunchKernelGGL(qwen4_deltanet_fused_l1_vec4_kernel, dim3(num_k_heads, B), dim3(512), 0, stream,
                       qkvzab, conv_w, d_conv_states, A_log, dt_bias, d_ssm_states, norm_w, out, out_fp8,
                       num_k_heads, num_v_heads, eps, use_sigmoid, in_stride);
}

// Fully fused T=1 single-slot DeltaNet: conv1d_silu + gated_delta_rule (vec4) + rmsnorm_gated!
// Cuts 60 kernel launches/step at c=1!
__global__ void qwen4_deltanet_fused_c1_vec4_kernel(
    const __hip_bfloat16* __restrict__ qkv,
    const __hip_bfloat16* __restrict__ z,
    const __hip_bfloat16* __restrict__ a_in,
    const __hip_bfloat16* __restrict__ b_in,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* __restrict__ conv_state,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int num_k_heads, int num_v_heads, float eps, bool use_sigmoid) {
    const int hk = blockIdx.x;
    const int tid = threadIdx.x; // 0..511 (8 wave64s)

    const int key_dim = num_k_heads * 128;
    const int val_dim = num_v_heads * 128;
    const int qkv_dim = 2 * key_dim + val_dim;
    const int v_per_k = num_v_heads / num_k_heads;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_v[128];
    __shared__ float s_o[128];
    __shared__ float s_qss[2];
    __shared__ float s_kss[2];
    __shared__ float s_oss[2];
    __shared__ float4 s_red_kv[4][2][8];
    __shared__ float4 s_red_o[4][2][8];

    float qk_val = 0.0f;
    if (tid < 256) {
        int is_k = tid >> 7;
        int d = tid & 127;
        int c = is_k * key_dim + hk * 128 + d;
        float h0 = __bfloat162float(conv_state[c]);
        float h1 = __bfloat162float(conv_state[(size_t)qkv_dim + c]);
        float h2 = __bfloat162float(conv_state[(size_t)2 * qkv_dim + c]);
        float xt = __bfloat162float(qkv[c]);
        const __hip_bfloat16* wp = conv_w + (size_t)c * 4;
        float acc = fmaf(h0, __bfloat162float(wp[0]),
                    fmaf(h1, __bfloat162float(wp[1]),
                    fmaf(h2, __bfloat162float(wp[2]),
                         xt * __bfloat162float(wp[3]))));
        qk_val = __bfloat162float(__float2bfloat16(q4_silu(acc)));
        conv_state[c] = __float2bfloat16(h1);
        conv_state[(size_t)qkv_dim + c] = __float2bfloat16(h2);
        conv_state[(size_t)2 * qkv_dim + c] = __float2bfloat16(xt);
        float wsum = q4_warp_sum(qk_val * qk_val);
        int wid = tid >> 6;
        if ((tid & 63) == 0) {
            if (wid < 2) s_qss[wid] = wsum;
            else s_kss[wid - 2] = wsum;
        }
    }
    __syncthreads();
    if (tid < 128) {
        float q_ss = s_qss[0] + s_qss[1];
        s_q[tid] = qk_val * rsqrtf(q_ss + 1e-6f) * 0.08838834764831845f;
    } else if (tid < 256) {
        float k_ss = s_kss[0] + s_kss[1];
        s_k[tid - 128] = qk_val * rsqrtf(k_ss + 1e-6f);
    }

    const int col_blk = tid >> 7;
    const int loc = tid & 127;
    const int wid_loc = loc >> 6;
    const int col4 = loc & 7;
    const int sub = loc >> 3;
    const int j4 = col_blk * 8 + col4;
    const int i_base = sub * 8;

    auto wave_sum_col4 = [](float4 v) -> float4 {
        #pragma unroll
        for (int off = 8; off < 64; off <<= 1) {
            v.x += __shfl_xor(v.x, off);
            v.y += __shfl_xor(v.y, off);
            v.z += __shfl_xor(v.z, off);
            v.w += __shfl_xor(v.w, off);
        }
        return v;
    };

    for (int sv = 0; sv < v_per_k; ++sv) {
        const int hv = hk * v_per_k + sv;
        if (tid < 128) {
            int c = 2 * key_dim + hv * 128 + tid;
            float h0 = __bfloat162float(conv_state[c]);
            float h1 = __bfloat162float(conv_state[(size_t)qkv_dim + c]);
            float h2 = __bfloat162float(conv_state[(size_t)2 * qkv_dim + c]);
            float xt = __bfloat162float(qkv[c]);
            const __hip_bfloat16* wp = conv_w + (size_t)c * 4;
            float acc = fmaf(h0, __bfloat162float(wp[0]),
                        fmaf(h1, __bfloat162float(wp[1]),
                        fmaf(h2, __bfloat162float(wp[2]),
                             xt * __bfloat162float(wp[3]))));
            s_v[tid] = __bfloat162float(__float2bfloat16(q4_silu(acc)));
            conv_state[c] = __float2bfloat16(h1);
            conv_state[(size_t)qkv_dim + c] = __float2bfloat16(h2);
            conv_state[(size_t)2 * qkv_dim + c] = __float2bfloat16(xt);
        }

        float4* S_head4 = reinterpret_cast<float4*>(ssm_state + (size_t)hv * 128 * 128);
        float4 s_reg[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s_reg[r] = S_head4[(i_base + r) * 32 + j4];
        }
        __syncthreads();

        float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
        float dt_b = __bfloat162float(dt_bias[hv]);
        float a_val = __bfloat162float(a_in[hv]);
        float b_val = __bfloat162float(b_in[hv]);
        float beta = q4_sigmoid(b_val);
        float decay = expf(neg_exp_A * q4_softplus(a_val + dt_b));

        float4 kv_mem = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sk = s_k[i_base + r];
            s_reg[r].x *= decay; s_reg[r].y *= decay;
            s_reg[r].z *= decay; s_reg[r].w *= decay;
            kv_mem.x = fmaf(s_reg[r].x, sk, kv_mem.x);
            kv_mem.y = fmaf(s_reg[r].y, sk, kv_mem.y);
            kv_mem.z = fmaf(s_reg[r].z, sk, kv_mem.z);
            kv_mem.w = fmaf(s_reg[r].w, sk, kv_mem.w);
        }

        kv_mem = wave_sum_col4(kv_mem);
        if ((sub & 7) == 0) s_red_kv[col_blk][wid_loc][col4] = kv_mem;
        __syncthreads();
        kv_mem.x = s_red_kv[col_blk][0][col4].x + s_red_kv[col_blk][1][col4].x;
        kv_mem.y = s_red_kv[col_blk][0][col4].y + s_red_kv[col_blk][1][col4].y;
        kv_mem.z = s_red_kv[col_blk][0][col4].z + s_red_kv[col_blk][1][col4].z;
        kv_mem.w = s_red_kv[col_blk][0][col4].w + s_red_kv[col_blk][1][col4].w;

        float4 delta = make_float4(
            (s_v[j4 * 4 + 0] - kv_mem.x) * beta,
            (s_v[j4 * 4 + 1] - kv_mem.y) * beta,
            (s_v[j4 * 4 + 2] - kv_mem.z) * beta,
            (s_v[j4 * 4 + 3] - kv_mem.w) * beta);

        float4 o_j = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float sk = s_k[i_base + r];
            float sq = s_q[i_base + r];
            s_reg[r].x = fmaf(sk, delta.x, s_reg[r].x);
            s_reg[r].y = fmaf(sk, delta.y, s_reg[r].y);
            s_reg[r].z = fmaf(sk, delta.z, s_reg[r].z);
            s_reg[r].w = fmaf(sk, delta.w, s_reg[r].w);
            o_j.x = fmaf(s_reg[r].x, sq, o_j.x);
            o_j.y = fmaf(s_reg[r].y, sq, o_j.y);
            o_j.z = fmaf(s_reg[r].z, sq, o_j.z);
            o_j.w = fmaf(s_reg[r].w, sq, o_j.w);
            S_head4[(i_base + r) * 32 + j4] = s_reg[r];
        }

        o_j = wave_sum_col4(o_j);
        if ((sub & 7) == 0) s_red_o[col_blk][wid_loc][col4] = o_j;
        __syncthreads();
        if (sub == 0) {
            s_o[j4 * 4 + 0] = __bfloat162float(__float2bfloat16(s_red_o[col_blk][0][col4].x + s_red_o[col_blk][1][col4].x));
            s_o[j4 * 4 + 1] = __bfloat162float(__float2bfloat16(s_red_o[col_blk][0][col4].y + s_red_o[col_blk][1][col4].y));
            s_o[j4 * 4 + 2] = __bfloat162float(__float2bfloat16(s_red_o[col_blk][0][col4].z + s_red_o[col_blk][1][col4].z));
            s_o[j4 * 4 + 3] = __bfloat162float(__float2bfloat16(s_red_o[col_blk][0][col4].w + s_red_o[col_blk][1][col4].w));
        }
        __syncthreads();

        float ov = 0.0f;
        if (tid < 128) {
            ov = s_o[tid];
            float ws = q4_warp_sum(ov * ov);
            if ((tid & 63) == 0) s_oss[tid >> 6] = ws;
        }
        __syncthreads();
        if (tid < 128) {
            float inv = rsqrtf((s_oss[0] + s_oss[1]) * (1.0f / 128.0f) + eps);
            float vn = __bfloat162float(__float2bfloat16(ov * inv)) * __bfloat162float(norm_w[tid]);
            float gv = __bfloat162float(z[hv * 128 + tid]);
            float g = use_sigmoid ? q4_sigmoid(gv) : q4_silu(gv);
            out[hv * 128 + tid] = __float2bfloat16(vn * g);
        }
        __syncthreads();
    }
}

__global__ void qwen4_deltanet_conv_qk_c1_kernel(
    const __hip_bfloat16* __restrict__ qkv,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* __restrict__ conv_state,
    float* __restrict__ qk_norm,
    int num_k_heads, int qkv_dim) {
    const int hk = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int key_dim = num_k_heads * 128;
    const int is_k = tid >> 7;
    const int d = tid & 127;
    const int c = is_k * key_dim + hk * 128 + d;
    float h0 = __bfloat162float(conv_state[c]);
    float h1 = __bfloat162float(conv_state[(size_t)qkv_dim + c]);
    float h2 = __bfloat162float(conv_state[(size_t)2 * qkv_dim + c]);
    float xt = __bfloat162float(qkv[c]);
    const __hip_bfloat16* wp = conv_w + (size_t)c * 4;
    float acc = fmaf(h0, __bfloat162float(wp[0]),
                fmaf(h1, __bfloat162float(wp[1]),
                fmaf(h2, __bfloat162float(wp[2]),
                     xt * __bfloat162float(wp[3]))));
    float val = __bfloat162float(__float2bfloat16(q4_silu(acc)));
    conv_state[c] = __float2bfloat16(h1);
    conv_state[(size_t)qkv_dim + c] = __float2bfloat16(h2);
    conv_state[(size_t)2 * qkv_dim + c] = __float2bfloat16(xt);
    __shared__ float s_ss[4];
    float ws = q4_warp_sum(val * val);
    if ((tid & 63) == 0) s_ss[tid >> 6] = ws;
    __syncthreads();
    float ss = is_k ? (s_ss[2] + s_ss[3]) : (s_ss[0] + s_ss[1]);
    float scale = is_k ? rsqrtf(ss + 1e-6f) : (rsqrtf(ss + 1e-6f) * 0.08838834764831845f);
    qk_norm[(size_t)is_k * key_dim + hk * 128 + d] = val * scale;
}

__global__ void qwen4_deltanet_v_ssm_rmsnorm_c1_kernel(
    const __hip_bfloat16* __restrict__ qkv,
    const __hip_bfloat16* __restrict__ z,
    const __hip_bfloat16* __restrict__ a,
    const __hip_bfloat16* __restrict__ b_in,
    const __hip_bfloat16* __restrict__ conv_w,
    __hip_bfloat16* __restrict__ conv_state,
    const float* __restrict__ qk_norm,
    const __hip_bfloat16* __restrict__ A_log,
    const __hip_bfloat16* __restrict__ dt_bias,
    float* __restrict__ ssm_state,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int num_k_heads, int num_v_heads, float eps, bool use_sigmoid) {
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    const int v_per_k = num_v_heads / num_k_heads;
    const int hk = hv / v_per_k;
    const int key_dim = num_k_heads * 128;
    const int val_dim = num_v_heads * 128;
    const int qkv_dim = 2 * key_dim + val_dim;

    __shared__ float s_q[128], s_k[128], s_v[128], s_o[128], s_oss[2];
    __shared__ q4_f32x4_t s_red[8][32];

    if (tid < 128) {
        s_q[tid] = qk_norm[hk * 128 + tid];
    } else if (tid < 256) {
        s_k[tid - 128] = qk_norm[key_dim + hk * 128 + (tid - 128)];
    } else if (tid < 384) {
        int d = tid - 256;
        int c = 2 * key_dim + hv * 128 + d;
        float h0 = __bfloat162float(conv_state[c]);
        float h1 = __bfloat162float(conv_state[(size_t)qkv_dim + c]);
        float h2 = __bfloat162float(conv_state[(size_t)2 * qkv_dim + c]);
        float xt = __bfloat162float(qkv[c]);
        const __hip_bfloat16* wp = conv_w + (size_t)c * 4;
        float acc = fmaf(h0, __bfloat162float(wp[0]),
                    fmaf(h1, __bfloat162float(wp[1]),
                    fmaf(h2, __bfloat162float(wp[2]),
                         xt * __bfloat162float(wp[3]))));
        s_v[d] = __bfloat162float(__float2bfloat16(q4_silu(acc)));
        conv_state[c] = __float2bfloat16(h1);
        conv_state[(size_t)qkv_dim + c] = __float2bfloat16(h2);
        conv_state[(size_t)2 * qkv_dim + c] = __float2bfloat16(xt);
    }

    const int j4 = tid & 31;
    const int row_g = tid >> 5;
    const int wid = tid >> 6;
    q4_f32x4_t* S4 = reinterpret_cast<q4_f32x4_t*>(ssm_state + (size_t)hv * 128 * 128);
    q4_f32x4_t s_reg[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s_reg[r] = __builtin_nontemporal_load(S4 + (r * 16 + row_g) * 32 + j4);
    }
    __syncthreads();

    float neg_exp_A = -expf(__bfloat162float(A_log[hv]));
    float dt_b = __bfloat162float(dt_bias[hv]);
    float beta = q4_sigmoid(__bfloat162float(b_in[hv]));
    float decay = expf(neg_exp_A * q4_softplus(__bfloat162float(a[hv]) + dt_b));

    q4_f32x4_t kv_mem = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float sk = s_k[r * 16 + row_g];
        s_reg[r] *= decay;
        kv_mem += s_reg[r] * sk;
    }
    kv_mem[0] += __shfl_xor(kv_mem[0], 32);
    kv_mem[1] += __shfl_xor(kv_mem[1], 32);
    kv_mem[2] += __shfl_xor(kv_mem[2], 32);
    kv_mem[3] += __shfl_xor(kv_mem[3], 32);
    if ((tid & 32) == 0) s_red[wid][j4] = kv_mem;
    __syncthreads();

    q4_f32x4_t kv_tot = s_red[0][j4] + s_red[1][j4] + s_red[2][j4] + s_red[3][j4]
                      + s_red[4][j4] + s_red[5][j4] + s_red[6][j4] + s_red[7][j4];
    q4_f32x4_t v4 = {s_v[j4 * 4 + 0], s_v[j4 * 4 + 1], s_v[j4 * 4 + 2], s_v[j4 * 4 + 3]};
    q4_f32x4_t delta = (v4 - kv_tot) * beta;

    q4_f32x4_t o_j = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int row_i = r * 16 + row_g;
        float sk = s_k[row_i];
        float sq = s_q[row_i];
        s_reg[r] += delta * sk;
        o_j += s_reg[r] * sq;
        __builtin_nontemporal_store(s_reg[r], S4 + row_i * 32 + j4);
    }
    o_j[0] += __shfl_xor(o_j[0], 32);
    o_j[1] += __shfl_xor(o_j[1], 32);
    o_j[2] += __shfl_xor(o_j[2], 32);
    o_j[3] += __shfl_xor(o_j[3], 32);
    if ((tid & 32) == 0) s_red[wid][j4] = o_j;
    __syncthreads();

    if (tid < 32) {
        q4_f32x4_t ot = s_red[0][j4] + s_red[1][j4] + s_red[2][j4] + s_red[3][j4]
                      + s_red[4][j4] + s_red[5][j4] + s_red[6][j4] + s_red[7][j4];
        s_o[j4 * 4 + 0] = __bfloat162float(__float2bfloat16(ot[0]));
        s_o[j4 * 4 + 1] = __bfloat162float(__float2bfloat16(ot[1]));
        s_o[j4 * 4 + 2] = __bfloat162float(__float2bfloat16(ot[2]));
        s_o[j4 * 4 + 3] = __bfloat162float(__float2bfloat16(ot[3]));
    }
    __syncthreads();

    if (tid < 128) {
        float ov = s_o[tid];
        float ws = q4_warp_sum(ov * ov);
        if ((tid & 63) == 0) s_oss[tid >> 6] = ws;
    }
    __syncthreads();
    if (tid < 128) {
        float inv = rsqrtf((s_oss[0] + s_oss[1]) * (1.0f / 128.0f) + eps);
        float vn = __bfloat162float(__float2bfloat16(s_o[tid] * inv)) * __bfloat162float(norm_w[tid]);
        float gv = __bfloat162float(z[hv * 128 + tid]);
        float g = use_sigmoid ? q4_sigmoid(gv) : q4_silu(gv);
        out[hv * 128 + tid] = __float2bfloat16(vn * g);
    }
}

void launch_qwen4_deltanet_fused_c1(
    const __hip_bfloat16* qkv, const __hip_bfloat16* z,
    const __hip_bfloat16* a, const __hip_bfloat16* b,
    const __hip_bfloat16* conv_w, __hip_bfloat16* conv_state,
    const __hip_bfloat16* A_log, const __hip_bfloat16* dt_bias,
    float* ssm_state, const __hip_bfloat16* norm_w, __hip_bfloat16* out,
    int num_k_heads, int num_v_heads, int head_dim, int ksize,
    float eps, bool use_sigmoid, hipStream_t stream,
    float* qk_scratch) {
    if (num_k_heads <= 0 || num_v_heads <= 0) return;
    if (qk_scratch) {
        int qkv_dim = 2 * num_k_heads * 128 + num_v_heads * 128;
        hipLaunchKernelGGL(qwen4_deltanet_conv_qk_c1_kernel, dim3(num_k_heads), dim3(256), 0, stream,
                           qkv, conv_w, conv_state, qk_scratch, num_k_heads, qkv_dim);
        hipLaunchKernelGGL(qwen4_deltanet_v_ssm_rmsnorm_c1_kernel, dim3(num_v_heads), dim3(512), 0, stream,
                           qkv, z, a, b, conv_w, conv_state, qk_scratch, A_log, dt_bias, ssm_state,
                           norm_w, out, num_k_heads, num_v_heads, eps, use_sigmoid);
        return;
    }
    hipLaunchKernelGGL(qwen4_deltanet_fused_c1_vec4_kernel, dim3(num_k_heads), dim3(512), 0, stream,
                       qkv, z, a, b, conv_w, conv_state, A_log, dt_bias, ssm_state, norm_w, out,
                       num_k_heads, num_v_heads, eps, use_sigmoid);
}

__global__ void qwen4_attn_qk_prep_batch_kernel(
    const __hip_bfloat16* __restrict__ q_proj_out, const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ v_in, const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w, __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* const* __restrict__ d_k_caches, __hip_bfloat16* const* __restrict__ d_v_caches,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    int qkv_stride) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt % L;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    if (h < Hq) {
        size_t in_base = (qkv_stride > 0)
            ? ((size_t)gt * qkv_stride + (size_t)h * (2 * head_dim))
            : (((size_t)gt * Hq + h) * (2 * head_dim));
        size_t out_base = ((size_t)gt * Hq + h) * head_dim;
        float qv = __bfloat162float(q_proj_out[in_base + d]);
        gate_out[out_base + d] = q_proj_out[in_base + head_dim + d];
        float ss = q4_block_sum(qv * qv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            q_out[out_base + d] = __float2bfloat16(x0);
            q_out[out_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            q_out[out_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else {
        int kh = h - Hq;
        __hip_bfloat16* k_cache = d_k_caches[b];
        __hip_bfloat16* v_cache = d_v_caches[b];
        size_t in_base = (qkv_stride > 0)
            ? ((size_t)gt * qkv_stride + (size_t)kh * head_dim)
            : (((size_t)gt * Hkv + kh) * head_dim);
        size_t cache_base = ((size_t)pos * Hkv + kh) * head_dim;
        v_cache[cache_base + d] = v_in[in_base + d];
        float kv = __bfloat162float(k_in[in_base + d]);
        float ss = q4_block_sum(kv * kv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = kv * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            k_cache[cache_base + d] = __float2bfloat16(x0);
            k_cache[cache_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            k_cache[cache_base + d] = __float2bfloat16(s_buf[d]);
        }
    }
}

void launch_qwen4_attn_qk_prep_batch(
    const __hip_bfloat16* q_proj_out, const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* const* d_k_caches, __hip_bfloat16* const* d_v_caches,
    int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int rotary_dim, float rope_theta, float eps,
    hipStream_t stream, int qkv_stride) {
    if (B <= 0 || L <= 0) return;
    hipLaunchKernelGGL(qwen4_attn_qk_prep_batch_kernel, dim3(B * L, Hq + Hkv), dim3(head_dim), 0, stream,
                       q_proj_out, k_in, v_in, q_norm_w, k_norm_w, q_out, gate_out, d_k_caches, d_v_caches,
                       L, d_positions, Hq, Hkv, head_dim, rotary_dim, rope_theta, eps, qkv_stride);
}

// Fused L=1 batched attn_qk_prep + qsa_k_compress (-10 kernel launches/step!)
__global__ void qwen4_attn_qk_prep_and_qsa_l1_batch_kernel(
    const __hip_bfloat16* __restrict__ qkvi,
    const __hip_bfloat16* __restrict__ q_norm_w,
    const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* __restrict__ q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    const __hip_bfloat16* __restrict__ idx_k_norm_w,
    __hip_bfloat16* const* __restrict__ d_k_tails,
    __hip_bfloat16* const* __restrict__ d_comp_ks,
    const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim, int idx_n_heads, int idx_head_dim,
    int rotary_dim, int compress_ratio, float rope_theta, float eps, int qkvi_stride) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int pos = d_positions[b];
    __shared__ float smem[32];
    __shared__ float s_buf[256];
    int q_dim = Hq * head_dim;
    int kv_dim = Hkv * head_dim;
    const __hip_bfloat16* row = qkvi + (size_t)b * qkvi_stride;

    if (h < Hq) {
        size_t in_base = (size_t)h * (2 * head_dim);
        size_t out_base = ((size_t)b * Hq + h) * head_dim;
        float qv = __bfloat162float(row[in_base + d]);
        gate_out[out_base + d] = row[in_base + head_dim + d];
        float ss = q4_block_sum(qv * qv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = qv * inv * (1.0f + __bfloat162float(q_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            q_out[out_base + d] = __float2bfloat16(x0);
            q_out[out_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            q_out[out_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else if (h < Hq + Hkv) {
        int kh = h - Hq;
        __hip_bfloat16* k_cache = d_k_caches[b];
        __hip_bfloat16* v_cache = d_v_caches[b];
        const __hip_bfloat16* k_in = row + q_dim * 2 + (size_t)kh * head_dim;
        const __hip_bfloat16* v_in = row + q_dim * 2 + kv_dim + (size_t)kh * head_dim;
        size_t cache_base = ((size_t)pos * Hkv + kh) * head_dim;
        v_cache[cache_base + d] = v_in[d];
        float kv = __bfloat162float(k_in[d]);
        float ss = q4_block_sum(kv * kv, smem);
        float inv = rsqrtf(ss / (float)head_dim + eps);
        s_buf[d] = kv * inv * (1.0f + __bfloat162float(k_norm_w[d]));
        __syncthreads();
        int half_r = rotary_dim / 2;
        if (d < half_r) {
            float x0 = s_buf[d], x1 = s_buf[d + half_r];
            q4_apply_rope_pair(x0, x1, d, pos, rotary_dim, rope_theta);
            k_cache[cache_base + d] = __float2bfloat16(x0);
            k_cache[cache_base + d + half_r] = __float2bfloat16(x1);
        } else if (d >= rotary_dim) {
            k_cache[cache_base + d] = __float2bfloat16(s_buf[d]);
        }
    } else {
        // QSA k_compress for batch item b
        __hip_bfloat16* k_tail = d_k_tails[b];
        __hip_bfloat16* comp_k_cache = d_comp_ks[b];
        int slot_in_grp = pos % compress_ratio;
        const __hip_bfloat16* idx_k = row + q_dim * 2 + 2 * kv_dim + idx_n_heads * idx_head_dim;
        if (d < idx_head_dim) {
            k_tail[slot_in_grp * idx_head_dim + d] = idx_k[d];
        }
        __syncthreads();
        if (slot_in_grp == compress_ratio - 1) {
            float mean_v = 0.0f;
            if (d < idx_head_dim) {
                float sum = 0.0f;
                for (int r = 0; r < compress_ratio; ++r) sum += __bfloat162float(k_tail[r * idx_head_dim + d]);
                mean_v = __bfloat162float(__float2bfloat16(sum / (float)compress_ratio));
            }
            float ss = q4_block_sum((d < idx_head_dim) ? (mean_v * mean_v) : 0.0f, smem);
            float inv = rsqrtf(ss / (float)idx_head_dim + eps);
            if (d < idx_head_dim) {
                s_buf[d] = mean_v * inv * (1.0f + __bfloat162float(idx_k_norm_w[d]));
            }
            __syncthreads();
            int grp_idx = pos / compress_ratio;
            int grp_start_pos = grp_idx * compress_ratio;
            int half_r = rotary_dim / 2;
            if (d < half_r) {
                float x0 = s_buf[d], x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, rotary_dim, rope_theta);
                comp_k_cache[(size_t)grp_idx * idx_head_dim + d] = __float2bfloat16(x0);
                comp_k_cache[(size_t)grp_idx * idx_head_dim + d + half_r] = __float2bfloat16(x1);
            } else if (d >= rotary_dim && d < idx_head_dim) {
                comp_k_cache[(size_t)grp_idx * idx_head_dim + d] = __float2bfloat16(s_buf[d]);
            }
        }
    }
}

void launch_qwen4_attn_qk_prep_and_qsa_l1_batch(
    const __hip_bfloat16* qkvi,
    const __hip_bfloat16* q_norm_w, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* q_out, __hip_bfloat16* gate_out,
    __hip_bfloat16* const* d_k_caches, __hip_bfloat16* const* d_v_caches,
    const __hip_bfloat16* idx_k_norm_w,
    __hip_bfloat16* const* d_k_tails, __hip_bfloat16* const* d_comp_ks,
    int B, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, int idx_n_heads, int idx_head_dim,
    int rotary_dim, int compress_ratio, float rope_theta, float eps,
    int qkvi_stride, hipStream_t stream) {
    if (B <= 0) return;
    hipLaunchKernelGGL(qwen4_attn_qk_prep_and_qsa_l1_batch_kernel, dim3(B, Hq + Hkv + 1), dim3(head_dim), 0, stream,
                       qkvi, q_norm_w, k_norm_w, q_out, gate_out, d_k_caches, d_v_caches,
                       idx_k_norm_w, d_k_tails, d_comp_ks, d_positions,
                       Hq, Hkv, head_dim, idx_n_heads, idx_head_dim, rotary_dim, compress_ratio,
                       rope_theta, eps, qkvi_stride);
}

__global__ void qwen4_qsa_k_compress_batch_kernel(
    const __hip_bfloat16* __restrict__ idx_qk, const __hip_bfloat16* __restrict__ k_norm_w,
    __hip_bfloat16* const* __restrict__ d_k_tails, __hip_bfloat16* const* __restrict__ d_comp_ks,
    int L, const int32_t* __restrict__ d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio, float rope_theta, float eps,
    __hip_bfloat16* const* __restrict__ d_snap_tails, int in_stride) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    int start_pos = d_positions[b];
    __hip_bfloat16* k_tail = d_k_tails[b];
    __hip_bfloat16* comp_k_cache = d_comp_ks[b];
    __hip_bfloat16* snap_tail = d_snap_tails ? d_snap_tails[b] : nullptr;

    __shared__ float smem[32];
    __shared__ float s_buf[128];
    int k_offset = n_heads * head_dim;
    int stride = (in_stride > 0) ? in_stride : ((n_heads + 1) * head_dim);
    int tok_base = b * L;
    for (int t = 0; t < L; ++t) {
        int pos = start_pos + t;
        int slot_in_grp = pos % compress_ratio;
        k_tail[slot_in_grp * head_dim + d] = idx_qk[(size_t)(tok_base + t) * stride + k_offset + d];
        __syncthreads();
        if (slot_in_grp == compress_ratio - 1) {
            float sum = 0.0f;
            for (int r = 0; r < compress_ratio; ++r) sum += __bfloat162float(k_tail[r * head_dim + d]);
            float mean_v = __bfloat162float(__float2bfloat16(sum / (float)compress_ratio));
            float ss = q4_block_sum(mean_v * mean_v, smem);
            float inv = rsqrtf(ss / (float)head_dim + eps);
            s_buf[d] = mean_v * inv * (1.0f + __bfloat162float(k_norm_w[d]));
            __syncthreads();
            int grp_idx = pos / compress_ratio;
            int grp_start_pos = grp_idx * compress_ratio;
            int half_r = rotary_dim / 2;
            if (d < half_r) {
                float x0 = s_buf[d], x1 = s_buf[d + half_r];
                q4_apply_rope_pair(x0, x1, d, grp_start_pos, rotary_dim, rope_theta);
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(x0);
                comp_k_cache[(size_t)grp_idx * head_dim + d + half_r] = __float2bfloat16(x1);
            } else if (d >= rotary_dim) {
                comp_k_cache[(size_t)grp_idx * head_dim + d] = __float2bfloat16(s_buf[d]);
            }
            __syncthreads();
        }
        if (snap_tail && t < L - 1) {
            __hip_bfloat16* dst = snap_tail + (size_t)t * compress_ratio * head_dim;
            for (int r = 0; r < compress_ratio; ++r) dst[r * head_dim + d] = k_tail[r * head_dim + d];
        }
    }
}

void launch_qwen4_qsa_k_compress_batch(
    const __hip_bfloat16* idx_qk, const __hip_bfloat16* k_norm_w,
    __hip_bfloat16* const* d_k_tails, __hip_bfloat16* const* d_comp_ks,
    int B, int L, const int32_t* d_positions,
    int n_heads, int head_dim, int rotary_dim, int compress_ratio,
    float rope_theta, float eps, hipStream_t stream,
    __hip_bfloat16* const* d_snap_tails, int in_stride) {
    if (B <= 0 || L <= 0) return;
    hipLaunchKernelGGL(qwen4_qsa_k_compress_batch_kernel, dim3(B), dim3(head_dim), 0, stream,
                       idx_qk, k_norm_w, d_k_tails, d_comp_ks, L, d_positions,
                       n_heads, head_dim, rotary_dim, compress_ratio, rope_theta, eps, d_snap_tails, in_stride);
}

__global__ void qwen4_dense_attn_batch_kernel(
    const __hip_bfloat16* __restrict__ q, const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* const* __restrict__ d_k_caches, __hip_bfloat16* const* __restrict__ d_v_caches,
    __hip_bfloat16* __restrict__ out, int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int head_dim) {
    int gt = blockIdx.x;
    int b = gt / L;
    int t = gt % L;
    int hq = blockIdx.y;
    int hkv = hq / (Hq / Hkv);
    int d = threadIdx.x;
    int pos = d_positions[b] + t;
    const __hip_bfloat16* k_cache = d_k_caches[b];
    const __hip_bfloat16* v_cache = d_v_caches[b];
    float scale = rsqrtf((float)head_dim);

    size_t q_base = ((size_t)gt * Hq + hq) * head_dim;
    float q_val = __bfloat162float(q[q_base + d]) * scale;

    __shared__ float smem[32];
    float m_i = -FLT_MAX, l_i = 0.0f, acc = 0.0f;
    for (int kv_pos = 0; kv_pos <= pos; ++kv_pos) {
        size_t kv_base = ((size_t)kv_pos * Hkv + hkv) * head_dim;
        float score = q4_block_sum(q_val * __bfloat162float(k_cache[kv_base + d]), smem);
        float m_new = fmaxf(m_i, score);
        float alpha = expf(m_i - m_new);
        float p = expf(score - m_new);
        l_i = l_i * alpha + p;
        acc = acc * alpha + p * __bfloat162float(v_cache[kv_base + d]);
        m_i = m_new;
    }
    float o_val = (l_i > 0.0f) ? (acc / l_i) : 0.0f;
    float g_val = q4_sigmoid(__bfloat162float(gate[q_base + d]));
    out[q_base + d] = __float2bfloat16(o_val * g_val);
}

// Adaptive split-KV GQA8 batched FlashDecoding (head_dim=256, Hq=Hkv*8, 100% HIP-Graph safe!)
// Shares K/V loads across all 8 Q heads per KV head via LDS and splits KV across CUs.
__global__ void qwen4_dense_attn_batch_gqa8_split_kernel(
    const __hip_bfloat16* __restrict__ q,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    float* __restrict__ split_buf, // [T, Hq, n_splits, 258]
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int n_splits) {
    const int gt = blockIdx.x;
    const int b = gt / L;
    const int t = gt % L;
    const int hkv = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int hq = hkv * 8 + wid;
    const int pos = d_positions[b] + t;
    const __hip_bfloat16* k_cache = d_k_caches[b];
    const __hip_bfloat16* v_cache = d_v_caches[b];
    const float scale = 0.0625f * 1.4426950408889634f; // 1/sqrt(256) * log2(e) for 1-inst exp2f!

    size_t q_base = ((size_t)gt * Hq + hq) * 256 + lane * 8;
    uint4 qv = *reinterpret_cast<const uint4*>(q + q_base);
    float2 q0 = q4_bf16x2_u32_to_f32x2(qv.x);
    float2 q1 = q4_bf16x2_u32_to_f32x2(qv.y);
    float2 q2 = q4_bf16x2_u32_to_f32x2(qv.z);
    float2 q3 = q4_bf16x2_u32_to_f32x2(qv.w);
    float qr[8] = {
        q0.x * scale, q0.y * scale, q1.x * scale, q1.y * scale,
        q2.x * scale, q2.y * scale, q3.x * scale, q3.y * scale
    };

    __shared__ uint4 s_K[8][32];
    __shared__ uint4 s_V[8][32];

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    int n_blks = (pos + 8) >> 3;
    q4_u32x4_t k_pf = {0, 0, 0, 0}, v_pf = {0, 0, 0, 0};
    if (sp < n_blks) {
        int base_p = sp << 3;
        int valid_cnt = q4_min(8, pos + 1 - base_p);
        if (wid < valid_cnt) {
            size_t kv_base = ((size_t)(base_p + wid) * Hkv + hkv) * 256 + lane * 8;
            k_pf = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4_t*>(k_cache + kv_base));
            v_pf = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4_t*>(v_cache + kv_base));
        }
    }

    for (int blk = sp; blk < n_blks; blk += n_splits) {
        int base_p = blk << 3;
        int valid_cnt = q4_min(8, pos + 1 - base_p);
        s_K[wid][lane] = make_uint4(k_pf[0], k_pf[1], k_pf[2], k_pf[3]);
        s_V[wid][lane] = make_uint4(v_pf[0], v_pf[1], v_pf[2], v_pf[3]);
        __syncthreads();

        int nxt_blk = blk + n_splits;
        if (nxt_blk < n_blks) {
            int nxt_base = nxt_blk << 3;
            int nxt_valid = q4_min(8, pos + 1 - nxt_base);
            if (wid < nxt_valid) {
                size_t kv_base = ((size_t)(nxt_base + wid) * Hkv + hkv) * 256 + lane * 8;
                k_pf = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4_t*>(k_cache + kv_base));
                v_pf = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4_t*>(v_cache + kv_base));
            }
        }

        float scores[8];
        float blk_max = -FLT_MAX;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < valid_cnt) {
                uint4 kv = s_K[r][lane];
                float2 k0 = q4_bf16x2_u32_to_f32x2(kv.x);
                float2 k1 = q4_bf16x2_u32_to_f32x2(kv.y);
                float2 k2 = q4_bf16x2_u32_to_f32x2(kv.z);
                float2 k3 = q4_bf16x2_u32_to_f32x2(kv.w);
                float dot = qr[0] * k0.x;
                dot = fmaf(qr[1], k0.y, dot);
                dot = fmaf(qr[2], k1.x, dot); dot = fmaf(qr[3], k1.y, dot);
                dot = fmaf(qr[4], k2.x, dot); dot = fmaf(qr[5], k2.y, dot);
                dot = fmaf(qr[6], k3.x, dot); dot = fmaf(qr[7], k3.y, dot);
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor(dot, off, 32);
                }
                scores[r] = dot;
                blk_max = fmaxf(blk_max, dot);
            } else {
                scores[r] = -FLT_MAX;
            }
        }

        float m_new = fmaxf(m_i, blk_max);
        float alpha = (m_i > -1e30f) ? exp2f(m_i - m_new) : 0.0f;
        l_i *= alpha;
        m_i = m_new;
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] *= alpha;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < valid_cnt) {
                float p = exp2f(scores[r] - m_new);
                l_i += p;
                uint4 vv = s_V[r][lane];
                float2 v0 = q4_bf16x2_u32_to_f32x2(vv.x);
                float2 v1 = q4_bf16x2_u32_to_f32x2(vv.y);
                float2 v2 = q4_bf16x2_u32_to_f32x2(vv.z);
                float2 v3 = q4_bf16x2_u32_to_f32x2(vv.w);
                acc[0] = fmaf(p, v0.x, acc[0]); acc[1] = fmaf(p, v0.y, acc[1]);
                acc[2] = fmaf(p, v1.x, acc[2]); acc[3] = fmaf(p, v1.y, acc[3]);
                acc[4] = fmaf(p, v2.x, acc[4]); acc[5] = fmaf(p, v2.y, acc[5]);
                acc[6] = fmaf(p, v3.x, acc[6]); acc[7] = fmaf(p, v3.y, acc[7]);
            }
        }
        __syncthreads();
    }

    size_t sb_off = (((size_t)gt * Hq + hq) * n_splits + sp) * 258;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        split_buf[sb_off + lane * 8 + i] = acc[i];
    }
    if (lane == 0) {
        split_buf[sb_off + 256] = m_i;
        split_buf[sb_off + 257] = l_i;
    }
}

__global__ void qwen4_dense_attn_batch_gqa8_combine_kernel(
    const float* __restrict__ split_buf,
    const __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    int Hq, int n_splits) {
    int gt = blockIdx.x;
    int hq = blockIdx.y * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31; // 0..31 (8 dims per lane = 256)
    if (hq >= Hq) return;
    size_t head_base = ((size_t)gt * Hq + hq) * n_splits * 258;

    float m_tot = -FLT_MAX;
    float l_tot = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int sp = 0; sp < n_splits; ++sp) {
        size_t off = head_base + (size_t)sp * 258;
        float l_sp = split_buf[off + 257];
        if (l_sp <= 0.0f) continue;
        float m_sp = split_buf[off + 256];
        float m_new = fmaxf(m_tot, m_sp);
        float a_old = (m_tot > -1e30f) ? exp2f(m_tot - m_new) : 0.0f;
        float a_new = exp2f(m_sp - m_new);
        l_tot = l_tot * a_old + l_sp * a_new;
        m_tot = m_new;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i] = fmaf(a_new, split_buf[off + lane * 8 + i], acc[i] * a_old);
        }
    }

    float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    size_t q_base = ((size_t)gt * Hq + hq) * 256 + lane * 8;
    uint4 gv = *reinterpret_cast<const uint4*>(gate + q_base);
    float2 g0 = q4_bf16x2_u32_to_f32x2(gv.x);
    float2 g1 = q4_bf16x2_u32_to_f32x2(gv.y);
    float2 g2 = q4_bf16x2_u32_to_f32x2(gv.z);
    float2 g3 = q4_bf16x2_u32_to_f32x2(gv.w);
    float r0 = acc[0] * inv_l * q4_sigmoid(g0.x), r1 = acc[1] * inv_l * q4_sigmoid(g0.y);
    float r2 = acc[2] * inv_l * q4_sigmoid(g1.x), r3 = acc[3] * inv_l * q4_sigmoid(g1.y);
    float r4 = acc[4] * inv_l * q4_sigmoid(g2.x), r5 = acc[5] * inv_l * q4_sigmoid(g2.y);
    float r6 = acc[6] * inv_l * q4_sigmoid(g3.x), r7 = acc[7] * inv_l * q4_sigmoid(g3.y);
    uint4 ov;
    ov.x = q4_f32x2_to_bf16x2_u32(r0, r1);
    ov.y = q4_f32x2_to_bf16x2_u32(r2, r3);
    ov.z = q4_f32x2_to_bf16x2_u32(r4, r5);
    ov.w = q4_f32x2_to_bf16x2_u32(r6, r7);
    *reinterpret_cast<uint4*>(out + q_base) = ov;
    if (out_fp8) {
        uint2 fv;
        fv.x = q4_f32x4_to_fp8x4_u32(r0, r1, r2, r3);
        fv.y = q4_f32x4_to_fp8x4_u32(r4, r5, r6, r7);
        *reinterpret_cast<uint2*>(out_fp8 + q_base) = fv;
    }
}

// gfx950 4-wave64 MFMA GQA8 batched FlashDecoding (4,878 GB/s at B=64, 3-6x faster than scalar!)
__global__ void qwen4_dense_attn_batch_gqa8_4w_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ q,
    __hip_bfloat16* const* __restrict__ d_k_caches,
    __hip_bfloat16* const* __restrict__ d_v_caches,
    float* __restrict__ split_buf,
    int L, const int32_t* __restrict__ d_positions,
    int Hq, int Hkv, int n_splits) {
#if defined(__gfx950__)
    const int gt = blockIdx.x;
    const int b = gt / L;
    const int t = gt % L;
    const int hkv = blockIdx.y;
    const int sp = blockIdx.z;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int r = lane & 15;
    const int kgrp = lane >> 4;
    const int pos = d_positions[b] + t;
    const __hip_bfloat16* k_cache = d_k_caches[b];
    const __hip_bfloat16* v_cache = d_v_caches[b];
    const float scale = 0.0625f * 1.4426950408889634f;

    q4_bf16x8_t q_reg[2];
    if (r < 8) {
        const __hip_bfloat16* qp = q + ((size_t)gt * Hq + hkv * 8 + r) * 256 + wid * 64 + kgrp * 8;
        q_reg[0] = *reinterpret_cast<const q4_bf16x8_t*>(qp);
        q_reg[1] = *reinterpret_cast<const q4_bf16x8_t*>(qp + 32);
    } else {
        q_reg[0] = {0, 0, 0, 0, 0, 0, 0, 0};
        q_reg[1] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    q4_f32x4_t o_acc[4] = {{0,0,0,0}, {0,0,0,0}, {0,0,0,0}, {0,0,0,0}};
    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    __shared__ uint4 s_kv[32][33];
    __shared__ float s_S[4][2][128];
    __shared__ uint32_t s_P[8][16];

    const int ld_row = tid >> 5;
    const int ld_col = tid & 31;

    int n_blks = (pos + 32) >> 5;
    for (int blk = sp; blk < n_blks; blk += n_splits) {
        int base_p = blk << 5;
        int valid_cnt = q4_min(32, pos + 1 - base_p);

        #pragma unroll
        for (int p8 = 0; p8 < 32; p8 += 8) {
            int p = p8 + ld_row;
            if (p < valid_cnt) {
                size_t off = ((size_t)(base_p + p) * Hkv + hkv) * 256 + ld_col * 8;
                q4_u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4_t*>(k_cache + off));
                s_kv[p][ld_col] = make_uint4(v[0], v[1], v[2], v[3]);
            } else {
                s_kv[p][ld_col] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        q4_f32x4_t s0 = {0,0,0,0}, s1 = {0,0,0,0};
        int c_base = wid * 8 + kgrp;
        uint4 k00 = s_kv[r][c_base],      k01 = s_kv[r][c_base + 4];
        uint4 k10 = s_kv[16 + r][c_base], k11 = s_kv[16 + r][c_base + 4];
        s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(*reinterpret_cast<const q4_bf16x8_t*>(&k00), q_reg[0], s0, 0, 0, 0);
        s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(*reinterpret_cast<const q4_bf16x8_t*>(&k01), q_reg[1], s0, 0, 0, 0);
        s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(*reinterpret_cast<const q4_bf16x8_t*>(&k10), q_reg[0], s1, 0, 0, 0);
        s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(*reinterpret_cast<const q4_bf16x8_t*>(&k11), q_reg[1], s1, 0, 0, 0);

        if (r < 8) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int idx = (kgrp * 4 + i) * 8 + r;
                s_S[wid][0][idx] = s0[i];
                s_S[wid][1][idx] = s1[i];
            }
        }
        __syncthreads();

        q4_u32x4_t v_pf[4];
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            int p = s * 8 + ld_row;
            if (p < valid_cnt) {
                size_t off = ((size_t)(base_p + p) * Hkv + hkv) * 256 + ld_col * 8;
                v_pf[s] = __builtin_nontemporal_load(reinterpret_cast<const q4_u32x4_t*>(v_cache + off));
            } else {
                v_pf[s] = {0, 0, 0, 0};
            }
        }

        if (r < 8) {
            float local_max = -FLT_MAX;
            float sc0[4], sc1[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int p0 = kgrp * 4 + i;
                int p1 = 16 + p0;
                int idx = p0 * 8 + r;
                float v0 = s_S[0][0][idx] + s_S[1][0][idx] + s_S[2][0][idx] + s_S[3][0][idx];
                float v1 = s_S[0][1][idx] + s_S[1][1][idx] + s_S[2][1][idx] + s_S[3][1][idx];
                sc0[i] = (p0 < valid_cnt) ? (v0 * scale) : -FLT_MAX;
                sc1[i] = (p1 < valid_cnt) ? (v1 * scale) : -FLT_MAX;
                local_max = fmaxf(local_max, fmaxf(sc0[i], sc1[i]));
            }
            local_max = fmaxf(local_max, __shfl_xor(local_max, 16));
            local_max = fmaxf(local_max, __shfl_xor(local_max, 32));
            float m_new = fmaxf(m_i, local_max);
            float alpha = (m_i > -1e30f) ? exp2f(m_i - m_new) : 0.0f;

            float p0_0 = (kgrp * 4 + 0 < valid_cnt) ? exp2f(sc0[0] - m_new) : 0.0f;
            float p0_1 = (kgrp * 4 + 1 < valid_cnt) ? exp2f(sc0[1] - m_new) : 0.0f;
            float p0_2 = (kgrp * 4 + 2 < valid_cnt) ? exp2f(sc0[2] - m_new) : 0.0f;
            float p0_3 = (kgrp * 4 + 3 < valid_cnt) ? exp2f(sc0[3] - m_new) : 0.0f;
            float p1_0 = (16 + kgrp * 4 + 0 < valid_cnt) ? exp2f(sc1[0] - m_new) : 0.0f;
            float p1_1 = (16 + kgrp * 4 + 1 < valid_cnt) ? exp2f(sc1[1] - m_new) : 0.0f;
            float p1_2 = (16 + kgrp * 4 + 2 < valid_cnt) ? exp2f(sc1[2] - m_new) : 0.0f;
            float p1_3 = (16 + kgrp * 4 + 3 < valid_cnt) ? exp2f(sc1[3] - m_new) : 0.0f;
            float local_sum = (p0_0 + p0_1 + p0_2 + p0_3) + (p1_0 + p1_1 + p1_2 + p1_3);
            local_sum += __shfl_xor(local_sum, 16);
            local_sum += __shfl_xor(local_sum, 32);
            l_i = l_i * alpha + local_sum;
            m_i = m_new;
            if (alpha != 1.0f) {
                #pragma unroll
                for (int d16 = 0; d16 < 4; ++d16) o_acc[d16] *= alpha;
            }
            if (wid == 0) {
                s_P[r][kgrp * 2 + 0]     = q4_f32x2_to_bf16x2_u32(p0_0, p0_1);
                s_P[r][kgrp * 2 + 1]     = q4_f32x2_to_bf16x2_u32(p0_2, p0_3);
                s_P[r][8 + kgrp * 2 + 0] = q4_f32x2_to_bf16x2_u32(p1_0, p1_1);
                s_P[r][8 + kgrp * 2 + 1] = q4_f32x2_to_bf16x2_u32(p1_2, p1_3);
            }
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            s_kv[s * 8 + ld_row][ld_col] = make_uint4(v_pf[s][0], v_pf[s][1], v_pf[s][2], v_pf[s][3]);
        }
        __syncthreads();

        q4_bf16x8_t p_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (r < 8) {
            uint4 p_u4 = make_uint4(s_P[r][kgrp * 4 + 0], s_P[r][kgrp * 4 + 1],
                                    s_P[r][kgrp * 4 + 2], s_P[r][kgrp * 4 + 3]);
            p_reg = *reinterpret_cast<const q4_bf16x8_t*>(&p_u4);
        }
        const short* s_vb = reinterpret_cast<const short*>(s_kv);
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            int d_col = wid * 64 + d16 * 16 + r;
            int kv_base = kgrp * 8;
            q4_bf16x8_t v_reg;
            #pragma unroll
            for (int j = 0; j < 8; ++j) v_reg[j] = s_vb[(kv_base + j) * 264 + d_col];
            o_acc[d16] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[d16], 0, 0, 0);
        }
        __syncthreads();
    }

    if (r < 8) {
        int hq = hkv * 8 + r;
        size_t sb_off = (((size_t)gt * Hq + hq) * n_splits + sp) * 258;
        #pragma unroll
        for (int d16 = 0; d16 < 4; ++d16) {
            int d_base = wid * 64 + d16 * 16 + kgrp * 4;
            split_buf[sb_off + d_base + 0] = o_acc[d16][0];
            split_buf[sb_off + d_base + 1] = o_acc[d16][1];
            split_buf[sb_off + d_base + 2] = o_acc[d16][2];
            split_buf[sb_off + d_base + 3] = o_acc[d16][3];
        }
        if (wid == 0 && kgrp == 0) {
            split_buf[sb_off + 256] = m_i;
            split_buf[sb_off + 257] = l_i;
        }
    }
#endif
}

void launch_qwen4_dense_attn_batch(
    const __hip_bfloat16* q, const __hip_bfloat16* gate,
    __hip_bfloat16* const* d_k_caches, __hip_bfloat16* const* d_v_caches,
    __hip_bfloat16* out, int B, int L, const int32_t* d_positions,
    int Hq, int Hkv, int head_dim, hipStream_t stream,
    float* d_split_buf, int split_cap_ts,
    uint8_t* out_fp8) {
    if (B <= 0 || L <= 0) return;
    int T = B * L;
    if (d_split_buf && head_dim == 256 && Hq == Hkv * 8) {
        bool use_mfma = qwen4_rocm_supports_chunked_deltanet();
        int n_splits = use_mfma ? ((T <= 8) ? 32 : ((T <= 32) ? 16 : 8)) : 32;
        if (T * Hkv > 256) n_splits = 4;
        if (split_cap_ts > 0 && T * n_splits > split_cap_ts) {
            n_splits = split_cap_ts / T;
        }
        if (n_splits >= 1) {
            if (use_mfma) {
                hipLaunchKernelGGL(qwen4_dense_attn_batch_gqa8_4w_mfma_gfx950_kernel, dim3(T, Hkv, n_splits), dim3(256), 0, stream,
                                   q, d_k_caches, d_v_caches, d_split_buf, L, d_positions, Hq, Hkv, n_splits);
            } else {
                hipLaunchKernelGGL(qwen4_dense_attn_batch_gqa8_split_kernel, dim3(T, Hkv, n_splits), dim3(256), 0, stream,
                                   q, d_k_caches, d_v_caches, d_split_buf, L, d_positions, Hq, Hkv, n_splits);
            }
            hipLaunchKernelGGL(qwen4_dense_attn_batch_gqa8_combine_kernel, dim3(T, (Hq + 7) / 8), dim3(256), 0, stream,
                               d_split_buf, gate, out, out_fp8, Hq, n_splits);
            return;
        }
    }
    hipLaunchKernelGGL(qwen4_dense_attn_batch_kernel, dim3(T, Hq), dim3(head_dim), 0, stream,
                       q, gate, d_k_caches, d_v_caches, out, L, d_positions, Hq, Hkv, head_dim);
}

// ---------------------------------------------------------------------------
// 10. Qwen4 DFlash2 Helper Kernels (wave32/wave64-portable)
// ---------------------------------------------------------------------------
__global__ void qwen4_df2_concat_taps_kernel(
    const __hip_bfloat16* __restrict__ taps, int stride,
    __hip_bfloat16* __restrict__ out, int T, int D, int n_taps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (idx >= n_taps * D || t >= T) return;
    int tap = idx / D;
    int d = idx % D;
    out[(size_t)t * (n_taps * D) + idx] = taps[((size_t)tap * stride + t) * D + d];
}

void launch_qwen4_df2_concat_taps(
    const __hip_bfloat16* taps, int stride, __hip_bfloat16* out,
    int T, int D, int n_taps, hipStream_t stream) {
    if (T <= 0 || D <= 0 || n_taps <= 0) return;
    hipLaunchKernelGGL(qwen4_df2_concat_taps_kernel, dim3((n_taps * D + 255) / 256, T), dim3(256), 0, stream,
                       taps, stride, out, T, D, n_taps);
}

__global__ void qwen4_df2_embed_block_kernel(
    const int32_t* __restrict__ d_anchor_tok, int32_t mask_id,
    const __hip_bfloat16* __restrict__ embed_w, __hip_bfloat16* __restrict__ out, int B, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * D) return;
    int b = idx / D;
    int d = idx % D;
    int32_t tok = (b == 0) ? *d_anchor_tok : mask_id;
    out[idx] = embed_w[(size_t)tok * D + d];
}

void launch_qwen4_df2_embed_block(
    const int32_t* d_anchor_tok, int32_t mask_id,
    const __hip_bfloat16* embed_w, __hip_bfloat16* out,
    int B, int D, hipStream_t stream) {
    int n = B * D;
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_df2_embed_block_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
                       d_anchor_tok, mask_id, embed_w, out, B, D);
}

__global__ void qwen4_df2_head_norm_rope_kernel(
    __hip_bfloat16* __restrict__ x, const __hip_bfloat16* __restrict__ w,
    int T, int H, int HD, int start_pos, const int32_t* __restrict__ d_start_pos, float theta, float eps) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    int sp = d_start_pos ? *d_start_pos : start_pos;
    __hip_bfloat16* row = x + ((size_t)t * H + h) * HD;
    __shared__ float smem[32];
    __shared__ float buf[128];

    float v = __bfloat162float(row[d]);
    float ss = q4_block_sum(v * v, smem);
    float inv = rsqrtf(ss / (float)HD + eps);
    buf[d] = v * inv * __bfloat162float(w[d]);
    __syncthreads();

    int half = HD / 2;
    if (d < half) {
        float freq = powf(theta, -2.0f * (float)d / (float)HD);
        float ang = (float)(sp + t) * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = buf[d], x1 = buf[d + half];
        row[d] = __float2bfloat16(x0 * c - x1 * s);
        row[d + half] = __float2bfloat16(x1 * c + x0 * s);
    }
}

void launch_qwen4_df2_head_norm_rope(
    __hip_bfloat16* x, const __hip_bfloat16* w,
    int T, int H, int HD, int start_pos, float theta, float eps, hipStream_t stream,
    const int32_t* d_start_pos) {
    if (T <= 0 || H <= 0) return;
    hipLaunchKernelGGL(qwen4_df2_head_norm_rope_kernel, dim3(T, H), dim3(HD), 0, stream,
                       x, w, T, H, HD, start_pos, d_start_pos, theta, eps);
}

__global__ void qwen4_df2_store_ring_kv_kernel(
    const __hip_bfloat16* __restrict__ k_in, const __hip_bfloat16* __restrict__ v_in,
    __hip_bfloat16* __restrict__ k_cache, __hip_bfloat16* __restrict__ v_cache,
    int T, int start_pos, int cap, int kv_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * kv_dim) return;
    int t = idx / kv_dim;
    int d = idx % kv_dim;
    int pos = (start_pos + t) % cap;
    k_cache[(size_t)pos * kv_dim + d] = k_in[idx];
    v_cache[(size_t)pos * kv_dim + d] = v_in[idx];
}

void launch_qwen4_df2_store_ring_kv(
    const __hip_bfloat16* k_in, const __hip_bfloat16* v_in,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int T, int start_pos, int cap, int kv_dim, hipStream_t stream) {
    int n = T * kv_dim;
    if (n <= 0) return;
    hipLaunchKernelGGL(qwen4_df2_store_ring_kv_kernel, dim3((n + 255) / 256), dim3(256), 0, stream,
                       k_in, v_in, k_cache, v_cache, T, start_pos, cap, kv_dim);
}

__global__ void dequantize_nvfp4_to_bf16_kernel(
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    float global_scale,
    __hip_bfloat16* __restrict__ dst_bf16,
    int N, int K)
{
    int64_t scale_K = K >> 4;
    int64_t blk_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blks = (int64_t)N * scale_K;
    if (blk_idx >= total_blks) return;

    int64_t row = blk_idx / scale_K;
    int64_t blk = blk_idx - row * scale_K;

    float sc = q4_fp8_e4m3_to_f32(W_sc[blk_idx]) * global_scale;
    const uint2* p2 = reinterpret_cast<const uint2*>(W_fp4 + (row * (K >> 1) + blk * 8));
    uint2 wv = *p2;

    uint4 o0 = q4_nvfp4_8_to_bf16x8_u4(wv.x, sc);
    uint4 o1 = q4_nvfp4_8_to_bf16x8_u4(wv.y, sc);

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16 + (row * K + blk * 16));
    dst_u4[0] = o0;
    dst_u4[1] = o1;
}

void launch_dequantize_nvfp4_to_bf16(
    const uint8_t* W_fp4, const uint8_t* W_sc, float global_scale,
    __hip_bfloat16* dst_bf16, int N, int K, hipStream_t stream)
{
    if (!W_fp4 || !W_sc || !dst_bf16 || N <= 0 || K <= 0 || (K & 15) != 0) return;
    int64_t total_blks = (int64_t)N * (K >> 4);
    if (total_blks <= 0) return;
    dim3 block(256);
    dim3 grid((unsigned)((total_blks + 255) / 256));
    hipLaunchKernelGGL(dequantize_nvfp4_to_bf16_kernel, grid, block, 0, stream,
                       W_fp4, W_sc, global_scale, dst_bf16, N, K);
}

#include "models/qwen4/rocm/kv_fp8_kernels.hiph"

} // namespace ink
