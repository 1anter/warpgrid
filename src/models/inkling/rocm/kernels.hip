#include "models/inkling/rocm/kernels.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ink {

static bool has_wave64() {
    static int cached = -1;
    if (cached < 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            cached = (prop.warpSize == 64) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}

bool rocm_is_wave64() {
    return has_wave64();
}

__constant__ float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__constant__ float kE4M3Lut[256] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, 0.0f,
    -0.0f, -0.001953125f, -0.00390625f, -0.005859375f, -0.0078125f, -0.009765625f, -0.01171875f, -0.013671875f,
    -0.015625f, -0.017578125f, -0.01953125f, -0.021484375f, -0.0234375f, -0.025390625f, -0.02734375f, -0.029296875f,
    -0.03125f, -0.03515625f, -0.0390625f, -0.04296875f, -0.046875f, -0.05078125f, -0.0546875f, -0.05859375f,
    -0.0625f, -0.0703125f, -0.078125f, -0.0859375f, -0.09375f, -0.1015625f, -0.109375f, -0.1171875f,
    -0.125f, -0.140625f, -0.15625f, -0.171875f, -0.1875f, -0.203125f, -0.21875f, -0.234375f,
    -0.25f, -0.28125f, -0.3125f, -0.34375f, -0.375f, -0.40625f, -0.4375f, -0.46875f,
    -0.5f, -0.5625f, -0.625f, -0.6875f, -0.75f, -0.8125f, -0.875f, -0.9375f,
    -1.0f, -1.125f, -1.25f, -1.375f, -1.5f, -1.625f, -1.75f, -1.875f,
    -2.0f, -2.25f, -2.5f, -2.75f, -3.0f, -3.25f, -3.5f, -3.75f,
    -4.0f, -4.5f, -5.0f, -5.5f, -6.0f, -6.5f, -7.0f, -7.5f,
    -8.0f, -9.0f, -10.0f, -11.0f, -12.0f, -13.0f, -14.0f, -15.0f,
    -16.0f, -18.0f, -20.0f, -22.0f, -24.0f, -26.0f, -28.0f, -30.0f,
    -32.0f, -36.0f, -40.0f, -44.0f, -48.0f, -52.0f, -56.0f, -60.0f,
    -64.0f, -72.0f, -80.0f, -88.0f, -96.0f, -104.0f, -112.0f, -120.0f,
    -128.0f, -144.0f, -160.0f, -176.0f, -192.0f, -208.0f, -224.0f, -240.0f,
    -256.0f, -288.0f, -320.0f, -352.0f, -384.0f, -416.0f, -448.0f, 0.0f
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down(v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v) {
    __shared__ float smem[64];
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = (blockDim.x + warpSize - 1) / warpSize;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = 0.0f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem[lane] : 0.0f;
        out = warp_reduce_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ float block_reduce_max(float v) {
    __shared__ float smem[64];
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = (blockDim.x + warpSize - 1) / warpSize;
    v = warp_reduce_max(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = -3.402823466e38f;
    if (wid == 0) {
        out = (lane < nwarps) ? smem[lane] : -3.402823466e38f;
        out = warp_reduce_max(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

typedef float f32x2_t __attribute__((ext_vector_type(2)));
typedef int i32x8_t __attribute__((ext_vector_type(8)));
typedef float f32x4_t __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint8_t f32_to_ue8m0_ceil(float amax) {
    if (!(amax > 0.0f)) return 127u;
    float need = amax * (1.0f / 448.0f);
    uint32_t u = __float_as_uint(need);
    int exp = (int)((u >> 23) & 0xFFu);
    if ((u & 0x7FFFFFu) != 0u) ++exp;
    if (exp < 1) exp = 1;
    if (exp > 253) exp = 253;
    return (uint8_t)exp;
}

__device__ __forceinline__ float ue8m0_inv_f32(uint8_t e) {
    int inv_exp = 254 - (int)e;
    if (inv_exp < 1) inv_exp = 1;
    if (inv_exp > 253) inv_exp = 253;
    return __uint_as_float((uint32_t)inv_exp << 23);
}

#if defined(__gfx950__)
__device__ __forceinline__ uint2 nvfp4_8_to_fp8x8_u2(uint32_t w4b, float scale) {
    f32x2_t sc2 = {scale, scale};
    f32x2_t v0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 0) * sc2;
    f32x2_t v1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 1) * sc2;
    f32x2_t v2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 2) * sc2;
    f32x2_t v3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w4b, 1.0f, 3) * sc2;
    uint32_t r0 = 0, r1 = 0;
    r0 = __builtin_amdgcn_cvt_pk_fp8_f32(v0[0], v0[1], r0, false);
    r0 = __builtin_amdgcn_cvt_pk_fp8_f32(v1[0], v1[1], r0, true);
    r1 = __builtin_amdgcn_cvt_pk_fp8_f32(v2[0], v2[1], r1, false);
    r1 = __builtin_amdgcn_cvt_pk_fp8_f32(v3[0], v3[1], r1, true);
    return make_uint2(r0, r1);
}
#endif

__device__ __forceinline__ float e2m1_to_f32_fast(uint32_t n) {
    uint32_t mag = n & 7u;
    uint32_t sign = (n & 8u) << 28;
    uint32_t bits = (mag == 0u) ? 0u
                  : (mag == 1u) ? 0x3F000000u
                  : (((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22));
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint32_t byte_val) {
#if defined(__gfx950__)
    f32x2_t v = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(byte_val, 1.0f, 0);
    return make_float2(v[0], v[1]);
#else
    return make_float2(e2m1_to_f32_fast(byte_val), e2m1_to_f32_fast(byte_val >> 4));
#endif
}

template <int Sel>
__device__ __forceinline__ float2 e2m1x2_from_u32(uint32_t word) {
#if defined(__gfx950__)
    f32x2_t v = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(word, 1.0f, Sel);
    return make_float2(v[0], v[1]);
#else
    uint32_t byte_val = (word >> (Sel * 8)) & 0xFFu;
    return make_float2(e2m1_to_f32_fast(byte_val), e2m1_to_f32_fast(byte_val >> 4));
#endif
}

template <int Sel>
__device__ __forceinline__ f32x2_t e2m1x2_vec_from_u32(uint32_t word) {
#if defined(__gfx950__)
    return __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(word, 1.0f, Sel);
#else
    uint32_t byte_val = (word >> (Sel * 8)) & 0xFFu;
    return f32x2_t{e2m1_to_f32_fast(byte_val), e2m1_to_f32_fast(byte_val >> 4)};
#endif
}

template <int Sel>
__device__ __forceinline__ f32x2_t e2m1x2_scaled_from_u32(uint32_t word, float scale) {
    return e2m1x2_vec_from_u32<Sel>(word) * f32x2_t{scale, scale};
}

__device__ __forceinline__ f32x2_t bf16x2_u32_to_vec2(uint32_t u) {
    return f32x2_t{__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u)};
}

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t u) {
    return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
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

__device__ __forceinline__ uint4 nvfp4_8_to_bf16x8_u4(uint32_t w4b, float bs) {
    float2 f0 = e2m1x2_from_u32<0>(w4b);
    float2 f1 = e2m1x2_from_u32<1>(w4b);
    float2 f2 = e2m1x2_from_u32<2>(w4b);
    float2 f3 = e2m1x2_from_u32<3>(w4b);
    return make_uint4(
        f32x2_to_bf16x2_u32(f0.x * bs, f0.y * bs),
        f32x2_to_bf16x2_u32(f1.x * bs, f1.y * bs),
        f32x2_to_bf16x2_u32(f2.x * bs, f2.y * bs),
        f32x2_to_bf16x2_u32(f3.x * bs, f3.y * bs));
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
#if defined(__gfx950__)
    if ((b & 0x7Fu) == 0x7Fu) return 0.0f;
    return __builtin_amdgcn_cvt_f32_fp8((uint32_t)b, 0);
#else
    uint32_t u = (uint32_t)b;
    uint32_t ab = u & 0x7Fu;
    uint32_t sign = (u & 0x80u) << 24;
    if (ab == 0x7Fu) return 0.0f;
    if (ab < 8u) {
        float sub = (float)ab * 0.001953125f;
        return __uint_as_float(__float_as_uint(sub) | sign);
    }
    uint32_t exp = (ab >> 3) + 120u;
    uint32_t mant = (ab & 7u) << 20;
    return __uint_as_float(sign | (exp << 23) | mant);
#endif
}

__device__ __forceinline__ f32x2_t e4m3x2_to_f32x2(uint32_t pair16) {
#if defined(__gfx950__)
    return __builtin_amdgcn_cvt_pk_f32_fp8(pair16, false);
#else
    return f32x2_t{e4m3_to_f32(pair16 & 0xFFu), e4m3_to_f32((pair16 >> 8) & 0xFFu)};
#endif
}

__device__ __forceinline__ uint8_t f32_to_e4m3(float x) {
    uint32_t bits = __float_as_uint(x);
    uint8_t sign = (uint8_t)((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (ax >= 448.0f) return (uint8_t)(sign | 0x7Eu);
    if (ax < 0.0009765625f) return sign;
    if (ax < 0.015625f) {
        int m = (int)lrintf(ax * 512.0f);
        if (m < 0) m = 0;
        if (m > 8) m = 8;
        return (uint8_t)(sign | (uint8_t)m);
    }
    uint32_t ab = bits & 0x7FFFFFFFu;
    int exp = (int)((ab >> 23) & 0xFFu) - 127 + 7;
    uint32_t frac = ab & 0x7FFFFFu;
    uint32_t round_bit = 1u << 19;
    uint32_t sticky = frac & ((1u << 19) - 1u);
    uint32_t mant = frac >> 20;
    if ((frac & round_bit) && (sticky || (mant & 1u))) {
        ++mant;
        if (mant == 8u) {
            mant = 0u;
            ++exp;
        }
    }
    if (exp >= 15 && mant >= 7u) return (uint8_t)(sign | 0x7Eu);
    if (exp <= 0) return sign;
    return (uint8_t)(sign | ((uint8_t)exp << 3) | (uint8_t)mant);
}

__device__ __forceinline__ uint8_t ink_f32_to_fp8_e4m3(float x) {
    x = fminf(fmaxf(x, -448.0f), 448.0f);
#if defined(__gfx950__)
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(x, 0.0f, 0, false);
    return (uint8_t)(pk & 0xFFu);
#else
    return f32_to_e4m3(x);
#endif
}

__device__ __forceinline__ uint32_t ink_f32x4_to_fp8x4_u32(float a, float b, float c, float d) {
    a = fminf(fmaxf(a, -448.0f), 448.0f);
    b = fminf(fmaxf(b, -448.0f), 448.0f);
    c = fminf(fmaxf(c, -448.0f), 448.0f);
    d = fminf(fmaxf(d, -448.0f), 448.0f);
#if defined(__gfx950__)
    uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    return __builtin_amdgcn_cvt_pk_fp8_f32(c, d, pk, true);
#else
    return (uint32_t)f32_to_e4m3(a) | ((uint32_t)f32_to_e4m3(b) << 8)
         | ((uint32_t)f32_to_e4m3(c) << 16) | ((uint32_t)f32_to_e4m3(d) << 24);
#endif
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    if (e == 0) return 5.877471754111438e-39f;
    if (e == 255) return NAN;
    uint32_t bits = uint32_t(e) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int64_t paged_kv_pos(const int32_t* __restrict__ block_table, int pos) {
    return block_table ? ((int64_t)block_table[pos >> 6] * 64 + (pos & 63)) : (int64_t)pos;
}

__device__ __forceinline__ int64_t fp8_kv_sc_idx(
    bool kv_head_major, bool is_local, int slot_id, int kv_h, int n_kv_heads, int cache_cap,
    int pos, const int32_t* __restrict__ bt)
{
    if (!kv_head_major) {
        int64_t kv_pos = is_local
            ? ((int64_t)slot_id * cache_cap + (pos % cache_cap))
            : (bt ? paged_kv_pos(bt, pos) : ((int64_t)slot_id * cache_cap + pos));
        return kv_pos * n_kv_heads + kv_h;
    }
    if (is_local) {
        return ((int64_t)slot_id * n_kv_heads + kv_h) * cache_cap + (pos % cache_cap);
    }
    if (bt) {
        return ((int64_t)bt[pos >> 6] * n_kv_heads + kv_h) * 64 + (pos & 63);
    }
    return ((int64_t)slot_id * n_kv_heads + kv_h) * cache_cap + pos;
}

__global__ void embed_norm_kernel(
    const int32_t* __restrict__ token_ids,
    const __hip_bfloat16* __restrict__ embed_w,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = token_ids[t];
    const __hip_bfloat16* src = embed_w + (int64_t)tok * D;
    __hip_bfloat16* dst = out + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]) * rstd * __bfloat162float(norm_w[d]);
        dst[d] = __float2bfloat16(v);
    }
}

void launch_embed_norm(
    const int32_t* token_ids, const __hip_bfloat16* embed_w,
    const __hip_bfloat16* norm_w, __hip_bfloat16* out,
    int T, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(embed_norm_kernel, dim3(T), dim3(256), 0, stream,
                       token_ids, embed_w, norm_w, out, T, D, eps);
}

__global__ void rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps,
    uint8_t* __restrict__ out_fp8 = nullptr)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const __hip_bfloat16* src = x + (int64_t)t * D;
    __hip_bfloat16* dst = out + (int64_t)t * D;
    uint8_t* dst8 = out_fp8 ? (out_fp8 + (int64_t)t * D) : nullptr;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = __bfloat162float(src[d]) * rstd * __bfloat162float(w[d]);
        dst[d] = __float2bfloat16(v);
        if (dst8) dst8[d] = ink_f32_to_fp8_e4m3(v);
    }
}

void launch_rmsnorm(
    const __hip_bfloat16* x, const __hip_bfloat16* w, __hip_bfloat16* out,
    int T, int D, float eps, hipStream_t stream, uint8_t* out_fp8)
{
    hipLaunchKernelGGL(rmsnorm_kernel, dim3(T), dim3(256), 0, stream, x, w, out, T, D, eps, out_fp8);
}

__global__ void add_bf16_kernel(
    const __hip_bfloat16* __restrict__ a,
    const __hip_bfloat16* __restrict__ b,
    __hip_bfloat16* __restrict__ out,
    int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2bfloat16(__bfloat162float(a[i]) + __bfloat162float(b[i]));
    }
}

void launch_add_bf16(
    const __hip_bfloat16* a, const __hip_bfloat16* b, __hip_bfloat16* out,
    int N, hipStream_t stream)
{
    hipLaunchKernelGGL(add_bf16_kernel, dim3((N + 255) / 256), dim3(256), 0, stream, a, b, out, N);
}

__global__ void split_qrgs_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    __hip_bfloat16* __restrict__ gate,
    __hip_bfloat16* __restrict__ sinks,
    int T, int q_dim, int r_dim, int n_heads, int row_stride)
{
    int total = 2 * q_dim + r_dim + n_heads;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= total) return;
    __hip_bfloat16 v = qrgs[(int64_t)t * row_stride + col];
    if (col < q_dim) {
        Q[(int64_t)t * q_dim + col] = v;
    } else if (col < q_dim + r_dim) {
        R[(int64_t)t * r_dim + (col - q_dim)] = v;
    } else if (col < 2 * q_dim + r_dim) {
        gate[(int64_t)t * q_dim + (col - q_dim - r_dim)] = v;
    } else {
        sinks[(int64_t)t * n_heads + (col - 2 * q_dim - r_dim)] = v;
    }
}

void launch_split_qrgs(
    const __hip_bfloat16* qrgs,
    __hip_bfloat16* Q, __hip_bfloat16* R, __hip_bfloat16* gate, __hip_bfloat16* sinks,
    int T, int q_dim, int r_dim, int n_heads, hipStream_t stream, int row_stride)
{
    int total = 2 * q_dim + r_dim + n_heads;
    int stride = (row_stride > 0) ? row_stride : total;
    hipLaunchKernelGGL(split_qrgs_kernel, dim3((total + 255) / 256, T), dim3(256), 0, stream,
                       qrgs, Q, R, gate, sinks, T, q_dim, r_dim, n_heads, stride);
}

__global__ void split_kv_kernel(
    const __hip_bfloat16* __restrict__ kv,
    __hip_bfloat16* __restrict__ K,
    __hip_bfloat16* __restrict__ V,
    int T, int kv_dim)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= 2 * kv_dim) return;
    __hip_bfloat16 v = kv[(int64_t)t * (2 * kv_dim) + col];
    if (col < kv_dim) K[(int64_t)t * kv_dim + col] = v;
    else V[(int64_t)t * kv_dim + (col - kv_dim)] = v;
}

void launch_split_kv(
    const __hip_bfloat16* kv, __hip_bfloat16* K, __hip_bfloat16* V,
    int T, int kv_dim, hipStream_t stream)
{
    hipLaunchKernelGGL(split_kv_kernel, dim3((2 * kv_dim + 255) / 256, T), dim3(256), 0, stream,
                       kv, K, V, T, kv_dim);
}

__global__ void attn_res_kernel(
    const __hip_bfloat16* __restrict__ stack,
    int num_stack,
    int stack_stride,
    const __hip_bfloat16* __restrict__ last,
    const __hip_bfloat16* __restrict__ addend,
    const float* __restrict__ queries,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int T, int D, float eps)
{
    int q_idx = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    const float* q_ptr = queries + (int64_t)q_idx * D;
    int64_t row_off = (int64_t)t * D;
    int N = num_stack + 1;

    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = blockDim.x / warpSize;

    __shared__ float s_red[8][32];
    __shared__ float s_weights[16];

    bool vec4 = ((D & 3) == 0);
    int D4 = D >> 2;

    if (vec4 && N <= 16) {
        const float4* q4 = reinterpret_cast<const float4*>(q_ptr);
        const uint2* add4 = addend ? reinterpret_cast<const uint2*>(addend + row_off) : nullptr;
        for (int n = 0; n < N; ++n) {
            const uint2* src4 = reinterpret_cast<const uint2*>(
                (n < num_stack) ? (stack + (int64_t)n * stack_stride + row_off) : (last + row_off));
            bool do_add = (n == num_stack && add4 != nullptr);
            float ss = 0.0f;
            float dt = 0.0f;
            for (int i = threadIdx.x; i < D4; i += blockDim.x) {
                float4 qv = q4[i];
                uint2 sv = src4[i];
                float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                if (do_add) {
                    uint2 av = add4[i];
                    float2 a01 = bf16x2_u32_to_f32x2(av.x);
                    float2 a23 = bf16x2_u32_to_f32x2(av.y);
                    v01.x += a01.x; v01.y += a01.y;
                    v23.x += a23.x; v23.y += a23.y;
                }
                ss = fmaf(v01.x, v01.x, fmaf(v01.y, v01.y, fmaf(v23.x, v23.x, fmaf(v23.y, v23.y, ss))));
                dt = fmaf(qv.x, v01.x, fmaf(qv.y, v01.y, fmaf(qv.z, v23.x, fmaf(qv.w, v23.y, dt))));
            }
            float ss_w = warp_reduce_sum(ss);
            float dt_w = warp_reduce_sum(dt);
            if (lane == 0) {
                s_red[wid][n] = ss_w;
                s_red[wid][16 + n] = dt_w;
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float logits[16];
            float inv_rms[16];
            float max_l = -3.402823466e38f;
            for (int n = 0; n < N; ++n) {
                float ss = 0.0f;
                float dt = 0.0f;
                for (int w = 0; w < nwarps; ++w) {
                    ss += s_red[w][n];
                    dt += s_red[w][16 + n];
                }
                float rstd = rsqrtf(ss / (float)D + 1e-6f);
                inv_rms[n] = rstd;
                float l = dt * rstd;
                logits[n] = l;
                if (l > max_l) max_l = l;
            }
            float sum_e = 0.0f;
            for (int n = 0; n < N; ++n) {
                float e = expf(logits[n] - max_l);
                s_weights[n] = e;
                sum_e += e;
            }
            float inv_sum = 1.0f / sum_e;
            for (int n = 0; n < N; ++n) s_weights[n] = s_weights[n] * inv_sum * inv_rms[n];
        }
        __syncthreads();
    } else {
        __shared__ float s_logits[16];
        __shared__ float s_inv_rms[16];
        for (int n = 0; n < N; ++n) {
            const __hip_bfloat16* src = (n < num_stack)
                ? (stack + (int64_t)n * stack_stride + row_off)
                : (last + row_off);
            const __hip_bfloat16* add = (n == num_stack && addend) ? (addend + row_off) : nullptr;
            float sum_sq = 0.0f;
            float dot = 0.0f;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float v = __bfloat162float(src[d]);
                if (add) v += __bfloat162float(add[d]);
                sum_sq = fmaf(v, v, sum_sq);
                dot = fmaf(q_ptr[d], v, dot);
            }
            sum_sq = block_reduce_sum(sum_sq);
            dot = block_reduce_sum(dot);
            if (threadIdx.x == 0) {
                float rstd = rsqrtf(sum_sq / (float)D + 1e-6f);
                s_inv_rms[n] = rstd;
                s_logits[n] = dot * rstd;
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            float max_l = s_logits[0];
            for (int n = 1; n < N; ++n) max_l = fmaxf(max_l, s_logits[n]);
            float sum_e = 0.0f;
            for (int n = 0; n < N; ++n) {
                float e = expf(s_logits[n] - max_l);
                s_weights[n] = e;
                sum_e += e;
            }
            float inv_sum = 1.0f / sum_e;
            for (int n = 0; n < N; ++n) s_weights[n] = s_weights[n] * inv_sum * s_inv_rms[n];
        }
        __syncthreads();
    }

    if (norm_w && out_bf16 && vec4 && D4 <= 256 * 4) {
        float4 acc_reg[4];
        int n_iter = 0;
        float out_ss = 0.0f;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int n = 0; n < N; ++n) {
                const uint2* src4 = reinterpret_cast<const uint2*>(
                    (n < num_stack) ? (stack + (int64_t)n * stack_stride + row_off) : (last + row_off));
                uint2 sv = src4[i];
                float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                if (n == num_stack && addend) {
                    uint2 av = reinterpret_cast<const uint2*>(addend + row_off)[i];
                    float2 a01 = bf16x2_u32_to_f32x2(av.x);
                    float2 a23 = bf16x2_u32_to_f32x2(av.y);
                    v01.x += a01.x; v01.y += a01.y;
                    v23.x += a23.x; v23.y += a23.y;
                }
                float wn = s_weights[n];
                acc.x = fmaf(wn, v01.x, acc.x);
                acc.y = fmaf(wn, v01.y, acc.y);
                acc.z = fmaf(wn, v23.x, acc.z);
                acc.w = fmaf(wn, v23.y, acc.w);
            }
            acc_reg[n_iter++] = acc;
            out_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_ss))));
        }
        out_ss = block_reduce_sum(out_ss);
        float rstd = rsqrtf(out_ss / (float)D + eps);
        const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w + (int64_t)q_idx * D);
        uint2* dst4 = reinterpret_cast<uint2*>(out_bf16 + ((int64_t)q_idx * T + t) * D);
        int k = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 acc = acc_reg[k++];
            uint2 nv = nw4[i];
            float2 n01 = bf16x2_u32_to_f32x2(nv.x);
            float2 n23 = bf16x2_u32_to_f32x2(nv.y);
            uint2 ov;
            ov.x = f32x2_to_bf16x2_u32(acc.x * rstd * n01.x, acc.y * rstd * n01.y);
            ov.y = f32x2_to_bf16x2_u32(acc.z * rstd * n23.x, acc.w * rstd * n23.y);
            dst4[i] = ov;
        }
    } else if (norm_w && out_bf16) {
        float out_ss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            out_ss = fmaf(acc, acc, out_ss);
        }
        out_ss = block_reduce_sum(out_ss);
        float rstd = rsqrtf(out_ss / (float)D + eps);
        const __hip_bfloat16* nw = norm_w + (int64_t)q_idx * D;
        __hip_bfloat16* dst = out_bf16 + ((int64_t)q_idx * T + t) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            dst[d] = __float2bfloat16(acc * rstd * __bfloat162float(nw[d]));
        }
    } else if (out_fp32) {
        if (vec4) {
            float4* dst4 = reinterpret_cast<float4*>(out_fp32 + ((int64_t)q_idx * T + t) * D);
            for (int i = threadIdx.x; i < D4; i += blockDim.x) {
                float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int n = 0; n < N; ++n) {
                    const uint2* src4 = reinterpret_cast<const uint2*>(
                        (n < num_stack) ? (stack + (int64_t)n * stack_stride + row_off) : (last + row_off));
                    uint2 sv = src4[i];
                    float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                    float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                    if (n == num_stack && addend) {
                        uint2 av = reinterpret_cast<const uint2*>(addend + row_off)[i];
                        float2 a01 = bf16x2_u32_to_f32x2(av.x);
                        float2 a23 = bf16x2_u32_to_f32x2(av.y);
                        v01.x += a01.x; v01.y += a01.y;
                        v23.x += a23.x; v23.y += a23.y;
                    }
                    float wn = s_weights[n];
                    acc.x = fmaf(wn, v01.x, acc.x);
                    acc.y = fmaf(wn, v01.y, acc.y);
                    acc.z = fmaf(wn, v23.x, acc.z);
                    acc.w = fmaf(wn, v23.y, acc.w);
                }
                dst4[i] = acc;
            }
        } else {
            float* dst = out_fp32 + ((int64_t)q_idx * T + t) * D;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                float acc = 0.0f;
                for (int n = 0; n < N; ++n) {
                    const __hip_bfloat16* src = (n < num_stack)
                        ? (stack + (int64_t)n * stack_stride + row_off)
                        : (last + row_off);
                    float v = __bfloat162float(src[d]);
                    if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                    acc = fmaf(s_weights[n], v, acc);
                }
                dst[d] = acc;
            }
        }
    } else if (out_bf16) {
        __hip_bfloat16* dst = out_bf16 + ((int64_t)q_idx * T + t) * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float acc = 0.0f;
            for (int n = 0; n < N; ++n) {
                const __hip_bfloat16* src = (n < num_stack)
                    ? (stack + (int64_t)n * stack_stride + row_off)
                    : (last + row_off);
                float v = __bfloat162float(src[d]);
                if (n == num_stack && addend) v += __bfloat162float(addend[row_off + d]);
                acc = fmaf(s_weights[n], v, acc);
            }
            dst[d] = __float2bfloat16(acc);
        }
    }
}

template <bool USE_LDS>
__global__ void attn_res_parN_wave64_kernel(
    const __hip_bfloat16* __restrict__ stack,
    int num_stack,
    int stack_stride,
    const __hip_bfloat16* __restrict__ last,
    const __hip_bfloat16* __restrict__ addend,
    const float* __restrict__ queries,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int T, int D, float eps,
    const float* __restrict__ pair_msg = nullptr,
    __hip_bfloat16* __restrict__ pair_out = nullptr,
    uint8_t* __restrict__ out_fp8 = nullptr)
{
    int q_idx = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    int N = num_stack + 1;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int D4 = D >> 2;
    int64_t row_off = (int64_t)t * D;

    __shared__ float s_logits[16];
    __shared__ float s_inv_rms[16];
    __shared__ float s_weights[16];
    __shared__ float s_red[16];
    __shared__ uint2 s_src[USE_LDS ? 8 : 1][USE_LDS ? 768 : 1];

    const bool use_lds = USE_LDS && (D4 <= 768 && (N + (addend ? 1 : 0)) <= 8);
    const float4* q4 = reinterpret_cast<const float4*>(queries + (int64_t)q_idx * D);
    const uint2* add4 = addend ? reinterpret_cast<const uint2*>(addend + row_off) : nullptr;

    if (wid < N) {
        const uint2* src4 = reinterpret_cast<const uint2*>(
            (wid < num_stack) ? (stack + (int64_t)wid * stack_stride + row_off) : (last + row_off));
        bool do_add = (wid == num_stack && add4 != nullptr);
        float ss = 0.0f;
        float dt = 0.0f;
        for (int i = lane; i < D4; i += 64) {
            float4 qv = q4[i];
            uint2 sv = src4[i];
            if (use_lds) s_src[wid][i] = sv;
            float2 v01 = bf16x2_u32_to_f32x2(sv.x);
            float2 v23 = bf16x2_u32_to_f32x2(sv.y);
            if (do_add) {
                uint2 av = add4[i];
                if (use_lds) s_src[N][i] = av;
                float2 a01 = bf16x2_u32_to_f32x2(av.x);
                float2 a23 = bf16x2_u32_to_f32x2(av.y);
                v01.x += a01.x; v01.y += a01.y;
                v23.x += a23.x; v23.y += a23.y;
            }
            ss = fmaf(v01.x, v01.x, fmaf(v01.y, v01.y, fmaf(v23.x, v23.x, fmaf(v23.y, v23.y, ss))));
            dt = fmaf(qv.x, v01.x, fmaf(qv.y, v01.y, fmaf(qv.z, v23.x, fmaf(qv.w, v23.y, dt))));
        }
        ss = warp_reduce_sum(ss);
        dt = warp_reduce_sum(dt);
        if (lane == 0) {
            float rstd = rsqrtf(ss / (float)D + 1e-6f);
            s_inv_rms[wid] = rstd;
            s_logits[wid] = dt * rstd;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float l = (lane < N) ? s_logits[lane] : -3.402823466e38f;
        float max_l = __shfl(warp_reduce_max(l), 0);
        float e = (lane < N) ? expf(l - max_l) : 0.0f;
        float sum_e = __shfl(warp_reduce_sum(e), 0);
        if (lane < N) s_weights[lane] = (e / sum_e) * s_inv_rms[lane];
    }
    __syncthreads();

    auto mix_at = [&](int i) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (use_lds) {
            for (int n = 0; n < N; ++n) {
                uint2 sv = s_src[n][i];
                float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                if (n == num_stack && add4) {
                    uint2 av = s_src[N][i];
                    float2 a01 = bf16x2_u32_to_f32x2(av.x);
                    float2 a23 = bf16x2_u32_to_f32x2(av.y);
                    v01.x += a01.x; v01.y += a01.y;
                    v23.x += a23.x; v23.y += a23.y;
                }
                float wn = s_weights[n];
                acc.x = fmaf(wn, v01.x, acc.x);
                acc.y = fmaf(wn, v01.y, acc.y);
                acc.z = fmaf(wn, v23.x, acc.z);
                acc.w = fmaf(wn, v23.y, acc.w);
            }
        } else {
            for (int n = 0; n < N; ++n) {
                const uint2* src4 = reinterpret_cast<const uint2*>(
                    (n < num_stack) ? (stack + (int64_t)n * stack_stride + row_off) : (last + row_off));
                uint2 sv = src4[i];
                float2 v01 = bf16x2_u32_to_f32x2(sv.x);
                float2 v23 = bf16x2_u32_to_f32x2(sv.y);
                if (n == num_stack && add4) {
                    uint2 av = add4[i];
                    float2 a01 = bf16x2_u32_to_f32x2(av.x);
                    float2 a23 = bf16x2_u32_to_f32x2(av.y);
                    v01.x += a01.x; v01.y += a01.y;
                    v23.x += a23.x; v23.y += a23.y;
                }
                float wn = s_weights[n];
                acc.x = fmaf(wn, v01.x, acc.x);
                acc.y = fmaf(wn, v01.y, acc.y);
                acc.z = fmaf(wn, v23.x, acc.z);
                acc.w = fmaf(wn, v23.y, acc.w);
            }
        }
        return acc;
    };

    if (norm_w && out_bf16 && D4 <= nthreads * 8) {
        float4 acc_reg[8];
        int n_iter = 0;
        float out_ss = 0.0f;
        for (int i = tid; i < D4; i += nthreads) {
            float4 acc = mix_at(i);
            acc_reg[n_iter++] = acc;
            out_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, out_ss))));
        }
        out_ss = warp_reduce_sum(out_ss);
        if (lane == 0) s_red[wid] = out_ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < N; ++w) tot += s_red[w];
        float rstd = rsqrtf(tot / (float)D + eps);
        const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w + (int64_t)q_idx * D);
        uint2* dst4 = reinterpret_cast<uint2*>(out_bf16 + ((int64_t)q_idx * T + t) * D);
        int k = 0;
        for (int i = tid; i < D4; i += nthreads) {
            float4 acc = acc_reg[k++];
            uint2 nv = nw4[i];
            float2 n01 = bf16x2_u32_to_f32x2(nv.x);
            float2 n23 = bf16x2_u32_to_f32x2(nv.y);
            dst4[i] = make_uint2(
                f32x2_to_bf16x2_u32(acc.x * rstd * n01.x, acc.y * rstd * n01.y),
                f32x2_to_bf16x2_u32(acc.z * rstd * n23.x, acc.w * rstd * n23.y));
        }
    } else if (out_fp32) {
        float4* dst4 = reinterpret_cast<float4*>(out_fp32 + ((int64_t)q_idx * T + t) * D);
        if (pair_msg && pair_out && D4 <= nthreads * 8) {
            const float4* m4 = reinterpret_cast<const float4*>(pair_msg + ((int64_t)q_idx * T + t) * D);
            float4 d_reg[8], m_reg[8];
            int n_iter = 0;
            float d_ss = 0.0f, m_ss = 0.0f;
            for (int i = tid; i < D4; i += nthreads) {
                float4 acc = mix_at(i);
                dst4[i] = acc;
                float4 mv = m4[i];
                d_reg[n_iter] = acc;
                m_reg[n_iter] = mv;
                ++n_iter;
                d_ss = fmaf(acc.x, acc.x, fmaf(acc.y, acc.y, fmaf(acc.z, acc.z, fmaf(acc.w, acc.w, d_ss))));
                m_ss = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, m_ss))));
            }
            d_ss = warp_reduce_sum(d_ss);
            m_ss = warp_reduce_sum(m_ss);
            if (lane == 0) {
                s_red[wid] = d_ss;
                s_logits[wid] = m_ss;
            }
            __syncthreads();
            float tot_d = 0.0f, tot_m = 0.0f;
            for (int w = 0; w < N; ++w) {
                tot_d += s_red[w];
                tot_m += s_logits[w];
            }
            float d_rstd = rsqrtf(tot_d / (float)D + 1e-6f);
            float m_rstd = rsqrtf(tot_m / (float)D + 1e-6f);
            __hip_bfloat16* po = pair_out + ((int64_t)q_idx * T + t) * (2 * D);
            uint2* op0 = reinterpret_cast<uint2*>(po);
            uint2* op1 = reinterpret_cast<uint2*>(po + D);
            int k = 0;
            for (int i = tid; i < D4; i += nthreads) {
                float4 dv = d_reg[k];
                float4 mv = m_reg[k++];
                op0[i] = make_uint2(f32x2_to_bf16x2_u32(dv.x * d_rstd, dv.y * d_rstd),
                                    f32x2_to_bf16x2_u32(dv.z * d_rstd, dv.w * d_rstd));
                op1[i] = make_uint2(f32x2_to_bf16x2_u32(mv.x * m_rstd, mv.y * m_rstd),
                                    f32x2_to_bf16x2_u32(mv.z * m_rstd, mv.w * m_rstd));
            }
        } else {
            for (int i = tid; i < D4; i += nthreads) {
                dst4[i] = mix_at(i);
            }
        }
    } else if (out_bf16) {
        uint2* dst4 = reinterpret_cast<uint2*>(out_bf16 + ((int64_t)q_idx * T + t) * D);
        for (int i = tid; i < D4; i += nthreads) {
            float4 acc = mix_at(i);
            dst4[i] = make_uint2(f32x2_to_bf16x2_u32(acc.x, acc.y), f32x2_to_bf16x2_u32(acc.z, acc.w));
        }
    }
}

template <int N_FIXED>
__global__ void attn_res_reg_d2304_wave64_kernel(
    const __hip_bfloat16* __restrict__ stack,
    int num_stack,
    int stack_stride,
    const __hip_bfloat16* __restrict__ last,
    const __hip_bfloat16* __restrict__ addend,
    const float* __restrict__ queries,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out_bf16,
    float* __restrict__ out_fp32,
    int T, int D, float eps,
    const float* __restrict__ pair_msg = nullptr,
    __hip_bfloat16* __restrict__ pair_out = nullptr,
    uint8_t* __restrict__ out_fp8 = nullptr)
{
    int q_idx = blockIdx.x;
    int t = blockIdx.y;
    if (t >= T) return;

    constexpr int N = N_FIXED;
    (void)num_stack;
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int D8 = D >> 3;
    int64_t row_off = (int64_t)t * D;

    __shared__ float s_ss[5][N];
    __shared__ float s_dt[5][N];
    __shared__ float s_weights[N];
    __shared__ float s_red[8];
    __shared__ float s_red2[8];

    float4 q0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 q1 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tid < D8) {
        const float4* q4 = reinterpret_cast<const float4*>(queries + (int64_t)q_idx * D);
        q0 = q4[tid * 2 + 0];
        q1 = q4[tid * 2 + 1];
    }

    uint4 sv_reg[N];
    uint4 av_reg = make_uint4(0u, 0u, 0u, 0u);
    if (tid < D8 && addend) {
        av_reg = reinterpret_cast<const uint4*>(addend + row_off)[tid];
    }

    #pragma unroll
    for (int n = 0; n < N; ++n) {
        float ss = 0.0f;
        float dt = 0.0f;
        if (tid < D8) {
            const uint4* src8 = reinterpret_cast<const uint4*>(
                (n < N - 1) ? (stack + (int64_t)n * stack_stride + row_off) : (last + row_off));
            uint4 sv = src8[tid];
            sv_reg[n] = sv;
            float2 v01 = bf16x2_u32_to_f32x2(sv.x);
            float2 v23 = bf16x2_u32_to_f32x2(sv.y);
            float2 v45 = bf16x2_u32_to_f32x2(sv.z);
            float2 v67 = bf16x2_u32_to_f32x2(sv.w);
            if (n == N - 1 && addend) {
                float2 a01 = bf16x2_u32_to_f32x2(av_reg.x);
                float2 a23 = bf16x2_u32_to_f32x2(av_reg.y);
                float2 a45 = bf16x2_u32_to_f32x2(av_reg.z);
                float2 a67 = bf16x2_u32_to_f32x2(av_reg.w);
                v01.x += a01.x; v01.y += a01.y;
                v23.x += a23.x; v23.y += a23.y;
                v45.x += a45.x; v45.y += a45.y;
                v67.x += a67.x; v67.y += a67.y;
            }
            ss = fmaf(v01.x, v01.x, fmaf(v01.y, v01.y, fmaf(v23.x, v23.x, fmaf(v23.y, v23.y,
                 fmaf(v45.x, v45.x, fmaf(v45.y, v45.y, fmaf(v67.x, v67.x, v67.y * v67.y)))))));
            dt = fmaf(q0.x, v01.x, fmaf(q0.y, v01.y, fmaf(q0.z, v23.x, fmaf(q0.w, v23.y,
                 fmaf(q1.x, v45.x, fmaf(q1.y, v45.y, fmaf(q1.z, v67.x, q1.w * v67.y)))))));
        }
        ss = warp_reduce_sum(ss);
        dt = warp_reduce_sum(dt);
        if (lane == 0) {
            s_ss[wid][n] = ss;
            s_dt[wid][n] = dt;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float l = -3.402823466e38f;
        float rstd = 0.0f;
        if (lane < N) {
            float ss = s_ss[0][lane] + s_ss[1][lane] + s_ss[2][lane] + s_ss[3][lane] + s_ss[4][lane];
            float dt = s_dt[0][lane] + s_dt[1][lane] + s_dt[2][lane] + s_dt[3][lane] + s_dt[4][lane];
            rstd = rsqrtf(ss / (float)D + 1e-6f);
            l = dt * rstd;
        }
        float max_l = l;
        max_l = fmaxf(max_l, __shfl_xor(max_l, 4));
        max_l = fmaxf(max_l, __shfl_xor(max_l, 2));
        max_l = fmaxf(max_l, __shfl_xor(max_l, 1));
        float e = (lane < N) ? expf(l - max_l) : 0.0f;
        float sum_e = e;
        sum_e += __shfl_xor(sum_e, 4);
        sum_e += __shfl_xor(sum_e, 2);
        sum_e += __shfl_xor(sum_e, 1);
        if (lane < N) s_weights[lane] = (e / sum_e) * rstd;
    }
    __syncthreads();

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (tid < D8) {
        #pragma unroll
        for (int n = 0; n < N; ++n) {
            uint4 sv = sv_reg[n];
            float2 v01 = bf16x2_u32_to_f32x2(sv.x);
            float2 v23 = bf16x2_u32_to_f32x2(sv.y);
            float2 v45 = bf16x2_u32_to_f32x2(sv.z);
            float2 v67 = bf16x2_u32_to_f32x2(sv.w);
            if (n == N - 1 && addend) {
                float2 a01 = bf16x2_u32_to_f32x2(av_reg.x);
                float2 a23 = bf16x2_u32_to_f32x2(av_reg.y);
                float2 a45 = bf16x2_u32_to_f32x2(av_reg.z);
                float2 a67 = bf16x2_u32_to_f32x2(av_reg.w);
                v01.x += a01.x; v01.y += a01.y;
                v23.x += a23.x; v23.y += a23.y;
                v45.x += a45.x; v45.y += a45.y;
                v67.x += a67.x; v67.y += a67.y;
            }
            float wn = s_weights[n];
            acc[0] = fmaf(wn, v01.x, acc[0]); acc[1] = fmaf(wn, v01.y, acc[1]);
            acc[2] = fmaf(wn, v23.x, acc[2]); acc[3] = fmaf(wn, v23.y, acc[3]);
            acc[4] = fmaf(wn, v45.x, acc[4]); acc[5] = fmaf(wn, v45.y, acc[5]);
            acc[6] = fmaf(wn, v67.x, acc[6]); acc[7] = fmaf(wn, v67.y, acc[7]);
        }
    }

    if (norm_w && out_bf16) {
        float out_ss = 0.0f;
        if (tid < D8) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) out_ss = fmaf(acc[i], acc[i], out_ss);
        }
        out_ss = warp_reduce_sum(out_ss);
        if (lane == 0) s_red[wid] = out_ss;
        __syncthreads();
        float tot = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4];
        float rstd = rsqrtf(tot / (float)D + eps);
        if (tid < D8) {
            uint4 nv = reinterpret_cast<const uint4*>(norm_w + (int64_t)q_idx * D)[tid];
            float2 n01 = bf16x2_u32_to_f32x2(nv.x);
            float2 n23 = bf16x2_u32_to_f32x2(nv.y);
            float2 n45 = bf16x2_u32_to_f32x2(nv.z);
            float2 n67 = bf16x2_u32_to_f32x2(nv.w);
            float o0 = acc[0] * rstd * n01.x, o1 = acc[1] * rstd * n01.y;
            float o2 = acc[2] * rstd * n23.x, o3 = acc[3] * rstd * n23.y;
            float o4 = acc[4] * rstd * n45.x, o5 = acc[5] * rstd * n45.y;
            float o6 = acc[6] * rstd * n67.x, o7 = acc[7] * rstd * n67.y;
            int64_t q_row_off = ((int64_t)q_idx * T + t) * D;
            reinterpret_cast<uint4*>(out_bf16 + q_row_off)[tid] = make_uint4(
                f32x2_to_bf16x2_u32(o0, o1),
                f32x2_to_bf16x2_u32(o2, o3),
                f32x2_to_bf16x2_u32(o4, o5),
                f32x2_to_bf16x2_u32(o6, o7));
            if (out_fp8) {
                reinterpret_cast<uint2*>(out_fp8 + q_row_off)[tid] = make_uint2(
                    ink_f32x4_to_fp8x4_u32(o0, o1, o2, o3),
                    ink_f32x4_to_fp8x4_u32(o4, o5, o6, o7));
            }
        }
    } else if (out_fp32) {
        if (tid < D8) {
            float4* dst4 = reinterpret_cast<float4*>(out_fp32 + ((int64_t)q_idx * T + t) * D);
            dst4[tid * 2 + 0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
            dst4[tid * 2 + 1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
        }
        if (pair_msg && pair_out) {
            float d_ss = 0.0f, m_ss = 0.0f;
            float4 mv0 = make_float4(0.f, 0.f, 0.f, 0.f);
            float4 mv1 = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tid < D8) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) d_ss = fmaf(acc[i], acc[i], d_ss);
                const float4* m4 = reinterpret_cast<const float4*>(pair_msg + ((int64_t)q_idx * T + t) * D);
                mv0 = m4[tid * 2 + 0];
                mv1 = m4[tid * 2 + 1];
                m_ss = fmaf(mv0.x, mv0.x, fmaf(mv0.y, mv0.y, fmaf(mv0.z, mv0.z, fmaf(mv0.w, mv0.w,
                       fmaf(mv1.x, mv1.x, fmaf(mv1.y, mv1.y, fmaf(mv1.z, mv1.z, mv1.w * mv1.w)))))));
            }
            d_ss = warp_reduce_sum(d_ss);
            m_ss = warp_reduce_sum(m_ss);
            if (lane == 0) {
                s_red[wid] = d_ss;
                s_red2[wid] = m_ss;
            }
            __syncthreads();
            float tot_d = s_red[0] + s_red[1] + s_red[2] + s_red[3] + s_red[4];
            float tot_m = s_red2[0] + s_red2[1] + s_red2[2] + s_red2[3] + s_red2[4];
            float d_rstd = rsqrtf(tot_d / (float)D + 1e-6f);
            float m_rstd = rsqrtf(tot_m / (float)D + 1e-6f);
            if (tid < D8) {
                __hip_bfloat16* po = pair_out + ((int64_t)q_idx * T + t) * (2 * D);
                reinterpret_cast<uint4*>(po)[tid] = make_uint4(
                    f32x2_to_bf16x2_u32(acc[0] * d_rstd, acc[1] * d_rstd),
                    f32x2_to_bf16x2_u32(acc[2] * d_rstd, acc[3] * d_rstd),
                    f32x2_to_bf16x2_u32(acc[4] * d_rstd, acc[5] * d_rstd),
                    f32x2_to_bf16x2_u32(acc[6] * d_rstd, acc[7] * d_rstd));
                reinterpret_cast<uint4*>(po + D)[tid] = make_uint4(
                    f32x2_to_bf16x2_u32(mv0.x * m_rstd, mv0.y * m_rstd),
                    f32x2_to_bf16x2_u32(mv0.z * m_rstd, mv0.w * m_rstd),
                    f32x2_to_bf16x2_u32(mv1.x * m_rstd, mv1.y * m_rstd),
                    f32x2_to_bf16x2_u32(mv1.z * m_rstd, mv1.w * m_rstd));
            }
        }
    } else if (out_bf16 && tid < D8) {
        reinterpret_cast<uint4*>(out_bf16 + ((int64_t)q_idx * T + t) * D)[tid] = make_uint4(
            f32x2_to_bf16x2_u32(acc[0], acc[1]),
            f32x2_to_bf16x2_u32(acc[2], acc[3]),
            f32x2_to_bf16x2_u32(acc[4], acc[5]),
            f32x2_to_bf16x2_u32(acc[6], acc[7]));
    }
}

void launch_attn_res(
    const __hip_bfloat16* stack, int num_stack, int stack_stride,
    const __hip_bfloat16* last, const __hip_bfloat16* addend,
    const float* queries, int num_q, const __hip_bfloat16* norm_w,
    __hip_bfloat16* out_bf16, float* out_fp32,
    int T, int D, float eps, hipStream_t stream,
    const float* pair_msg, __hip_bfloat16* pair_out, uint8_t* out_fp8)
{
    int N = num_stack + 1;
    if (has_wave64() && (D & 7) == 0 && (D >> 3) <= 320 && N >= 2 && N <= 8) {
        switch (N) {
            case 2: hipLaunchKernelGGL((attn_res_reg_d2304_wave64_kernel<2>), dim3(num_q, T), dim3(320), 0, stream, stack, num_stack, stack_stride, last, addend, queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out, out_fp8); return;
            case 3: hipLaunchKernelGGL((attn_res_reg_d2304_wave64_kernel<3>), dim3(num_q, T), dim3(320), 0, stream, stack, num_stack, stack_stride, last, addend, queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out, out_fp8); return;
            case 4: hipLaunchKernelGGL((attn_res_reg_d2304_wave64_kernel<4>), dim3(num_q, T), dim3(320), 0, stream, stack, num_stack, stack_stride, last, addend, queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out, out_fp8); return;
            case 5: hipLaunchKernelGGL((attn_res_reg_d2304_wave64_kernel<5>), dim3(num_q, T), dim3(320), 0, stream, stack, num_stack, stack_stride, last, addend, queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out, out_fp8); return;
            case 6: hipLaunchKernelGGL((attn_res_reg_d2304_wave64_kernel<6>), dim3(num_q, T), dim3(320), 0, stream, stack, num_stack, stack_stride, last, addend, queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out, out_fp8); return;
            case 7: hipLaunchKernelGGL((attn_res_reg_d2304_wave64_kernel<7>), dim3(num_q, T), dim3(320), 0, stream, stack, num_stack, stack_stride, last, addend, queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out, out_fp8); return;
            case 8: hipLaunchKernelGGL((attn_res_reg_d2304_wave64_kernel<8>), dim3(num_q, T), dim3(320), 0, stream, stack, num_stack, stack_stride, last, addend, queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out, out_fp8); return;
        }
    }
    if (has_wave64() && (D & 3) == 0 && N >= 2 && N <= 8 && D <= 4096) {
        if (T >= 64) {
            hipLaunchKernelGGL((attn_res_parN_wave64_kernel<false>), dim3(num_q, T), dim3(N * 64), 0, stream,
                               stack, num_stack, stack_stride, last, addend,
                               queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out);
        } else {
            hipLaunchKernelGGL((attn_res_parN_wave64_kernel<true>), dim3(num_q, T), dim3(N * 64), 0, stream,
                               stack, num_stack, stack_stride, last, addend,
                               queries, norm_w, out_bf16, out_fp32, T, D, eps, pair_msg, pair_out);
        }
        return;
    }
    hipLaunchKernelGGL(attn_res_kernel, dim3(num_q, T), dim3(256), 0, stream,
                       stack, num_stack, stack_stride, last, addend,
                       queries, norm_w, out_bf16, out_fp32, T, D, eps);
    if (pair_msg && pair_out && out_fp32) {
        for (int q = 0; q < num_q; ++q) {
            launch_pair_rms_norm(out_fp32 + (int64_t)q * T * D, pair_msg + (int64_t)q * T * D,
                                 pair_out + (int64_t)q * T * (2 * D), T, D, 1e-6f, stream);
        }
    }
}

__global__ void pair_rms_norm_kernel(
    const float* __restrict__ dest,
    const float* __restrict__ message,
    __hip_bfloat16* __restrict__ pair_out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const float* dp = dest + (int64_t)t * D;
    const float* mp = message + (int64_t)t * D;
    __hip_bfloat16* op = pair_out + (int64_t)t * (2 * D);

    float d_ss = 0.0f, m_ss = 0.0f;
    if ((D & 3) == 0) {
        int D4 = D >> 2;
        const float4* d4 = reinterpret_cast<const float4*>(dp);
        const float4* m4 = reinterpret_cast<const float4*>(mp);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 dv = d4[i];
            float4 mv = m4[i];
            d_ss = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, fmaf(dv.z, dv.z, fmaf(dv.w, dv.w, d_ss))));
            m_ss = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, m_ss))));
        }
        d_ss = block_reduce_sum(d_ss);
        m_ss = block_reduce_sum(m_ss);
        float d_rstd = rsqrtf(d_ss / (float)D + eps);
        float m_rstd = rsqrtf(m_ss / (float)D + eps);
        uint2* op0 = reinterpret_cast<uint2*>(op);
        uint2* op1 = reinterpret_cast<uint2*>(op + D);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 dv = d4[i];
            float4 mv = m4[i];
            op0[i] = make_uint2(f32x2_to_bf16x2_u32(dv.x * d_rstd, dv.y * d_rstd),
                                f32x2_to_bf16x2_u32(dv.z * d_rstd, dv.w * d_rstd));
            op1[i] = make_uint2(f32x2_to_bf16x2_u32(mv.x * m_rstd, mv.y * m_rstd),
                                f32x2_to_bf16x2_u32(mv.z * m_rstd, mv.w * m_rstd));
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float dv = dp[d];
            float mv = mp[d];
            d_ss = fmaf(dv, dv, d_ss);
            m_ss = fmaf(mv, mv, m_ss);
        }
        d_ss = block_reduce_sum(d_ss);
        m_ss = block_reduce_sum(m_ss);
        float d_rstd = rsqrtf(d_ss / (float)D + eps);
        float m_rstd = rsqrtf(m_ss / (float)D + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            op[d] = __float2bfloat16(dp[d] * d_rstd);
            op[D + d] = __float2bfloat16(mp[d] * m_rstd);
        }
    }
}

void launch_pair_rms_norm(
    const float* dest, const float* message, __hip_bfloat16* pair_out,
    int T, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(pair_rms_norm_kernel, dim3(T), dim3(256), 0, stream,
                       dest, message, pair_out, T, D, eps);
}

__global__ void fused_ctrl_blend_rmsnorm_transposed_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain_w_T,
    const __hip_bfloat16* __restrict__ forget_w_T,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int rank, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_h[128];
    const __hip_bfloat16* hp = ctrl_h + (int64_t)t * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_h[r] = __bfloat162float(hp[r]);
    }
    __syncthreads();

    int D4 = D >> 2;
    const float4* dp4 = reinterpret_cast<const float4*>(dest + (int64_t)t * D);
    const float4* mp4 = reinterpret_cast<const float4*>(message + (int64_t)t * D);
    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* op4 = reinterpret_cast<uint2*>(out + (int64_t)t * D);

    float4 b_reg[4];
    int n_iter = 0;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float gx = 0.0f, gy = 0.0f, gz = 0.0f, gw = 0.0f;
        float fx = 0.0f, fy = 0.0f, fz = 0.0f, fw = 0.0f;
        for (int r = 0; r < rank; ++r) {
            float hr = s_h[r];
            uint2 gv = reinterpret_cast<const uint2*>(gain_w_T + (int64_t)r * D)[i];
            uint2 fv = reinterpret_cast<const uint2*>(forget_w_T + (int64_t)r * D)[i];
            float2 g01 = bf16x2_u32_to_f32x2(gv.x);
            float2 g23 = bf16x2_u32_to_f32x2(gv.y);
            float2 f01 = bf16x2_u32_to_f32x2(fv.x);
            float2 f23 = bf16x2_u32_to_f32x2(fv.y);
            gx = fmaf(hr, g01.x, gx);
            gy = fmaf(hr, g01.y, gy);
            gz = fmaf(hr, g23.x, gz);
            gw = fmaf(hr, g23.y, gw);
            fx = fmaf(hr, f01.x, fx);
            fy = fmaf(hr, f01.y, fy);
            fz = fmaf(hr, f23.x, fz);
            fw = fmaf(hr, f23.y, fw);
        }
        float4 dv = dp4[i];
        float4 mv = mp4[i];
        float4 bv;
        bv.x = (1.0f - tanhf(fx)) * dv.x + tanhf(gx) * mv.x;
        bv.y = (1.0f - tanhf(fy)) * dv.y + tanhf(gy) * mv.y;
        bv.z = (1.0f - tanhf(fz)) * dv.z + tanhf(gz) * mv.z;
        bv.w = (1.0f - tanhf(fw)) * dv.w + tanhf(gw) * mv.w;
        b_reg[n_iter++] = bv;
        ss = fmaf(bv.x, bv.x, fmaf(bv.y, bv.y, fmaf(bv.z, bv.z, fmaf(bv.w, bv.w, ss))));
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    int k = 0;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 bv = b_reg[k++];
        uint2 nv = nw4[i];
        float2 n01 = bf16x2_u32_to_f32x2(nv.x);
        float2 n23 = bf16x2_u32_to_f32x2(nv.y);
        op4[i] = make_uint2(
            f32x2_to_bf16x2_u32(bv.x * rstd * n01.x, bv.y * rstd * n01.y),
            f32x2_to_bf16x2_u32(bv.z * rstd * n23.x, bv.w * rstd * n23.y));
    }
}

__global__ void fused_ctrl_blend_rmsnorm_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain_w,
    const __hip_bfloat16* __restrict__ forget_w,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ tmp_fp32,
    int T, int D, int rank, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ float s_h[128];
    const __hip_bfloat16* hp = ctrl_h + (int64_t)t * rank;
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        s_h[r] = __bfloat162float(hp[r]);
    }
    __syncthreads();

    const float* dp = dest + (int64_t)t * D;
    const float* mp = message + (int64_t)t * D;
    float* tp = tmp_fp32 + (int64_t)t * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const __hip_bfloat16* gw = gain_w + (int64_t)d * rank;
        const __hip_bfloat16* fw = forget_w + (int64_t)d * rank;
        float g = 0.0f, f = 0.0f;
        for (int r = 0; r < rank; ++r) {
            float hr = s_h[r];
            g = fmaf(hr, __bfloat162float(gw[r]), g);
            f = fmaf(hr, __bfloat162float(fw[r]), f);
        }
        float b = (1.0f - tanhf(f)) * dp[d] + tanhf(g) * mp[d];
        tp[d] = b;
        ss = fmaf(b, b, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    __hip_bfloat16* op = out + (int64_t)t * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        op[d] = __float2bfloat16(tp[d] * rstd * __bfloat162float(norm_w[d]));
    }
}

__global__ void ctrl_proj_blend_rank64_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain_w,
    const __hip_bfloat16* __restrict__ forget_w,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    float* __restrict__ tmp_fp32,
    int T, int D)
{
    int l8 = threadIdx.x & 7;
    int d = (blockIdx.x << 5) + (threadIdx.x >> 3);
    int t = blockIdx.y;
    if (d >= D || t >= T) return;

    uint4 hv = reinterpret_cast<const uint4*>(ctrl_h + (int64_t)t * 64)[l8];
    uint4 gv = reinterpret_cast<const uint4*>(gain_w + (int64_t)d * 64)[l8];
    uint4 fv = reinterpret_cast<const uint4*>(forget_w + (int64_t)d * 64)[l8];

    f32x2_t h0 = bf16x2_u32_to_vec2(hv.x);
    f32x2_t h1 = bf16x2_u32_to_vec2(hv.y);
    f32x2_t h2 = bf16x2_u32_to_vec2(hv.z);
    f32x2_t h3 = bf16x2_u32_to_vec2(hv.w);

    f32x2_t gv2 = h0 * bf16x2_u32_to_vec2(gv.x) + h1 * bf16x2_u32_to_vec2(gv.y)
                + h2 * bf16x2_u32_to_vec2(gv.z) + h3 * bf16x2_u32_to_vec2(gv.w);
    f32x2_t fv2 = h0 * bf16x2_u32_to_vec2(fv.x) + h1 * bf16x2_u32_to_vec2(fv.y)
                + h2 * bf16x2_u32_to_vec2(fv.z) + h3 * bf16x2_u32_to_vec2(fv.w);
    float g = gv2[0] + gv2[1];
    float f = fv2[0] + fv2[1];

    g += __shfl_down(g, 4);
    g += __shfl_down(g, 2);
    g += __shfl_down(g, 1);
    f += __shfl_down(f, 4);
    f += __shfl_down(f, 2);
    f += __shfl_down(f, 1);

    if (l8 == 0) {
        int64_t idx = (int64_t)t * D + d;
        tmp_fp32[idx] = (1.0f - tanhf(f)) * dest[idx] + tanhf(g) * message[idx];
    }
}

__global__ void rmsnorm_fp32_to_bf16_kernel(
    const float* __restrict__ src,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps,
    uint8_t* __restrict__ out_fp8 = nullptr)
{
    int t = blockIdx.x;
    if (t >= T) return;
    const float* sp = src + (int64_t)t * D;
    __hip_bfloat16* op = out + (int64_t)t * D;
    uint8_t* op8 = out_fp8 ? (out_fp8 + (int64_t)t * D) : nullptr;
    float ss = 0.0f;
    if ((D & 3) == 0) {
        int D4 = D >> 2;
        const float4* sp4 = reinterpret_cast<const float4*>(sp);
        const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
        uint2* op4 = reinterpret_cast<uint2*>(op);
        uint32_t* op8_4 = reinterpret_cast<uint32_t*>(op8);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 v = sp4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        ss = block_reduce_sum(ss);
        float rstd = rsqrtf(ss / (float)D + eps);
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 v = sp4[i];
            uint2 nv = nw4[i];
            float2 n01 = bf16x2_u32_to_f32x2(nv.x);
            float2 n23 = bf16x2_u32_to_f32x2(nv.y);
            float o0 = v.x * rstd * n01.x, o1 = v.y * rstd * n01.y;
            float o2 = v.z * rstd * n23.x, o3 = v.w * rstd * n23.y;
            op4[i] = make_uint2(f32x2_to_bf16x2_u32(o0, o1), f32x2_to_bf16x2_u32(o2, o3));
            if (op8_4) op8_4[i] = ink_f32x4_to_fp8x4_u32(o0, o1, o2, o3);
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float v = sp[d];
            ss = fmaf(v, v, ss);
        }
        ss = block_reduce_sum(ss);
        float rstd = rsqrtf(ss / (float)D + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float o = sp[d] * rstd * __bfloat162float(norm_w[d]);
            op[d] = __float2bfloat16(o);
            if (op8) op8[d] = ink_f32_to_fp8_e4m3(o);
        }
    }
}

template <int MT>
__global__ void ctrl_proj_blend_rank64_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain_w,
    const __hip_bfloat16* __restrict__ forget_w,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    float* __restrict__ tmp_fp32,
    int T, int D)
{
#if defined(__gfx950__)
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x4_t = float __attribute__((ext_vector_type(4)));
    int wid = threadIdx.x >> 6;
    if (wid >= MT) return;
    int m_base = wid * 16;
    int n_blk = blockIdx.x * 16;
    int lane = threadIdx.x & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int d = n_blk + r;
    bool d_valid = (d < D);
    int m_row = m_base + r;
    bool m_valid = (m_row < T);

    f32x4_t acc_g = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc_f = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (int k32 = 0; k32 < 2; ++k32) {
        int k8 = k32 * 4 + kgrp;
        bf16x8_t h_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (m_valid) {
            uint4 hv = reinterpret_cast<const uint4*>(ctrl_h + (int64_t)m_row * 64)[k8];
            h_reg = *reinterpret_cast<const bf16x8_t*>(&hv);
        }
        bf16x8_t g_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        bf16x8_t f_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (d_valid) {
            uint4 gv = reinterpret_cast<const uint4*>(gain_w + (int64_t)d * 64)[k8];
            uint4 fv = reinterpret_cast<const uint4*>(forget_w + (int64_t)d * 64)[k8];
            g_reg = *reinterpret_cast<const bf16x8_t*>(&gv);
            f_reg = *reinterpret_cast<const bf16x8_t*>(&fv);
        }
        acc_g = __builtin_amdgcn_mfma_f32_16x16x32_bf16(h_reg, g_reg, acc_g, 0, 0, 0);
        acc_f = __builtin_amdgcn_mfma_f32_16x16x32_bf16(h_reg, f_reg, acc_f, 0, 0, 0);
    }

    if (d_valid) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = m_base + kgrp * 4 + i;
            if (t < T) {
                int64_t idx = (int64_t)t * D + d;
                tmp_fp32[idx] = (1.0f - tanhf(acc_f[i])) * dest[idx] + tanhf(acc_g[i]) * message[idx];
            }
        }
    }
#endif
}

void launch_fused_ctrl_blend_rmsnorm(
    const __hip_bfloat16* ctrl_h, const __hip_bfloat16* gain_w, const __hip_bfloat16* forget_w,
    const float* dest, const float* message, const __hip_bfloat16* norm_w,
    __hip_bfloat16* out, int T, int D, int rank, float eps, hipStream_t stream,
    float* tmp_fp32, bool transposed_weights, uint8_t* out_fp8)
{
    if (!transposed_weights && rank == 64 && tmp_fp32 != nullptr) {
        if (rocm_is_gfx950() && T >= 32 && T <= 64) {
            int grid = (D + 15) >> 4;
            if (T <= 16) {
                hipLaunchKernelGGL((ctrl_proj_blend_rank64_mfma_gfx950_kernel<1>), dim3(grid), dim3(64), 0, stream,
                                   ctrl_h, gain_w, forget_w, dest, message, tmp_fp32, T, D);
            } else if (T <= 32) {
                hipLaunchKernelGGL((ctrl_proj_blend_rank64_mfma_gfx950_kernel<2>), dim3(grid), dim3(128), 0, stream,
                                   ctrl_h, gain_w, forget_w, dest, message, tmp_fp32, T, D);
            } else {
                hipLaunchKernelGGL((ctrl_proj_blend_rank64_mfma_gfx950_kernel<4>), dim3(grid), dim3(256), 0, stream,
                                   ctrl_h, gain_w, forget_w, dest, message, tmp_fp32, T, D);
            }
        } else {
            hipLaunchKernelGGL(ctrl_proj_blend_rank64_kernel, dim3((D + 31) / 32, T), dim3(256), 0, stream,
                               ctrl_h, gain_w, forget_w, dest, message, tmp_fp32, T, D);
        }
        hipLaunchKernelGGL(rmsnorm_fp32_to_bf16_kernel, dim3(T), dim3(256), 0, stream,
                           tmp_fp32, norm_w, out, T, D, eps, out_fp8);
        return;
    }
    if (transposed_weights && ((D & 3) == 0) && (D >> 2) <= 256 * 4) {
        hipLaunchKernelGGL(fused_ctrl_blend_rmsnorm_transposed_kernel, dim3(T), dim3(256), 0, stream,
                           ctrl_h, gain_w, forget_w, dest, message, norm_w, out, T, D, rank, eps);
        return;
    }
    hipLaunchKernelGGL(fused_ctrl_blend_rmsnorm_kernel, dim3(T), dim3(256), 0, stream,
                       ctrl_h, gain_w, forget_w, dest, message, norm_w, out, tmp_fp32, T, D, rank, eps);
}

__global__ void ctrl_blend_rmsnorm_bf16_gf_kernel(
    const __hip_bfloat16* __restrict__ gain_bf16,
    const __hip_bfloat16* __restrict__ forget_bf16,
    const float* __restrict__ dest,
    const float* __restrict__ message,
    const __hip_bfloat16* __restrict__ norm_w,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int64_t row = (int64_t)t * D;
    const __hip_bfloat16* gp = gain_bf16 + row;
    const __hip_bfloat16* fp = forget_bf16 + row;
    const float* dp = dest + row;
    const float* mp = message + row;
    __hip_bfloat16* op = out + row;
    float ss = 0.0f;
    if ((D & 3) == 0 && (D >> 2) <= (int)blockDim.x * 4) {
        int D4 = D >> 2;
        const uint2* gp4 = reinterpret_cast<const uint2*>(gp);
        const uint2* fp4 = reinterpret_cast<const uint2*>(fp);
        const float4* dp4 = reinterpret_cast<const float4*>(dp);
        const float4* mp4 = reinterpret_cast<const float4*>(mp);
        const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
        uint2* op4 = reinterpret_cast<uint2*>(op);
        float4 b_reg[4];
        int n_iter = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            uint2 gv = gp4[i];
            uint2 fv = fp4[i];
            float2 g01 = bf16x2_u32_to_f32x2(gv.x);
            float2 g23 = bf16x2_u32_to_f32x2(gv.y);
            float2 f01 = bf16x2_u32_to_f32x2(fv.x);
            float2 f23 = bf16x2_u32_to_f32x2(fv.y);
            float4 d = dp4[i];
            float4 m = mp4[i];
            float4 b;
            b.x = (1.0f - tanhf(f01.x)) * d.x + tanhf(g01.x) * m.x;
            b.y = (1.0f - tanhf(f01.y)) * d.y + tanhf(g01.y) * m.y;
            b.z = (1.0f - tanhf(f23.x)) * d.z + tanhf(g23.x) * m.z;
            b.w = (1.0f - tanhf(f23.y)) * d.w + tanhf(g23.y) * m.w;
            b_reg[n_iter++] = b;
            ss = fmaf(b.x, b.x, fmaf(b.y, b.y, fmaf(b.z, b.z, fmaf(b.w, b.w, ss))));
        }
        ss = block_reduce_sum(ss);
        float rstd = rsqrtf(ss / (float)D + eps);
        int k = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 b = b_reg[k++];
            uint2 nv = nw4[i];
            float2 n01 = bf16x2_u32_to_f32x2(nv.x);
            float2 n23 = bf16x2_u32_to_f32x2(nv.y);
            op4[i] = make_uint2(
                f32x2_to_bf16x2_u32(b.x * rstd * n01.x, b.y * rstd * n01.y),
                f32x2_to_bf16x2_u32(b.z * rstd * n23.x, b.w * rstd * n23.y));
        }
    } else {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float b = (1.0f - tanhf(__bfloat162float(fp[d]))) * dp[d] + tanhf(__bfloat162float(gp[d])) * mp[d];
            ss = fmaf(b, b, ss);
        }
        ss = block_reduce_sum(ss);
        float rstd = rsqrtf(ss / (float)D + eps);
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            float b = (1.0f - tanhf(__bfloat162float(fp[d]))) * dp[d] + tanhf(__bfloat162float(gp[d])) * mp[d];
            op[d] = __float2bfloat16(b * rstd * __bfloat162float(norm_w[d]));
        }
    }
}

void launch_ctrl_blend_rmsnorm_bf16_gf(
    const __hip_bfloat16* gain_bf16, const __hip_bfloat16* forget_bf16,
    const float* dest, const float* message, const __hip_bfloat16* norm_w,
    __hip_bfloat16* out, int T, int D, float eps, hipStream_t stream)
{
    int threads = ((D & 3) == 0 && (D >> 2) >= 384 && (D >> 2) % 384 == 0) ? 384 : 256;
    hipLaunchKernelGGL(ctrl_blend_rmsnorm_bf16_gf_kernel, dim3(T), dim3(threads), 0, stream,
                       gain_bf16, forget_bf16, dest, message, norm_w, out, T, D, eps);
}

__global__ void pair_rms_norm_3x_kernel(
    const float* __restrict__ dest0,
    const float* __restrict__ dest1,
    const float* __restrict__ dest2,
    const float* __restrict__ msg_base,
    __hip_bfloat16* __restrict__ pair_out,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    int s = blockIdx.y;
    if (t >= T || s >= 3) return;
    const float* dp = ((s == 0) ? dest0 : (s == 1 ? dest1 : dest2)) + (int64_t)t * D;
    const float* mp = msg_base + ((int64_t)s * T + t) * D;
    __hip_bfloat16* op = pair_out + ((int64_t)s * T + t) * (2 * D);

    int D4 = D >> 2;
    const float4* d4 = reinterpret_cast<const float4*>(dp);
    const float4* m4 = reinterpret_cast<const float4*>(mp);
    float d_ss = 0.0f, m_ss = 0.0f;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 dv = d4[i];
        float4 mv = m4[i];
        d_ss = fmaf(dv.x, dv.x, fmaf(dv.y, dv.y, fmaf(dv.z, dv.z, fmaf(dv.w, dv.w, d_ss))));
        m_ss = fmaf(mv.x, mv.x, fmaf(mv.y, mv.y, fmaf(mv.z, mv.z, fmaf(mv.w, mv.w, m_ss))));
    }
    d_ss = block_reduce_sum(d_ss);
    m_ss = block_reduce_sum(m_ss);
    float d_rstd = rsqrtf(d_ss / (float)D + eps);
    float m_rstd = rsqrtf(m_ss / (float)D + eps);
    uint2* op0 = reinterpret_cast<uint2*>(op);
    uint2* op1 = reinterpret_cast<uint2*>(op + D);
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 dv = d4[i];
        float4 mv = m4[i];
        op0[i] = make_uint2(f32x2_to_bf16x2_u32(dv.x * d_rstd, dv.y * d_rstd),
                            f32x2_to_bf16x2_u32(dv.z * d_rstd, dv.w * d_rstd));
        op1[i] = make_uint2(f32x2_to_bf16x2_u32(mv.x * m_rstd, mv.y * m_rstd),
                            f32x2_to_bf16x2_u32(mv.z * m_rstd, mv.w * m_rstd));
    }
}

__global__ void ctrl_down_3x_kernel(
    const __hip_bfloat16* __restrict__ pair_buf,
    const __hip_bfloat16* __restrict__ down0,
    const __hip_bfloat16* __restrict__ down1,
    const __hip_bfloat16* __restrict__ down2,
    __hip_bfloat16* __restrict__ ctrl_h,
    int T, int rank, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int row = blockIdx.x * (blockDim.x / warpSize) + wid;
    int t = blockIdx.y;
    int s = blockIdx.z;
    if (row >= rank || t >= T || s >= 3) return;
    const __hip_bfloat16* W = (s == 0) ? down0 : (s == 1 ? down1 : down2);
    const uint4* wp = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* xp = reinterpret_cast<const uint4*>(pair_buf + ((int64_t)s * T + t) * K);
    int K8 = K >> 3;
    f32x2_t acc2 = {0.0f, 0.0f};
    for (int i = lane; i < K8; i += warpSize) {
        uint4 wv = wp[i];
        uint4 xv = xp[i];
        acc2 += bf16x2_u32_to_vec2(wv.x) * bf16x2_u32_to_vec2(xv.x);
        acc2 += bf16x2_u32_to_vec2(wv.y) * bf16x2_u32_to_vec2(xv.y);
        acc2 += bf16x2_u32_to_vec2(wv.z) * bf16x2_u32_to_vec2(xv.z);
        acc2 += bf16x2_u32_to_vec2(wv.w) * bf16x2_u32_to_vec2(xv.w);
    }
    float acc = warp_reduce_sum(acc2[0] + acc2[1]);
    if (lane == 0) {
        ctrl_h[((int64_t)s * T + t) * rank + row] = __float2bfloat16(acc);
    }
}

__global__ void ctrl_proj_blend_rank64_3x_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain0,
    const __hip_bfloat16* __restrict__ gain1,
    const __hip_bfloat16* __restrict__ gain2,
    const __hip_bfloat16* __restrict__ forget0,
    const __hip_bfloat16* __restrict__ forget1,
    const __hip_bfloat16* __restrict__ forget2,
    const float* __restrict__ dest0,
    const float* __restrict__ dest1,
    const float* __restrict__ dest2,
    const float* __restrict__ msg_base,
    float* __restrict__ tmp_fp32,
    int T, int D)
{
    int l8 = threadIdx.x & 7;
    int d = (blockIdx.x << 5) + (threadIdx.x >> 3);
    int t = blockIdx.y;
    int s = blockIdx.z;
    if (d >= D || t >= T || s >= 3) return;
    const __hip_bfloat16* gain_w = (s == 0) ? gain0 : (s == 1 ? gain1 : gain2);
    const __hip_bfloat16* forget_w = (s == 0) ? forget0 : (s == 1 ? forget1 : forget2);
    uint4 hv = reinterpret_cast<const uint4*>(ctrl_h + ((int64_t)s * T + t) * 64)[l8];
    uint4 gv = reinterpret_cast<const uint4*>(gain_w + (int64_t)d * 64)[l8];
    uint4 fv = reinterpret_cast<const uint4*>(forget_w + (int64_t)d * 64)[l8];

    f32x2_t h0 = bf16x2_u32_to_vec2(hv.x);
    f32x2_t h1 = bf16x2_u32_to_vec2(hv.y);
    f32x2_t h2 = bf16x2_u32_to_vec2(hv.z);
    f32x2_t h3 = bf16x2_u32_to_vec2(hv.w);
    f32x2_t g2 = h0 * bf16x2_u32_to_vec2(gv.x) + h1 * bf16x2_u32_to_vec2(gv.y)
               + h2 * bf16x2_u32_to_vec2(gv.z) + h3 * bf16x2_u32_to_vec2(gv.w);
    f32x2_t f2 = h0 * bf16x2_u32_to_vec2(fv.x) + h1 * bf16x2_u32_to_vec2(fv.y)
               + h2 * bf16x2_u32_to_vec2(fv.z) + h3 * bf16x2_u32_to_vec2(fv.w);
    float g = g2[0] + g2[1];
    float f = f2[0] + f2[1];

    g += __shfl_down(g, 4);
    g += __shfl_down(g, 2);
    g += __shfl_down(g, 1);
    f += __shfl_down(f, 4);
    f += __shfl_down(f, 2);
    f += __shfl_down(f, 1);

    if (l8 == 0) {
        const float* dest = (s == 0) ? dest0 : (s == 1 ? dest1 : dest2);
        int64_t tidx = (int64_t)t * D + d;
        int64_t sidx = ((int64_t)s * T + t) * D + d;
        tmp_fp32[sidx] = (1.0f - tanhf(f)) * dest[tidx] + tanhf(g) * msg_base[sidx];
    }
}

__global__ void rmsnorm_fp32_to_bf16_3x_kernel(
    const float* __restrict__ src,
    const __hip_bfloat16* __restrict__ nw0,
    const __hip_bfloat16* __restrict__ nw1,
    const __hip_bfloat16* __restrict__ nw2,
    __hip_bfloat16* __restrict__ out,
    int T, int D, float eps,
    uint8_t* __restrict__ out_fp8 = nullptr)
{
    int t = blockIdx.x;
    int s = blockIdx.y;
    if (t >= T || s >= 3) return;
    int64_t off = ((int64_t)s * T + t) * D;
    const float4* sp4 = reinterpret_cast<const float4*>(src + off);
    const uint2* nw4 = reinterpret_cast<const uint2*>((s == 0) ? nw0 : (s == 1 ? nw1 : nw2));
    uint2* op4 = reinterpret_cast<uint2*>(out + off);
    uint32_t* op8_4 = out_fp8 ? reinterpret_cast<uint32_t*>(out_fp8 + off) : nullptr;
    int D4 = D >> 2;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 v = sp4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)D + eps);
    for (int i = threadIdx.x; i < D4; i += blockDim.x) {
        float4 v = sp4[i];
        uint2 nv = nw4[i];
        float2 n01 = bf16x2_u32_to_f32x2(nv.x);
        float2 n23 = bf16x2_u32_to_f32x2(nv.y);
        float o0 = v.x * rstd * n01.x, o1 = v.y * rstd * n01.y;
        float o2 = v.z * rstd * n23.x, o3 = v.w * rstd * n23.y;
        op4[i] = make_uint2(f32x2_to_bf16x2_u32(o0, o1), f32x2_to_bf16x2_u32(o2, o3));
        if (op8_4) op8_4[i] = ink_f32x4_to_fp8x4_u32(o0, o1, o2, o3);
    }
}


template <int MT, int SK = 1>
__global__ void ctrl_proj_blend_rank64_3x_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ ctrl_h,
    const __hip_bfloat16* __restrict__ gain0,
    const __hip_bfloat16* __restrict__ gain1,
    const __hip_bfloat16* __restrict__ gain2,
    const __hip_bfloat16* __restrict__ forget0,
    const __hip_bfloat16* __restrict__ forget1,
    const __hip_bfloat16* __restrict__ forget2,
    const float* __restrict__ dest0,
    const float* __restrict__ dest1,
    const float* __restrict__ dest2,
    const float* __restrict__ msg_base,
    float* __restrict__ tmp_fp32,
    int T, int D)
{
#if defined(__gfx950__)
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x4_t = float __attribute__((ext_vector_type(4)));
    int wid = threadIdx.x >> 6;
    if (wid >= MT) return;
    int s = blockIdx.y;
    if (s >= 3) return;
    int m_base = wid * 16;
    int n_blk = blockIdx.x * 16;
    int lane = threadIdx.x & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int d = n_blk + r;
    bool d_valid = (d < D);
    int m_row = m_base + r;
    bool m_valid = (m_row < T);

    const __hip_bfloat16* gain_w = (s == 0) ? gain0 : (s == 1 ? gain1 : gain2);
    const __hip_bfloat16* forget_w = (s == 0) ? forget0 : (s == 1 ? forget1 : forget2);
    const __hip_bfloat16* h_base = ctrl_h + (int64_t)s * T * 64;
    const float* h_fp32_base = reinterpret_cast<const float*>(ctrl_h) + (int64_t)s * T * 64;
    int64_t sk_stride = (int64_t)3 * T * 64;

    f32x4_t acc_g = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc_f = {0.f, 0.f, 0.f, 0.f};

    #pragma unroll
    for (int k32 = 0; k32 < 2; ++k32) {
        int k8 = k32 * 4 + kgrp;
        bf16x8_t h_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (m_valid) {
            if constexpr (SK == 1) {
                uint4 hv = reinterpret_cast<const uint4*>(h_base + (int64_t)m_row * 64)[k8];
                h_reg = *reinterpret_cast<const bf16x8_t*>(&hv);
            } else {
                float4 a0 = {0.f, 0.f, 0.f, 0.f}, a1 = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int sp = 0; sp < SK; ++sp) {
                    const float4* p4 = reinterpret_cast<const float4*>(h_fp32_base + sp * sk_stride + (int64_t)m_row * 64);
                    float4 v0 = p4[k8 * 2 + 0];
                    float4 v1 = p4[k8 * 2 + 1];
                    a0.x += v0.x; a0.y += v0.y; a0.z += v0.z; a0.w += v0.w;
                    a1.x += v1.x; a1.y += v1.y; a1.z += v1.z; a1.w += v1.w;
                }
                uint4 hv = make_uint4(
                    f32x2_to_bf16x2_u32(a0.x, a0.y), f32x2_to_bf16x2_u32(a0.z, a0.w),
                    f32x2_to_bf16x2_u32(a1.x, a1.y), f32x2_to_bf16x2_u32(a1.z, a1.w));
                h_reg = *reinterpret_cast<const bf16x8_t*>(&hv);
            }
        }
        bf16x8_t g_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        bf16x8_t f_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (d_valid) {
            uint4 gv = reinterpret_cast<const uint4*>(gain_w + (int64_t)d * 64)[k8];
            uint4 fv = reinterpret_cast<const uint4*>(forget_w + (int64_t)d * 64)[k8];
            g_reg = *reinterpret_cast<const bf16x8_t*>(&gv);
            f_reg = *reinterpret_cast<const bf16x8_t*>(&fv);
        }
        acc_g = __builtin_amdgcn_mfma_f32_16x16x32_bf16(h_reg, g_reg, acc_g, 0, 0, 0);
        acc_f = __builtin_amdgcn_mfma_f32_16x16x32_bf16(h_reg, f_reg, acc_f, 0, 0, 0);
    }

    if (d_valid) {
        const float* dest = (s == 0) ? dest0 : (s == 1 ? dest1 : dest2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = m_base + kgrp * 4 + i;
            if (t < T) {
                int64_t tidx = (int64_t)t * D + d;
                int64_t sidx = ((int64_t)s * T + t) * D + d;
                tmp_fp32[sidx] = (1.0f - tanhf(acc_f[i])) * dest[tidx] + tanhf(acc_g[i]) * msg_base[sidx];
            }
        }
    }
#endif
}

template <int SK>
__global__ void ctrl_down_3x_mfma_sk_gfx950_kernel(
    const __hip_bfloat16* __restrict__ pair_buf,
    const __hip_bfloat16* __restrict__ down0,
    const __hip_bfloat16* __restrict__ down1,
    const __hip_bfloat16* __restrict__ down2,
    float* __restrict__ ctrl_h_fp32,
    int T, int rank, int K)
{
#if defined(__gfx950__)
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x4_t = float __attribute__((ext_vector_type(4)));
    int n_blk = blockIdx.x * 16;
    int s = blockIdx.y;
    int sp = blockIdx.z % SK;
    int m_blk = blockIdx.z / SK;
    if (s >= 3) return;
    int m_base = m_blk * 16;

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int n_col = n_blk + r;
    bool n_valid = (n_col < rank);

    const __hip_bfloat16* W = (s == 0) ? down0 : (s == 1 ? down1 : down2);
    const __hip_bfloat16* X = pair_buf + (int64_t)s * T * K;

    int num_k32 = K >> 5;
    int k_per_sp = (num_k32 + SK - 1) / SK;
    int sp_lo = sp * k_per_sp;
    int sp_hi = min(num_k32, sp_lo + k_per_sp);

    int m_row = m_base + r;
    const u32x4_t* w_row = n_valid ? reinterpret_cast<const u32x4_t*>(W + (int64_t)n_col * K) : nullptr;
    const uint4* x_row = (m_row < T) ? reinterpret_cast<const uint4*>(X + (int64_t)m_row * K) : nullptr;
    f32x4_t acc = {0.f, 0.f, 0.f, 0.f};

    for (int k32 = sp_lo + wid; k32 < sp_hi; k32 += 4) {
        int k8 = (k32 << 2) + kgrp;
        bf16x8_t w_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (w_row) {
            u32x4_t wv = __builtin_nontemporal_load(w_row + k8);
            w_reg = *reinterpret_cast<const bf16x8_t*>(&wv);
        }
        bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (x_row) {
            uint4 xv = x_row[k8];
            x_reg = *reinterpret_cast<const bf16x8_t*>(&xv);
        }
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, w_reg, acc, 0, 0, 0);
    }

    __shared__ f32x4_t s_red[4][64];
    s_red[wid][lane] = acc;
    __syncthreads();

    if (wid == 0 && n_valid) {
        float* Y = ctrl_h_fp32 + ((int64_t)sp * 3 + s) * T * rank;
        f32x4_t tot = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane];
        int mb = m_base + kgrp * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = mb + i;
            if (t < T) Y[(int64_t)t * rank + n_col] = tot[i];
        }
    }
#endif
}

template <int MT>
__global__ void ctrl_down_3x_mfma_k4_gfx950_kernel(
    const __hip_bfloat16* __restrict__ pair_buf,
    const __hip_bfloat16* __restrict__ down0,
    const __hip_bfloat16* __restrict__ down1,
    const __hip_bfloat16* __restrict__ down2,
    __hip_bfloat16* __restrict__ ctrl_h,
    int T, int rank, int K)
{
#if defined(__gfx950__)
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x4_t = float __attribute__((ext_vector_type(4)));
    int n_blk = blockIdx.x * 16;
    int s = blockIdx.y;
    int m_tile_blk = blockIdx.z;
    if (s >= 3) return;
    int m_base = m_tile_blk * (MT * 16);

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int n_col = n_blk + r;
    bool n_valid = (n_col < rank);

    const __hip_bfloat16* W = (s == 0) ? down0 : (s == 1 ? down1 : down2);
    const __hip_bfloat16* X = pair_buf + (int64_t)s * T * K;

    int k_chunk = ((K >> 2) + 31) & ~31;
    int k_start = wid * k_chunk;
    int k_end = min(K, k_start + k_chunk);

    const u32x4_t* w_row = n_valid ? reinterpret_cast<const u32x4_t*>(W + (int64_t)n_col * K) : nullptr;
    f32x4_t acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f};

    for (int k = k_start; k < k_end; k += 32) {
        int k8 = (k >> 3) + kgrp;
        bf16x8_t w_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (n_valid) {
            u32x4_t wv = __builtin_nontemporal_load(w_row + k8);
            w_reg = *reinterpret_cast<const bf16x8_t*>(&wv);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            int m_row = m_base + mt * 16 + r;
            bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
            if (m_row < T) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (int64_t)m_row * K)[k8];
                x_reg = *reinterpret_cast<const bf16x8_t*>(&xv);
            }
            acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, w_reg, acc[mt], 0, 0, 0);
        }
    }

    __shared__ f32x4_t s_red[4][MT][64];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) s_red[wid][mt][lane] = acc[mt];
    __syncthreads();

    if (wid == 0 && n_valid) {
        __hip_bfloat16* Y = ctrl_h + (int64_t)s * T * rank;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            f32x4_t tot = s_red[0][mt][lane] + s_red[1][mt][lane] + s_red[2][mt][lane] + s_red[3][mt][lane];
            int mb = m_base + mt * 16 + kgrp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int t = mb + i;
                if (t < T) Y[(int64_t)t * rank + n_col] = __float2bfloat16(tot[i]);
            }
        }
    }
#endif
}

void launch_ctrl_qkv_3x(
    const float* dest0, const float* dest1, const float* dest2,
    const float* msg_base,
    const __hip_bfloat16* down0, const __hip_bfloat16* down1, const __hip_bfloat16* down2,
    const __hip_bfloat16* gain0, const __hip_bfloat16* gain1, const __hip_bfloat16* gain2,
    const __hip_bfloat16* forget0, const __hip_bfloat16* forget1, const __hip_bfloat16* forget2,
    const __hip_bfloat16* nw0, const __hip_bfloat16* nw1, const __hip_bfloat16* nw2,
    __hip_bfloat16* pair_buf, __hip_bfloat16* ctrl_h, float* ctrl_tmp,
    __hip_bfloat16* out_base,
    int T, int D, int rank, float eps, hipStream_t stream,
    bool skip_pair_rms, bool transposed_weights, uint8_t* out_fp8_base)
{
    int ws = has_wave64() ? 64 : 32;
    int nwarps = (T <= 4) ? 1 : (has_wave64() ? 4 : 8);
    if (!skip_pair_rms) {
        hipLaunchKernelGGL(pair_rms_norm_3x_kernel, dim3(T, 3), dim3(256), 0, stream,
                           dest0, dest1, dest2, msg_base, pair_buf, T, D, 1e-6f);
    }
    if (rocm_is_gfx950() && !transposed_weights && rank == 64 && T >= 32 && T <= 64 && (D & 15) == 0) {
        constexpr int kSk = 4;
        hipLaunchKernelGGL((ctrl_down_3x_mfma_sk_gfx950_kernel<kSk>),
                           dim3((rank + 15) >> 4, 3, ((T + 15) >> 4) * kSk), dim3(256), 0, stream,
                           pair_buf, down0, down1, down2, reinterpret_cast<float*>(ctrl_h), T, rank, 2 * D);
        int grid = (D + 15) >> 4;
        if (T <= 32) {
            hipLaunchKernelGGL((ctrl_proj_blend_rank64_3x_mfma_gfx950_kernel<2, kSk>), dim3(grid, 3), dim3(128), 0, stream,
                               ctrl_h, gain0, gain1, gain2, forget0, forget1, forget2,
                               dest0, dest1, dest2, msg_base, ctrl_tmp, T, D);
        } else {
            hipLaunchKernelGGL((ctrl_proj_blend_rank64_3x_mfma_gfx950_kernel<4, kSk>), dim3(grid, 3), dim3(256), 0, stream,
                               ctrl_h, gain0, gain1, gain2, forget0, forget1, forget2,
                               dest0, dest1, dest2, msg_base, ctrl_tmp, T, D);
        }
    } else {
        hipLaunchKernelGGL(ctrl_down_3x_kernel, dim3((rank + nwarps - 1) / nwarps, T, 3), dim3(nwarps * ws), 0, stream,
                           pair_buf, down0, down1, down2, ctrl_h, T, rank, 2 * D);
        hipLaunchKernelGGL(ctrl_proj_blend_rank64_3x_kernel, dim3((D + 31) / 32, T, 3), dim3(256), 0, stream,
                           ctrl_h, gain0, gain1, gain2, forget0, forget1, forget2,
                           dest0, dest1, dest2, msg_base, ctrl_tmp, T, D);
    }
    hipLaunchKernelGGL(rmsnorm_fp32_to_bf16_3x_kernel, dim3(T, 3), dim3(256), 0, stream,
                       ctrl_tmp, nw0, nw1, nw2, out_base, T, D, eps, out_fp8_base);
}

template <typename OutT, int BM>
__global__ void bf16_gemv_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    int M, int N, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int row = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (row >= N) return;

    int K8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    f32x2_t acc2[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc2[m] = {0.0f, 0.0f};

    for (int i = lane; i < K8; i += warpSize) {
        uint4 wv = w8[i];
        f32x2_t w0 = bf16x2_u32_to_vec2(wv.x);
        f32x2_t w1 = bf16x2_u32_to_vec2(wv.y);
        f32x2_t w2 = bf16x2_u32_to_vec2(wv.z);
        f32x2_t w3 = bf16x2_u32_to_vec2(wv.w);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (int64_t)m * K)[i];
                f32x2_t s = acc2[m];
                s += w0 * bf16x2_u32_to_vec2(xv.x);
                s += w1 * bf16x2_u32_to_vec2(xv.y);
                s += w2 * bf16x2_u32_to_vec2(xv.z);
                s += w3 * bf16x2_u32_to_vec2(xv.w);
                acc2[m] = s;
            }
        }
    }

    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = acc2[m][0] + acc2[m][1];

    int rem_start = K8 << 3;
    if (rem_start < K) {
        const __hip_bfloat16* wr = W + (int64_t)row * K;
        for (int k = rem_start + lane; k < K; k += warpSize) {
            float wv = __bfloat162float(wr[k]);
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    acc[m] = fmaf(wv, __bfloat162float(X[(int64_t)m * K + k]), acc[m]);
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) {
                    if constexpr (BM == 1) {
                        if (sconv_w && sconv_state) {
                            float xt = __bfloat162float(__float2bfloat16(v));
                            float s0 = __bfloat162float(sconv_state[0 * N + row]);
                            float s1 = __bfloat162float(sconv_state[1 * N + row]);
                            float s2 = __bfloat162float(sconv_state[2 * N + row]);
                            float y = (__bfloat162float(sconv_w[row * 4 + 0]) * s0 +
                                       __bfloat162float(sconv_w[row * 4 + 1]) * s1 +
                                       __bfloat162float(sconv_w[row * 4 + 2]) * s2 +
                                       __bfloat162float(sconv_w[row * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                            sconv_state[0 * N + row] = __float2bfloat16(s1);
                            sconv_state[1 * N + row] = __float2bfloat16(s2);
                            sconv_state[2 * N + row] = __float2bfloat16(xt);
                            Y[row] = __float2bfloat16(y);
                            continue;
                        }
                    }
                    Y[(int64_t)m * N + row] = __float2bfloat16(v);
                } else {
                    Y[(int64_t)m * N + row] = v;
                }
            }
        }
    }
}

template <typename OutT, int NR>
__global__ void bf16_gemv_m1_nt_lds_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    int N, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr)
{
    __shared__ uint4 s_x[512];
    int K8 = K >> 3;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(X)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int base_row = (blockIdx.x * (blockDim.x >> 6) + wid) * NR;
    if (base_row >= N) return;

    f32x2_t acc2[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc2[r] = {0.f, 0.f};

    for (int i = lane; i < K8; i += 64) {
        uint4 xv = s_x[i];
        f32x2_t x0 = bf16x2_u32_to_vec2(xv.x);
        f32x2_t x1 = bf16x2_u32_to_vec2(xv.y);
        f32x2_t x2 = bf16x2_u32_to_vec2(xv.z);
        f32x2_t x3 = bf16x2_u32_to_vec2(xv.w);
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int row = base_row + r;
            if (row < N) {
                const u32x4_t* w8 = reinterpret_cast<const u32x4_t*>(W + (int64_t)row * K);
                u32x4_t wv = __builtin_nontemporal_load(w8 + i);
                acc2[r] += bf16x2_u32_to_vec2(wv[0]) * x0
                         + bf16x2_u32_to_vec2(wv[1]) * x1
                         + bf16x2_u32_to_vec2(wv[2]) * x2
                         + bf16x2_u32_to_vec2(wv[3]) * x3;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = base_row + r;
        if (row < N) {
            float v = warp_reduce_sum(acc2[r][0] + acc2[r][1]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) {
                    if (sconv_w && sconv_state) {
                        float xt = __bfloat162float(__float2bfloat16(v));
                        float s0 = __bfloat162float(sconv_state[0 * N + row]);
                        float s1 = __bfloat162float(sconv_state[1 * N + row]);
                        float s2 = __bfloat162float(sconv_state[2 * N + row]);
                        float y = (__bfloat162float(sconv_w[row * 4 + 0]) * s0 +
                                   __bfloat162float(sconv_w[row * 4 + 1]) * s1 +
                                   __bfloat162float(sconv_w[row * 4 + 2]) * s2 +
                                   __bfloat162float(sconv_w[row * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                        sconv_state[0 * N + row] = __float2bfloat16(s1);
                        sconv_state[1 * N + row] = __float2bfloat16(s2);
                        sconv_state[2 * N + row] = __float2bfloat16(xt);
                        Y[row] = __float2bfloat16(y);
                        continue;
                    }
                    Y[row] = __float2bfloat16(v);
                } else {
                    Y[row] = v;
                }
            }
        }
    }
}

template <typename OutT, int NR>
__global__ void bf16_gemv_m1_nt_lds_wave32_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    int N, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr)
{
    __shared__ uint4 s_x[512];
    int K8 = K >> 3;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(X)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base_row = (blockIdx.x * (blockDim.x >> 5) + wid) * NR;
    if (base_row >= N) return;

    f32x2_t acc2[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc2[r] = {0.f, 0.f};

    for (int i = lane; i < K8; i += 32) {
        uint4 xv = s_x[i];
        f32x2_t x0 = bf16x2_u32_to_vec2(xv.x);
        f32x2_t x1 = bf16x2_u32_to_vec2(xv.y);
        f32x2_t x2 = bf16x2_u32_to_vec2(xv.z);
        f32x2_t x3 = bf16x2_u32_to_vec2(xv.w);
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int row = base_row + r;
            if (row < N) {
                const u32x4_t* w8 = reinterpret_cast<const u32x4_t*>(W + (int64_t)row * K);
                u32x4_t wv = __builtin_nontemporal_load(w8 + i);
                acc2[r] += bf16x2_u32_to_vec2(wv[0]) * x0
                         + bf16x2_u32_to_vec2(wv[1]) * x1
                         + bf16x2_u32_to_vec2(wv[2]) * x2
                         + bf16x2_u32_to_vec2(wv[3]) * x3;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = base_row + r;
        if (row < N) {
            float v = warp_reduce_sum(acc2[r][0] + acc2[r][1]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) {
                    if (sconv_w && sconv_state) {
                        float xt = __bfloat162float(__float2bfloat16(v));
                        float s0 = __bfloat162float(sconv_state[0 * N + row]);
                        float s1 = __bfloat162float(sconv_state[1 * N + row]);
                        float s2 = __bfloat162float(sconv_state[2 * N + row]);
                        float y = (__bfloat162float(sconv_w[row * 4 + 0]) * s0 +
                                   __bfloat162float(sconv_w[row * 4 + 1]) * s1 +
                                   __bfloat162float(sconv_w[row * 4 + 2]) * s2 +
                                   __bfloat162float(sconv_w[row * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                        sconv_state[0 * N + row] = __float2bfloat16(s1);
                        sconv_state[1 * N + row] = __float2bfloat16(s2);
                        sconv_state[2 * N + row] = __float2bfloat16(xt);
                        Y[row] = __float2bfloat16(y);
                        continue;
                    }
                    Y[row] = __float2bfloat16(v);
                } else {
                    Y[row] = v;
                }
            }
        }
    }
}

template <typename OutT, int BM>
__global__ void bf16_gemv_mb_nt_lds_wave32_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    int M, int N, int K)
{
    __shared__ uint4 s_x[2048];
    int K8 = K >> 3;
    int total_x = M * K8;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    for (int i = threadIdx.x; i < total_x; i += blockDim.x) {
        s_x[i] = x4[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= N) return;

    f32x2_t acc2[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc2[m] = {0.f, 0.f};

    const u32x4_t* w8 = reinterpret_cast<const u32x4_t*>(W + (int64_t)row * K);
    for (int i = lane; i < K8; i += 32) {
        u32x4_t wv = __builtin_nontemporal_load(w8 + i);
        f32x2_t w0 = bf16x2_u32_to_vec2(wv[0]);
        f32x2_t w1 = bf16x2_u32_to_vec2(wv[1]);
        f32x2_t w2 = bf16x2_u32_to_vec2(wv[2]);
        f32x2_t w3 = bf16x2_u32_to_vec2(wv[3]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = s_x[m * K8 + i];
                acc2[m] += bf16x2_u32_to_vec2(xv.x) * w0
                         + bf16x2_u32_to_vec2(xv.y) * w1
                         + bf16x2_u32_to_vec2(xv.z) * w2
                         + bf16x2_u32_to_vec2(xv.w) * w3;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc2[m][0] + acc2[m][1]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) {
                    Y[(int64_t)m * N + row] = __float2bfloat16(v);
                } else {
                    Y[(int64_t)m * N + row] = v;
                }
            }
        }
    }
}

template <typename OutT, int BLK>
__global__ void bf16_gemv_m1_rpb_wave32_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    int N, int K)
{
    int row = blockIdx.x;
    if (row >= N) return;
    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const u32x4_t* w8 = reinterpret_cast<const u32x4_t*>(W + (int64_t)row * K);
    f32x2_t acc = {0.f, 0.f};
    for (int i = threadIdx.x; i < K8; i += BLK) {
        uint4 xv = x4[i];
        u32x4_t wv = __builtin_nontemporal_load(w8 + i);
        acc += bf16x2_u32_to_vec2(wv[0]) * bf16x2_u32_to_vec2(xv.x)
             + bf16x2_u32_to_vec2(wv[1]) * bf16x2_u32_to_vec2(xv.y)
             + bf16x2_u32_to_vec2(wv[2]) * bf16x2_u32_to_vec2(xv.z)
             + bf16x2_u32_to_vec2(wv[3]) * bf16x2_u32_to_vec2(xv.w);
    }
    float v = warp_reduce_sum(acc[0] + acc[1]);
    __shared__ float sm[BLK >> 5];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < (BLK >> 5)) ? sm[lane] : 0.f;
        s = warp_reduce_sum(s);
        if (lane == 0) {
            if constexpr (sizeof(OutT) == 2) {
                Y[row] = __float2bfloat16(s);
            } else {
                Y[row] = s;
            }
        }
    }
}

template <typename OutT, int BM, int BLK>
__global__ void bf16_gemv_mb_rpb_wave32_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    int M, int N, int K)
{
    int row = blockIdx.x;
    if (row >= N) return;
    int K8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const u32x4_t* w8 = reinterpret_cast<const u32x4_t*>(W + (int64_t)row * K);
    f32x2_t acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = {0.f, 0.f};
    for (int i = threadIdx.x; i < K8; i += BLK) {
        u32x4_t wv = __builtin_nontemporal_load(w8 + i);
        f32x2_t w0 = bf16x2_u32_to_vec2(wv[0]);
        f32x2_t w1 = bf16x2_u32_to_vec2(wv[1]);
        f32x2_t w2 = bf16x2_u32_to_vec2(wv[2]);
        f32x2_t w3 = bf16x2_u32_to_vec2(wv[3]);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = x4[(size_t)m * K8 + i];
                acc[m] += bf16x2_u32_to_vec2(xv.x) * w0
                        + bf16x2_u32_to_vec2(xv.y) * w1
                        + bf16x2_u32_to_vec2(xv.z) * w2
                        + bf16x2_u32_to_vec2(xv.w) * w3;
            }
        }
    }
    __shared__ float sm[BM][BLK >> 5];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc[m][0] + acc[m][1]);
            if (lane == 0) sm[m][wid] = v;
        }
    }
    __syncthreads();
    if (wid == 0) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                float s = (lane < (BLK >> 5)) ? sm[m][lane] : 0.f;
                s = warp_reduce_sum(s);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 2) {
                        Y[(int64_t)m * N + row] = __float2bfloat16(s);
                    } else {
                        Y[(int64_t)m * N + row] = s;
                    }
                }
            }
        }
    }
}

void launch_bf16_gemv(
    const __hip_bfloat16* X, const __hip_bfloat16* W, __hip_bfloat16* Y,
    int M, int N, int K, hipStream_t stream,
    const __hip_bfloat16* sconv_w, __hip_bfloat16* sconv_state)
{
    if (M == 1 && has_wave64() && (K & 7) == 0 && K <= 4096 && N >= 512) {
        if (N >= 8192) {
            hipLaunchKernelGGL((bf16_gemv_m1_nt_lds_wave64_kernel<__hip_bfloat16, 4>),
                               dim3((N + 15) >> 4), dim3(256), 0, stream, X, W, Y, N, K, sconv_w, sconv_state);
        } else {
            hipLaunchKernelGGL((bf16_gemv_m1_nt_lds_wave64_kernel<__hip_bfloat16, 2>),
                               dim3((N + 7) >> 3), dim3(256), 0, stream, X, W, Y, N, K, sconv_w, sconv_state);
        }
        return;
    }
    if (!has_wave64() && (K & 7) == 0 && N >= 512) {
        if (M == 1 && K >= 1024 && !sconv_w) {
            hipLaunchKernelGGL((bf16_gemv_m1_rpb_wave32_kernel<__hip_bfloat16, 256>),
                               dim3(N), dim3(256), 0, stream, X, W, Y, N, K);
            return;
        }
        if (M == 1 && K <= 4096) {
            if (N >= 8192) {
                hipLaunchKernelGGL((bf16_gemv_m1_nt_lds_wave32_kernel<__hip_bfloat16, 4>),
                                   dim3((N + 31) >> 5), dim3(256), 0, stream, X, W, Y, N, K, sconv_w, sconv_state);
            } else {
                hipLaunchKernelGGL((bf16_gemv_m1_nt_lds_wave32_kernel<__hip_bfloat16, 2>),
                                   dim3((N + 15) >> 4), dim3(256), 0, stream, X, W, Y, N, K, sconv_w, sconv_state);
            }
            return;
        }
        if (M >= 2 && M <= 8 && K >= 1024) {
            if (M <= 4) {
                hipLaunchKernelGGL((bf16_gemv_mb_rpb_wave32_kernel<__hip_bfloat16, 4, 256>),
                                   dim3(N), dim3(256), 0, stream, X, W, Y, M, N, K);
            } else {
                hipLaunchKernelGGL((bf16_gemv_mb_rpb_wave32_kernel<__hip_bfloat16, 8, 256>),
                                   dim3(N), dim3(256), 0, stream, X, W, Y, M, N, K);
            }
            return;
        }
        if (M >= 2 && M <= 8 && M * (K >> 3) <= 2048) {
            dim3 grid((N + 7) >> 3);
            if (M <= 4) {
                hipLaunchKernelGGL((bf16_gemv_mb_nt_lds_wave32_kernel<__hip_bfloat16, 4>),
                                   grid, dim3(256), 0, stream, X, W, Y, M, N, K);
            } else {
                hipLaunchKernelGGL((bf16_gemv_mb_nt_lds_wave32_kernel<__hip_bfloat16, 8>),
                                   grid, dim3(256), 0, stream, X, W, Y, M, N, K);
            }
            return;
        }
    }
    int ws = has_wave64() ? 64 : 32;
    int nwarps = (N <= 256) ? 1 : (256 / ws);
    dim3 grid((N + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<__hip_bfloat16, 1>), grid, block, 0, stream, X, W, Y, 1, N, K, sconv_w, sconv_state);
    } else if (M <= 4) {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<__hip_bfloat16, 4>), grid, block, 0, stream, X, W, Y, M, N, K, nullptr, nullptr);
    } else {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<__hip_bfloat16, 8>), grid, block, 0, stream, X, W, Y, M, N, K, nullptr, nullptr);
    }
}

template <int NR>
__global__ void bf16_gemv_dual_m1_nt_lds_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W1, __hip_bfloat16* __restrict__ Y1, int N1,
    const __hip_bfloat16* __restrict__ W2, __hip_bfloat16* __restrict__ Y2, int N2,
    int K)
{
    __shared__ uint4 s_x[512];
    int K8 = K >> 3;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(X)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int base = (blockIdx.x * (blockDim.x >> 6) + wid) * NR;
    int Ntot = N1 + N2;
    if (base >= Ntot) return;

    f32x2_t acc2[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc2[r] = {0.f, 0.f};

    for (int i = lane; i < K8; i += 64) {
        uint4 xv = s_x[i];
        f32x2_t x0 = bf16x2_u32_to_vec2(xv.x);
        f32x2_t x1 = bf16x2_u32_to_vec2(xv.y);
        f32x2_t x2 = bf16x2_u32_to_vec2(xv.z);
        f32x2_t x3 = bf16x2_u32_to_vec2(xv.w);
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int g = base + r;
            if (g < Ntot) {
                const __hip_bfloat16* W = (g < N1) ? W1 : W2;
                int row = (g < N1) ? g : (g - N1);
                u32x4_t wv = __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(W + (int64_t)row * K) + i);
                acc2[r] += bf16x2_u32_to_vec2(wv[0]) * x0
                         + bf16x2_u32_to_vec2(wv[1]) * x1
                         + bf16x2_u32_to_vec2(wv[2]) * x2
                         + bf16x2_u32_to_vec2(wv[3]) * x3;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int g = base + r;
        if (g < Ntot) {
            float v = warp_reduce_sum(acc2[r][0] + acc2[r][1]);
            if (lane == 0) {
                if (g < N1) Y1[g] = __float2bfloat16(v);
                else Y2[g - N1] = __float2bfloat16(v);
            }
        }
    }
}

template <int BM>
__global__ void bf16_gemv_dual_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ W1, __hip_bfloat16* __restrict__ Y1, int N1,
    const __hip_bfloat16* __restrict__ W2, __hip_bfloat16* __restrict__ Y2, int N2,
    int M, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int g_row = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (g_row >= N1 + N2) return;

    bool is2 = (g_row >= N1);
    int row = is2 ? (g_row - N1) : g_row;
    const __hip_bfloat16* W = is2 ? W2 : W1;
    __hip_bfloat16* Y = is2 ? Y2 : Y1;
    int N = is2 ? N2 : N1;

    int K8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    f32x2_t acc2[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc2[m] = {0.0f, 0.0f};

    for (int i = lane; i < K8; i += warpSize) {
        uint4 wv = w8[i];
        f32x2_t w0 = bf16x2_u32_to_vec2(wv.x);
        f32x2_t w1 = bf16x2_u32_to_vec2(wv.y);
        f32x2_t w2 = bf16x2_u32_to_vec2(wv.z);
        f32x2_t w3 = bf16x2_u32_to_vec2(wv.w);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (int64_t)m * K)[i];
                f32x2_t s = acc2[m];
                s += w0 * bf16x2_u32_to_vec2(xv.x);
                s += w1 * bf16x2_u32_to_vec2(xv.y);
                s += w2 * bf16x2_u32_to_vec2(xv.z);
                s += w3 * bf16x2_u32_to_vec2(xv.w);
                acc2[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc2[m][0] + acc2[m][1]);
            if (lane == 0) Y[(int64_t)m * N + row] = __float2bfloat16(v);
        }
    }
}

void launch_bf16_gemv_dual(
    const __hip_bfloat16* X,
    const __hip_bfloat16* W1, __hip_bfloat16* Y1, int N1,
    const __hip_bfloat16* W2, __hip_bfloat16* Y2, int N2,
    int M, int K, hipStream_t stream)
{
    if (M == 1 && has_wave64() && (K & 7) == 0 && K <= 4096) {
        int Ntot = N1 + N2;
        if (Ntot >= 8192) {
            hipLaunchKernelGGL((bf16_gemv_dual_m1_nt_lds_wave64_kernel<4>), dim3((Ntot + 15) >> 4), dim3(256), 0, stream,
                               X, W1, Y1, N1, W2, Y2, N2, K);
        } else {
            hipLaunchKernelGGL((bf16_gemv_dual_m1_nt_lds_wave64_kernel<2>), dim3((Ntot + 7) >> 3), dim3(256), 0, stream,
                               X, W1, Y1, N1, W2, Y2, N2, K);
        }
        return;
    }
    int ws = has_wave64() ? 64 : 32;
    int nwarps = 256 / ws;
    dim3 grid((N1 + N2 + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((bf16_gemv_dual_wave64_kernel<1>), grid, block, 0, stream, X, W1, Y1, N1, W2, Y2, N2, 1, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((bf16_gemv_dual_wave64_kernel<4>), grid, block, 0, stream, X, W1, Y1, N1, W2, Y2, N2, M, K);
    } else {
        hipLaunchKernelGGL((bf16_gemv_dual_wave64_kernel<8>), grid, block, 0, stream, X, W1, Y1, N1, W2, Y2, N2, M, K);
    }
}

template <int NR>
__global__ void bf16_gemv_triple_m1_nt_lds_wave64_kernel(
    const __hip_bfloat16* __restrict__ X1, const __hip_bfloat16* __restrict__ W1, __hip_bfloat16* __restrict__ Y1, int N1,
    const __hip_bfloat16* __restrict__ X2, const __hip_bfloat16* __restrict__ W2, __hip_bfloat16* __restrict__ Y2, int N2,
    const __hip_bfloat16* __restrict__ X3, const __hip_bfloat16* __restrict__ W3, __hip_bfloat16* __restrict__ Y3, int N3,
    int K)
{
    __shared__ uint4 s_x1[384];
    __shared__ uint4 s_x2[384];
    __shared__ uint4 s_x3[384];
    int K8 = K >> 3;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        s_x1[i] = reinterpret_cast<const uint4*>(X1)[i];
        s_x2[i] = reinterpret_cast<const uint4*>(X2)[i];
        s_x3[i] = reinterpret_cast<const uint4*>(X3)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int base = (blockIdx.x * (blockDim.x >> 6) + wid) * NR;
    int N12 = N1 + N2;
    int Ntot = N12 + N3;
    if (base >= Ntot) return;

    f32x2_t acc2[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc2[r] = {0.f, 0.f};

    for (int i = lane; i < K8; i += 64) {
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int g = base + r;
            if (g < Ntot) {
                const uint4* sx;
                const __hip_bfloat16* W;
                int row;
                if (g < N1) { sx = s_x1; W = W1; row = g; }
                else if (g < N12) { sx = s_x2; W = W2; row = g - N1; }
                else { sx = s_x3; W = W3; row = g - N12; }
                uint4 xv = sx[i];
                u32x4_t wv = __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(W + (int64_t)row * K) + i);
                acc2[r] += bf16x2_u32_to_vec2(wv[0]) * bf16x2_u32_to_vec2(xv.x)
                         + bf16x2_u32_to_vec2(wv[1]) * bf16x2_u32_to_vec2(xv.y)
                         + bf16x2_u32_to_vec2(wv[2]) * bf16x2_u32_to_vec2(xv.z)
                         + bf16x2_u32_to_vec2(wv[3]) * bf16x2_u32_to_vec2(xv.w);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int g = base + r;
        if (g < Ntot) {
            float v = warp_reduce_sum(acc2[r][0] + acc2[r][1]);
            if (lane == 0) {
                if (g < N1) Y1[g] = __float2bfloat16(v);
                else if (g < N12) Y2[g - N1] = __float2bfloat16(v);
                else Y3[g - N12] = __float2bfloat16(v);
            }
        }
    }
}

template <int BM>
__global__ void bf16_gemv_triple_wave64_kernel(
    const __hip_bfloat16* __restrict__ X1, const __hip_bfloat16* __restrict__ W1, __hip_bfloat16* __restrict__ Y1, int N1,
    const __hip_bfloat16* __restrict__ X2, const __hip_bfloat16* __restrict__ W2, __hip_bfloat16* __restrict__ Y2, int N2,
    const __hip_bfloat16* __restrict__ X3, const __hip_bfloat16* __restrict__ W3, __hip_bfloat16* __restrict__ Y3, int N3,
    int M, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int g_row = blockIdx.x * (blockDim.x / warpSize) + wid;
    int N12 = N1 + N2;
    if (g_row >= N12 + N3) return;

    const __hip_bfloat16* X;
    const __hip_bfloat16* W;
    __hip_bfloat16* Y;
    int N, row;
    if (g_row < N1) {
        X = X1; W = W1; Y = Y1; N = N1; row = g_row;
    } else if (g_row < N12) {
        X = X2; W = W2; Y = Y2; N = N2; row = g_row - N1;
    } else {
        X = X3; W = W3; Y = Y3; N = N3; row = g_row - N12;
    }

    int K8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    f32x2_t acc2[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc2[m] = {0.0f, 0.0f};

    for (int i = lane; i < K8; i += warpSize) {
        uint4 wv = w8[i];
        f32x2_t w0 = bf16x2_u32_to_vec2(wv.x);
        f32x2_t w1 = bf16x2_u32_to_vec2(wv.y);
        f32x2_t w2 = bf16x2_u32_to_vec2(wv.z);
        f32x2_t w3 = bf16x2_u32_to_vec2(wv.w);
        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (int64_t)m * K)[i];
                f32x2_t s = acc2[m];
                s += w0 * bf16x2_u32_to_vec2(xv.x);
                s += w1 * bf16x2_u32_to_vec2(xv.y);
                s += w2 * bf16x2_u32_to_vec2(xv.z);
                s += w3 * bf16x2_u32_to_vec2(xv.w);
                acc2[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc2[m][0] + acc2[m][1]);
            if (lane == 0) Y[(int64_t)m * N + row] = __float2bfloat16(v);
        }
    }
}

void launch_bf16_gemv_triple(
    const __hip_bfloat16* X1, const __hip_bfloat16* W1, __hip_bfloat16* Y1, int N1,
    const __hip_bfloat16* X2, const __hip_bfloat16* W2, __hip_bfloat16* Y2, int N2,
    const __hip_bfloat16* X3, const __hip_bfloat16* W3, __hip_bfloat16* Y3, int N3,
    int M, int K, hipStream_t stream)
{
    if (M == 1 && has_wave64() && (K & 7) == 0 && K <= 3072) {
        int Ntot = N1 + N2 + N3;
        if (Ntot >= 8192) {
            hipLaunchKernelGGL((bf16_gemv_triple_m1_nt_lds_wave64_kernel<4>), dim3((Ntot + 15) >> 4), dim3(256), 0, stream,
                               X1, W1, Y1, N1, X2, W2, Y2, N2, X3, W3, Y3, N3, K);
        } else {
            hipLaunchKernelGGL((bf16_gemv_triple_m1_nt_lds_wave64_kernel<2>), dim3((Ntot + 7) >> 3), dim3(256), 0, stream,
                               X1, W1, Y1, N1, X2, W2, Y2, N2, X3, W3, Y3, N3, K);
        }
        return;
    }
    int ws = has_wave64() ? 64 : 32;
    int nwarps = 256 / ws;
    dim3 grid((N1 + N2 + N3 + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((bf16_gemv_triple_wave64_kernel<1>), grid, block, 0, stream, X1, W1, Y1, N1, X2, W2, Y2, N2, X3, W3, Y3, N3, 1, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((bf16_gemv_triple_wave64_kernel<4>), grid, block, 0, stream, X1, W1, Y1, N1, X2, W2, Y2, N2, X3, W3, Y3, N3, M, K);
    } else {
        hipLaunchKernelGGL((bf16_gemv_triple_wave64_kernel<8>), grid, block, 0, stream, X1, W1, Y1, N1, X2, W2, Y2, N2, X3, W3, Y3, N3, M, K);
    }
}

void launch_bf16_gemv_fp32(
    const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y,
    int M, int N, int K, hipStream_t stream)
{
    if (M == 1 && has_wave64() && (K & 7) == 0 && K <= 4096 && N >= 512) {
        if (N >= 8192) {
            hipLaunchKernelGGL((bf16_gemv_m1_nt_lds_wave64_kernel<float, 4>),
                               dim3((N + 15) >> 4), dim3(256), 0, stream, X, W, Y, N, K, nullptr, nullptr);
        } else {
            hipLaunchKernelGGL((bf16_gemv_m1_nt_lds_wave64_kernel<float, 2>),
                               dim3((N + 7) >> 3), dim3(256), 0, stream, X, W, Y, N, K, nullptr, nullptr);
        }
        return;
    }
    if (!has_wave64() && (K & 7) == 0 && N >= 512) {
        if (M == 1 && K >= 1024) {
            hipLaunchKernelGGL((bf16_gemv_m1_rpb_wave32_kernel<float, 256>),
                               dim3(N), dim3(256), 0, stream, X, W, Y, N, K);
            return;
        }
        if (M == 1 && K <= 4096) {
            if (N >= 8192) {
                hipLaunchKernelGGL((bf16_gemv_m1_nt_lds_wave32_kernel<float, 4>),
                                   dim3((N + 31) >> 5), dim3(256), 0, stream, X, W, Y, N, K, nullptr, nullptr);
            } else {
                hipLaunchKernelGGL((bf16_gemv_m1_nt_lds_wave32_kernel<float, 2>),
                                   dim3((N + 15) >> 4), dim3(256), 0, stream, X, W, Y, N, K, nullptr, nullptr);
            }
            return;
        }
        if (M >= 2 && M <= 8 && M * (K >> 3) <= 2048) {
            dim3 grid((N + 7) >> 3);
            if (M <= 4) {
                hipLaunchKernelGGL((bf16_gemv_mb_nt_lds_wave32_kernel<float, 4>),
                                   grid, dim3(256), 0, stream, X, W, Y, M, N, K);
            } else {
                hipLaunchKernelGGL((bf16_gemv_mb_nt_lds_wave32_kernel<float, 8>),
                                   grid, dim3(256), 0, stream, X, W, Y, M, N, K);
            }
            return;
        }
    }
    int ws = has_wave64() ? 64 : 32;
    int nwarps = (N <= 256) ? 1 : (256 / ws);
    dim3 grid((N + nwarps - 1) / nwarps);
    dim3 block(nwarps * ws);
    if (M == 1) {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<float, 1>), grid, block, 0, stream, X, W, Y, 1, N, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<float, 4>), grid, block, 0, stream, X, W, Y, M, N, K);
    } else {
        hipLaunchKernelGGL((bf16_gemv_wave64_kernel<float, 8>), grid, block, 0, stream, X, W, Y, M, N, K);
    }
}

__device__ __forceinline__ uint8_t f32_to_e2m1(float x) {
    uint8_t sign = (x < 0.0f) ? 8u : 0u;
    float ax = fabsf(x);
    uint8_t mag = 0u;
    if (ax >= 5.0f) mag = 7u;
    else if (ax >= 3.5f) mag = 6u;
    else if (ax >= 2.5f) mag = 5u;
    else if (ax >= 1.75f) mag = 4u;
    else if (ax >= 1.25f) mag = 3u;
    else if (ax >= 0.75f) mag = 2u;
    else if (ax >= 0.25f) mag = 1u;
    return sign | mag;
}

__global__ void quantize_bf16_to_nvfp4_kernel(
    const __hip_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_fp4,
    uint8_t* __restrict__ W_sc,
    int N, int K)
{
    int64_t scale_K = K >> 4;
    int64_t blk_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blks = (int64_t)N * scale_K;
    if (blk_idx >= total_blks) return;
    int64_t row = blk_idx / scale_K;
    int64_t blk = blk_idx - row * scale_K;

    const __hip_bfloat16* src = W_bf16 + row * K + blk * 16;
    float vals[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = __bfloat162float(src[i]);
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    uint8_t sc_byte = f32_to_e4m3(amax * (1.0f / 6.0f));
    float sc = e4m3_to_f32(sc_byte);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    W_sc[blk_idx] = sc_byte;

    uint8_t* dst = W_fp4 + (row * (K >> 1) + blk * 8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = f32_to_e2m1(vals[i * 2] * inv_sc);
        uint8_t hi = f32_to_e2m1(vals[i * 2 + 1] * inv_sc);
        dst[i] = (uint8_t)(lo | (hi << 4));
    }
}

void launch_quantize_bf16_to_nvfp4(
    const __hip_bfloat16* W_bf16, uint8_t* W_fp4, uint8_t* W_sc,
    int N, int K, hipStream_t stream)
{
    int64_t total_blks = (int64_t)N * (K >> 4);
    hipLaunchKernelGGL(quantize_bf16_to_nvfp4_kernel, dim3((unsigned)((total_blks + 255) / 256)), dim3(256), 0, stream,
                       W_bf16, W_fp4, W_sc, N, K);
}

template <typename OutT, int BM>
__global__ void nvfp4_gemv_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    OutT* __restrict__ Y,
    int M, int N, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr,
    float global_scale = 1.0f)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int row = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (row >= N) return;

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    const uint2* wp2 = reinterpret_cast<const uint2*>(W_fp4 + (int64_t)row * half_K);
    const uint8_t* sp = W_sc + (int64_t)row * scale_K;

    f32x2_t acc2[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc2[m] = {0.0f, 0.0f};

    for (int blk = lane; blk < scale_K; blk += warpSize) {
        float bs = e4m3_to_f32(sp[blk]);
        uint2 wv = wp2[blk];
        f32x2_t w0 = e2m1x2_scaled_from_u32<0>(wv.x, bs);
        f32x2_t w1 = e2m1x2_scaled_from_u32<1>(wv.x, bs);
        f32x2_t w2 = e2m1x2_scaled_from_u32<2>(wv.x, bs);
        f32x2_t w3 = e2m1x2_scaled_from_u32<3>(wv.x, bs);
        f32x2_t w4 = e2m1x2_scaled_from_u32<0>(wv.y, bs);
        f32x2_t w5 = e2m1x2_scaled_from_u32<1>(wv.y, bs);
        f32x2_t w6 = e2m1x2_scaled_from_u32<2>(wv.y, bs);
        f32x2_t w7 = e2m1x2_scaled_from_u32<3>(wv.y, bs);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                const uint4* x8 = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
                uint4 xa = x8[blk * 2];
                uint4 xb = x8[blk * 2 + 1];
                f32x2_t s = acc2[m];
                s += w0 * bf16x2_u32_to_vec2(xa.x);
                s += w1 * bf16x2_u32_to_vec2(xa.y);
                s += w2 * bf16x2_u32_to_vec2(xa.z);
                s += w3 * bf16x2_u32_to_vec2(xa.w);
                s += w4 * bf16x2_u32_to_vec2(xb.x);
                s += w5 * bf16x2_u32_to_vec2(xb.y);
                s += w6 * bf16x2_u32_to_vec2(xb.z);
                s += w7 * bf16x2_u32_to_vec2(xb.w);
                acc2[m] = s;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc2[m][0] + acc2[m][1]) * global_scale;
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) {
                    if constexpr (BM == 1) {
                        if (sconv_w && sconv_state) {
                            float xt = __bfloat162float(__float2bfloat16(v));
                            float s0 = __bfloat162float(sconv_state[0 * N + row]);
                            float s1 = __bfloat162float(sconv_state[1 * N + row]);
                            float s2 = __bfloat162float(sconv_state[2 * N + row]);
                            float y = (__bfloat162float(sconv_w[row * 4 + 0]) * s0 +
                                       __bfloat162float(sconv_w[row * 4 + 1]) * s1 +
                                       __bfloat162float(sconv_w[row * 4 + 2]) * s2 +
                                       __bfloat162float(sconv_w[row * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                            sconv_state[0 * N + row] = __float2bfloat16(s1);
                            sconv_state[1 * N + row] = __float2bfloat16(s2);
                            sconv_state[2 * N + row] = __float2bfloat16(xt);
                            Y[row] = __float2bfloat16(y);
                            continue;
                        }
                    }
                    Y[(int64_t)m * N + row] = __float2bfloat16(v);
                } else {
                    Y[(int64_t)m * N + row] = v;
                }
            }
        }
    }
}

__device__ __forceinline__ f32x2_t nvfp4_dot16_blk(u32x2_t wv, uint4 xa, uint4 xb, float bs) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
    defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    auto dot8 = [&](uint32_t w, uint4 xv, f32x2_t& acc) {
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
        const f32x2_t fx0 = bf16x2_u32_to_vec2(xv.x);
        const f32x2_t fx1 = bf16x2_u32_to_vec2(xv.y);
        const f32x2_t fx2 = bf16x2_u32_to_vec2(xv.z);
        const f32x2_t fx3 = bf16x2_u32_to_vec2(xv.w);
        const f32x2_t fe01 = bf16x2_u32_to_vec2(e01);
        const f32x2_t fo01 = bf16x2_u32_to_vec2(o01);
        const f32x2_t fe23 = bf16x2_u32_to_vec2(e23);
        const f32x2_t fo23 = bf16x2_u32_to_vec2(o23);
        acc[0] = fmaf(fx0[0], fe01[0], acc[0]);
        acc[1] = fmaf(fx0[1], fo01[0], acc[1]);
        acc[0] = fmaf(fx1[0], fe01[1], acc[0]);
        acc[1] = fmaf(fx1[1], fo01[1], acc[1]);
        acc[0] = fmaf(fx2[0], fe23[0], acc[0]);
        acc[1] = fmaf(fx2[1], fo23[0], acc[1]);
        acc[0] = fmaf(fx3[0], fe23[1], acc[0]);
        acc[1] = fmaf(fx3[1], fo23[1], acc[1]);
    };
    f32x2_t s = {0.0f, 0.0f};
    dot8(wv[0], xa, s);
    dot8(wv[1], xb, s);
    return f32x2_t{s[0] * bs, s[1] * bs};
#else
    f32x2_t s = e2m1x2_scaled_from_u32<0>(wv[0], bs) * bf16x2_u32_to_vec2(xa.x)
              + e2m1x2_scaled_from_u32<1>(wv[0], bs) * bf16x2_u32_to_vec2(xa.y)
              + e2m1x2_scaled_from_u32<2>(wv[0], bs) * bf16x2_u32_to_vec2(xa.z)
              + e2m1x2_scaled_from_u32<3>(wv[0], bs) * bf16x2_u32_to_vec2(xa.w)
              + e2m1x2_scaled_from_u32<0>(wv[1], bs) * bf16x2_u32_to_vec2(xb.x)
              + e2m1x2_scaled_from_u32<1>(wv[1], bs) * bf16x2_u32_to_vec2(xb.y)
              + e2m1x2_scaled_from_u32<2>(wv[1], bs) * bf16x2_u32_to_vec2(xb.z)
              + e2m1x2_scaled_from_u32<3>(wv[1], bs) * bf16x2_u32_to_vec2(xb.w);
    return s;
#endif
}

template <typename OutT, int NR>
__global__ void nvfp4_gemv_m1_nt_lds_wave32_kernel(
    const __hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    OutT* __restrict__ Y,
    int N, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr,
    float global_scale = 1.0f)
{
    __shared__ uint4 s_x[512];
    int K8 = K >> 3;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(X)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base_row = (blockIdx.x * (blockDim.x >> 5) + wid) * NR;
    if (base_row >= N) return;

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    f32x2_t acc2[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc2[r] = {0.f, 0.f};

    for (int blk = lane; blk < scale_K; blk += 32) {
        uint4 xa = s_x[blk * 2];
        uint4 xb = s_x[blk * 2 + 1];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int row = base_row + r;
            if (row < N) {
                uint8_t sb = __builtin_nontemporal_load(W_sc + (int64_t)row * scale_K + blk);
                u32x2_t wv = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(W_fp4 + (int64_t)row * half_K) + blk);
                acc2[r] += nvfp4_dot16_blk(wv, xa, xb, e4m3_to_f32(sb));
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = base_row + r;
        if (row < N) {
            float v = warp_reduce_sum(acc2[r][0] + acc2[r][1]) * global_scale;
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) {
                    if (sconv_w && sconv_state) {
                        float xt = __bfloat162float(__float2bfloat16(v));
                        float s0 = __bfloat162float(sconv_state[0 * N + row]);
                        float s1 = __bfloat162float(sconv_state[1 * N + row]);
                        float s2 = __bfloat162float(sconv_state[2 * N + row]);
                        float y = (__bfloat162float(sconv_w[row * 4 + 0]) * s0 +
                                   __bfloat162float(sconv_w[row * 4 + 1]) * s1 +
                                   __bfloat162float(sconv_w[row * 4 + 2]) * s2 +
                                   __bfloat162float(sconv_w[row * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                        sconv_state[0 * N + row] = __float2bfloat16(s1);
                        sconv_state[1 * N + row] = __float2bfloat16(s2);
                        sconv_state[2 * N + row] = __float2bfloat16(xt);
                        Y[row] = __float2bfloat16(y);
                        continue;
                    }
                    Y[row] = __float2bfloat16(v);
                } else {
                    Y[row] = v;
                }
            }
        }
    }
}

__device__ __forceinline__ void nvfp4_unpack16_blk(u32x2_t wv, float bs, f32x2_t out[8]) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx11_generic__) || \
    defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__)
    constexpr uint32_t lo0 = 0xC0800000u;
    constexpr uint32_t lo1 = 0xC0804000u;
    constexpr uint32_t hi0 = 0x3F3F3F00u;
    constexpr uint32_t hi1 = 0x40404040u;
    auto unpack8 = [&](uint32_t w, f32x2_t* dst) {
        const uint32_t even = w & 0x07070707u;
        const uint32_t odd  = (w >> 4) & 0x07070707u;
        const uint32_t le = __builtin_amdgcn_perm(lo1, lo0, even);
        const uint32_t lo = __builtin_amdgcn_perm(lo1, lo0, odd);
        const uint32_t he = __builtin_amdgcn_perm(hi1, hi0, even) ^ ((w << 4) & 0x80808080u);
        const uint32_t ho = __builtin_amdgcn_perm(hi1, hi0, odd) ^ (w & 0x80808080u);
        const f32x2_t fe01 = bf16x2_u32_to_vec2(__builtin_amdgcn_perm(he, le, 0x05010400u));
        const f32x2_t fo01 = bf16x2_u32_to_vec2(__builtin_amdgcn_perm(ho, lo, 0x05010400u));
        const f32x2_t fe23 = bf16x2_u32_to_vec2(__builtin_amdgcn_perm(he, le, 0x07030602u));
        const f32x2_t fo23 = bf16x2_u32_to_vec2(__builtin_amdgcn_perm(ho, lo, 0x07030602u));
        dst[0] = f32x2_t{fe01[0] * bs, fo01[0] * bs};
        dst[1] = f32x2_t{fe01[1] * bs, fo01[1] * bs};
        dst[2] = f32x2_t{fe23[0] * bs, fo23[0] * bs};
        dst[3] = f32x2_t{fe23[1] * bs, fo23[1] * bs};
    };
    unpack8(wv[0], out);
    unpack8(wv[1], out + 4);
#else
    out[0] = e2m1x2_scaled_from_u32<0>(wv[0], bs);
    out[1] = e2m1x2_scaled_from_u32<1>(wv[0], bs);
    out[2] = e2m1x2_scaled_from_u32<2>(wv[0], bs);
    out[3] = e2m1x2_scaled_from_u32<3>(wv[0], bs);
    out[4] = e2m1x2_scaled_from_u32<0>(wv[1], bs);
    out[5] = e2m1x2_scaled_from_u32<1>(wv[1], bs);
    out[6] = e2m1x2_scaled_from_u32<2>(wv[1], bs);
    out[7] = e2m1x2_scaled_from_u32<3>(wv[1], bs);
#endif
}

template <typename OutT, int BM, int NR = 2>
__global__ void nvfp4_gemv_mb_nt_lds_wave32_kernel(
    const __hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    OutT* __restrict__ Y,
    int M, int N, int K,
    float global_scale = 1.0f)
{
    __shared__ uint4 s_x[2048];
    const int K8 = K >> 3;
    const int max_k8_tile = (2048 / BM) & ~3;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int base_row = (blockIdx.x * (blockDim.x >> 5) + wid) * NR;

    const int64_t half_K = K >> 1;
    const int64_t scale_K = K >> 4;

    f32x2_t acc2[NR][BM];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc2[r][m] = {0.0f, 0.0f};
    }

    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    for (int k8_0 = 0; k8_0 < K8; k8_0 += max_k8_tile) {
        const int tile_k8 = (k8_0 + max_k8_tile <= K8) ? max_k8_tile : (K8 - k8_0);
        const int total_x = M * tile_k8;
        if (k8_0 > 0) __syncthreads();
        for (int i = threadIdx.x; i < total_x; i += blockDim.x) {
            int m = i / tile_k8;
            int k8 = i - m * tile_k8;
            s_x[i] = x4[(size_t)m * K8 + k8_0 + k8];
        }
        __syncthreads();

        if (base_row < N) {
            const int blk_0 = k8_0 >> 1;
            const int tile_blks = tile_k8 >> 1;
            for (int lb = lane; lb < tile_blks; lb += 32) {
                const int blk = blk_0 + lb;
                uint4 xa[BM], xb[BM];
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < M) {
                        xa[m] = s_x[m * tile_k8 + lb * 2];
                        xb[m] = s_x[m * tile_k8 + lb * 2 + 1];
                    }
                }
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    const int row = base_row + r;
                    if (row < N) {
                        float bs = e4m3_to_f32(__builtin_nontemporal_load(W_sc + (int64_t)row * scale_K + blk));
                        u32x2_t wv = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(W_fp4 + (int64_t)row * half_K) + blk);
                        f32x2_t w[8];
                        nvfp4_unpack16_blk(wv, bs, w);
                        #pragma unroll
                        for (int m = 0; m < BM; ++m) {
                            if (m < M) {
                                f32x2_t s = acc2[r][m];
                                s += w[0] * bf16x2_u32_to_vec2(xa[m].x);
                                s += w[1] * bf16x2_u32_to_vec2(xa[m].y);
                                s += w[2] * bf16x2_u32_to_vec2(xa[m].z);
                                s += w[3] * bf16x2_u32_to_vec2(xa[m].w);
                                s += w[4] * bf16x2_u32_to_vec2(xb[m].x);
                                s += w[5] * bf16x2_u32_to_vec2(xb[m].y);
                                s += w[6] * bf16x2_u32_to_vec2(xb[m].z);
                                s += w[7] * bf16x2_u32_to_vec2(xb[m].w);
                                acc2[r][m] = s;
                            }
                        }
                    }
                }
            }
        }
    }

    if (base_row >= N) return;
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int row = base_row + r;
        if (row < N) {
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < M) {
                    float v = warp_reduce_sum(acc2[r][m][0] + acc2[r][m][1]) * global_scale;
                    if (lane == 0) {
                        if constexpr (sizeof(OutT) == 2) {
                            Y[(int64_t)m * N + row] = __float2bfloat16(v);
                        } else {
                            Y[(int64_t)m * N + row] = v;
                        }
                    }
                }
            }
        }
    }
}

template <typename OutT, int NR>
__global__ void nvfp4_gemv_m1_nt_lds_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_fp4,
    const uint8_t* __restrict__ W_sc,
    OutT* __restrict__ Y,
    int N, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr,
    float global_scale = 1.0f)
{
    __shared__ uint4 s_x[512];
    int K8 = K >> 3;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(X)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int base_row = (blockIdx.x * (blockDim.x >> 6) + wid) * NR;
    if (base_row >= N) return;

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    f32x2_t acc2[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc2[r] = {0.f, 0.f};

    for (int blk = lane; blk < scale_K; blk += 64) {
        uint4 xa = s_x[blk * 2];
        uint4 xb = s_x[blk * 2 + 1];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int row = base_row + r;
            if (row < N) {
                uint8_t sb = __builtin_nontemporal_load(W_sc + (int64_t)row * scale_K + blk);
                u32x2_t wv = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(W_fp4 + (int64_t)row * half_K) + blk);
                acc2[r] += nvfp4_dot16_blk(wv, xa, xb, e4m3_to_f32(sb));
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int row = base_row + r;
        if (row < N) {
            float v = warp_reduce_sum(acc2[r][0] + acc2[r][1]) * global_scale;
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 2) {
                    if (sconv_w && sconv_state) {
                        float xt = __bfloat162float(__float2bfloat16(v));
                        float s0 = __bfloat162float(sconv_state[0 * N + row]);
                        float s1 = __bfloat162float(sconv_state[1 * N + row]);
                        float s2 = __bfloat162float(sconv_state[2 * N + row]);
                        float y = (__bfloat162float(sconv_w[row * 4 + 0]) * s0 +
                                   __bfloat162float(sconv_w[row * 4 + 1]) * s1 +
                                   __bfloat162float(sconv_w[row * 4 + 2]) * s2 +
                                   __bfloat162float(sconv_w[row * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                        sconv_state[0 * N + row] = __float2bfloat16(s1);
                        sconv_state[1 * N + row] = __float2bfloat16(s2);
                        sconv_state[2 * N + row] = __float2bfloat16(xt);
                        Y[row] = __float2bfloat16(y);
                        continue;
                    }
                    Y[row] = __float2bfloat16(v);
                } else {
                    Y[row] = v;
                }
            }
        }
    }
}

void launch_nvfp4_gemv(
    const __hip_bfloat16* X, const uint8_t* W_fp4, const uint8_t* W_sc,
    __hip_bfloat16* Y, int M, int N, int K, hipStream_t stream,
    const __hip_bfloat16* sconv_w, __hip_bfloat16* sconv_state,
    float global_scale)
{
    if (M == 1 && has_wave64() && (K & 15) == 0 && K <= 4096 && N >= 512) {
        if (N >= 8192) {
            hipLaunchKernelGGL((nvfp4_gemv_m1_nt_lds_wave64_kernel<__hip_bfloat16, 4>),
                               dim3((N + 15) >> 4), dim3(256), 0, stream, X, W_fp4, W_sc, Y, N, K, sconv_w, sconv_state, global_scale);
        } else {
            hipLaunchKernelGGL((nvfp4_gemv_m1_nt_lds_wave64_kernel<__hip_bfloat16, 2>),
                               dim3((N + 7) >> 3), dim3(256), 0, stream, X, W_fp4, W_sc, Y, N, K, sconv_w, sconv_state, global_scale);
        }
        return;
    }
    if (!has_wave64() && (K & 15) == 0 && N >= 512) {
        if (M == 1 && K <= 4096) {
            if (N >= 8192) {
                hipLaunchKernelGGL((nvfp4_gemv_m1_nt_lds_wave32_kernel<__hip_bfloat16, 4>),
                                   dim3((N + 31) >> 5), dim3(256), 0, stream, X, W_fp4, W_sc, Y, N, K, sconv_w, sconv_state, global_scale);
            } else {
                hipLaunchKernelGGL((nvfp4_gemv_m1_nt_lds_wave32_kernel<__hip_bfloat16, 2>),
                                   dim3((N + 15) >> 4), dim3(256), 0, stream, X, W_fp4, W_sc, Y, N, K, sconv_w, sconv_state, global_scale);
            }
            return;
        }
        if (M >= 2 && M <= 8) {
            if (M <= 4) {
                hipLaunchKernelGGL((nvfp4_gemv_mb_nt_lds_wave32_kernel<__hip_bfloat16, 4, 2>),
                                   dim3((N + 15) >> 4), dim3(256), 0, stream, X, W_fp4, W_sc, Y, M, N, K, global_scale);
            } else {
                hipLaunchKernelGGL((nvfp4_gemv_mb_nt_lds_wave32_kernel<__hip_bfloat16, 8, 2>),
                                   dim3((N + 15) >> 4), dim3(256), 0, stream, X, W_fp4, W_sc, Y, M, N, K, global_scale);
            }
            return;
        }
    }
    int nwarps = has_wave64() ? 4 : 8;
    dim3 grid((N + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<__hip_bfloat16, 1>), grid, block, 0, stream, X, W_fp4, W_sc, Y, 1, N, K, sconv_w, sconv_state, global_scale);
    } else if (M <= 4) {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<__hip_bfloat16, 4>), grid, block, 0, stream, X, W_fp4, W_sc, Y, M, N, K, nullptr, nullptr, global_scale);
    } else {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<__hip_bfloat16, 8>), grid, block, 0, stream, X, W_fp4, W_sc, Y, M, N, K, nullptr, nullptr, global_scale);
    }
}

template <int NR>
__global__ void nvfp4_gemv_dual_m1_nt_lds_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W1_fp4, const uint8_t* __restrict__ W1_sc, __hip_bfloat16* __restrict__ Y1, int N1,
    const uint8_t* __restrict__ W2_fp4, const uint8_t* __restrict__ W2_sc, __hip_bfloat16* __restrict__ Y2, int N2,
    int K)
{
    __shared__ uint4 s_x[512];
    int K8 = K >> 3;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(X)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int base = (blockIdx.x * (blockDim.x >> 6) + wid) * NR;
    int Ntot = N1 + N2;
    if (base >= Ntot) return;

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    f32x2_t acc2[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc2[r] = {0.f, 0.f};

    for (int blk = lane; blk < scale_K; blk += 64) {
        uint4 xa = s_x[blk * 2];
        uint4 xb = s_x[blk * 2 + 1];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int g = base + r;
            if (g < Ntot) {
                const uint8_t* W_fp4 = (g < N1) ? W1_fp4 : W2_fp4;
                const uint8_t* W_sc = (g < N1) ? W1_sc : W2_sc;
                int row = (g < N1) ? g : (g - N1);
                uint8_t sb = __builtin_nontemporal_load(W_sc + (int64_t)row * scale_K + blk);
                u32x2_t wv = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(W_fp4 + (int64_t)row * half_K) + blk);
                acc2[r] += nvfp4_dot16_blk(wv, xa, xb, e4m3_to_f32(sb));
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int g = base + r;
        if (g < Ntot) {
            float v = warp_reduce_sum(acc2[r][0] + acc2[r][1]);
            if (lane == 0) {
                if (g < N1) Y1[g] = __float2bfloat16(v);
                else Y2[g - N1] = __float2bfloat16(v);
            }
        }
    }
}

template <int BM>
__global__ void nvfp4_gemv_dual_wave64_kernel(
    const __hip_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W1_fp4, const uint8_t* __restrict__ W1_sc, __hip_bfloat16* __restrict__ Y1, int N1,
    const uint8_t* __restrict__ W2_fp4, const uint8_t* __restrict__ W2_sc, __hip_bfloat16* __restrict__ Y2, int N2,
    int M, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int g_row = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (g_row >= N1 + N2) return;

    bool is2 = (g_row >= N1);
    int row = is2 ? (g_row - N1) : g_row;
    const uint8_t* W_fp4 = is2 ? W2_fp4 : W1_fp4;
    const uint8_t* W_sc = is2 ? W2_sc : W1_sc;
    __hip_bfloat16* Y = is2 ? Y2 : Y1;
    int N = is2 ? N2 : N1;

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    const uint2* wp2 = reinterpret_cast<const uint2*>(W_fp4 + (int64_t)row * half_K);
    const uint8_t* sp = W_sc + (int64_t)row * scale_K;

    f32x2_t acc2[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc2[m] = {0.0f, 0.0f};

    for (int blk = lane; blk < scale_K; blk += warpSize) {
        float bs = e4m3_to_f32(sp[blk]);
        uint2 wv = wp2[blk];
        f32x2_t w0 = e2m1x2_scaled_from_u32<0>(wv.x, bs);
        f32x2_t w1 = e2m1x2_scaled_from_u32<1>(wv.x, bs);
        f32x2_t w2 = e2m1x2_scaled_from_u32<2>(wv.x, bs);
        f32x2_t w3 = e2m1x2_scaled_from_u32<3>(wv.x, bs);
        f32x2_t w4 = e2m1x2_scaled_from_u32<0>(wv.y, bs);
        f32x2_t w5 = e2m1x2_scaled_from_u32<1>(wv.y, bs);
        f32x2_t w6 = e2m1x2_scaled_from_u32<2>(wv.y, bs);
        f32x2_t w7 = e2m1x2_scaled_from_u32<3>(wv.y, bs);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                const uint4* x8 = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
                uint4 xa = x8[blk * 2];
                uint4 xb = x8[blk * 2 + 1];
                f32x2_t s = acc2[m];
                s += w0 * bf16x2_u32_to_vec2(xa.x);
                s += w1 * bf16x2_u32_to_vec2(xa.y);
                s += w2 * bf16x2_u32_to_vec2(xa.z);
                s += w3 * bf16x2_u32_to_vec2(xa.w);
                s += w4 * bf16x2_u32_to_vec2(xb.x);
                s += w5 * bf16x2_u32_to_vec2(xb.y);
                s += w6 * bf16x2_u32_to_vec2(xb.z);
                s += w7 * bf16x2_u32_to_vec2(xb.w);
                acc2[m] = s;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc2[m][0] + acc2[m][1]);
            if (lane == 0) {
                Y[(int64_t)m * N + row] = __float2bfloat16(v);
            }
        }
    }
}

void launch_nvfp4_gemv_dual(
    const __hip_bfloat16* X,
    const uint8_t* W1_fp4, const uint8_t* W1_sc, __hip_bfloat16* Y1, int N1,
    const uint8_t* W2_fp4, const uint8_t* W2_sc, __hip_bfloat16* Y2, int N2,
    int M, int K, hipStream_t stream)
{
    if (M == 1 && has_wave64() && (K & 15) == 0 && K <= 4096) {
        int Ntot = N1 + N2;
        if (Ntot >= 8192) {
            hipLaunchKernelGGL((nvfp4_gemv_dual_m1_nt_lds_wave64_kernel<4>), dim3((Ntot + 15) >> 4), dim3(256), 0, stream,
                               X, W1_fp4, W1_sc, Y1, N1, W2_fp4, W2_sc, Y2, N2, K);
        } else {
            hipLaunchKernelGGL((nvfp4_gemv_dual_m1_nt_lds_wave64_kernel<2>), dim3((Ntot + 7) >> 3), dim3(256), 0, stream,
                               X, W1_fp4, W1_sc, Y1, N1, W2_fp4, W2_sc, Y2, N2, K);
        }
        return;
    }
    int nwarps = has_wave64() ? 4 : 8;
    dim3 grid((N1 + N2 + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((nvfp4_gemv_dual_wave64_kernel<1>), grid, block, 0, stream,
                           X, W1_fp4, W1_sc, Y1, N1, W2_fp4, W2_sc, Y2, N2, 1, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((nvfp4_gemv_dual_wave64_kernel<4>), grid, block, 0, stream,
                           X, W1_fp4, W1_sc, Y1, N1, W2_fp4, W2_sc, Y2, N2, M, K);
    } else {
        hipLaunchKernelGGL((nvfp4_gemv_dual_wave64_kernel<8>), grid, block, 0, stream,
                           X, W1_fp4, W1_sc, Y1, N1, W2_fp4, W2_sc, Y2, N2, M, K);
    }
}

template <int NR>
__global__ void nvfp4_gemv_triple_m1_nt_lds_wave64_kernel(
    const __hip_bfloat16* __restrict__ X1, const uint8_t* __restrict__ W1_fp4, const uint8_t* __restrict__ W1_sc, __hip_bfloat16* __restrict__ Y1, int N1,
    const __hip_bfloat16* __restrict__ X2, const uint8_t* __restrict__ W2_fp4, const uint8_t* __restrict__ W2_sc, __hip_bfloat16* __restrict__ Y2, int N2,
    const __hip_bfloat16* __restrict__ X3, const uint8_t* __restrict__ W3_fp4, const uint8_t* __restrict__ W3_sc, __hip_bfloat16* __restrict__ Y3, int N3,
    int K)
{
    __shared__ uint4 s_x1[384];
    __shared__ uint4 s_x2[384];
    __shared__ uint4 s_x3[384];
    int K8 = K >> 3;
    for (int i = threadIdx.x; i < K8; i += blockDim.x) {
        s_x1[i] = reinterpret_cast<const uint4*>(X1)[i];
        s_x2[i] = reinterpret_cast<const uint4*>(X2)[i];
        s_x3[i] = reinterpret_cast<const uint4*>(X3)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int base = (blockIdx.x * (blockDim.x >> 6) + wid) * NR;
    int N12 = N1 + N2;
    int Ntot = N12 + N3;
    if (base >= Ntot) return;

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    f32x2_t acc2[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc2[r] = {0.f, 0.f};

    for (int blk = lane; blk < scale_K; blk += 64) {
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            int g = base + r;
            if (g < Ntot) {
                const uint4* sx;
                const uint8_t* W_fp4;
                const uint8_t* W_sc;
                int row;
                if (g < N1) { sx = s_x1; W_fp4 = W1_fp4; W_sc = W1_sc; row = g; }
                else if (g < N12) { sx = s_x2; W_fp4 = W2_fp4; W_sc = W2_sc; row = g - N1; }
                else { sx = s_x3; W_fp4 = W3_fp4; W_sc = W3_sc; row = g - N12; }
                uint8_t sb = __builtin_nontemporal_load(W_sc + (int64_t)row * scale_K + blk);
                u32x2_t wv = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(W_fp4 + (int64_t)row * half_K) + blk);
                acc2[r] += nvfp4_dot16_blk(wv, sx[blk * 2], sx[blk * 2 + 1], e4m3_to_f32(sb));
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        int g = base + r;
        if (g < Ntot) {
            float v = warp_reduce_sum(acc2[r][0] + acc2[r][1]);
            if (lane == 0) {
                if (g < N1) Y1[g] = __float2bfloat16(v);
                else if (g < N12) Y2[g - N1] = __float2bfloat16(v);
                else Y3[g - N12] = __float2bfloat16(v);
            }
        }
    }
}

template <int BM>
__global__ void nvfp4_gemv_triple_wave64_kernel(
    const __hip_bfloat16* __restrict__ X1, const uint8_t* __restrict__ W1_fp4, const uint8_t* __restrict__ W1_sc, __hip_bfloat16* __restrict__ Y1, int N1,
    const __hip_bfloat16* __restrict__ X2, const uint8_t* __restrict__ W2_fp4, const uint8_t* __restrict__ W2_sc, __hip_bfloat16* __restrict__ Y2, int N2,
    const __hip_bfloat16* __restrict__ X3, const uint8_t* __restrict__ W3_fp4, const uint8_t* __restrict__ W3_sc, __hip_bfloat16* __restrict__ Y3, int N3,
    int M, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int g_row = blockIdx.x * (blockDim.x / warpSize) + wid;
    int N12 = N1 + N2;
    if (g_row >= N12 + N3) return;

    const __hip_bfloat16* X;
    const uint8_t* W_fp4;
    const uint8_t* W_sc;
    __hip_bfloat16* Y;
    int N, row;
    if (g_row < N1) {
        X = X1; W_fp4 = W1_fp4; W_sc = W1_sc; Y = Y1; N = N1; row = g_row;
    } else if (g_row < N12) {
        X = X2; W_fp4 = W2_fp4; W_sc = W2_sc; Y = Y2; N = N2; row = g_row - N1;
    } else {
        X = X3; W_fp4 = W3_fp4; W_sc = W3_sc; Y = Y3; N = N3; row = g_row - N12;
    }

    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    const uint2* wp2 = reinterpret_cast<const uint2*>(W_fp4 + (int64_t)row * half_K);
    const uint8_t* sp = W_sc + (int64_t)row * scale_K;

    f32x2_t acc2[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc2[m] = {0.0f, 0.0f};

    for (int blk = lane; blk < scale_K; blk += warpSize) {
        float bs = e4m3_to_f32(sp[blk]);
        uint2 wv = wp2[blk];
        f32x2_t w0 = e2m1x2_scaled_from_u32<0>(wv.x, bs);
        f32x2_t w1 = e2m1x2_scaled_from_u32<1>(wv.x, bs);
        f32x2_t w2 = e2m1x2_scaled_from_u32<2>(wv.x, bs);
        f32x2_t w3 = e2m1x2_scaled_from_u32<3>(wv.x, bs);
        f32x2_t w4 = e2m1x2_scaled_from_u32<0>(wv.y, bs);
        f32x2_t w5 = e2m1x2_scaled_from_u32<1>(wv.y, bs);
        f32x2_t w6 = e2m1x2_scaled_from_u32<2>(wv.y, bs);
        f32x2_t w7 = e2m1x2_scaled_from_u32<3>(wv.y, bs);

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < M) {
                const uint4* x8 = reinterpret_cast<const uint4*>(X + (int64_t)m * K);
                uint4 xa = x8[blk * 2];
                uint4 xb = x8[blk * 2 + 1];
                f32x2_t s = acc2[m];
                s += w0 * bf16x2_u32_to_vec2(xa.x);
                s += w1 * bf16x2_u32_to_vec2(xa.y);
                s += w2 * bf16x2_u32_to_vec2(xa.z);
                s += w3 * bf16x2_u32_to_vec2(xa.w);
                s += w4 * bf16x2_u32_to_vec2(xb.x);
                s += w5 * bf16x2_u32_to_vec2(xb.y);
                s += w6 * bf16x2_u32_to_vec2(xb.z);
                s += w7 * bf16x2_u32_to_vec2(xb.w);
                acc2[m] = s;
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < M) {
            float v = warp_reduce_sum(acc2[m][0] + acc2[m][1]);
            if (lane == 0) {
                Y[(int64_t)m * N + row] = __float2bfloat16(v);
            }
        }
    }
}

void launch_nvfp4_gemv_triple(
    const __hip_bfloat16* X1, const uint8_t* W1_fp4, const uint8_t* W1_sc, __hip_bfloat16* Y1, int N1,
    const __hip_bfloat16* X2, const uint8_t* W2_fp4, const uint8_t* W2_sc, __hip_bfloat16* Y2, int N2,
    const __hip_bfloat16* X3, const uint8_t* W3_fp4, const uint8_t* W3_sc, __hip_bfloat16* Y3, int N3,
    int M, int K, hipStream_t stream)
{
    if (M == 1 && has_wave64() && (K & 15) == 0 && K <= 3072) {
        int Ntot = N1 + N2 + N3;
        if (Ntot >= 8192) {
            hipLaunchKernelGGL((nvfp4_gemv_triple_m1_nt_lds_wave64_kernel<4>), dim3((Ntot + 15) >> 4), dim3(256), 0, stream,
                               X1, W1_fp4, W1_sc, Y1, N1, X2, W2_fp4, W2_sc, Y2, N2, X3, W3_fp4, W3_sc, Y3, N3, K);
        } else {
            hipLaunchKernelGGL((nvfp4_gemv_triple_m1_nt_lds_wave64_kernel<2>), dim3((Ntot + 7) >> 3), dim3(256), 0, stream,
                               X1, W1_fp4, W1_sc, Y1, N1, X2, W2_fp4, W2_sc, Y2, N2, X3, W3_fp4, W3_sc, Y3, N3, K);
        }
        return;
    }
    int nwarps = has_wave64() ? 4 : 8;
    dim3 grid((N1 + N2 + N3 + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((nvfp4_gemv_triple_wave64_kernel<1>), grid, block, 0, stream,
                           X1, W1_fp4, W1_sc, Y1, N1, X2, W2_fp4, W2_sc, Y2, N2, X3, W3_fp4, W3_sc, Y3, N3, 1, K);
    } else if (M <= 4) {
        hipLaunchKernelGGL((nvfp4_gemv_triple_wave64_kernel<4>), grid, block, 0, stream,
                           X1, W1_fp4, W1_sc, Y1, N1, X2, W2_fp4, W2_sc, Y2, N2, X3, W3_fp4, W3_sc, Y3, N3, M, K);
    } else {
        hipLaunchKernelGGL((nvfp4_gemv_triple_wave64_kernel<8>), grid, block, 0, stream,
                           X1, W1_fp4, W1_sc, Y1, N1, X2, W2_fp4, W2_sc, Y2, N2, X3, W3_fp4, W3_sc, Y3, N3, M, K);
    }
}

void launch_nvfp4_gemv_fp32(
    const __hip_bfloat16* X, const uint8_t* W_fp4, const uint8_t* W_sc,
    float* Y, int M, int N, int K, hipStream_t stream,
    float global_scale)
{
    if (M == 1 && has_wave64() && (K & 15) == 0 && K <= 4096 && N >= 512) {
        if (N >= 8192) {
            hipLaunchKernelGGL((nvfp4_gemv_m1_nt_lds_wave64_kernel<float, 4>),
                               dim3((N + 15) >> 4), dim3(256), 0, stream, X, W_fp4, W_sc, Y, N, K, nullptr, nullptr, global_scale);
        } else {
            hipLaunchKernelGGL((nvfp4_gemv_m1_nt_lds_wave64_kernel<float, 2>),
                               dim3((N + 7) >> 3), dim3(256), 0, stream, X, W_fp4, W_sc, Y, N, K, nullptr, nullptr, global_scale);
        }
        return;
    }
    if (!has_wave64() && (K & 15) == 0 && N >= 512) {
        if (M == 1 && K <= 4096) {
            if (N >= 8192) {
                hipLaunchKernelGGL((nvfp4_gemv_m1_nt_lds_wave32_kernel<float, 4>),
                                   dim3((N + 31) >> 5), dim3(256), 0, stream, X, W_fp4, W_sc, Y, N, K, nullptr, nullptr, global_scale);
            } else {
                hipLaunchKernelGGL((nvfp4_gemv_m1_nt_lds_wave32_kernel<float, 2>),
                                   dim3((N + 15) >> 4), dim3(256), 0, stream, X, W_fp4, W_sc, Y, N, K, nullptr, nullptr, global_scale);
            }
            return;
        }
        if (M >= 2 && M <= 8 && M * (K >> 3) <= 2048) {
            dim3 grid((N + 7) >> 3);
            if (M <= 4) {
                hipLaunchKernelGGL((nvfp4_gemv_mb_nt_lds_wave32_kernel<float, 4>),
                                   grid, dim3(256), 0, stream, X, W_fp4, W_sc, Y, M, N, K, global_scale);
            } else {
                hipLaunchKernelGGL((nvfp4_gemv_mb_nt_lds_wave32_kernel<float, 8>),
                                   grid, dim3(256), 0, stream, X, W_fp4, W_sc, Y, M, N, K, global_scale);
            }
            return;
        }
    }
    int nwarps = has_wave64() ? 4 : 8;
    dim3 grid((N + nwarps - 1) / nwarps);
    dim3 block(256);
    if (M == 1) {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<float, 1>), grid, block, 0, stream, X, W_fp4, W_sc, Y, 1, N, K, nullptr, nullptr, global_scale);
    } else if (M <= 4) {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<float, 4>), grid, block, 0, stream, X, W_fp4, W_sc, Y, M, N, K, nullptr, nullptr, global_scale);
    } else {
        hipLaunchKernelGGL((nvfp4_gemv_wave64_kernel<float, 8>), grid, block, 0, stream, X, W_fp4, W_sc, Y, M, N, K, nullptr, nullptr, global_scale);
    }
}

__global__ void sconv_static_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    __hip_bfloat16* __restrict__ snap,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;

    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);

    for (int t = 0; t < T; ++t) {
        int64_t idx = (int64_t)t * C + c;
        float xt = __bfloat162float(x[idx]);
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
        __hip_bfloat16 out_v = __float2bfloat16(y);
        if (add_a) {
            float acc = __bfloat162float(add_a[idx]);
            if (add_b) acc = __bfloat162float(__float2bfloat16(acc + __bfloat162float(add_b[idx])));
            out_v = __float2bfloat16(acc + __bfloat162float(out_v));
        }
        out[idx] = out_v;
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)t * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

__global__ void sconv_static_prefill_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    int64_t idx = (int64_t)t * C + c;
    float xt = __bfloat162float(x[idx]);
    float x1 = (t >= 1) ? __bfloat162float(x[idx - C]) : __bfloat162float(state[2 * C + c]);
    float x2 = (t >= 2) ? __bfloat162float(x[idx - 2 * C]) : __bfloat162float(state[(t + 1) * C + c]);
    float x3 = (t >= 3) ? __bfloat162float(x[idx - 3 * C]) : __bfloat162float(state[t * C + c]);
    const float inv_sqrt5 = 0.44721359549995793f;
    float val = (w0 * x3 + w1 * x2 + w2 * x1 + w3 * xt + xt) * inv_sqrt5;
    if (add_a) {
        val = __bfloat162float(__float2bfloat16(val));
        float a = __bfloat162float(add_a[idx]);
        if (add_b) {
            float ab = __bfloat162float(__float2bfloat16(a + __bfloat162float(add_b[idx])));
            val = ab + val;
        } else {
            val = a + val;
        }
    }
    out[idx] = __float2bfloat16(val);
}

__global__ void sconv_update_state_kernel(
    const __hip_bfloat16* __restrict__ x,
    __hip_bfloat16* __restrict__ state,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    __hip_bfloat16 s0 = state[0 * C + c];
    __hip_bfloat16 s1 = state[1 * C + c];
    __hip_bfloat16 s2 = state[2 * C + c];
    if (T >= 3) {
        s0 = x[(int64_t)(T - 3) * C + c];
        s1 = x[(int64_t)(T - 2) * C + c];
        s2 = x[(int64_t)(T - 1) * C + c];
    } else if (T == 2) {
        s0 = s2;
        s1 = x[0 * C + c];
        s2 = x[1 * C + c];
    } else if (T == 1) {
        s0 = s1;
        s1 = s2;
        s2 = x[0 * C + c];
    }
    state[0 * C + c] = s0;
    state[1 * C + c] = s1;
    state[2 * C + c] = s2;
}

void launch_sconv_static(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* state,
    __hip_bfloat16* out, int T, int C, hipStream_t stream,
    __hip_bfloat16* snap, const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    if (T >= 16 && !snap) {
        hipLaunchKernelGGL(sconv_static_prefill_kernel, dim3((C + 31) / 32, (T + 7) / 8), dim3(32, 8), 0, stream,
                           x, weight, state, out, add_a, add_b, T, C);
        hipLaunchKernelGGL(sconv_update_state_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                           x, state, T, C);
        return;
    }
    hipLaunchKernelGGL(sconv_static_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       x, weight, state, out, snap, add_a, add_b, T, C);
}

__global__ void sconv_static_kv_fused_kernel(
    const __hip_bfloat16* __restrict__ xk, const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk, __hip_bfloat16* __restrict__ ok, __hip_bfloat16* __restrict__ snap_k,
    const __hip_bfloat16* __restrict__ xv, const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv, __hip_bfloat16* __restrict__ ov, __hip_bfloat16* __restrict__ snap_v,
    int T, int C)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    bool is_v = (blockIdx.y == 1);
    const __hip_bfloat16* x = is_v ? xv : xk;
    const __hip_bfloat16* weight = is_v ? wv : wk;
    __hip_bfloat16* state = is_v ? sv : sk;
    __hip_bfloat16* out = is_v ? ov : ok;
    __hip_bfloat16* snap = is_v ? snap_v : snap_k;

    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;
    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);
    for (int t = 0; t < T; ++t) {
        int64_t idx = (int64_t)t * C + c;
        float xt = __bfloat162float(x[idx]);
        float y = (w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5;
        out[idx] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)t * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_static_kv(
    const __hip_bfloat16* xk, const __hip_bfloat16* wk, __hip_bfloat16* sk, __hip_bfloat16* ok,
    const __hip_bfloat16* xv, const __hip_bfloat16* wv, __hip_bfloat16* sv, __hip_bfloat16* ov,
    int T, int C, hipStream_t stream, __hip_bfloat16* snap_k, __hip_bfloat16* snap_v)
{
    if (T < 16 || snap_k || snap_v) {
        hipLaunchKernelGGL(sconv_static_kv_fused_kernel, dim3((C + 255) / 256, 2), dim3(256), 0, stream,
                           xk, wk, sk, ok, snap_k, xv, wv, sv, ov, snap_v, T, C);
        return;
    }
    launch_sconv_static(xk, wk, sk, ok, T, C, stream, snap_k);
    launch_sconv_static(xv, wv, sv, ov, T, C, stream, snap_v);
}

__global__ void sconv_dynamic_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ static_w,
    const __hip_bfloat16* __restrict__ dyn_w,
    __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    __hip_bfloat16* __restrict__ snap,
    int T, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    int h = c / head_dim;

    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const float inv_3 = 1.0f / 3.0f;

    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);

    int dyn_stride = num_kv_heads * 4;
    for (int t = 0; t < T; ++t) {
        float xt = __bfloat162float(x[(int64_t)t * C + c]);
        const __hip_bfloat16* dw = dyn_w + (int64_t)t * dyn_stride + h * 4;
        float tap0 = sw0 + __bfloat162float(dw[0]);
        float tap1 = sw1 + __bfloat162float(dw[1]);
        float tap2 = sw2 + __bfloat162float(dw[2]);
        float tap3 = sw3 + __bfloat162float(dw[3]);
        float y = (tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3;
        out[(int64_t)t * C + c] = __float2bfloat16(y);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)t * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

__global__ void sconv_dynamic_prefill_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ static_w,
    const __hip_bfloat16* __restrict__ dyn_w,
    const __hip_bfloat16* __restrict__ state,
    __hip_bfloat16* __restrict__ out,
    int T, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= C || t >= T) return;
    int h = c / head_dim;
    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const __hip_bfloat16* dw = dyn_w + (int64_t)t * (num_kv_heads * 4) + h * 4;
    float tap0 = sw0 + __bfloat162float(dw[0]);
    float tap1 = sw1 + __bfloat162float(dw[1]);
    float tap2 = sw2 + __bfloat162float(dw[2]);
    float tap3 = sw3 + __bfloat162float(dw[3]);
    float xt = __bfloat162float(x[(int64_t)t * C + c]);
    float x1 = (t >= 1) ? __bfloat162float(x[(int64_t)(t - 1) * C + c]) : __bfloat162float(state[2 * C + c]);
    float x2 = (t >= 2) ? __bfloat162float(x[(int64_t)(t - 2) * C + c]) : __bfloat162float(state[(t + 1) * C + c]);
    float x3 = (t >= 3) ? __bfloat162float(x[(int64_t)(t - 3) * C + c]) : __bfloat162float(state[t * C + c]);
    const float inv_3 = 1.0f / 3.0f;
    out[(int64_t)t * C + c] = __float2bfloat16((tap0 * xt + tap1 * x1 + tap2 * x2 + tap3 * x3 + xt) * inv_3);
}

void launch_sconv_dynamic(
    const __hip_bfloat16* x, const __hip_bfloat16* static_w, const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state, __hip_bfloat16* out,
    int T, int num_kv_heads, int head_dim, hipStream_t stream, __hip_bfloat16* snap)
{
    int C = num_kv_heads * head_dim;
    if (T >= 16 && !snap) {
        hipLaunchKernelGGL(sconv_dynamic_prefill_kernel, dim3((C + 31) / 32, (T + 7) / 8), dim3(32, 8), 0, stream,
                           x, static_w, dyn_w, state, out, T, num_kv_heads, head_dim);
        hipLaunchKernelGGL(sconv_update_state_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                           x, state, T, C);
        return;
    }
    hipLaunchKernelGGL(sconv_dynamic_kernel, dim3((C + 255) / 256), dim3(256), 0, stream,
                       x, static_w, dyn_w, state, out, snap, T, num_kv_heads, head_dim);
}

__global__ void sconv_static_batch_verify_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ state_pool,
    __hip_bfloat16* __restrict__ snap_pool,
    const int32_t* __restrict__ d_slot_ids,
    __hip_bfloat16* __restrict__ out,
    int B, int L, int C,
    const __hip_bfloat16* __restrict__ add_a = nullptr,
    const __hip_bfloat16* __restrict__ add_b = nullptr)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= C) return;
    int slot = d_slot_ids[b];
    __hip_bfloat16* state = state_pool + (int64_t)slot * 3 * C;
    __hip_bfloat16* snap = snap_pool ? (snap_pool + (int64_t)slot * 8 * 3 * C) : nullptr;
    float w0 = __bfloat162float(weight[c * 4 + 0]);
    float w1 = __bfloat162float(weight[c * 4 + 1]);
    float w2 = __bfloat162float(weight[c * 4 + 2]);
    float w3 = __bfloat162float(weight[c * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;
    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);
    for (int l = 0; l < L; ++l) {
        int64_t idx = (int64_t)(b * L + l) * C + c;
        float xt = __bfloat162float(x[idx]);
        __hip_bfloat16 out_v = __float2bfloat16((w0 * s0 + w1 * s1 + w2 * s2 + w3 * xt + xt) * inv_sqrt5);
        if (add_a) {
            float acc = __bfloat162float(add_a[idx]);
            if (add_b) acc = __bfloat162float(__float2bfloat16(acc + __bfloat162float(add_b[idx])));
            out_v = __float2bfloat16(acc + __bfloat162float(out_v));
        }
        out[idx] = out_v;
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)l * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

__global__ void sconv_static_batch_verify_l1_vec4_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    __hip_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ d_slot_ids,
    __hip_bfloat16* __restrict__ out,
    int B, int C,
    const __hip_bfloat16* __restrict__ add_a = nullptr,
    const __hip_bfloat16* __restrict__ add_b = nullptr)
{
    int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    int C4 = C >> 2;
    if (b >= B || c4 >= C4) return;
    int c = c4 << 2;
    int slot = d_slot_ids[b];
    __hip_bfloat16* state = state_pool + (int64_t)slot * 3 * C;
    uint2* s0_p = reinterpret_cast<uint2*>(state + 0 * C);
    uint2* s1_p = reinterpret_cast<uint2*>(state + 1 * C);
    uint2* s2_p = reinterpret_cast<uint2*>(state + 2 * C);
    uint2 u_s0 = s0_p[c4];
    uint2 u_s1 = s1_p[c4];
    uint2 u_s2 = s2_p[c4];
    uint2 u_x  = reinterpret_cast<const uint2*>(x + (int64_t)b * C)[c4];
    uint4 w_lo = reinterpret_cast<const uint4*>(weight + (int64_t)c * 4)[0];
    uint4 w_hi = reinterpret_cast<const uint4*>(weight + (int64_t)c * 4)[1];

    f32x2_t s0a = bf16x2_u32_to_vec2(u_s0.x), s0b = bf16x2_u32_to_vec2(u_s0.y);
    f32x2_t s1a = bf16x2_u32_to_vec2(u_s1.x), s1b = bf16x2_u32_to_vec2(u_s1.y);
    f32x2_t s2a = bf16x2_u32_to_vec2(u_s2.x), s2b = bf16x2_u32_to_vec2(u_s2.y);
    f32x2_t xa  = bf16x2_u32_to_vec2(u_x.x),  xb  = bf16x2_u32_to_vec2(u_x.y);

    f32x2_t w00 = bf16x2_u32_to_vec2(w_lo.x), w01 = bf16x2_u32_to_vec2(w_lo.y);
    f32x2_t w10 = bf16x2_u32_to_vec2(w_lo.z), w11 = bf16x2_u32_to_vec2(w_lo.w);
    f32x2_t w20 = bf16x2_u32_to_vec2(w_hi.x), w21 = bf16x2_u32_to_vec2(w_hi.y);
    f32x2_t w30 = bf16x2_u32_to_vec2(w_hi.z), w31 = bf16x2_u32_to_vec2(w_hi.w);

    const float inv_sqrt5 = 0.44721359549995793f;
    float o0 = (w00[0] * s0a[0] + w00[1] * s1a[0] + w01[0] * s2a[0] + w01[1] * xa[0] + xa[0]) * inv_sqrt5;
    float o1 = (w10[0] * s0a[1] + w10[1] * s1a[1] + w11[0] * s2a[1] + w11[1] * xa[1] + xa[1]) * inv_sqrt5;
    float o2 = (w20[0] * s0b[0] + w20[1] * s1b[0] + w21[0] * s2b[0] + w21[1] * xb[0] + xb[0]) * inv_sqrt5;
    float o3 = (w30[0] * s0b[1] + w30[1] * s1b[1] + w31[0] * s2b[1] + w31[1] * xb[1] + xb[1]) * inv_sqrt5;

    if (add_a) {
        o0 = __bfloat162float(__float2bfloat16(o0));
        o1 = __bfloat162float(__float2bfloat16(o1));
        o2 = __bfloat162float(__float2bfloat16(o2));
        o3 = __bfloat162float(__float2bfloat16(o3));
        uint2 ua = reinterpret_cast<const uint2*>(add_a + (int64_t)b * C)[c4];
        f32x2_t aa = bf16x2_u32_to_vec2(ua.x), ab = bf16x2_u32_to_vec2(ua.y);
        if (add_b) {
            uint2 ub = reinterpret_cast<const uint2*>(add_b + (int64_t)b * C)[c4];
            f32x2_t ba = bf16x2_u32_to_vec2(ub.x), bb = bf16x2_u32_to_vec2(ub.y);
            aa[0] = __bfloat162float(__float2bfloat16(aa[0] + ba[0]));
            aa[1] = __bfloat162float(__float2bfloat16(aa[1] + ba[1]));
            ab[0] = __bfloat162float(__float2bfloat16(ab[0] + bb[0]));
            ab[1] = __bfloat162float(__float2bfloat16(ab[1] + bb[1]));
        }
        o0 += aa[0]; o1 += aa[1]; o2 += ab[0]; o3 += ab[1];
    }

    uint2 u_out = make_uint2(f32x2_to_bf16x2_u32(o0, o1), f32x2_to_bf16x2_u32(o2, o3));
    reinterpret_cast<uint2*>(out + (int64_t)b * C)[c4] = u_out;
    s0_p[c4] = u_s1;
    s1_p[c4] = u_s2;
    s2_p[c4] = u_x;
}

void launch_sconv_static_batched(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* state_pool,
    const int32_t* d_slot_ids, __hip_bfloat16* out, int B, int C, hipStream_t stream)
{
    if ((C & 3) == 0) {
        int C4 = C >> 2;
        hipLaunchKernelGGL(sconv_static_batch_verify_l1_vec4_kernel, dim3((C4 + 63) / 64, B), dim3(64), 0, stream,
                           x, weight, state_pool, d_slot_ids, out, B, C, nullptr, nullptr);
        return;
    }
    hipLaunchKernelGGL(sconv_static_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, weight, state_pool, nullptr, d_slot_ids, out, B, 1, C, nullptr, nullptr);
}

void launch_sconv_static_batch_verify(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, __hip_bfloat16* state_pool,
    __hip_bfloat16* snap_pool, const int32_t* d_slot_ids, __hip_bfloat16* out,
    int B, int L, int C, hipStream_t stream,
    const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    if (L == 1 && !snap_pool && (C & 3) == 0) {
        int C4 = C >> 2;
        hipLaunchKernelGGL(sconv_static_batch_verify_l1_vec4_kernel, dim3((C4 + 63) / 64, B), dim3(64), 0, stream,
                           x, weight, state_pool, d_slot_ids, out, B, C, add_a, add_b);
        return;
    }
    hipLaunchKernelGGL(sconv_static_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, weight, state_pool, snap_pool, d_slot_ids, out, B, L, C, add_a, add_b);
}

__global__ void sconv_dynamic_batch_verify_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ static_w,
    const __hip_bfloat16* __restrict__ dyn_w,
    __hip_bfloat16* __restrict__ state_pool,
    __hip_bfloat16* __restrict__ snap_pool,
    const int32_t* __restrict__ d_slot_ids,
    __hip_bfloat16* __restrict__ out,
    int B, int L, int num_kv_heads, int head_dim)
{
    int C = num_kv_heads * head_dim;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || c >= C) return;
    int h = c / head_dim;
    int slot = d_slot_ids[b];
    __hip_bfloat16* state = state_pool + (int64_t)slot * 3 * C;
    __hip_bfloat16* snap = snap_pool ? (snap_pool + (int64_t)slot * 8 * 3 * C) : nullptr;
    float sw0 = __bfloat162float(static_w[0 * C + c]);
    float sw1 = __bfloat162float(static_w[1 * C + c]);
    float sw2 = __bfloat162float(static_w[2 * C + c]);
    float sw3 = __bfloat162float(static_w[3 * C + c]);
    const float inv_3 = 1.0f / 3.0f;
    float s0 = __bfloat162float(state[0 * C + c]);
    float s1 = __bfloat162float(state[1 * C + c]);
    float s2 = __bfloat162float(state[2 * C + c]);
    int dyn_stride = num_kv_heads * 4;
    for (int l = 0; l < L; ++l) {
        int row = b * L + l;
        float xt = __bfloat162float(x[(int64_t)row * C + c]);
        const __hip_bfloat16* dw = dyn_w + (int64_t)row * dyn_stride + h * 4;
        float tap0 = sw0 + __bfloat162float(dw[0]);
        float tap1 = sw1 + __bfloat162float(dw[1]);
        float tap2 = sw2 + __bfloat162float(dw[2]);
        float tap3 = sw3 + __bfloat162float(dw[3]);
        out[(int64_t)row * C + c] = __float2bfloat16((tap0 * xt + tap1 * s2 + tap2 * s1 + tap3 * s0 + xt) * inv_3);
        s0 = s1;
        s1 = s2;
        s2 = xt;
        if (snap) {
            __hip_bfloat16* sp = snap + (int64_t)l * 3 * C;
            sp[0 * C + c] = __float2bfloat16(s0);
            sp[1 * C + c] = __float2bfloat16(s1);
            sp[2 * C + c] = __float2bfloat16(s2);
        }
    }
    state[0 * C + c] = __float2bfloat16(s0);
    state[1 * C + c] = __float2bfloat16(s1);
    state[2 * C + c] = __float2bfloat16(s2);
}

void launch_sconv_dynamic_batched(
    const __hip_bfloat16* x, const __hip_bfloat16* static_w, const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state_pool, const int32_t* d_slot_ids, __hip_bfloat16* out,
    int B, int num_kv_heads, int head_dim, hipStream_t stream)
{
    int C = num_kv_heads * head_dim;
    hipLaunchKernelGGL(sconv_dynamic_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, static_w, dyn_w, state_pool, nullptr, d_slot_ids, out, B, 1, num_kv_heads, head_dim);
}

void launch_sconv_dynamic_batch_verify(
    const __hip_bfloat16* x, const __hip_bfloat16* static_w, const __hip_bfloat16* dyn_w,
    __hip_bfloat16* state_pool, __hip_bfloat16* snap_pool, const int32_t* d_slot_ids,
    __hip_bfloat16* out, int B, int L, int num_kv_heads, int head_dim, hipStream_t stream)
{
    int C = num_kv_heads * head_dim;
    hipLaunchKernelGGL(sconv_dynamic_batch_verify_kernel, dim3((C + 255) / 256, B), dim3(256), 0, stream,
                       x, static_w, dyn_w, state_pool, snap_pool, d_slot_ids, out, B, L, num_kv_heads, head_dim);
}

__global__ void attn_prep_q_r_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    int start_pos, const int32_t* __restrict__ d_pos, int T, bool is_local,
    int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    __hip_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __hip_bfloat16* qs_ptr = q_scale + (int64_t)h * head_dim;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        q_ptr[d] = __float2bfloat16(v * scale);
    }

    __hip_bfloat16* r_ptr = R + ((int64_t)t * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float r_sq = 0.0f;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_sq = fmaf(v, v, r_sq);
    }
    r_sq = block_reduce_sum(r_sq);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_ptr[d] = __float2bfloat16(v * r_sc);
    }
}

__global__ void attn_prep_kv_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    const int32_t* __restrict__ block_table, bool kv_head_major = false)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_kv_heads || t >= T) return;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    int64_t slot = is_local ? (int64_t)(pos % cache_cap) : paged_kv_pos(block_table, pos);

    const __hip_bfloat16* kin = K_in + ((int64_t)t * n_kv_heads + h) * head_dim;
    const __hip_bfloat16* vin = V_in + ((int64_t)t * n_kv_heads + h) * head_dim;

    float k_sq = 0.0f, v_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float kv = __bfloat162float(kin[d]);
        float vv = __bfloat162float(vin[d]);
        k_sq = fmaf(kv, kv, k_sq);
        v_sq = fmaf(vv, vv, v_sq);
    }
    k_sq = block_reduce_sum(k_sq);
    v_sq = block_reduce_sum(v_sq);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq / (float)head_dim + eps);

    if (k_cache_fp8) {
        float km = 0.0f, vm = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            km = fmaxf(km, fabsf(__bfloat162float(kin[d]) * k_sc));
            vm = fmaxf(vm, fabsf(__bfloat162float(vin[d]) * v_rstd));
        }
        float k_amax = block_reduce_max(km);
        float v_amax = block_reduce_max(vm);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, 0, h, n_kv_heads, cache_cap, pos, block_table);
        if (threadIdx.x == 0) {
            k_scale_fp8[sc_idx] = ks;
            v_scale_fp8[sc_idx] = vs;
        }
        uint8_t* kdst = k_cache_fp8 + sc_idx * head_dim;
        uint8_t* vdst = v_cache_fp8 + sc_idx * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = f32_to_e4m3(__bfloat162float(kin[d]) * k_sc * inv_ks);
            vdst[d] = f32_to_e4m3(__bfloat162float(vin[d]) * v_rstd * inv_vs);
        }
    } else {
        __hip_bfloat16* kdst = k_cache + (slot * n_kv_heads + h) * head_dim;
        __hip_bfloat16* vdst = v_cache + (slot * n_kv_heads + h) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = __float2bfloat16(__bfloat162float(kin[d]) * k_sc);
            vdst[d] = __float2bfloat16(__bfloat162float(vin[d]) * v_rstd);
        }
    }
}

__global__ void attn_prep_q_r_wave64_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    int start_pos, const int32_t* __restrict__ d_pos, int T, bool is_local,
    int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int lane = threadIdx.x;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    uint32_t* q_u32 = reinterpret_cast<uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    float2 qsv = bf16x2_u32_to_f32x2(qs_u32[lane]);
    float v0 = qv.x * qsv.x;
    float v1 = qv.y * qsv.y;
    float sum_sq = warp_reduce_sum(fmaf(v0, v0, v1 * v1));
    sum_sq = __shfl(sum_sq, 0);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    q_u32[lane] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

    __hip_bfloat16* r_ptr = R + ((int64_t)t * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float rv = (lane < d_rel) ? (__bfloat162float(r_ptr[lane]) * __bfloat162float(rs_ptr[lane])) : 0.0f;
    float r_sq = warp_reduce_sum(rv * rv);
    r_sq = __shfl(r_sq, 0);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    if (lane < d_rel) {
        r_ptr[lane] = __float2bfloat16(rv * r_sc);
    }
}

__global__ void attn_prep_kv_wave64_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local,
    int n_kv_heads, float qk_clip, float eps,
    const int32_t* __restrict__ block_table,
    __hip_bfloat16* __restrict__ k_bf16_out = nullptr,
    __hip_bfloat16* __restrict__ v_bf16_out = nullptr,
    bool kv_head_major = false)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_kv_heads || t >= T) return;
    int lane = threadIdx.x;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    int64_t slot = is_local ? (int64_t)(pos % cache_cap) : paged_kv_pos(block_table, pos);

    const uint32_t* kin = reinterpret_cast<const uint32_t*>(K_in + ((int64_t)t * n_kv_heads + h) * 128);
    const uint32_t* vin = reinterpret_cast<const uint32_t*>(V_in + ((int64_t)t * n_kv_heads + h) * 128);
    float2 kv = bf16x2_u32_to_f32x2(kin[lane]);
    float2 vv = bf16x2_u32_to_f32x2(vin[lane]);

    float k_sq = __shfl(warp_reduce_sum(fmaf(kv.x, kv.x, kv.y * kv.y)), 0);
    float v_sq = __shfl(warp_reduce_sum(fmaf(vv.x, vv.x, vv.y * vv.y)), 0);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq * (1.0f / 128.0f) + eps);

    float k0 = kv.x * k_sc, k1 = kv.y * k_sc;
    float v0 = vv.x * v_rstd, v1 = vv.y * v_rstd;

    if (k_bf16_out && v_bf16_out) {
        reinterpret_cast<uint32_t*>(k_bf16_out + ((int64_t)t * n_kv_heads + h) * 128)[lane] = f32x2_to_bf16x2_u32(k0, k1);
        reinterpret_cast<uint32_t*>(v_bf16_out + ((int64_t)t * n_kv_heads + h) * 128)[lane] = f32x2_to_bf16x2_u32(v0, v1);
    }

    if (k_cache_fp8) {
        float k_amax = __shfl(warp_reduce_max(fmaxf(fabsf(k0), fabsf(k1))), 0);
        float v_amax = __shfl(warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1))), 0);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, 0, h, n_kv_heads, cache_cap, pos, block_table);
        if (lane == 0) {
            k_scale_fp8[sc_idx] = ks;
            v_scale_fp8[sc_idx] = vs;
        }
        uint16_t* kdst = reinterpret_cast<uint16_t*>(k_cache_fp8 + sc_idx * 128);
        uint16_t* vdst = reinterpret_cast<uint16_t*>(v_cache_fp8 + sc_idx * 128);
        kdst[lane] = (uint16_t)f32_to_e4m3(k0 * inv_ks) | ((uint16_t)f32_to_e4m3(k1 * inv_ks) << 8);
        vdst[lane] = (uint16_t)f32_to_e4m3(v0 * inv_vs) | ((uint16_t)f32_to_e4m3(v1 * inv_vs) << 8);
    } else {
        uint32_t* kdst = reinterpret_cast<uint32_t*>(k_cache + (slot * n_kv_heads + h) * 128);
        uint32_t* vdst = reinterpret_cast<uint32_t*>(v_cache + (slot * n_kv_heads + h) * 128);
        kdst[lane] = f32x2_to_bf16x2_u32(k0, k1);
        vdst[lane] = f32x2_to_bf16x2_u32(v0, v1);
    }
}

void launch_attn_prep(
    __hip_bfloat16* Q, const __hip_bfloat16* K_in, const __hip_bfloat16* V_in, __hip_bfloat16* R,
    const __hip_bfloat16* q_scale, const __hip_bfloat16* r_scale,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8, const int32_t* block_table,
    __hip_bfloat16* k_bf16_out, __hip_bfloat16* v_bf16_out,
    bool kv_head_major)
{
    if (has_wave64() && head_dim == 128 && d_rel <= 64) {
        hipLaunchKernelGGL(attn_prep_q_r_wave64_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                           Q, R, q_scale, r_scale, start_pos, d_pos, T, is_local,
                           n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
        hipLaunchKernelGGL(attn_prep_kv_wave64_kernel, dim3(n_kv_heads, T), dim3(64), 0, stream,
                           K_in, V_in, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                           start_pos, d_pos, T, cache_cap, is_local, n_kv_heads, qk_clip, eps, block_table,
                           k_bf16_out, v_bf16_out, kv_head_major);
        return;
    }
    hipLaunchKernelGGL(attn_prep_q_r_kernel, dim3(n_heads, T), dim3(128), 0, stream,
                       Q, R, q_scale, r_scale, start_pos, d_pos, T, is_local,
                       n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
    hipLaunchKernelGGL(attn_prep_kv_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                       K_in, V_in, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       start_pos, d_pos, T, cache_cap, is_local, n_kv_heads, head_dim, qk_clip, eps, block_table,
                       kv_head_major);
}

__global__ void qrgs_prep_rel_fused_wave64_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const __hip_bfloat16* __restrict__ rel_proj,
    __hip_bfloat16* __restrict__ Q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ sinks_out,
    __hip_bfloat16* __restrict__ rel_logits_out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, bool is_local,
    int n_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int tid = threadIdx.x;

    int pos = (d_pos ? *d_pos : start_pos) + t;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    int q_dim = n_heads * 128;
    int r_dim = n_heads * d_rel;
    int qrgs_dim = 2 * q_dim + r_dim + n_heads;
    const __hip_bfloat16* row = qrgs + (int64_t)t * qrgs_dim;

    __shared__ float s_r[64];
    __shared__ float sh_q[2];
    __shared__ float sh_rq[2];

    float sum_sq_w = 0.0f, r_sq_w = 0.0f;
    float v0 = 0.0f, v1 = 0.0f;
    float rv = 0.0f;
    if (tid < 64) {
        const uint32_t* q_in = reinterpret_cast<const uint32_t*>(row + (int64_t)h * 128);
        const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
        float2 qv = bf16x2_u32_to_f32x2(q_in[tid]);
        float2 qsv = bf16x2_u32_to_f32x2(qs_u32[tid]);
        v0 = qv.x * qsv.x;
        v1 = qv.y * qsv.y;
        sum_sq_w = warp_reduce_sum(fmaf(v0, v0, v1 * v1));

        const __hip_bfloat16* r_in = row + q_dim + (int64_t)h * d_rel;
        const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
        rv = (tid < d_rel) ? (__bfloat162float(r_in[tid]) * __bfloat162float(rs_ptr[tid])) : 0.0f;
        r_sq_w = warp_reduce_sum(rv * rv);

        if (warpSize == 32) {
            int wid = tid >> 5;
            if ((tid & 31) == 0) {
                sh_q[wid] = sum_sq_w;
                sh_rq[wid] = r_sq_w;
            }
        }
    }
    if (warpSize == 32) __syncthreads();
    float sum_sq = (warpSize == 32) ? (sh_q[0] + sh_q[1]) : __shfl(sum_sq_w, 0);
    float r_sq = (warpSize == 32) ? (sh_rq[0] + sh_rq[1]) : __shfl(r_sq_w, 0);
    if (warpSize == 32) __syncthreads();

    if (tid < 64) {
        float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
        uint32_t* q_dst = reinterpret_cast<uint32_t*>(Q_out + ((int64_t)t * n_heads + h) * 128);
        q_dst[tid] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

        const uint32_t* g_in = reinterpret_cast<const uint32_t*>(row + q_dim + r_dim + (int64_t)h * 128);
        uint32_t* g_dst = reinterpret_cast<uint32_t*>(gate_out + ((int64_t)t * n_heads + h) * 128);
        g_dst[tid] = g_in[tid];
        if (tid == 0) {
            sinks_out[(int64_t)t * n_heads + h] = row[2 * q_dim + r_dim + h];
        }

        float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
        if (tid < d_rel) {
            s_r[tid] = __bfloat162float(__float2bfloat16(rv * r_sc));
        }
    }
    __syncthreads();

    __hip_bfloat16* rl_dst = rel_logits_out + ((int64_t)t * n_heads + h) * rel_extent;
    if ((rel_extent & 1) == 0) {
        int re2 = rel_extent >> 1;
        uint32_t* rl2 = reinterpret_cast<uint32_t*>(rl_dst);
        for (int c = tid; c < re2; c += blockDim.x) {
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int k = 0; k < d_rel; ++k) {
                float rk = s_r[k];
                uint32_t pv = reinterpret_cast<const uint32_t*>(rel_proj + (int64_t)k * rel_extent)[c];
                float2 pf = bf16x2_u32_to_f32x2(pv);
                acc0 = fmaf(rk, pf.x, acc0);
                acc1 = fmaf(rk, pf.y, acc1);
            }
            rl2[c] = f32x2_to_bf16x2_u32(acc0, acc1);
        }
    } else {
        for (int c = tid; c < rel_extent; c += blockDim.x) {
            float acc = 0.0f;
            for (int k = 0; k < d_rel; ++k) {
                acc = fmaf(s_r[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + c]), acc);
            }
            rl_dst[c] = __float2bfloat16(acc);
        }
    }
}

__global__ void qrgs_prep_rel_batched_wave64_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const __hip_bfloat16* __restrict__ rel_proj,
    __hip_bfloat16* __restrict__ Q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ sinks_out,
    __hip_bfloat16* __restrict__ rel_logits_out,
    const int32_t* __restrict__ d_positions, int B, int L, bool is_local,
    int n_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha,
    int qrgs_stride)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= B * L) return;
    int tid = threadIdx.x;
    int b = t / L;
    int l = t - b * L;
    int pos = d_positions[b] + l;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    int q_dim = n_heads * 128;
    int r_dim = n_heads * d_rel;
    int qrgs_dim = (qrgs_stride > 0) ? qrgs_stride : (2 * q_dim + r_dim + n_heads);
    const __hip_bfloat16* row = qrgs + (int64_t)t * qrgs_dim;

    __shared__ float s_r[64];
    __shared__ float sh_q[2];
    __shared__ float sh_rq[2];

    float sum_sq_w = 0.0f, r_sq_w = 0.0f;
    float v0 = 0.0f, v1 = 0.0f;
    float rv = 0.0f;
    if (tid < 64) {
        const uint32_t* q_in = reinterpret_cast<const uint32_t*>(row + (int64_t)h * 128);
        const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
        float2 qv = bf16x2_u32_to_f32x2(q_in[tid]);
        float2 qsv = bf16x2_u32_to_f32x2(qs_u32[tid]);
        v0 = qv.x * qsv.x;
        v1 = qv.y * qsv.y;
        sum_sq_w = warp_reduce_sum(fmaf(v0, v0, v1 * v1));

        const __hip_bfloat16* r_in = row + q_dim + (int64_t)h * d_rel;
        const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
        rv = (tid < d_rel) ? (__bfloat162float(r_in[tid]) * __bfloat162float(rs_ptr[tid])) : 0.0f;
        r_sq_w = warp_reduce_sum(rv * rv);

        if (warpSize == 32) {
            int wid = tid >> 5;
            if ((tid & 31) == 0) {
                sh_q[wid] = sum_sq_w;
                sh_rq[wid] = r_sq_w;
            }
        }
    }
    if (warpSize == 32) __syncthreads();
    float sum_sq = (warpSize == 32) ? (sh_q[0] + sh_q[1]) : __shfl(sum_sq_w, 0);
    float r_sq = (warpSize == 32) ? (sh_rq[0] + sh_rq[1]) : __shfl(r_sq_w, 0);
    if (warpSize == 32) __syncthreads();

    if (tid < 64) {
        float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
        uint32_t* q_dst = reinterpret_cast<uint32_t*>(Q_out + ((int64_t)t * n_heads + h) * 128);
        q_dst[tid] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

        const uint32_t* g_in = reinterpret_cast<const uint32_t*>(row + q_dim + r_dim + (int64_t)h * 128);
        uint32_t* g_dst = reinterpret_cast<uint32_t*>(gate_out + ((int64_t)t * n_heads + h) * 128);
        g_dst[tid] = g_in[tid];
        if (tid == 0) {
            sinks_out[(int64_t)t * n_heads + h] = row[2 * q_dim + r_dim + h];
        }

        float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
        if (tid < d_rel) {
            s_r[tid] = __bfloat162float(__float2bfloat16(rv * r_sc));
        }
    }
    __syncthreads();

    __hip_bfloat16* rl_dst = rel_logits_out + ((int64_t)t * n_heads + h) * rel_extent;
    if ((rel_extent & 1) == 0) {
        int re2 = rel_extent >> 1;
        uint32_t* rl2 = reinterpret_cast<uint32_t*>(rl_dst);
        for (int c = tid; c < re2; c += blockDim.x) {
            f32x2_t acc = {0.0f, 0.0f};
            for (int k = 0; k < d_rel; ++k) {
                float rk = s_r[k];
                uint32_t pv = reinterpret_cast<const uint32_t*>(rel_proj + (int64_t)k * rel_extent)[c];
                acc += f32x2_t{rk, rk} * bf16x2_u32_to_vec2(pv);
            }
            rl2[c] = f32x2_to_bf16x2_u32(acc[0], acc[1]);
        }
    } else {
        for (int c = tid; c < rel_extent; c += blockDim.x) {
            float acc = 0.0f;
            for (int k = 0; k < d_rel; ++k) {
                acc = fmaf(s_r[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + c]), acc);
            }
            rl_dst[c] = __float2bfloat16(acc);
        }
    }
}

void launch_qrgs_prep_rel_batched(
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const int32_t* d_positions, int B, int L, bool is_local,
    int n_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha,
    hipStream_t stream, int qrgs_stride)
{
    int threads = (rel_extent >= 256) ? 256 : 64;
    hipLaunchKernelGGL(qrgs_prep_rel_batched_wave64_kernel, dim3(n_heads, B * L), dim3(threads), 0, stream,
                       qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                       d_positions, B, L, is_local, n_heads, d_rel, rel_extent,
                       qk_clip, rel_clip, log_n_floor, log_alpha, qrgs_stride);
}

__global__ void kv_sconv_prep_local_batched_wave64_kernel(
    const __hip_bfloat16* __restrict__ kv_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wk, __hip_bfloat16* __restrict__ sk_pool,
    const __hip_bfloat16* __restrict__ wv, __hip_bfloat16* __restrict__ sv_pool,
    __hip_bfloat16* __restrict__ k_cache_pool, __hip_bfloat16* __restrict__ v_cache_pool,
    uint8_t* __restrict__ k_cache_fp8_pool, uint8_t* __restrict__ v_cache_fp8_pool,
    float* __restrict__ k_scale_fp8_pool, float* __restrict__ v_scale_fp8_pool,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_positions,
    int B, int cache_cap, int n_kv_heads, float qk_clip, float eps,
    int kv_in_stride, bool kv_head_major)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_kv_heads || b >= B) return;
    int lane = threadIdx.x;
    int kv_dim = n_kv_heads * 128;
    int c0 = h * 128 + lane * 2;
    int c1 = c0 + 1;
    int slot_id = d_slot_ids[b];
    int pos = d_positions[b];

    __shared__ float sh_k[2];
    __shared__ float sh_v[2];

    __hip_bfloat16* sk = sk_pool + (int64_t)slot_id * 3 * kv_dim;
    __hip_bfloat16* sv = sv_pool + (int64_t)slot_id * 3 * kv_dim;

    uint32_t ku, vu;
    if (v_in) {
        int st = (kv_in_stride > 0) ? kv_in_stride : kv_dim;
        ku = reinterpret_cast<const uint32_t*>(kv_in + (int64_t)b * st + h * 128)[lane];
        vu = reinterpret_cast<const uint32_t*>(v_in + (int64_t)b * kv_dim + h * 128)[lane];
    } else {
        int st = (kv_in_stride > 0) ? kv_in_stride : (2 * kv_dim);
        const __hip_bfloat16* row = kv_in + (int64_t)b * st;
        ku = reinterpret_cast<const uint32_t*>(row + h * 128)[lane];
        vu = reinterpret_cast<const uint32_t*>(row + kv_dim + h * 128)[lane];
    }
    float2 kf = bf16x2_u32_to_f32x2(ku);
    float2 vf = bf16x2_u32_to_f32x2(vu);

    const float inv_sqrt5 = 0.44721359549995793f;
    float ks0 = __bfloat162float(sk[0 * kv_dim + c0]), ks1 = __bfloat162float(sk[1 * kv_dim + c0]), ks2 = __bfloat162float(sk[2 * kv_dim + c0]);
    float ks0b = __bfloat162float(sk[0 * kv_dim + c1]), ks1b = __bfloat162float(sk[1 * kv_dim + c1]), ks2b = __bfloat162float(sk[2 * kv_dim + c1]);
    float ko0 = (fmaf(__bfloat162float(wk[c0 * 4 + 0]), ks0, fmaf(__bfloat162float(wk[c0 * 4 + 1]), ks1, fmaf(__bfloat162float(wk[c0 * 4 + 2]), ks2, __bfloat162float(wk[c0 * 4 + 3]) * kf.x))) + kf.x) * inv_sqrt5;
    float ko1 = (fmaf(__bfloat162float(wk[c1 * 4 + 0]), ks0b, fmaf(__bfloat162float(wk[c1 * 4 + 1]), ks1b, fmaf(__bfloat162float(wk[c1 * 4 + 2]), ks2b, __bfloat162float(wk[c1 * 4 + 3]) * kf.y))) + kf.y) * inv_sqrt5;
    sk[0 * kv_dim + c0] = __float2bfloat16(ks1); sk[1 * kv_dim + c0] = __float2bfloat16(ks2); sk[2 * kv_dim + c0] = __float2bfloat16(kf.x);
    sk[0 * kv_dim + c1] = __float2bfloat16(ks1b); sk[1 * kv_dim + c1] = __float2bfloat16(ks2b); sk[2 * kv_dim + c1] = __float2bfloat16(kf.y);

    float vs0 = __bfloat162float(sv[0 * kv_dim + c0]), vs1 = __bfloat162float(sv[1 * kv_dim + c0]), vs2 = __bfloat162float(sv[2 * kv_dim + c0]);
    float vs0b = __bfloat162float(sv[0 * kv_dim + c1]), vs1b = __bfloat162float(sv[1 * kv_dim + c1]), vs2b = __bfloat162float(sv[2 * kv_dim + c1]);
    float vo0 = (fmaf(__bfloat162float(wv[c0 * 4 + 0]), vs0, fmaf(__bfloat162float(wv[c0 * 4 + 1]), vs1, fmaf(__bfloat162float(wv[c0 * 4 + 2]), vs2, __bfloat162float(wv[c0 * 4 + 3]) * vf.x))) + vf.x) * inv_sqrt5;
    float vo1 = (fmaf(__bfloat162float(wv[c1 * 4 + 0]), vs0b, fmaf(__bfloat162float(wv[c1 * 4 + 1]), vs1b, fmaf(__bfloat162float(wv[c1 * 4 + 2]), vs2b, __bfloat162float(wv[c1 * 4 + 3]) * vf.y))) + vf.y) * inv_sqrt5;
    sv[0 * kv_dim + c0] = __float2bfloat16(vs1); sv[1 * kv_dim + c0] = __float2bfloat16(vs2); sv[2 * kv_dim + c0] = __float2bfloat16(vf.x);
    sv[0 * kv_dim + c1] = __float2bfloat16(vs1b); sv[1 * kv_dim + c1] = __float2bfloat16(vs2b); sv[2 * kv_dim + c1] = __float2bfloat16(vf.y);

    ko0 = __bfloat162float(__float2bfloat16(ko0));
    ko1 = __bfloat162float(__float2bfloat16(ko1));
    vo0 = __bfloat162float(__float2bfloat16(vo0));
    vo1 = __bfloat162float(__float2bfloat16(vo1));

    float k_sum = warp_reduce_sum(fmaf(ko0, ko0, ko1 * ko1));
    float v_sum = warp_reduce_sum(fmaf(vo0, vo0, vo1 * vo1));
    float k_sq, v_sq;
    if (warpSize == 32) {
        int wid = lane >> 5;
        if ((lane & 31) == 0) {
            sh_k[wid] = k_sum;
            sh_v[wid] = v_sum;
        }
        __syncthreads();
        k_sq = sh_k[0] + sh_k[1];
        v_sq = sh_v[0] + sh_v[1];
        __syncthreads();
    } else {
        k_sq = __shfl(k_sum, 0);
        v_sq = __shfl(v_sum, 0);
    }
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float kn0 = ko0 * k_sc, kn1 = ko1 * k_sc;

    float v_rstd = rsqrtf(v_sq / 128.0f + eps);
    float vn0 = vo0 * v_rstd, vn1 = vo1 * v_rstd;

    int64_t kv_pos = (int64_t)slot_id * cache_cap + (pos % cache_cap);
    if (k_cache_fp8_pool) {
        float k_max_w = warp_reduce_max(fmaxf(fabsf(kn0), fabsf(kn1)));
        float v_max_w = warp_reduce_max(fmaxf(fabsf(vn0), fabsf(vn1)));
        float k_amax, v_amax;
        if (warpSize == 32) {
            int wid = lane >> 5;
            if ((lane & 31) == 0) {
                sh_k[wid] = k_max_w;
                sh_v[wid] = v_max_w;
            }
            __syncthreads();
            k_amax = fmaxf(sh_k[0], sh_k[1]);
            v_amax = fmaxf(sh_v[0], sh_v[1]);
            __syncthreads();
        } else {
            k_amax = __shfl(k_max_w, 0);
            v_amax = __shfl(v_max_w, 0);
        }
        float ks_val = fmaxf(k_amax / 448.0f, 1e-12f);
        float vs_val = fmaxf(v_amax / 448.0f, 1e-12f);
        int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, true, slot_id, h, n_kv_heads, cache_cap, pos, nullptr);
        if (lane == 0) {
            k_scale_fp8_pool[sc_idx] = ks_val;
            v_scale_fp8_pool[sc_idx] = vs_val;
        }
        float iks = 1.0f / ks_val, ivs = 1.0f / vs_val;
        uint16_t* kp = reinterpret_cast<uint16_t*>(k_cache_fp8_pool + sc_idx * 128);
        uint16_t* vp = reinterpret_cast<uint16_t*>(v_cache_fp8_pool + sc_idx * 128);
        kp[lane] = (uint16_t)f32_to_e4m3(kn0 * iks) | ((uint16_t)f32_to_e4m3(kn1 * iks) << 8);
        vp[lane] = (uint16_t)f32_to_e4m3(vn0 * ivs) | ((uint16_t)f32_to_e4m3(vn1 * ivs) << 8);
    } else {
        uint32_t* kd = reinterpret_cast<uint32_t*>(k_cache_pool + (kv_pos * n_kv_heads + h) * 128);
        uint32_t* vd = reinterpret_cast<uint32_t*>(v_cache_pool + (kv_pos * n_kv_heads + h) * 128);
        kd[lane] = f32x2_to_bf16x2_u32(kn0, kn1);
        vd[lane] = f32x2_to_bf16x2_u32(vn0, vn1);
    }
}

void launch_kv_sconv_prep_local_batched(
    const __hip_bfloat16* kv_in, const __hip_bfloat16* v_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk_pool,
    const __hip_bfloat16* wv, __hip_bfloat16* sv_pool,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int cache_cap, int n_kv_heads, int head_dim,
    float qk_clip, float eps, hipStream_t stream,
    uint8_t* k_cache_fp8_pool, uint8_t* v_cache_fp8_pool,
    float* k_scale_fp8_pool, float* v_scale_fp8_pool,
    int kv_in_stride, bool kv_head_major)
{
    (void)head_dim;
    hipLaunchKernelGGL(kv_sconv_prep_local_batched_wave64_kernel, dim3(n_kv_heads, B), dim3(64), 0, stream,
                       kv_in, v_in, wk, sk_pool, wv, sv_pool, k_cache_pool, v_cache_pool,
                       k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                       d_slot_ids, d_positions, B, cache_cap, n_kv_heads, qk_clip, eps,
                       kv_in_stride, kv_head_major);
}

__global__ void qrgs_kv_local_prep_batched_fused_wave64_kernel(
    const __hip_bfloat16* __restrict__ qrgs, int qrgs_stride,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const __hip_bfloat16* __restrict__ rel_proj,
    __hip_bfloat16* __restrict__ Q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ sinks_out,
    __hip_bfloat16* __restrict__ rel_logits_out,
    const __hip_bfloat16* __restrict__ kv_in, int kv_in_stride,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wk, __hip_bfloat16* __restrict__ sk_pool,
    const __hip_bfloat16* __restrict__ wv, __hip_bfloat16* __restrict__ sv_pool,
    __hip_bfloat16* __restrict__ k_cache_pool, __hip_bfloat16* __restrict__ v_cache_pool,
    uint8_t* __restrict__ k_cache_fp8_pool, uint8_t* __restrict__ v_cache_fp8_pool,
    float* __restrict__ k_scale_fp8_pool, float* __restrict__ v_scale_fp8_pool,
    const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_positions,
    int B, int cache_cap, int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float eps, bool kv_head_major)
{
    int bx = blockIdx.x;
    int b = blockIdx.y;
    if (b >= B) return;
    int tid = threadIdx.x;
    __shared__ float sh_k[2];
    __shared__ float sh_v[2];
    if (bx < n_heads) {
        int h = bx;
        int q_dim = n_heads * 128;
        int r_dim = n_heads * d_rel;
        int q_st = (qrgs_stride > 0) ? qrgs_stride : (2 * q_dim + r_dim + n_heads);
        const __hip_bfloat16* row = qrgs + (int64_t)b * q_st;

        __shared__ float s_r[64];
        float sum_sq_w = 0.0f, r_sq_w = 0.0f;
        float v0 = 0.0f, v1 = 0.0f;
        float rv = 0.0f;
        if (tid < 64) {
            const uint32_t* q_in = reinterpret_cast<const uint32_t*>(row + (int64_t)h * 128);
            const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
            float2 qv = bf16x2_u32_to_f32x2(q_in[tid]);
            float2 qsv = bf16x2_u32_to_f32x2(qs_u32[tid]);
            v0 = qv.x * qsv.x;
            v1 = qv.y * qsv.y;
            sum_sq_w = warp_reduce_sum(fmaf(v0, v0, v1 * v1));

            const __hip_bfloat16* r_in = row + q_dim + (int64_t)h * d_rel;
            const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
            rv = (tid < d_rel) ? (__bfloat162float(r_in[tid]) * __bfloat162float(rs_ptr[tid])) : 0.0f;
            r_sq_w = warp_reduce_sum(rv * rv);

            if (warpSize == 32) {
                int wid = tid >> 5;
                if ((tid & 31) == 0) {
                    sh_k[wid] = sum_sq_w;
                    sh_v[wid] = r_sq_w;
                }
            }
        }
        if (warpSize == 32) __syncthreads();
        float sum_sq = (warpSize == 32) ? (sh_k[0] + sh_k[1]) : __shfl(sum_sq_w, 0);
        float r_sq = (warpSize == 32) ? (sh_v[0] + sh_v[1]) : __shfl(r_sq_w, 0);
        if (warpSize == 32) __syncthreads();

        if (tid < 64) {
            float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f));
            uint32_t* q_dst = reinterpret_cast<uint32_t*>(Q_out + ((int64_t)b * n_heads + h) * 128);
            q_dst[tid] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

            const uint32_t* g_in = reinterpret_cast<const uint32_t*>(row + q_dim + r_dim + (int64_t)h * 128);
            uint32_t* g_dst = reinterpret_cast<uint32_t*>(gate_out + ((int64_t)b * n_heads + h) * 128);
            g_dst[tid] = g_in[tid];
            if (tid == 0) {
                sinks_out[(int64_t)b * n_heads + h] = row[2 * q_dim + r_dim + h];
            }

            float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f));
            if (tid < d_rel) {
                s_r[tid] = __bfloat162float(__float2bfloat16(rv * r_sc));
            }
        }
        __syncthreads();

        __hip_bfloat16* rl_dst = rel_logits_out + ((int64_t)b * n_heads + h) * rel_extent;
        if ((rel_extent & 1) == 0) {
            int re2 = rel_extent >> 1;
            uint32_t* rl2 = reinterpret_cast<uint32_t*>(rl_dst);
            for (int c = tid; c < re2; c += blockDim.x) {
                f32x2_t acc = {0.0f, 0.0f};
                for (int k = 0; k < d_rel; ++k) {
                    float rk = s_r[k];
                    uint32_t pv = reinterpret_cast<const uint32_t*>(rel_proj + (int64_t)k * rel_extent)[c];
                    acc += f32x2_t{rk, rk} * bf16x2_u32_to_vec2(pv);
                }
                rl2[c] = f32x2_to_bf16x2_u32(acc[0], acc[1]);
            }
        } else {
            for (int c = tid; c < rel_extent; c += blockDim.x) {
                float acc = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    acc = fmaf(s_r[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + c]), acc);
                }
                rl_dst[c] = __float2bfloat16(acc);
            }
        }
        return;
    }

    int h = bx - n_heads;
    if (h >= n_kv_heads) return;
    bool active = (tid < 64);
    int lane = tid;
    int kv_dim = n_kv_heads * 128;
    int c0 = h * 128 + lane * 2;
    int c1 = c0 + 1;
    int slot_id = d_slot_ids[b];
    int pos = d_positions[b];

    float ko0 = 0.0f, ko1 = 0.0f, vo0 = 0.0f, vo1 = 0.0f;
    float k_sum_w = 0.0f, v_sum_w = 0.0f;
    if (active) {
        __hip_bfloat16* sk = sk_pool + (int64_t)slot_id * 3 * kv_dim;
        __hip_bfloat16* sv = sv_pool + (int64_t)slot_id * 3 * kv_dim;

        uint32_t ku, vu;
        if (v_in) {
            int st = (kv_in_stride > 0) ? kv_in_stride : kv_dim;
            ku = reinterpret_cast<const uint32_t*>(kv_in + (int64_t)b * st + h * 128)[lane];
            vu = reinterpret_cast<const uint32_t*>(v_in + (int64_t)b * kv_dim + h * 128)[lane];
        } else {
            int st = (kv_in_stride > 0) ? kv_in_stride : (2 * kv_dim);
            const __hip_bfloat16* row = kv_in + (int64_t)b * st;
            ku = reinterpret_cast<const uint32_t*>(row + h * 128)[lane];
            vu = reinterpret_cast<const uint32_t*>(row + kv_dim + h * 128)[lane];
        }
        float2 kf = bf16x2_u32_to_f32x2(ku);
        float2 vf = bf16x2_u32_to_f32x2(vu);

        const float inv_sqrt5 = 0.44721359549995793f;
        float ks0 = __bfloat162float(sk[0 * kv_dim + c0]), ks1 = __bfloat162float(sk[1 * kv_dim + c0]), ks2 = __bfloat162float(sk[2 * kv_dim + c0]);
        float ks0b = __bfloat162float(sk[0 * kv_dim + c1]), ks1b = __bfloat162float(sk[1 * kv_dim + c1]), ks2b = __bfloat162float(sk[2 * kv_dim + c1]);
        ko0 = (fmaf(__bfloat162float(wk[c0 * 4 + 0]), ks0, fmaf(__bfloat162float(wk[c0 * 4 + 1]), ks1, fmaf(__bfloat162float(wk[c0 * 4 + 2]), ks2, __bfloat162float(wk[c0 * 4 + 3]) * kf.x))) + kf.x) * inv_sqrt5;
        ko1 = (fmaf(__bfloat162float(wk[c1 * 4 + 0]), ks0b, fmaf(__bfloat162float(wk[c1 * 4 + 1]), ks1b, fmaf(__bfloat162float(wk[c1 * 4 + 2]), ks2b, __bfloat162float(wk[c1 * 4 + 3]) * kf.y))) + kf.y) * inv_sqrt5;
        sk[0 * kv_dim + c0] = __float2bfloat16(ks1); sk[1 * kv_dim + c0] = __float2bfloat16(ks2); sk[2 * kv_dim + c0] = __float2bfloat16(kf.x);
        sk[0 * kv_dim + c1] = __float2bfloat16(ks1b); sk[1 * kv_dim + c1] = __float2bfloat16(ks2b); sk[2 * kv_dim + c1] = __float2bfloat16(kf.y);

        float vs0 = __bfloat162float(sv[0 * kv_dim + c0]), vs1 = __bfloat162float(sv[1 * kv_dim + c0]), vs2 = __bfloat162float(sv[2 * kv_dim + c0]);
        float vs0b = __bfloat162float(sv[0 * kv_dim + c1]), vs1b = __bfloat162float(sv[1 * kv_dim + c1]), vs2b = __bfloat162float(sv[2 * kv_dim + c1]);
        vo0 = (fmaf(__bfloat162float(wv[c0 * 4 + 0]), vs0, fmaf(__bfloat162float(wv[c0 * 4 + 1]), vs1, fmaf(__bfloat162float(wv[c0 * 4 + 2]), vs2, __bfloat162float(wv[c0 * 4 + 3]) * vf.x))) + vf.x) * inv_sqrt5;
        vo1 = (fmaf(__bfloat162float(wv[c1 * 4 + 0]), vs0b, fmaf(__bfloat162float(wv[c1 * 4 + 1]), vs1b, fmaf(__bfloat162float(wv[c1 * 4 + 2]), vs2b, __bfloat162float(wv[c1 * 4 + 3]) * vf.y))) + vf.y) * inv_sqrt5;
        sv[0 * kv_dim + c0] = __float2bfloat16(vs1); sv[1 * kv_dim + c0] = __float2bfloat16(vs2); sv[2 * kv_dim + c0] = __float2bfloat16(vf.x);
        sv[0 * kv_dim + c1] = __float2bfloat16(vs1b); sv[1 * kv_dim + c1] = __float2bfloat16(vs2b); sv[2 * kv_dim + c1] = __float2bfloat16(vf.y);

        ko0 = __bfloat162float(__float2bfloat16(ko0));
        ko1 = __bfloat162float(__float2bfloat16(ko1));
        vo0 = __bfloat162float(__float2bfloat16(vo0));
        vo1 = __bfloat162float(__float2bfloat16(vo1));

        k_sum_w = warp_reduce_sum(fmaf(ko0, ko0, ko1 * ko1));
        v_sum_w = warp_reduce_sum(fmaf(vo0, vo0, vo1 * vo1));
        if (warpSize == 32) {
            int wid = lane >> 5;
            if ((lane & 31) == 0) {
                sh_k[wid] = k_sum_w;
                sh_v[wid] = v_sum_w;
            }
        }
    }
    if (warpSize == 32) __syncthreads();
    float k_sq = (warpSize == 32) ? (sh_k[0] + sh_k[1]) : __shfl(k_sum_w, 0);
    float v_sq = (warpSize == 32) ? (sh_v[0] + sh_v[1]) : __shfl(v_sum_w, 0);
    if (warpSize == 32) __syncthreads();

    float kn0 = 0.0f, kn1 = 0.0f, vn0 = 0.0f, vn1 = 0.0f;
    float k_max_w = 0.0f, v_max_w = 0.0f;
    if (active) {
        float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
        kn0 = ko0 * k_sc; kn1 = ko1 * k_sc;

        float v_rstd = rsqrtf(v_sq / 128.0f + eps);
        vn0 = vo0 * v_rstd; vn1 = vo1 * v_rstd;

        if (k_cache_fp8_pool) {
            k_max_w = warp_reduce_max(fmaxf(fabsf(kn0), fabsf(kn1)));
            v_max_w = warp_reduce_max(fmaxf(fabsf(vn0), fabsf(vn1)));
            if (warpSize == 32) {
                int wid = lane >> 5;
                if ((lane & 31) == 0) {
                    sh_k[wid] = k_max_w;
                    sh_v[wid] = v_max_w;
                }
            }
        }
    }
    if (k_cache_fp8_pool) {
        if (warpSize == 32) __syncthreads();
        float k_amax = (warpSize == 32) ? fmaxf(sh_k[0], sh_k[1]) : __shfl(k_max_w, 0);
        float v_amax = (warpSize == 32) ? fmaxf(sh_v[0], sh_v[1]) : __shfl(v_max_w, 0);
        if (warpSize == 32) __syncthreads();

        if (active) {
            float ks_val = fmaxf(k_amax / 448.0f, 1e-12f);
            float vs_val = fmaxf(v_amax / 448.0f, 1e-12f);
            int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, true, slot_id, h, n_kv_heads, cache_cap, pos, nullptr);
            if (lane == 0) {
                k_scale_fp8_pool[sc_idx] = ks_val;
                v_scale_fp8_pool[sc_idx] = vs_val;
            }
            float iks = 1.0f / ks_val, ivs = 1.0f / vs_val;
            uint16_t* kp = reinterpret_cast<uint16_t*>(k_cache_fp8_pool + sc_idx * 128);
            uint16_t* vp = reinterpret_cast<uint16_t*>(v_cache_fp8_pool + sc_idx * 128);
            kp[lane] = (uint16_t)f32_to_e4m3(kn0 * iks) | ((uint16_t)f32_to_e4m3(kn1 * iks) << 8);
            vp[lane] = (uint16_t)f32_to_e4m3(vn0 * ivs) | ((uint16_t)f32_to_e4m3(vn1 * ivs) << 8);
        }
    } else {
        if (active) {
            int64_t kv_pos = (int64_t)slot_id * cache_cap + (pos % cache_cap);
            uint32_t* kd = reinterpret_cast<uint32_t*>(k_cache_pool + (kv_pos * n_kv_heads + h) * 128);
            uint32_t* vd = reinterpret_cast<uint32_t*>(v_cache_pool + (kv_pos * n_kv_heads + h) * 128);
            kd[lane] = f32x2_to_bf16x2_u32(kn0, kn1);
            vd[lane] = f32x2_to_bf16x2_u32(vn0, vn1);
        }
    }
}

void launch_qrgs_kv_local_prep_batched_fused(
    const __hip_bfloat16* qrgs, int qrgs_stride,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const __hip_bfloat16* kv_in, int kv_in_stride,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk_pool,
    const __hip_bfloat16* wv, __hip_bfloat16* sv_pool,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int cache_cap, int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float eps, hipStream_t stream,
    uint8_t* k_cache_fp8_pool, uint8_t* v_cache_fp8_pool,
    float* k_scale_fp8_pool, float* v_scale_fp8_pool,
    bool kv_head_major)
{
    int threads = (rel_extent >= 256) ? 256 : 64;
    hipLaunchKernelGGL(qrgs_kv_local_prep_batched_fused_wave64_kernel, dim3(n_heads + n_kv_heads, B), dim3(threads), 0, stream,
                       qrgs, qrgs_stride, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                       kv_in, kv_in_stride, v_in, wk, sk_pool, wv, sv_pool, k_cache_pool, v_cache_pool,
                       k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                       d_slot_ids, d_positions, B, cache_cap, n_heads, n_kv_heads, d_rel, rel_extent,
                       qk_clip, rel_clip, eps, kv_head_major);
}

void launch_qrgs_prep_rel_fused(
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    int start_pos, const int32_t* d_pos, int T, bool is_local,
    int n_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha,
    hipStream_t stream)
{
    int threads = (rel_extent >= 256) ? 256 : 64;
    hipLaunchKernelGGL(qrgs_prep_rel_fused_wave64_kernel, dim3(n_heads, T), dim3(threads), 0, stream,
                       qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                       start_pos, d_pos, T, is_local, n_heads, d_rel, rel_extent,
                       qk_clip, rel_clip, log_n_floor, log_alpha);
}

__global__ void kv_sconv_prep_fused_wave64_kernel(
    const __hip_bfloat16* __restrict__ kv_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk,
    const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    __hip_bfloat16* __restrict__ snap_k,
    __hip_bfloat16* __restrict__ snap_v,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap,
    int n_kv_heads, float qk_clip, float eps, bool kv_head_major, int kv_in_stride = 0)
{
    int h = blockIdx.x;
    if (h >= n_kv_heads) return;
    int lane = threadIdx.x;
    int kv_dim = n_kv_heads * 128;
    int c0 = h * 128 + lane * 2;
    int c1 = c0 + 1;
    int base_pos = d_pos ? *d_pos : start_pos;

    __shared__ float sh_k[2];
    __shared__ float sh_v[2];

    float kw0 = __bfloat162float(wk[c0 * 4 + 0]), kw1 = __bfloat162float(wk[c0 * 4 + 1]);
    float kw2 = __bfloat162float(wk[c0 * 4 + 2]), kw3 = __bfloat162float(wk[c0 * 4 + 3]);
    float kw0b = __bfloat162float(wk[c1 * 4 + 0]), kw1b = __bfloat162float(wk[c1 * 4 + 1]);
    float kw2b = __bfloat162float(wk[c1 * 4 + 2]), kw3b = __bfloat162float(wk[c1 * 4 + 3]);

    float vw0 = __bfloat162float(wv[c0 * 4 + 0]), vw1 = __bfloat162float(wv[c0 * 4 + 1]);
    float vw2 = __bfloat162float(wv[c0 * 4 + 2]), vw3 = __bfloat162float(wv[c0 * 4 + 3]);
    float vw0b = __bfloat162float(wv[c1 * 4 + 0]), vw1b = __bfloat162float(wv[c1 * 4 + 1]);
    float vw2b = __bfloat162float(wv[c1 * 4 + 2]), vw3b = __bfloat162float(wv[c1 * 4 + 3]);
    const float inv_sqrt5 = 0.44721359549995793f;

    float ks0 = __bfloat162float(sk[0 * kv_dim + c0]), ks1 = __bfloat162float(sk[1 * kv_dim + c0]), ks2 = __bfloat162float(sk[2 * kv_dim + c0]);
    float ks0b = __bfloat162float(sk[0 * kv_dim + c1]), ks1b = __bfloat162float(sk[1 * kv_dim + c1]), ks2b = __bfloat162float(sk[2 * kv_dim + c1]);

    float vs0 = __bfloat162float(sv[0 * kv_dim + c0]), vs1 = __bfloat162float(sv[1 * kv_dim + c0]), vs2 = __bfloat162float(sv[2 * kv_dim + c0]);
    float vs0b = __bfloat162float(sv[0 * kv_dim + c1]), vs1b = __bfloat162float(sv[1 * kv_dim + c1]), vs2b = __bfloat162float(sv[2 * kv_dim + c1]);

    for (int t = 0; t < T; ++t) {
        uint32_t ku, vu;
        if (v_in) {
            int st = (kv_in_stride > 0) ? kv_in_stride : kv_dim;
            ku = reinterpret_cast<const uint32_t*>(kv_in + (int64_t)t * st + h * 128)[lane];
            vu = reinterpret_cast<const uint32_t*>(v_in + (int64_t)t * kv_dim + h * 128)[lane];
        } else {
            int st = (kv_in_stride > 0) ? kv_in_stride : (2 * kv_dim);
            const __hip_bfloat16* row = kv_in + (int64_t)t * st;
            ku = reinterpret_cast<const uint32_t*>(row + h * 128)[lane];
            vu = reinterpret_cast<const uint32_t*>(row + kv_dim + h * 128)[lane];
        }
        float2 kf = bf16x2_u32_to_f32x2(ku);
        float2 vf = bf16x2_u32_to_f32x2(vu);

        float ko0 = (fmaf(kw0, ks0, fmaf(kw1, ks1, fmaf(kw2, ks2, kw3 * kf.x))) + kf.x) * inv_sqrt5;
        float ko1 = (fmaf(kw0b, ks0b, fmaf(kw1b, ks1b, fmaf(kw2b, ks2b, kw3b * kf.y))) + kf.y) * inv_sqrt5;
        ks0 = ks1; ks1 = ks2; ks2 = kf.x;
        ks0b = ks1b; ks1b = ks2b; ks2b = kf.y;

        float vo0 = (fmaf(vw0, vs0, fmaf(vw1, vs1, fmaf(vw2, vs2, vw3 * vf.x))) + vf.x) * inv_sqrt5;
        float vo1 = (fmaf(vw0b, vs0b, fmaf(vw1b, vs1b, fmaf(vw2b, vs2b, vw3b * vf.y))) + vf.y) * inv_sqrt5;
        vs0 = vs1; vs1 = vs2; vs2 = vf.x;
        vs0b = vs1b; vs1b = vs2b; vs2b = vf.y;

        if (snap_k && t < 8) {
            __hip_bfloat16* sn = snap_k + (int64_t)t * 3 * kv_dim;
            sn[0 * kv_dim + c0] = __float2bfloat16(ks0); sn[1 * kv_dim + c0] = __float2bfloat16(ks1); sn[2 * kv_dim + c0] = __float2bfloat16(ks2);
            sn[0 * kv_dim + c1] = __float2bfloat16(ks0b); sn[1 * kv_dim + c1] = __float2bfloat16(ks1b); sn[2 * kv_dim + c1] = __float2bfloat16(ks2b);
        }
        if (snap_v && t < 8) {
            __hip_bfloat16* sn = snap_v + (int64_t)t * 3 * kv_dim;
            sn[0 * kv_dim + c0] = __float2bfloat16(vs0); sn[1 * kv_dim + c0] = __float2bfloat16(vs1); sn[2 * kv_dim + c0] = __float2bfloat16(vs2);
            sn[0 * kv_dim + c1] = __float2bfloat16(vs0b); sn[1 * kv_dim + c1] = __float2bfloat16(vs1b); sn[2 * kv_dim + c1] = __float2bfloat16(vs2b);
        }

        ko0 = __bfloat162float(__float2bfloat16(ko0));
        ko1 = __bfloat162float(__float2bfloat16(ko1));
        vo0 = __bfloat162float(__float2bfloat16(vo0));
        vo1 = __bfloat162float(__float2bfloat16(vo1));

        float k_sum = warp_reduce_sum(fmaf(ko0, ko0, ko1 * ko1));
        float v_sum = warp_reduce_sum(fmaf(vo0, vo0, vo1 * vo1));
        float k_sq, v_sq;
        if (warpSize == 32) {
            int wid = lane >> 5;
            if ((lane & 31) == 0) {
                sh_k[wid] = k_sum;
                sh_v[wid] = v_sum;
            }
            __syncthreads();
            k_sq = sh_k[0] + sh_k[1];
            v_sq = sh_v[0] + sh_v[1];
            __syncthreads();
        } else {
            k_sq = __shfl(k_sum, 0);
            v_sq = __shfl(v_sum, 0);
        }
        float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
        float kn0 = ko0 * k_sc, kn1 = ko1 * k_sc;

        float v_rstd = rsqrtf(v_sq / 128.0f + eps);
        float vn0 = vo0 * v_rstd, vn1 = vo1 * v_rstd;

        int slot_pos = (base_pos + t) % cache_cap;
        if (k_cache_fp8) {
            float k_max_w = warp_reduce_max(fmaxf(fabsf(kn0), fabsf(kn1)));
            float v_max_w = warp_reduce_max(fmaxf(fabsf(vn0), fabsf(vn1)));
            float k_amax, v_amax;
            if (warpSize == 32) {
                int wid = lane >> 5;
                if ((lane & 31) == 0) {
                    sh_k[wid] = k_max_w;
                    sh_v[wid] = v_max_w;
                }
                __syncthreads();
                k_amax = fmaxf(sh_k[0], sh_k[1]);
                v_amax = fmaxf(sh_v[0], sh_v[1]);
                __syncthreads();
            } else {
                k_amax = __shfl(k_max_w, 0);
                v_amax = __shfl(v_max_w, 0);
            }
            float ks_val = fmaxf(k_amax / 448.0f, 1e-12f);
            float vs_val = fmaxf(v_amax / 448.0f, 1e-12f);
            int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, true, 0, h, n_kv_heads, cache_cap, base_pos + t, nullptr);
            if (lane == 0) {
                k_scale_fp8[sc_idx] = ks_val;
                v_scale_fp8[sc_idx] = vs_val;
            }
            float iks = 1.0f / ks_val, ivs = 1.0f / vs_val;
            uint8_t* kp = k_cache_fp8 + sc_idx * 128 + lane * 2;
            uint8_t* vp = v_cache_fp8 + sc_idx * 128 + lane * 2;
            kp[0] = f32_to_e4m3(kn0 * iks); kp[1] = f32_to_e4m3(kn1 * iks);
            vp[0] = f32_to_e4m3(vn0 * ivs); vp[1] = f32_to_e4m3(vn1 * ivs);
        } else {
            uint32_t* kd = reinterpret_cast<uint32_t*>(k_cache + ((int64_t)slot_pos * n_kv_heads + h) * 128);
            uint32_t* vd = reinterpret_cast<uint32_t*>(v_cache + ((int64_t)slot_pos * n_kv_heads + h) * 128);
            kd[lane] = f32x2_to_bf16x2_u32(kn0, kn1);
            vd[lane] = f32x2_to_bf16x2_u32(vn0, vn1);
        }
    }

    sk[0 * kv_dim + c0] = __float2bfloat16(ks0); sk[1 * kv_dim + c0] = __float2bfloat16(ks1); sk[2 * kv_dim + c0] = __float2bfloat16(ks2);
    sk[0 * kv_dim + c1] = __float2bfloat16(ks0b); sk[1 * kv_dim + c1] = __float2bfloat16(ks1b); sk[2 * kv_dim + c1] = __float2bfloat16(ks2b);
    sv[0 * kv_dim + c0] = __float2bfloat16(vs0); sv[1 * kv_dim + c0] = __float2bfloat16(vs1); sv[2 * kv_dim + c0] = __float2bfloat16(vs2);
    sv[0 * kv_dim + c1] = __float2bfloat16(vs0b); sv[1 * kv_dim + c1] = __float2bfloat16(vs1b); sv[2 * kv_dim + c1] = __float2bfloat16(vs2b);
}

void launch_kv_sconv_prep_fused(
    const __hip_bfloat16* kv_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk,
    const __hip_bfloat16* wv, __hip_bfloat16* sv,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    hipStream_t stream,
    __hip_bfloat16* snap_k, __hip_bfloat16* snap_v,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8,
    const __hip_bfloat16* v_in, bool kv_head_major)
{
    hipLaunchKernelGGL(kv_sconv_prep_fused_wave64_kernel, dim3(n_kv_heads), dim3(64), 0, stream,
                       kv_in, v_in, wk, sk, wv, sv, k_cache, v_cache,
                       k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       snap_k, snap_v, start_pos, d_pos, T, cache_cap,
                       n_kv_heads, qk_clip, eps, kv_head_major);
}

__global__ void qrgs_kv_local_prep_fused_wave64_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const __hip_bfloat16* __restrict__ rel_proj,
    __hip_bfloat16* __restrict__ Q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ sinks_out,
    __hip_bfloat16* __restrict__ rel_logits_out,
    const __hip_bfloat16* __restrict__ kv_in,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk,
    const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    __hip_bfloat16* __restrict__ snap_k,
    __hip_bfloat16* __restrict__ snap_v,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap,
    int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float eps,
    int qrgs_stride, int kv_in_stride, bool kv_head_major)
{
    int bx = blockIdx.x;
    int q_blocks = n_heads * T;
    int tid = threadIdx.x;
    __shared__ float sh_k[2];
    __shared__ float sh_v[2];
    if (bx < q_blocks) {
        int t = bx / n_heads;
        int h = bx - t * n_heads;
        int q_dim = n_heads * 128;
        int r_dim = n_heads * d_rel;
        int qrgs_dim = (qrgs_stride > 0) ? qrgs_stride : (2 * q_dim + r_dim + n_heads);
        const __hip_bfloat16* row = qrgs + (int64_t)t * qrgs_dim;

        __shared__ float s_r[64];
        float sum_sq_w = 0.0f, r_sq_w = 0.0f;
        float v0 = 0.0f, v1 = 0.0f;
        float rv = 0.0f;
        if (tid < 64) {
            const uint32_t* q_in = reinterpret_cast<const uint32_t*>(row + (int64_t)h * 128);
            const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
            uint32_t* q_dst = reinterpret_cast<uint32_t*>(Q_out + ((int64_t)t * n_heads + h) * 128);
            float2 qv = bf16x2_u32_to_f32x2(q_in[tid]);
            float2 qsv = bf16x2_u32_to_f32x2(qs_u32[tid]);
            v0 = qv.x * qsv.x;
            v1 = qv.y * qsv.y;
            sum_sq_w = warp_reduce_sum(fmaf(v0, v0, v1 * v1));

            const __hip_bfloat16* r_in = row + q_dim + (int64_t)h * d_rel;
            const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
            rv = (tid < d_rel) ? (__bfloat162float(r_in[tid]) * __bfloat162float(rs_ptr[tid])) : 0.0f;
            r_sq_w = warp_reduce_sum(rv * rv);

            if (warpSize == 32) {
                int wid = tid >> 5;
                if ((tid & 31) == 0) {
                    sh_k[wid] = sum_sq_w;
                    sh_v[wid] = r_sq_w;
                }
            }
        }
        if (warpSize == 32) __syncthreads();
        float sum_sq = (warpSize == 32) ? (sh_k[0] + sh_k[1]) : __shfl(sum_sq_w, 0);
        float r_sq = (warpSize == 32) ? (sh_v[0] + sh_v[1]) : __shfl(r_sq_w, 0);
        if (warpSize == 32) __syncthreads();

        if (tid < 64) {
            float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f));
            uint32_t* q_dst = reinterpret_cast<uint32_t*>(Q_out + ((int64_t)t * n_heads + h) * 128);
            q_dst[tid] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

            const uint32_t* g_in = reinterpret_cast<const uint32_t*>(row + q_dim + r_dim + (int64_t)h * 128);
            uint32_t* g_dst = reinterpret_cast<uint32_t*>(gate_out + ((int64_t)t * n_heads + h) * 128);
            g_dst[tid] = g_in[tid];
            if (tid == 0) {
                sinks_out[(int64_t)t * n_heads + h] = row[2 * q_dim + r_dim + h];
            }

            float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f));
            if (tid < d_rel) {
                s_r[tid] = __bfloat162float(__float2bfloat16(rv * r_sc));
            }
        }
        __syncthreads();

        __hip_bfloat16* rl_dst = rel_logits_out + ((int64_t)t * n_heads + h) * rel_extent;
        if ((rel_extent & 1) == 0) {
            int re2 = rel_extent >> 1;
            uint32_t* rl2 = reinterpret_cast<uint32_t*>(rl_dst);
            for (int c = tid; c < re2; c += blockDim.x) {
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    float rk = s_r[k];
                    uint32_t pv = reinterpret_cast<const uint32_t*>(rel_proj + (int64_t)k * rel_extent)[c];
                    float2 pf = bf16x2_u32_to_f32x2(pv);
                    acc0 = fmaf(rk, pf.x, acc0);
                    acc1 = fmaf(rk, pf.y, acc1);
                }
                rl2[c] = f32x2_to_bf16x2_u32(acc0, acc1);
            }
        } else {
            for (int c = tid; c < rel_extent; c += blockDim.x) {
                float acc = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    acc = fmaf(s_r[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + c]), acc);
                }
                rl_dst[c] = __float2bfloat16(acc);
            }
        }
        return;
    }

    int h = bx - q_blocks;
    if (h >= n_kv_heads) return;
    bool active = (tid < 64);
    int lane = tid;
    int kv_dim = n_kv_heads * 128;
    int c0 = h * 128 + lane * 2;
    int c1 = c0 + 1;
    int base_pos = d_pos ? *d_pos : start_pos;

    float kw0 = 0.0f, kw1 = 0.0f, kw2 = 0.0f, kw3 = 0.0f;
    float kw0b = 0.0f, kw1b = 0.0f, kw2b = 0.0f, kw3b = 0.0f;
    float vw0 = 0.0f, vw1 = 0.0f, vw2 = 0.0f, vw3 = 0.0f;
    float vw0b = 0.0f, vw1b = 0.0f, vw2b = 0.0f, vw3b = 0.0f;
    const float inv_sqrt5 = 0.44721359549995793f;

    float ks0 = 0.0f, ks1 = 0.0f, ks2 = 0.0f;
    float ks0b = 0.0f, ks1b = 0.0f, ks2b = 0.0f;
    float vs0 = 0.0f, vs1 = 0.0f, vs2 = 0.0f;
    float vs0b = 0.0f, vs1b = 0.0f, vs2b = 0.0f;

    if (active) {
        kw0 = __bfloat162float(wk[c0 * 4 + 0]); kw1 = __bfloat162float(wk[c0 * 4 + 1]);
        kw2 = __bfloat162float(wk[c0 * 4 + 2]); kw3 = __bfloat162float(wk[c0 * 4 + 3]);
        kw0b = __bfloat162float(wk[c1 * 4 + 0]); kw1b = __bfloat162float(wk[c1 * 4 + 1]);
        kw2b = __bfloat162float(wk[c1 * 4 + 2]); kw3b = __bfloat162float(wk[c1 * 4 + 3]);

        vw0 = __bfloat162float(wv[c0 * 4 + 0]); vw1 = __bfloat162float(wv[c0 * 4 + 1]);
        vw2 = __bfloat162float(wv[c0 * 4 + 2]); vw3 = __bfloat162float(wv[c0 * 4 + 3]);
        vw0b = __bfloat162float(wv[c1 * 4 + 0]); vw1b = __bfloat162float(wv[c1 * 4 + 1]);
        vw2b = __bfloat162float(wv[c1 * 4 + 2]); vw3b = __bfloat162float(wv[c1 * 4 + 3]);

        ks0 = __bfloat162float(sk[0 * kv_dim + c0]); ks1 = __bfloat162float(sk[1 * kv_dim + c0]); ks2 = __bfloat162float(sk[2 * kv_dim + c0]);
        ks0b = __bfloat162float(sk[0 * kv_dim + c1]); ks1b = __bfloat162float(sk[1 * kv_dim + c1]); ks2b = __bfloat162float(sk[2 * kv_dim + c1]);

        vs0 = __bfloat162float(sv[0 * kv_dim + c0]); vs1 = __bfloat162float(sv[1 * kv_dim + c0]); vs2 = __bfloat162float(sv[2 * kv_dim + c0]);
        vs0b = __bfloat162float(sv[0 * kv_dim + c1]); vs1b = __bfloat162float(sv[1 * kv_dim + c1]); vs2b = __bfloat162float(sv[2 * kv_dim + c1]);
    }

    for (int t = 0; t < T; ++t) {
        float ko0 = 0.0f, ko1 = 0.0f;
        float vo0 = 0.0f, vo1 = 0.0f;
        float ksq_w = 0.0f, vsq_w = 0.0f;
        if (active) {
            uint32_t ku, vu;
            if (v_in) {
                int st = (kv_in_stride > 0) ? kv_in_stride : kv_dim;
                ku = reinterpret_cast<const uint32_t*>(kv_in + (int64_t)t * st + h * 128)[lane];
                vu = reinterpret_cast<const uint32_t*>(v_in + (int64_t)t * kv_dim + h * 128)[lane];
            } else {
                int st = (kv_in_stride > 0) ? kv_in_stride : (2 * kv_dim);
                const __hip_bfloat16* row = kv_in + (int64_t)t * st;
                ku = reinterpret_cast<const uint32_t*>(row + h * 128)[lane];
                vu = reinterpret_cast<const uint32_t*>(row + kv_dim + h * 128)[lane];
            }
            float2 kf = bf16x2_u32_to_f32x2(ku);
            float2 vf = bf16x2_u32_to_f32x2(vu);

            ko0 = (fmaf(kw0, ks0, fmaf(kw1, ks1, fmaf(kw2, ks2, kw3 * kf.x))) + kf.x) * inv_sqrt5;
            ko1 = (fmaf(kw0b, ks0b, fmaf(kw1b, ks1b, fmaf(kw2b, ks2b, kw3b * kf.y))) + kf.y) * inv_sqrt5;
            ks0 = ks1; ks1 = ks2; ks2 = kf.x;
            ks0b = ks1b; ks1b = ks2b; ks2b = kf.y;

            vo0 = (fmaf(vw0, vs0, fmaf(vw1, vs1, fmaf(vw2, vs2, vw3 * vf.x))) + vf.x) * inv_sqrt5;
            vo1 = (fmaf(vw0b, vs0b, fmaf(vw1b, vs1b, fmaf(vw2b, vs2b, vw3b * vf.y))) + vf.y) * inv_sqrt5;
            vs0 = vs1; vs1 = vs2; vs2 = vf.x;
            vs0b = vs1b; vs1b = vs2b; vs2b = vf.y;

            if (snap_k && t < 8) {
                __hip_bfloat16* stk = snap_k + (int64_t)t * 3 * kv_dim;
                stk[0 * kv_dim + c0] = __float2bfloat16(ks0); stk[1 * kv_dim + c0] = __float2bfloat16(ks1); stk[2 * kv_dim + c0] = __float2bfloat16(ks2);
                stk[0 * kv_dim + c1] = __float2bfloat16(ks0b); stk[1 * kv_dim + c1] = __float2bfloat16(ks1b); stk[2 * kv_dim + c1] = __float2bfloat16(ks2b);
            }
            if (snap_v && t < 8) {
                __hip_bfloat16* stv = snap_v + (int64_t)t * 3 * kv_dim;
                stv[0 * kv_dim + c0] = __float2bfloat16(vs0); stv[1 * kv_dim + c0] = __float2bfloat16(vs1); stv[2 * kv_dim + c0] = __float2bfloat16(vs2);
                stv[0 * kv_dim + c1] = __float2bfloat16(vs0b); stv[1 * kv_dim + c1] = __float2bfloat16(vs1b); stv[2 * kv_dim + c1] = __float2bfloat16(vs2b);
            }

            ksq_w = warp_reduce_sum(fmaf(ko0, ko0, ko1 * ko1));
            vsq_w = warp_reduce_sum(fmaf(vo0, vo0, vo1 * vo1));
            if (warpSize == 32) {
                int wid = lane >> 5;
                if ((lane & 31) == 0) {
                    sh_k[wid] = ksq_w;
                    sh_v[wid] = vsq_w;
                }
            }
        }
        if (warpSize == 32) __syncthreads();
        float ksq = (warpSize == 32) ? (sh_k[0] + sh_k[1]) : __shfl(ksq_w, 0);
        float vsq = (warpSize == 32) ? (sh_v[0] + sh_v[1]) : __shfl(vsq_w, 0);
        if (warpSize == 32) __syncthreads();

        float kamax_w = 0.0f, vamax_w = 0.0f;
        if (active) {
            float ksc = fminf(1.0f, qk_clip / (sqrtf(ksq) + 1e-6f));
            ko0 *= ksc; ko1 *= ksc;

            float vrstd = rsqrtf(vsq * (1.0f / 128.0f) + eps);
            vo0 *= vrstd; vo1 *= vrstd;

            if (k_cache_fp8) {
                kamax_w = warp_reduce_max(fmaxf(fabsf(ko0), fabsf(ko1)));
                vamax_w = warp_reduce_max(fmaxf(fabsf(vo0), fabsf(vo1)));
                if (warpSize == 32) {
                    int wid = lane >> 5;
                    if ((lane & 31) == 0) {
                        sh_k[wid] = kamax_w;
                        sh_v[wid] = vamax_w;
                    }
                }
            }
        }

        if (k_cache_fp8) {
            if (warpSize == 32) __syncthreads();
            float kamax = (warpSize == 32) ? fmaxf(sh_k[0], sh_k[1]) : __shfl(kamax_w, 0);
            float vamax = (warpSize == 32) ? fmaxf(sh_v[0], sh_v[1]) : __shfl(vamax_w, 0);
            if (warpSize == 32) __syncthreads();

            if (active) {
                float k_sc = fmaxf(kamax / 448.0f, 1e-12f);
                float inv_k = 1.0f / k_sc;
                int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, true, 0, h, n_kv_heads, cache_cap, base_pos + t, nullptr);
                if (lane == 0) k_scale_fp8[sc_idx] = k_sc;
                uint16_t kp = (uint16_t)f32_to_e4m3(ko0 * inv_k) | ((uint16_t)f32_to_e4m3(ko1 * inv_k) << 8);
                reinterpret_cast<uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane] = kp;

                float v_sc = fmaxf(vamax / 448.0f, 1e-12f);
                float inv_v = 1.0f / v_sc;
                if (lane == 0) v_scale_fp8[sc_idx] = v_sc;
                uint16_t vp = (uint16_t)f32_to_e4m3(vo0 * inv_v) | ((uint16_t)f32_to_e4m3(vo1 * inv_v) << 8);
                reinterpret_cast<uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane] = vp;
            }
        } else {
            if (active) {
                int64_t slot = (int64_t)((base_pos + t) % cache_cap);
                reinterpret_cast<uint32_t*>(k_cache + slot * kv_dim + h * 128)[lane] = f32x2_to_bf16x2_u32(ko0, ko1);
                reinterpret_cast<uint32_t*>(v_cache + slot * kv_dim + h * 128)[lane] = f32x2_to_bf16x2_u32(vo0, vo1);
            }
        }
    }

    if (active) {
        sk[0 * kv_dim + c0] = __float2bfloat16(ks0); sk[1 * kv_dim + c0] = __float2bfloat16(ks1); sk[2 * kv_dim + c0] = __float2bfloat16(ks2);
        sk[0 * kv_dim + c1] = __float2bfloat16(ks0b); sk[1 * kv_dim + c1] = __float2bfloat16(ks1b); sk[2 * kv_dim + c1] = __float2bfloat16(ks2b);
        sv[0 * kv_dim + c0] = __float2bfloat16(vs0); sv[1 * kv_dim + c0] = __float2bfloat16(vs1); sv[2 * kv_dim + c0] = __float2bfloat16(vs2);
        sv[0 * kv_dim + c1] = __float2bfloat16(vs0b); sv[1 * kv_dim + c1] = __float2bfloat16(vs1b); sv[2 * kv_dim + c1] = __float2bfloat16(vs2b);
    }
}
void launch_qrgs_kv_local_prep_fused(
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const __hip_bfloat16* kv_in,
    const __hip_bfloat16* v_in,
    const __hip_bfloat16* wk, __hip_bfloat16* sk,
    const __hip_bfloat16* wv, __hip_bfloat16* sv,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap,
    int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    __hip_bfloat16* snap_k, __hip_bfloat16* snap_v,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8,
    int qrgs_stride, int kv_in_stride, bool kv_head_major)
{
    (void)log_n_floor;
    (void)log_alpha;
    int threads = (rel_extent >= 256) ? 256 : 64;
    hipLaunchKernelGGL(qrgs_kv_local_prep_fused_wave64_kernel, dim3(n_heads * T + n_kv_heads), dim3(threads), 0, stream,
                       qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                       kv_in, v_in, wk, sk, wv, sv, k_cache, v_cache,
                       k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       snap_k, snap_v, start_pos, d_pos, T, cache_cap,
                       n_heads, n_kv_heads, d_rel, rel_extent, qk_clip, rel_clip, eps,
                       qrgs_stride, kv_in_stride, kv_head_major);
}

__global__ void sconv_dyn_proj_kv_t1_wave64_kernel(
    const __hip_bfloat16* __restrict__ k_in,
    const __hip_bfloat16* __restrict__ wk_proj,
    const __hip_bfloat16* __restrict__ v_in,
    const __hip_bfloat16* __restrict__ wv_proj,
    __hip_bfloat16* __restrict__ out_kv,
    int dyn_dim, int D)
{
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int idx = blockIdx.x * 4 + wid;
    if (idx >= 2 * dyn_dim) return;
    bool is_v = (idx >= dyn_dim);
    int r = is_v ? (idx - dyn_dim) : idx;
    const uint4* x8 = reinterpret_cast<const uint4*>(is_v ? v_in : k_in);
    const uint4* w8 = reinterpret_cast<const uint4*>((is_v ? wv_proj : wk_proj) + (int64_t)r * D);
    int D8 = D >> 3;
    float acc = 0.0f;
    for (int i = lane; i < D8; i += 64) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        float2 x0 = bf16x2_u32_to_f32x2(xv.x);
        float2 x1 = bf16x2_u32_to_f32x2(xv.y);
        float2 x2 = bf16x2_u32_to_f32x2(xv.z);
        float2 x3 = bf16x2_u32_to_f32x2(xv.w);
        float2 w0 = bf16x2_u32_to_f32x2(wv.x);
        float2 w1 = bf16x2_u32_to_f32x2(wv.y);
        float2 w2 = bf16x2_u32_to_f32x2(wv.z);
        float2 w3 = bf16x2_u32_to_f32x2(wv.w);
        acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, fmaf(x1.x, w1.x, fmaf(x1.y, w1.y, acc))));
        acc = fmaf(x2.x, w2.x, fmaf(x2.y, w2.y, fmaf(x3.x, w3.x, fmaf(x3.y, w3.y, acc))));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) out_kv[idx] = __float2bfloat16(acc);
}

__global__ void qrgs_kv_global_prep_fused_t1_wave64_kernel(
    const __hip_bfloat16* __restrict__ qrgs,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const __hip_bfloat16* __restrict__ rel_proj,
    __hip_bfloat16* __restrict__ Q_out,
    __hip_bfloat16* __restrict__ gate_out,
    __hip_bfloat16* __restrict__ sinks_out,
    __hip_bfloat16* __restrict__ rel_logits_out,
    const __hip_bfloat16* __restrict__ d_K,
    const __hip_bfloat16* __restrict__ d_V,
    const __hip_bfloat16* __restrict__ dyn_w_kv,
    const __hip_bfloat16* __restrict__ wk,
    __hip_bfloat16* __restrict__ sk,
    const __hip_bfloat16* __restrict__ wv,
    __hip_bfloat16* __restrict__ sv,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    uint8_t* __restrict__ k_cache_fp8,
    uint8_t* __restrict__ v_cache_fp8,
    float* __restrict__ k_scale_fp8,
    float* __restrict__ v_scale_fp8,
    const int32_t* __restrict__ block_table,
    int start_pos, const int32_t* __restrict__ d_pos, int cache_cap,
    int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    bool kv_head_major)
{
    int bx = blockIdx.x;
    int tid = threadIdx.x;
    int pos = d_pos ? *d_pos : start_pos;
    if (bx < n_heads) {
        int h = bx;
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        float tau = 1.0f + log_alpha * logf(ratio);
        int q_dim = n_heads * 128;
        int r_dim = n_heads * d_rel;
        __shared__ float s_r[64];
        if (tid < 64) {
            const uint32_t* q_in = reinterpret_cast<const uint32_t*>(qrgs + (int64_t)h * 128);
            const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
            uint32_t* q_dst = reinterpret_cast<uint32_t*>(Q_out + (int64_t)h * 128);
            float2 qv = bf16x2_u32_to_f32x2(q_in[tid]);
            float2 qsv = bf16x2_u32_to_f32x2(qs_u32[tid]);
            float v0 = qv.x * qsv.x;
            float v1 = qv.y * qsv.y;
            float sum_sq = __shfl(warp_reduce_sum(fmaf(v0, v0, v1 * v1)), 0);
            float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
            q_dst[tid] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

            const uint32_t* g_in = reinterpret_cast<const uint32_t*>(qrgs + q_dim + r_dim + (int64_t)h * 128);
            uint32_t* g_dst = reinterpret_cast<uint32_t*>(gate_out + (int64_t)h * 128);
            g_dst[tid] = g_in[tid];
            if (tid == 0) sinks_out[h] = qrgs[2 * q_dim + r_dim + h];

            const __hip_bfloat16* r_in = qrgs + q_dim + (int64_t)h * d_rel;
            const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
            float rv = (tid < d_rel) ? (__bfloat162float(r_in[tid]) * __bfloat162float(rs_ptr[tid])) : 0.0f;
            float r_sq = __shfl(warp_reduce_sum(rv * rv), 0);
            float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
            if (tid < d_rel) s_r[tid] = __bfloat162float(__float2bfloat16(rv * r_sc));
        }
        __syncthreads();
        __hip_bfloat16* rl_dst = rel_logits_out + (int64_t)h * rel_extent;
        if ((rel_extent & 1) == 0) {
            int re2 = rel_extent >> 1;
            uint32_t* rl2 = reinterpret_cast<uint32_t*>(rl_dst);
            for (int c = tid; c < re2; c += blockDim.x) {
                float acc0 = 0.0f, acc1 = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    float rk = s_r[k];
                    uint32_t pv = reinterpret_cast<const uint32_t*>(rel_proj + (int64_t)k * rel_extent)[c];
                    float2 pf = bf16x2_u32_to_f32x2(pv);
                    acc0 = fmaf(rk, pf.x, acc0);
                    acc1 = fmaf(rk, pf.y, acc1);
                }
                rl2[c] = f32x2_to_bf16x2_u32(acc0, acc1);
            }
        } else {
            for (int c = tid; c < rel_extent; c += blockDim.x) {
                float acc = 0.0f;
                for (int k = 0; k < d_rel; ++k) {
                    acc = fmaf(s_r[k], __bfloat162float(rel_proj[(int64_t)k * rel_extent + c]), acc);
                }
                rl_dst[c] = __float2bfloat16(acc);
            }
        }
        return;
    }

    int h = bx - n_heads;
    if (h >= n_kv_heads || tid >= 64) return;
    int lane = tid;
    int kv_dim = n_kv_heads * 128;
    int c0 = h * 128 + lane * 2;
    int c1 = c0 + 1;
    int dyn_dim = n_kv_heads * 4;
    const float inv_3 = 1.0f / 3.0f;

    const __hip_bfloat16* dwk = dyn_w_kv + h * 4;
    const __hip_bfloat16* dwv = dyn_w_kv + dyn_dim + h * 4;
    float dkw0 = __bfloat162float(dwk[0]), dkw1 = __bfloat162float(dwk[1]);
    float dkw2 = __bfloat162float(dwk[2]), dkw3 = __bfloat162float(dwk[3]);
    float dvw0 = __bfloat162float(dwv[0]), dvw1 = __bfloat162float(dwv[1]);
    float dvw2 = __bfloat162float(dwv[2]), dvw3 = __bfloat162float(dwv[3]);

    uint32_t ku = reinterpret_cast<const uint32_t*>(d_K + h * 128)[lane];
    uint32_t vu = reinterpret_cast<const uint32_t*>(d_V + h * 128)[lane];
    float2 kf = bf16x2_u32_to_f32x2(ku);
    float2 vf = bf16x2_u32_to_f32x2(vu);

    float ks0 = __bfloat162float(sk[0 * kv_dim + c0]), ks1 = __bfloat162float(sk[1 * kv_dim + c0]), ks2 = __bfloat162float(sk[2 * kv_dim + c0]);
    float ks0b = __bfloat162float(sk[0 * kv_dim + c1]), ks1b = __bfloat162float(sk[1 * kv_dim + c1]), ks2b = __bfloat162float(sk[2 * kv_dim + c1]);
    float ko0 = ((__bfloat162float(wk[0 * kv_dim + c0]) + dkw0) * kf.x + (__bfloat162float(wk[1 * kv_dim + c0]) + dkw1) * ks2 +
                 (__bfloat162float(wk[2 * kv_dim + c0]) + dkw2) * ks1 + (__bfloat162float(wk[3 * kv_dim + c0]) + dkw3) * ks0 + kf.x) * inv_3;
    float ko1 = ((__bfloat162float(wk[0 * kv_dim + c1]) + dkw0) * kf.y + (__bfloat162float(wk[1 * kv_dim + c1]) + dkw1) * ks2b +
                 (__bfloat162float(wk[2 * kv_dim + c1]) + dkw2) * ks1b + (__bfloat162float(wk[3 * kv_dim + c1]) + dkw3) * ks0b + kf.y) * inv_3;
    sk[0 * kv_dim + c0] = __float2bfloat16(ks1); sk[1 * kv_dim + c0] = __float2bfloat16(ks2); sk[2 * kv_dim + c0] = __float2bfloat16(kf.x);
    sk[0 * kv_dim + c1] = __float2bfloat16(ks1b); sk[1 * kv_dim + c1] = __float2bfloat16(ks2b); sk[2 * kv_dim + c1] = __float2bfloat16(kf.y);

    float vs0 = __bfloat162float(sv[0 * kv_dim + c0]), vs1 = __bfloat162float(sv[1 * kv_dim + c0]), vs2 = __bfloat162float(sv[2 * kv_dim + c0]);
    float vs0b = __bfloat162float(sv[0 * kv_dim + c1]), vs1b = __bfloat162float(sv[1 * kv_dim + c1]), vs2b = __bfloat162float(sv[2 * kv_dim + c1]);
    float vo0 = ((__bfloat162float(wv[0 * kv_dim + c0]) + dvw0) * vf.x + (__bfloat162float(wv[1 * kv_dim + c0]) + dvw1) * vs2 +
                 (__bfloat162float(wv[2 * kv_dim + c0]) + dvw2) * vs1 + (__bfloat162float(wv[3 * kv_dim + c0]) + dvw3) * vs0 + vf.x) * inv_3;
    float vo1 = ((__bfloat162float(wv[0 * kv_dim + c1]) + dvw0) * vf.y + (__bfloat162float(wv[1 * kv_dim + c1]) + dvw1) * vs2b +
                 (__bfloat162float(wv[2 * kv_dim + c1]) + dvw2) * vs1b + (__bfloat162float(wv[3 * kv_dim + c1]) + dvw3) * vs0b + vf.y) * inv_3;
    sv[0 * kv_dim + c0] = __float2bfloat16(vs1); sv[1 * kv_dim + c0] = __float2bfloat16(vs2); sv[2 * kv_dim + c0] = __float2bfloat16(vf.x);
    sv[0 * kv_dim + c1] = __float2bfloat16(vs1b); sv[1 * kv_dim + c1] = __float2bfloat16(vs2b); sv[2 * kv_dim + c1] = __float2bfloat16(vf.y);

    ko0 = __bfloat162float(__float2bfloat16(ko0));
    ko1 = __bfloat162float(__float2bfloat16(ko1));
    vo0 = __bfloat162float(__float2bfloat16(vo0));
    vo1 = __bfloat162float(__float2bfloat16(vo1));

    float ksq = __shfl(warp_reduce_sum(fmaf(ko0, ko0, ko1 * ko1)), 0);
    float ksc = fminf(1.0f, qk_clip / (sqrtf(ksq) + 1e-6f));
    ko0 *= ksc; ko1 *= ksc;

    float vsq = __shfl(warp_reduce_sum(fmaf(vo0, vo0, vo1 * vo1)), 0);
    float vrstd = rsqrtf(vsq * (1.0f / 128.0f) + eps);
    vo0 *= vrstd; vo1 *= vrstd;

    int64_t slot = block_table ? paged_kv_pos(block_table, pos) : (int64_t)pos;
    if (k_cache_fp8) {
        float kamax = __shfl(warp_reduce_max(fmaxf(fabsf(ko0), fabsf(ko1))), 0);
        float k_sc = fmaxf(kamax / 448.0f, 1e-12f);
        float inv_k = 1.0f / k_sc;
        int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, false, 0, h, n_kv_heads, cache_cap, pos, block_table);
        if (lane == 0) k_scale_fp8[sc_idx] = k_sc;
        uint16_t kp = (uint16_t)f32_to_e4m3(ko0 * inv_k) | ((uint16_t)f32_to_e4m3(ko1 * inv_k) << 8);
        reinterpret_cast<uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane] = kp;

        float vamax = __shfl(warp_reduce_max(fmaxf(fabsf(vo0), fabsf(vo1))), 0);
        float v_sc = fmaxf(vamax / 448.0f, 1e-12f);
        float inv_v = 1.0f / v_sc;
        if (lane == 0) v_scale_fp8[sc_idx] = v_sc;
        uint16_t vp = (uint16_t)f32_to_e4m3(vo0 * inv_v) | ((uint16_t)f32_to_e4m3(vo1 * inv_v) << 8);
        reinterpret_cast<uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane] = vp;
    } else {
        reinterpret_cast<uint32_t*>(k_cache + slot * kv_dim + h * 128)[lane] = f32x2_to_bf16x2_u32(ko0, ko1);
        reinterpret_cast<uint32_t*>(v_cache + slot * kv_dim + h * 128)[lane] = f32x2_to_bf16x2_u32(vo0, vo1);
    }
}

void launch_qrgs_kv_global_prep_fused(
    const __hip_bfloat16* k_in, const __hip_bfloat16* k_sconv_proj,
    const __hip_bfloat16* v_in_act, const __hip_bfloat16* v_sconv_proj,
    __hip_bfloat16* dyn_w_buf,
    const __hip_bfloat16* qrgs,
    const __hip_bfloat16* q_scale,
    const __hip_bfloat16* r_scale,
    const __hip_bfloat16* rel_proj,
    __hip_bfloat16* Q_out,
    __hip_bfloat16* gate_out,
    __hip_bfloat16* sinks_out,
    __hip_bfloat16* rel_logits_out,
    const __hip_bfloat16* d_K, const __hip_bfloat16* d_V,
    const __hip_bfloat16* wk, __hip_bfloat16* sk,
    const __hip_bfloat16* wv, __hip_bfloat16* sv,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int cache_cap,
    int D, int n_heads, int n_kv_heads, int d_rel, int rel_extent,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8,
    const int32_t* block_table, bool kv_head_major)
{
    int dyn_dim = n_kv_heads * 4;
    hipLaunchKernelGGL(sconv_dyn_proj_kv_t1_wave64_kernel, dim3((2 * dyn_dim + 3) / 4), dim3(256), 0, stream,
                       k_in, k_sconv_proj, v_in_act, v_sconv_proj, dyn_w_buf, dyn_dim, D);
    int threads = (rel_extent >= 256) ? 256 : 64;
    hipLaunchKernelGGL(qrgs_kv_global_prep_fused_t1_wave64_kernel, dim3(n_heads + n_kv_heads), dim3(threads), 0, stream,
                       qrgs, q_scale, r_scale, rel_proj, Q_out, gate_out, sinks_out, rel_logits_out,
                       d_K, d_V, dyn_w_buf, wk, sk, wv, sv, k_cache, v_cache,
                       k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8, block_table,
                       start_pos, d_pos, cache_cap, n_heads, n_kv_heads, d_rel, rel_extent,
                       qk_clip, rel_clip, log_n_floor, log_alpha, eps, kv_head_major);
}

void launch_attn_prep_kv_only(
    const __hip_bfloat16* K_in, const __hip_bfloat16* V_in,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8, uint8_t* v_cache_fp8,
    float* k_scale_fp8, float* v_scale_fp8, const int32_t* block_table,
    __hip_bfloat16* k_bf16_out, __hip_bfloat16* v_bf16_out,
    bool kv_head_major)
{
    if (has_wave64() && head_dim == 128) {
        hipLaunchKernelGGL(attn_prep_kv_wave64_kernel, dim3(n_kv_heads, T), dim3(64), 0, stream,
                           K_in, V_in, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                           start_pos, d_pos, T, cache_cap, is_local, n_kv_heads, qk_clip, eps, block_table,
                           k_bf16_out, v_bf16_out, kv_head_major);
        return;
    }
    hipLaunchKernelGGL(attn_prep_kv_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                       K_in, V_in, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       start_pos, d_pos, T, cache_cap, is_local, n_kv_heads, head_dim, qk_clip, eps, block_table,
                       kv_head_major);
}

__global__ void attn_prep_q_r_batched_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const int32_t* __restrict__ d_positions,
    int B, int L, bool is_local,
    int n_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int b = row / L;
    int l = row - b * L;
    int pos = d_positions[b] + l;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    __hip_bfloat16* q_ptr = Q + ((int64_t)row * n_heads + h) * head_dim;
    const __hip_bfloat16* qs_ptr = q_scale + (int64_t)h * head_dim;
    float sum_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum(sum_sq);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(q_ptr[d]) * __bfloat162float(qs_ptr[d]);
        q_ptr[d] = __float2bfloat16(v * scale);
    }

    __hip_bfloat16* r_ptr = R + ((int64_t)row * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float r_sq = 0.0f;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_sq = fmaf(v, v, r_sq);
    }
    r_sq = block_reduce_sum(r_sq);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    for (int d = threadIdx.x; d < d_rel; d += blockDim.x) {
        float v = __bfloat162float(r_ptr[d]) * __bfloat162float(rs_ptr[d]);
        r_ptr[d] = __float2bfloat16(v * r_sc);
    }
}

__global__ void attn_prep_kv_batched_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache_pool,
    __hip_bfloat16* __restrict__ v_cache_pool,
    uint8_t* __restrict__ k_cache_fp8_pool,
    uint8_t* __restrict__ v_cache_fp8_pool,
    float* __restrict__ k_scale_fp8_pool,
    float* __restrict__ v_scale_fp8_pool,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local,
    int n_kv_heads, int head_dim, float qk_clip, float eps,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq,
    bool kv_head_major)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_kv_heads || row >= B * L) return;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int pos = d_positions[b] + l;

    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    int64_t kv_pos = is_local
        ? ((int64_t)slot_id * cache_cap + (pos % cache_cap))
        : (bt ? paged_kv_pos(bt, pos) : ((int64_t)slot_id * cache_cap + pos));

    const __hip_bfloat16* kin = K_in + ((int64_t)row * n_kv_heads + h) * head_dim;
    const __hip_bfloat16* vin = V_in + ((int64_t)row * n_kv_heads + h) * head_dim;

    float k_sq = 0.0f, v_sq = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float kv = __bfloat162float(kin[d]);
        float vv = __bfloat162float(vin[d]);
        k_sq = fmaf(kv, kv, k_sq);
        v_sq = fmaf(vv, vv, v_sq);
    }
    k_sq = block_reduce_sum(k_sq);
    v_sq = block_reduce_sum(v_sq);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq / (float)head_dim + eps);

    if (k_cache_fp8_pool) {
        float km = 0.0f, vm = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            km = fmaxf(km, fabsf(__bfloat162float(kin[d]) * k_sc));
            vm = fmaxf(vm, fabsf(__bfloat162float(vin[d]) * v_rstd));
        }
        float k_amax = block_reduce_max(km);
        float v_amax = block_reduce_max(vm);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, h, n_kv_heads, cache_cap, pos, bt);
        if (threadIdx.x == 0) {
            k_scale_fp8_pool[sc_idx] = ks;
            v_scale_fp8_pool[sc_idx] = vs;
        }
        uint8_t* kdst = k_cache_fp8_pool + sc_idx * head_dim;
        uint8_t* vdst = v_cache_fp8_pool + sc_idx * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = f32_to_e4m3(__bfloat162float(kin[d]) * k_sc * inv_ks);
            vdst[d] = f32_to_e4m3(__bfloat162float(vin[d]) * v_rstd * inv_vs);
        }
    } else {
        __hip_bfloat16* kdst = k_cache_pool + (kv_pos * n_kv_heads + h) * head_dim;
        __hip_bfloat16* vdst = v_cache_pool + (kv_pos * n_kv_heads + h) * head_dim;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            kdst[d] = __float2bfloat16(__bfloat162float(kin[d]) * k_sc);
            vdst[d] = __float2bfloat16(__bfloat162float(vin[d]) * v_rstd);
        }
    }
}

__global__ void attn_prep_q_r_batched_wave64_kernel(
    __hip_bfloat16* __restrict__ Q,
    __hip_bfloat16* __restrict__ R,
    const __hip_bfloat16* __restrict__ q_scale,
    const __hip_bfloat16* __restrict__ r_scale,
    const int32_t* __restrict__ d_positions,
    int B, int L, bool is_local,
    int n_heads, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int lane = threadIdx.x;
    int b = row / L;
    int l = row - b * L;
    int pos = d_positions[b] + l;
    float tau = 1.0f;
    if (!is_local) {
        float ratio = fmaxf(1.0f, (float)(pos + 1) / log_n_floor);
        tau = 1.0f + log_alpha * logf(ratio);
    }

    uint32_t* q_u32 = reinterpret_cast<uint32_t*>(Q + ((int64_t)row * n_heads + h) * 128);
    const uint32_t* qs_u32 = reinterpret_cast<const uint32_t*>(q_scale + (int64_t)h * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    float2 qsv = bf16x2_u32_to_f32x2(qs_u32[lane]);
    float v0 = qv.x * qsv.x;
    float v1 = qv.y * qsv.y;
    float sum_sq = __shfl(warp_reduce_sum(fmaf(v0, v0, v1 * v1)), 0);
    float scale = fminf(1.0f, qk_clip / (sqrtf(sum_sq) + 1e-6f)) * tau;
    q_u32[lane] = f32x2_to_bf16x2_u32(v0 * scale, v1 * scale);

    __hip_bfloat16* r_ptr = R + ((int64_t)row * n_heads + h) * d_rel;
    const __hip_bfloat16* rs_ptr = r_scale + (int64_t)h * d_rel;
    float rv = (lane < d_rel) ? (__bfloat162float(r_ptr[lane]) * __bfloat162float(rs_ptr[lane])) : 0.0f;
    float r_sq = __shfl(warp_reduce_sum(rv * rv), 0);
    float r_sc = fminf(1.0f, rel_clip / (sqrtf(r_sq) + 1e-6f)) * tau;
    if (lane < d_rel) r_ptr[lane] = __float2bfloat16(rv * r_sc);
}

__global__ void attn_prep_kv_batched_wave64_kernel(
    const __hip_bfloat16* __restrict__ K_in,
    const __hip_bfloat16* __restrict__ V_in,
    __hip_bfloat16* __restrict__ k_cache_pool,
    __hip_bfloat16* __restrict__ v_cache_pool,
    uint8_t* __restrict__ k_cache_fp8_pool,
    uint8_t* __restrict__ v_cache_fp8_pool,
    float* __restrict__ k_scale_fp8_pool,
    float* __restrict__ v_scale_fp8_pool,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local,
    int n_kv_heads, float qk_clip, float eps,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq,
    bool kv_head_major)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_kv_heads || row >= B * L) return;
    int lane = threadIdx.x;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int pos = d_positions[b] + l;

    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    int64_t kv_pos = is_local
        ? ((int64_t)slot_id * cache_cap + (pos % cache_cap))
        : (bt ? paged_kv_pos(bt, pos) : ((int64_t)slot_id * cache_cap + pos));

    const uint32_t* kin = reinterpret_cast<const uint32_t*>(K_in + ((int64_t)row * n_kv_heads + h) * 128);
    const uint32_t* vin = reinterpret_cast<const uint32_t*>(V_in + ((int64_t)row * n_kv_heads + h) * 128);
    float2 kv = bf16x2_u32_to_f32x2(kin[lane]);
    float2 vv = bf16x2_u32_to_f32x2(vin[lane]);

    float k_sq = __shfl(warp_reduce_sum(fmaf(kv.x, kv.x, kv.y * kv.y)), 0);
    float v_sq = __shfl(warp_reduce_sum(fmaf(vv.x, vv.x, vv.y * vv.y)), 0);
    float k_sc = fminf(1.0f, qk_clip / (sqrtf(k_sq) + 1e-6f));
    float v_rstd = rsqrtf(v_sq * (1.0f / 128.0f) + eps);
    float k0 = kv.x * k_sc, k1 = kv.y * k_sc;
    float v0 = vv.x * v_rstd, v1 = vv.y * v_rstd;

    if (k_cache_fp8_pool) {
        float k_amax = __shfl(warp_reduce_max(fmaxf(fabsf(k0), fabsf(k1))), 0);
        float v_amax = __shfl(warp_reduce_max(fmaxf(fabsf(v0), fabsf(v1))), 0);
        float ks = (k_amax > 0.0f) ? (k_amax / 448.0f) : 1.0f;
        float vs = (v_amax > 0.0f) ? (v_amax / 448.0f) : 1.0f;
        float inv_ks = 1.0f / ks, inv_vs = 1.0f / vs;
        int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, h, n_kv_heads, cache_cap, pos, bt);
        if (lane == 0) {
            k_scale_fp8_pool[sc_idx] = ks;
            v_scale_fp8_pool[sc_idx] = vs;
        }
        uint16_t* kdst = reinterpret_cast<uint16_t*>(k_cache_fp8_pool + sc_idx * 128);
        uint16_t* vdst = reinterpret_cast<uint16_t*>(v_cache_fp8_pool + sc_idx * 128);
        kdst[lane] = (uint16_t)f32_to_e4m3(k0 * inv_ks) | ((uint16_t)f32_to_e4m3(k1 * inv_ks) << 8);
        vdst[lane] = (uint16_t)f32_to_e4m3(v0 * inv_vs) | ((uint16_t)f32_to_e4m3(v1 * inv_vs) << 8);
    } else {
        uint32_t* kdst = reinterpret_cast<uint32_t*>(k_cache_pool + (kv_pos * n_kv_heads + h) * 128);
        uint32_t* vdst = reinterpret_cast<uint32_t*>(v_cache_pool + (kv_pos * n_kv_heads + h) * 128);
        kdst[lane] = f32x2_to_bf16x2_u32(k0, k1);
        vdst[lane] = f32x2_to_bf16x2_u32(v0, v1);
    }
}

void launch_attn_prep_batched(
    __hip_bfloat16* Q, const __hip_bfloat16* K_in, const __hip_bfloat16* V_in, __hip_bfloat16* R,
    const __hip_bfloat16* q_scale, const __hip_bfloat16* r_scale,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local,
    int n_heads, int n_kv_heads, int head_dim, int d_rel,
    float qk_clip, float rel_clip, float log_n_floor, float log_alpha, float eps,
    hipStream_t stream,
    uint8_t* k_cache_fp8_pool, uint8_t* v_cache_fp8_pool,
    float* k_scale_fp8_pool, float* v_scale_fp8_pool,
    const int32_t* block_tables, int max_blocks_per_seq,
    bool kv_head_major)
{
    if (has_wave64() && head_dim == 128 && d_rel <= 64) {
        if (Q && R) {
            hipLaunchKernelGGL(attn_prep_q_r_batched_wave64_kernel, dim3(n_heads, B * L), dim3(64), 0, stream,
                               Q, R, q_scale, r_scale, d_positions, B, L, is_local,
                               n_heads, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
        }
        hipLaunchKernelGGL(attn_prep_kv_batched_wave64_kernel, dim3(n_kv_heads, B * L), dim3(64), 0, stream,
                           K_in, V_in, k_cache_pool, v_cache_pool,
                           k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                           d_slot_ids, d_positions, B, L, cache_cap, is_local,
                           n_kv_heads, qk_clip, eps, block_tables, max_blocks_per_seq, kv_head_major);
        return;
    }
    hipLaunchKernelGGL(attn_prep_q_r_batched_kernel, dim3(n_heads, B * L), dim3(128), 0, stream,
                       Q, R, q_scale, r_scale, d_positions, B, L, is_local,
                       n_heads, head_dim, d_rel, qk_clip, rel_clip, log_n_floor, log_alpha);
    hipLaunchKernelGGL(attn_prep_kv_batched_kernel, dim3(n_kv_heads, B * L), dim3(128), 0, stream,
                       K_in, V_in, k_cache_pool, v_cache_pool,
                       k_cache_fp8_pool, v_cache_fp8_pool, k_scale_fp8_pool, v_scale_fp8_pool,
                       d_slot_ids, d_positions, B, L, cache_cap, is_local,
                       n_kv_heads, head_dim, qk_clip, eps, block_tables, max_blocks_per_seq, kv_head_major);
}

__global__ void attention_general_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_table, bool kv_head_major = false)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const __hip_bfloat16* q_ptr = Q + ((int64_t)t * n_heads + h) * head_dim;
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    int d = threadIdx.x;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
    float l_val = 1.0f;
    float acc = 0.0f;

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = k_start; kp < k_end; ++kp) {
        int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
        float kv_val = 0.0f;
        float vv_val = 0.0f;
        if (k_cache_fp8) {
            int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp, block_table);
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            if (d < head_dim) {
                kv_val = e4m3_to_f32(k_cache_fp8[sc_idx * head_dim + d]) * ks;
                vv_val = e4m3_to_f32(v_cache_fp8[sc_idx * head_dim + d]) * vs;
            }
        } else {
            const __hip_bfloat16* k_ptr = k_cache + slot * kv_stride + kv_h * head_dim;
            const __hip_bfloat16* v_ptr = v_cache + slot * kv_stride + kv_h * head_dim;
            if (d < head_dim) {
                kv_val = __bfloat162float(k_ptr[d]);
                vv_val = __bfloat162float(v_ptr[d]);
            }
        }
        float dot = block_reduce_sum(qv * kv_val) * inv_sqrt_d;
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            dot += __bfloat162float(r_ptr[dist]);
        }
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv_val;
        m_val = m_new;
    }

    if (d < head_dim) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)t * n_heads + h) * head_dim;
        __hip_bfloat16* o_ptr = out + ((int64_t)t * n_heads + h) * head_dim;
        float gv = __bfloat162float(g_ptr[d]);
        float sig = 1.0f / (1.0f + expf(-gv));
        o_ptr[d] = __float2bfloat16((acc / l_val) * sig);
    }
}

__global__ void attention_decode_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table, bool kv_head_major = false)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int lane = threadIdx.x;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
    float l_val = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8) {
        for (int kp = k_start; kp < k_end; ++kp) {
            int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp, block_table);
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = k_start; kp < k_end; ++kp) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
    float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
    float inv_l = 1.0f / l_val;
    float s0 = 1.0f / (1.0f + expf(-gv.x));
    float s1 = 1.0f / (1.0f + expf(-gv.y));
    o_u32[lane] = f32x2_to_bf16x2_u32((acc0 * inv_l) * s0, (acc1 * inv_l) * s1);
}

__global__ void attention_decode_16wave_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table, bool kv_head_major = false)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8) {
        int kp = k_start + wid;
        for (; kp + 16 < k_end; kp += 32) {
            int64_t i0 = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp, block_table);
            int64_t i1 = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp + 16, block_table);
            float ks0 = k_scale_fp8[i0], vs0 = v_scale_fp8[i0];
            float ks1 = k_scale_fp8[i1], vs1 = v_scale_fp8[i1];
            uint16_t kp0 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i0 * 128)[lane];
            uint16_t vp0 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i0 * 128)[lane];
            uint16_t kp1 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i1 * 128)[lane];
            uint16_t vp1 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i1 * 128)[lane];
            {
                float k0 = e4m3_to_f32(kp0 & 0xFFu) * ks0;
                float k1 = e4m3_to_f32(kp0 >> 8) * ks0;
                float v0 = e4m3_to_f32(vp0 & 0xFFu) * vs0;
                float v1 = e4m3_to_f32(vp0 >> 8) * vs0;
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - kp;
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
            {
                float k0 = e4m3_to_f32(kp1 & 0xFFu) * ks1;
                float k1 = e4m3_to_f32(kp1 >> 8) * ks1;
                float v0 = e4m3_to_f32(vp1 & 0xFFu) * vs1;
                float v1 = e4m3_to_f32(vp1 >> 8) * vs1;
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - (kp + 16);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
        }
        for (; kp < k_end; kp += 16) {
            int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp, block_table);
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = k_start + wid; kp < k_end; kp += 16) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    __shared__ float sm_m[16];
    __shared__ float sm_l[16];
    __shared__ float sm_o0[16][64];
    __shared__ float sm_o1[16][64];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    sm_o0[wid][lane] = acc0;
    sm_o1[wid][lane] = acc1;
    __syncthreads();

    if (wid == 0) {
        float sink_v = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
        float lm = (lane < 16 && sm_l[lane] > 0.0f) ? sm_m[lane] : sink_v;
        float g_m = __shfl(warp_reduce_max(lm), 0);
        float w_lane = (lane < 16 && sm_l[lane] > 0.0f) ? expf(sm_m[lane] - g_m) : 0.0f;
        float wl_lane = (lane < 16) ? (sm_l[lane] * w_lane) : 0.0f;
        float g_l = expf(sink_v - g_m) + __shfl(warp_reduce_sum(wl_lane), 0);
        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 16; ++w) {
            float sc = __shfl(w_lane, w);
            o0 = fmaf(sm_o0[w][lane], sc, o0);
            o1 = fmaf(sm_o1[w][lane], sc, o1);
        }
        const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
        float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
        float inv_l = 1.0f / g_l;
        float s0 = 1.0f / (1.0f + expf(-gv.x));
        float s1 = 1.0f / (1.0f + expf(-gv.y));
        o_u32[lane] = f32x2_to_bf16x2_u32((o0 * inv_l) * s0, (o1 * inv_l) * s1);
    }
}

__global__ void attention_decode_4wave_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8) {
        for (int kp = k_start + wid; kp < k_end; kp += 4) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = k_start + wid; kp < k_end; kp += 4) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_o0[4][64];
    __shared__ float sm_o1[4][64];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    sm_o0[wid][lane] = acc0;
    sm_o1[wid][lane] = acc1;
    __syncthreads();

    if (wid == 0) {
        float g_m = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) g_m = fmaxf(g_m, sm_m[w]);
        }
        float g_l = expf(__bfloat162float(sinks[(int64_t)t * n_heads + h]) - g_m);
        float o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - g_m);
                g_l += sm_l[w] * sc;
                o0 = fmaf(sm_o0[w][lane], sc, o0);
                o1 = fmaf(sm_o1[w][lane], sc, o1);
            }
        }
        const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
        float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
        float inv_l = 1.0f / g_l;
        float s0 = 1.0f / (1.0f + expf(-gv.x));
        float s1 = 1.0f / (1.0f + expf(-gv.y));
        o_u32[lane] = f32x2_to_bf16x2_u32((o0 * inv_l) * s0, (o1 * inv_l) * s1);
    }
}

constexpr int kAttnSplits = 8;
constexpr int kAttnSplitsGlobal = 32;

__global__ void attention_splitk_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent, int n_splits,
    const int32_t* __restrict__ block_table, bool kv_head_major = false)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int s = blockIdx.z;
    if (h >= n_heads || t >= T || s >= n_splits) return;
    int lane = threadIdx.x;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int k_len = k_end - k_start;
    int chunk = (k_len + n_splits - 1) / n_splits;
    int kp_lo = k_start + s * chunk;
    int kp_hi = min(k_end, kp_lo + chunk);

    float* out_s = split_scratch + (((int64_t)t * n_heads + h) * n_splits + s) * 130;
    if (kp_lo >= kp_hi) {
        if (lane == 0) {
            out_s[0] = -3.402823466e38f;
            out_s[1] = 0.0f;
        }
        return;
    }

    int kv_h = h / (n_heads / n_kv_heads);
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8) {
        int kp = kp_lo;
        for (; kp + 3 < kp_hi; kp += 4) {
            int64_t i0 = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp + 0, block_table);
            int64_t i1 = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp + 1, block_table);
            int64_t i2 = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp + 2, block_table);
            int64_t i3 = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp + 3, block_table);
            float ks0 = k_scale_fp8[i0], vs0 = v_scale_fp8[i0];
            float ks1 = k_scale_fp8[i1], vs1 = v_scale_fp8[i1];
            float ks2 = k_scale_fp8[i2], vs2 = v_scale_fp8[i2];
            float ks3 = k_scale_fp8[i3], vs3 = v_scale_fp8[i3];
            uint16_t kp0 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i0 * 128)[lane];
            uint16_t vp0 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i0 * 128)[lane];
            uint16_t kp1 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i1 * 128)[lane];
            uint16_t vp1 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i1 * 128)[lane];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i2 * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i2 * 128)[lane];
            uint16_t kp3 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + i3 * 128)[lane];
            uint16_t vp3 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + i3 * 128)[lane];

            float ks_a[4] = {ks0, ks1, ks2, ks3};
            float vs_a[4] = {vs0, vs1, vs2, vs3};
            uint16_t kp_a[4] = {kp0, kp1, kp2, kp3};
            uint16_t vp_a[4] = {vp0, vp1, vp2, vp3};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float k0 = e4m3_to_f32(kp_a[u] & 0xFFu) * ks_a[u];
                float k1 = e4m3_to_f32(kp_a[u] >> 8) * ks_a[u];
                float v0 = e4m3_to_f32(vp_a[u] & 0xFFu) * vs_a[u];
                float v1 = e4m3_to_f32(vp_a[u] >> 8) * vs_a[u];
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - (kp + u);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = expf(m_val - m_new);
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
        }
        for (; kp < kp_hi; ++kp) {
            int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp, block_table);
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = kp_lo; kp < kp_hi; ++kp) {
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    if (lane == 0) {
        out_s[0] = m_val;
        out_s[1] = l_val;
    }
    out_s[2 + lane * 2] = acc0;
    out_s[2 + lane * 2 + 1] = acc1;
}

__global__ void attention_splitk_gqa3_sub8_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent, int n_splits,
    const int32_t* __restrict__ block_table)
{
    int kv_h = blockIdx.x;
    int t = blockIdx.y;
    int s = blockIdx.z;
    if (kv_h >= n_kv_heads || t >= T || s >= n_splits) return;
    int lane = threadIdx.x;
    int t8 = lane >> 3;
    int d16 = lane & 7;

    int q_pos = (d_pos ? *d_pos : start_pos) + t;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int k_len = k_end - k_start;
    int chunk = (k_len + n_splits - 1) / n_splits;
    int kp_lo = k_start + s * chunk;
    int kp_hi = min(k_end, kp_lo + chunk);

    int h0 = kv_h * 3;
    if (kp_lo >= kp_hi) {
        if (lane == 0) {
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                float* out_s = split_scratch + (((int64_t)t * n_heads + (h0 + g)) * n_splits + s) * 130;
                out_s[0] = -3.402823466e38f;
                out_s[1] = 0.0f;
            }
        }
        return;
    }

    const f32x2_t inv_sqrt_d2 = {0.08838834764831845f, 0.08838834764831845f};
    f32x2_t qv[3][8];
    const __hip_bfloat16* r_ptr[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = h0 + g;
        const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((int64_t)t * n_heads + h) * 128);
        uint4 qa = q4[d16 * 2 + 0];
        uint4 qb = q4[d16 * 2 + 1];
        qv[g][0] = bf16x2_u32_to_vec2(qa.x) * inv_sqrt_d2;
        qv[g][1] = bf16x2_u32_to_vec2(qa.y) * inv_sqrt_d2;
        qv[g][2] = bf16x2_u32_to_vec2(qa.z) * inv_sqrt_d2;
        qv[g][3] = bf16x2_u32_to_vec2(qa.w) * inv_sqrt_d2;
        qv[g][4] = bf16x2_u32_to_vec2(qb.x) * inv_sqrt_d2;
        qv[g][5] = bf16x2_u32_to_vec2(qb.y) * inv_sqrt_d2;
        qv[g][6] = bf16x2_u32_to_vec2(qb.z) * inv_sqrt_d2;
        qv[g][7] = bf16x2_u32_to_vec2(qb.w) * inv_sqrt_d2;
        r_ptr[g] = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
    }

    float m_val[3] = {-3.402823466e38f, -3.402823466e38f, -3.402823466e38f};
    float l_val[3] = {0.0f, 0.0f, 0.0f};
    f32x2_t acc[3][8];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = {0.0f, 0.0f};
    }

    int kv_stride = n_kv_heads * 128;
    int s_pos = is_local ? ((kp_lo + t8) % cache_cap) : 0;
    if (k_cache_fp8) {
        for (int kp = kp_lo + t8; kp < kp_hi; kp += 8) {
            int64_t slot = is_local ? (int64_t)s_pos : paged_kv_pos(block_table, kp);
            if (is_local) { s_pos += 8; while (s_pos >= cache_cap) s_pos -= cache_cap; }
            int64_t sc_idx = slot * n_kv_heads + kv_h;
            float ks = k_scale_fp8[sc_idx];
            float vs = v_scale_fp8[sc_idx];
            uint4 k16 = reinterpret_cast<const uint4*>(k_cache_fp8 + sc_idx * 128)[d16];
            uint4 v16 = reinterpret_cast<const uint4*>(v_cache_fp8 + sc_idx * 128)[d16];
            f32x2_t kv[8] = {
                e4m3x2_to_f32x2(k16.x & 0xFFFFu), e4m3x2_to_f32x2(k16.x >> 16),
                e4m3x2_to_f32x2(k16.y & 0xFFFFu), e4m3x2_to_f32x2(k16.y >> 16),
                e4m3x2_to_f32x2(k16.z & 0xFFFFu), e4m3x2_to_f32x2(k16.z >> 16),
                e4m3x2_to_f32x2(k16.w & 0xFFFFu), e4m3x2_to_f32x2(k16.w >> 16)
            };
            f32x2_t vv[8] = {
                e4m3x2_to_f32x2(v16.x & 0xFFFFu), e4m3x2_to_f32x2(v16.x >> 16),
                e4m3x2_to_f32x2(v16.y & 0xFFFFu), e4m3x2_to_f32x2(v16.y >> 16),
                e4m3x2_to_f32x2(v16.z & 0xFFFFu), e4m3x2_to_f32x2(v16.z >> 16),
                e4m3x2_to_f32x2(v16.w & 0xFFFFu), e4m3x2_to_f32x2(v16.w >> 16)
            };
            int dist = q_pos - kp;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                f32x2_t s2 = qv[g][0] * kv[0];
                s2 += qv[g][1] * kv[1];
                s2 += qv[g][2] * kv[2];
                s2 += qv[g][3] * kv[3];
                s2 += qv[g][4] * kv[4];
                s2 += qv[g][5] * kv[5];
                s2 += qv[g][6] * kv[6];
                s2 += qv[g][7] * kv[7];
                float dot = s2[0] + s2[1];
                dot += __shfl_xor(dot, 4);
                dot += __shfl_xor(dot, 2);
                dot += __shfl_xor(dot, 1);
                dot *= ks;
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[g][dist]);
                float m_new = fmaxf(m_val[g], dot);
                float alpha = (l_val[g] > 0.0f) ? __expf(m_val[g] - m_new) : 0.0f;
                float p = __expf(dot - m_new);
                l_val[g] = fmaf(l_val[g], alpha, p);
                f32x2_t a2 = {alpha, alpha};
                f32x2_t pv2 = {p * vs, p * vs};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][i] = acc[g][i] * a2 + vv[i] * pv2;
                }
                m_val[g] = m_new;
            }
        }
    } else {
        for (int kp = kp_lo + t8; kp < kp_hi; kp += 8) {
            int64_t slot = is_local ? (int64_t)s_pos : paged_kv_pos(block_table, kp);
            if (is_local) { s_pos += 8; while (s_pos >= cache_cap) s_pos -= cache_cap; }
            const uint4* k4 = reinterpret_cast<const uint4*>(k_cache + slot * kv_stride + kv_h * 128);
            const uint4* v4 = reinterpret_cast<const uint4*>(v_cache + slot * kv_stride + kv_h * 128);
            uint4 ka = k4[d16 * 2 + 0], kb = k4[d16 * 2 + 1];
            uint4 va = v4[d16 * 2 + 0], vb = v4[d16 * 2 + 1];
            f32x2_t kv[8] = {
                bf16x2_u32_to_vec2(ka.x), bf16x2_u32_to_vec2(ka.y),
                bf16x2_u32_to_vec2(ka.z), bf16x2_u32_to_vec2(ka.w),
                bf16x2_u32_to_vec2(kb.x), bf16x2_u32_to_vec2(kb.y),
                bf16x2_u32_to_vec2(kb.z), bf16x2_u32_to_vec2(kb.w)
            };
            f32x2_t vv[8] = {
                bf16x2_u32_to_vec2(va.x), bf16x2_u32_to_vec2(va.y),
                bf16x2_u32_to_vec2(va.z), bf16x2_u32_to_vec2(va.w),
                bf16x2_u32_to_vec2(vb.x), bf16x2_u32_to_vec2(vb.y),
                bf16x2_u32_to_vec2(vb.z), bf16x2_u32_to_vec2(vb.w)
            };
            int dist = q_pos - kp;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                f32x2_t s2 = qv[g][0] * kv[0];
                s2 += qv[g][1] * kv[1];
                s2 += qv[g][2] * kv[2];
                s2 += qv[g][3] * kv[3];
                s2 += qv[g][4] * kv[4];
                s2 += qv[g][5] * kv[5];
                s2 += qv[g][6] * kv[6];
                s2 += qv[g][7] * kv[7];
                float dot = s2[0] + s2[1];
                dot += __shfl_xor(dot, 4);
                dot += __shfl_xor(dot, 2);
                dot += __shfl_xor(dot, 1);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[g][dist]);
                float m_new = fmaxf(m_val[g], dot);
                float alpha = (l_val[g] > 0.0f) ? __expf(m_val[g] - m_new) : 0.0f;
                float p = __expf(dot - m_new);
                l_val[g] = fmaf(l_val[g], alpha, p);
                f32x2_t a2 = {alpha, alpha};
                f32x2_t p2 = {p, p};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][i] = acc[g][i] * a2 + vv[i] * p2;
                }
                m_val[g] = m_new;
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ f32x2_t sm_acc[8][64];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (d16 == 0) {
            sm_m[t8] = m_val[g];
            sm_l[t8] = l_val[g];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_acc[t8][d16 * 8 + i] = acc[g][i];
        }
        __syncthreads();
        float m_blk = -3.402823466e38f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (sm_l[u] > 0.0f) m_blk = fmaxf(m_blk, sm_m[u]);
        }
        float l_blk = 0.0f;
        f32x2_t o_pair = {0.0f, 0.0f};
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (sm_l[u] > 0.0f) {
                float w = __expf(sm_m[u] - m_blk);
                l_blk = fmaf(sm_l[u], w, l_blk);
                o_pair += sm_acc[u][lane] * f32x2_t{w, w};
            }
        }
        float* out_s = split_scratch + (((int64_t)t * n_heads + (h0 + g)) * n_splits + s) * 130;
        if (lane == 0) {
            out_s[0] = m_blk;
            out_s[1] = l_blk;
        }
        out_s[2 + lane * 2] = o_pair[0];
        out_s[2 + lane * 2 + 1] = o_pair[1];
        __syncthreads();
    }
}

__global__ void attention_splitk_reduce_kernel(
    const float* __restrict__ split_scratch,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int T, int n_heads, int n_splits,
    uint8_t* __restrict__ out_fp8 = nullptr)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int lane = threadIdx.x;

    const float* base = split_scratch + ((int64_t)t * n_heads + h) * n_splits * 130;
    float sink_v = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
    float m_max = sink_v;
    float l_tot = 0.0f;
    f32x2_t acc = {0.0f, 0.0f};
    if (n_splits <= 64) {
        float ls_lane = (lane < n_splits) ? base[lane * 130 + 1] : 0.0f;
        float ms_lane = (lane < n_splits && ls_lane > 0.0f) ? base[lane * 130] : sink_v;
        m_max = __shfl(warp_reduce_max(ms_lane), 0);
        float w_lane = (lane < n_splits && ls_lane > 0.0f) ? __expf(ms_lane - m_max) : 0.0f;
        l_tot = __expf(sink_v - m_max) + __shfl(warp_reduce_sum(w_lane * ls_lane), 0);
        for (int s = 0; s < n_splits; ++s) {
            float w = __shfl(w_lane, s);
            if (w > 0.0f) {
                f32x2_t v2 = *reinterpret_cast<const f32x2_t*>(base + s * 130 + 2 + lane * 2);
                acc += v2 * f32x2_t{w, w};
            }
        }
    } else {
        for (int s = 0; s < n_splits; ++s) {
            float ls = base[s * 130 + 1];
            if (ls > 0.0f) m_max = fmaxf(m_max, base[s * 130]);
        }
        l_tot = __expf(sink_v - m_max);
        for (int s = 0; s < n_splits; ++s) {
            float ls = base[s * 130 + 1];
            if (ls > 0.0f) {
                float w = __expf(base[s * 130] - m_max);
                l_tot = fmaf(w, ls, l_tot);
                f32x2_t v2 = *reinterpret_cast<const f32x2_t*>(base + s * 130 + 2 + lane * 2);
                acc += v2 * f32x2_t{w, w};
            }
        }
    }
    const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
    float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
    float inv_l = 1.0f / l_tot;
    float s0 = 1.0f / (1.0f + __expf(-gv.x));
    float s1 = 1.0f / (1.0f + __expf(-gv.y));
    float v0 = (acc[0] * inv_l) * s0;
    float v1 = (acc[1] * inv_l) * s1;
    o_u32[lane] = f32x2_to_bf16x2_u32(v0, v1);
    if (out_fp8) {
        uint8_t* o8 = out_fp8 + ((int64_t)t * n_heads + h) * 128 + lane * 2;
#if defined(__gfx950__)
        uint32_t pk = __builtin_amdgcn_cvt_pk_fp8_f32(fminf(fmaxf(v0, -448.0f), 448.0f),
                                                      fminf(fmaxf(v1, -448.0f), 448.0f), 0, false);
        *reinterpret_cast<uint16_t*>(o8) = (uint16_t)(pk & 0xFFFFu);
#else
        o8[0] = ink_f32_to_fp8_e4m3(v0);
        o8[1] = ink_f32_to_fp8_e4m3(v1);
#endif
    }
}

// 4-Wave (block=256) 16-Lane-Coalesced Pair-Fused GQA-3 FlashDecoding Kernel (d8 = tid & 15, t16 = tid >> 4)
__device__ __forceinline__ void unpack_fp8x8_u64(uint32_t lo, uint32_t hi, f32x2_t out[4]) {
#if defined(__gfx950__)
    out[0] = __builtin_amdgcn_cvt_pk_f32_fp8(lo, false);
    out[1] = __builtin_amdgcn_cvt_pk_f32_fp8(lo, true);
    out[2] = __builtin_amdgcn_cvt_pk_f32_fp8(hi, false);
    out[3] = __builtin_amdgcn_cvt_pk_f32_fp8(hi, true);
#else
    out[0] = e4m3x2_to_f32x2(lo & 0xFFFFu);
    out[1] = e4m3x2_to_f32x2(lo >> 16);
    out[2] = e4m3x2_to_f32x2(hi & 0xFFFFu);
    out[3] = e4m3x2_to_f32x2(hi >> 16);
#endif
}

__device__ __forceinline__ float fast_exp2f(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    float r;
    asm("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float reduce16_sum_dpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    return v;
#else
    #pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) v += __shfl_xor(v, mask);
    return v;
#endif
}

template <bool DirectOut, bool IsLocal, bool IsFP8>
__global__ void attention_gqa3_4wave_d8_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    int start_pos, const int32_t* __restrict__ d_slot_ids, const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, int window_size,
    int n_heads, int n_kv_heads, int rel_extent, int n_splits,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq,
    bool kv_head_major = false)
{
    int kv_h = blockIdx.x;
    int row  = blockIdx.y;
    int s    = DirectOut ? 0 : blockIdx.z;
    if (kv_h >= n_kv_heads || row >= B * L || s >= n_splits) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 6;
    int lane = tid & 63;
    int t16  = tid >> 4;
    int d8   = tid & 15;

    int b = (L == 1) ? row : (row / L);
    int l = (L == 1) ? 0   : (row - b * L);
    int slot_id = d_slot_ids ? d_slot_ids[b] : 0;
    int q_pos = (d_positions ? d_positions[b] : start_pos) + l;
    int k_start = IsLocal ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int k_len = k_end - k_start;
    int chunk = DirectOut ? k_len : ((k_len + n_splits - 1) / n_splits);
    int kp_lo = k_start + s * chunk;
    int kp_hi = min(k_end, kp_lo + chunk);

    int h0 = kv_h * 3;
    if (!DirectOut && kp_lo >= kp_hi) {
        if (tid == 0) {
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                float* out_s = split_scratch + (((int64_t)row * n_heads + (h0 + g)) * n_splits + s) * 130;
                out_s[0] = -3.402823466e38f;
                out_s[1] = 0.0f;
            }
        }
        return;
    }

    const float kLog2E = 1.4426950408889634f;
    const float kLn2   = 0.6931471805599453f;
    const f32x2_t inv_sqrt_d_log2e = {0.08838834764831845f * kLog2E, 0.08838834764831845f * kLog2E};
    f32x2_t qv[3][4];
    const __hip_bfloat16* r_ptr[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = h0 + g;
        uint4 qa = reinterpret_cast<const uint4*>(Q + ((int64_t)row * n_heads + h) * 128)[d8];
        qv[g][0] = bf16x2_u32_to_vec2(qa.x) * inv_sqrt_d_log2e;
        qv[g][1] = bf16x2_u32_to_vec2(qa.y) * inv_sqrt_d_log2e;
        qv[g][2] = bf16x2_u32_to_vec2(qa.z) * inv_sqrt_d_log2e;
        qv[g][3] = bf16x2_u32_to_vec2(qa.w) * inv_sqrt_d_log2e;
        r_ptr[g] = rel_logits + ((int64_t)row * n_heads + h) * rel_extent;
    }

    const int32_t* bt = (!IsLocal && block_tables)
        ? (d_slot_ids ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : block_tables)
        : nullptr;
    float m_val[3] = {-3.402823466e38f, -3.402823466e38f, -3.402823466e38f};
    float l_val[3] = {0.0f, 0.0f, 0.0f};
    f32x2_t acc[3][4];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[g][i] = {0.0f, 0.0f};
    }

    int kv_stride = n_kv_heads * 128;
    int64_t slot_base = (int64_t)slot_id * cache_cap;
    int64_t local_hm_base = ((int64_t)slot_id * n_kv_heads + kv_h) * cache_cap;

    __shared__ union {
        struct {
            float ks[256];
            float vs[256];
            __hip_bfloat16 rel[3][256];
            int32_t idx[256];
        } pre;
        struct {
            f32x2_t acc[3][4][64];
            float m[3][4];
            float l[3][4];
        } red;
    } smem;

    if constexpr (IsFP8) {
        const uint8_t* k_d8_base = k_cache_fp8_pool + d8 * 8;
        const uint8_t* v_d8_base = v_cache_fp8_pool + d8 * 8;
        for (int t_base = kp_lo; t_base < kp_hi; t_base += 256) {
            int t_len = min(256, kp_hi - t_base);
            if (tid < t_len) {
                int kp = t_base + tid;
                int64_t sc_idx;
                if constexpr (IsLocal) {
                    int sp = kp % cache_cap;
                    sc_idx = kv_head_major ? (local_hm_base + sp) : ((slot_base + sp) * n_kv_heads + kv_h);
                    smem.pre.idx[tid] = sp;
                } else {
                    sc_idx = fp8_kv_sc_idx(kv_head_major, false, slot_id, kv_h, n_kv_heads, cache_cap, kp, bt);
                    smem.pre.idx[tid] = (int32_t)sc_idx;
                }
                smem.pre.ks[tid] = k_scale_fp8_pool[sc_idx];
                smem.pre.vs[tid] = v_scale_fp8_pool[sc_idx];
                int dist = q_pos - kp;
                #pragma unroll
                for (int g = 0; g < 3; ++g) {
                    smem.pre.rel[g][tid] = (dist >= 0 && dist < rel_extent) ? r_ptr[g][dist] : __float2bfloat16(0.0f);
                }
            }
            __syncthreads();

            if constexpr (IsLocal) {
                int sp0 = t_base % cache_cap;
                if (kv_head_major && sp0 + t_len <= cache_cap) {
                    const uint8_t* kb = k_d8_base + (local_hm_base + sp0) * 128;
                    const uint8_t* vb = v_d8_base + (local_hm_base + sp0) * 128;
                    int tk = t16;
                    for (; tk + 16 < t_len; tk += 32) {
                        u32x2_t k8_0 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(kb + (size_t)tk * 128));
                        u32x2_t k8_1 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(kb + (size_t)(tk + 16) * 128));
                        u32x2_t v8_0 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(vb + (size_t)tk * 128));
                        u32x2_t v8_1 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(vb + (size_t)(tk + 16) * 128));
                        float ks0 = smem.pre.ks[tk], vs0 = smem.pre.vs[tk];
                        float ks1 = smem.pre.ks[tk + 16], vs1 = smem.pre.vs[tk + 16];
                        f32x2_t kv0[4], kv1[4];
                        unpack_fp8x8_u64(k8_0[0], k8_0[1], kv0);
                        unpack_fp8x8_u64(k8_1[0], k8_1[1], kv1);
                        float alp[3], pva[3], pvb[3];
                        #pragma unroll
                        for (int g = 0; g < 3; ++g) {
                            f32x2_t s2a = qv[g][0] * kv0[0] + qv[g][1] * kv0[1] + qv[g][2] * kv0[2] + qv[g][3] * kv0[3];
                            f32x2_t s2b = qv[g][0] * kv1[0] + qv[g][1] * kv1[1] + qv[g][2] * kv1[2] + qv[g][3] * kv1[3];
                            float d0 = fmaf(__bfloat162float(smem.pre.rel[g][tk]), kLog2E, reduce16_sum_dpp(s2a[0] + s2a[1]) * ks0);
                            float d1 = fmaf(__bfloat162float(smem.pre.rel[g][tk + 16]), kLog2E, reduce16_sum_dpp(s2b[0] + s2b[1]) * ks1);
                            float m_new = fmaxf(m_val[g], fmaxf(d0, d1));
                            float alpha = (l_val[g] > 0.0f) ? fast_exp2f(m_val[g] - m_new) : 0.0f;
                            float pa = fast_exp2f(d0 - m_new);
                            float pb = fast_exp2f(d1 - m_new);
                            l_val[g] = fmaf(l_val[g], alpha, pa + pb);
                            m_val[g] = m_new;
                            alp[g] = alpha;
                            pva[g] = pa * vs0;
                            pvb[g] = pb * vs1;
                        }
                        unpack_fp8x8_u64(v8_0[0], v8_0[1], kv0);
                        #pragma unroll
                        for (int g = 0; g < 3; ++g) {
                            f32x2_t a2 = {alp[g], alp[g]};
                            f32x2_t p2 = {pva[g], pva[g]};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) acc[g][i] = acc[g][i] * a2 + kv0[i] * p2;
                        }
                        unpack_fp8x8_u64(v8_1[0], v8_1[1], kv0);
                        #pragma unroll
                        for (int g = 0; g < 3; ++g) {
                            f32x2_t p2 = {pvb[g], pvb[g]};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) acc[g][i] += kv0[i] * p2;
                        }
                    }
                    if (tk < t_len) {
                        u32x2_t k8 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(kb + (size_t)tk * 128));
                        u32x2_t v8 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(vb + (size_t)tk * 128));
                        f32x2_t kv[4];
                        unpack_fp8x8_u64(k8[0], k8[1], kv);
                        float ks = smem.pre.ks[tk];
                        float vs = smem.pre.vs[tk];
                        float alp[3], pv[3];
                        #pragma unroll
                        for (int g = 0; g < 3; ++g) {
                            f32x2_t s2 = qv[g][0] * kv[0] + qv[g][1] * kv[1] + qv[g][2] * kv[2] + qv[g][3] * kv[3];
                            float dot = fmaf(__bfloat162float(smem.pre.rel[g][tk]), kLog2E, reduce16_sum_dpp(s2[0] + s2[1]) * ks);
                            float m_new = fmaxf(m_val[g], dot);
                            float alpha = (l_val[g] > 0.0f) ? fast_exp2f(m_val[g] - m_new) : 0.0f;
                            float p = fast_exp2f(dot - m_new);
                            l_val[g] = fmaf(l_val[g], alpha, p);
                            m_val[g] = m_new;
                            alp[g] = alpha;
                            pv[g] = p * vs;
                        }
                        unpack_fp8x8_u64(v8[0], v8[1], kv);
                        #pragma unroll
                        for (int g = 0; g < 3; ++g) {
                            f32x2_t a2 = {alp[g], alp[g]};
                            f32x2_t p2 = {pv[g], pv[g]};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) acc[g][i] = acc[g][i] * a2 + kv[i] * p2;
                        }
                    }
                } else {
                    for (int tk = t16; tk < t_len; tk += 16) {
                        int sp = smem.pre.idx[tk];
                        int64_t sc_idx = kv_head_major ? (local_hm_base + sp) : ((slot_base + sp) * n_kv_heads + kv_h);
                        u32x2_t k8 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(k_d8_base + sc_idx * 128));
                        u32x2_t v8 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(v_d8_base + sc_idx * 128));
                        f32x2_t kv[4];
                        unpack_fp8x8_u64(k8[0], k8[1], kv);
                        float ks = smem.pre.ks[tk];
                        float vs = smem.pre.vs[tk];
                        float alp[3], pv[3];
                        #pragma unroll
                        for (int g = 0; g < 3; ++g) {
                            f32x2_t s2 = qv[g][0] * kv[0] + qv[g][1] * kv[1] + qv[g][2] * kv[2] + qv[g][3] * kv[3];
                            float dot = reduce16_sum_dpp(s2[0] + s2[1]) * ks;
                            dot = fmaf(__bfloat162float(smem.pre.rel[g][tk]), kLog2E, dot);
                            float m_new = fmaxf(m_val[g], dot);
                            float alpha = (l_val[g] > 0.0f) ? fast_exp2f(m_val[g] - m_new) : 0.0f;
                            float p = fast_exp2f(dot - m_new);
                            l_val[g] = fmaf(l_val[g], alpha, p);
                            m_val[g] = m_new;
                            alp[g] = alpha;
                            pv[g] = p * vs;
                        }
                        unpack_fp8x8_u64(v8[0], v8[1], kv);
                        #pragma unroll
                        for (int g = 0; g < 3; ++g) {
                            f32x2_t a2 = {alp[g], alp[g]};
                            f32x2_t p2 = {pv[g], pv[g]};
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) acc[g][i] = acc[g][i] * a2 + kv[i] * p2;
                        }
                    }
                }
            } else {
                int tk = t16;
                for (; tk + 16 < t_len; tk += 32) {
                    int64_t i0 = (int64_t)smem.pre.idx[tk];
                    int64_t i1 = (int64_t)smem.pre.idx[tk + 16];
                    u32x2_t k8_0 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(k_d8_base + i0 * 128));
                    u32x2_t k8_1 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(k_d8_base + i1 * 128));
                    u32x2_t v8_0 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(v_d8_base + i0 * 128));
                    u32x2_t v8_1 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(v_d8_base + i1 * 128));
                    float ks0 = smem.pre.ks[tk], vs0 = smem.pre.vs[tk];
                    float ks1 = smem.pre.ks[tk + 16], vs1 = smem.pre.vs[tk + 16];
                    f32x2_t kv0[4], kv1[4];
                    unpack_fp8x8_u64(k8_0[0], k8_0[1], kv0);
                    unpack_fp8x8_u64(k8_1[0], k8_1[1], kv1);
                    float alp[3], pva[3], pvb[3];
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        f32x2_t s2a = qv[g][0] * kv0[0] + qv[g][1] * kv0[1] + qv[g][2] * kv0[2] + qv[g][3] * kv0[3];
                        f32x2_t s2b = qv[g][0] * kv1[0] + qv[g][1] * kv1[1] + qv[g][2] * kv1[2] + qv[g][3] * kv1[3];
                        float d0 = fmaf(__bfloat162float(smem.pre.rel[g][tk]), kLog2E, reduce16_sum_dpp(s2a[0] + s2a[1]) * ks0);
                        float d1 = fmaf(__bfloat162float(smem.pre.rel[g][tk + 16]), kLog2E, reduce16_sum_dpp(s2b[0] + s2b[1]) * ks1);
                        float m_new = fmaxf(m_val[g], fmaxf(d0, d1));
                        float alpha = (l_val[g] > 0.0f) ? fast_exp2f(m_val[g] - m_new) : 0.0f;
                        float pa = fast_exp2f(d0 - m_new);
                        float pb = fast_exp2f(d1 - m_new);
                        l_val[g] = fmaf(l_val[g], alpha, pa + pb);
                        m_val[g] = m_new;
                        alp[g] = alpha;
                        pva[g] = pa * vs0;
                        pvb[g] = pb * vs1;
                    }
                    unpack_fp8x8_u64(v8_0[0], v8_0[1], kv0);
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        f32x2_t a2 = {alp[g], alp[g]};
                        f32x2_t p2 = {pva[g], pva[g]};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) acc[g][i] = acc[g][i] * a2 + kv0[i] * p2;
                    }
                    unpack_fp8x8_u64(v8_1[0], v8_1[1], kv0);
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        f32x2_t p2 = {pvb[g], pvb[g]};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) acc[g][i] += kv0[i] * p2;
                    }
                }
                if (tk < t_len) {
                    int64_t sc_idx = (int64_t)smem.pre.idx[tk];
                    u32x2_t k8 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(k_d8_base + sc_idx * 128));
                    u32x2_t v8 = __builtin_nontemporal_load(reinterpret_cast<const u32x2_t*>(v_d8_base + sc_idx * 128));
                    f32x2_t kv[4];
                    unpack_fp8x8_u64(k8[0], k8[1], kv);
                    float ks = smem.pre.ks[tk];
                    float vs = smem.pre.vs[tk];
                    float alp[3], pv[3];
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        f32x2_t s2 = qv[g][0] * kv[0] + qv[g][1] * kv[1] + qv[g][2] * kv[2] + qv[g][3] * kv[3];
                        float dot = fmaf(__bfloat162float(smem.pre.rel[g][tk]), kLog2E, reduce16_sum_dpp(s2[0] + s2[1]) * ks);
                        float m_new = fmaxf(m_val[g], dot);
                        float alpha = (l_val[g] > 0.0f) ? fast_exp2f(m_val[g] - m_new) : 0.0f;
                        float p = fast_exp2f(dot - m_new);
                        l_val[g] = fmaf(l_val[g], alpha, p);
                        m_val[g] = m_new;
                        alp[g] = alpha;
                        pv[g] = p * vs;
                    }
                    unpack_fp8x8_u64(v8[0], v8[1], kv);
                    #pragma unroll
                    for (int g = 0; g < 3; ++g) {
                        f32x2_t a2 = {alp[g], alp[g]};
                        f32x2_t p2 = {pv[g], pv[g]};
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) acc[g][i] = acc[g][i] * a2 + kv[i] * p2;
                    }
                }
            }
            if (t_base + 256 < kp_hi) __syncthreads();
        }
    } else {
        int s_pos0 = IsLocal ? ((kp_lo + t16) % cache_cap) : 0;
        for (int kp = kp_lo + t16; kp < kp_hi; kp += 16) {
            int64_t kv_pos = IsLocal ? (slot_base + s_pos0) : (bt ? paged_kv_pos(bt, kp) : (slot_base + kp));
            if constexpr (IsLocal) { s_pos0 += 16; if (s_pos0 >= cache_cap) s_pos0 -= cache_cap; }
            uint4 ka = reinterpret_cast<const uint4*>(k_cache_pool + kv_pos * kv_stride + kv_h * 128)[d8];
            uint4 va = reinterpret_cast<const uint4*>(v_cache_pool + kv_pos * kv_stride + kv_h * 128)[d8];
            f32x2_t kv[4] = {bf16x2_u32_to_vec2(ka.x), bf16x2_u32_to_vec2(ka.y), bf16x2_u32_to_vec2(ka.z), bf16x2_u32_to_vec2(ka.w)};
            f32x2_t vv[4] = {bf16x2_u32_to_vec2(va.x), bf16x2_u32_to_vec2(va.y), bf16x2_u32_to_vec2(va.z), bf16x2_u32_to_vec2(va.w)};
            int dist = q_pos - kp;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                f32x2_t s2 = qv[g][0] * kv[0] + qv[g][1] * kv[1] + qv[g][2] * kv[2] + qv[g][3] * kv[3];
                float dot = reduce16_sum_dpp(s2[0] + s2[1]);
                if (dist >= 0 && dist < rel_extent) dot = fmaf(__bfloat162float(r_ptr[g][dist]), kLog2E, dot);
                float m_new = fmaxf(m_val[g], dot);
                float alpha = (l_val[g] > 0.0f) ? fast_exp2f(m_val[g] - m_new) : 0.0f;
                float p = fast_exp2f(dot - m_new);
                l_val[g] = fmaf(l_val[g], alpha, p);
                f32x2_t a2 = {alpha, alpha};
                f32x2_t p2 = {p, p};
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[g][i] = acc[g][i] * a2 + vv[i] * p2;
                m_val[g] = m_new;
            }
        }
    }

    // Pre-reduce the 4 subgroups within each 64-lane wave in registers -> only 6 KB LDS!
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int mask = 16; mask <= 32; mask <<= 1) {
            float om = __shfl_xor(m_val[g], mask);
            float ol = __shfl_xor(l_val[g], mask);
            float m_new = fmaxf(m_val[g], om);
            float w_self  = (l_val[g] > 0.0f) ? fast_exp2f(m_val[g] - m_new) : 0.0f;
            float w_other = (ol > 0.0f) ? fast_exp2f(om - m_new) : 0.0f;
            l_val[g] = fmaf(l_val[g], w_self, ol * w_other);
            f32x2_t ws = {w_self, w_self};
            f32x2_t wo = {w_other, w_other};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f32x2_t oa = {__shfl_xor(acc[g][i][0], mask), __shfl_xor(acc[g][i][1], mask)};
                acc[g][i] = acc[g][i] * ws + oa * wo;
            }
            m_val[g] = m_new;
        }
    }

    if constexpr (IsFP8) __syncthreads();
    if (lane < 16) {
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            if (lane == 0) {
                smem.red.m[g][wid] = m_val[g];
                smem.red.l[g][wid] = l_val[g];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                smem.red.acc[g][wid][lane * 4 + i] = acc[g][i];
            }
        }
    }
    __syncthreads();

    if (wid < 3) {
        int g = wid;
        int h = h0 + g;
        float sink_log2 = __bfloat162float(sinks[(int64_t)row * n_heads + h]) * kLog2E;
        float m_blk = DirectOut ? sink_log2 : -3.402823466e38f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (smem.red.l[g][u] > 0.0f) m_blk = fmaxf(m_blk, smem.red.m[g][u]);
        }
        float l_blk = DirectOut ? fast_exp2f(sink_log2 - m_blk) : 0.0f;
        f32x2_t o_pair = {0.0f, 0.0f};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (smem.red.l[g][u] > 0.0f) {
                float w = fast_exp2f(smem.red.m[g][u] - m_blk);
                l_blk = fmaf(smem.red.l[g][u], w, l_blk);
                o_pair += smem.red.acc[g][u][lane] * f32x2_t{w, w};
            }
        }
        if constexpr (DirectOut) {
            const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)row * n_heads + h) * 128);
            uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)row * n_heads + h) * 128);
            float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
            float inv_l = 1.0f / l_blk;
            float s0 = 1.0f / (1.0f + __expf(-gv.x));
            float s1 = 1.0f / (1.0f + __expf(-gv.y));
            o_u32[lane] = f32x2_to_bf16x2_u32((o_pair[0] * inv_l) * s0, (o_pair[1] * inv_l) * s1);
        } else {
            float* out_s = split_scratch + (((int64_t)row * n_heads + h) * n_splits + s) * 130;
            if (lane == 0) {
                out_s[0] = (l_blk > 0.0f) ? (m_blk * kLn2) : -3.402823466e38f;
                out_s[1] = l_blk;
            }
            *reinterpret_cast<f32x2_t*>(out_s + 2 + lane * 2) = o_pair;
        }
    }
}

__global__ void attention_fa2_prefill_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table, bool kv_head_major = false)
{
    int h = blockIdx.x;
    int t_block = blockIdx.y * 16;
    if (h >= n_heads || t_block >= T) return;

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int kv_h = h / (n_heads / n_kv_heads);
    int base_pos = d_pos ? *d_pos : start_pos;
    const float inv_sqrt_d = 0.08838834764831845f;

    int t_q[4];
    int q_pos[4];
    int k_start[4];
    float q0[4], q1[4];
    float m_val[4], l_val[4], acc0[4], acc1[4];
    const __hip_bfloat16* r_ptr[4];

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int t = t_block + wid * 4 + r;
        t_q[r] = t;
        if (t < T) {
            q_pos[r] = base_pos + t;
            k_start[r] = is_local ? max(0, q_pos[r] - window_size + 1) : 0;
            const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)t * n_heads + h) * 128);
            float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
            q0[r] = qv.x;
            q1[r] = qv.y;
            m_val[r] = __bfloat162float(sinks[(int64_t)t * n_heads + h]);
            l_val[r] = 1.0f;
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
            r_ptr[r] = rel_logits + ((int64_t)t * n_heads + h) * rel_extent;
        } else {
            q_pos[r] = -1;
            k_start[r] = 0;
            q0[r] = q1[r] = 0.0f;
            m_val[r] = 0.0f;
            l_val[r] = 1.0f;
            acc0[r] = acc1[r] = 0.0f;
            r_ptr[r] = nullptr;
        }
    }

    int t_last = min(T - 1, t_block + 15);
    int k_min = is_local ? max(0, base_pos + t_block - window_size + 1) : 0;
    int k_max = base_pos + t_last + 1;

    __shared__ float s_K[32][128];
    __shared__ float s_V[32][128];
    int kv_stride = n_kv_heads * 128;

    for (int kp0 = k_min; kp0 < k_max; kp0 += 32) {
        int tile_len = min(32, k_max - kp0);
        for (int idx = threadIdx.x; idx < tile_len * 64; idx += 256) {
            int j = idx >> 6;
            int l = idx & 63;
            int kp = kp0 + j;
            int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
            if (k_cache_fp8) {
                int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp, block_table);
                float ks = k_scale_fp8[sc_idx];
                float vs = v_scale_fp8[sc_idx];
                uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8 + sc_idx * 128)[l];
                uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8 + sc_idx * 128)[l];
                s_K[j][l * 2] = e4m3_to_f32(kp2 & 0xFFu) * ks;
                s_K[j][l * 2 + 1] = e4m3_to_f32(kp2 >> 8) * ks;
                s_V[j][l * 2] = e4m3_to_f32(vp2 & 0xFFu) * vs;
                s_V[j][l * 2 + 1] = e4m3_to_f32(vp2 >> 8) * vs;
            } else {
                const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache + slot * kv_stride + kv_h * 128);
                const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache + slot * kv_stride + kv_h * 128);
                float2 kv = bf16x2_u32_to_f32x2(k_u32[l]);
                float2 vv = bf16x2_u32_to_f32x2(v_u32[l]);
                s_K[j][l * 2] = kv.x;
                s_K[j][l * 2 + 1] = kv.y;
                s_V[j][l * 2] = vv.x;
                s_V[j][l * 2 + 1] = vv.y;
            }
        }
        __syncthreads();

        for (int j = 0; j < tile_len; ++j) {
            int kp = kp0 + j;
            float k0 = s_K[j][lane * 2];
            float k1 = s_K[j][lane * 2 + 1];
            float v0 = s_V[j][lane * 2];
            float v1 = s_V[j][lane * 2 + 1];

            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (t_q[r] < T && kp >= k_start[r] && kp <= q_pos[r]) {
                    float dot = __shfl(warp_reduce_sum(fmaf(q0[r], k0, q1[r] * k1)), 0) * inv_sqrt_d;
                    int dist = q_pos[r] - kp;
                    if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[r][dist]);
                    float mn = fmaxf(m_val[r], dot);
                    float alpha = expf(m_val[r] - mn);
                    float p = expf(dot - mn);
                    l_val[r] = fmaf(l_val[r], alpha, p);
                    acc0[r] = fmaf(acc0[r], alpha, p * v0);
                    acc1[r] = fmaf(acc1[r], alpha, p * v1);
                    m_val[r] = mn;
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int t = t_q[r];
        if (t < T) {
            const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)t * n_heads + h) * 128);
            uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
            float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
            float inv_l = 1.0f / l_val[r];
            float s0 = 1.0f / (1.0f + expf(-gv.x));
            float s1 = 1.0f / (1.0f + expf(-gv.y));
            o_u32[lane] = f32x2_to_bf16x2_u32((acc0[r] * inv_l) * s0, (acc1[r] * inv_l) * s1);
        }
    }
}

typedef short bf16x4_t __attribute__((ext_vector_type(4)));
typedef short bf16x8_t __attribute__((ext_vector_type(8)));

__global__ void attention_fa2_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scale_fp8,
    const float* __restrict__ v_scale_fp8,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_table, bool kv_head_major = false)
{
#if defined(__gfx950__) || defined(__gfx942__) || defined(__gfx940__) || defined(__gfx941__)
    int h = blockIdx.x;
    int t_block = blockIdx.y * 64;
    if (h >= n_heads || t_block >= T) return;

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int q_local = lane & 15;
    int k_grp = lane >> 4;
    int t_q = t_block + wid * 16 + q_local;
    bool q_valid = (t_q < T);

    int kv_h = h / (n_heads / n_kv_heads);
    int base_pos = d_pos ? *d_pos : start_pos;
    int q_pos = base_pos + t_q;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    const float inv_sqrt_d = 0.08838834764831845f;

#if defined(__gfx950__)
    bf16x8_t q_reg[4];
    if (q_valid) {
        const uint4* q_ptr8 = reinterpret_cast<const uint4*>(Q + ((int64_t)t_q * n_heads + h) * 128);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint4 qv = q_ptr8[kt * 4 + k_grp];
            q_reg[kt] = *reinterpret_cast<const bf16x8_t*>(&qv);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) q_reg[kt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }
#else
    bf16x4_t q_lo_reg[4], q_hi_reg[4];
    if (q_valid) {
        const uint2* q_ptr4 = reinterpret_cast<const uint2*>(Q + ((int64_t)t_q * n_heads + h) * 128);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint2 qlo = q_ptr4[kt * 8 + k_grp];
            uint2 qhi = q_ptr4[kt * 8 + 4 + k_grp];
            q_lo_reg[kt] = *reinterpret_cast<const bf16x4_t*>(&qlo);
            q_hi_reg[kt] = *reinterpret_cast<const bf16x4_t*>(&qhi);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            q_lo_reg[kt] = {0, 0, 0, 0};
            q_hi_reg[kt] = {0, 0, 0, 0};
        }
    }
#endif

    float m_val = q_valid ? __bfloat162float(sinks[(int64_t)t_q * n_heads + h]) : 0.0f;
    float l_val = 1.0f;
    f32x4_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const __hip_bfloat16* r_ptr = q_valid ? (rel_logits + ((int64_t)t_q * n_heads + h) * rel_extent) : nullptr;

    int t_last = min(T - 1, t_block + 63);
    int k_min = is_local ? max(0, base_pos + t_block - window_size + 1) : 0;
    int k_max = base_pos + t_last + 1;

    alignas(16) __shared__ short s_K[32][136];
    alignas(16) __shared__ short s_VT[128][40];
#if defined(__gfx950__)
    alignas(16) __shared__ short s_P[4][16][40];
#endif
    int kv_stride = n_kv_heads * 128;

    for (int kp0 = k_min; kp0 < k_max; kp0 += 32) {
        int tile_len = min(32, k_max - kp0);
        if (!k_cache_fp8) {
            for (int idx = threadIdx.x; idx < tile_len * 16; idx += 256) {
                int j = idx >> 4;
                int l = idx & 15;
                int kp = kp0 + j;
                int64_t slot = is_local ? (int64_t)(kp % cache_cap) : paged_kv_pos(block_table, kp);
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache + slot * kv_stride + kv_h * 128);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache + slot * kv_stride + kv_h * 128);
                *reinterpret_cast<uint4*>(&s_K[j][l * 8]) = k_u4[l];
                uint4 vv = v_u4[l];
                const short* vs = reinterpret_cast<const short*>(&vv);
                int d0 = l * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = vs[u];
            }
        } else {
            int j = threadIdx.x >> 3;
            int l = threadIdx.x & 7;
            if (j < tile_len) {
                int kp = kp0 + j;
                int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, 0, kv_h, n_kv_heads, cache_cap, kp, block_table);
                float ks = k_scale_fp8[sc_idx];
                float vs = v_scale_fp8[sc_idx];
                uint4 kv16 = reinterpret_cast<const uint4*>(k_cache_fp8 + sc_idx * 128)[l];
                uint4 vv16 = reinterpret_cast<const uint4*>(v_cache_fp8 + sc_idx * 128)[l];
                uint32_t kw[4] = {kv16.x, kv16.y, kv16.z, kv16.w};
                uint32_t vw[4] = {vv16.x, vv16.y, vv16.z, vv16.w};
                int d0 = l * 16;
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint32_t k4 = kw[u];
                    uint32_t v4 = vw[u];
                    uint32_t kb0 = f32x2_to_bf16x2_u32(e4m3_to_f32(k4 & 0xFFu) * ks, e4m3_to_f32((k4 >> 8) & 0xFFu) * ks);
                    uint32_t kb1 = f32x2_to_bf16x2_u32(e4m3_to_f32((k4 >> 16) & 0xFFu) * ks, e4m3_to_f32((k4 >> 24) & 0xFFu) * ks);
                    *reinterpret_cast<uint2*>(&s_K[j][d0 + u * 4]) = make_uint2(kb0, kb1);
                    uint32_t vb0 = f32x2_to_bf16x2_u32(e4m3_to_f32(v4 & 0xFFu) * vs, e4m3_to_f32((v4 >> 8) & 0xFFu) * vs);
                    uint32_t vb1 = f32x2_to_bf16x2_u32(e4m3_to_f32((v4 >> 16) & 0xFFu) * vs, e4m3_to_f32((v4 >> 24) & 0xFFu) * vs);
                    s_VT[d0 + u * 4 + 0][j] = (short)(vb0 & 0xFFFFu);
                    s_VT[d0 + u * 4 + 1][j] = (short)(vb0 >> 16);
                    s_VT[d0 + u * 4 + 2][j] = (short)(vb1 & 0xFFFFu);
                    s_VT[d0 + u * 4 + 3][j] = (short)(vb1 >> 16);
                }
            } else {
                int d0 = l * 16;
                #pragma unroll
                for (int u = 0; u < 16; ++u) s_VT[d0 + u][j] = 0;
            }
        }
        if (tile_len < 32 && !k_cache_fp8) {
            for (int idx = threadIdx.x; idx < (32 - tile_len) * 16; idx += 256) {
                int j = tile_len + (idx >> 4);
                int d0 = (idx & 15) * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = 0;
            }
        }
        __syncthreads();

#if defined(__gfx950__)
        {
            int wave_t0 = t_block + wid * 16;
            if (base_pos + wave_t0 + 15 >= kp0) {
                f32x4_t s_acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
                f32x4_t s_acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
                bool k0_valid = (q_local < tile_len);
                bool k1_valid = (16 + q_local < tile_len);
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    bf16x8_t k0_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                    bf16x8_t k1_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                    if (k0_valid) k0_reg = *reinterpret_cast<const bf16x8_t*>(&s_K[q_local][kt * 32 + k_grp * 8]);
                    if (k1_valid) k1_reg = *reinterpret_cast<const bf16x8_t*>(&s_K[16 + q_local][kt * 32 + k_grp * 8]);
                    s_acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_reg, q_reg[kt], s_acc0, 0, 0, 0);
                    s_acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_reg, q_reg[kt], s_acc1, 0, 0, 0);
                }

                float loc_max = -3.402823466e38f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int j0 = k_grp * 4 + i;
                    int kp_a = kp0 + j0;
                    if (q_valid && j0 < tile_len && kp_a >= k_start && kp_a <= q_pos) {
                        float sc = s_acc0[i] * inv_sqrt_d;
                        int dist = q_pos - kp_a;
                        if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                        s_acc0[i] = sc;
                        loc_max = fmaxf(loc_max, sc);
                    } else {
                        s_acc0[i] = -3.402823466e38f;
                    }
                    int j1 = 16 + j0;
                    int kp_b = kp0 + j1;
                    if (q_valid && j1 < tile_len && kp_b >= k_start && kp_b <= q_pos) {
                        float sc = s_acc1[i] * inv_sqrt_d;
                        int dist = q_pos - kp_b;
                        if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                        s_acc1[i] = sc;
                        loc_max = fmaxf(loc_max, sc);
                    } else {
                        s_acc1[i] = -3.402823466e38f;
                    }
                }
                loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
                loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

                float m_new = fmaxf(m_val, loc_max);
                const float kLog2E = 1.4426950408889634f;
                float alpha = exp2f((m_val - m_new) * kLog2E);
                l_val *= alpha;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                    o_acc[dt][2] *= alpha;
                    o_acc[dt][3] *= alpha;
                }

                float loc_sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float p0 = (s_acc0[i] > -1e30f) ? exp2f((s_acc0[i] - m_new) * kLog2E) : 0.0f;
                    float p1 = (s_acc1[i] > -1e30f) ? exp2f((s_acc1[i] - m_new) * kLog2E) : 0.0f;
                    loc_sum += p0 + p1;
                    __hip_bfloat16 pb0 = __float2bfloat16(p0);
                    __hip_bfloat16 pb1 = __float2bfloat16(p1);
                    s_P[wid][q_local][k_grp * 4 + i] = *reinterpret_cast<const short*>(&pb0);
                    s_P[wid][q_local][16 + k_grp * 4 + i] = *reinterpret_cast<const short*>(&pb1);
                }
                loc_sum += __shfl_xor(loc_sum, 16);
                loc_sum += __shfl_xor(loc_sum, 32);
                l_val += loc_sum;
                m_val = m_new;

                bf16x8_t p_reg = *reinterpret_cast<const bf16x8_t*>(&s_P[wid][q_local][k_grp * 8]);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    int d_col = dt * 16 + q_local;
                    bf16x8_t v_reg = *reinterpret_cast<const bf16x8_t*>(&s_VT[d_col][k_grp * 8]);
                    o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[dt], 0, 0, 0);
                }
            }
        }
#else
        for (int sub = 0; sub < tile_len; sub += 16) {
            int sub_len = min(16, tile_len - sub);
            int kp_sub = kp0 + sub;
            int wave_t0 = t_block + wid * 16;
            if (base_pos + wave_t0 + 15 < kp_sub) break;

            f32x4_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f};
            int k_row = sub + q_local;
            bool k_row_valid = (q_local < sub_len);
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                bf16x4_t k_lo = {0, 0, 0, 0}, k_hi = {0, 0, 0, 0};
                if (k_row_valid) {
                    int d0 = kt * 32 + k_grp * 4;
                    k_lo[0] = s_K[k_row][d0 + 0]; k_lo[1] = s_K[k_row][d0 + 1];
                    k_lo[2] = s_K[k_row][d0 + 2]; k_lo[3] = s_K[k_row][d0 + 3];
                    k_hi[0] = s_K[k_row][d0 + 16]; k_hi[1] = s_K[k_row][d0 + 17];
                    k_hi[2] = s_K[k_row][d0 + 18]; k_hi[3] = s_K[k_row][d0 + 19];
                }
                s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_lo, q_lo_reg[kt], s_acc, 0, 0, 0);
                s_acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(k_hi, q_hi_reg[kt], s_acc, 0, 0, 0);
            }

            float loc_max = -3.402823466e38f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int j_local = k_grp * 4 + i;
                int kp = kp_sub + j_local;
                if (q_valid && j_local < sub_len && kp >= k_start && kp <= q_pos) {
                    float sc = s_acc[i] * inv_sqrt_d;
                    int dist = q_pos - kp;
                    if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                    s_acc[i] = sc;
                    loc_max = fmaxf(loc_max, sc);
                } else {
                    s_acc[i] = -3.402823466e38f;
                }
            }
            loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
            loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

            float m_new = fmaxf(m_val, loc_max);
            float alpha = expf(m_val - m_new);
            l_val *= alpha;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                o_acc[dt][0] *= alpha;
                o_acc[dt][1] *= alpha;
                o_acc[dt][2] *= alpha;
                o_acc[dt][3] *= alpha;
            }

            float loc_sum = 0.0f;
            bf16x4_t p_reg;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float p = (s_acc[i] > -1e30f) ? expf(s_acc[i] - m_new) : 0.0f;
                loc_sum += p;
                __hip_bfloat16 pb = __float2bfloat16(p);
                p_reg[i] = *reinterpret_cast<const short*>(&pb);
            }
            loc_sum += __shfl_xor(loc_sum, 16);
            loc_sum += __shfl_xor(loc_sum, 32);
            l_val += loc_sum;
            m_val = m_new;

            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                int d_col = dt * 16 + q_local;
                bf16x4_t v_reg;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int j_local = k_grp * 4 + i;
                    v_reg[i] = (j_local < sub_len) ? s_VT[d_col][sub + j_local] : (short)0;
                }
                o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(v_reg, p_reg, o_acc[dt], 0, 0, 0);
            }
        }
#endif
        __syncthreads();
    }

    if (q_valid) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)t_q * n_heads + h) * 128;
        __hip_bfloat16* o_ptr = out + ((int64_t)t_q * n_heads + h) * 128;
        float inv_l = 1.0f / l_val;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d0 = dt * 16 + k_grp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gv = __bfloat162float(g_ptr[d0 + i]);
                float sig = 1.0f / (1.0f + expf(-gv));
                o_ptr[d0 + i] = __float2bfloat16((o_acc[dt][i] * inv_l) * sig);
            }
        }
    }
#endif
}

static bool has_gfx950() {
    static int cached = -1;
    if (cached < 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            cached = (strstr(prop.gcnArchName, "gfx950") != nullptr) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}

bool rocm_is_gfx950() {
    return has_gfx950();
}

static bool has_cdna_mfma_bf16() {
    static int cached = -1;
    if (cached < 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, 0) == hipSuccess) {
            cached = (strstr(prop.gcnArchName, "gfx950") != nullptr ||
                      strstr(prop.gcnArchName, "gfx94") != nullptr) ? 1 : 0;
        } else {
            cached = 0;
        }
    }
    return cached == 1;
}


void launch_attention(
    const __hip_bfloat16* Q,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache,
    const __hip_bfloat16* rel_logits, const __hip_bfloat16* gate, const __hip_bfloat16* sinks,
    __hip_bfloat16* out, float* split_scratch,
    int start_pos, const int32_t* d_pos, int T, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent, hipStream_t stream,
    const uint8_t* k_cache_fp8, const uint8_t* v_cache_fp8,
    const float* k_scale_fp8, const float* v_scale_fp8, const int32_t* block_table,
    bool kv_head_major)
{
    if (has_wave64() && head_dim == 128) {
        if (T >= 16) {
            if (has_cdna_mfma_bf16()) {
                hipLaunchKernelGGL(attention_fa2_mfma_gfx950_kernel, dim3(n_heads, (T + 63) / 64), dim3(256), 0, stream,
                                   Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                                   rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                                   window_size, n_heads, n_kv_heads, rel_extent, block_table, kv_head_major);
                return;
            }
            hipLaunchKernelGGL(attention_fa2_prefill_wave64_kernel, dim3(n_heads, (T + 15) / 16), dim3(256), 0, stream,
                               Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                               rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                               window_size, n_heads, n_kv_heads, rel_extent, block_table, kv_head_major);
            return;
        }
        bool use_split = (split_scratch != nullptr && T <= 8 && (d_pos != nullptr || (start_pos + T) >= 24));
        if (use_split && n_heads == 3 * n_kv_heads) {
            int n_splits = (T == 1) ? (is_local ? 8 : 16) : 8;
            auto launch_d8 = [&](auto d_tag, auto l_tag, auto f_tag) {
                hipLaunchKernelGGL((attention_gqa3_4wave_d8_kernel<d_tag.value, l_tag.value, f_tag.value>),
                                   dim3(n_kv_heads, T, n_splits), dim3(256), 0, stream,
                                   Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                                   rel_logits, gate, sinks, out, split_scratch,
                                   start_pos, nullptr, d_pos, 1, T, cache_cap,
                                   window_size, n_heads, n_kv_heads, rel_extent, n_splits, block_table, 0, kv_head_major);
            };
            if (is_local && k_cache_fp8) launch_d8(std::false_type{}, std::true_type{}, std::true_type{});
            else if (is_local)           launch_d8(std::false_type{}, std::true_type{}, std::false_type{});
            else if (k_cache_fp8)        launch_d8(std::false_type{}, std::false_type{}, std::true_type{});
            else                         launch_d8(std::false_type{}, std::false_type{}, std::false_type{});
            hipLaunchKernelGGL(attention_splitk_reduce_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                               split_scratch, gate, sinks, out, T, n_heads, n_splits);
            return;
        }
        if (T == 1) {
            hipLaunchKernelGGL(attention_decode_16wave_kernel, dim3(n_heads, T), dim3(1024), 0, stream,
                               Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                               rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                               window_size, n_heads, n_kv_heads, rel_extent, block_table, kv_head_major);
            return;
        }
        if (use_split) {
            int n_splits = is_local ? kAttnSplits : kAttnSplitsGlobal;
            hipLaunchKernelGGL(attention_splitk_wave64_kernel, dim3(n_heads, T, n_splits), dim3(64), 0, stream,
                               Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                               rel_logits, split_scratch, start_pos, d_pos, T, cache_cap, is_local,
                               window_size, n_heads, n_kv_heads, rel_extent, n_splits, block_table, kv_head_major);
            hipLaunchKernelGGL(attention_splitk_reduce_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                               split_scratch, gate, sinks, out, T, n_heads, n_splits);
            return;
        }
        hipLaunchKernelGGL(attention_decode_wave64_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                           Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                           rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                           window_size, n_heads, n_kv_heads, rel_extent, block_table, kv_head_major);
        return;
    }
    hipLaunchKernelGGL(attention_general_kernel, dim3(n_heads, T), dim3(head_dim), 0, stream,
                       Q, k_cache, v_cache, k_cache_fp8, v_cache_fp8, k_scale_fp8, v_scale_fp8,
                       rel_logits, gate, sinks, out, start_pos, d_pos, T, cache_cap, is_local,
                       window_size, n_heads, n_kv_heads, head_dim, rel_extent, block_table, kv_head_major);
}

__global__ void attention_batched_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq,
    bool kv_head_major = false)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int q_pos = d_positions[b] + l;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const __hip_bfloat16* q_ptr = Q + ((int64_t)row * n_heads + h) * head_dim;
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)row * n_heads + h) * rel_extent;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    const float inv_sqrt_d = rsqrtf((float)head_dim);

    int d = threadIdx.x;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = __bfloat162float(sinks[(int64_t)row * n_heads + h]);
    float l_val = 1.0f;
    float acc = 0.0f;

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = k_start; kp < k_end; ++kp) {
        int64_t kv_pos = is_local
            ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
            : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
        float kv_val = 0.0f;
        float vv_val = 0.0f;
        if (k_cache_fp8_pool) {
            int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp, bt);
            float ks = __builtin_nontemporal_load(k_scale_fp8_pool + sc_idx);
            float vs = __builtin_nontemporal_load(v_scale_fp8_pool + sc_idx);
            if (d < head_dim) {
                kv_val = e4m3_to_f32(k_cache_fp8_pool[sc_idx * head_dim + d]) * ks;
                vv_val = e4m3_to_f32(v_cache_fp8_pool[sc_idx * head_dim + d]) * vs;
            }
        } else {
            const __hip_bfloat16* k_ptr = k_cache_pool + kv_pos * kv_stride + kv_h * head_dim;
            const __hip_bfloat16* v_ptr = v_cache_pool + kv_pos * kv_stride + kv_h * head_dim;
            if (d < head_dim) {
                kv_val = __bfloat162float(k_ptr[d]);
                vv_val = __bfloat162float(v_ptr[d]);
            }
        }
        float dot = block_reduce_sum(qv * kv_val) * inv_sqrt_d;
        int dist = q_pos - kp;
        if (dist >= 0 && dist < rel_extent) {
            dot += __bfloat162float(r_ptr[dist]);
        }
        float m_new = fmaxf(m_val, dot);
        float alpha = expf(m_val - m_new);
        float p = expf(dot - m_new);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv_val;
        m_val = m_new;
    }

    if (d < head_dim) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)row * n_heads + h) * head_dim;
        __hip_bfloat16* o_ptr = out + ((int64_t)row * n_heads + h) * head_dim;
        float gv = __bfloat162float(g_ptr[d]);
        float sig = 1.0f / (1.0f + expf(-gv));
        o_ptr[d] = __float2bfloat16((acc / l_val) * sig);
    }
}

__global__ void attention_batched_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq,
    bool kv_head_major = false)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B * L) return;
    int lane = threadIdx.x;
    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int q_pos = d_positions[b] + l;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int kv_h = h / (n_heads / n_kv_heads);

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)row * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)row * n_heads + h) * rel_extent;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = __bfloat162float(sinks[(int64_t)row * n_heads + h]);
    float l_val = 1.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8_pool) {
        int kp = k_start;
        for (; kp + 3 < k_end; kp += 4) {
            int64_t i0 = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp + 0, bt);
            int64_t i1 = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp + 1, bt);
            int64_t i2 = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp + 2, bt);
            int64_t i3 = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp + 3, bt);
            float ks_a[4] = {k_scale_fp8_pool[i0], k_scale_fp8_pool[i1], k_scale_fp8_pool[i2], k_scale_fp8_pool[i3]};
            float vs_a[4] = {v_scale_fp8_pool[i0], v_scale_fp8_pool[i1], v_scale_fp8_pool[i2], v_scale_fp8_pool[i3]};
            uint16_t kp_a[4] = {
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i0 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i1 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i2 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i3 * 128)[lane]};
            uint16_t vp_a[4] = {
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i0 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i1 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i2 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i3 * 128)[lane]};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float k0 = e4m3_to_f32(kp_a[u] & 0xFFu) * ks_a[u];
                float k1 = e4m3_to_f32(kp_a[u] >> 8) * ks_a[u];
                float v0 = e4m3_to_f32(vp_a[u] & 0xFFu) * vs_a[u];
                float v1 = e4m3_to_f32(vp_a[u] >> 8) * vs_a[u];
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - (kp + u);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = expf(m_val - m_new);
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
        }
        for (; kp < k_end; ++kp) {
            int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp, bt);
            float ks = __builtin_nontemporal_load(k_scale_fp8_pool + sc_idx);
            float vs = __builtin_nontemporal_load(v_scale_fp8_pool + sc_idx);
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = k_start; kp < k_end; ++kp) {
            int64_t kv_pos = is_local
                ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
                : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache_pool + kv_pos * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache_pool + kv_pos * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)row * n_heads + h) * 128);
    uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)row * n_heads + h) * 128);
    float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
    float inv_l = 1.0f / l_val;
    float s0 = 1.0f / (1.0f + expf(-gv.x));
    float s1 = 1.0f / (1.0f + expf(-gv.y));
    o_u32[lane] = f32x2_to_bf16x2_u32((acc0 * inv_l) * s0, (acc1 * inv_l) * s1);
}

__global__ void attention_batched_splitk_wave64_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    float* __restrict__ split_scratch,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent, int n_splits,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq,
    bool kv_head_major = false)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    int s = blockIdx.z;
    if (h >= n_heads || row >= B * L || s >= n_splits) return;
    int lane = threadIdx.x;

    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int q_pos = d_positions[b] + l;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int k_len = k_end - k_start;
    int chunk = (k_len + n_splits - 1) / n_splits;
    int kp_lo = k_start + s * chunk;
    int kp_hi = min(k_end, kp_lo + chunk);

    float* out_s = split_scratch + (((int64_t)row * n_heads + h) * n_splits + s) * 130;
    if (kp_lo >= kp_hi) {
        if (lane == 0) {
            out_s[0] = -3.402823466e38f;
            out_s[1] = 0.0f;
        }
        return;
    }

    int kv_h = h / (n_heads / n_kv_heads);
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(Q + ((int64_t)row * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    const __hip_bfloat16* r_ptr = rel_logits + ((int64_t)row * n_heads + h) * rel_extent;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    const float inv_sqrt_d = 0.08838834764831845f;

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    if (k_cache_fp8_pool) {
        int kp = kp_lo;
        for (; kp + 3 < kp_hi; kp += 4) {
            int64_t i0 = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp + 0, bt);
            int64_t i1 = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp + 1, bt);
            int64_t i2 = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp + 2, bt);
            int64_t i3 = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp + 3, bt);
            float ks_a[4] = {k_scale_fp8_pool[i0], k_scale_fp8_pool[i1], k_scale_fp8_pool[i2], k_scale_fp8_pool[i3]};
            float vs_a[4] = {v_scale_fp8_pool[i0], v_scale_fp8_pool[i1], v_scale_fp8_pool[i2], v_scale_fp8_pool[i3]};
            uint16_t kp_a[4] = {
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i0 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i1 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i2 * 128)[lane],
                reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + i3 * 128)[lane]};
            uint16_t vp_a[4] = {
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i0 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i1 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i2 * 128)[lane],
                reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + i3 * 128)[lane]};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float k0 = e4m3_to_f32(kp_a[u] & 0xFFu) * ks_a[u];
                float k1 = e4m3_to_f32(kp_a[u] >> 8) * ks_a[u];
                float v0 = e4m3_to_f32(vp_a[u] & 0xFFu) * vs_a[u];
                float v1 = e4m3_to_f32(vp_a[u] >> 8) * vs_a[u];
                float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
                int dist = q_pos - (kp + u);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
                float m_new = fmaxf(m_val, dot);
                float alpha = expf(m_val - m_new);
                float p = expf(dot - m_new);
                l_val = fmaf(l_val, alpha, p);
                acc0 = fmaf(acc0, alpha, p * v0);
                acc1 = fmaf(acc1, alpha, p * v1);
                m_val = m_new;
            }
        }
        for (; kp < kp_hi; ++kp) {
            int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp, bt);
            float ks = __builtin_nontemporal_load(k_scale_fp8_pool + sc_idx);
            float vs = __builtin_nontemporal_load(v_scale_fp8_pool + sc_idx);
            uint16_t kp2 = reinterpret_cast<const uint16_t*>(k_cache_fp8_pool + sc_idx * 128)[lane];
            uint16_t vp2 = reinterpret_cast<const uint16_t*>(v_cache_fp8_pool + sc_idx * 128)[lane];
            float k0 = e4m3_to_f32(kp2 & 0xFFu) * ks;
            float k1 = e4m3_to_f32(kp2 >> 8) * ks;
            float v0 = e4m3_to_f32(vp2 & 0xFFu) * vs;
            float v1 = e4m3_to_f32(vp2 >> 8) * vs;
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, k0, qv.y * k1)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * v0);
            acc1 = fmaf(acc1, alpha, p * v1);
            m_val = m_new;
        }
    } else {
        for (int kp = kp_lo; kp < kp_hi; ++kp) {
            int64_t kv_pos = is_local
                ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
                : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
            const uint32_t* k_u32 = reinterpret_cast<const uint32_t*>(k_cache_pool + kv_pos * kv_stride + kv_h * 128);
            const uint32_t* v_u32 = reinterpret_cast<const uint32_t*>(v_cache_pool + kv_pos * kv_stride + kv_h * 128);
            float2 kv = bf16x2_u32_to_f32x2(k_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(v_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            int dist = q_pos - kp;
            if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[dist]);
            float m_new = fmaxf(m_val, dot);
            float alpha = expf(m_val - m_new);
            float p = expf(dot - m_new);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = m_new;
        }
    }

    if (lane == 0) {
        out_s[0] = m_val;
        out_s[1] = l_val;
    }
    out_s[2 + lane * 2] = acc0;
    out_s[2 + lane * 2 + 1] = acc1;
}

template <bool DirectOut>
__global__ void attention_batched_splitk_gqa3_sub8_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    float* __restrict__ split_scratch,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent, int n_splits,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq)
{
    int kv_h = blockIdx.x;
    int row = blockIdx.y;
    int s = DirectOut ? 0 : blockIdx.z;
    if (kv_h >= n_kv_heads || row >= B * L || s >= n_splits) return;
    int lane = threadIdx.x;
    int t8 = lane >> 3;
    int d16 = lane & 7;

    int b = row / L;
    int l = row - b * L;
    int slot_id = d_slot_ids[b];
    int q_pos = d_positions[b] + l;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    int k_end = q_pos + 1;
    int k_len = k_end - k_start;
    int chunk = DirectOut ? k_len : ((k_len + n_splits - 1) / n_splits);
    int kp_lo = k_start + s * chunk;
    int kp_hi = min(k_end, kp_lo + chunk);

    int h0 = kv_h * 3;
    if (!DirectOut && kp_lo >= kp_hi) {
        if (lane == 0) {
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                float* out_s = split_scratch + (((int64_t)row * n_heads + (h0 + g)) * n_splits + s) * 130;
                out_s[0] = -3.402823466e38f;
                out_s[1] = 0.0f;
            }
        }
        return;
    }

    const f32x2_t inv_sqrt_d2 = {0.08838834764831845f, 0.08838834764831845f};
    f32x2_t qv[3][8];
    const __hip_bfloat16* r_ptr[3];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        int h = h0 + g;
        const uint4* q4 = reinterpret_cast<const uint4*>(Q + ((int64_t)row * n_heads + h) * 128);
        uint4 qa = q4[d16 * 2 + 0];
        uint4 qb = q4[d16 * 2 + 1];
        qv[g][0] = bf16x2_u32_to_vec2(qa.x) * inv_sqrt_d2;
        qv[g][1] = bf16x2_u32_to_vec2(qa.y) * inv_sqrt_d2;
        qv[g][2] = bf16x2_u32_to_vec2(qa.z) * inv_sqrt_d2;
        qv[g][3] = bf16x2_u32_to_vec2(qa.w) * inv_sqrt_d2;
        qv[g][4] = bf16x2_u32_to_vec2(qb.x) * inv_sqrt_d2;
        qv[g][5] = bf16x2_u32_to_vec2(qb.y) * inv_sqrt_d2;
        qv[g][6] = bf16x2_u32_to_vec2(qb.z) * inv_sqrt_d2;
        qv[g][7] = bf16x2_u32_to_vec2(qb.w) * inv_sqrt_d2;
        r_ptr[g] = rel_logits + ((int64_t)row * n_heads + h) * rel_extent;
    }

    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;
    float m_val[3] = {-3.402823466e38f, -3.402823466e38f, -3.402823466e38f};
    float l_val[3] = {0.0f, 0.0f, 0.0f};
    f32x2_t acc[3][8];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[g][i] = {0.0f, 0.0f};
    }

    int kv_stride = n_kv_heads * 128;
    int64_t slot_base = (int64_t)slot_id * cache_cap;
    int s_pos = is_local ? ((kp_lo + t8) % cache_cap) : 0;
    if (k_cache_fp8_pool) {
        for (int kp = kp_lo + t8; kp < kp_hi; kp += 8) {
            int64_t kv_pos = is_local ? (slot_base + s_pos) : (bt ? paged_kv_pos(bt, kp) : (slot_base + kp));
            if (is_local) { s_pos += 8; while (s_pos >= cache_cap) s_pos -= cache_cap; }
            int64_t sc_idx = kv_pos * n_kv_heads + kv_h;
            float ks = __builtin_nontemporal_load(k_scale_fp8_pool + sc_idx);
            float vs = __builtin_nontemporal_load(v_scale_fp8_pool + sc_idx);
            uint4 k16 = reinterpret_cast<const uint4*>(k_cache_fp8_pool + sc_idx * 128)[d16];
            uint4 v16 = reinterpret_cast<const uint4*>(v_cache_fp8_pool + sc_idx * 128)[d16];
            f32x2_t kv[8] = {
                e4m3x2_to_f32x2(k16.x & 0xFFFFu), e4m3x2_to_f32x2(k16.x >> 16),
                e4m3x2_to_f32x2(k16.y & 0xFFFFu), e4m3x2_to_f32x2(k16.y >> 16),
                e4m3x2_to_f32x2(k16.z & 0xFFFFu), e4m3x2_to_f32x2(k16.z >> 16),
                e4m3x2_to_f32x2(k16.w & 0xFFFFu), e4m3x2_to_f32x2(k16.w >> 16)
            };
            f32x2_t vv[8] = {
                e4m3x2_to_f32x2(v16.x & 0xFFFFu), e4m3x2_to_f32x2(v16.x >> 16),
                e4m3x2_to_f32x2(v16.y & 0xFFFFu), e4m3x2_to_f32x2(v16.y >> 16),
                e4m3x2_to_f32x2(v16.z & 0xFFFFu), e4m3x2_to_f32x2(v16.z >> 16),
                e4m3x2_to_f32x2(v16.w & 0xFFFFu), e4m3x2_to_f32x2(v16.w >> 16)
            };
            int dist = q_pos - kp;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                f32x2_t s2 = qv[g][0] * kv[0];
                s2 += qv[g][1] * kv[1];
                s2 += qv[g][2] * kv[2];
                s2 += qv[g][3] * kv[3];
                s2 += qv[g][4] * kv[4];
                s2 += qv[g][5] * kv[5];
                s2 += qv[g][6] * kv[6];
                s2 += qv[g][7] * kv[7];
                float dot = s2[0] + s2[1];
                dot += __shfl_xor(dot, 4);
                dot += __shfl_xor(dot, 2);
                dot += __shfl_xor(dot, 1);
                dot *= ks;
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[g][dist]);
                float m_new = fmaxf(m_val[g], dot);
                float alpha = (l_val[g] > 0.0f) ? __expf(m_val[g] - m_new) : 0.0f;
                float p = __expf(dot - m_new);
                l_val[g] = fmaf(l_val[g], alpha, p);
                f32x2_t a2 = {alpha, alpha};
                f32x2_t pv2 = {p * vs, p * vs};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][i] = acc[g][i] * a2 + vv[i] * pv2;
                }
                m_val[g] = m_new;
            }
        }
    } else {
        for (int kp = kp_lo + t8; kp < kp_hi; kp += 8) {
            int64_t kv_pos = is_local ? (slot_base + s_pos) : (bt ? paged_kv_pos(bt, kp) : (slot_base + kp));
            if (is_local) { s_pos += 8; while (s_pos >= cache_cap) s_pos -= cache_cap; }
            const uint4* k4 = reinterpret_cast<const uint4*>(k_cache_pool + kv_pos * kv_stride + kv_h * 128);
            const uint4* v4 = reinterpret_cast<const uint4*>(v_cache_pool + kv_pos * kv_stride + kv_h * 128);
            uint4 ka = k4[d16 * 2 + 0], kb = k4[d16 * 2 + 1];
            uint4 va = v4[d16 * 2 + 0], vb = v4[d16 * 2 + 1];
            f32x2_t kv[8] = {
                bf16x2_u32_to_vec2(ka.x), bf16x2_u32_to_vec2(ka.y),
                bf16x2_u32_to_vec2(ka.z), bf16x2_u32_to_vec2(ka.w),
                bf16x2_u32_to_vec2(kb.x), bf16x2_u32_to_vec2(kb.y),
                bf16x2_u32_to_vec2(kb.z), bf16x2_u32_to_vec2(kb.w)
            };
            f32x2_t vv[8] = {
                bf16x2_u32_to_vec2(va.x), bf16x2_u32_to_vec2(va.y),
                bf16x2_u32_to_vec2(va.z), bf16x2_u32_to_vec2(va.w),
                bf16x2_u32_to_vec2(vb.x), bf16x2_u32_to_vec2(vb.y),
                bf16x2_u32_to_vec2(vb.z), bf16x2_u32_to_vec2(vb.w)
            };
            int dist = q_pos - kp;
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                f32x2_t s2 = qv[g][0] * kv[0];
                s2 += qv[g][1] * kv[1];
                s2 += qv[g][2] * kv[2];
                s2 += qv[g][3] * kv[3];
                s2 += qv[g][4] * kv[4];
                s2 += qv[g][5] * kv[5];
                s2 += qv[g][6] * kv[6];
                s2 += qv[g][7] * kv[7];
                float dot = s2[0] + s2[1];
                dot += __shfl_xor(dot, 4);
                dot += __shfl_xor(dot, 2);
                dot += __shfl_xor(dot, 1);
                if (dist >= 0 && dist < rel_extent) dot += __bfloat162float(r_ptr[g][dist]);
                float m_new = fmaxf(m_val[g], dot);
                float alpha = (l_val[g] > 0.0f) ? __expf(m_val[g] - m_new) : 0.0f;
                float p = __expf(dot - m_new);
                l_val[g] = fmaf(l_val[g], alpha, p);
                f32x2_t a2 = {alpha, alpha};
                f32x2_t p2 = {p, p};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[g][i] = acc[g][i] * a2 + vv[i] * p2;
                }
                m_val[g] = m_new;
            }
        }
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ f32x2_t sm_acc[8][64];
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        if (d16 == 0) {
            sm_m[t8] = m_val[g];
            sm_l[t8] = l_val[g];
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_acc[t8][d16 * 8 + i] = acc[g][i];
        }
        __syncthreads();
        int h = h0 + g;
        float m_blk = DirectOut ? __bfloat162float(sinks[(int64_t)row * n_heads + h]) : -3.402823466e38f;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (sm_l[u] > 0.0f) m_blk = fmaxf(m_blk, sm_m[u]);
        }
        float l_blk = DirectOut ? __expf(__bfloat162float(sinks[(int64_t)row * n_heads + h]) - m_blk) : 0.0f;
        f32x2_t o_pair = {0.0f, 0.0f};
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (sm_l[u] > 0.0f) {
                float w = __expf(sm_m[u] - m_blk);
                l_blk = fmaf(sm_l[u], w, l_blk);
                o_pair += sm_acc[u][lane] * f32x2_t{w, w};
            }
        }
        if constexpr (DirectOut) {
            const uint32_t* g_u32 = reinterpret_cast<const uint32_t*>(gate + ((int64_t)row * n_heads + h) * 128);
            uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)row * n_heads + h) * 128);
            float2 gv = bf16x2_u32_to_f32x2(g_u32[lane]);
            float inv_l = 1.0f / l_blk;
            float s0 = 1.0f / (1.0f + __expf(-gv.x));
            float s1 = 1.0f / (1.0f + __expf(-gv.y));
            o_u32[lane] = f32x2_to_bf16x2_u32((o_pair[0] * inv_l) * s0, (o_pair[1] * inv_l) * s1);
        } else {
            float* out_s = split_scratch + (((int64_t)row * n_heads + h) * n_splits + s) * 130;
            if (lane == 0) {
                out_s[0] = m_blk;
                out_s[1] = l_blk;
            }
            out_s[2 + lane * 2] = o_pair[0];
            out_s[2 + lane * 2 + 1] = o_pair[1];
        }
        __syncthreads();
    }
}

__global__ void attention_batched_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    const uint8_t* __restrict__ k_cache_fp8_pool,
    const uint8_t* __restrict__ v_cache_fp8_pool,
    const float* __restrict__ k_scale_fp8_pool,
    const float* __restrict__ v_scale_fp8_pool,
    const __hip_bfloat16* __restrict__ rel_logits,
    const __hip_bfloat16* __restrict__ gate,
    const __hip_bfloat16* __restrict__ sinks,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int rel_extent,
    const int32_t* __restrict__ block_tables, int max_blocks_per_seq,
    bool kv_head_major = false)
{
#if defined(__gfx950__)
    int kv_h = blockIdx.x;
    int b = blockIdx.y;
    if (kv_h >= n_kv_heads || b >= B) return;

    int gqa = n_heads / n_kv_heads;
    int q_rows = gqa * L;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int q_local = lane & 15;
    int k_grp = lane >> 4;
    int q_idx = wid * 16 + q_local;
    bool q_valid = (q_idx < q_rows);

    int h_local = q_valid ? (q_idx / L) : 0;
    int l_idx = q_valid ? (q_idx - h_local * L) : 0;
    int h = kv_h * gqa + h_local;
    int row = b * L + l_idx;

    int slot_id = d_slot_ids[b];
    int base_pos = d_positions[b];
    int q_pos = base_pos + l_idx;
    int k_start = is_local ? max(0, q_pos - window_size + 1) : 0;
    const float inv_sqrt_d = 0.08838834764831845f;
    const int32_t* bt = (!is_local && block_tables) ? (block_tables + (int64_t)slot_id * max_blocks_per_seq) : nullptr;

    bf16x8_t q_reg[4];
    if (q_valid) {
        const uint4* q_ptr8 = reinterpret_cast<const uint4*>(Q + ((int64_t)row * n_heads + h) * 128);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint4 qv = q_ptr8[kt * 4 + k_grp];
            q_reg[kt] = *reinterpret_cast<const bf16x8_t*>(&qv);
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) q_reg[kt] = {0, 0, 0, 0, 0, 0, 0, 0};
    }

    float m_val = q_valid ? __bfloat162float(sinks[(int64_t)row * n_heads + h]) : 0.0f;
    float l_val = 1.0f;
    f32x4_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const __hip_bfloat16* r_ptr = q_valid ? (rel_logits + ((int64_t)row * n_heads + h) * rel_extent) : nullptr;

    int k_min = is_local ? max(0, base_pos - window_size + 1) : 0;
    int k_max = base_pos + L;

    alignas(16) __shared__ short s_K[32][136];
    alignas(16) __shared__ short s_VT[128][40];
    alignas(16) __shared__ short s_P[4][16][40];
    int kv_stride = n_kv_heads * 128;

    for (int kp0 = k_min; kp0 < k_max; kp0 += 32) {
        int tile_len = min(32, k_max - kp0);
        if (!k_cache_fp8_pool) {
            for (int idx = threadIdx.x; idx < tile_len * 16; idx += blockDim.x) {
                int j = idx >> 4;
                int l8 = idx & 15;
                int kp = kp0 + j;
                int64_t kv_pos = is_local
                    ? ((int64_t)slot_id * cache_cap + (kp % cache_cap))
                    : (bt ? paged_kv_pos(bt, kp) : ((int64_t)slot_id * cache_cap + kp));
                const uint4* k_u4 = reinterpret_cast<const uint4*>(k_cache_pool + kv_pos * kv_stride + kv_h * 128);
                const uint4* v_u4 = reinterpret_cast<const uint4*>(v_cache_pool + kv_pos * kv_stride + kv_h * 128);
                *reinterpret_cast<uint4*>(&s_K[j][l8 * 8]) = k_u4[l8];
                uint4 vv = v_u4[l8];
                const short* vs = reinterpret_cast<const short*>(&vv);
                int d0 = l8 * 8;
                #pragma unroll
                for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = vs[u];
            }
            if (tile_len < 32) {
                for (int idx = threadIdx.x; idx < (32 - tile_len) * 16; idx += blockDim.x) {
                    int j = tile_len + (idx >> 4);
                    int d0 = (idx & 15) * 8;
                    #pragma unroll
                    for (int u = 0; u < 8; ++u) s_VT[d0 + u][j] = 0;
                }
            }
        } else {
            for (int idx = threadIdx.x; idx < 32 * 8; idx += blockDim.x) {
                int j = idx >> 3;
                int l16 = idx & 7;
                if (j < tile_len) {
                    int kp = kp0 + j;
                    int64_t sc_idx = fp8_kv_sc_idx(kv_head_major, is_local, slot_id, kv_h, n_kv_heads, cache_cap, kp, bt);
                    float ks = k_scale_fp8_pool[sc_idx];
                    float vs = v_scale_fp8_pool[sc_idx];
                    uint4 kv16 = reinterpret_cast<const uint4*>(k_cache_fp8_pool + sc_idx * 128)[l16];
                    uint4 vv16 = reinterpret_cast<const uint4*>(v_cache_fp8_pool + sc_idx * 128)[l16];
                    uint32_t kw[4] = {kv16.x, kv16.y, kv16.z, kv16.w};
                    uint32_t vw[4] = {vv16.x, vv16.y, vv16.z, vv16.w};
                    int d0 = l16 * 16;
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        uint32_t k4 = kw[u];
                        uint32_t v4 = vw[u];
                        uint32_t kb0 = f32x2_to_bf16x2_u32(e4m3_to_f32(k4 & 0xFFu) * ks, e4m3_to_f32((k4 >> 8) & 0xFFu) * ks);
                        uint32_t kb1 = f32x2_to_bf16x2_u32(e4m3_to_f32((k4 >> 16) & 0xFFu) * ks, e4m3_to_f32((k4 >> 24) & 0xFFu) * ks);
                        *reinterpret_cast<uint2*>(&s_K[j][d0 + u * 4]) = make_uint2(kb0, kb1);
                        uint32_t vb0 = f32x2_to_bf16x2_u32(e4m3_to_f32(v4 & 0xFFu) * vs, e4m3_to_f32((v4 >> 8) & 0xFFu) * vs);
                        uint32_t vb1 = f32x2_to_bf16x2_u32(e4m3_to_f32((v4 >> 16) & 0xFFu) * vs, e4m3_to_f32((v4 >> 24) & 0xFFu) * vs);
                        s_VT[d0 + u * 4 + 0][j] = (short)(vb0 & 0xFFFFu);
                        s_VT[d0 + u * 4 + 1][j] = (short)(vb0 >> 16);
                        s_VT[d0 + u * 4 + 2][j] = (short)(vb1 & 0xFFFFu);
                        s_VT[d0 + u * 4 + 3][j] = (short)(vb1 >> 16);
                    }
                } else {
                    int d0 = l16 * 16;
                    #pragma unroll
                    for (int u = 0; u < 16; ++u) s_VT[d0 + u][j] = 0;
                }
            }
        }
        __syncthreads();

        f32x4_t s_acc0 = {0.0f, 0.0f, 0.0f, 0.0f};
        f32x4_t s_acc1 = {0.0f, 0.0f, 0.0f, 0.0f};
        bool k0_valid = (q_local < tile_len);
        bool k1_valid = (16 + q_local < tile_len);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            bf16x8_t k0_reg = {0, 0, 0, 0, 0, 0, 0, 0};
            bf16x8_t k1_reg = {0, 0, 0, 0, 0, 0, 0, 0};
            if (k0_valid) k0_reg = *reinterpret_cast<const bf16x8_t*>(&s_K[q_local][kt * 32 + k_grp * 8]);
            if (k1_valid) k1_reg = *reinterpret_cast<const bf16x8_t*>(&s_K[16 + q_local][kt * 32 + k_grp * 8]);
            s_acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k0_reg, q_reg[kt], s_acc0, 0, 0, 0);
            s_acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(k1_reg, q_reg[kt], s_acc1, 0, 0, 0);
        }

        float loc_max = -3.402823466e38f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int j0 = k_grp * 4 + i;
            int kp_a = kp0 + j0;
            if (q_valid && j0 < tile_len && kp_a >= k_start && kp_a <= q_pos) {
                float sc = s_acc0[i] * inv_sqrt_d;
                int dist = q_pos - kp_a;
                if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                s_acc0[i] = sc;
                loc_max = fmaxf(loc_max, sc);
            } else {
                s_acc0[i] = -3.402823466e38f;
            }
            int j1 = 16 + j0;
            int kp_b = kp0 + j1;
            if (q_valid && j1 < tile_len && kp_b >= k_start && kp_b <= q_pos) {
                float sc = s_acc1[i] * inv_sqrt_d;
                int dist = q_pos - kp_b;
                if (dist >= 0 && dist < rel_extent) sc += __bfloat162float(r_ptr[dist]);
                s_acc1[i] = sc;
                loc_max = fmaxf(loc_max, sc);
            } else {
                s_acc1[i] = -3.402823466e38f;
            }
        }
        loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 16));
        loc_max = fmaxf(loc_max, __shfl_xor(loc_max, 32));

        float m_new = fmaxf(m_val, loc_max);
        const float kLog2E = 1.4426950408889634f;
        float alpha = exp2f((m_val - m_new) * kLog2E);
        l_val *= alpha;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            o_acc[dt][0] *= alpha;
            o_acc[dt][1] *= alpha;
            o_acc[dt][2] *= alpha;
            o_acc[dt][3] *= alpha;
        }

        float loc_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float p0 = (s_acc0[i] > -1e30f) ? exp2f((s_acc0[i] - m_new) * kLog2E) : 0.0f;
            float p1 = (s_acc1[i] > -1e30f) ? exp2f((s_acc1[i] - m_new) * kLog2E) : 0.0f;
            loc_sum += p0 + p1;
            __hip_bfloat16 pb0 = __float2bfloat16(p0);
            __hip_bfloat16 pb1 = __float2bfloat16(p1);
            s_P[wid][q_local][k_grp * 4 + i] = *reinterpret_cast<const short*>(&pb0);
            s_P[wid][q_local][16 + k_grp * 4 + i] = *reinterpret_cast<const short*>(&pb1);
        }
        loc_sum += __shfl_xor(loc_sum, 16);
        loc_sum += __shfl_xor(loc_sum, 32);
        l_val += loc_sum;
        m_val = m_new;

        bf16x8_t p_reg = *reinterpret_cast<const bf16x8_t*>(&s_P[wid][q_local][k_grp * 8]);
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d_col = dt * 16 + q_local;
            bf16x8_t v_reg = *reinterpret_cast<const bf16x8_t*>(&s_VT[d_col][k_grp * 8]);
            o_acc[dt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v_reg, p_reg, o_acc[dt], 0, 0, 0);
        }
        __syncthreads();
    }

    if (q_valid) {
        const __hip_bfloat16* g_ptr = gate + ((int64_t)row * n_heads + h) * 128;
        __hip_bfloat16* o_ptr = out + ((int64_t)row * n_heads + h) * 128;
        float inv_l = 1.0f / l_val;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            int d0 = dt * 16 + k_grp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float gv = __bfloat162float(g_ptr[d0 + i]);
                float sig = 1.0f / (1.0f + expf(-gv));
                o_ptr[d0 + i] = __float2bfloat16((o_acc[dt][i] * inv_l) * sig);
            }
        }
    }
#endif
}

__device__ __forceinline__ uint4 unpack_fp8x8_to_bf16x8(uint32_t lo, uint32_t hi) {
#if defined(__gfx950__)
    f32x2_t f0 = __builtin_amdgcn_cvt_pk_f32_fp8(lo, false);
    f32x2_t f1 = __builtin_amdgcn_cvt_pk_f32_fp8(lo, true);
    f32x2_t f2 = __builtin_amdgcn_cvt_pk_f32_fp8(hi, false);
    f32x2_t f3 = __builtin_amdgcn_cvt_pk_f32_fp8(hi, true);
    return make_uint4(
        f32x2_to_bf16x2_u32(f0[0], f0[1]),
        f32x2_to_bf16x2_u32(f1[0], f1[1]),
        f32x2_to_bf16x2_u32(f2[0], f2[1]),
        f32x2_to_bf16x2_u32(f3[0], f3[1]));
#else
    f32x2_t f0 = e4m3x2_to_f32x2(lo & 0xFFFFu);
    f32x2_t f1 = e4m3x2_to_f32x2(lo >> 16);
    f32x2_t f2 = e4m3x2_to_f32x2(hi & 0xFFFFu);
    f32x2_t f3 = e4m3x2_to_f32x2(hi >> 16);
    return make_uint4(
        f32x2_to_bf16x2_u32(f0[0], f0[1]),
        f32x2_to_bf16x2_u32(f1[0], f1[1]),
        f32x2_to_bf16x2_u32(f2[0], f2[1]),
        f32x2_to_bf16x2_u32(f3[0], f3[1]));
#endif
}



void launch_attention_batched(
    const __hip_bfloat16* Q,
    const __hip_bfloat16* k_cache_pool, const __hip_bfloat16* v_cache_pool,
    const __hip_bfloat16* rel_logits, const __hip_bfloat16* gate, const __hip_bfloat16* sinks,
    __hip_bfloat16* out, const int32_t* d_slot_ids, const int32_t* d_positions,
    int B, int L, int cache_cap, bool is_local, int window_size,
    int n_heads, int n_kv_heads, int head_dim, int rel_extent, hipStream_t stream,
    const uint8_t* k_cache_fp8_pool, const uint8_t* v_cache_fp8_pool,
    const float* k_scale_fp8_pool, const float* v_scale_fp8_pool,
    const int32_t* block_tables, int max_blocks_per_seq,
    float* split_scratch, bool kv_head_major, uint8_t* out_fp8)
{
    if (has_wave64() && head_dim == 128) {
        int T = B * L;
        if (L <= 2 && n_heads == 3 * n_kv_heads) {
            auto dispatch_d8 = [&](bool direct, int n_splits, float* scratch_ptr) {
                auto go = [&](auto d_tag, auto l_tag, auto f_tag) {
                    hipLaunchKernelGGL((attention_gqa3_4wave_d8_kernel<d_tag.value, l_tag.value, f_tag.value>),
                                       dim3(n_kv_heads, T, n_splits), dim3(256), 0, stream,
                                       Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                                       k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, gate, sinks, out, scratch_ptr,
                                       0, d_slot_ids, d_positions, B, L, cache_cap, window_size,
                                       n_heads, n_kv_heads, rel_extent, n_splits, block_tables, max_blocks_per_seq, kv_head_major);
                };
                if (direct) {
                    if (is_local && k_cache_fp8_pool) go(std::true_type{}, std::true_type{}, std::true_type{});
                    else if (is_local)                go(std::true_type{}, std::true_type{}, std::false_type{});
                    else if (k_cache_fp8_pool)        go(std::true_type{}, std::false_type{}, std::true_type{});
                    else                              go(std::true_type{}, std::false_type{}, std::false_type{});
                } else {
                    if (is_local && k_cache_fp8_pool) go(std::false_type{}, std::true_type{}, std::true_type{});
                    else if (is_local)                go(std::false_type{}, std::true_type{}, std::false_type{});
                    else if (k_cache_fp8_pool)        go(std::false_type{}, std::false_type{}, std::true_type{});
                    else                              go(std::false_type{}, std::false_type{}, std::false_type{});
                }
            };
            if (split_scratch == nullptr) {
                dispatch_d8(true, 1, nullptr);
                return;
            }
            int n_splits = (T <= 4) ? (is_local ? 8 : 16) : ((T <= 16) ? 8 : 4);
            dispatch_d8(false, n_splits, split_scratch);
            hipLaunchKernelGGL(attention_splitk_reduce_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                               split_scratch, gate, sinks, out, T, n_heads, n_splits, out_fp8);
            return;
        }
        if (has_gfx950() && B >= 4 && L >= 1 && n_kv_heads > 0 && (n_heads % n_kv_heads) == 0) {
            int gqa = n_heads / n_kv_heads;
            int q_rows = gqa * L;
            if (q_rows <= 64) {
                int n_waves = (q_rows + 15) / 16;
                hipLaunchKernelGGL(attention_batched_mfma_gfx950_kernel,
                                   dim3(n_kv_heads, B), dim3(n_waves * 64), 0, stream,
                                   Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                                   k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, gate, sinks, out,
                                   d_slot_ids, d_positions, B, L, cache_cap, is_local, window_size,
                                   n_heads, n_kv_heads, rel_extent, block_tables, max_blocks_per_seq, kv_head_major);
                return;
            }
        }
        if (split_scratch != nullptr && T <= 64) {
            int n_splits = is_local ? kAttnSplits : kAttnSplitsGlobal;
            hipLaunchKernelGGL(attention_batched_splitk_wave64_kernel, dim3(n_heads, T, n_splits), dim3(64), 0, stream,
                               Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                               k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, split_scratch,
                               d_slot_ids, d_positions, B, L, cache_cap, is_local, window_size,
                               n_heads, n_kv_heads, rel_extent, n_splits, block_tables, max_blocks_per_seq, kv_head_major);
            hipLaunchKernelGGL(attention_splitk_reduce_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                               split_scratch, gate, sinks, out, T, n_heads, n_splits);
            return;
        }
        hipLaunchKernelGGL(attention_batched_wave64_kernel, dim3(n_heads, T), dim3(64), 0, stream,
                           Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                           k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, gate, sinks, out,
                           d_slot_ids, d_positions, B, L, cache_cap, is_local, window_size,
                           n_heads, n_kv_heads, rel_extent, block_tables, max_blocks_per_seq, kv_head_major);
        return;
    }
    hipLaunchKernelGGL(attention_batched_kernel, dim3(n_heads, B * L), dim3(head_dim), 0, stream,
                       Q, k_cache_pool, v_cache_pool, k_cache_fp8_pool, v_cache_fp8_pool,
                       k_scale_fp8_pool, v_scale_fp8_pool, rel_logits, gate, sinks, out,
                       d_slot_ids, d_positions, B, L, cache_cap, is_local, window_size,
                       n_heads, n_kv_heads, head_dim, rel_extent, block_tables, max_blocks_per_seq, kv_head_major);
}

__global__ void moe_router_logits_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int T, int D, int E)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int e = blockIdx.x * (blockDim.x / warpSize) + wid;
    int t = blockIdx.y;
    if (e >= E || t >= T) return;
    const __hip_bfloat16* xp = x + (int64_t)t * D;
    const __hip_bfloat16* wp = weight + (int64_t)e * D;
    float acc = 0.0f;
    int D8 = D >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(xp);
    const uint4* w8 = reinterpret_cast<const uint4*>(wp);
    for (int i = lane; i < D8; i += warpSize) {
        uint4 xv = x8[i];
        uint4 wv = w8[i];
        float2 x0 = bf16x2_u32_to_f32x2(xv.x);
        float2 x1 = bf16x2_u32_to_f32x2(xv.y);
        float2 x2 = bf16x2_u32_to_f32x2(xv.z);
        float2 x3 = bf16x2_u32_to_f32x2(xv.w);
        float2 w0 = bf16x2_u32_to_f32x2(wv.x);
        float2 w1 = bf16x2_u32_to_f32x2(wv.y);
        float2 w2 = bf16x2_u32_to_f32x2(wv.z);
        float2 w3 = bf16x2_u32_to_f32x2(wv.w);
        acc = fmaf(x0.x, w0.x, acc);
        acc = fmaf(x0.y, w0.y, acc);
        acc = fmaf(x1.x, w1.x, acc);
        acc = fmaf(x1.y, w1.y, acc);
        acc = fmaf(x2.x, w2.x, acc);
        acc = fmaf(x2.y, w2.y, acc);
        acc = fmaf(x3.x, w3.x, acc);
        acc = fmaf(x3.y, w3.y, acc);
    }
    for (int d = (D8 << 3) + lane; d < D; d += warpSize) {
        acc = fmaf(__bfloat162float(xp[d]), __bfloat162float(wp[d]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        logits[(int64_t)t * E + e] = acc;
    }
}

__global__ void moe_router_topk_wave64_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int E, int K, float route_scale)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;
    const float* lp = logits + (int64_t)t * E;

    float s[4];
    float p[4];
    int e_id[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int e = lane + r * 64;
        e_id[r] = e;
        if (e < E) {
            float pr = 1.0f / (1.0f + expf(-lp[e]));
            p[r] = pr;
            s[r] = pr + bias[e];
        } else {
            p[r] = 0.0f;
            s[r] = -1e30f;
        }
    }

    int32_t chosen[16];
    float chosen_w[16];
    float sum_w = 0.0f;

    for (int k = 0; k < K; ++k) {
        float loc_s = s[0];
        float loc_p = p[0];
        int loc_e = e_id[0];
        #pragma unroll
        for (int r = 1; r < 4; ++r) {
            if (s[r] > loc_s || (s[r] == loc_s && e_id[r] < loc_e)) {
                loc_s = s[r];
                loc_p = p[r];
                loc_e = e_id[r];
            }
        }
        float best_s = loc_s;
        float best_p = loc_p;
        int best_e = loc_e;
        for (int off = 32; off > 0; off >>= 1) {
            float os = __shfl_down(best_s, off);
            float op = __shfl_down(best_p, off);
            int oe = __shfl_down(best_e, off);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os;
                best_p = op;
                best_e = oe;
            }
        }
        best_e = __shfl(best_e, 0);
        best_p = __shfl(best_p, 0);
        if (lane == 0) {
            chosen[k] = best_e;
            chosen_w[k] = best_p;
            sum_w += best_p;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (e_id[r] == best_e) s[r] = -1e30f;
        }
    }

    if (lane == 0) {
        float inv_sum = route_scale / fmaxf(sum_w, 1e-20f);
        for (int k = 0; k < K; ++k) {
            topk_ids[(int64_t)t * K + k] = chosen[k];
            topk_weights[(int64_t)t * K + k] = chosen_w[k] * inv_sum;
        }
    }
}

__global__ void moe_router_topk_general_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int E, int K, float route_scale)
{
    int t = blockIdx.x;
    if (t >= T) return;
    if (threadIdx.x != 0) return;
    const float* lp = logits + (int64_t)t * E;
    float s[256];
    float p[256];
    for (int e = 0; e < E; ++e) {
        float pr = 1.0f / (1.0f + expf(-lp[e]));
        p[e] = pr;
        s[e] = pr + bias[e];
    }
    int32_t chosen[16];
    float chosen_w[16];
    float sum_w = 0.0f;
    for (int k = 0; k < K; ++k) {
        float best_s = -1e30f;
        int best_e = 0;
        for (int e = 0; e < E; ++e) {
            if (s[e] > best_s) {
                best_s = s[e];
                best_e = e;
            }
        }
        chosen[k] = best_e;
        chosen_w[k] = p[best_e];
        sum_w += p[best_e];
        s[best_e] = -1e30f;
    }
    float inv_sum = route_scale / fmaxf(sum_w, 1e-20f);
    for (int k = 0; k < K; ++k) {
        topk_ids[(int64_t)t * K + k] = chosen[k];
        topk_weights[(int64_t)t * K + k] = chosen_w[k] * inv_sum;
    }
}

void launch_moe_router_topk_only(
    const float* logits, const float* bias, int32_t* topk_ids, float* topk_weights,
    int T, int E, int K, float route_scale, hipStream_t stream)
{
    if (has_wave64()) {
        hipLaunchKernelGGL(moe_router_topk_wave64_kernel, dim3(T), dim3(64), 0, stream,
                           logits, bias, topk_ids, topk_weights, T, E, K, route_scale);
        return;
    }
    hipLaunchKernelGGL(moe_router_topk_general_kernel, dim3(T), dim3(1), 0, stream,
                       logits, bias, topk_ids, topk_weights, T, E, K, route_scale);
}

__global__ void moe_router_fused_small_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int T, int D, int E, int K, float route_scale)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;

    alignas(16) __shared__ uint4 s_x[512];
    __shared__ float s_logits[128];

    int D8 = D >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);
    for (int i = tid; i < D8; i += 1024) {
        s_x[i] = x8[i];
    }
    __syncthreads();

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int e = wid * 8 + r;
        if (e < E) {
            const uint4* w8 = reinterpret_cast<const uint4*>(weight + (int64_t)e * D);
            f32x2_t acc2 = {0.0f, 0.0f};
            for (int i = lane; i < D8; i += 64) {
                uint4 xv = s_x[i];
                uint4 wv = w8[i];
                acc2 += bf16x2_u32_to_vec2(xv.x) * bf16x2_u32_to_vec2(wv.x);
                acc2 += bf16x2_u32_to_vec2(xv.y) * bf16x2_u32_to_vec2(wv.y);
                acc2 += bf16x2_u32_to_vec2(xv.z) * bf16x2_u32_to_vec2(wv.z);
                acc2 += bf16x2_u32_to_vec2(xv.w) * bf16x2_u32_to_vec2(wv.w);
            }
            float acc = warp_reduce_sum(acc2[0] + acc2[1]);
            if (lane == 0) s_logits[e] = acc;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float p0 = 0.0f, s0 = -1e30f;
        float p1 = 0.0f, s1 = -1e30f;
        if (lane < E) {
            p0 = 1.0f / (1.0f + expf(-s_logits[lane]));
            s0 = p0 + bias[lane];
        }
        int e1 = lane + 64;
        if (e1 < E) {
            p1 = 1.0f / (1.0f + expf(-s_logits[e1]));
            s1 = p1 + bias[e1];
        }
        int32_t chosen[16];
        float chosen_w[16];
        float sum_w = 0.0f;
        for (int k = 0; k < K; ++k) {
            bool pick1 = (s1 > s0);
            float best_s = pick1 ? s1 : s0;
            float best_p = pick1 ? p1 : p0;
            int best_e = pick1 ? e1 : lane;
            for (int off = 32; off > 0; off >>= 1) {
                float os = __shfl_down(best_s, off);
                float op = __shfl_down(best_p, off);
                int oe = __shfl_down(best_e, off);
                if (os > best_s || (os == best_s && oe < best_e)) {
                    best_s = os;
                    best_p = op;
                    best_e = oe;
                }
            }
            best_e = __shfl(best_e, 0);
            best_p = __shfl(best_p, 0);
            if (lane == 0) {
                chosen[k] = best_e;
                chosen_w[k] = best_p;
                sum_w += best_p;
            }
            if (lane == best_e) s0 = -1e30f;
            if (e1 == best_e) s1 = -1e30f;
        }
        if (lane == 0) {
            float inv_sum = route_scale / fmaxf(sum_w, 1e-20f);
            for (int k = 0; k < K; ++k) {
                topk_ids[(int64_t)t * K + k] = chosen[k];
                topk_weights[(int64_t)t * K + k] = chosen_w[k] * inv_sum;
            }
        }
    }
}

void launch_moe_router(
    const __hip_bfloat16* x, const __hip_bfloat16* weight, const float* bias,
    float* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int T, int D, int E, int K, float route_scale, hipStream_t stream)
{
    if (has_wave64() && T <= 8 && (D & 7) == 0) {
        launch_bf16_gemv_fp32(x, weight, logits_scratch, T, E, D, stream);
    } else {
        int nwarps = has_wave64() ? 4 : 8;
        hipLaunchKernelGGL(moe_router_logits_kernel, dim3((E + nwarps - 1) / nwarps, T), dim3(256), 0, stream,
                           x, weight, logits_scratch, T, D, E);
    }
    launch_moe_router_topk_only(logits_scratch, bias, topk_ids, topk_weights, T, E, K, route_scale, stream);
}

__global__ void moe_nvfp4_w13_lds_wave64_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    float* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int tk = blockIdx.y;
    int t = tk / K;

    __shared__ uint4 s_x[512];
    int D8 = D >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);
    if (tid < D8) s_x[tid] = x8[tid];
    __syncthreads();

    int j0 = blockIdx.x * 16 + wid * 2;
    if (j0 >= inter) return;
    bool has_j1 = (j0 + 1 < inter);

    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];
    float gscale = w13_amax[expert] / w13_denom[0];
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    int64_t exp_base = (int64_t)expert * (2 * inter);

    const uint2* wg0 = reinterpret_cast<const uint2*>(w13_u8 + (exp_base + 2 * j0) * half_D);
    const uint2* wu0 = reinterpret_cast<const uint2*>(w13_u8 + (exp_base + 2 * j0 + 1) * half_D);
    const uint8_t* sg0 = w13_scale + (exp_base + 2 * j0) * scale_D;
    const uint8_t* su0 = w13_scale + (exp_base + 2 * j0 + 1) * scale_D;

    const uint2* wg1 = has_j1 ? reinterpret_cast<const uint2*>(w13_u8 + (exp_base + 2 * j0 + 2) * half_D) : nullptr;
    const uint2* wu1 = has_j1 ? reinterpret_cast<const uint2*>(w13_u8 + (exp_base + 2 * j0 + 3) * half_D) : nullptr;
    const uint8_t* sg1 = has_j1 ? (w13_scale + (exp_base + 2 * j0 + 2) * scale_D) : nullptr;
    const uint8_t* su1 = has_j1 ? (w13_scale + (exp_base + 2 * j0 + 3) * scale_D) : nullptr;

    f32x2_t acc_g0 = {0.0f, 0.0f}, acc_u0 = {0.0f, 0.0f};
    f32x2_t acc_g1 = {0.0f, 0.0f}, acc_u1 = {0.0f, 0.0f};
    for (int blk = lane; blk < scale_D; blk += 64) {
        uint4 xa = s_x[blk * 2];
        uint4 xb = s_x[blk * 2 + 1];
        f32x2_t xf0 = bf16x2_u32_to_vec2(xa.x);
        f32x2_t xf1 = bf16x2_u32_to_vec2(xa.y);
        f32x2_t xf2 = bf16x2_u32_to_vec2(xa.z);
        f32x2_t xf3 = bf16x2_u32_to_vec2(xa.w);
        f32x2_t xf4 = bf16x2_u32_to_vec2(xb.x);
        f32x2_t xf5 = bf16x2_u32_to_vec2(xb.y);
        f32x2_t xf6 = bf16x2_u32_to_vec2(xb.z);
        f32x2_t xf7 = bf16x2_u32_to_vec2(xb.w);

        auto dot16 = [&](f32x2_t& acc, uint2 wv, float bs) {
            acc += e2m1x2_scaled_from_u32<0>(wv.x, bs) * xf0;
            acc += e2m1x2_scaled_from_u32<1>(wv.x, bs) * xf1;
            acc += e2m1x2_scaled_from_u32<2>(wv.x, bs) * xf2;
            acc += e2m1x2_scaled_from_u32<3>(wv.x, bs) * xf3;
            acc += e2m1x2_scaled_from_u32<0>(wv.y, bs) * xf4;
            acc += e2m1x2_scaled_from_u32<1>(wv.y, bs) * xf5;
            acc += e2m1x2_scaled_from_u32<2>(wv.y, bs) * xf6;
            acc += e2m1x2_scaled_from_u32<3>(wv.y, bs) * xf7;
        };

        dot16(acc_g0, wg0[blk], e4m3_to_f32(sg0[blk]));
        dot16(acc_u0, wu0[blk], e4m3_to_f32(su0[blk]));
        if (has_j1) {
            dot16(acc_g1, wg1[blk], e4m3_to_f32(sg1[blk]));
            dot16(acc_u1, wu1[blk], e4m3_to_f32(su1[blk]));
        }
    }
    float fg0 = warp_reduce_sum(acc_g0[0] + acc_g0[1]) * gscale;
    float fu0 = warp_reduce_sum(acc_u0[0] + acc_u0[1]) * gscale;
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-fg0));
        float y = (tanhf(fg0 / gate_cap) * gate_cap * sig * tanhf(fu0 / up_cap) * up_cap) * gamma;
        act_out[(int64_t)tk * inter + j0] = __bfloat162float(__float2bfloat16(y));
    }
    if (has_j1) {
        float fg1 = warp_reduce_sum(acc_g1[0] + acc_g1[1]) * gscale;
        float fu1 = warp_reduce_sum(acc_u1[0] + acc_u1[1]) * gscale;
        if (lane == 0) {
            float sig = 1.0f / (1.0f + expf(-fg1));
            float y = (tanhf(fg1 / gate_cap) * gate_cap * sig * tanhf(fu1 / up_cap) * up_cap) * gamma;
            act_out[(int64_t)tk * inter + j0 + 1] = __bfloat162float(__float2bfloat16(y));
        }
    }
}

__global__ void moe_nvfp4_w13_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    float* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int j = blockIdx.x * (blockDim.x / warpSize) + wid;
    int tk = blockIdx.y;
    if (j >= inter) return;

    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];

    float gscale = w13_amax[expert] / w13_denom[0];
    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;

    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_g) * half_D);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_u) * half_D);
    const uint8_t* sg = w13_scale + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale + ((int64_t)expert * (2 * inter) + row_u) * scale_D;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (int blk = lane; blk < scale_D; blk += warpSize) {
        float bsg = e4m3_to_f32(sg[blk]);
        float bsu = e4m3_to_f32(su[blk]);
        uint2 wgv = wg2[blk];
        uint2 wuv = wu2[blk];
        uint4 xa = x8[blk * 2];
        uint4 xb = x8[blk * 2 + 1];

        float2 xf0 = bf16x2_u32_to_f32x2(xa.x);
        float2 xf1 = bf16x2_u32_to_f32x2(xa.y);
        float2 xf2 = bf16x2_u32_to_f32x2(xa.z);
        float2 xf3 = bf16x2_u32_to_f32x2(xa.w);
        float2 gf0 = e2m1x2_from_u32<0>(wgv.x);
        float2 gf1 = e2m1x2_from_u32<1>(wgv.x);
        float2 gf2 = e2m1x2_from_u32<2>(wgv.x);
        float2 gf3 = e2m1x2_from_u32<3>(wgv.x);
        float2 uf0 = e2m1x2_from_u32<0>(wuv.x);
        float2 uf1 = e2m1x2_from_u32<1>(wuv.x);
        float2 uf2 = e2m1x2_from_u32<2>(wuv.x);
        float2 uf3 = e2m1x2_from_u32<3>(wuv.x);
        float lg = fmaf(gf0.x, xf0.x, fmaf(gf0.y, xf0.y, fmaf(gf1.x, xf1.x, gf1.y * xf1.y)));
        lg = fmaf(gf2.x, xf2.x, fmaf(gf2.y, xf2.y, fmaf(gf3.x, xf3.x, fmaf(gf3.y, xf3.y, lg))));
        float lu = fmaf(uf0.x, xf0.x, fmaf(uf0.y, xf0.y, fmaf(uf1.x, xf1.x, uf1.y * xf1.y)));
        lu = fmaf(uf2.x, xf2.x, fmaf(uf2.y, xf2.y, fmaf(uf3.x, xf3.x, fmaf(uf3.y, xf3.y, lu))));

        float2 xf4 = bf16x2_u32_to_f32x2(xb.x);
        float2 xf5 = bf16x2_u32_to_f32x2(xb.y);
        float2 xf6 = bf16x2_u32_to_f32x2(xb.z);
        float2 xf7 = bf16x2_u32_to_f32x2(xb.w);
        float2 gf4 = e2m1x2_from_u32<0>(wgv.y);
        float2 gf5 = e2m1x2_from_u32<1>(wgv.y);
        float2 gf6 = e2m1x2_from_u32<2>(wgv.y);
        float2 gf7 = e2m1x2_from_u32<3>(wgv.y);
        float2 uf4 = e2m1x2_from_u32<0>(wuv.y);
        float2 uf5 = e2m1x2_from_u32<1>(wuv.y);
        float2 uf6 = e2m1x2_from_u32<2>(wuv.y);
        float2 uf7 = e2m1x2_from_u32<3>(wuv.y);
        lg = fmaf(gf4.x, xf4.x, fmaf(gf4.y, xf4.y, fmaf(gf5.x, xf5.x, fmaf(gf5.y, xf5.y, lg))));
        lg = fmaf(gf6.x, xf6.x, fmaf(gf6.y, xf6.y, fmaf(gf7.x, xf7.x, fmaf(gf7.y, xf7.y, lg))));
        lu = fmaf(uf4.x, xf4.x, fmaf(uf4.y, xf4.y, fmaf(uf5.x, xf5.x, fmaf(uf5.y, xf5.y, lu))));
        lu = fmaf(uf6.x, xf6.x, fmaf(uf6.y, xf6.y, fmaf(uf7.x, xf7.x, fmaf(uf7.y, xf7.y, lu))));
        acc_g = fmaf(lg, bsg, acc_g);
        acc_u = fmaf(lu, bsu, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g) * gscale;
    acc_u = warp_reduce_sum(acc_u) * gscale;

    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float g_cap = tanhf(acc_g / gate_cap) * gate_cap;
        float u_cap = tanhf(acc_u / up_cap) * up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[(int64_t)tk * inter + j] = __bfloat162float(__float2bfloat16(y));
    }
}

__global__ void moe_nvfp4_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int d = blockIdx.x * (blockDim.x / warpSize) + wid;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;

    float inv_denom = 1.0f / w2_denom[0];
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;

    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        float gscale = w2_amax[expert] * inv_denom;
        const uint2* w2r = reinterpret_cast<const uint2*>(w2_u8 + ((int64_t)expert * D + d) * half_I);
        const uint8_t* s2r = w2_scale + ((int64_t)expert * D + d) * scale_I;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);

        float acc = 0.0f;
        for (int blk = lane; blk < scale_I; blk += warpSize) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 wv = w2r[blk];
            float4 a0 = ar4[blk * 4 + 0];
            float4 a1 = ar4[blk * 4 + 1];
            float4 a2 = ar4[blk * 4 + 2];
            float4 a3 = ar4[blk * 4 + 3];

            float2 w0 = e2m1x2_from_u32<0>(wv.x);
            float2 w1 = e2m1x2_from_u32<1>(wv.x);
            float2 w2 = e2m1x2_from_u32<2>(wv.x);
            float2 w3 = e2m1x2_from_u32<3>(wv.x);
            float loc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a0.z, w1.y * a0.w)));
            loc = fmaf(w2.x, a1.x, fmaf(w2.y, a1.y, fmaf(w3.x, a1.z, fmaf(w3.y, a1.w, loc))));

            float2 w4 = e2m1x2_from_u32<0>(wv.y);
            float2 w5 = e2m1x2_from_u32<1>(wv.y);
            float2 w6 = e2m1x2_from_u32<2>(wv.y);
            float2 w7 = e2m1x2_from_u32<3>(wv.y);
            loc = fmaf(w4.x, a2.x, fmaf(w4.y, a2.y, fmaf(w5.x, a2.z, fmaf(w5.y, a2.w, loc))));
            loc = fmaf(w6.x, a3.x, fmaf(w6.y, a3.y, fmaf(w7.x, a3.z, fmaf(w7.y, a3.w, loc))));
            acc = fmaf(loc, bs, acc);
        }
        total = fmaf(acc, gscale, total);
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        out[(int64_t)t * D + d] = __float2bfloat16(total);
    }
}

__global__ void moe_nvfp4_w2_parK4_wave64_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr,
    const __hip_bfloat16* __restrict__ add_a = nullptr,
    const __hip_bfloat16* __restrict__ add_b = nullptr)
{
    int d0 = blockIdx.x * 4;
    int t = blockIdx.y;
    if (d0 >= D || t >= T) return;

    int k = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (k < K) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        float gscale = w2_amax[expert] / w2_denom[0];
        int64_t half_I = inter >> 1;
        int64_t scale_I = inter >> 4;
        int64_t exp_base = (int64_t)expert * D;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);

        const uint2* wr[4];
        const uint8_t* sr[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int dr = d0 + r;
            wr[r] = (dr < D) ? reinterpret_cast<const uint2*>(w2_u8 + (exp_base + dr) * half_I) : nullptr;
            sr[r] = (dr < D) ? (w2_scale + (exp_base + dr) * scale_I) : nullptr;
        }

        f32x2_t acc2[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        for (int blk = lane; blk < scale_I; blk += 64) {
            float4 a0 = ar4[blk * 4 + 0];
            float4 a1 = ar4[blk * 4 + 1];
            float4 a2 = ar4[blk * 4 + 2];
            float4 a3 = ar4[blk * 4 + 3];
            f32x2_t af0 = {a0.x, a0.y}, af1 = {a0.z, a0.w};
            f32x2_t af2 = {a1.x, a1.y}, af3 = {a1.z, a1.w};
            f32x2_t af4 = {a2.x, a2.y}, af5 = {a2.z, a2.w};
            f32x2_t af6 = {a3.x, a3.y}, af7 = {a3.z, a3.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (wr[r]) {
                    float bs = e4m3_to_f32(sr[r][blk]);
                    uint2 wv = wr[r][blk];
                    f32x2_t s = acc2[r];
                    s += e2m1x2_scaled_from_u32<0>(wv.x, bs) * af0;
                    s += e2m1x2_scaled_from_u32<1>(wv.x, bs) * af1;
                    s += e2m1x2_scaled_from_u32<2>(wv.x, bs) * af2;
                    s += e2m1x2_scaled_from_u32<3>(wv.x, bs) * af3;
                    s += e2m1x2_scaled_from_u32<0>(wv.y, bs) * af4;
                    s += e2m1x2_scaled_from_u32<1>(wv.y, bs) * af5;
                    s += e2m1x2_scaled_from_u32<2>(wv.y, bs) * af6;
                    s += e2m1x2_scaled_from_u32<3>(wv.y, bs) * af7;
                    acc2[r] = s;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (d0 + r < D) acc[r] = warp_reduce_sum(acc2[r][0] + acc2[r][1]) * gscale;
        }
    }

    __shared__ float sm[4][16];
    if (lane == 0 && k < K) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) sm[r][k] = acc[r];
    }
    __syncthreads();
    if (threadIdx.x < 4) {
        int r = threadIdx.x;
        int d = d0 + r;
        if (d < D) {
            float tot = 0.0f;
            for (int i = 0; i < K; ++i) tot += sm[r][i];
            int64_t idx = (int64_t)t * D + d;
            if (T == 1 && sconv_w && sconv_state) {
                float xt = __bfloat162float(__float2bfloat16(tot));
                float s0 = __bfloat162float(sconv_state[0 * D + d]);
                float s1 = __bfloat162float(sconv_state[1 * D + d]);
                float s2 = __bfloat162float(sconv_state[2 * D + d]);
                float y = (__bfloat162float(sconv_w[d * 4 + 0]) * s0 +
                           __bfloat162float(sconv_w[d * 4 + 1]) * s1 +
                           __bfloat162float(sconv_w[d * 4 + 2]) * s2 +
                           __bfloat162float(sconv_w[d * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                __hip_bfloat16 out_v = __float2bfloat16(y);
                if (add_a) {
                    float a = __bfloat162float(add_a[idx]);
                    if (add_b) a = __bfloat162float(__float2bfloat16(a + __bfloat162float(add_b[idx])));
                    out_v = __float2bfloat16(a + __bfloat162float(out_v));
                }
                sconv_state[0 * D + d] = __float2bfloat16(s1);
                sconv_state[1 * D + d] = __float2bfloat16(s2);
                sconv_state[2 * D + d] = __float2bfloat16(xt);
                out[idx] = out_v;
            } else {
                out[idx] = __float2bfloat16(tot);
            }
        }
    }
}

__global__ void moe_nvfp4_w2_parK_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K,
    const __hip_bfloat16* __restrict__ sconv_w = nullptr,
    __hip_bfloat16* __restrict__ sconv_state = nullptr,
    const __hip_bfloat16* __restrict__ add_a = nullptr,
    const __hip_bfloat16* __restrict__ add_b = nullptr)
{
    int d0 = blockIdx.x * 2;
    int t = blockIdx.y;
    if (d0 >= D || t >= T) return;
    bool has_d1 = (d0 + 1 < D);

    int k = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (k < K) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        float gscale = w2_amax[expert] / w2_denom[0];
        int64_t half_I = inter >> 1;
        int64_t scale_I = inter >> 4;
        const uint2* w2r0 = reinterpret_cast<const uint2*>(w2_u8 + ((int64_t)expert * D + d0) * half_I);
        const uint8_t* s2r0 = w2_scale + ((int64_t)expert * D + d0) * scale_I;
        const uint2* w2r1 = has_d1 ? reinterpret_cast<const uint2*>(w2_u8 + ((int64_t)expert * D + d0 + 1) * half_I) : nullptr;
        const uint8_t* s2r1 = has_d1 ? (w2_scale + ((int64_t)expert * D + d0 + 1) * scale_I) : nullptr;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);

        for (int blk = lane; blk < scale_I; blk += warpSize) {
            float4 a0 = ar4[blk * 4 + 0];
            float4 a1 = ar4[blk * 4 + 1];
            float4 a2 = ar4[blk * 4 + 2];
            float4 a3 = ar4[blk * 4 + 3];

            float bs0 = e4m3_to_f32(s2r0[blk]);
            uint2 wv0 = w2r0[blk];
            float2 w0 = e2m1x2_from_u32<0>(wv0.x);
            float2 w1 = e2m1x2_from_u32<1>(wv0.x);
            float2 w2 = e2m1x2_from_u32<2>(wv0.x);
            float2 w3 = e2m1x2_from_u32<3>(wv0.x);
            float2 w4 = e2m1x2_from_u32<0>(wv0.y);
            float2 w5 = e2m1x2_from_u32<1>(wv0.y);
            float2 w6 = e2m1x2_from_u32<2>(wv0.y);
            float2 w7 = e2m1x2_from_u32<3>(wv0.y);
            float loc0 = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a0.z, w1.y * a0.w)));
            loc0 = fmaf(w2.x, a1.x, fmaf(w2.y, a1.y, fmaf(w3.x, a1.z, fmaf(w3.y, a1.w, loc0))));
            loc0 = fmaf(w4.x, a2.x, fmaf(w4.y, a2.y, fmaf(w5.x, a2.z, fmaf(w5.y, a2.w, loc0))));
            loc0 = fmaf(w6.x, a3.x, fmaf(w6.y, a3.y, fmaf(w7.x, a3.z, fmaf(w7.y, a3.w, loc0))));
            acc0 = fmaf(loc0, bs0, acc0);

            if (has_d1) {
                float bs1 = e4m3_to_f32(s2r1[blk]);
                uint2 wv1 = w2r1[blk];
                float2 u0 = e2m1x2_from_u32<0>(wv1.x);
                float2 u1 = e2m1x2_from_u32<1>(wv1.x);
                float2 u2 = e2m1x2_from_u32<2>(wv1.x);
                float2 u3 = e2m1x2_from_u32<3>(wv1.x);
                float2 u4 = e2m1x2_from_u32<0>(wv1.y);
                float2 u5 = e2m1x2_from_u32<1>(wv1.y);
                float2 u6 = e2m1x2_from_u32<2>(wv1.y);
                float2 u7 = e2m1x2_from_u32<3>(wv1.y);
                float loc1 = fmaf(u0.x, a0.x, fmaf(u0.y, a0.y, fmaf(u1.x, a0.z, u1.y * a0.w)));
                loc1 = fmaf(u2.x, a1.x, fmaf(u2.y, a1.y, fmaf(u3.x, a1.z, fmaf(u3.y, a1.w, loc1))));
                loc1 = fmaf(u4.x, a2.x, fmaf(u4.y, a2.y, fmaf(u5.x, a2.z, fmaf(u5.y, a2.w, loc1))));
                loc1 = fmaf(u6.x, a3.x, fmaf(u6.y, a3.y, fmaf(u7.x, a3.z, fmaf(u7.y, a3.w, loc1))));
                acc1 = fmaf(loc1, bs1, acc1);
            }
        }
        acc0 = warp_reduce_sum(acc0) * gscale;
        if (has_d1) acc1 = warp_reduce_sum(acc1) * gscale;
    }

    __shared__ float sm0[16];
    __shared__ float sm1[16];
    if (lane == 0 && k < K) {
        sm0[k] = acc0;
        sm1[k] = acc1;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        auto emit_d = [&](int d, float tot) {
            int64_t idx = (int64_t)t * D + d;
            if (T == 1 && sconv_w && sconv_state) {
                float xt = __bfloat162float(__float2bfloat16(tot));
                float s0 = __bfloat162float(sconv_state[0 * D + d]);
                float s1 = __bfloat162float(sconv_state[1 * D + d]);
                float s2 = __bfloat162float(sconv_state[2 * D + d]);
                float y = (__bfloat162float(sconv_w[d * 4 + 0]) * s0 +
                           __bfloat162float(sconv_w[d * 4 + 1]) * s1 +
                           __bfloat162float(sconv_w[d * 4 + 2]) * s2 +
                           __bfloat162float(sconv_w[d * 4 + 3]) * xt + xt) * 0.44721359549995793f;
                __hip_bfloat16 out_v = __float2bfloat16(y);
                if (add_a) {
                    float acc = __bfloat162float(add_a[idx]);
                    if (add_b) acc = __bfloat162float(__float2bfloat16(acc + __bfloat162float(add_b[idx])));
                    out_v = __float2bfloat16(acc + __bfloat162float(out_v));
                }
                sconv_state[0 * D + d] = __float2bfloat16(s1);
                sconv_state[1 * D + d] = __float2bfloat16(s2);
                sconv_state[2 * D + d] = __float2bfloat16(xt);
                out[idx] = out_v;
            } else {
                out[idx] = __float2bfloat16(tot);
            }
        };
        float tot0 = 0.0f;
        for (int i = 0; i < K; ++i) tot0 += sm0[i];
        emit_d(d0, tot0);
        if (has_d1) {
            float tot1 = 0.0f;
            for (int i = 0; i < K; ++i) tot1 += sm1[i];
            emit_d(d0 + 1, tot1);
        }
    }
}

void launch_moe_nvfp4(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    float* act_scratch, __hip_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream,
    const __hip_bfloat16* sconv_w, __hip_bfloat16* sconv_state,
    const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    int ws = has_wave64() ? 64 : 32;
    int nwarps = 256 / ws;
    if (has_wave64() && D <= 4096 && (D & 15) == 0) {
        hipLaunchKernelGGL(moe_nvfp4_w13_lds_wave64_kernel, dim3((inter + 15) / 16, T * K), dim3(512), 0, stream,
                           x, topk_ids, topk_weights, w13_u8, w13_scale_e4m3, w13_amax, w13_denom,
                           act_scratch, T, D, inter, K, gate_cap, up_cap);
    } else {
        hipLaunchKernelGGL(moe_nvfp4_w13_kernel, dim3((inter + nwarps - 1) / nwarps, T * K), dim3(256), 0, stream,
                           x, topk_ids, topk_weights, w13_u8, w13_scale_e4m3, w13_amax, w13_denom,
                           act_scratch, T, D, inter, K, gate_cap, up_cap);
    }
    if (K <= 16 && T <= 16) {
        if (has_wave64()) {
            hipLaunchKernelGGL(moe_nvfp4_w2_parK4_wave64_kernel, dim3((D + 3) / 4, T), dim3(K * 64), 0, stream,
                               act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
                               out, T, D, inter, K, sconv_w, sconv_state, add_a, add_b);
        } else {
            hipLaunchKernelGGL(moe_nvfp4_w2_parK_kernel, dim3((D + 1) / 2, T), dim3(K * ws), 0, stream,
                               act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
                               out, T, D, inter, K, sconv_w, sconv_state, add_a, add_b);
        }
    } else {
        hipLaunchKernelGGL(moe_nvfp4_w2_kernel, dim3((D + nwarps - 1) / nwarps, T), dim3(256), 0, stream,
                           act_scratch, topk_ids, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
                           out, T, D, inter, K);
    }
}

__global__ void moe_mxfp8_w13_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    float* __restrict__ act_out,
    int T, int D, int inter, int K, float gate_cap, float up_cap)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int j = blockIdx.x * (blockDim.x / warpSize) + wid;
    int tk = blockIdx.y;
    if (j >= inter) return;

    int t = tk / K;
    int expert = topk_ids[tk];
    float gamma = topk_weights[tk];

    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t scale_D = D >> 5;
    const uint4* wg16 = reinterpret_cast<const uint4*>(w13_e4m3 + ((int64_t)expert * (2 * inter) + row_g) * D);
    const uint4* wu16 = reinterpret_cast<const uint4*>(w13_e4m3 + ((int64_t)expert * (2 * inter) + row_u) * D);
    const uint8_t* sg = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_u) * scale_D;
    const uint4* x8 = reinterpret_cast<const uint4*>(x + (int64_t)t * D);

    float acc_g = 0.0f, acc_u = 0.0f;
    for (int blk = lane; blk < scale_D; blk += warpSize) {
        float bsg = ue8m0_to_f32(sg[blk]);
        float bsu = ue8m0_to_f32(su[blk]);
        float lg = 0.0f, lu = 0.0f;
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            uint4 wgv = wg16[blk * 2 + sub];
            uint4 wuv = wu16[blk * 2 + sub];
            uint4 xa = x8[blk * 4 + sub * 2];
            uint4 xb = x8[blk * 4 + sub * 2 + 1];
            uint32_t gw_arr[4] = {wgv.x, wgv.y, wgv.z, wgv.w};
            uint32_t uw_arr[4] = {wuv.x, wuv.y, wuv.z, wuv.w};
            uint32_t x_arr[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t gw = gw_arr[w];
                uint32_t uw = uw_arr[w];
                float2 x01 = bf16x2_u32_to_f32x2(x_arr[w * 2]);
                float2 x23 = bf16x2_u32_to_f32x2(x_arr[w * 2 + 1]);
                lg = fmaf(e4m3_to_f32(gw & 0xFFu), x01.x, lg);
                lg = fmaf(e4m3_to_f32((gw >> 8) & 0xFFu), x01.y, lg);
                lg = fmaf(e4m3_to_f32((gw >> 16) & 0xFFu), x23.x, lg);
                lg = fmaf(e4m3_to_f32((gw >> 24) & 0xFFu), x23.y, lg);
                lu = fmaf(e4m3_to_f32(uw & 0xFFu), x01.x, lu);
                lu = fmaf(e4m3_to_f32((uw >> 8) & 0xFFu), x01.y, lu);
                lu = fmaf(e4m3_to_f32((uw >> 16) & 0xFFu), x23.x, lu);
                lu = fmaf(e4m3_to_f32((uw >> 24) & 0xFFu), x23.y, lu);
            }
        }
        acc_g = fmaf(lg, bsg, acc_g);
        acc_u = fmaf(lu, bsu, acc_u);
    }
    acc_g = warp_reduce_sum(acc_g);
    acc_u = warp_reduce_sum(acc_u);
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        float g_cap = tanhf(acc_g / gate_cap) * gate_cap;
        float u_cap = tanhf(acc_u / up_cap) * up_cap;
        float y = (g_cap * sig * u_cap) * gamma;
        act_out[(int64_t)tk * inter + j] = __bfloat162float(__float2bfloat16(y));
    }
}

__global__ void moe_mxfp8_w2_kernel(
    const float* __restrict__ act_in,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int inter, int K)
{
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int d = blockIdx.x * (blockDim.x / warpSize) + wid;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;

    int64_t scale_I = inter >> 5;
    float total = 0.0f;
    for (int k = 0; k < K; ++k) {
        int tk = t * K + k;
        int expert = topk_ids[tk];
        const uint4* w2r = reinterpret_cast<const uint4*>(w2_e4m3 + ((int64_t)expert * D + d) * inter);
        const uint8_t* s2r = w2_scale_ue8m0 + ((int64_t)expert * D + d) * scale_I;
        const float4* ar4 = reinterpret_cast<const float4*>(act_in + (int64_t)tk * inter);
        float acc = 0.0f;
        for (int blk = lane; blk < scale_I; blk += warpSize) {
            float bs = ue8m0_to_f32(s2r[blk]);
            float loc = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                uint4 wv = w2r[blk * 2 + sub];
                uint32_t w_arr[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    float4 a = ar4[blk * 8 + sub * 4 + w];
                    uint32_t ww = w_arr[w];
                    loc = fmaf(e4m3_to_f32(ww & 0xFFu), a.x, loc);
                    loc = fmaf(e4m3_to_f32((ww >> 8) & 0xFFu), a.y, loc);
                    loc = fmaf(e4m3_to_f32((ww >> 16) & 0xFFu), a.z, loc);
                    loc = fmaf(e4m3_to_f32((ww >> 24) & 0xFFu), a.w, loc);
                }
            }
            acc = fmaf(loc, bs, acc);
        }
        total += acc;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) {
        out[(int64_t)t * D + d] = __float2bfloat16(total);
    }
}

void launch_moe_mxfp8(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    float* act_scratch, __hip_bfloat16* out,
    int T, int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream)
{
    int nwarps = has_wave64() ? 4 : 8;
    hipLaunchKernelGGL(moe_mxfp8_w13_kernel, dim3((inter + nwarps - 1) / nwarps, T * K), dim3(256), 0, stream,
                       x, topk_ids, topk_weights, w13_e4m3, w13_scale_ue8m0,
                       act_scratch, T, D, inter, K, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_mxfp8_w2_kernel, dim3((D + nwarps - 1) / nwarps, T), dim3(256), 0, stream,
                       act_scratch, topk_ids, w2_e4m3, w2_scale_ue8m0, out, T, D, inter, K);
}

__global__ void dequant_nvfp4_matrix_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ scale_e4m3,
    const float* __restrict__ amax_ptr,
    const float* __restrict__ denom_ptr,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t half_K = K >> 1;
    int64_t scale_K = K >> 4;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_pairs = (int64_t)N * half_K;
    if (idx >= total_pairs) return;
    int row = (int)(idx / half_K);
    int col_pair = (int)(idx - (int64_t)row * half_K);
    int blk = col_pair >> 3;
    float gscale = amax_ptr[expert] / denom_ptr[0];
    uint8_t byte_v = w_u8[((int64_t)expert * N + row) * half_K + col_pair];
    float bs = e4m3_to_f32(scale_e4m3[((int64_t)expert * N + row) * scale_K + blk]) * gscale;
    float2 f2 = e2m1x2_to_f32x2(byte_v);
    out_bf16[(int64_t)row * K + col_pair * 2] = __float2bfloat16(f2.x * bs);
    out_bf16[(int64_t)row * K + col_pair * 2 + 1] = __float2bfloat16(f2.y * bs);
}

__global__ void dequant_nvfp4_matrix_vec16_kernel(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ scale_e4m3,
    const float* __restrict__ amax_ptr,
    const float* __restrict__ denom_ptr,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t scale_K = K >> 4;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blks = (int64_t)N * scale_K;
    if (idx >= total_blks) return;

    float gscale = amax_ptr[expert] / denom_ptr[0];
    const uint2* w2 = reinterpret_cast<const uint2*>(w_u8 + (int64_t)expert * N * (K >> 1));
    const uint8_t* sc = scale_e4m3 + (int64_t)expert * total_blks;
    uint4* dst8 = reinterpret_cast<uint4*>(out_bf16);

    float bs = e4m3_to_f32(sc[idx]) * gscale;
    uint2 wv = w2[idx];
    float2 f0 = e2m1x2_from_u32<0>(wv.x);
    float2 f1 = e2m1x2_from_u32<1>(wv.x);
    float2 f2 = e2m1x2_from_u32<2>(wv.x);
    float2 f3 = e2m1x2_from_u32<3>(wv.x);
    float2 f4 = e2m1x2_from_u32<0>(wv.y);
    float2 f5 = e2m1x2_from_u32<1>(wv.y);
    float2 f6 = e2m1x2_from_u32<2>(wv.y);
    float2 f7 = e2m1x2_from_u32<3>(wv.y);

    dst8[idx * 2] = make_uint4(
        f32x2_to_bf16x2_u32(f0.x * bs, f0.y * bs),
        f32x2_to_bf16x2_u32(f1.x * bs, f1.y * bs),
        f32x2_to_bf16x2_u32(f2.x * bs, f2.y * bs),
        f32x2_to_bf16x2_u32(f3.x * bs, f3.y * bs));
    dst8[idx * 2 + 1] = make_uint4(
        f32x2_to_bf16x2_u32(f4.x * bs, f4.y * bs),
        f32x2_to_bf16x2_u32(f5.x * bs, f5.y * bs),
        f32x2_to_bf16x2_u32(f6.x * bs, f6.y * bs),
        f32x2_to_bf16x2_u32(f7.x * bs, f7.y * bs));
}

__global__ void moe_build_tiles_gpu_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    int32_t* __restrict__ tok_idx,
    float* __restrict__ gammas,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_off,
    int32_t* __restrict__ tile_m_len,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ inv_idx,
    int T, int K, int E, int m_tile)
{
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_offsets[256];
    __shared__ int32_t s_cursor[256];
    __shared__ int32_t s_w_off[16];
    __shared__ int32_t s_w_nt[16];

    int tid = threadIdx.x;
    if (tid < E) s_counts[tid] = 0;
    __syncthreads();

    int TK = T * K;
    for (int i = tid; i < TK; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&s_counts[e], 1);
    }
    __syncthreads();

    int lane = tid & (warpSize - 1);
    int wid = tid / warpSize;
    int n_ewarps = (E + warpSize - 1) / warpSize;
    int c = (tid < E) ? s_counts[tid] : 0;
    int nt_e = (c > 0) ? ((c + m_tile - 1) / m_tile) : 0;
    int inc_c = c;
    int inc_nt = nt_e;
    if (wid < n_ewarps) {
        for (int d = 1; d < warpSize; d <<= 1) {
            int uc = __shfl_up(inc_c, d);
            int unt = __shfl_up(inc_nt, d);
            if (lane >= d) { inc_c += uc; inc_nt += unt; }
        }
        if (lane == warpSize - 1) {
            s_w_off[wid] = inc_c;
            s_w_nt[wid] = inc_nt;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int acc_c = 0;
        int acc_nt = 0;
        for (int w = 0; w < n_ewarps; ++w) {
            int tc = s_w_off[w];
            int tnt = s_w_nt[w];
            s_w_off[w] = acc_c;
            s_w_nt[w] = acc_nt;
            acc_c += tc;
            acc_nt += tnt;
        }
        *d_num_tiles = acc_nt;
    }
    __syncthreads();

    if (tid < E) {
        int off = s_w_off[wid] + (inc_c - c);
        int t_off = s_w_nt[wid] + (inc_nt - nt_e);
        s_offsets[tid] = off;
        s_cursor[tid] = off;
        for (int k = 0; k < nt_e; ++k) {
            int mo = k * m_tile;
            tile_expert[t_off + k] = tid;
            tile_m_off[t_off + k] = off + mo;
            tile_m_len[t_off + k] = min(m_tile, c - mo);
        }
    }
    __syncthreads();

    for (int i = tid; i < TK; i += blockDim.x) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cursor[e], 1);
            tok_idx[pos] = i / K;
            gammas[pos] = topk_weights[i];
            if (inv_idx) inv_idx[i] = pos;
        } else if (inv_idx) {
            inv_idx[i] = -1;
        }
    }
}

void launch_moe_build_tiles_gpu(
    const int32_t* topk_ids, const float* topk_weights,
    int32_t* tok_idx, float* gammas,
    int32_t* tile_expert, int32_t* tile_m_off, int32_t* tile_m_len, int32_t* d_num_tiles,
    int T, int K, int E, int m_tile, hipStream_t stream, int32_t* inv_idx)
{
    int threads = (T * K >= 1024) ? 1024 : 256;
    hipLaunchKernelGGL(moe_build_tiles_gpu_kernel, dim3(1), dim3(threads), 0, stream,
                       topk_ids, topk_weights, tok_idx, gammas,
                       tile_expert, tile_m_off, tile_m_len, d_num_tiles, inv_idx, T, K, E, m_tile);
}

__global__ void moe_nvfp4_w13_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 128;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    const uint8_t* w_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    alignas(16) __shared__ short s_X[64][72];
    alignas(16) __shared__ short s_W[128][72];

    f32x4_t acc0[2], acc1[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_blk = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);

    for (int blk0 = 0; blk0 < scale_D; blk0 += 4) {
        int n_blks = min(4, (int)scale_D - blk0);
        int k_vec8 = n_blks * 2;
        if (tid < m_len * k_vec8) {
            int m = tid / k_vec8;
            int c8 = tid - m * k_vec8;
            uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D + blk0 * 16)[c8];
            *reinterpret_cast<uint4*>(&s_X[m][c8 * 8]) = xv;
        }

        if (ld_wvalid && ld_blk < n_blks) {
            int blk = blk0 + ld_blk;
            float bs = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk]);
            uint2 w8b = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_wrow * half_D + blk * 8);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 0]) = nvfp4_8_to_bf16x8_u4(w8b.x, bs);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 8]) = nvfp4_8_to_bf16x8_u4(w8b.y, bs);
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks * 2 < n_blks) {
                int c0 = ks * 32 + k_grp * 8;
                bf16x8_t w_reg0 = *reinterpret_cast<const bf16x8_t*>(&s_W[w_n * 32 + row_local][c0]);
                bf16x8_t w_reg1 = *reinterpret_cast<const bf16x8_t*>(&s_W[w_n * 32 + 16 + row_local][c0]);

                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int m_base = (w_m * 2 + mt) * 16;
                    if (m_base < m_len) {
                        int m_idx = m_base + row_local;
                        bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                        if (m_idx < m_len) {
                            x_reg = *reinterpret_cast<const bf16x8_t*>(&s_X[m_idx][c0]);
                        }
                        acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg0, x_reg, acc0[mt], 0, 0, 0);
                        acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg1, x_reg, acc1[mt], 0, 0, 0);
                    }
                }
            }
        }
        __syncthreads();
    }

    float gscale = w13_amax[expert] / w13_denom[0];
    int j0_a = ((w_row_base + w_n * 32) >> 1) + k_grp * 2;
    int j0_b = j0_a + 8;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_idx = (w_m * 2 + mt) * 16 + row_local;
        if (m_idx < m_len) {
            float gamma = gammas[m_off + m_idx];
            auto emit_pair = [&](int j, float g_raw, float u_raw) {
                if (j < inter) {
                    float g = g_raw * gscale;
                    float u = u_raw * gscale;
                    float sig = 1.0f / (1.0f + expf(-g));
                    float gc = tanhf(g / gate_cap) * gate_cap;
                    float uc = tanhf(u / up_cap) * up_cap;
                    act_bf16[(int64_t)(m_off + m_idx) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
                }
            };
            emit_pair(j0_a, acc0[mt][0], acc0[mt][1]);
            emit_pair(j0_a + 1, acc0[mt][2], acc0[mt][3]);
            emit_pair(j0_b, acc1[mt][0], acc1[mt][1]);
            emit_pair(j0_b + 1, acc1[mt][2], acc1[mt][3]);
        }
    }
#endif
}

__global__ void moe_nvfp4_w2_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    float* __restrict__ out_fp32,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 128;
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    const uint8_t* w_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s_exp = w2_scale + (int64_t)expert * D * scale_I;

    alignas(16) __shared__ short s_A[64][72];
    alignas(16) __shared__ short s_W[128][72];

    f32x4_t acc0[2], acc1[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_blk = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);

    for (int blk0 = 0; blk0 < scale_I; blk0 += 4) {
        int n_blks = min(4, (int)scale_I - blk0);
        int k_vec8 = n_blks * 2;
        if (tid < m_len * k_vec8) {
            int m = tid / k_vec8;
            int c8 = tid - m * k_vec8;
            uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter + blk0 * 16)[c8];
            *reinterpret_cast<uint4*>(&s_A[m][c8 * 8]) = av;
        }

        if (ld_dvalid && ld_blk < n_blks) {
            int blk = blk0 + ld_blk;
            float bs = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk]);
            uint2 w8b = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_drow * half_I + blk * 8);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 0]) = nvfp4_8_to_bf16x8_u4(w8b.x, bs);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 8]) = nvfp4_8_to_bf16x8_u4(w8b.y, bs);
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_blk * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks * 2 < n_blks) {
                int c0 = ks * 32 + k_grp * 8;
                bf16x8_t w_reg0 = *reinterpret_cast<const bf16x8_t*>(&s_W[w_n * 32 + row_local][c0]);
                bf16x8_t w_reg1 = *reinterpret_cast<const bf16x8_t*>(&s_W[w_n * 32 + 16 + row_local][c0]);

                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int m_base = (w_m * 2 + mt) * 16;
                    if (m_base < m_len) {
                        int m_idx = m_base + row_local;
                        bf16x8_t a_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                        if (m_idx < m_len) {
                            a_reg = *reinterpret_cast<const bf16x8_t*>(&s_A[m_idx][c0]);
                        }
                        acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg0, a_reg, acc0[mt], 0, 0, 0);
                        acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg1, a_reg, acc1[mt], 0, 0, 0);
                    }
                }
            }
        }
        __syncthreads();
    }

    float gscale = w2_amax[expert] / w2_denom[0];
    int d_base0 = d_base_blk + w_n * 32 + k_grp * 4;
    int d_base1 = d_base0 + 16;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_idx = (w_m * 2 + mt) * 16 + row_local;
        if (m_idx < m_len) {
            int tok = tok_idx[m_off + m_idx];
            float* dst0 = out_fp32 + (int64_t)tok * D + d_base0;
            float* dst1 = out_fp32 + (int64_t)tok * D + d_base1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (d_base0 + i < D) atomicAdd(dst0 + i, acc0[mt][i] * gscale);
                if (d_base1 + i < D) atomicAdd(dst1 + i, acc1[mt][i] * gscale);
            }
        }
    }
#endif
}

__global__ void moe_mxfp8_w13_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 64;
    int64_t scale_D = D >> 5;
    const uint8_t* w_exp = w13_e4m3 + (int64_t)expert * (2 * inter) * D;
    const uint8_t* s_exp = w13_scale_ue8m0 + (int64_t)expert * (2 * inter) * scale_D;

    alignas(16) __shared__ short s_X[64][40];
    alignas(16) __shared__ short s_W[64][40];

    f32x4_t acc[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);

    for (int blk = 0; blk < scale_D; ++blk) {
        for (int idx = tid; idx < m_len * 4; idx += 256) {
            int m = idx >> 2;
            int c8 = idx & 3;
            uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D + blk * 32)[c8];
            *reinterpret_cast<uint4*>(&s_X[m][c8 * 8]) = xv;
        }

        if (ld_wvalid) {
            float bs = ue8m0_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk]);
            uint2 wv = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_wrow * D + blk * 32 + ld_q * 8);
            uint4 bf8 = make_uint4(
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = bf8;
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 8;
        int wr_s = wid * 16 + row_local;
        bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wr_s][c0]);

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int m_base = mt * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (m_idx < m_len) {
                    x_reg = *reinterpret_cast<const bf16x8_t*>(&s_X[m_idx][c0]);
                }
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, x_reg, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    int j0 = ((w_row_base + wid * 16) >> 1) + k_grp * 2;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        int m_idx = mt * 16 + row_local;
        if (m_idx < m_len) {
            float gamma = gammas[m_off + m_idx];
            if (j0 < inter) {
                float g = acc[mt][0];
                float u = acc[mt][1];
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + m_idx) * inter + j0] = __float2bfloat16((gc * sig * uc) * gamma);
            }
            if (j0 + 1 < inter) {
                float g = acc[mt][2];
                float u = acc[mt][3];
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + m_idx) * inter + j0 + 1] = __float2bfloat16((gc * sig * uc) * gamma);
            }
        }
    }
#endif
}

__global__ void moe_mxfp8_w2_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    float* __restrict__ out_fp32,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 64;
    int64_t scale_I = inter >> 5;
    const uint8_t* w_exp = w2_e4m3 + (int64_t)expert * D * inter;
    const uint8_t* s_exp = w2_scale_ue8m0 + (int64_t)expert * D * scale_I;

    alignas(16) __shared__ short s_A[64][40];
    alignas(16) __shared__ short s_W[64][40];

    f32x4_t acc[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);

    for (int blk = 0; blk < scale_I; ++blk) {
        for (int idx = tid; idx < m_len * 4; idx += 256) {
            int m = idx >> 2;
            int c8 = idx & 3;
            uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter + blk * 32)[c8];
            *reinterpret_cast<uint4*>(&s_A[m][c8 * 8]) = av;
        }

        if (ld_dvalid) {
            float bs = ue8m0_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk]);
            uint2 wv = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_drow * inter + blk * 32 + ld_q * 8);
            uint4 bf8 = make_uint4(
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = bf8;
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 8;
        int wr_s = wid * 16 + row_local;
        bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wr_s][c0]);

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            int m_base = mt * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                bf16x8_t a_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (m_idx < m_len) {
                    a_reg = *reinterpret_cast<const bf16x8_t*>(&s_A[m_idx][c0]);
                }
                acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, a_reg, acc[mt], 0, 0, 0);
            }
        }
        __syncthreads();
    }

    int d_base = d_base_blk + wid * 16 + k_grp * 4;
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        int m_idx = mt * 16 + row_local;
        if (m_idx < m_len) {
            int tok = tok_idx[m_off + m_idx];
            float* dst = out_fp32 + (int64_t)tok * D + d_base;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (d_base + i < D) {
                    atomicAdd(dst + i, acc[mt][i]);
                }
            }
        }
    }
#endif
}

void launch_moe_nvfp4_grouped_mfma(
    const __hip_bfloat16* x_gathered, const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, float* out_fp32, int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    if (!has_gfx950()) {
        launch_moe_nvfp4_grouped_smallm(
            x_gathered, tok_idx, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles, max_tiles,
            w13_u8, w13_scale_e4m3, w13_amax, w13_denom, w2_u8, w2_scale_e4m3, w2_amax, w2_denom,
            act_bf16, out_fp32, D, inter, gate_cap, up_cap, stream);
        return;
    }
    hipLaunchKernelGGL(moe_nvfp4_w13_mfma_gfx950_kernel, dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                       x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_nvfp4_w2_mfma_gfx950_kernel, dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                       act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_u8, w2_scale_e4m3, w2_amax, w2_denom, out_fp32, D, inter);
}

void launch_moe_mxfp8_grouped_mfma(
    const __hip_bfloat16* x_gathered, const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    __hip_bfloat16* act_bf16, float* out_fp32, int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    if (!has_gfx950()) {
        launch_moe_mxfp8_grouped_smallm(
            x_gathered, tok_idx, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles, max_tiles,
            w13_e4m3, w13_scale_ue8m0, w2_e4m3, w2_scale_ue8m0,
            act_bf16, out_fp32, D, inter, gate_cap, up_cap, stream);
        return;
    }
    hipLaunchKernelGGL(moe_mxfp8_w13_mfma_gfx950_kernel, dim3((2 * inter + 63) / 64, max_tiles), dim3(256), 0, stream,
                       x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_e4m3, w13_scale_ue8m0, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_mxfp8_w2_mfma_gfx950_kernel, dim3((D + 63) / 64, max_tiles), dim3(256), 0, stream,
                       act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_e4m3, w2_scale_ue8m0, out_fp32, D, inter);
}

template <bool UseIdx>
__global__ void quantize_bf16_to_fp8_128_wave64_kernel(
    const __hip_bfloat16* __restrict__ src,
    const int32_t* __restrict__ idx,
    uint8_t* __restrict__ dst_fp8,
    uint8_t* __restrict__ dst_sc,
    int M, int K)
{
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int k128 = blockIdx.x * 4 + wid;
    int K128 = K >> 7;
    int m = blockIdx.y;
    if (m >= M) return;
    bool active = (k128 < K128);

    __shared__ float smem_amax[8];
    float amax = 0.0f;
    float2 v = {0.0f, 0.0f};
    if (active) {
        int src_row = UseIdx ? idx[m] : m;
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src + (int64_t)src_row * K + (int64_t)k128 * 128);
        v = bf16x2_u32_to_f32x2(src_u32[lane]);
        amax = fmaxf(fabsf(v.x), fabsf(v.y));
    }
    amax = warp_reduce_max(amax);
    if (warpSize == 32) {
        int wave_id = threadIdx.x >> 5;
        if ((threadIdx.x & 31) == 0) smem_amax[wave_id] = amax;
        __syncthreads();
        amax = fmaxf(smem_amax[wid * 2], smem_amax[wid * 2 + 1]);
        __syncthreads();
    } else {
        amax = __shfl(amax, 0);
    }

    if (active) {
        uint8_t sc = f32_to_ue8m0_ceil(amax);
        float inv_sc = ue8m0_inv_f32(sc);
        if (lane == 0) {
            dst_sc[(int64_t)m * K128 + k128] = sc;
        }

        float a = v.x * inv_sc;
        float b = v.y * inv_sc;
        uint16_t packed;
#if defined(__gfx950__)
        uint32_t r = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
        packed = (uint16_t)(r & 0xFFFFu);
#else
        packed = (uint16_t)f32_to_e4m3(a) | ((uint16_t)f32_to_e4m3(b) << 8);
#endif
        reinterpret_cast<uint16_t*>(dst_fp8 + (int64_t)m * K + (int64_t)k128 * 128)[lane] = packed;
    }
}

void launch_gather_bf16_to_fp8_128(
    const __hip_bfloat16* src, const int32_t* idx,
    uint8_t* dst_fp8, uint8_t* dst_sc, int M, int D, hipStream_t stream)
{
    if (M <= 0 || D <= 0) return;
    int K128 = D >> 7;
    hipLaunchKernelGGL((quantize_bf16_to_fp8_128_wave64_kernel<true>),
                       dim3((K128 + 3) / 4, M), dim3(256), 0, stream,
                       src, idx, dst_fp8, dst_sc, M, D);
}

void launch_quantize_bf16_to_fp8_128(
    const __hip_bfloat16* src, uint8_t* dst_fp8, uint8_t* dst_sc, int M, int K, hipStream_t stream)
{
    if (M <= 0 || K <= 0) return;
    int K128 = K >> 7;
    hipLaunchKernelGGL((quantize_bf16_to_fp8_128_wave64_kernel<false>),
                       dim3((K128 + 3) / 4, M), dim3(256), 0, stream,
                       src, nullptr, dst_fp8, dst_sc, M, K);
}

__global__ void moe_nvfp4_w13_fp8_mfma16_gfx950_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 64;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    int K128 = D >> 7;
    const uint8_t* w_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    alignas(32) __shared__ uint8_t s_X[2][16][128];
    alignas(32) __shared__ uint8_t s_W[2][64][128];
    __shared__ uint8_t s_sx[2][16];
    __shared__ uint8_t s_sw[2][64];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);
    int xm = tid >> 3;
    int xq = tid & 7;

    auto load_stage = [&](int stage, int k128) {
        if (xm < 16) {
            if (xm < m_len) {
                *reinterpret_cast<uint4*>(&s_X[stage][xm][xq * 16]) =
                    reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xm) * D + (int64_t)k128 * 128)[xq];
            } else {
                *reinterpret_cast<uint4*>(&s_X[stage][xm][xq * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 16) {
            s_sx[stage][tid] = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }
        if (ld_wvalid) {
            int blk0 = k128 * 8 + ld_q * 2;
            float bs0 = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0]);
            float bs1 = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0 + 1]);
            float rmax = fmaxf(bs0, bs1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
            float inv_sw = ue8m0_inv_f32(sw);
            if (ld_q == 0) s_sw[stage][ld_r] = sw;

            uint4 w16b = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * half_D + (int64_t)blk0 * 8);
            uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b.x, bs0 * inv_sw);
            uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b.y, bs0 * inv_sw);
            uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b.z, bs1 * inv_sw);
            uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b.w, bs1 * inv_sw);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            if (ld_q == 0) s_sw[stage][ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    int c0 = k_grp * 32;
    int wr0 = wid * 16 + row_local;

    for (int k128 = 0; k128 < K128; ++k128) {
        int cur = k128 & 1;
        int nxt = cur ^ 1;

        uint4 x_nxt = make_uint4(0, 0, 0, 0);
        uint8_t sx_nxt = 127u;
        uint4 w16b_nxt = make_uint4(0, 0, 0, 0);
        float bs0_nxt = 0.0f, bs1_nxt = 0.0f;
        if (k128 + 1 < K128) {
            int kn = k128 + 1;
            if (xm < 16 && xm < m_len) {
                x_nxt = reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xm) * D + (int64_t)kn * 128)[xq];
            }
            if (tid < 16) {
                sx_nxt = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + kn] : 127u;
            }
            if (ld_wvalid) {
                int blk0 = kn * 8 + ld_q * 2;
                bs0_nxt = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0]);
                bs1_nxt = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0 + 1]);
                w16b_nxt = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * half_D + (int64_t)blk0 * 8);
            }
        }

        i32x8_t w_reg = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr0][c0]);
        int sw = (int)s_sw[cur][wr0];
        i32x8_t x_reg = *reinterpret_cast<const i32x8_t*>(&s_X[cur][row_local][c0]);
        int sx = (int)s_sx[cur][row_local];
        acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg, x_reg, acc, 0, 0, 0, sw, 0, sx);

        if (k128 + 1 < K128) {
            if (xm < 16) {
                *reinterpret_cast<uint4*>(&s_X[nxt][xm][xq * 16]) = x_nxt;
            }
            if (tid < 16) s_sx[nxt][tid] = sx_nxt;
            if (ld_wvalid) {
                float rmax = fmaxf(bs0_nxt, bs1_nxt);
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
                uint8_t sw_n = f32_to_ue8m0_ceil(rmax * 6.0f);
                float inv_sw = ue8m0_inv_f32(sw_n);
                if (ld_q == 0) s_sw[nxt][ld_r] = sw_n;
                uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b_nxt.x, bs0_nxt * inv_sw);
                uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b_nxt.y, bs0_nxt * inv_sw);
                uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b_nxt.z, bs1_nxt * inv_sw);
                uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b_nxt.w, bs1_nxt * inv_sw);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
            } else {
                if (ld_q == 0) s_sw[nxt][ld_r] = 127u;
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
        }
    }

    if (row_local < m_len) {
        float gscale = w13_amax[expert] / w13_denom[0];
        float gamma = gammas[m_off + row_local];
        int j0 = ((w_row_base + wid * 16) >> 1) + k_grp * 2;
        auto emit_pair = [&](int j, float g_raw, float u_raw) {
            if (j < inter) {
                float g = g_raw * gscale;
                float u = u_raw * gscale;
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + row_local) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
            }
        };
        emit_pair(j0, acc[0], acc[1]);
        emit_pair(j0 + 1, acc[2], acc[3]);
    }
#endif
}

__global__ void moe_nvfp4_w2_fp8_mfma16_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sc,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 64;
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    int K128 = inter >> 7;
    const uint8_t* w_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s_exp = w2_scale + (int64_t)expert * D * scale_I;

    alignas(32) __shared__ uint8_t s_A[2][16][128];
    alignas(32) __shared__ uint8_t s_W[2][64][128];
    __shared__ uint8_t s_sa[2][16];
    __shared__ uint8_t s_sw[2][64];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);
    int am = tid >> 3;
    int aq = tid & 7;

    auto load_stage = [&](int stage, int k128) {
        if (am < 16) {
            if (am < m_len) {
                *reinterpret_cast<uint4*>(&s_A[stage][am][aq * 16]) =
                    reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + am) * inter + (int64_t)k128 * 128)[aq];
            } else {
                *reinterpret_cast<uint4*>(&s_A[stage][am][aq * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < 16) {
            s_sa[stage][tid] = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }
        if (ld_dvalid) {
            int blk0 = k128 * 8 + ld_q * 2;
            float bs0 = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0]);
            float bs1 = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0 + 1]);
            float rmax = fmaxf(bs0, bs1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
            float inv_sw = ue8m0_inv_f32(sw);
            if (ld_q == 0) s_sw[stage][ld_r] = sw;

            uint4 w16b = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * half_I + (int64_t)blk0 * 8);
            uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b.x, bs0 * inv_sw);
            uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b.y, bs0 * inv_sw);
            uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b.z, bs1 * inv_sw);
            uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b.w, bs1 * inv_sw);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            if (ld_q == 0) s_sw[stage][ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    int c0 = k_grp * 32;
    int wr0 = wid * 16 + row_local;

    for (int k128 = 0; k128 < K128; ++k128) {
        int cur = k128 & 1;
        int nxt = cur ^ 1;

        uint4 a_nxt = make_uint4(0, 0, 0, 0);
        uint8_t sa_nxt = 127u;
        uint4 w16b_nxt = make_uint4(0, 0, 0, 0);
        float bs0_nxt = 0.0f, bs1_nxt = 0.0f;
        if (k128 + 1 < K128) {
            int kn = k128 + 1;
            if (am < 16 && am < m_len) {
                a_nxt = reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + am) * inter + (int64_t)kn * 128)[aq];
            }
            if (tid < 16) {
                sa_nxt = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + kn] : 127u;
            }
            if (ld_dvalid) {
                int blk0 = kn * 8 + ld_q * 2;
                bs0_nxt = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0]);
                bs1_nxt = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0 + 1]);
                w16b_nxt = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * half_I + (int64_t)blk0 * 8);
            }
        }

        i32x8_t w_reg = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr0][c0]);
        int sw = (int)s_sw[cur][wr0];
        i32x8_t a_reg = *reinterpret_cast<const i32x8_t*>(&s_A[cur][row_local][c0]);
        int sa = (int)s_sa[cur][row_local];
        acc = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg, a_reg, acc, 0, 0, 0, sw, 0, sa);

        if (k128 + 1 < K128) {
            if (am < 16) {
                *reinterpret_cast<uint4*>(&s_A[nxt][am][aq * 16]) = a_nxt;
            }
            if (tid < 16) s_sa[nxt][tid] = sa_nxt;
            if (ld_dvalid) {
                float rmax = fmaxf(bs0_nxt, bs1_nxt);
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
                uint8_t sw_n = f32_to_ue8m0_ceil(rmax * 6.0f);
                float inv_sw = ue8m0_inv_f32(sw_n);
                if (ld_q == 0) s_sw[nxt][ld_r] = sw_n;
                uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b_nxt.x, bs0_nxt * inv_sw);
                uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b_nxt.y, bs0_nxt * inv_sw);
                uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b_nxt.z, bs1_nxt * inv_sw);
                uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b_nxt.w, bs1_nxt * inv_sw);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
            } else {
                if (ld_q == 0) s_sw[nxt][ld_r] = 127u;
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
        }
    }

    if (row_local < m_len) {
        float gscale = w2_amax[expert] / w2_denom[0];
        int d_base = d_base_blk + wid * 16 + k_grp * 4;
        if (d_base + 3 < D) {
            __hip_bfloat16* dst = y_exp_bf16 + (int64_t)(m_off + row_local) * D + d_base;
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                f32x2_to_bf16x2_u32(acc[0] * gscale, acc[1] * gscale),
                f32x2_to_bf16x2_u32(acc[2] * gscale, acc[3] * gscale));
        }
    }
#endif
}

template <int BM>
__global__ void moe_nvfp4_w13_fp8_mfma_gfx950_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    constexpr int kMT = BM / 32;
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 128;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    int K128 = D >> 7;
    const uint8_t* w_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    alignas(32) __shared__ uint8_t s_X[2][BM][128];
    alignas(32) __shared__ uint8_t s_W[2][128][128];
    __shared__ uint8_t s_sx[2][BM];
    __shared__ uint8_t s_sw[2][128];

    f32x4_t acc0[kMT], acc1[kMT];
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);
    int xm = tid >> 3;
    int xq = tid & 7;

    auto load_stage = [&](int stage, int k128) {
        #pragma unroll
        for (int xr = xm; xr < BM; xr += 64) {
            if (xr < m_len) {
                *reinterpret_cast<uint4*>(&s_X[stage][xr][xq * 16]) =
                    reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xr) * D + (int64_t)k128 * 128)[xq];
            } else {
                *reinterpret_cast<uint4*>(&s_X[stage][xr][xq * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < BM) {
            s_sx[stage][tid] = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }
        if (ld_wvalid) {
            int blk0 = k128 * 8 + ld_q * 2;
            float bs0 = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0]);
            float bs1 = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0 + 1]);
            float rmax = fmaxf(bs0, bs1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
            float inv_sw = ue8m0_inv_f32(sw);
            if (ld_q == 0) s_sw[stage][ld_r] = sw;

            uint4 w16b = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * half_D + (int64_t)blk0 * 8);
            uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b.x, bs0 * inv_sw);
            uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b.y, bs0 * inv_sw);
            uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b.z, bs1 * inv_sw);
            uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b.w, bs1 * inv_sw);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            if (ld_q == 0) s_sw[stage][ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    int c0 = k_grp * 32;
    int wr0 = w_n * 32 + row_local;
    int wr1 = wr0 + 16;

    for (int k128 = 0; k128 < K128; ++k128) {
        int cur = k128 & 1;
        int nxt = cur ^ 1;

        uint4 x_nxt[kMT / 2 > 0 ? kMT / 2 : 1];
        uint8_t sx_nxt = 127u;
        uint4 w16b_nxt = make_uint4(0, 0, 0, 0);
        float bs0_nxt = 0.0f, bs1_nxt = 0.0f;
        if (k128 + 1 < K128) {
            int kn = k128 + 1;
            int xi = 0;
            #pragma unroll
            for (int xr = xm; xr < BM; xr += 64) {
                x_nxt[xi++] = (xr < m_len)
                    ? reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xr) * D + (int64_t)kn * 128)[xq]
                    : make_uint4(0, 0, 0, 0);
            }
            if (tid < BM) {
                sx_nxt = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + kn] : 127u;
            }
            if (ld_wvalid) {
                int blk0 = kn * 8 + ld_q * 2;
                bs0_nxt = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0]);
                bs1_nxt = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk0 + 1]);
                w16b_nxt = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * half_D + (int64_t)blk0 * 8);
            }
        }

        i32x8_t w_reg0 = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr0][c0]);
        i32x8_t w_reg1 = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr1][c0]);
        int sw0 = (int)s_sw[cur][wr0];
        int sw1 = (int)s_sw[cur][wr1];

        #pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            int m_base = (w_m * kMT + mt) * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                i32x8_t x_reg = *reinterpret_cast<const i32x8_t*>(&s_X[cur][m_idx][c0]);
                int sx = (int)s_sx[cur][m_idx];
                acc0[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg0, x_reg, acc0[mt], 0, 0, 0, sw0, 0, sx);
                acc1[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg1, x_reg, acc1[mt], 0, 0, 0, sw1, 0, sx);
            }
        }

        if (k128 + 1 < K128) {
            int xi = 0;
            #pragma unroll
            for (int xr = xm; xr < BM; xr += 64) {
                *reinterpret_cast<uint4*>(&s_X[nxt][xr][xq * 16]) = x_nxt[xi++];
            }
            if (tid < BM) s_sx[nxt][tid] = sx_nxt;
            if (ld_wvalid) {
                float rmax = fmaxf(bs0_nxt, bs1_nxt);
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
                uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
                float inv_sw = ue8m0_inv_f32(sw);
                if (ld_q == 0) s_sw[nxt][ld_r] = sw;
                uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b_nxt.x, bs0_nxt * inv_sw);
                uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b_nxt.y, bs0_nxt * inv_sw);
                uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b_nxt.z, bs1_nxt * inv_sw);
                uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b_nxt.w, bs1_nxt * inv_sw);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
            } else {
                if (ld_q == 0) s_sw[nxt][ld_r] = 127u;
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
        }
    }

    float gscale = w13_amax[expert] / w13_denom[0];
    int j0_a = ((w_row_base + w_n * 32) >> 1) + k_grp * 2;
    int j0_b = j0_a + 8;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        int m_idx = (w_m * kMT + mt) * 16 + row_local;
        if (m_idx < m_len) {
            float gamma = gammas[m_off + m_idx];
            auto emit_pair = [&](int j, float g_raw, float u_raw) {
                if (j < inter) {
                    float g = g_raw * gscale;
                    float u = u_raw * gscale;
                    float sig = 1.0f / (1.0f + expf(-g));
                    float gc = tanhf(g / gate_cap) * gate_cap;
                    float uc = tanhf(u / up_cap) * up_cap;
                    act_bf16[(int64_t)(m_off + m_idx) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
                }
            };
            emit_pair(j0_a, acc0[mt][0], acc0[mt][1]);
            emit_pair(j0_a + 1, acc0[mt][2], acc0[mt][3]);
            emit_pair(j0_b, acc1[mt][0], acc1[mt][1]);
            emit_pair(j0_b + 1, acc1[mt][2], acc1[mt][3]);
        }
    }
#endif
}

template <int BM>
__global__ void moe_nvfp4_w2_fp8_mfma_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sc,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
#if defined(__gfx950__)
    constexpr int kMT = BM / 32;
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 128;
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    int K128 = inter >> 7;
    const uint8_t* w_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s_exp = w2_scale + (int64_t)expert * D * scale_I;

    alignas(32) __shared__ uint8_t s_A[2][BM][128];
    alignas(32) __shared__ uint8_t s_W[2][128][128];
    __shared__ uint8_t s_sa[2][BM];
    __shared__ uint8_t s_sw[2][128];

    f32x4_t acc0[kMT], acc1[kMT];
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);
    int am = tid >> 3;
    int aq = tid & 7;

    auto load_stage = [&](int stage, int k128) {
        #pragma unroll
        for (int ar = am; ar < BM; ar += 64) {
            if (ar < m_len) {
                *reinterpret_cast<uint4*>(&s_A[stage][ar][aq * 16]) =
                    reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + ar) * inter + (int64_t)k128 * 128)[aq];
            } else {
                *reinterpret_cast<uint4*>(&s_A[stage][ar][aq * 16]) = make_uint4(0, 0, 0, 0);
            }
        }
        if (tid < BM) {
            s_sa[stage][tid] = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }
        if (ld_dvalid) {
            int blk0 = k128 * 8 + ld_q * 2;
            float bs0 = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0]);
            float bs1 = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0 + 1]);
            float rmax = fmaxf(bs0, bs1);
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
            uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
            float inv_sw = ue8m0_inv_f32(sw);
            if (ld_q == 0) s_sw[stage][ld_r] = sw;

            uint4 w16b = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * half_I + (int64_t)blk0 * 8);
            uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b.x, bs0 * inv_sw);
            uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b.y, bs0 * inv_sw);
            uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b.z, bs1 * inv_sw);
            uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b.w, bs1 * inv_sw);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
        } else {
            if (ld_q == 0) s_sw[stage][ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[stage][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
    };

    load_stage(0, 0);
    __syncthreads();

    int c0 = k_grp * 32;
    int wr0 = w_n * 32 + row_local;
    int wr1 = wr0 + 16;

    for (int k128 = 0; k128 < K128; ++k128) {
        int cur = k128 & 1;
        int nxt = cur ^ 1;

        uint4 a_nxt[kMT / 2 > 0 ? kMT / 2 : 1];
        uint8_t sa_nxt = 127u;
        uint4 w16b_nxt = make_uint4(0, 0, 0, 0);
        float bs0_nxt = 0.0f, bs1_nxt = 0.0f;
        if (k128 + 1 < K128) {
            int kn = k128 + 1;
            int ai = 0;
            #pragma unroll
            for (int ar = am; ar < BM; ar += 64) {
                a_nxt[ai++] = (ar < m_len)
                    ? reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + ar) * inter + (int64_t)kn * 128)[aq]
                    : make_uint4(0, 0, 0, 0);
            }
            if (tid < BM) {
                sa_nxt = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + kn] : 127u;
            }
            if (ld_dvalid) {
                int blk0 = kn * 8 + ld_q * 2;
                bs0_nxt = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0]);
                bs1_nxt = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk0 + 1]);
                w16b_nxt = *reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * half_I + (int64_t)blk0 * 8);
            }
        }

        i32x8_t w_reg0 = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr0][c0]);
        i32x8_t w_reg1 = *reinterpret_cast<const i32x8_t*>(&s_W[cur][wr1][c0]);
        int sw0 = (int)s_sw[cur][wr0];
        int sw1 = (int)s_sw[cur][wr1];

        #pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            int m_base = (w_m * kMT + mt) * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                i32x8_t a_reg = *reinterpret_cast<const i32x8_t*>(&s_A[cur][m_idx][c0]);
                int sa = (int)s_sa[cur][m_idx];
                acc0[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg0, a_reg, acc0[mt], 0, 0, 0, sw0, 0, sa);
                acc1[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg1, a_reg, acc1[mt], 0, 0, 0, sw1, 0, sa);
            }
        }

        if (k128 + 1 < K128) {
            int ai = 0;
            #pragma unroll
            for (int ar = am; ar < BM; ar += 64) {
                *reinterpret_cast<uint4*>(&s_A[nxt][ar][aq * 16]) = a_nxt[ai++];
            }
            if (tid < BM) s_sa[nxt][tid] = sa_nxt;
            if (ld_dvalid) {
                float rmax = fmaxf(bs0_nxt, bs1_nxt);
                rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
                uint8_t sw = f32_to_ue8m0_ceil(rmax * 6.0f);
                float inv_sw = ue8m0_inv_f32(sw);
                if (ld_q == 0) s_sw[nxt][ld_r] = sw;
                uint2 p0 = nvfp4_8_to_fp8x8_u2(w16b_nxt.x, bs0_nxt * inv_sw);
                uint2 p1 = nvfp4_8_to_fp8x8_u2(w16b_nxt.y, bs0_nxt * inv_sw);
                uint2 p2 = nvfp4_8_to_fp8x8_u2(w16b_nxt.z, bs1_nxt * inv_sw);
                uint2 p3 = nvfp4_8_to_fp8x8_u2(w16b_nxt.w, bs1_nxt * inv_sw);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(p0.x, p0.y, p1.x, p1.y);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(p2.x, p2.y, p3.x, p3.y);
            } else {
                if (ld_q == 0) s_sw[nxt][ld_r] = 127u;
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[nxt][ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
            }
            __syncthreads();
        }
    }

    float gscale = w2_amax[expert] / w2_denom[0];
    int d_base0 = d_base_blk + w_n * 32 + k_grp * 4;
    int d_base1 = d_base0 + 16;
    #pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        int m_idx = (w_m * kMT + mt) * 16 + row_local;
        if (m_idx < m_len) {
            __hip_bfloat16* dst0 = y_exp_bf16 + (int64_t)(m_off + m_idx) * D + d_base0;
            __hip_bfloat16* dst1 = y_exp_bf16 + (int64_t)(m_off + m_idx) * D + d_base1;
            if (d_base0 + 3 < D) {
                *reinterpret_cast<uint2*>(dst0) = make_uint2(
                    f32x2_to_bf16x2_u32(acc0[mt][0] * gscale, acc0[mt][1] * gscale),
                    f32x2_to_bf16x2_u32(acc0[mt][2] * gscale, acc0[mt][3] * gscale));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (d_base0 + i < D) dst0[i] = __float2bfloat16(acc0[mt][i] * gscale);
                }
            }
            if (d_base1 + 3 < D) {
                *reinterpret_cast<uint2*>(dst1) = make_uint2(
                    f32x2_to_bf16x2_u32(acc1[mt][0] * gscale, acc1[mt][1] * gscale),
                    f32x2_to_bf16x2_u32(acc1[mt][2] * gscale, acc1[mt][3] * gscale));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (d_base1 + i < D) dst1[i] = __float2bfloat16(acc1[mt][i] * gscale);
                }
            }
        }
    }
#endif
}

__global__ void moe_mxfp8_w13_fp8_mfma_gfx950_kernel(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_sc,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 128;
    int64_t scale_D = D >> 5;
    int K128 = D >> 7;
    const uint8_t* w_exp = w13_e4m3 + (int64_t)expert * (2 * inter) * D;
    const uint8_t* s_exp = w13_scale_ue8m0 + (int64_t)expert * (2 * inter) * scale_D;

    alignas(32) __shared__ uint8_t s_X[64][160];
    alignas(32) __shared__ uint8_t s_W[128][160];
    __shared__ uint8_t s_sx[64];
    __shared__ uint8_t s_sw[128];

    f32x4_t acc0[2], acc1[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);
    int xm = tid >> 3;
    int xq = tid & 7;

    for (int k128 = 0; k128 < K128; ++k128) {
        if (xm < m_len) {
            *reinterpret_cast<uint4*>(&s_X[xm][xq * 16]) =
                reinterpret_cast<const uint4*>(x_fp8 + (int64_t)(m_off + xm) * D + (int64_t)k128 * 128)[xq];
        } else {
            *reinterpret_cast<uint4*>(&s_X[xm][xq * 16]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            s_sx[tid] = (tid < m_len) ? x_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }

        if (ld_wvalid) {
            int blk = k128 * 4 + ld_q;
            uint8_t sb = s_exp[(int64_t)ld_wrow * scale_D + blk];
            int smax = (int)sb;
            smax = max(smax, __shfl_xor(smax, 1));
            smax = max(smax, __shfl_xor(smax, 2));
            if (ld_q == 0) s_sw[ld_r] = (uint8_t)smax;

            const uint4* wp = reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_wrow * D + (int64_t)blk * 32);
            if ((int)sb == smax) {
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = wp[0];
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = wp[1];
            } else {
                float ratio = ue8m0_to_f32(sb) * ue8m0_inv_f32((uint8_t)smax);
                auto rescale16 = [&](uint4 v) -> uint4 {
                    uint32_t in_w[4] = {v.x, v.y, v.z, v.w};
                    uint32_t out_w[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t w = in_w[i];
                        uint32_t r = 0;
                        r = __builtin_amdgcn_cvt_pk_fp8_f32(e4m3_to_f32(w & 0xFFu) * ratio, e4m3_to_f32((w >> 8) & 0xFFu) * ratio, r, false);
                        r = __builtin_amdgcn_cvt_pk_fp8_f32(e4m3_to_f32((w >> 16) & 0xFFu) * ratio, e4m3_to_f32((w >> 24) & 0xFFu) * ratio, r, true);
                        out_w[i] = r;
                    }
                    return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                };
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = rescale16(wp[0]);
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = rescale16(wp[1]);
            }
        } else {
            if (ld_q == 0) s_sw[ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 32;
        int wr0 = w_n * 32 + row_local;
        int wr1 = wr0 + 16;
        i32x8_t w_reg0 = *reinterpret_cast<const i32x8_t*>(&s_W[wr0][c0]);
        i32x8_t w_reg1 = *reinterpret_cast<const i32x8_t*>(&s_W[wr1][c0]);
        int sw0 = (int)s_sw[wr0];
        int sw1 = (int)s_sw[wr1];

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int m_base = (w_m * 2 + mt) * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                i32x8_t x_reg = *reinterpret_cast<const i32x8_t*>(&s_X[m_idx][c0]);
                int sx = (int)s_sx[m_idx];
                acc0[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg0, x_reg, acc0[mt], 0, 0, 0, sw0, 0, sx);
                acc1[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg1, x_reg, acc1[mt], 0, 0, 0, sw1, 0, sx);
            }
        }
        __syncthreads();
    }

    int j0_a = ((w_row_base + w_n * 32) >> 1) + k_grp * 2;
    int j0_b = j0_a + 8;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_idx = (w_m * 2 + mt) * 16 + row_local;
        if (m_idx < m_len) {
            float gamma = gammas[m_off + m_idx];
            auto emit_pair = [&](int j, float g, float u) {
                if (j < inter) {
                    float sig = 1.0f / (1.0f + expf(-g));
                    float gc = tanhf(g / gate_cap) * gate_cap;
                    float uc = tanhf(u / up_cap) * up_cap;
                    act_bf16[(int64_t)(m_off + m_idx) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
                }
            };
            emit_pair(j0_a, acc0[mt][0], acc0[mt][1]);
            emit_pair(j0_a + 1, acc0[mt][2], acc0[mt][3]);
            emit_pair(j0_b, acc1[mt][0], acc1[mt][1]);
            emit_pair(j0_b + 1, acc1[mt][2], acc1[mt][3]);
        }
    }
#endif
}

__global__ void moe_mxfp8_w2_fp8_mfma_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const uint8_t* __restrict__ act_sc,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int w_n = wid & 3;
    int w_m = wid >> 2;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 128;
    int64_t scale_I = inter >> 5;
    int K128 = inter >> 7;
    const uint8_t* w_exp = w2_e4m3 + (int64_t)expert * D * inter;
    const uint8_t* s_exp = w2_scale_ue8m0 + (int64_t)expert * D * scale_I;

    alignas(32) __shared__ uint8_t s_A[64][160];
    alignas(32) __shared__ uint8_t s_W[128][160];
    __shared__ uint8_t s_sa[64];
    __shared__ uint8_t s_sw[128];

    f32x4_t acc0[2], acc1[2];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        acc0[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
        acc1[mt] = {0.0f, 0.0f, 0.0f, 0.0f};
    }

    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);
    int am = tid >> 3;
    int aq = tid & 7;

    for (int k128 = 0; k128 < K128; ++k128) {
        if (am < m_len) {
            *reinterpret_cast<uint4*>(&s_A[am][aq * 16]) =
                reinterpret_cast<const uint4*>(act_fp8 + (int64_t)(m_off + am) * inter + (int64_t)k128 * 128)[aq];
        } else {
            *reinterpret_cast<uint4*>(&s_A[am][aq * 16]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < 64) {
            s_sa[tid] = (tid < m_len) ? act_sc[(int64_t)(m_off + tid) * K128 + k128] : 127u;
        }

        if (ld_dvalid) {
            int blk = k128 * 4 + ld_q;
            uint8_t sb = s_exp[(int64_t)ld_drow * scale_I + blk];
            int smax = (int)sb;
            smax = max(smax, __shfl_xor(smax, 1));
            smax = max(smax, __shfl_xor(smax, 2));
            if (ld_q == 0) s_sw[ld_r] = (uint8_t)smax;

            const uint4* wp = reinterpret_cast<const uint4*>(w_exp + (int64_t)ld_drow * inter + (int64_t)blk * 32);
            if ((int)sb == smax) {
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = wp[0];
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = wp[1];
            } else {
                float ratio = ue8m0_to_f32(sb) * ue8m0_inv_f32((uint8_t)smax);
                auto rescale16 = [&](uint4 v) -> uint4 {
                    uint32_t in_w[4] = {v.x, v.y, v.z, v.w};
                    uint32_t out_w[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t w = in_w[i];
                        uint32_t r = 0;
                        r = __builtin_amdgcn_cvt_pk_fp8_f32(e4m3_to_f32(w & 0xFFu) * ratio, e4m3_to_f32((w >> 8) & 0xFFu) * ratio, r, false);
                        r = __builtin_amdgcn_cvt_pk_fp8_f32(e4m3_to_f32((w >> 16) & 0xFFu) * ratio, e4m3_to_f32((w >> 24) & 0xFFu) * ratio, r, true);
                        out_w[i] = r;
                    }
                    return make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]);
                };
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = rescale16(wp[0]);
                *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = rescale16(wp[1]);
            }
        } else {
            if (ld_q == 0) s_sw[ld_r] = 127u;
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 32 + 16]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 32;
        int wr0 = w_n * 32 + row_local;
        int wr1 = wr0 + 16;
        i32x8_t w_reg0 = *reinterpret_cast<const i32x8_t*>(&s_W[wr0][c0]);
        i32x8_t w_reg1 = *reinterpret_cast<const i32x8_t*>(&s_W[wr1][c0]);
        int sw0 = (int)s_sw[wr0];
        int sw1 = (int)s_sw[wr1];

        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int m_base = (w_m * 2 + mt) * 16;
            if (m_base < m_len) {
                int m_idx = m_base + row_local;
                i32x8_t a_reg = *reinterpret_cast<const i32x8_t*>(&s_A[m_idx][c0]);
                int sa = (int)s_sa[m_idx];
                acc0[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg0, a_reg, acc0[mt], 0, 0, 0, sw0, 0, sa);
                acc1[mt] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(w_reg1, a_reg, acc1[mt], 0, 0, 0, sw1, 0, sa);
            }
        }
        __syncthreads();
    }

    int d_base0 = d_base_blk + w_n * 32 + k_grp * 4;
    int d_base1 = d_base0 + 16;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int m_idx = (w_m * 2 + mt) * 16 + row_local;
        if (m_idx < m_len) {
            __hip_bfloat16* dst0 = y_exp_bf16 + (int64_t)(m_off + m_idx) * D + d_base0;
            __hip_bfloat16* dst1 = y_exp_bf16 + (int64_t)(m_off + m_idx) * D + d_base1;
            if (d_base0 + 3 < D) {
                *reinterpret_cast<uint2*>(dst0) = make_uint2(
                    f32x2_to_bf16x2_u32(acc0[mt][0], acc0[mt][1]),
                    f32x2_to_bf16x2_u32(acc0[mt][2], acc0[mt][3]));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (d_base0 + i < D) dst0[i] = __float2bfloat16(acc0[mt][i]);
                }
            }
            if (d_base1 + 3 < D) {
                *reinterpret_cast<uint2*>(dst1) = make_uint2(
                    f32x2_to_bf16x2_u32(acc1[mt][0], acc1[mt][1]),
                    f32x2_to_bf16x2_u32(acc1[mt][2], acc1[mt][3]));
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (d_base1 + i < D) dst1[i] = __float2bfloat16(acc1[mt][i]);
                }
            }
        }
    }
#endif
}

void launch_moe_nvfp4_grouped_fp8_mfma(
    const uint8_t* x_fp8, const uint8_t* x_sc, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, uint8_t* act_fp8, uint8_t* act_sc, __hip_bfloat16* y_exp_bf16,
    int TK, int D, int inter, float gate_cap, float up_cap, hipStream_t stream,
    int m_tile)
{
    if (max_tiles <= 0) return;
    if (m_tile == 128) {
        hipLaunchKernelGGL((moe_nvfp4_w13_fp8_mfma_gfx950_kernel<128>), dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                           x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
        hipLaunchKernelGGL((moe_nvfp4_w2_fp8_mfma_gfx950_kernel<128>), dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                           act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, y_exp_bf16, D, inter);
    } else if (m_tile == 16) {
        hipLaunchKernelGGL(moe_nvfp4_w13_fp8_mfma16_gfx950_kernel, dim3((2 * inter + 63) / 64, max_tiles), dim3(256), 0, stream,
                           x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
        hipLaunchKernelGGL(moe_nvfp4_w2_fp8_mfma16_gfx950_kernel, dim3((D + 63) / 64, max_tiles), dim3(256), 0, stream,
                           act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, y_exp_bf16, D, inter);
    } else if (m_tile == 32) {
        hipLaunchKernelGGL((moe_nvfp4_w13_fp8_mfma_gfx950_kernel<32>), dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                           x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
        hipLaunchKernelGGL((moe_nvfp4_w2_fp8_mfma_gfx950_kernel<32>), dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                           act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, y_exp_bf16, D, inter);
    } else {
        hipLaunchKernelGGL((moe_nvfp4_w13_fp8_mfma_gfx950_kernel<64>), dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                           x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
        hipLaunchKernelGGL((moe_nvfp4_w2_fp8_mfma_gfx950_kernel<64>), dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                           act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, y_exp_bf16, D, inter);
    }
}

void launch_moe_mxfp8_grouped_fp8_mfma(
    const uint8_t* x_fp8, const uint8_t* x_sc, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    __hip_bfloat16* act_bf16, uint8_t* act_fp8, uint8_t* act_sc, __hip_bfloat16* y_exp_bf16,
    int TK, int D, int inter, float gate_cap, float up_cap, hipStream_t stream,
    int)
{
    if (max_tiles <= 0) return;
    hipLaunchKernelGGL(moe_mxfp8_w13_fp8_mfma_gfx950_kernel, dim3((2 * inter + 127) / 128, max_tiles), dim3(512), 0, stream,
                       x_fp8, x_sc, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_e4m3, w13_scale_ue8m0, act_bf16, D, inter, gate_cap, up_cap);
    launch_quantize_bf16_to_fp8_128(act_bf16, act_fp8, act_sc, TK, inter, stream);
    hipLaunchKernelGGL(moe_mxfp8_w2_fp8_mfma_gfx950_kernel, dim3((D + 127) / 128, max_tiles), dim3(512), 0, stream,
                       act_fp8, act_sc, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_e4m3, w2_scale_ue8m0, y_exp_bf16, D, inter);
}

__global__ void moe_reduce_topk_bf16_kernel(
    const __hip_bfloat16* __restrict__ y_exp_bf16,
    const int32_t* __restrict__ inv_idx,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int K)
{
    int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int D8 = D >> 3;
    if (d8 >= D8 || t >= T) return;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
    const int32_t* inv_t = inv_idx + (int64_t)t * K;
    for (int k = 0; k < K; ++k) {
        int pos = inv_t[k];
        if (pos >= 0) {
            uint4 v = reinterpret_cast<const uint4*>(y_exp_bf16 + (int64_t)pos * D)[d8];
            float2 f0 = bf16x2_u32_to_f32x2(v.x);
            float2 f1 = bf16x2_u32_to_f32x2(v.y);
            float2 f2 = bf16x2_u32_to_f32x2(v.z);
            float2 f3 = bf16x2_u32_to_f32x2(v.w);
            s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
            s4 += f2.x; s5 += f2.y; s6 += f3.x; s7 += f3.y;
        }
    }
    reinterpret_cast<uint4*>(out + (int64_t)t * D)[d8] = make_uint4(
        f32x2_to_bf16x2_u32(s0, s1),
        f32x2_to_bf16x2_u32(s2, s3),
        f32x2_to_bf16x2_u32(s4, s5),
        f32x2_to_bf16x2_u32(s6, s7));
}

__global__ void moe_reduce_topk_sconv_batched_kernel(
    const __hip_bfloat16* __restrict__ y_exp_bf16,
    const int32_t* __restrict__ inv_idx,
    const __hip_bfloat16* __restrict__ sconv_w,
    __hip_bfloat16* __restrict__ sconv_state_pool,
    const int32_t* __restrict__ d_slot_ids,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int K)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (d >= D || t >= T) return;

    float sum = 0.0f;
    const int32_t* inv_t = inv_idx + (int64_t)t * K;
    for (int k = 0; k < K; ++k) {
        int pos = inv_t[k];
        if (pos >= 0) sum += __bfloat162float(y_exp_bf16[(int64_t)pos * D + d]);
    }
    float xt = __bfloat162float(__float2bfloat16(sum));
    int slot_id = d_slot_ids[t];
    __hip_bfloat16* st = sconv_state_pool + (int64_t)slot_id * 3 * D;
    float s0 = __bfloat162float(st[0 * D + d]);
    float s1 = __bfloat162float(st[1 * D + d]);
    float s2 = __bfloat162float(st[2 * D + d]);
    float y = (__bfloat162float(sconv_w[d * 4 + 0]) * s0 +
               __bfloat162float(sconv_w[d * 4 + 1]) * s1 +
               __bfloat162float(sconv_w[d * 4 + 2]) * s2 +
               __bfloat162float(sconv_w[d * 4 + 3]) * xt + xt) * 0.44721359549995793f;
    __hip_bfloat16 out_v = __float2bfloat16(y);
    int64_t idx = (int64_t)t * D + d;
    if (add_a) {
        float a = __bfloat162float(add_a[idx]);
        if (add_b) a = __bfloat162float(__float2bfloat16(a + __bfloat162float(add_b[idx])));
        out_v = __float2bfloat16(a + __bfloat162float(out_v));
    }
    st[0 * D + d] = __float2bfloat16(s1);
    st[1 * D + d] = __float2bfloat16(s2);
    st[2 * D + d] = __float2bfloat16(xt);
    out[idx] = out_v;
}

__global__ void moe_reduce_topk_sconv_batched_vec8_kernel(
    const __hip_bfloat16* __restrict__ y_exp_bf16,
    const int32_t* __restrict__ inv_idx,
    const __hip_bfloat16* __restrict__ sconv_w,
    __hip_bfloat16* __restrict__ sconv_state_pool,
    const int32_t* __restrict__ d_slot_ids,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int K)
{
    int d8 = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int D8 = D >> 3;
    if (d8 >= D8 || t >= T) return;

    float sum[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int32_t* inv_t = inv_idx + (int64_t)t * K;
    for (int k = 0; k < K; ++k) {
        int pos = inv_t[k];
        if (pos >= 0) {
            uint4 v = reinterpret_cast<const uint4*>(y_exp_bf16 + (int64_t)pos * D)[d8];
            float2 f0 = bf16x2_u32_to_f32x2(v.x);
            float2 f1 = bf16x2_u32_to_f32x2(v.y);
            float2 f2 = bf16x2_u32_to_f32x2(v.z);
            float2 f3 = bf16x2_u32_to_f32x2(v.w);
            sum[0] += f0.x; sum[1] += f0.y;
            sum[2] += f1.x; sum[3] += f1.y;
            sum[4] += f2.x; sum[5] += f2.y;
            sum[6] += f3.x; sum[7] += f3.y;
        }
    }

    int slot_id = d_slot_ids[t];
    __hip_bfloat16* st = sconv_state_pool + (int64_t)slot_id * 3 * D;
    uint4 st0_u4 = reinterpret_cast<const uint4*>(st + 0 * D)[d8];
    uint4 st1_u4 = reinterpret_cast<const uint4*>(st + 1 * D)[d8];
    uint4 st2_u4 = reinterpret_cast<const uint4*>(st + 2 * D)[d8];

    float2 s0_0 = bf16x2_u32_to_f32x2(st0_u4.x), s0_1 = bf16x2_u32_to_f32x2(st0_u4.y);
    float2 s0_2 = bf16x2_u32_to_f32x2(st0_u4.z), s0_3 = bf16x2_u32_to_f32x2(st0_u4.w);
    float2 s1_0 = bf16x2_u32_to_f32x2(st1_u4.x), s1_1 = bf16x2_u32_to_f32x2(st1_u4.y);
    float2 s1_2 = bf16x2_u32_to_f32x2(st1_u4.z), s1_3 = bf16x2_u32_to_f32x2(st1_u4.w);
    float2 s2_0 = bf16x2_u32_to_f32x2(st2_u4.x), s2_1 = bf16x2_u32_to_f32x2(st2_u4.y);
    float2 s2_2 = bf16x2_u32_to_f32x2(st2_u4.z), s2_3 = bf16x2_u32_to_f32x2(st2_u4.w);

    float s0_arr[8] = {s0_0.x, s0_0.y, s0_1.x, s0_1.y, s0_2.x, s0_2.y, s0_3.x, s0_3.y};
    float s1_arr[8] = {s1_0.x, s1_0.y, s1_1.x, s1_1.y, s1_2.x, s1_2.y, s1_3.x, s1_3.y};
    float s2_arr[8] = {s2_0.x, s2_0.y, s2_1.x, s2_1.y, s2_2.x, s2_2.y, s2_3.x, s2_3.y};

    float aa_arr[8], ab_arr[8];
    if (add_a) {
        uint4 av = reinterpret_cast<const uint4*>(add_a + (int64_t)t * D)[d8];
        float2 a0 = bf16x2_u32_to_f32x2(av.x), a1 = bf16x2_u32_to_f32x2(av.y);
        float2 a2 = bf16x2_u32_to_f32x2(av.z), a3 = bf16x2_u32_to_f32x2(av.w);
        aa_arr[0] = a0.x; aa_arr[1] = a0.y; aa_arr[2] = a1.x; aa_arr[3] = a1.y;
        aa_arr[4] = a2.x; aa_arr[5] = a2.y; aa_arr[6] = a3.x; aa_arr[7] = a3.y;
        if (add_b) {
            uint4 bv = reinterpret_cast<const uint4*>(add_b + (int64_t)t * D)[d8];
            float2 b0 = bf16x2_u32_to_f32x2(bv.x), b1 = bf16x2_u32_to_f32x2(bv.y);
            float2 b2 = bf16x2_u32_to_f32x2(bv.z), b3 = bf16x2_u32_to_f32x2(bv.w);
            ab_arr[0] = b0.x; ab_arr[1] = b0.y; ab_arr[2] = b1.x; ab_arr[3] = b1.y;
            ab_arr[4] = b2.x; ab_arr[5] = b2.y; ab_arr[6] = b3.x; ab_arr[7] = b3.y;
        }
    }

    int d_base = d8 * 8;
    float xt_arr[8], out_arr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = d_base + i;
        uint2 wv = *reinterpret_cast<const uint2*>(sconv_w + d * 4);
        float2 w01 = bf16x2_u32_to_f32x2(wv.x);
        float2 w23 = bf16x2_u32_to_f32x2(wv.y);
        float xt = __bfloat162float(__float2bfloat16(sum[i]));
        xt_arr[i] = xt;
        float y = (w01.x * s0_arr[i] + w01.y * s1_arr[i] + w23.x * s2_arr[i] + w23.y * xt + xt) * 0.44721359549995793f;
        float ov = __bfloat162float(__float2bfloat16(y));
        if (add_a) {
            float a = aa_arr[i];
            if (add_b) a = __bfloat162float(__float2bfloat16(a + ab_arr[i]));
            ov = a + ov;
        }
        out_arr[i] = ov;
    }

    reinterpret_cast<uint4*>(st + 0 * D)[d8] = st1_u4;
    reinterpret_cast<uint4*>(st + 1 * D)[d8] = st2_u4;
    reinterpret_cast<uint4*>(st + 2 * D)[d8] = make_uint4(
        f32x2_to_bf16x2_u32(xt_arr[0], xt_arr[1]),
        f32x2_to_bf16x2_u32(xt_arr[2], xt_arr[3]),
        f32x2_to_bf16x2_u32(xt_arr[4], xt_arr[5]),
        f32x2_to_bf16x2_u32(xt_arr[6], xt_arr[7]));
    reinterpret_cast<uint4*>(out + (int64_t)t * D)[d8] = make_uint4(
        f32x2_to_bf16x2_u32(out_arr[0], out_arr[1]),
        f32x2_to_bf16x2_u32(out_arr[2], out_arr[3]),
        f32x2_to_bf16x2_u32(out_arr[4], out_arr[5]),
        f32x2_to_bf16x2_u32(out_arr[6], out_arr[7]));
}

void launch_moe_reduce_topk_bf16(
    const __hip_bfloat16* y_exp_bf16, const int32_t* inv_idx,
    __hip_bfloat16* out, int T, int D, int K, hipStream_t stream,
    const __hip_bfloat16* sconv_w, __hip_bfloat16* sconv_state_pool,
    const int32_t* d_slot_ids, const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    if (T <= 0 || D <= 0) return;
    if (sconv_w && sconv_state_pool && d_slot_ids) {
        if ((D & 7) == 0) {
            int D8 = D >> 3;
            hipLaunchKernelGGL(moe_reduce_topk_sconv_batched_vec8_kernel, dim3((D8 + 255) / 256, T), dim3(256), 0, stream,
                               y_exp_bf16, inv_idx, sconv_w, sconv_state_pool, d_slot_ids, add_a, add_b, out, T, D, K);
            return;
        }
        hipLaunchKernelGGL(moe_reduce_topk_sconv_batched_kernel, dim3((D + 255) / 256, T), dim3(256), 0, stream,
                           y_exp_bf16, inv_idx, sconv_w, sconv_state_pool, d_slot_ids, add_a, add_b, out, T, D, K);
        return;
    }
    int D8 = D >> 3;
    hipLaunchKernelGGL(moe_reduce_topk_bf16_kernel, dim3((D8 + 255) / 256, T), dim3(256), 0, stream,
                       y_exp_bf16, inv_idx, out, T, D, K);
}

__global__ void moe_nvfp4_w13_smallm_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int j = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (j >= inter) return;

    int expert = tile_expert[tile];
    int m_off_base = tile_m_off[tile];
    int m_len_tot = tile_m_len[tile];
    float gscale = w13_amax[expert] / w13_denom[0];

    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    const uint2* wg2 = reinterpret_cast<const uint2*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_g) * half_D);
    const uint2* wu2 = reinterpret_cast<const uint2*>(w13_u8 + ((int64_t)expert * (2 * inter) + row_u) * half_D);
    const uint8_t* sg = w13_scale + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale + ((int64_t)expert * (2 * inter) + row_u) * scale_D;

    for (int m0 = 0; m0 < m_len_tot; m0 += 16) {
        int m_off = m_off_base + m0;
        int m_len = min(16, m_len_tot - m0);
        float acc_g[16];
        float acc_u[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc_g[m] = 0.0f;
            acc_u[m] = 0.0f;
        }

        for (int blk = lane; blk < scale_D; blk += warpSize) {
            float bsg = e4m3_to_f32(sg[blk]);
            float bsu = e4m3_to_f32(su[blk]);
            uint2 wgv = wg2[blk];
            uint2 wuv = wu2[blk];

            float2 gf0 = e2m1x2_from_u32<0>(wgv.x);
            float2 gf1 = e2m1x2_from_u32<1>(wgv.x);
            float2 gf2 = e2m1x2_from_u32<2>(wgv.x);
            float2 gf3 = e2m1x2_from_u32<3>(wgv.x);
            float2 gf4 = e2m1x2_from_u32<0>(wgv.y);
            float2 gf5 = e2m1x2_from_u32<1>(wgv.y);
            float2 gf6 = e2m1x2_from_u32<2>(wgv.y);
            float2 gf7 = e2m1x2_from_u32<3>(wgv.y);

            float2 uf0 = e2m1x2_from_u32<0>(wuv.x);
            float2 uf1 = e2m1x2_from_u32<1>(wuv.x);
            float2 uf2 = e2m1x2_from_u32<2>(wuv.x);
            float2 uf3 = e2m1x2_from_u32<3>(wuv.x);
            float2 uf4 = e2m1x2_from_u32<0>(wuv.y);
            float2 uf5 = e2m1x2_from_u32<1>(wuv.y);
            float2 uf6 = e2m1x2_from_u32<2>(wuv.y);
            float2 uf7 = e2m1x2_from_u32<3>(wuv.y);

            for (int m = 0; m < m_len; ++m) {
                const uint4* x8 = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D);
                uint4 xa = x8[blk * 2];
                uint4 xb = x8[blk * 2 + 1];
                float2 xf0 = bf16x2_u32_to_f32x2(xa.x);
                float2 xf1 = bf16x2_u32_to_f32x2(xa.y);
                float2 xf2 = bf16x2_u32_to_f32x2(xa.z);
                float2 xf3 = bf16x2_u32_to_f32x2(xa.w);
                float2 xf4 = bf16x2_u32_to_f32x2(xb.x);
                float2 xf5 = bf16x2_u32_to_f32x2(xb.y);
                float2 xf6 = bf16x2_u32_to_f32x2(xb.z);
                float2 xf7 = bf16x2_u32_to_f32x2(xb.w);

                float lg = fmaf(gf0.x, xf0.x, fmaf(gf0.y, xf0.y, fmaf(gf1.x, xf1.x, gf1.y * xf1.y)));
                lg = fmaf(gf2.x, xf2.x, fmaf(gf2.y, xf2.y, fmaf(gf3.x, xf3.x, fmaf(gf3.y, xf3.y, lg))));
                lg = fmaf(gf4.x, xf4.x, fmaf(gf4.y, xf4.y, fmaf(gf5.x, xf5.x, fmaf(gf5.y, xf5.y, lg))));
                lg = fmaf(gf6.x, xf6.x, fmaf(gf6.y, xf6.y, fmaf(gf7.x, xf7.x, fmaf(gf7.y, xf7.y, lg))));
                float lu = fmaf(uf0.x, xf0.x, fmaf(uf0.y, xf0.y, fmaf(uf1.x, xf1.x, uf1.y * xf1.y)));
                lu = fmaf(uf2.x, xf2.x, fmaf(uf2.y, xf2.y, fmaf(uf3.x, xf3.x, fmaf(uf3.y, xf3.y, lu))));
                lu = fmaf(uf4.x, xf4.x, fmaf(uf4.y, xf4.y, fmaf(uf5.x, xf5.x, fmaf(uf5.y, xf5.y, lu))));
                lu = fmaf(uf6.x, xf6.x, fmaf(uf6.y, xf6.y, fmaf(uf7.x, xf7.x, fmaf(uf7.y, xf7.y, lu))));

                acc_g[m] = fmaf(lg, bsg, acc_g[m]);
                acc_u[m] = fmaf(lu, bsu, acc_u[m]);
            }
        }

        for (int m = 0; m < m_len; ++m) {
            float g = warp_reduce_sum(acc_g[m]) * gscale;
            float u = warp_reduce_sum(acc_u[m]) * gscale;
            if (lane == 0) {
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + m) * inter + j] = __float2bfloat16((gc * sig * uc) * gammas[m_off + m]);
            }
        }
    }
}

__global__ void moe_nvfp4_w2_smallm_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    float* __restrict__ out_fp32,
    int D, int inter)
{
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int d = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (d >= D) return;

    int expert = tile_expert[tile];
    int m_off_base = tile_m_off[tile];
    int m_len_tot = tile_m_len[tile];
    float gscale = w2_amax[expert] / w2_denom[0];

    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    const uint2* w2r = reinterpret_cast<const uint2*>(w2_u8 + ((int64_t)expert * D + d) * half_I);
    const uint8_t* s2r = w2_scale + ((int64_t)expert * D + d) * scale_I;

    for (int m0 = 0; m0 < m_len_tot; m0 += 16) {
        int m_off = m_off_base + m0;
        int m_len = min(16, m_len_tot - m0);
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

        for (int blk = lane; blk < scale_I; blk += warpSize) {
            float bs = e4m3_to_f32(s2r[blk]);
            uint2 wv = w2r[blk];
            float2 w0 = e2m1x2_from_u32<0>(wv.x);
            float2 w1 = e2m1x2_from_u32<1>(wv.x);
            float2 w2 = e2m1x2_from_u32<2>(wv.x);
            float2 w3 = e2m1x2_from_u32<3>(wv.x);
            float2 w4 = e2m1x2_from_u32<0>(wv.y);
            float2 w5 = e2m1x2_from_u32<1>(wv.y);
            float2 w6 = e2m1x2_from_u32<2>(wv.y);
            float2 w7 = e2m1x2_from_u32<3>(wv.y);

            for (int m = 0; m < m_len; ++m) {
                const uint4* a8 = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter);
                uint4 aa = a8[blk * 2];
                uint4 ab = a8[blk * 2 + 1];
                float2 af0 = bf16x2_u32_to_f32x2(aa.x);
                float2 af1 = bf16x2_u32_to_f32x2(aa.y);
                float2 af2 = bf16x2_u32_to_f32x2(aa.z);
                float2 af3 = bf16x2_u32_to_f32x2(aa.w);
                float2 af4 = bf16x2_u32_to_f32x2(ab.x);
                float2 af5 = bf16x2_u32_to_f32x2(ab.y);
                float2 af6 = bf16x2_u32_to_f32x2(ab.z);
                float2 af7 = bf16x2_u32_to_f32x2(ab.w);

                float loc = fmaf(w0.x, af0.x, fmaf(w0.y, af0.y, fmaf(w1.x, af1.x, w1.y * af1.y)));
                loc = fmaf(w2.x, af2.x, fmaf(w2.y, af2.y, fmaf(w3.x, af3.x, fmaf(w3.y, af3.y, loc))));
                loc = fmaf(w4.x, af4.x, fmaf(w4.y, af4.y, fmaf(w5.x, af5.x, fmaf(w5.y, af5.y, loc))));
                loc = fmaf(w6.x, af6.x, fmaf(w6.y, af6.y, fmaf(w7.x, af7.x, fmaf(w7.y, af7.y, loc))));
                acc[m] = fmaf(loc, bs, acc[m]);
            }
        }

        for (int m = 0; m < m_len; ++m) {
            float val = warp_reduce_sum(acc[m]) * gscale;
            if (lane == 0) {
                int tok = tok_idx[m_off + m];
                atomicAdd(&out_fp32[(int64_t)tok * D + d], val);
            }
        }
    }
}

__global__ void moe_mxfp8_w13_smallm_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int j = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (j >= inter) return;

    int expert = tile_expert[tile];
    int m_off_base = tile_m_off[tile];
    int m_len_tot = tile_m_len[tile];

    int row_g = 2 * j;
    int row_u = 2 * j + 1;
    int64_t scale_D = D >> 5;
    const uint8_t* wg = w13_e4m3 + ((int64_t)expert * (2 * inter) + row_g) * D;
    const uint8_t* wu = w13_e4m3 + ((int64_t)expert * (2 * inter) + row_u) * D;
    const uint8_t* sg = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_g) * scale_D;
    const uint8_t* su = w13_scale_ue8m0 + ((int64_t)expert * (2 * inter) + row_u) * scale_D;

    int q_per_row = D >> 3;
    for (int m0 = 0; m0 < m_len_tot; m0 += 16) {
        int m_off = m_off_base + m0;
        int m_len = min(16, m_len_tot - m0);
        float acc_g[16];
        float acc_u[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc_g[m] = 0.0f;
            acc_u[m] = 0.0f;
        }

        for (int q = lane; q < q_per_row; q += warpSize) {
            int blk = q >> 2;
            float bsg = ue8m0_to_f32(sg[blk]);
            float bsu = ue8m0_to_f32(su[blk]);
            uint2 wgv = reinterpret_cast<const uint2*>(wg)[q];
            uint2 wuv = reinterpret_cast<const uint2*>(wu)[q];
            float g0 = e4m3_to_f32(wgv.x & 0xFFu) * bsg;
            float g1 = e4m3_to_f32((wgv.x >> 8) & 0xFFu) * bsg;
            float g2 = e4m3_to_f32((wgv.x >> 16) & 0xFFu) * bsg;
            float g3 = e4m3_to_f32((wgv.x >> 24) & 0xFFu) * bsg;
            float g4 = e4m3_to_f32(wgv.y & 0xFFu) * bsg;
            float g5 = e4m3_to_f32((wgv.y >> 8) & 0xFFu) * bsg;
            float g6 = e4m3_to_f32((wgv.y >> 16) & 0xFFu) * bsg;
            float g7 = e4m3_to_f32((wgv.y >> 24) & 0xFFu) * bsg;

            float u0 = e4m3_to_f32(wuv.x & 0xFFu) * bsu;
            float u1 = e4m3_to_f32((wuv.x >> 8) & 0xFFu) * bsu;
            float u2 = e4m3_to_f32((wuv.x >> 16) & 0xFFu) * bsu;
            float u3 = e4m3_to_f32((wuv.x >> 24) & 0xFFu) * bsu;
            float u4 = e4m3_to_f32(wuv.y & 0xFFu) * bsu;
            float u5 = e4m3_to_f32((wuv.y >> 8) & 0xFFu) * bsu;
            float u6 = e4m3_to_f32((wuv.y >> 16) & 0xFFu) * bsu;
            float u7 = e4m3_to_f32((wuv.y >> 24) & 0xFFu) * bsu;

            for (int m = 0; m < m_len; ++m) {
                uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D)[q];
                float2 x0 = bf16x2_u32_to_f32x2(xv.x);
                float2 x1 = bf16x2_u32_to_f32x2(xv.y);
                float2 x2 = bf16x2_u32_to_f32x2(xv.z);
                float2 x3 = bf16x2_u32_to_f32x2(xv.w);
                acc_g[m] = fmaf(g0, x0.x, fmaf(g1, x0.y, fmaf(g2, x1.x, fmaf(g3, x1.y, acc_g[m]))));
                acc_g[m] = fmaf(g4, x2.x, fmaf(g5, x2.y, fmaf(g6, x3.x, fmaf(g7, x3.y, acc_g[m]))));
                acc_u[m] = fmaf(u0, x0.x, fmaf(u1, x0.y, fmaf(u2, x1.x, fmaf(u3, x1.y, acc_u[m]))));
                acc_u[m] = fmaf(u4, x2.x, fmaf(u5, x2.y, fmaf(u6, x3.x, fmaf(u7, x3.y, acc_u[m]))));
            }
        }

        for (int m = 0; m < m_len; ++m) {
            float g = warp_reduce_sum(acc_g[m]);
            float u = warp_reduce_sum(acc_u[m]);
            if (lane == 0) {
                float sig = 1.0f / (1.0f + expf(-g));
                float gc = tanhf(g / gate_cap) * gate_cap;
                float uc = tanhf(u / up_cap) * up_cap;
                act_bf16[(int64_t)(m_off + m) * inter + j] = __float2bfloat16((gc * sig * uc) * gammas[m_off + m]);
            }
        }
    }
}

__global__ void moe_mxfp8_w2_smallm_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    float* __restrict__ out_fp32,
    int D, int inter)
{
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int wid = threadIdx.x / warpSize;
    int lane = threadIdx.x & (warpSize - 1);
    int d = blockIdx.x * (blockDim.x / warpSize) + wid;
    if (d >= D) return;

    int expert = tile_expert[tile];
    int m_off_base = tile_m_off[tile];
    int m_len_tot = tile_m_len[tile];
    int64_t scale_I = inter >> 5;
    const uint8_t* w2r = w2_e4m3 + ((int64_t)expert * D + d) * inter;
    const uint8_t* s2r = w2_scale_ue8m0 + ((int64_t)expert * D + d) * scale_I;

    int q_per_row = inter >> 3;
    for (int m0 = 0; m0 < m_len_tot; m0 += 16) {
        int m_off = m_off_base + m0;
        int m_len = min(16, m_len_tot - m0);
        float acc[16];
        #pragma unroll
        for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

        for (int q = lane; q < q_per_row; q += warpSize) {
            int blk = q >> 2;
            float bs = ue8m0_to_f32(s2r[blk]);
            uint2 wv = reinterpret_cast<const uint2*>(w2r)[q];
            float w0 = e4m3_to_f32(wv.x & 0xFFu) * bs;
            float w1 = e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs;
            float w2 = e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs;
            float w3 = e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs;
            float w4 = e4m3_to_f32(wv.y & 0xFFu) * bs;
            float w5 = e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs;
            float w6 = e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs;
            float w7 = e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs;

            for (int m = 0; m < m_len; ++m) {
                uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter)[q];
                float2 a0 = bf16x2_u32_to_f32x2(av.x);
                float2 a1 = bf16x2_u32_to_f32x2(av.y);
                float2 a2 = bf16x2_u32_to_f32x2(av.z);
                float2 a3 = bf16x2_u32_to_f32x2(av.w);
                acc[m] = fmaf(w0, a0.x, fmaf(w1, a0.y, fmaf(w2, a1.x, fmaf(w3, a1.y, acc[m]))));
                acc[m] = fmaf(w4, a2.x, fmaf(w5, a2.y, fmaf(w6, a3.x, fmaf(w7, a3.y, acc[m]))));
            }
        }

        for (int m = 0; m < m_len; ++m) {
            float val = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                int tok = tok_idx[m_off + m];
                atomicAdd(&out_fp32[(int64_t)tok * D + d], val);
            }
        }
    }
}

__global__ void moe_nvfp4_w13_mfma16_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_u8,
    const uint8_t* __restrict__ w13_scale,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 64;
    int64_t half_D = D >> 1;
    int64_t scale_D = D >> 4;
    const uint8_t* w_exp = w13_u8 + (int64_t)expert * (2 * inter) * half_D;
    const uint8_t* s_exp = w13_scale + (int64_t)expert * (2 * inter) * scale_D;

    alignas(16) __shared__ short s_X[16][72];
    alignas(16) __shared__ short s_W[64][72];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);

    for (int blk0 = 0; blk0 < scale_D; blk0 += 4) {
        int n_blks = min(4, (int)scale_D - blk0);
        int k_vec8 = n_blks * 2;
        for (int idx = tid; idx < m_len * k_vec8; idx += 256) {
            int m = idx / k_vec8;
            int c8 = idx - m * k_vec8;
            uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D + blk0 * 16)[c8];
            *reinterpret_cast<uint4*>(&s_X[m][c8 * 8]) = xv;
        }

        if (ld_wvalid && ld_q < n_blks) {
            int blk = blk0 + ld_q;
            float bs = e4m3_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk]);
            uint2 w8b = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_wrow * half_D + blk * 8);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 0]) = nvfp4_8_to_bf16x8_u4(w8b.x, bs);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 8]) = nvfp4_8_to_bf16x8_u4(w8b.y, bs);
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int wr_s = wid * 16 + row_local;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks * 2 < n_blks) {
                int c0 = ks * 32 + k_grp * 8;
                bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wr_s][c0]);
                bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row_local < m_len) {
                    x_reg = *reinterpret_cast<const bf16x8_t*>(&s_X[row_local][c0]);
                }
                acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, x_reg, acc, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (row_local < m_len) {
        float gscale = w13_amax[expert] / w13_denom[0];
        float gamma = gammas[m_off + row_local];
        int j0 = ((w_row_base + wid * 16) >> 1) + k_grp * 2;
        if (j0 < inter) {
            float g = acc[0] * gscale;
            float u = acc[1] * gscale;
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            act_bf16[(int64_t)(m_off + row_local) * inter + j0] = __float2bfloat16((gc * sig * uc) * gamma);
        }
        if (j0 + 1 < inter) {
            float g = acc[2] * gscale;
            float u = acc[3] * gscale;
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            act_bf16[(int64_t)(m_off + row_local) * inter + j0 + 1] = __float2bfloat16((gc * sig * uc) * gamma);
        }
    }
#endif
}

__global__ void moe_nvfp4_w2_mfma16_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_u8,
    const uint8_t* __restrict__ w2_scale,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    float* __restrict__ out_fp32,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 64;
    int64_t half_I = inter >> 1;
    int64_t scale_I = inter >> 4;
    const uint8_t* w_exp = w2_u8 + (int64_t)expert * D * half_I;
    const uint8_t* s_exp = w2_scale + (int64_t)expert * D * scale_I;

    alignas(16) __shared__ short s_A[16][72];
    alignas(16) __shared__ short s_W[64][72];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);

    for (int blk0 = 0; blk0 < scale_I; blk0 += 4) {
        int n_blks = min(4, (int)scale_I - blk0);
        int k_vec8 = n_blks * 2;
        for (int idx = tid; idx < m_len * k_vec8; idx += 256) {
            int m = idx / k_vec8;
            int c8 = idx - m * k_vec8;
            uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter + blk0 * 16)[c8];
            *reinterpret_cast<uint4*>(&s_A[m][c8 * 8]) = av;
        }

        if (ld_dvalid && ld_q < n_blks) {
            int blk = blk0 + ld_q;
            float bs = e4m3_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk]);
            uint2 w8b = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_drow * half_I + blk * 8);
            float2 f0 = e2m1x2_from_u32<0>(w8b.x);
            float2 f1 = e2m1x2_from_u32<1>(w8b.x);
            float2 f2 = e2m1x2_from_u32<2>(w8b.x);
            float2 f3 = e2m1x2_from_u32<3>(w8b.x);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 0]) = make_uint4(
                f32x2_to_bf16x2_u32(f0.x * bs, f0.y * bs),
                f32x2_to_bf16x2_u32(f1.x * bs, f1.y * bs),
                f32x2_to_bf16x2_u32(f2.x * bs, f2.y * bs),
                f32x2_to_bf16x2_u32(f3.x * bs, f3.y * bs));
            float2 f4 = e2m1x2_from_u32<0>(w8b.y);
            float2 f5 = e2m1x2_from_u32<1>(w8b.y);
            float2 f6 = e2m1x2_from_u32<2>(w8b.y);
            float2 f7 = e2m1x2_from_u32<3>(w8b.y);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 8]) = make_uint4(
                f32x2_to_bf16x2_u32(f4.x * bs, f4.y * bs),
                f32x2_to_bf16x2_u32(f5.x * bs, f5.y * bs),
                f32x2_to_bf16x2_u32(f6.x * bs, f6.y * bs),
                f32x2_to_bf16x2_u32(f7.x * bs, f7.y * bs));
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 0]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 16 + 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int wr_s = wid * 16 + row_local;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if (ks * 2 < n_blks) {
                int c0 = ks * 32 + k_grp * 8;
                bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wr_s][c0]);
                bf16x8_t a_reg = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row_local < m_len) {
                    a_reg = *reinterpret_cast<const bf16x8_t*>(&s_A[row_local][c0]);
                }
                acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, a_reg, acc, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    if (row_local < m_len) {
        float gscale = w2_amax[expert] / w2_denom[0];
        int d_base = d_base_blk + wid * 16 + k_grp * 4;
        int tok = tok_idx[m_off + row_local];
        float* dst = out_fp32 + (int64_t)tok * D + d_base;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (d_base + i < D) atomicAdd(dst + i, acc[i] * gscale);
        }
    }
#endif
}

void launch_moe_nvfp4_grouped_smallm(
    const __hip_bfloat16* x_gathered, const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_u8, const uint8_t* w13_scale_e4m3, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_u8, const uint8_t* w2_scale_e4m3, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, float* out_fp32, int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    if (has_gfx950()) {
        hipLaunchKernelGGL(moe_nvfp4_w13_mfma16_gfx950_kernel, dim3((2 * inter + 63) / 64, max_tiles), dim3(256), 0, stream,
                           x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
        hipLaunchKernelGGL(moe_nvfp4_w2_mfma16_gfx950_kernel, dim3((D + 63) / 64, max_tiles), dim3(256), 0, stream,
                           act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_u8, w2_scale_e4m3, w2_amax, w2_denom, out_fp32, D, inter);
        return;
    }
    int nwarps = has_wave64() ? 4 : 8;
    hipLaunchKernelGGL(moe_nvfp4_w13_smallm_kernel, dim3((inter + nwarps - 1) / nwarps, max_tiles), dim3(256), 0, stream,
                       x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_u8, w13_scale_e4m3, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_nvfp4_w2_smallm_kernel, dim3((D + nwarps - 1) / nwarps, max_tiles), dim3(256), 0, stream,
                       act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_u8, w2_scale_e4m3, w2_amax, w2_denom, out_fp32, D, inter);
}

__global__ void moe_mxfp8_w13_mfma16_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x_gathered,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_e4m3,
    const uint8_t* __restrict__ w13_scale_ue8m0,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int w_row_base = blockIdx.x * 64;
    int64_t scale_D = D >> 5;
    const uint8_t* w_exp = w13_e4m3 + (int64_t)expert * (2 * inter) * D;
    const uint8_t* s_exp = w13_scale_ue8m0 + (int64_t)expert * (2 * inter) * scale_D;

    alignas(16) __shared__ short s_X[16][40];
    alignas(16) __shared__ short s_W[64][40];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_wrow = w_row_base + ld_r;
    bool ld_wvalid = (ld_wrow < 2 * inter);

    for (int blk = 0; blk < scale_D; ++blk) {
        if (tid < m_len * 4) {
            int m = tid >> 2;
            int c8 = tid & 3;
            uint4 xv = reinterpret_cast<const uint4*>(x_gathered + (int64_t)(m_off + m) * D + blk * 32)[c8];
            *reinterpret_cast<uint4*>(&s_X[m][c8 * 8]) = xv;
        }
        if (ld_wvalid) {
            float bs = ue8m0_to_f32(s_exp[(int64_t)ld_wrow * scale_D + blk]);
            uint2 wv = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_wrow * D + blk * 32 + ld_q * 8);
            uint4 bf8 = make_uint4(
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = bf8;
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 8;
        bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wid * 16 + row_local][c0]);
        bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (row_local < m_len) {
            x_reg = *reinterpret_cast<const bf16x8_t*>(&s_X[row_local][c0]);
        }
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, x_reg, acc, 0, 0, 0);
        __syncthreads();
    }

    if (row_local < m_len) {
        float gamma = gammas[m_off + row_local];
        int j0 = ((w_row_base + wid * 16) >> 1) + k_grp * 2;
        if (j0 < inter) {
            float g = acc[0];
            float u = acc[1];
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            act_bf16[(int64_t)(m_off + row_local) * inter + j0] = __float2bfloat16((gc * sig * uc) * gamma);
        }
        if (j0 + 1 < inter) {
            float g = acc[2];
            float u = acc[3];
            float sig = 1.0f / (1.0f + expf(-g));
            float gc = tanhf(g / gate_cap) * gate_cap;
            float uc = tanhf(u / up_cap) * up_cap;
            act_bf16[(int64_t)(m_off + row_local) * inter + j0 + 1] = __float2bfloat16((gc * sig * uc) * gamma);
        }
    }
#endif
}

__global__ void moe_mxfp8_w2_mfma16_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tok_idx,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_e4m3,
    const uint8_t* __restrict__ w2_scale_ue8m0,
    float* __restrict__ out_fp32,
    int D, int inter)
{
#if defined(__gfx950__)
    int tile = blockIdx.y;
    if (tile >= *d_num_tiles) return;
    int expert = tile_expert[tile];
    int m_off = tile_m_off[tile];
    int m_len = tile_m_len[tile];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int row_local = lane & 15;
    int k_grp = lane >> 4;

    int d_base_blk = blockIdx.x * 64;
    int64_t scale_I = inter >> 5;
    const uint8_t* w_exp = w2_e4m3 + (int64_t)expert * D * inter;
    const uint8_t* s_exp = w2_scale_ue8m0 + (int64_t)expert * D * scale_I;

    alignas(16) __shared__ short s_A[16][40];
    alignas(16) __shared__ short s_W[64][40];

    f32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
    int ld_r = tid >> 2;
    int ld_q = tid & 3;
    int ld_drow = d_base_blk + ld_r;
    bool ld_dvalid = (ld_drow < D);

    for (int blk = 0; blk < scale_I; ++blk) {
        if (tid < m_len * 4) {
            int m = tid >> 2;
            int c8 = tid & 3;
            uint4 av = reinterpret_cast<const uint4*>(act_bf16 + (int64_t)(m_off + m) * inter + blk * 32)[c8];
            *reinterpret_cast<uint4*>(&s_A[m][c8 * 8]) = av;
        }
        if (ld_dvalid) {
            float bs = ue8m0_to_f32(s_exp[(int64_t)ld_drow * scale_I + blk]);
            uint2 wv = *reinterpret_cast<const uint2*>(w_exp + (int64_t)ld_drow * inter + blk * 32 + ld_q * 8);
            uint4 bf8 = make_uint4(
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
                f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = bf8;
        } else {
            *reinterpret_cast<uint4*>(&s_W[ld_r][ld_q * 8]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        int c0 = k_grp * 8;
        bf16x8_t w_reg = *reinterpret_cast<const bf16x8_t*>(&s_W[wid * 16 + row_local][c0]);
        bf16x8_t a_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (row_local < m_len) {
            a_reg = *reinterpret_cast<const bf16x8_t*>(&s_A[row_local][c0]);
        }
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(w_reg, a_reg, acc, 0, 0, 0);
        __syncthreads();
    }

    if (row_local < m_len) {
        int d_base = d_base_blk + wid * 16 + k_grp * 4;
        int tok = tok_idx[m_off + row_local];
        float* dst = out_fp32 + (int64_t)tok * D + d_base;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (d_base + i < D) atomicAdd(dst + i, acc[i]);
        }
    }
#endif
}

void launch_moe_mxfp8_grouped_smallm(
    const __hip_bfloat16* x_gathered, const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_e4m3, const uint8_t* w13_scale_ue8m0,
    const uint8_t* w2_e4m3, const uint8_t* w2_scale_ue8m0,
    __hip_bfloat16* act_bf16, float* out_fp32, int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    if (has_gfx950()) {
        hipLaunchKernelGGL(moe_mxfp8_w13_mfma16_gfx950_kernel, dim3((2 * inter + 63) / 64, max_tiles), dim3(256), 0, stream,
                           x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w13_e4m3, w13_scale_ue8m0, act_bf16, D, inter, gate_cap, up_cap);
        hipLaunchKernelGGL(moe_mxfp8_w2_mfma16_gfx950_kernel, dim3((D + 63) / 64, max_tiles), dim3(256), 0, stream,
                           act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                           w2_e4m3, w2_scale_ue8m0, out_fp32, D, inter);
        return;
    }
    int nwarps = has_wave64() ? 4 : 8;
    hipLaunchKernelGGL(moe_mxfp8_w13_smallm_kernel, dim3((inter + nwarps - 1) / nwarps, max_tiles), dim3(256), 0, stream,
                       x_gathered, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_e4m3, w13_scale_ue8m0, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(moe_mxfp8_w2_smallm_kernel, dim3((D + nwarps - 1) / nwarps, max_tiles), dim3(256), 0, stream,
                       act_bf16, tok_idx, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_e4m3, w2_scale_ue8m0, out_fp32, D, inter);
}

void launch_dequant_nvfp4_matrix(
    const uint8_t* w_u8, const uint8_t* scale_e4m3,
    const float* amax_ptr, const float* denom_ptr, int expert,
    __hip_bfloat16* out_bf16, int N, int K, hipStream_t stream)
{
    if ((K & 15) == 0) {
        int64_t total_blks = (int64_t)N * (K >> 4);
        hipLaunchKernelGGL(dequant_nvfp4_matrix_vec16_kernel, dim3((unsigned)((total_blks + 255) / 256)), dim3(256), 0, stream,
                           w_u8, scale_e4m3, amax_ptr, denom_ptr, expert, out_bf16, N, K);
        return;
    }
    int64_t total_pairs = (int64_t)N * (K >> 1);
    hipLaunchKernelGGL(dequant_nvfp4_matrix_kernel, dim3((unsigned)((total_pairs + 255) / 256)), dim3(256), 0, stream,
                       w_u8, scale_e4m3, amax_ptr, denom_ptr, expert, out_bf16, N, K);
}

__global__ void dequant_mxfp8_matrix_kernel(
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ scale_ue8m0,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t scale_K = K >> 5;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int row = (int)(idx / K);
    int col = (int)(idx - (int64_t)row * K);
    int blk = col >> 5;
    float bs = ue8m0_to_f32(scale_ue8m0[((int64_t)expert * N + row) * scale_K + blk]);
    float v = e4m3_to_f32(w_e4m3[((int64_t)expert * N + row) * K + col]);
    out_bf16[idx] = __float2bfloat16(v * bs);
}

__global__ void dequant_mxfp8_matrix_vec8_kernel(
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ scale_ue8m0,
    int expert, __hip_bfloat16* __restrict__ out_bf16, int N, int K)
{
    int64_t k8 = K >> 3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * k8;
    if (idx >= total) return;
    int64_t blk = idx >> 2;
    float bs = ue8m0_to_f32(scale_ue8m0[(int64_t)expert * (total >> 2) + blk]);
    uint2 wv = reinterpret_cast<const uint2*>(w_e4m3 + (int64_t)expert * N * K)[idx];
    reinterpret_cast<uint4*>(out_bf16)[idx] = make_uint4(
        f32x2_to_bf16x2_u32(e4m3_to_f32(wv.x & 0xFFu) * bs, e4m3_to_f32((wv.x >> 8) & 0xFFu) * bs),
        f32x2_to_bf16x2_u32(e4m3_to_f32((wv.x >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.x >> 24) & 0xFFu) * bs),
        f32x2_to_bf16x2_u32(e4m3_to_f32(wv.y & 0xFFu) * bs, e4m3_to_f32((wv.y >> 8) & 0xFFu) * bs),
        f32x2_to_bf16x2_u32(e4m3_to_f32((wv.y >> 16) & 0xFFu) * bs, e4m3_to_f32((wv.y >> 24) & 0xFFu) * bs));
}

void launch_dequant_mxfp8_matrix(
    const uint8_t* w_e4m3, const uint8_t* scale_ue8m0, int expert,
    __hip_bfloat16* out_bf16, int N, int K, hipStream_t stream)
{
    if ((K & 31) == 0) {
        int64_t total = (int64_t)N * (K >> 3);
        hipLaunchKernelGGL(dequant_mxfp8_matrix_vec8_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, stream,
                           w_e4m3, scale_ue8m0, expert, out_bf16, N, K);
        return;
    }
    int64_t total = (int64_t)N * K;
    hipLaunchKernelGGL(dequant_mxfp8_matrix_kernel, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, stream,
                       w_e4m3, scale_ue8m0, expert, out_bf16, N, K);
}

__global__ void gather_bf16_kernel(
    const __hip_bfloat16* __restrict__ src, const int32_t* __restrict__ idx,
    __hip_bfloat16* __restrict__ dst, int M, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || d >= D) return;
    dst[(int64_t)m * D + d] = src[(int64_t)idx[m] * D + d];
}

__global__ void gather_bf16_vec8_kernel(
    const __hip_bfloat16* __restrict__ src, const int32_t* __restrict__ idx,
    __hip_bfloat16* __restrict__ dst, int M, int D8)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || i >= D8) return;
    reinterpret_cast<uint4*>(dst)[(int64_t)m * D8 + i] =
        reinterpret_cast<const uint4*>(src)[(int64_t)idx[m] * D8 + i];
}

void launch_gather_bf16(
    const __hip_bfloat16* src, const int32_t* idx, __hip_bfloat16* dst,
    int M, int D, hipStream_t stream)
{
    if ((D & 7) == 0) {
        int D8 = D >> 3;
        hipLaunchKernelGGL(gather_bf16_vec8_kernel, dim3((D8 + 255) / 256, M), dim3(256), 0, stream, src, idx, dst, M, D8);
        return;
    }
    hipLaunchKernelGGL(gather_bf16_kernel, dim3((D + 255) / 256, M), dim3(256), 0, stream, src, idx, dst, M, D);
}

__global__ void swiglu_softcap_bf16_kernel(
    const __hip_bfloat16* __restrict__ gate_up, const float* __restrict__ gammas,
    __hip_bfloat16* __restrict__ act_out, int M, int inter, float gate_cap, float up_cap)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || j >= inter) return;
    float g = __bfloat162float(gate_up[(int64_t)m * (2 * inter) + 2 * j]);
    float u = __bfloat162float(gate_up[(int64_t)m * (2 * inter) + 2 * j + 1]);
    float sig = 1.0f / (1.0f + expf(-g));
    float gc = tanhf(g / gate_cap) * gate_cap;
    float uc = tanhf(u / up_cap) * up_cap;
    act_out[(int64_t)m * inter + j] = __float2bfloat16((gc * sig * uc) * gammas[m]);
}

void launch_swiglu_softcap_bf16(
    const __hip_bfloat16* gate_up, const float* gammas, __hip_bfloat16* act_out,
    int M, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    hipLaunchKernelGGL(swiglu_softcap_bf16_kernel, dim3((inter + 255) / 256, M), dim3(256), 0, stream,
                       gate_up, gammas, act_out, M, inter, gate_cap, up_cap);
}

__global__ void scatter_add_bf16_to_fp32_kernel(
    const __hip_bfloat16* __restrict__ src, const int32_t* __restrict__ idx,
    float* __restrict__ dst_fp32, int M, int D)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || d >= D) return;
    atomicAdd(dst_fp32 + (int64_t)idx[m] * D + d, __bfloat162float(src[(int64_t)m * D + d]));
}

void launch_scatter_add_bf16_to_fp32(
    const __hip_bfloat16* src, const int32_t* idx, float* dst_fp32,
    int M, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(scatter_add_bf16_to_fp32_kernel, dim3((D + 255) / 256, M), dim3(256), 0, stream,
                       src, idx, dst_fp32, M, D);
}

__global__ void fp32_to_bf16_kernel(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(src[i]);
}

__global__ void fp32_to_bf16_vec4_kernel(const float* __restrict__ src, __hip_bfloat16* __restrict__ dst, int N4) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N4) {
        float4 v = reinterpret_cast<const float4*>(src)[i];
        reinterpret_cast<uint2*>(dst)[i] = make_uint2(
            f32x2_to_bf16x2_u32(v.x, v.y),
            f32x2_to_bf16x2_u32(v.z, v.w));
    }
}

void launch_fp32_to_bf16(const float* src, __hip_bfloat16* dst, int N, hipStream_t stream) {
    if ((N & 3) == 0) {
        int N4 = N >> 2;
        hipLaunchKernelGGL(fp32_to_bf16_vec4_kernel, dim3((N4 + 255) / 256), dim3(256), 0, stream, src, dst, N4);
        return;
    }
    hipLaunchKernelGGL(fp32_to_bf16_kernel, dim3((N + 255) / 256), dim3(256), 0, stream, src, dst, N);
}

__global__ void softcap_inplace_kernel(float* __restrict__ logits, int total, float softcap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        logits[i] = tanhf(logits[i] / softcap) * softcap;
    }
}

void launch_softcap_inplace(float* logits, int M, int vocab_size, float softcap, hipStream_t stream) {
    if (softcap <= 0.0f) return;
    int total = M * vocab_size;
    hipLaunchKernelGGL(softcap_inplace_kernel, dim3((total + 255) / 256), dim3(256), 0, stream, logits, total, softcap);
}

__global__ void batched_argmax_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ out_tokens, int M, int vocab_size)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (int64_t)m * vocab_size;
    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = blockDim.x / warpSize;

    float best_v = -3.402823466e38f;
    int32_t best_i = 0;

    uintptr_t row_addr = reinterpret_cast<uintptr_t>(row);
    if ((row_addr & 15u) == 0u) {
        int v4 = vocab_size >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = threadIdx.x; i < v4; i += blockDim.x) {
            float4 v = row4[i];
            int base = i << 2;
            if (v.x > best_v) { best_v = v.x; best_i = base; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
            if (v.z > best_v) { best_v = v.z; best_i = base + 2; }
            if (v.w > best_v) { best_v = v.w; best_i = base + 3; }
        }
        for (int i = (v4 << 2) + threadIdx.x; i < vocab_size; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else if ((row_addr & 7u) == 0u) {
        int v2 = vocab_size >> 1;
        const float2* row2 = reinterpret_cast<const float2*>(row);
        for (int i = threadIdx.x; i < v2; i += blockDim.x) {
            float2 v = row2[i];
            int base = i << 1;
            if (v.x > best_v) { best_v = v.x; best_i = base; }
            if (v.y > best_v) { best_v = v.y; best_i = base + 1; }
        }
        for (int i = (v2 << 1) + threadIdx.x; i < vocab_size; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
            float v = row[i];
            if (v > best_v) { best_v = v; best_i = i; }
        }
    }

    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        float ov = __shfl_down(best_v, off);
        int32_t oi = __shfl_down(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float s_val[32];
    __shared__ int32_t s_idx[32];
    if (lane == 0) {
        s_val[wid] = best_v;
        s_idx[wid] = best_i;
    }
    __syncthreads();

    if (wid == 0) {
        best_v = (lane < nwarps) ? s_val[lane] : -3.402823466e38f;
        best_i = (lane < nwarps) ? s_idx[lane] : 0;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off);
            int32_t oi = __shfl_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) out_tokens[m] = best_i;
    }
}

void launch_softcap_argmax(float* logits, int32_t* out_token, int vocab_size, float, hipStream_t stream) {
    hipLaunchKernelGGL(batched_argmax_kernel, dim3(1), dim3(1024), 0, stream, logits, out_token, 1, vocab_size);
}

void launch_batched_argmax(const float* logits, int32_t* out_tokens, int M, int vocab_size, hipStream_t stream) {
    hipLaunchKernelGGL(batched_argmax_kernel, dim3(M), dim3(1024), 0, stream, logits, out_tokens, M, vocab_size);
}

__device__ __forceinline__ float lookup_dry_penalty(
    int32_t global_tok,
    const SparseDryEntry* __restrict__ entries,
    int32_t begin, int32_t end)
{
    int32_t lo = begin, hi = end;
    while (lo < hi) {
        int32_t mid = lo + ((hi - lo) >> 1);
        int32_t t = entries[mid].token_id;
        if (t == global_tok) return entries[mid].penalty;
        if (t < global_tok) lo = mid + 1;
        else hi = mid;
    }
    return 0.0f;
}

__global__ void sampled_verify_extract_kernel(
    const float* __restrict__ logits,
    SampledRowSummary* __restrict__ out_summaries,
    SampledCand* __restrict__ out_cands,
    int M, int row_base, int vocab_local, int vocab_offset, int vocab_full,
    float softcap, SampledVerifyExtractArgs args,
    const SparseDryEntry* __restrict__ dry_entries,
    const int32_t* __restrict__ dry_offsets)
{
    int m = blockIdx.x;
    int gm = row_base + m;
    if (m >= M || gm >= kSampledVerifyMaxRows) return;
    SampledCand* row_cands = out_cands + (int64_t)gm * kSampledVerifyMaxCand;
    if (vocab_local <= 0) {
        if (threadIdx.x == 0) {
            out_summaries[gm] = {-1e38f, 0.0f, 0.0f, 0};
        }
        return;
    }

    __shared__ int32_t sm_dry_tok[kMaxGpuDryPerRow];
    __shared__ float sm_dry_pen[kMaxGpuDryPerRow];
    __shared__ int sm_dry_n;
    __shared__ int sm_dry_min;
    __shared__ int sm_dry_max;
    __shared__ int sm_row_has_dry;
    if (threadIdx.x == 0) {
        int n_local = 0;
        int dmin = vocab_local;
        int dmax = -1;
        int row_has_dry = 0;
        if (dry_entries != nullptr && dry_offsets != nullptr) {
            int d_beg = dry_offsets[gm];
            int d_end = dry_offsets[gm + 1];
            if (d_end > d_beg) row_has_dry = 1;
            for (int k = d_beg; k < d_end && n_local < kMaxGpuDryPerRow; ++k) {
                int loc = dry_entries[k].token_id - vocab_offset;
                if (loc >= 0 && loc < vocab_local) {
                    sm_dry_tok[n_local] = loc;
                    sm_dry_pen[n_local] = dry_entries[k].penalty;
                    if (loc < dmin) dmin = loc;
                    if (loc > dmax) dmax = loc;
                    ++n_local;
                }
            }
        }
        sm_dry_n = n_local;
        sm_dry_min = dmin;
        sm_dry_max = dmax;
        sm_row_has_dry = row_has_dry;
    }
    __syncthreads();

    const int n_dry = sm_dry_n;
    const int dry_min = sm_dry_min;
    const int dry_max = sm_dry_max;
    const bool row_has_dry = (sm_row_has_dry != 0);
    const float* row = logits + (int64_t)m * vocab_local;
    const float inv_temp = args.inv_temps[gm];
    const float top_p = args.top_ps[gm];
    const int32_t top_k = args.top_ks[gm];
    const int32_t bias_tok = args.bias_toks[gm];
    const float bias_val = args.bias_vals[gm];
    const int local_bias_idx =
        (bias_val != 0.0f && bias_tok >= vocab_offset && bias_tok < vocab_offset + vocab_local)
            ? (bias_tok - vocab_offset)
            : -1;
    const bool apply_softcap = (softcap > 0.0f) && (inv_temp > 0.0f || bias_val != 0.0f || row_has_dry);
    const float inv_cap = apply_softcap ? (1.0f / softcap) : 0.0f;

    auto eval_logit = [&](int local_i) -> float {
        float v = row[local_i];
        if (apply_softcap) v = tanhf(v * inv_cap) * softcap;
        if (local_i == local_bias_idx) v += bias_val;
        if (n_dry > 0 && local_i >= dry_min && local_i <= dry_max) {
            for (int dk = 0; dk < n_dry; ++dk) {
                if (sm_dry_tok[dk] == local_i) {
                    v -= sm_dry_pen[dk];
                    break;
                }
            }
        }
        return v;
    };

    __shared__ float s_val[1024];
    __shared__ int32_t s_idx[1024];
    __shared__ int32_t s_count;
    __shared__ int32_t s_hist[12];
    __shared__ SampledCand s_cands[kSampledVerifyMaxCand];

    float best_v = -3.402823466e38f;
    int32_t best_i = 0;
    if (local_bias_idx < 0 && n_dry == 0) {
        for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
            float v = row[i];
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    } else {
        for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
            float v = eval_logit(i);
            if (v > best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
    }
    s_val[threadIdx.x] = best_v;
    s_idx[threadIdx.x] = best_i;
    if (threadIdx.x < 12) s_hist[threadIdx.x] = 0;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float ov = s_val[threadIdx.x + stride];
            int32_t oi = s_idx[threadIdx.x + stride];
            if (ov > s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        if (local_bias_idx < 0 && n_dry == 0 && apply_softcap) {
            s_val[0] = tanhf(s_val[0] * inv_cap) * softcap;
        }
        s_count = 0;
    }
    __syncthreads();

    const float local_max = s_val[0];
    const int32_t argmax_tok = s_idx[0] + vocab_offset;
    if (inv_temp <= 0.0f) {
        if (threadIdx.x == 0) {
            row_cands[0].weight = 1.0f;
            row_cands[0].id = argmax_tok;
            out_summaries[gm] = {local_max, 1.0f, 0.0f, 1};
        }
        return;
    }

    const bool has_filter = (top_p < 1.0f) || (top_k > 0);
    const float retry_taus[12] = {1e-5f, 5e-5f, 2e-4f, 5e-4f, 1e-3f, 2.5e-3f, 5e-3f, 1e-2f, 2.5e-2f, 5e-2f, 0.15f, 0.4f};
    float tau = (top_k > 0) ? 1e-8f : ((top_p < 1.0f) ? 1e-5f : ((vocab_full > 1024) ? 1e-9f : 0.0f));
    int hb[12] = {};
    float thread_sum = 0.0f;
    for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
        float v = eval_logit(i);
        float w = expf((v - local_max) * inv_temp);
        thread_sum += w;
        if (w > tau) {
            int pos = atomicAdd(&s_count, 1);
            if (pos < kSampledVerifyMaxCand) {
                s_cands[pos].weight = w;
                s_cands[pos].id = vocab_offset + i;
            }
            if (has_filter) {
                #pragma unroll
                for (int r = 0; r < 12; ++r) {
                    if (w > retry_taus[r]) ++hb[r];
                }
            }
        }
    }
    if (has_filter) {
        #pragma unroll
        for (int r = 0; r < 12; ++r) {
            if (hb[r]) atomicAdd(&s_hist[r], hb[r]);
        }
    }
    float local_sum = block_reduce_sum(thread_sum);
    int total_cands = s_count;

    if (total_cands > kSampledVerifyMaxCand && has_filter) {
        float chosen_tau = -1.0f;
        for (int r = 0; r < 12; ++r) {
            if (retry_taus[r] > tau && s_hist[r] <= kSampledVerifyMaxCand) {
                chosen_tau = retry_taus[r];
                break;
            }
        }
        if (chosen_tau > 0.0f) {
            tau = chosen_tau;
            __syncthreads();
            if (threadIdx.x == 0) s_count = 0;
            __syncthreads();
            float v_thresh = local_max + logf(tau) / inv_temp - 1e-4f;
            float raw_thresh = -3.402823466e38f;
            if (apply_softcap && local_bias_idx < 0 && n_dry == 0 && fabsf(v_thresh) < softcap * 0.9999f) {
                raw_thresh = atanhf(v_thresh * inv_cap) * softcap - 1e-3f;
            }
            for (int i = threadIdx.x; i < vocab_local; i += blockDim.x) {
                if (raw_thresh > -1e30f && row[i] < raw_thresh) continue;
                float v = eval_logit(i);
                float w = expf((v - local_max) * inv_temp);
                if (w > tau) {
                    int pos = atomicAdd(&s_count, 1);
                    if (pos < kSampledVerifyMaxCand) {
                        s_cands[pos].weight = w;
                        s_cands[pos].id = vocab_offset + i;
                    }
                }
            }
            __syncthreads();
            total_cands = s_count;
        }
    }

    if (threadIdx.x == 0) {
        if (total_cands <= kSampledVerifyMaxCand) {
            for (int i = 1; i < total_cands; ++i) {
                SampledCand key = s_cands[i];
                int j = i - 1;
                while (j >= 0 && (s_cands[j].weight < key.weight || (s_cands[j].weight == key.weight && s_cands[j].id > key.id))) {
                    s_cands[j + 1] = s_cands[j];
                    --j;
                }
                s_cands[j + 1] = key;
            }
            out_summaries[gm] = {local_max, local_sum, tau, total_cands};
        } else {
            out_summaries[gm] = {local_max, local_sum, tau, kSampledVerifyMaxCand + 1};
        }
    }
    __syncthreads();
    if (total_cands <= kSampledVerifyMaxCand && threadIdx.x < total_cands) {
        row_cands[threadIdx.x] = s_cands[threadIdx.x];
    }
}

void launch_sampled_verify_extract(
    const float* logits, SampledRowSummary* out_summaries, SampledCand* out_cands,
    int M, int row_base, int vocab_local, int vocab_offset, int vocab_full,
    float softcap, SampledVerifyExtractArgs args, hipStream_t stream,
    const SparseDryEntry* dry_entries, const int32_t* dry_offsets)
{
    hipLaunchKernelGGL(sampled_verify_extract_kernel, dim3(M), dim3(1024), 0, stream,
                       logits, out_summaries, out_cands, M, row_base,
                       vocab_local, vocab_offset, vocab_full, softcap, args,
                       dry_entries, dry_offsets);
}

__global__ void gpu_block_verify_kernel(
    const SampledRowSummary* __restrict__ summaries,
    const SampledCand* __restrict__ cands,
    const DraftTokenDist* __restrict__ draft_dists,
    const int32_t* __restrict__ verify_tokens,
    SpecVerifyResult* __restrict__ out_results,
    int B, int L, GpuBlockVerifyParams params)
{
    int b = blockIdx.x;
    if (b >= B || threadIdx.x != 0) return;
    out_results[b].accepted = -1;
}

void launch_gpu_block_verify(
    const SampledRowSummary* summaries, const SampledCand* cands,
    const DraftTokenDist* draft_dists, const int32_t* verify_tokens,
    SpecVerifyResult* out_results, int B, int L, GpuBlockVerifyParams params, hipStream_t stream)
{
    hipLaunchKernelGGL(gpu_block_verify_kernel, dim3(B), dim3(1), 0, stream,
                       summaries, cands, draft_dists, verify_tokens, out_results, B, L, params);
}

__global__ void rollback_conv_states_batch_kernel(
    __hip_bfloat16* __restrict__ k_state, const __hip_bfloat16* __restrict__ k_snap,
    __hip_bfloat16* __restrict__ v_state, const __hip_bfloat16* __restrict__ v_snap,
    __hip_bfloat16* __restrict__ attn_state, const __hip_bfloat16* __restrict__ attn_snap,
    __hip_bfloat16* __restrict__ mlp_state, const __hip_bfloat16* __restrict__ mlp_snap,
    const int32_t* __restrict__ d_accepted_lens, const int32_t* __restrict__ d_slot_ids,
    int B, int kv_dim, int D)
{
    int b = blockIdx.x;
    int which = blockIdx.y;
    if (b >= B) return;
    int alen = d_accepted_lens[b];
    int slot = d_slot_ids[b];
    if (alen <= 0 || alen > 8 || slot < 0) return;
    int idx = alen - 1;
    int C = (which < 2) ? kv_dim : D;
    __hip_bfloat16* dst = (which == 0) ? k_state : (which == 1 ? v_state : (which == 2 ? attn_state : mlp_state));
    const __hip_bfloat16* src = (which == 0) ? k_snap : (which == 1 ? v_snap : (which == 2 ? attn_snap : mlp_snap));
    int64_t n_elems = (int64_t)3 * C;
    __hip_bfloat16* dp = dst + (int64_t)slot * n_elems;
    const __hip_bfloat16* sp = src + ((int64_t)slot * 8 + idx) * n_elems;
    int64_t n8 = n_elems >> 3;
    uint4* d8 = reinterpret_cast<uint4*>(dp);
    const uint4* s8 = reinterpret_cast<const uint4*>(sp);
    for (int64_t i = threadIdx.x; i < n8; i += blockDim.x) {
        d8[i] = s8[i];
    }
    for (int64_t i = (n8 << 3) + threadIdx.x; i < n_elems; i += blockDim.x) {
        dp[i] = sp[i];
    }
}

void launch_rollback_conv_states_batch(
    __hip_bfloat16* k_state, const __hip_bfloat16* k_snap,
    __hip_bfloat16* v_state, const __hip_bfloat16* v_snap,
    __hip_bfloat16* attn_state, const __hip_bfloat16* attn_snap,
    __hip_bfloat16* mlp_state, const __hip_bfloat16* mlp_snap,
    const int32_t* d_accepted_lens, const int32_t* d_slot_ids,
    int B, int kv_dim, int D, hipStream_t stream)
{
    if (B <= 0) return;
    hipLaunchKernelGGL(rollback_conv_states_batch_kernel, dim3(B, 4), dim3(256), 0, stream,
                       k_state, k_snap, v_state, v_snap, attn_state, attn_snap, mlp_state, mlp_snap,
                       d_accepted_lens, d_slot_ids, B, kv_dim, D);
}

__global__ void dflash2_concat_taps_indexed_kernel(
    const __hip_bfloat16* __restrict__ aux_states, int aux_stride,
    const int32_t* __restrict__ d_aux_idx,
    __hip_bfloat16* __restrict__ out_cat, int T, int D)
{
    int64_t tot = (int64_t)T * 4 * D;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    int t = (int)(idx / (4 * D));
    int rem = (int)(idx - (int64_t)t * 4 * D);
    int tap = rem / D;
    int d = rem - tap * D;
    int aux_t = d_aux_idx[t];
    out_cat[idx] = aux_states[(int64_t)tap * aux_stride + (int64_t)aux_t * D + d];
}

void launch_dflash2_concat_taps_indexed(
    const __hip_bfloat16* aux_states, int aux_stride,
    const int32_t* d_aux_idx,
    __hip_bfloat16* out_cat, int T, int D, hipStream_t stream)
{
    int64_t tot = (int64_t)T * 4 * D;
    hipLaunchKernelGGL(dflash2_concat_taps_indexed_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream,
                       aux_states, aux_stride, d_aux_idx, out_cat, T, D);
}

__global__ void dflash2_k_norm_rope_indexed_kernel(
    __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ k_norm,
    const int32_t* __restrict__ d_pos,
    int T, int kv_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= kv_heads || t >= T) return;
    int half = head_dim >> 1;
    int pos = d_pos[t];
    __hip_bfloat16* kp = K + ((int64_t)t * kv_heads + h) * head_dim;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(kp[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)head_dim + eps);
    for (int d = threadIdx.x; d < half; d += blockDim.x) {
        float x0 = __bfloat162float(kp[d]) * rstd * __bfloat162float(k_norm[d]);
        float x1 = __bfloat162float(kp[d + half]) * rstd * __bfloat162float(k_norm[d + half]);
        float freq = 1.0f / powf(rope_theta, (float)(2 * d) / (float)head_dim);
        float ang = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        kp[d] = __float2bfloat16(x0 * c - x1 * s);
        kp[d + half] = __float2bfloat16(x0 * s + x1 * c);
    }
}

void launch_dflash2_k_norm_rope_indexed(
    __hip_bfloat16* K, const __hip_bfloat16* k_norm,
    const int32_t* d_pos, int T, int kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_k_norm_rope_indexed_kernel, dim3(kv_heads, T), dim3(head_dim), 0, stream,
                       K, k_norm, d_pos, T, kv_heads, head_dim, rope_theta, eps);
}

__global__ void dflash2_write_ctx_kv_indexed_kernel(
    const __hip_bfloat16* __restrict__ K, const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ k_cache_pool, __hip_bfloat16* __restrict__ v_cache_pool,
    const int32_t* __restrict__ d_slots, const int32_t* __restrict__ d_pos,
    int T, int kv_cap, int kv_heads, int head_dim)
{
    int kv_dim = kv_heads * head_dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)T * kv_dim;
    if (idx >= tot) return;
    int t = (int)(idx / kv_dim);
    int c = (int)(idx - (int64_t)t * kv_dim);
    int slot = d_slots[t];
    int dst_pos = d_pos[t] % kv_cap;
    int64_t dst_idx = ((int64_t)slot * kv_cap + dst_pos) * kv_dim + c;
    k_cache_pool[dst_idx] = K[idx];
    v_cache_pool[dst_idx] = V[idx];
}

void launch_dflash2_write_ctx_kv_indexed(
    const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* k_cache_pool, __hip_bfloat16* v_cache_pool,
    const int32_t* d_slots, const int32_t* d_pos,
    int T, int kv_cap, int kv_heads, int head_dim, hipStream_t stream)
{
    int64_t tot = (int64_t)T * kv_heads * head_dim;
    hipLaunchKernelGGL(dflash2_write_ctx_kv_indexed_kernel, dim3((tot + 255) / 256), dim3(256), 0, stream,
                       K, V, k_cache_pool, v_cache_pool, d_slots, d_pos, T, kv_cap, kv_heads, head_dim);
}

__global__ void dflash2_concat_taps_kernel(
    const __hip_bfloat16* __restrict__ aux_states, int aux_stride,
    __hip_bfloat16* __restrict__ out, int T, int D)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || col >= 4 * D) return;
    int tap = col / D;
    int d = col - tap * D;
    out[(int64_t)t * 4 * D + col] = aux_states[(int64_t)tap * aux_stride + (int64_t)t * D + d];
}

void launch_dflash2_concat_taps(
    const __hip_bfloat16* aux_states, int aux_stride, __hip_bfloat16* out,
    int T, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_concat_taps_kernel, dim3((4 * D + 255) / 256, T), dim3(256), 0, stream,
                       aux_states, aux_stride, out, T, D);
}

__global__ void dflash2_grouped_dyn_conv_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ base_k,
    const __hip_bfloat16* __restrict__ dyn_k,
    __hip_bfloat16* __restrict__ out,
    int T, int D, int group_size, int half_idx,
    const __hip_bfloat16* __restrict__ add_res = nullptr)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || d >= D) return;
    int nG = D / group_size;
    int g = d / group_size;
    int64_t d_base = (int64_t)t * 4 * nG + (int64_t)half_idx * 2 * nG + g;
    float w0 = __bfloat162float(base_k[d]) + __bfloat162float(dyn_k[d_base]);
    float w1 = __bfloat162float(base_k[D + d]) + __bfloat162float(dyn_k[d_base + nG]);
    float x0 = __bfloat162float(x[(int64_t)t * D + d]);
    float x1 = (t > 0) ? __bfloat162float(x[(int64_t)(t - 1) * D + d]) : 0.0f;
    __hip_bfloat16 cv = __float2bfloat16(fmaf(w0, x0, w1 * x1));
    int64_t oidx = (int64_t)t * D + d;
    if (add_res) {
        out[oidx] = __float2bfloat16(__bfloat162float(add_res[oidx]) + __bfloat162float(cv));
    } else {
        out[oidx] = cv;
    }
}

void launch_dflash2_grouped_dyn_conv(
    const __hip_bfloat16* x, const __hip_bfloat16* base_k, const __hip_bfloat16* dyn_k,
    __hip_bfloat16* out, int T, int D, int group_size, int half_idx, hipStream_t stream,
    const __hip_bfloat16* add_res)
{
    hipLaunchKernelGGL(dflash2_grouped_dyn_conv_kernel, dim3((D + 255) / 256, T), dim3(256), 0, stream,
                       x, base_k, dyn_k, out, T, D, group_size, half_idx, add_res);
}

__global__ void dflash2_qk_norm_rope_kernel(
    __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ norm_w,
    int start_pos, const int32_t* __restrict__ d_pos, int T, int n_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= T) return;
    int half = head_dim >> 1;
    __hip_bfloat16* p = X + ((int64_t)t * n_heads + h) * head_dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(p[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)head_dim + eps);

    int pos = (d_pos ? *d_pos : start_pos) + t;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = __bfloat162float(p[i]) * rstd * __bfloat162float(norm_w[i]);
        float x1 = __bfloat162float(p[i + half]) * rstd * __bfloat162float(norm_w[i + half]);
        float inv_freq = powf(rope_theta, -(2.0f * (float)i) / (float)head_dim);
        float ang = (float)pos * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        p[i] = __float2bfloat16(x0 * c - x1 * s);
        p[i + half] = __float2bfloat16(x0 * s + x1 * c);
    }
}

void launch_dflash2_qk_norm_rope(
    __hip_bfloat16* Q, __hip_bfloat16* K,
    const __hip_bfloat16* q_norm, const __hip_bfloat16* k_norm,
    int start_pos, int T, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream,
    const int32_t* d_pos)
{
    if (Q && q_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_kernel, dim3(n_heads, T), dim3(128), 0, stream,
                           Q, q_norm, start_pos, d_pos, T, n_heads, head_dim, rope_theta, eps);
    }
    if (K && k_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                           K, k_norm, start_pos, d_pos, T, n_kv_heads, head_dim, rope_theta, eps);
    }
}

__global__ void dflash2_write_ctx_kv_kernel(
    const __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ k_cache,
    __hip_bfloat16* __restrict__ v_cache,
    int start_pos, int T, int cap, int kv_dim)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || c >= kv_dim) return;
    int slot = (start_pos + t) % cap;
    k_cache[(int64_t)slot * kv_dim + c] = K[(int64_t)t * kv_dim + c];
    v_cache[(int64_t)slot * kv_dim + c] = V[(int64_t)t * kv_dim + c];
}

void launch_dflash2_write_ctx_kv(
    const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* k_cache, __hip_bfloat16* v_cache,
    int start_pos, int T, int cap, int n_kv_heads, int head_dim, hipStream_t stream)
{
    int kv_dim = n_kv_heads * head_dim;
    hipLaunchKernelGGL(dflash2_write_ctx_kv_kernel, dim3((kv_dim + 255) / 256, T), dim3(256), 0, stream,
                       K, V, k_cache, v_cache, start_pos, T, cap, kv_dim);
}

__global__ void dflash2_block_attn_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int anchor_pos, const int32_t* __restrict__ d_anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= blk) return;
    int kv_h = h / (n_heads / n_kv_heads);
    int apos = d_anchor_pos ? *d_anchor_pos : anchor_pos;
    int q_pos = apos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = apos;
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    int d = threadIdx.x;

    const __hip_bfloat16* q_ptr = q_blk + ((int64_t)t * n_heads + h) * head_dim;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;

    int kv_stride = n_kv_heads * head_dim;
    for (int kp = c_start; kp < c_end; ++kp) {
        int slot = kp % cap;
        const __hip_bfloat16* kp_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __hip_bfloat16* vp_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    for (int j = 0; j < blk; ++j) {
        const __hip_bfloat16* kp_ptr = k_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
        const __hip_bfloat16* vp_ptr = v_blk + ((int64_t)j * n_kv_heads + kv_h) * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    if (d < head_dim) {
        out[((int64_t)t * n_heads + h) * head_dim + d] = __float2bfloat16(acc / fmaxf(l_val, 1e-20f));
    }
}

__global__ void dflash2_block_attn_wave64_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int anchor_pos, const int32_t* __restrict__ d_anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= blk) return;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int kv_h = h / (n_heads / n_kv_heads);
    int apos = d_anchor_pos ? *d_anchor_pos : anchor_pos;
    int q_pos = apos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = apos;
    const float inv_sqrt_d = 0.08838834764831845f;

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_blk + ((int64_t)t * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int kv_stride = n_kv_heads * 128;
    for (int kp = c_start + wid; kp < c_end; kp += 4) {
        int slot = kp % cap;
        const uint32_t* kp_u32 = reinterpret_cast<const uint32_t*>(k_cache + (int64_t)slot * kv_stride + kv_h * 128);
        const uint32_t* vp_u32 = reinterpret_cast<const uint32_t*>(v_cache + (int64_t)slot * kv_stride + kv_h * 128);
        float2 kv = bf16x2_u32_to_f32x2(kp_u32[lane]);
        float2 vv = bf16x2_u32_to_f32x2(vp_u32[lane]);
        float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = fmaf(l_val, alpha, p);
        acc0 = fmaf(acc0, alpha, p * vv.x);
        acc1 = fmaf(acc1, alpha, p * vv.y);
        m_val = mn;
    }

    if (wid == 0) {
        for (int j = 0; j < blk; ++j) {
            const uint32_t* kp_u32 = reinterpret_cast<const uint32_t*>(k_blk + ((int64_t)j * n_kv_heads + kv_h) * 128);
            const uint32_t* vp_u32 = reinterpret_cast<const uint32_t*>(v_blk + ((int64_t)j * n_kv_heads + kv_h) * 128);
            float2 kv = bf16x2_u32_to_f32x2(kp_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(vp_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            float mn = fmaxf(m_val, dot);
            float alpha = expf(m_val - mn);
            float p = expf(dot - mn);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = mn;
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_a0[4][64];
    __shared__ float sm_a1[4][64];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    sm_a0[wid][lane] = acc0;
    sm_a1[wid][lane] = acc1;
    __syncthreads();

    if (wid == 0) {
        float m_max = -3.402823466e38f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        }
        float l_tot = 0.0f, o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - m_max);
                l_tot = fmaf(sc, sm_l[w], l_tot);
                o0 = fmaf(sc, sm_a0[w][lane], o0);
                o1 = fmaf(sc, sm_a1[w][lane], o1);
            }
        }
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
        float inv_l = 1.0f / fmaxf(l_tot, 1e-20f);
        o_u32[lane] = f32x2_to_bf16x2_u32(o0 * inv_l, o1 * inv_l);
    }
}

__global__ void dflash2_block_attn_sub8_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache,
    const __hip_bfloat16* __restrict__ v_cache,
    __hip_bfloat16* __restrict__ out,
    int anchor_pos, const int32_t* __restrict__ d_anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= blk) return;
    int tid = threadIdx.x;
    int s32 = tid >> 3;   // 0..31 (32 independent 8-lane sub-warps per block!)
    int d16 = tid & 7;    // 0..7 (16 elements per lane)
    int kv_h = h / (n_heads / n_kv_heads);
    int apos = d_anchor_pos ? *d_anchor_pos : anchor_pos;
    int q_pos = apos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = apos;
    const f32x2_t inv_sqrt_d2 = {0.08838834764831845f, 0.08838834764831845f};

    const uint4* q4 = reinterpret_cast<const uint4*>(q_blk + ((int64_t)t * n_heads + h) * 128);
    uint4 qa = q4[d16 * 2 + 0], qb = q4[d16 * 2 + 1];
    f32x2_t qv[8] = {
        bf16x2_u32_to_vec2(qa.x) * inv_sqrt_d2, bf16x2_u32_to_vec2(qa.y) * inv_sqrt_d2,
        bf16x2_u32_to_vec2(qa.z) * inv_sqrt_d2, bf16x2_u32_to_vec2(qa.w) * inv_sqrt_d2,
        bf16x2_u32_to_vec2(qb.x) * inv_sqrt_d2, bf16x2_u32_to_vec2(qb.y) * inv_sqrt_d2,
        bf16x2_u32_to_vec2(qb.z) * inv_sqrt_d2, bf16x2_u32_to_vec2(qb.w) * inv_sqrt_d2
    };

    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    f32x2_t acc[8] = {{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0},{0,0}};

    int kv_stride = n_kv_heads * 128;
    int s_pos = (c_start + s32) % cap;
    for (int kp = c_start + s32; kp < c_end; kp += 32) {
        int slot = s_pos;
        s_pos += 32;
        while (s_pos >= cap) s_pos -= cap;
        const uint4* k4 = reinterpret_cast<const uint4*>(k_cache + (int64_t)slot * kv_stride + kv_h * 128);
        const uint4* v4 = reinterpret_cast<const uint4*>(v_cache + (int64_t)slot * kv_stride + kv_h * 128);
        uint4 ka = k4[d16 * 2 + 0], kb = k4[d16 * 2 + 1];
        uint4 va = v4[d16 * 2 + 0], vb = v4[d16 * 2 + 1];
        f32x2_t s2 = qv[0] * bf16x2_u32_to_vec2(ka.x);
        s2 += qv[1] * bf16x2_u32_to_vec2(ka.y);
        s2 += qv[2] * bf16x2_u32_to_vec2(ka.z);
        s2 += qv[3] * bf16x2_u32_to_vec2(ka.w);
        s2 += qv[4] * bf16x2_u32_to_vec2(kb.x);
        s2 += qv[5] * bf16x2_u32_to_vec2(kb.y);
        s2 += qv[6] * bf16x2_u32_to_vec2(kb.z);
        s2 += qv[7] * bf16x2_u32_to_vec2(kb.w);
        float dot = s2[0] + s2[1];
        dot += __shfl_xor(dot, 4); dot += __shfl_xor(dot, 2); dot += __shfl_xor(dot, 1);
        float mn = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? __expf(m_val - mn) : 0.0f;
        float p = __expf(dot - mn);
        l_val = fmaf(l_val, alpha, p);
        f32x2_t a2 = {alpha, alpha}, p2 = {p, p};
        acc[0] = acc[0] * a2 + bf16x2_u32_to_vec2(va.x) * p2;
        acc[1] = acc[1] * a2 + bf16x2_u32_to_vec2(va.y) * p2;
        acc[2] = acc[2] * a2 + bf16x2_u32_to_vec2(va.z) * p2;
        acc[3] = acc[3] * a2 + bf16x2_u32_to_vec2(va.w) * p2;
        acc[4] = acc[4] * a2 + bf16x2_u32_to_vec2(vb.x) * p2;
        acc[5] = acc[5] * a2 + bf16x2_u32_to_vec2(vb.y) * p2;
        acc[6] = acc[6] * a2 + bf16x2_u32_to_vec2(vb.z) * p2;
        acc[7] = acc[7] * a2 + bf16x2_u32_to_vec2(vb.w) * p2;
        m_val = mn;
    }

    if (s32 < blk) {
        int j = s32;
        const uint4* k4 = reinterpret_cast<const uint4*>(k_blk + ((int64_t)j * n_kv_heads + kv_h) * 128);
        const uint4* v4 = reinterpret_cast<const uint4*>(v_blk + ((int64_t)j * n_kv_heads + kv_h) * 128);
        uint4 ka = k4[d16 * 2 + 0], kb = k4[d16 * 2 + 1];
        uint4 va = v4[d16 * 2 + 0], vb = v4[d16 * 2 + 1];
        f32x2_t s2 = qv[0] * bf16x2_u32_to_vec2(ka.x);
        s2 += qv[1] * bf16x2_u32_to_vec2(ka.y);
        s2 += qv[2] * bf16x2_u32_to_vec2(ka.z);
        s2 += qv[3] * bf16x2_u32_to_vec2(ka.w);
        s2 += qv[4] * bf16x2_u32_to_vec2(kb.x);
        s2 += qv[5] * bf16x2_u32_to_vec2(kb.y);
        s2 += qv[6] * bf16x2_u32_to_vec2(kb.z);
        s2 += qv[7] * bf16x2_u32_to_vec2(kb.w);
        float dot = s2[0] + s2[1];
        dot += __shfl_xor(dot, 4); dot += __shfl_xor(dot, 2); dot += __shfl_xor(dot, 1);
        float mn = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? __expf(m_val - mn) : 0.0f;
        float p = __expf(dot - mn);
        l_val = fmaf(l_val, alpha, p);
        f32x2_t a2 = {alpha, alpha}, p2 = {p, p};
        acc[0] = acc[0] * a2 + bf16x2_u32_to_vec2(va.x) * p2;
        acc[1] = acc[1] * a2 + bf16x2_u32_to_vec2(va.y) * p2;
        acc[2] = acc[2] * a2 + bf16x2_u32_to_vec2(va.z) * p2;
        acc[3] = acc[3] * a2 + bf16x2_u32_to_vec2(va.w) * p2;
        acc[4] = acc[4] * a2 + bf16x2_u32_to_vec2(vb.x) * p2;
        acc[5] = acc[5] * a2 + bf16x2_u32_to_vec2(vb.y) * p2;
        acc[6] = acc[6] * a2 + bf16x2_u32_to_vec2(vb.z) * p2;
        acc[7] = acc[7] * a2 + bf16x2_u32_to_vec2(vb.w) * p2;
        m_val = mn;
    }

    __shared__ float sm_m[32];
    __shared__ float sm_l[32];
    __shared__ f32x2_t sm_acc[32][64];
    if (d16 == 0) {
        sm_m[s32] = m_val;
        sm_l[s32] = l_val;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) sm_acc[s32][d16 * 8 + i] = acc[i];
    __syncthreads();

    if (tid < 64) {
        float m_max = -3.402823466e38f;
        for (int u = 0; u < 32; ++u) {
            if (sm_l[u] > 0.0f) m_max = fmaxf(m_max, sm_m[u]);
        }
        float l_tot = 0.0f;
        f32x2_t o_pair = {0.0f, 0.0f};
        for (int u = 0; u < 32; ++u) {
            if (sm_l[u] > 0.0f) {
                float sc = __expf(sm_m[u] - m_max);
                l_tot = fmaf(sc, sm_l[u], l_tot);
                o_pair += sm_acc[u][tid] * f32x2_t{sc, sc};
            }
        }
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)t * n_heads + h) * 128);
        float inv_l = 1.0f / fmaxf(l_tot, 1e-20f);
        o_u32[tid] = f32x2_to_bf16x2_u32(o_pair[0] * inv_l, o_pair[1] * inv_l);
    }
}

void launch_dflash2_block_attn(
    const __hip_bfloat16* q_blk, const __hip_bfloat16* k_blk, const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache, const __hip_bfloat16* v_cache, __hip_bfloat16* out,
    int anchor_pos, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim, hipStream_t stream,
    const int32_t* d_anchor_pos)
{
    if (has_wave64() && head_dim == 128) {
        hipLaunchKernelGGL(dflash2_block_attn_sub8_kernel, dim3(n_heads, blk), dim3(256), 0, stream,
                           q_blk, k_blk, v_blk, k_cache, v_cache, out,
                           anchor_pos, d_anchor_pos, blk, cap, window_size, n_heads, n_kv_heads);
        return;
    }
    hipLaunchKernelGGL(dflash2_block_attn_kernel, dim3(n_heads, blk), dim3(head_dim), 0, stream,
                       q_blk, k_blk, v_blk, k_cache, v_cache, out,
                       anchor_pos, d_anchor_pos, blk, cap, window_size, n_heads, n_kv_heads, head_dim);
}

__global__ void dflash2_silu_mul_kernel(
    const __hip_bfloat16* __restrict__ g,
    const __hip_bfloat16* __restrict__ u,
    __hip_bfloat16* __restrict__ out, int N)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float gv = __bfloat162float(g[i]);
        float uv = __bfloat162float(u[i]);
        out[i] = __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
    }
}

void launch_dflash2_silu_mul(
    const __hip_bfloat16* g, const __hip_bfloat16* u, __hip_bfloat16* out, int N, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_silu_mul_kernel, dim3((N + 255) / 256), dim3(256), 0, stream, g, u, out, N);
}

constexpr int kTopk16Parts = 32;
__device__ float g_df2_part_vals[8 * kTopk16Parts * 16];
__device__ int32_t g_df2_part_ids[8 * kTopk16Parts * 16];

__global__ void dflash2_topk16_part_kernel(
    const float* __restrict__ logits,
    int M, int V)
{
    int p = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;

    int chunk = (V + kTopk16Parts - 1) / kTopk16Parts;
    int lo = p * chunk;
    int hi = min(V, lo + chunk);
    const float* row = logits + (int64_t)m * V;

    int lane = threadIdx.x & (warpSize - 1);
    int wid = threadIdx.x / warpSize;
    int nwarps = blockDim.x / warpSize;

    __shared__ float s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_picked[16];
    if (threadIdx.x < 16) s_picked[threadIdx.x] = -1;
    __syncthreads();

    int out_base = (m * kTopk16Parts + p) * 16;

    for (int k = 0; k < 16; ++k) {
        float best_v = -3.402823466e38f;
        int32_t best_i = 0x7FFFFFFF;
        for (int i = lo + threadIdx.x; i < hi; i += 256) {
            bool skip = false;
            for (int q = 0; q < k; ++q) {
                if (s_picked[q] == i) { skip = true; break; }
            }
            if (!skip) {
                float v = row[i];
                if (v > best_v || (v == best_v && i < best_i)) {
                    best_v = v;
                    best_i = i;
                }
            }
        }
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off);
            int32_t oi = __shfl_down(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_wv[wid] = best_v;
            s_wi[wid] = best_i;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = s_wv[0];
            int32_t bi = s_wi[0];
            for (int w = 1; w < nwarps; ++w) {
                if (s_wv[w] > bv || (s_wv[w] == bv && s_wi[w] < bi)) {
                    bv = s_wv[w];
                    bi = s_wi[w];
                }
            }
            s_picked[k] = bi;
            g_df2_part_vals[out_base + k] = bv;
            g_df2_part_ids[out_base + k] = bi;
        }
        __syncthreads();
    }
}

__global__ void dflash2_topk16_merge_kernel(
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ draft_to_target,
    int M)
{
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x;
    int lane = tid & (warpSize - 1);
    int wid = tid / warpSize;
    int nwarps = blockDim.x / warpSize;
    int base = m * kTopk16Parts * 16;

    float my_v = g_df2_part_vals[base + tid];
    int32_t my_i = g_df2_part_ids[base + tid];

    __shared__ float s_wv[16];
    __shared__ int32_t s_wi[16];
    __shared__ int32_t s_best_i;

    for (int k = 0; k < 16; ++k) {
        float bv = my_v;
        int32_t bi = my_i;
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            float ov = __shfl_down(bv, off);
            int32_t oi = __shfl_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            s_wv[wid] = bv;
            s_wi[wid] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float fv = s_wv[0];
            int32_t fi = s_wi[0];
            for (int w = 1; w < nwarps; ++w) {
                if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) {
                    fv = s_wv[w];
                    fi = s_wi[w];
                }
            }
            s_best_i = fi;
            top_vals[m * 16 + k] = fv;
            top_ids[m * 16 + k] = draft_to_target ? draft_to_target[fi] : fi;
        }
        __syncthreads();
        if (my_i == s_best_i) my_v = -3.402823466e38f;
    }
}

__global__ void dflash2_topk16_singlepass_kernel(
    const float* __restrict__ logits,
    float* __restrict__ top_vals,
    int32_t* __restrict__ top_ids,
    const int32_t* __restrict__ draft_to_target,
    int M, int V)
{
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + (int64_t)m * V;
    int tid = threadIdx.x;
    int lane = tid & (warpSize - 1);
    int wid = tid / warpSize;
    int nwarps = blockDim.x / warpSize;

    float v0 = -3.402823466e38f, v1 = -3.402823466e38f, v2 = -3.402823466e38f;
    int32_t i0 = 0x7FFFFFFF, i1 = 0x7FFFFFFF, i2 = 0x7FFFFFFF;

    auto push = [&](float v, int32_t idx) {
        if (v < v2) return;
        if (v > v0 || (v == v0 && idx < i0)) {
            v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = idx;
        } else if (v > v1 || (v == v1 && idx < i1)) {
            v2 = v1; i2 = i1; v1 = v; i1 = idx;
        } else if (v > v2 || (v == v2 && idx < i2)) {
            v2 = v; i2 = idx;
        }
    };

    int V4 = V >> 2;
    if (((uintptr_t)row & 15) == 0) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (int i = tid; i < V4; i += blockDim.x) {
            float4 fv = row4[i];
            int32_t base = i << 2;
            push(fv.x, base + 0);
            push(fv.y, base + 1);
            push(fv.z, base + 2);
            push(fv.w, base + 3);
        }
        for (int i = (V4 << 2) + tid; i < V; i += blockDim.x) {
            push(row[i], i);
        }
    } else if (((uintptr_t)row & 7) == 0) {
        int V2 = V >> 1;
        const float2* row2 = reinterpret_cast<const float2*>(row);
        for (int i = tid; i < V2; i += blockDim.x) {
            float2 fv = row2[i];
            int32_t base = i << 1;
            push(fv.x, base + 0);
            push(fv.y, base + 1);
        }
        for (int i = (V2 << 1) + tid; i < V; i += blockDim.x) {
            push(row[i], i);
        }
    } else {
        for (int i = tid; i < V; i += blockDim.x) {
            push(row[i], i);
        }
    }

    __shared__ float s_wv[16];
    __shared__ int32_t s_wi[16];
    __shared__ float s_top_v[16];
    __shared__ int32_t s_top_i[16];
    __shared__ int32_t s_need_rescan;
    __shared__ int32_t s_cand_cnt;
    __shared__ float s_cand_v[512];
    __shared__ int32_t s_cand_i[512];

    float cur_v = v0;
    int32_t cur_i = i0;
    bool used0 = false;
    for (int k = 0; k < 16; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
        for (int off = warpSize >> 1; off > 0; off >>= 1) {
            float ov = __shfl_down(bv, off);
            int32_t oi = __shfl_down(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float fv = s_wv[0];
            int32_t fi = s_wi[0];
            for (int w = 1; w < nwarps; ++w) {
                if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) { fv = s_wv[w]; fi = s_wi[w]; }
            }
            s_top_v[k] = fv;
            s_top_i[k] = fi;
        }
        __syncthreads();
        if (cur_i == s_top_i[k]) {
            if (!used0) { used0 = true; cur_v = v1; cur_i = i1; }
            else { cur_v = -3.402823466e38f; cur_i = 0x7FFFFFFF; }
        }
    }

    float thresh = s_top_v[15];
    int32_t thresh_i = s_top_i[15];
    if (tid == 0) { s_need_rescan = 0; s_cand_cnt = 0; }
    __syncthreads();
    if (v2 > thresh || (v2 == thresh && i2 < thresh_i)) atomicExch(&s_need_rescan, 1);
    __syncthreads();

    if (s_need_rescan) {
        for (int i = tid; i < V; i += blockDim.x) {
            float v = row[i];
            if (v > thresh || (v == thresh && i <= thresh_i)) {
                int pos = atomicAdd(&s_cand_cnt, 1);
                if (pos < 512) { s_cand_v[pos] = v; s_cand_i[pos] = i; }
            }
        }
        __syncthreads();
        if (s_cand_cnt > 512) {
            for (int k = 0; k < 16; ++k) {
                float bv = -3.402823466e38f;
                int32_t bi = 0x7FFFFFFF;
                for (int i = tid; i < V; i += blockDim.x) {
                    bool taken = false;
                    for (int p = 0; p < k; ++p) {
                        if (s_top_i[p] == i) { taken = true; break; }
                    }
                    float v = row[i];
                    if (!taken && (v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
                }
                for (int off = warpSize >> 1; off > 0; off >>= 1) {
                    float ov = __shfl_down(bv, off);
                    int32_t oi = __shfl_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
                __syncthreads();
                if (tid == 0) {
                    float fv = s_wv[0];
                    int32_t fi = s_wi[0];
                    for (int w = 1; w < nwarps; ++w) {
                        if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) { fv = s_wv[w]; fi = s_wi[w]; }
                    }
                    s_top_v[k] = fv;
                    s_top_i[k] = fi;
                }
                __syncthreads();
            }
        } else if (s_cand_cnt > 0) {
            int cnt = s_cand_cnt;
            for (int k = 0; k < 16; ++k) {
                float bv = -3.402823466e38f;
                int32_t bi = 0x7FFFFFFF;
                for (int c = tid; c < cnt; c += blockDim.x) {
                    float v = s_cand_v[c];
                    int32_t id = s_cand_i[c];
                    if (v > bv || (v == bv && id < bi)) { bv = v; bi = id; }
                }
                for (int off = warpSize >> 1; off > 0; off >>= 1) {
                    float ov = __shfl_down(bv, off);
                    int32_t oi = __shfl_down(bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
                __syncthreads();
                if (tid == 0) {
                    float fv = s_wv[0];
                    int32_t fi = s_wi[0];
                    for (int w = 1; w < nwarps; ++w) {
                        if (s_wv[w] > fv || (s_wv[w] == fv && s_wi[w] < fi)) { fv = s_wv[w]; fi = s_wi[w]; }
                    }
                    if (fv > -3.0e38f) { s_top_v[k] = fv; s_top_i[k] = fi; }
                }
                __syncthreads();
                for (int c = tid; c < cnt; c += blockDim.x) {
                    if (s_cand_i[c] == s_top_i[k]) s_cand_v[c] = -3.402823466e38f;
                }
                __syncthreads();
            }
        }
    }

    if (tid < 16) {
        int32_t id = s_top_i[tid];
        top_vals[m * 16 + tid] = s_top_v[tid];
        top_ids[m * 16 + tid] = (draft_to_target && id >= 0 && id < V) ? draft_to_target[id] : id;
    }
}

void launch_dflash2_topk16(
    const float* logits, float* top_vals, int32_t* top_ids,
    const int32_t* draft_to_target, int M, int V, hipStream_t stream)
{
    if (M <= 0) return;
    if (M <= 8 && V >= 32768) {
        hipLaunchKernelGGL(dflash2_topk16_part_kernel, dim3(kTopk16Parts, M), dim3(256), 0, stream,
                           logits, M, V);
        hipLaunchKernelGGL(dflash2_topk16_merge_kernel, dim3(M), dim3(kTopk16Parts * 16), 0, stream,
                           top_vals, top_ids, draft_to_target, M);
        return;
    }
    hipLaunchKernelGGL(dflash2_topk16_singlepass_kernel, dim3(M), dim3(512), 0, stream,
                       logits, top_vals, top_ids, draft_to_target, M, V);
}

__global__ void dflash2_select_path_kernel(
    const int32_t* __restrict__ d_anchor_tok,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __hip_bfloat16* __restrict__ h_sel,
    const __hip_bfloat16* __restrict__ pred_cb,
    const __hip_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_tok,
    int nd, int rank,
    const DFlash2SelectParams* __restrict__ sel_params,
    DraftTokenDist* __restrict__ out_q)
{
    int lane = threadIdx.x;
    int32_t pred = *d_anchor_tok;
    float inv_temp = sel_params ? sel_params->inv_temp : 0.0f;
    float top_p = sel_params ? sel_params->top_p : 1.0f;
    int top_k = sel_params ? sel_params->top_k : 0;
    float softcap = (sel_params && sel_params->softcap > 0.0f) ? sel_params->softcap : 30.0f;

    for (int pos = 0; pos < nd; ++pos) {
        const __hip_bfloat16* hp = h_sel + (int64_t)pos * rank;
        const __hip_bfloat16* pp = pred_cb + (int64_t)pred * rank;
        float vals[16];
        float base_vals[16];
        int32_t ids[16];
        float max_s = -3.402823466e38f;
        float max_base = -3.402823466e38f;

        if (rank == 256 && warpSize == 64) {
            uint2 hv = reinterpret_cast<const uint2*>(hp)[lane];
            uint2 pv = reinterpret_cast<const uint2*>(pp)[lane];
            float2 h01 = bf16x2_u32_to_f32x2(hv.x);
            float2 h23 = bf16x2_u32_to_f32x2(hv.y);
            float2 p01 = bf16x2_u32_to_f32x2(pv.x);
            float2 p23 = bf16x2_u32_to_f32x2(pv.y);
            float hp0 = h01.x * p01.x;
            float hp1 = h01.y * p01.y;
            float hp2 = h23.x * p23.x;
            float hp3 = h23.y * p23.y;

            for (int k = 0; k < 16; ++k) {
                int32_t cid = top_ids[pos * 16 + k];
                uint2 sv = reinterpret_cast<const uint2*>(succ_cb + (int64_t)cid * 256)[lane];
                float2 s01 = bf16x2_u32_to_f32x2(sv.x);
                float2 s23 = bf16x2_u32_to_f32x2(sv.y);
                float dot = warp_reduce_sum(fmaf(hp0, s01.x, fmaf(hp1, s01.y, fmaf(hp2, s23.x, hp3 * s23.y))));
                if (lane == 0) {
                    ids[k] = cid;
                    float base_l = top_vals[pos * 16 + k];
                    float base_sc = tanhf(base_l / softcap) * softcap;
                    base_vals[k] = base_sc;
                    if (base_sc > max_base) max_base = base_sc;
                    float s = tanhf((base_l + dot) / softcap) * softcap;
                    vals[k] = s;
                    if (s > max_s) max_s = s;
                }
            }
        } else {
            for (int k = 0; k < 16; ++k) {
                int32_t cid = top_ids[pos * 16 + k];
                const __hip_bfloat16* sp = succ_cb + (int64_t)cid * rank;
                float dot = 0.0f;
                for (int r = lane; r < rank; r += warpSize) {
                    dot = fmaf(__bfloat162float(hp[r]) * __bfloat162float(pp[r]), __bfloat162float(sp[r]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    ids[k] = cid;
                    float base_l = top_vals[pos * 16 + k];
                    float base_sc = tanhf(base_l / softcap) * softcap;
                    base_vals[k] = base_sc;
                    if (base_sc > max_base) max_base = base_sc;
                    float s = tanhf((base_l + dot) / softcap) * softcap;
                    vals[k] = s;
                    if (s > max_s) max_s = s;
                }
            }
        }

        int32_t chosen = 0;
        if (lane == 0) {
            float eff_inv_t = (inv_temp > 0.0f) ? inv_temp : 1.0f;
            float pre_sum = 0.0f;
            for (int k = 0; k < 16; ++k) pre_sum += expf((base_vals[k] - max_base) * eff_inv_t);
            float pre_conf = 1.0f / fmaxf(pre_sum, 1e-20f);

            for (int i = 1; i < 16; ++i) {
                float kv = vals[i];
                int32_t ki = ids[i];
                int j = i - 1;
                while (j >= 0 && (vals[j] < kv || (vals[j] == kv && ids[j] > ki))) {
                    vals[j + 1] = vals[j];
                    ids[j + 1] = ids[j];
                    --j;
                }
                vals[j + 1] = kv;
                ids[j + 1] = ki;
            }

            chosen = ids[0];
            if (inv_temp > 0.0f) {
                int keep = (top_k > 0 && top_k < 16) ? top_k : 16;
                float sum_w = 0.0f;
                for (int k = 0; k < keep; ++k) {
                    vals[k] = expf((vals[k] - max_s) * inv_temp);
                    sum_w += vals[k];
                }
                if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
                    float cum = 0.0f;
                    int cut = keep;
                    for (int k = 0; k < keep; ++k) {
                        cum += vals[k] / sum_w;
                        if (cum >= top_p) { cut = k + 1; break; }
                    }
                    keep = cut;
                    sum_w = 0.0f;
                    for (int k = 0; k < keep; ++k) sum_w += vals[k];
                }
                float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;
                float u = sel_params ? sel_params->u[pos] : 0.0f;
                float acc = 0.0f;
                bool picked = false;
                chosen = ids[keep - 1];
                for (int k = 0; k < keep; ++k) {
                    float p = vals[k] * inv_sum;
                    if (out_q) {
                        out_q[pos].probs[k] = p;
                        out_q[pos].ids[k] = ids[k];
                    }
                    acc += p;
                    if (!picked && u < acc) {
                        chosen = ids[k];
                        picked = true;
                    }
                }
                if (out_q) {
                    out_q[pos].count = keep;
                    out_q[pos].pre_conf = pre_conf;
                }
            } else if (out_q) {
                out_q[pos].count = 1;
                out_q[pos].ids[0] = chosen;
                out_q[pos].probs[0] = 1.0f;
                out_q[pos].pre_conf = pre_conf;
            }
            out_tok[pos] = chosen;
        }
        pred = __shfl(chosen, 0);
    }
}

void launch_dflash2_select_path(
    const int32_t* d_anchor_tok, const float* top_vals, const int32_t* top_ids,
    const __hip_bfloat16* h_sel, const __hip_bfloat16* pred_cb, const __hip_bfloat16* succ_cb,
    int32_t* out_tok, int nd, int rank, hipStream_t stream,
    const DFlash2SelectParams* sel_params, DraftTokenDist* out_q)
{
    hipLaunchKernelGGL(dflash2_select_path_kernel, dim3(1), dim3(has_wave64() ? 64 : 32), 0, stream,
                       d_anchor_tok, top_vals, top_ids, h_sel, pred_cb, succ_cb,
                       out_tok, nd, rank, sel_params, out_q);
}

__global__ void vision_layernorm_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ w,
    const __hip_bfloat16* __restrict__ b,
    __hip_bfloat16* __restrict__ out,
    int S, int D, float eps)
{
    int s = blockIdx.x;
    if (s >= S) return;
    const __hip_bfloat16* xp = x + (int64_t)s * D;
    __hip_bfloat16* op = out + (int64_t)s * D;
    float sum = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) sum += __bfloat162float(xp[d]);
    float mean = block_reduce_sum(sum) / (float)D;
    float var = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float diff = __bfloat162float(xp[d]) - mean;
        var = fmaf(diff, diff, var);
    }
    float rstd = rsqrtf(block_reduce_sum(var) / (float)D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = (__bfloat162float(xp[d]) - mean) * rstd * __bfloat162float(w[d]) + __bfloat162float(b[d]);
        op[d] = __float2bfloat16(v);
    }
}

void launch_vision_layernorm(
    const __hip_bfloat16* x, const __hip_bfloat16* w, const __hip_bfloat16* b,
    __hip_bfloat16* out, int S, int D, float eps, hipStream_t stream)
{
    hipLaunchKernelGGL(vision_layernorm_kernel, dim3(S), dim3(256), 0, stream, x, w, b, out, S, D, eps);
}

__global__ void vision_bidir_attn_kernel(
    const __hip_bfloat16* __restrict__ Q,
    const __hip_bfloat16* __restrict__ K,
    const __hip_bfloat16* __restrict__ V,
    __hip_bfloat16* __restrict__ out,
    int S, int n_heads, int head_dim)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    if (h >= n_heads || t >= S) return;
    int d = threadIdx.x;
    const float inv_sd = rsqrtf((float)head_dim);
    float qv = (d < head_dim) ? __bfloat162float(Q[((int64_t)t * n_heads + h) * head_dim + d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        float kv = (d < head_dim) ? __bfloat162float(K[((int64_t)s * n_heads + h) * head_dim + d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(V[((int64_t)s * n_heads + h) * head_dim + d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sd;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }
    if (d < head_dim) {
        out[((int64_t)t * n_heads + h) * head_dim + d] = __float2bfloat16(acc / fmaxf(l_val, 1e-20f));
    }
}

void launch_vision_bidir_attn(
    const __hip_bfloat16* Q, const __hip_bfloat16* K, const __hip_bfloat16* V,
    __hip_bfloat16* out, int S, int n_heads, int head_dim, hipStream_t stream)
{
    hipLaunchKernelGGL(vision_bidir_attn_kernel, dim3(n_heads, S), dim3(head_dim), 0, stream,
                       Q, K, V, out, S, n_heads, head_dim);
}

__global__ void vision_spatial_merge_kernel(
    const __hip_bfloat16* __restrict__ hidden,
    __hip_bfloat16* __restrict__ merged,
    int gh, int gw, int D)
{
    int mh = gh / 2;
    int mw = gw / 2;
    int idx = blockIdx.x;
    if (idx >= mh * mw) return;
    int r = idx / mw;
    int c = idx % mw;
    __hip_bfloat16* dst = merged + (int64_t)idx * (4 * D);
    for (int dy = 0; dy < 2; ++dy) {
        for (int dx = 0; dx < 2; ++dx) {
            int p_idx = (r * 2 + dy) * gw + (c * 2 + dx) + 1;
            const __hip_bfloat16* src = hidden + (int64_t)p_idx * D;
            __hip_bfloat16* out_chunk = dst + (int64_t)(dy * 2 + dx) * D;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                out_chunk[d] = src[d];
            }
        }
    }
}

void launch_vision_spatial_merge(
    const __hip_bfloat16* hidden, __hip_bfloat16* merged,
    int gh, int gw, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(vision_spatial_merge_kernel, dim3((gh / 2) * (gw / 2)), dim3(256), 0, stream,
                       hidden, merged, gh, gw, D);
}

__global__ void vision_scatter_embeds_kernel(
    __hip_bfloat16* __restrict__ stack,
    const __hip_bfloat16* __restrict__ img_embeds,
    const int32_t* __restrict__ img_positions,
    int n_img_toks, int start_pos, int T, int D)
{
    int i = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_img_toks || d >= D) return;
    int pos = img_positions[i];
    if (pos >= start_pos && pos < start_pos + T) {
        stack[(int64_t)(pos - start_pos) * D + d] = img_embeds[(int64_t)i * D + d];
    }
}

void launch_vision_scatter_embeds(
    __hip_bfloat16* stack, const __hip_bfloat16* img_embeds,
    const int32_t* img_positions, int n_img_toks,
    int start_pos, int T, int D, hipStream_t stream)
{
    if (n_img_toks <= 0) return;
    hipLaunchKernelGGL(vision_scatter_embeds_kernel, dim3((D + 255) / 256, n_img_toks), dim3(256), 0, stream,
                       stack, img_embeds, img_positions, n_img_toks, start_pos, T, D);
}

__global__ void dflash2_grouped_dyn_conv_batched_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ base_k,
    const __hip_bfloat16* __restrict__ dyn_k,
    __hip_bfloat16* __restrict__ out,
    int B_seq, int blk, int D, int group_size, int half_idx,
    const __hip_bfloat16* __restrict__ add_res = nullptr)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    int T = B_seq * blk;
    if (d >= D || row >= T) return;
    int b = row / blk;
    int l = row - b * blk;
    int g = d / group_size;
    int n_groups = D / group_size;
    const __hip_bfloat16* dk = dyn_k + (int64_t)row * (4 * n_groups) + (half_idx * 2 * n_groups);
    float k0 = __bfloat162float(base_k[0 * D + d]) + __bfloat162float(dk[0 * n_groups + g]);
    float k1 = __bfloat162float(base_k[1 * D + d]) + __bfloat162float(dk[1 * n_groups + g]);
    float x_cur = __bfloat162float(x[(int64_t)row * D + d]);
    float x_prev = (l > 0) ? __bfloat162float(x[(int64_t)(row - 1) * D + d]) : 0.0f;
    __hip_bfloat16 cv = __float2bfloat16(fmaf(k0, x_cur, k1 * x_prev));
    int64_t oidx = (int64_t)row * D + d;
    if (add_res) {
        out[oidx] = __float2bfloat16(__bfloat162float(add_res[oidx]) + __bfloat162float(cv));
    } else {
        out[oidx] = cv;
    }
}

void launch_dflash2_grouped_dyn_conv_batched(
    const __hip_bfloat16* x, const __hip_bfloat16* base_k, const __hip_bfloat16* dyn_k,
    __hip_bfloat16* out, int B_seq, int blk, int D, int group_size, int half_idx, hipStream_t stream,
    const __hip_bfloat16* add_res)
{
    hipLaunchKernelGGL(dflash2_grouped_dyn_conv_batched_kernel, dim3((D + 255) / 256, B_seq * blk), dim3(256), 0, stream,
                       x, base_k, dyn_k, out, B_seq, blk, D, group_size, half_idx, add_res);
}

__global__ void dflash2_qk_norm_rope_batched_kernel(
    __hip_bfloat16* __restrict__ X,
    const __hip_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ d_anchor_pos,
    int B_seq, int blk, int n_heads, int head_dim, float rope_theta, float eps)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B_seq * blk) return;
    int b = row / blk;
    int l = row - b * blk;
    int half = head_dim >> 1;
    __hip_bfloat16* p = X + ((int64_t)row * n_heads + h) * head_dim;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float v = __bfloat162float(p[d]);
        ss = fmaf(v, v, ss);
    }
    ss = block_reduce_sum(ss);
    float rstd = rsqrtf(ss / (float)head_dim + eps);

    int pos = d_anchor_pos[b] + l;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float x0 = __bfloat162float(p[i]) * rstd * __bfloat162float(norm_w[i]);
        float x1 = __bfloat162float(p[i + half]) * rstd * __bfloat162float(norm_w[i + half]);
        float inv_freq = powf(rope_theta, -(2.0f * (float)i) / (float)head_dim);
        float ang = (float)pos * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        p[i] = __float2bfloat16(x0 * c - x1 * s);
        p[i + half] = __float2bfloat16(x0 * s + x1 * c);
    }
}

void launch_dflash2_qk_norm_rope_batched(
    __hip_bfloat16* Q, __hip_bfloat16* K,
    const __hip_bfloat16* q_norm, const __hip_bfloat16* k_norm,
    const int32_t* d_anchor_pos, int B_seq, int blk, int n_heads, int n_kv_heads, int head_dim,
    float rope_theta, float eps, hipStream_t stream)
{
    int T = B_seq * blk;
    if (Q && q_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_batched_kernel, dim3(n_heads, T), dim3(128), 0, stream,
                           Q, q_norm, d_anchor_pos, B_seq, blk, n_heads, head_dim, rope_theta, eps);
    }
    if (K && k_norm) {
        hipLaunchKernelGGL(dflash2_qk_norm_rope_batched_kernel, dim3(n_kv_heads, T), dim3(128), 0, stream,
                           K, k_norm, d_anchor_pos, B_seq, blk, n_kv_heads, head_dim, rope_theta, eps);
    }
}

__global__ void dflash2_block_attn_batched_wave64_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_anchor_pos,
    int B_seq, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B_seq * blk) return;
    int b = row / blk;
    int t = row - b * blk;
    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int kv_h = h / (n_heads / n_kv_heads);
    int slot_id = d_slot_ids[b];
    int apos = d_anchor_pos[b];
    int q_pos = apos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = apos;
    const float inv_sqrt_d = 0.08838834764831845f;

    int kv_stride = n_kv_heads * 128;
    const __hip_bfloat16* k_cache = k_cache_pool + (int64_t)slot_id * cap * kv_stride;
    const __hip_bfloat16* v_cache = v_cache_pool + (int64_t)slot_id * cap * kv_stride;

    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(q_blk + ((int64_t)row * n_heads + h) * 128);
    float2 qv = bf16x2_u32_to_f32x2(q_u32[lane]);
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    for (int kp = c_start + wid; kp < c_end; kp += 4) {
        int slot = kp % cap;
        const uint32_t* kp_u32 = reinterpret_cast<const uint32_t*>(k_cache + (int64_t)slot * kv_stride + kv_h * 128);
        const uint32_t* vp_u32 = reinterpret_cast<const uint32_t*>(v_cache + (int64_t)slot * kv_stride + kv_h * 128);
        float2 kv = bf16x2_u32_to_f32x2(kp_u32[lane]);
        float2 vv = bf16x2_u32_to_f32x2(vp_u32[lane]);
        float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = fmaf(l_val, alpha, p);
        acc0 = fmaf(acc0, alpha, p * vv.x);
        acc1 = fmaf(acc1, alpha, p * vv.y);
        m_val = mn;
    }

    int blk_base = b * blk;
    if (wid == 0) {
        for (int j = 0; j < blk; ++j) {
            const uint32_t* kp_u32 = reinterpret_cast<const uint32_t*>(k_blk + ((int64_t)(blk_base + j) * n_kv_heads + kv_h) * 128);
            const uint32_t* vp_u32 = reinterpret_cast<const uint32_t*>(v_blk + ((int64_t)(blk_base + j) * n_kv_heads + kv_h) * 128);
            float2 kv = bf16x2_u32_to_f32x2(kp_u32[lane]);
            float2 vv = bf16x2_u32_to_f32x2(vp_u32[lane]);
            float dot = __shfl(warp_reduce_sum(fmaf(qv.x, kv.x, qv.y * kv.y)), 0) * inv_sqrt_d;
            float mn = fmaxf(m_val, dot);
            float alpha = expf(m_val - mn);
            float p = expf(dot - mn);
            l_val = fmaf(l_val, alpha, p);
            acc0 = fmaf(acc0, alpha, p * vv.x);
            acc1 = fmaf(acc1, alpha, p * vv.y);
            m_val = mn;
        }
    }

    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_a0[4][64];
    __shared__ float sm_a1[4][64];
    if (lane == 0) {
        sm_m[wid] = m_val;
        sm_l[wid] = l_val;
    }
    sm_a0[wid][lane] = acc0;
    sm_a1[wid][lane] = acc1;
    __syncthreads();

    if (wid == 0) {
        float m_max = -3.402823466e38f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
        }
        float l_tot = 0.0f, o0 = 0.0f, o1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - m_max);
                l_tot = fmaf(sc, sm_l[w], l_tot);
                o0 = fmaf(sc, sm_a0[w][lane], o0);
                o1 = fmaf(sc, sm_a1[w][lane], o1);
            }
        }
        uint32_t* o_u32 = reinterpret_cast<uint32_t*>(out + ((int64_t)row * n_heads + h) * 128);
        float inv_l = 1.0f / fmaxf(l_tot, 1e-20f);
        o_u32[lane] = f32x2_to_bf16x2_u32(o0 * inv_l, o1 * inv_l);
    }
}

__global__ void dflash2_block_attn_batched_generic_kernel(
    const __hip_bfloat16* __restrict__ q_blk,
    const __hip_bfloat16* __restrict__ k_blk,
    const __hip_bfloat16* __restrict__ v_blk,
    const __hip_bfloat16* __restrict__ k_cache_pool,
    const __hip_bfloat16* __restrict__ v_cache_pool,
    __hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ d_slot_ids,
    const int32_t* __restrict__ d_anchor_pos,
    int B_seq, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim)
{
    int h = blockIdx.x;
    int row = blockIdx.y;
    if (h >= n_heads || row >= B_seq * blk) return;
    int b = row / blk;
    int t = row - b * blk;
    int kv_h = h / (n_heads / n_kv_heads);
    int slot_id = d_slot_ids[b];
    int apos = d_anchor_pos[b];
    int q_pos = apos + t;
    int c_start = (q_pos + 1 > window_size) ? (q_pos + 1 - window_size) : 0;
    int c_end = apos;
    const float inv_sqrt_d = rsqrtf((float)head_dim);
    int d = threadIdx.x;

    int kv_stride = n_kv_heads * head_dim;
    const __hip_bfloat16* k_cache = k_cache_pool + (int64_t)slot_id * cap * kv_stride;
    const __hip_bfloat16* v_cache = v_cache_pool + (int64_t)slot_id * cap * kv_stride;

    const __hip_bfloat16* q_ptr = q_blk + ((int64_t)row * n_heads + h) * head_dim;
    float qv = (d < head_dim) ? __bfloat162float(q_ptr[d]) : 0.0f;
    float m_val = -3.402823466e38f;
    float l_val = 0.0f;
    float acc = 0.0f;

    for (int kp = c_start; kp < c_end; ++kp) {
        int slot = kp % cap;
        const __hip_bfloat16* kp_ptr = k_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        const __hip_bfloat16* vp_ptr = v_cache + (int64_t)slot * kv_stride + kv_h * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    int blk_base = b * blk;
    for (int j = 0; j < blk; ++j) {
        const __hip_bfloat16* kp_ptr = k_blk + ((int64_t)(blk_base + j) * n_kv_heads + kv_h) * head_dim;
        const __hip_bfloat16* vp_ptr = v_blk + ((int64_t)(blk_base + j) * n_kv_heads + kv_h) * head_dim;
        float kv = (d < head_dim) ? __bfloat162float(kp_ptr[d]) : 0.0f;
        float vv = (d < head_dim) ? __bfloat162float(vp_ptr[d]) : 0.0f;
        float dot = block_reduce_sum(qv * kv) * inv_sqrt_d;
        float mn = fmaxf(m_val, dot);
        float alpha = expf(m_val - mn);
        float p = expf(dot - mn);
        l_val = l_val * alpha + p;
        acc = acc * alpha + p * vv;
        m_val = mn;
    }

    if (d < head_dim) {
        out[((int64_t)row * n_heads + h) * head_dim + d] = __float2bfloat16(acc / fmaxf(l_val, 1e-20f));
    }
}

void launch_dflash2_block_attn_batched(
    const __hip_bfloat16* q_blk, const __hip_bfloat16* k_blk, const __hip_bfloat16* v_blk,
    const __hip_bfloat16* k_cache_pool, const __hip_bfloat16* v_cache_pool, __hip_bfloat16* out,
    const int32_t* d_slot_ids, const int32_t* d_anchor_pos,
    int B_seq, int blk, int cap, int window_size,
    int n_heads, int n_kv_heads, int head_dim, hipStream_t stream)
{
    if (has_wave64() && head_dim == 128) {
        hipLaunchKernelGGL(dflash2_block_attn_batched_wave64_kernel, dim3(n_heads, B_seq * blk), dim3(256), 0, stream,
                           q_blk, k_blk, v_blk, k_cache_pool, v_cache_pool, out,
                           d_slot_ids, d_anchor_pos, B_seq, blk, cap, window_size, n_heads, n_kv_heads);
        return;
    }
    hipLaunchKernelGGL(dflash2_block_attn_batched_generic_kernel, dim3(n_heads, B_seq * blk), dim3(head_dim), 0, stream,
                       q_blk, k_blk, v_blk, k_cache_pool, v_cache_pool, out,
                       d_slot_ids, d_anchor_pos, B_seq, blk, cap, window_size, n_heads, n_kv_heads, head_dim);
}

__global__ void dflash2_extract_draft_rows_kernel(
    const __hip_bfloat16* __restrict__ res,
    __hip_bfloat16* __restrict__ out,
    int B_seq, int blk, int nd, int D)
{
    int row = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= B_seq * nd || d >= D) return;
    int b = row / nd;
    int j = row - b * nd;
    out[(int64_t)row * D + d] = res[(int64_t)(b * blk + 1 + j) * D + d];
}

void launch_dflash2_extract_draft_rows(
    const __hip_bfloat16* res, __hip_bfloat16* out,
    int B_seq, int blk, int nd, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(dflash2_extract_draft_rows_kernel, dim3((D + 255) / 256, B_seq * nd), dim3(256), 0, stream,
                       res, out, B_seq, blk, nd, D);
}

__global__ void dflash2_select_path_batched_kernel(
    const int32_t* __restrict__ d_anchor_toks,
    const float* __restrict__ top_vals,
    const int32_t* __restrict__ top_ids,
    const __hip_bfloat16* __restrict__ h_sel,
    const __hip_bfloat16* __restrict__ pred_cb,
    const __hip_bfloat16* __restrict__ succ_cb,
    int32_t* __restrict__ out_toks,
    int B_seq, int nd, int rank,
    const DFlash2SelectParams* __restrict__ sel_params,
    DraftTokenDist* __restrict__ out_q)
{
    int b = blockIdx.x;
    if (b >= B_seq) return;
    int lane = threadIdx.x;
    const DFlash2SelectParams* sp_b = sel_params ? (sel_params + b) : nullptr;
    float softcap = (sp_b && sp_b->softcap > 0.0f) ? sp_b->softcap : 30.0f;
    float inv_temp = sp_b ? sp_b->inv_temp : 0.0f;
    float top_p = sp_b ? sp_b->top_p : 1.0f;
    int top_k = sp_b ? sp_b->top_k : 0;

    int32_t pred = d_anchor_toks[b];
    const float* tv_b = top_vals + (int64_t)b * nd * 16;
    const int32_t* ti_b = top_ids + (int64_t)b * nd * 16;
    const __hip_bfloat16* hs_b = h_sel + (int64_t)b * nd * rank;
    int32_t* ot_b = out_toks + (int64_t)b * nd;
    DraftTokenDist* oq_b = out_q ? (out_q + (int64_t)b * nd) : nullptr;

    for (int pos = 0; pos < nd; ++pos) {
        const __hip_bfloat16* hp = hs_b + (int64_t)pos * rank;
        const __hip_bfloat16* pp = pred_cb + (int64_t)pred * rank;
        float vals[16];
        float base_vals[16];
        int32_t ids[16];
        float max_s = -3.402823466e38f;
        float max_base = -3.402823466e38f;

        if (rank == 256 && warpSize == 64) {
            uint2 hv = reinterpret_cast<const uint2*>(hp)[lane];
            uint2 pv = reinterpret_cast<const uint2*>(pp)[lane];
            float2 h01 = bf16x2_u32_to_f32x2(hv.x);
            float2 h23 = bf16x2_u32_to_f32x2(hv.y);
            float2 p01 = bf16x2_u32_to_f32x2(pv.x);
            float2 p23 = bf16x2_u32_to_f32x2(pv.y);
            float hp0 = h01.x * p01.x;
            float hp1 = h01.y * p01.y;
            float hp2 = h23.x * p23.x;
            float hp3 = h23.y * p23.y;
            for (int k = 0; k < 16; ++k) {
                int32_t cid = ti_b[pos * 16 + k];
                uint2 sv = reinterpret_cast<const uint2*>(succ_cb + (int64_t)cid * 256)[lane];
                float2 s01 = bf16x2_u32_to_f32x2(sv.x);
                float2 s23 = bf16x2_u32_to_f32x2(sv.y);
                float dot = warp_reduce_sum(fmaf(hp0, s01.x, fmaf(hp1, s01.y, fmaf(hp2, s23.x, hp3 * s23.y))));
                if (lane == 0) {
                    ids[k] = cid;
                    float base_l = tv_b[pos * 16 + k];
                    float base_sc = tanhf(base_l / softcap) * softcap;
                    base_vals[k] = base_sc;
                    if (base_sc > max_base) max_base = base_sc;
                    float s = tanhf((base_l + dot) / softcap) * softcap;
                    vals[k] = s;
                    if (s > max_s) max_s = s;
                }
            }
        } else {
            for (int k = 0; k < 16; ++k) {
                int32_t cid = ti_b[pos * 16 + k];
                const __hip_bfloat16* sp = succ_cb + (int64_t)cid * rank;
                float dot = 0.0f;
                for (int r = lane; r < rank; r += warpSize) {
                    dot = fmaf(__bfloat162float(hp[r]) * __bfloat162float(pp[r]), __bfloat162float(sp[r]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    ids[k] = cid;
                    float base_l = tv_b[pos * 16 + k];
                    float base_sc = tanhf(base_l / softcap) * softcap;
                    base_vals[k] = base_sc;
                    if (base_sc > max_base) max_base = base_sc;
                    float s = tanhf((base_l + dot) / softcap) * softcap;
                    vals[k] = s;
                    if (s > max_s) max_s = s;
                }
            }
        }

        int32_t chosen = 0;
        if (lane == 0) {
            float eff_inv_t = (inv_temp > 0.0f) ? inv_temp : 1.0f;
            float pre_sum = 0.0f;
            for (int k = 0; k < 16; ++k) pre_sum += expf((base_vals[k] - max_base) * eff_inv_t);
            float pre_conf = 1.0f / fmaxf(pre_sum, 1e-20f);
            for (int i = 1; i < 16; ++i) {
                float kv = vals[i];
                int32_t ki = ids[i];
                int j = i - 1;
                while (j >= 0 && (vals[j] < kv || (vals[j] == kv && ids[j] > ki))) {
                    vals[j + 1] = vals[j];
                    ids[j + 1] = ids[j];
                    --j;
                }
                vals[j + 1] = kv;
                ids[j + 1] = ki;
            }
            chosen = ids[0];
            if (inv_temp > 0.0f) {
                int keep = (top_k > 0 && top_k < 16) ? top_k : 16;
                float sum_w = 0.0f;
                for (int k = 0; k < keep; ++k) {
                    vals[k] = expf((vals[k] - max_s) * inv_temp);
                    sum_w += vals[k];
                }
                if (top_p > 0.0f && top_p < 1.0f && sum_w > 0.0f) {
                    float cum = 0.0f;
                    int cut = keep;
                    for (int k = 0; k < keep; ++k) {
                        cum += vals[k] / sum_w;
                        if (cum >= top_p) { cut = k + 1; break; }
                    }
                    keep = cut;
                    sum_w = 0.0f;
                    for (int k = 0; k < keep; ++k) sum_w += vals[k];
                }
                float inv_sum = (sum_w > 0.0f) ? (1.0f / sum_w) : 1.0f;
                float u = sp_b ? sp_b->u[pos] : 0.0f;
                float acc = 0.0f;
                bool picked = false;
                chosen = ids[keep - 1];
                for (int k = 0; k < keep; ++k) {
                    float p = vals[k] * inv_sum;
                    if (oq_b) { oq_b[pos].probs[k] = p; oq_b[pos].ids[k] = ids[k]; }
                    acc += p;
                    if (!picked && u < acc) { chosen = ids[k]; picked = true; }
                }
                if (oq_b) { oq_b[pos].count = keep; oq_b[pos].pre_conf = pre_conf; }
            } else if (oq_b) {
                oq_b[pos].count = 1;
                oq_b[pos].ids[0] = chosen;
                oq_b[pos].probs[0] = 1.0f;
                oq_b[pos].pre_conf = pre_conf;
            }
            ot_b[pos] = chosen;
        }
        pred = __shfl(chosen, 0);
    }
}

void launch_dflash2_select_path_batched(
    const int32_t* d_anchor_toks, const float* top_vals, const int32_t* top_ids,
    const __hip_bfloat16* h_sel, const __hip_bfloat16* pred_cb, const __hip_bfloat16* succ_cb,
    int32_t* out_toks, int B_seq, int nd, int rank, hipStream_t stream,
    const DFlash2SelectParams* sel_params, DraftTokenDist* out_q)
{
    hipLaunchKernelGGL(dflash2_select_path_batched_kernel, dim3(B_seq), dim3(has_wave64() ? 64 : 32), 0, stream,
                       d_anchor_toks, top_vals, top_ids, h_sel, pred_cb, succ_cb,
                       out_toks, B_seq, nd, rank, sel_params, out_q);
}

__global__ void reset_conv_states_slot_kernel(
    __hip_bfloat16* const* __restrict__ ptrs,
    int slot_id, int kv_dim, int D, int n_visits)
{
    int v = blockIdx.x;
    int kind = blockIdx.y;
    if (v >= n_visits || kind >= 4) return;
    int len = (kind < 2) ? (3 * kv_dim) : (3 * D);
    __hip_bfloat16* dst = ptrs[v * 4 + kind] + (int64_t)slot_id * len;
    int len8 = len >> 3;
    uint4* dst8 = reinterpret_cast<uint4*>(dst);
    uint4 z = make_uint4(0u, 0u, 0u, 0u);
    for (int i = threadIdx.x; i < len8; i += blockDim.x) {
        dst8[i] = z;
    }
    int tail = len8 << 3;
    for (int i = tail + threadIdx.x; i < len; i += blockDim.x) {
        dst[i] = __float2bfloat16(0.0f);
    }
}

void launch_reset_conv_states_slot(
    __hip_bfloat16* const* d_ptrs, int slot_id, int kv_dim, int D, int n_visits, hipStream_t stream)
{
    if (n_visits <= 0) return;
    hipLaunchKernelGGL(reset_conv_states_slot_kernel, dim3(n_visits, 4), dim3(256), 0, stream,
                       d_ptrs, slot_id, kv_dim, D, n_visits);
}

// ============================================================================
// MI350X gfx950 Pre-Swizzled Direct-Register 16x16x32 MFMA MoE & Fused Router
// ============================================================================

typedef uint32_t u32x2_t __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t sanitize_fp8x4_u32(uint32_t w) {
    uint32_t out = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b = (w >> (i * 8)) & 0xFFu;
        if ((b & 0x7Fu) == 0x7Fu) b = 0u;
        out |= (b << (i * 8));
    }
    return out;
}

__device__ __forceinline__ uint4 mxfp8_8_to_bf16x8_u4(u32x2_t w8b, float bs) {
#if defined(__gfx950__)
    using bf16x2_v = __attribute__((__vector_size__(2 * sizeof(__bf16)))) __bf16;
    bf16x2_v v0 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w8b[0], bs, false);
    bf16x2_v v1 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w8b[0], bs, true);
    bf16x2_v v2 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w8b[1], bs, false);
    bf16x2_v v3 = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w8b[1], bs, true);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&v0),
        *reinterpret_cast<const uint32_t*>(&v1),
        *reinterpret_cast<const uint32_t*>(&v2),
        *reinterpret_cast<const uint32_t*>(&v3));
#else
    return make_uint4(
        f32x2_to_bf16x2_u32(e4m3_to_f32(w8b[0] & 0xFFu) * bs, e4m3_to_f32((w8b[0] >> 8) & 0xFFu) * bs),
        f32x2_to_bf16x2_u32(e4m3_to_f32((w8b[0] >> 16) & 0xFFu) * bs, e4m3_to_f32((w8b[0] >> 24) & 0xFFu) * bs),
        f32x2_to_bf16x2_u32(e4m3_to_f32(w8b[1] & 0xFFu) * bs, e4m3_to_f32((w8b[1] >> 8) & 0xFFu) * bs),
        f32x2_to_bf16x2_u32(e4m3_to_f32((w8b[1] >> 16) & 0xFFu) * bs, e4m3_to_f32((w8b[1] >> 24) & 0xFFu) * bs));
#endif
}

__global__ void inkling_swizzle_bf16_mfma_kernel(
    const uint4* __restrict__ w_in, uint4* __restrict__ w_out, int N, int K)
{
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
    w_out[(size_t)nt * total + idx] = (n < N)
        ? w_in[(size_t)n * num_u4_row + (k32 << 2) + kgrp]
        : make_uint4(0u, 0u, 0u, 0u);
}

void launch_inkling_swizzle_bf16_mfma(
    const __hip_bfloat16* w_in, __hip_bfloat16* w_out, int N, int K, hipStream_t stream)
{
    if (N <= 0 || K <= 0 || (K & 31) != 0) return;
    int n_tiles = (N + 15) >> 4;
    int total = (K >> 5) * 64;
    hipLaunchKernelGGL(inkling_swizzle_bf16_mfma_kernel, dim3((total + 255) / 256, n_tiles), dim3(256), 0, stream,
                       reinterpret_cast<const uint4*>(w_in), reinterpret_cast<uint4*>(w_out), N, K);
}

// De-interleave & pre-swizzle Inkling w13 NVFP4 [E, 2*inter, D/2] -> [E, inter/16, D/32, 64] uint2 {wg, wu}
__global__ void inkling_swizzle_nvfp4_w13_w_kernel(
    const uint32_t* __restrict__ w13_in, uint2* __restrict__ w13_swz,
    int E, int inter, int D)
{
    int n_tiles = inter >> 4;
    int num_k32 = D >> 5;
    int num_u32_row = D >> 3;
    int e = blockIdx.z;
    int nt = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k32 * 64;
    if (idx >= total) return;
    int k32 = idx >> 6;
    int lane = idx & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int j = nt * 16 + r;
    size_t col = (k32 << 2) + kgrp;
    size_t row_g = ((size_t)e * (2 * inter) + 2 * j) * num_u32_row + col;
    size_t row_u = ((size_t)e * (2 * inter) + 2 * j + 1) * num_u32_row + col;
    w13_swz[((size_t)e * n_tiles + nt) * total + idx] = make_uint2(w13_in[row_g], w13_in[row_u]);
}

__global__ void inkling_swizzle_nvfp4_w13_sc_kernel(
    const uint8_t* __restrict__ sc13_in, uint16_t* __restrict__ sc13_swz,
    int E, int inter, int D)
{
    int n_tiles = inter >> 4;
    int num_k16 = D >> 4;
    int e = blockIdx.z;
    int nt = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k16 * 16;
    if (idx >= total) return;
    int k16 = idx >> 4;
    int r = idx & 15;
    int j = nt * 16 + r;
    uint8_t bg = sc13_in[((size_t)e * (2 * inter) + 2 * j) * num_k16 + k16];
    uint8_t bu = sc13_in[((size_t)e * (2 * inter) + 2 * j + 1) * num_k16 + k16];
    if ((bg & 0x7Fu) == 0x7Fu) bg = 0;
    if ((bu & 0x7Fu) == 0x7Fu) bu = 0;
    sc13_swz[((size_t)e * n_tiles + nt) * total + idx] = (uint16_t)bg | ((uint16_t)bu << 8);
}

void launch_inkling_swizzle_nvfp4_w13_mfma(
    const uint8_t* w13_in, const uint8_t* sc13_in,
    uint8_t* w13_swz, uint8_t* sc13_swz,
    int E, int inter, int D, hipStream_t stream)
{
    if (E <= 0 || inter <= 0 || D <= 0 || (inter & 15) != 0 || (D & 31) != 0) return;
    int n_tiles = inter >> 4;
    int total_w = (D >> 5) * 64;
    int total_sc = (D >> 4) * 16;
    hipLaunchKernelGGL(inkling_swizzle_nvfp4_w13_w_kernel, dim3((total_w + 255) / 256, n_tiles, E), dim3(256), 0, stream,
                       reinterpret_cast<const uint32_t*>(w13_in), reinterpret_cast<uint2*>(w13_swz), E, inter, D);
    hipLaunchKernelGGL(inkling_swizzle_nvfp4_w13_sc_kernel, dim3((total_sc + 255) / 256, n_tiles, E), dim3(256), 0, stream,
                       sc13_in, reinterpret_cast<uint16_t*>(sc13_swz), E, inter, D);
}

__global__ void inkling_swizzle_nvfp4_w2_w_kernel(
    const uint32_t* __restrict__ w2_in, uint2* __restrict__ w2_swz,
    int E, int N, int K)
{
    int n_pairs = N >> 5;
    int num_k32 = K >> 5;
    int num_u32_row = K >> 3;
    int e = blockIdx.z;
    int np = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k32 * 64;
    if (idx >= total) return;
    int k32 = idx >> 6;
    int lane = idx & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int n0 = np * 32 + r;
    int n1 = n0 + 16;
    size_t col = (k32 << 2) + kgrp;
    uint32_t v0 = w2_in[((size_t)e * N + n0) * num_u32_row + col];
    uint32_t v1 = w2_in[((size_t)e * N + n1) * num_u32_row + col];
    w2_swz[((size_t)e * n_pairs + np) * total + idx] = make_uint2(v0, v1);
}

__global__ void inkling_swizzle_nvfp4_w2_sc_kernel(
    const uint8_t* __restrict__ sc2_in, uint16_t* __restrict__ sc2_swz,
    int E, int N, int K)
{
    int n_pairs = N >> 5;
    int num_k16 = K >> 4;
    int e = blockIdx.z;
    int np = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k16 * 16;
    if (idx >= total) return;
    int k16 = idx >> 4;
    int r = idx & 15;
    int n0 = np * 32 + r;
    int n1 = n0 + 16;
    uint8_t b0 = sc2_in[((size_t)e * N + n0) * num_k16 + k16];
    uint8_t b1 = sc2_in[((size_t)e * N + n1) * num_k16 + k16];
    if ((b0 & 0x7Fu) == 0x7Fu) b0 = 0;
    if ((b1 & 0x7Fu) == 0x7Fu) b1 = 0;
    sc2_swz[((size_t)e * n_pairs + np) * total + idx] = (uint16_t)b0 | ((uint16_t)b1 << 8);
}

void launch_inkling_swizzle_nvfp4_w2_mfma(
    const uint8_t* w2_in, const uint8_t* sc2_in,
    uint8_t* w2_swz, uint8_t* sc2_swz,
    int E, int D, int inter, hipStream_t stream)
{
    if (E <= 0 || D <= 0 || inter <= 0 || (D & 31) != 0 || (inter & 31) != 0) return;
    int n_pairs = D >> 5;
    int total_w = (inter >> 5) * 64;
    int total_sc = (inter >> 4) * 16;
    hipLaunchKernelGGL(inkling_swizzle_nvfp4_w2_w_kernel, dim3((total_w + 255) / 256, n_pairs, E), dim3(256), 0, stream,
                       reinterpret_cast<const uint32_t*>(w2_in), reinterpret_cast<uint2*>(w2_swz), E, D, inter);
    hipLaunchKernelGGL(inkling_swizzle_nvfp4_w2_sc_kernel, dim3((total_sc + 255) / 256, n_pairs, E), dim3(256), 0, stream,
                       sc2_in, reinterpret_cast<uint16_t*>(sc2_swz), E, D, inter);
}

// De-interleave & pre-swizzle Inkling w13 MXFP8 [E, 2*inter, D] -> [E, inter/16, D/32, 64] uint4 {wg.x, wg.y, wu.x, wu.y}
__global__ void inkling_swizzle_mxfp8_w13_w_kernel(
    const uint2* __restrict__ w13_in, uint4* __restrict__ w13_swz,
    int E, int inter, int D)
{
    int n_tiles = inter >> 4;
    int num_k32 = D >> 5;
    int num_u2_row = D >> 3;
    int e = blockIdx.z;
    int nt = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k32 * 64;
    if (idx >= total) return;
    int k32 = idx >> 6;
    int lane = idx & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int j = nt * 16 + r;
    size_t col = (k32 << 2) + kgrp;
    uint2 vg = w13_in[((size_t)e * (2 * inter) + 2 * j) * num_u2_row + col];
    uint2 vu = w13_in[((size_t)e * (2 * inter) + 2 * j + 1) * num_u2_row + col];
    w13_swz[((size_t)e * n_tiles + nt) * total + idx] = make_uint4(
        sanitize_fp8x4_u32(vg.x), sanitize_fp8x4_u32(vg.y),
        sanitize_fp8x4_u32(vu.x), sanitize_fp8x4_u32(vu.y));
}

__global__ void inkling_swizzle_mxfp8_w13_sc_kernel(
    const uint8_t* __restrict__ sc13_in, uint16_t* __restrict__ sc13_swz,
    int E, int inter, int D)
{
    int n_tiles = inter >> 4;
    int num_k32 = D >> 5;
    int e = blockIdx.z;
    int nt = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k32 * 16;
    if (idx >= total) return;
    int k32 = idx >> 4;
    int r = idx & 15;
    int j = nt * 16 + r;
    uint8_t bg = sc13_in[((size_t)e * (2 * inter) + 2 * j) * num_k32 + k32];
    uint8_t bu = sc13_in[((size_t)e * (2 * inter) + 2 * j + 1) * num_k32 + k32];
    sc13_swz[((size_t)e * n_tiles + nt) * total + idx] = (uint16_t)bg | ((uint16_t)bu << 8);
}

void launch_inkling_swizzle_mxfp8_w13_mfma(
    const uint8_t* w13_in, const uint8_t* sc13_in,
    uint8_t* w13_swz, uint8_t* sc13_swz,
    int E, int inter, int D, hipStream_t stream)
{
    if (E <= 0 || inter <= 0 || D <= 0 || (inter & 15) != 0 || (D & 31) != 0) return;
    int n_tiles = inter >> 4;
    int total_w = (D >> 5) * 64;
    int total_sc = (D >> 5) * 16;
    hipLaunchKernelGGL(inkling_swizzle_mxfp8_w13_w_kernel, dim3((total_w + 255) / 256, n_tiles, E), dim3(256), 0, stream,
                       reinterpret_cast<const uint2*>(w13_in), reinterpret_cast<uint4*>(w13_swz), E, inter, D);
    hipLaunchKernelGGL(inkling_swizzle_mxfp8_w13_sc_kernel, dim3((total_sc + 255) / 256, n_tiles, E), dim3(256), 0, stream,
                       sc13_in, reinterpret_cast<uint16_t*>(sc13_swz), E, inter, D);
}

__global__ void inkling_swizzle_mxfp8_w2_w_kernel(
    const uint2* __restrict__ w2_in, uint4* __restrict__ w2_swz,
    int E, int N, int K)
{
    int n_pairs = N >> 5;
    int num_k32 = K >> 5;
    int num_u2_row = K >> 3;
    int e = blockIdx.z;
    int np = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k32 * 64;
    if (idx >= total) return;
    int k32 = idx >> 6;
    int lane = idx & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int n0 = np * 32 + r;
    int n1 = n0 + 16;
    size_t col = (k32 << 2) + kgrp;
    uint2 v0 = w2_in[((size_t)e * N + n0) * num_u2_row + col];
    uint2 v1 = w2_in[((size_t)e * N + n1) * num_u2_row + col];
    w2_swz[((size_t)e * n_pairs + np) * total + idx] = make_uint4(
        sanitize_fp8x4_u32(v0.x), sanitize_fp8x4_u32(v0.y),
        sanitize_fp8x4_u32(v1.x), sanitize_fp8x4_u32(v1.y));
}

__global__ void inkling_swizzle_mxfp8_w2_sc_kernel(
    const uint8_t* __restrict__ sc2_in, uint16_t* __restrict__ sc2_swz,
    int E, int N, int K)
{
    int n_pairs = N >> 5;
    int num_k32 = K >> 5;
    int e = blockIdx.z;
    int np = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_k32 * 16;
    if (idx >= total) return;
    int k32 = idx >> 4;
    int r = idx & 15;
    int n0 = np * 32 + r;
    int n1 = n0 + 16;
    uint8_t b0 = sc2_in[((size_t)e * N + n0) * num_k32 + k32];
    uint8_t b1 = sc2_in[((size_t)e * N + n1) * num_k32 + k32];
    sc2_swz[((size_t)e * n_pairs + np) * total + idx] = (uint16_t)b0 | ((uint16_t)b1 << 8);
}

void launch_inkling_swizzle_mxfp8_w2_mfma(
    const uint8_t* w2_in, const uint8_t* sc2_in,
    uint8_t* w2_swz, uint8_t* sc2_swz,
    int E, int D, int inter, hipStream_t stream)
{
    if (E <= 0 || D <= 0 || inter <= 0 || (D & 31) != 0 || (inter & 31) != 0) return;
    int n_pairs = D >> 5;
    int total_w = (inter >> 5) * 64;
    int total_sc = (inter >> 5) * 16;
    hipLaunchKernelGGL(inkling_swizzle_mxfp8_w2_w_kernel, dim3((total_w + 255) / 256, n_pairs, E), dim3(256), 0, stream,
                       reinterpret_cast<const uint2*>(w2_in), reinterpret_cast<uint4*>(w2_swz), E, D, inter);
    hipLaunchKernelGGL(inkling_swizzle_mxfp8_w2_sc_kernel, dim3((total_sc + 255) / 256, n_pairs, E), dim3(256), 0, stream,
                       sc2_in, reinterpret_cast<uint16_t*>(sc2_swz), E, D, inter);
}

// Opt-in --fast-fp8 load-time MXFP8 -> NVFP4 expert quantizer (L20..L23)
__global__ void inkling_mxfp8_expert_amax_kernel(
    const uint8_t* __restrict__ w_e4m3, const uint8_t* __restrict__ sc_ue8m0,
    float* __restrict__ amax_out, float* __restrict__ denom_out,
    int N, int K)
{
    int e = blockIdx.x;
    if (e == 0 && threadIdx.x == 0) denom_out[0] = 6.0f * 448.0f;
    size_t total = (size_t)N * K;
    int num_k32 = K >> 5;
    const uint8_t* we = w_e4m3 + (size_t)e * total;
    const uint8_t* se = sc_ue8m0 + (size_t)e * N * num_k32;
    float loc_max = 0.0f;
    size_t n_blks = (size_t)N * num_k32;
    for (size_t b = threadIdx.x; b < n_blks; b += blockDim.x) {
        float sc = ue8m0_to_f32(se[b]);
        const uint4* wp = reinterpret_cast<const uint4*>(we + b * 32);
        uint4 v0 = wp[0], v1 = wp[1];
        uint32_t ws[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        float bmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t u = ws[i];
            bmax = fmaxf(bmax, fabsf(e4m3_to_f32(u & 0xFFu)));
            bmax = fmaxf(bmax, fabsf(e4m3_to_f32((u >> 8) & 0xFFu)));
            bmax = fmaxf(bmax, fabsf(e4m3_to_f32((u >> 16) & 0xFFu)));
            bmax = fmaxf(bmax, fabsf(e4m3_to_f32((u >> 24) & 0xFFu)));
        }
        loc_max = fmaxf(loc_max, bmax * sc);
    }
    loc_max = block_reduce_max(loc_max);
    if (threadIdx.x == 0) amax_out[e] = fmaxf(loc_max, 1e-12f * 6.0f * 448.0f);
}

__global__ void inkling_mxfp8_to_nvfp4_pack_kernel(
    const uint8_t* __restrict__ w_e4m3, const uint8_t* __restrict__ sc_ue8m0,
    const float* __restrict__ amax_in, const float* __restrict__ denom_in,
    uint8_t* __restrict__ w_fp4, uint8_t* __restrict__ sc_e4m3,
    int E, int N, int K)
{
    int64_t scale_K16 = K >> 4;
    int64_t blk_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_blks = (int64_t)E * N * scale_K16;
    if (blk_idx >= total_blks) return;
    int64_t row_glob = blk_idx / scale_K16;
    int64_t blk16 = blk_idx - row_glob * scale_K16;
    int e = (int)(row_glob / N);
    float gscale = amax_in[e] / denom_in[0];
    float inv_gs = (gscale > 0.0f) ? (1.0f / gscale) : 0.0f;

    float mxfp_sc = ue8m0_to_f32(sc_ue8m0[row_glob * (K >> 5) + (blk16 >> 1)]);
    const uint8_t* src = w_e4m3 + row_glob * K + blk16 * 16;
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = e4m3_to_f32(src[i]) * mxfp_sc;
        vals[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }
    uint8_t sc_b = f32_to_e4m3(bmax * inv_gs * (1.0f / 6.0f));
    sc_e4m3[blk_idx] = sc_b;
    float eff_sc = e4m3_to_f32(sc_b) * gscale;
    float inv_eff = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    uint8_t* dst = w_fp4 + row_glob * (K >> 1) + blk16 * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint8_t lo = f32_to_e2m1(vals[2 * i] * inv_eff);
        uint8_t hi = f32_to_e2m1(vals[2 * i + 1] * inv_eff);
        dst[i] = (uint8_t)(lo | (hi << 4));
    }
}

void launch_inkling_quantize_mxfp8_to_nvfp4(
    const uint8_t* w_e4m3, const uint8_t* sc_ue8m0,
    uint8_t* w_fp4, uint8_t* sc_e4m3, float* amax_out, float* denom_out,
    int E, int N, int K, hipStream_t stream)
{
    if (E <= 0 || N <= 0 || K <= 0) return;
    hipLaunchKernelGGL(inkling_mxfp8_expert_amax_kernel, dim3(E), dim3(256), 0, stream,
                       w_e4m3, sc_ue8m0, amax_out, denom_out, N, K);
    int64_t total_blks = (int64_t)E * N * (K >> 4);
    hipLaunchKernelGGL(inkling_mxfp8_to_nvfp4_pack_kernel, dim3((unsigned)((total_blks + 255) / 256)), dim3(256), 0, stream,
                       w_e4m3, sc_ue8m0, amax_out, denom_out, w_fp4, sc_e4m3, E, N, K);
}

// Fast B=1 Router: 4-row/block LDS s_x + nontemporal load + specialized E=128 wave64 top-8
__global__ void inkling_router_b1_logits_wave64_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    float* __restrict__ logits,
    int D, int E)
{
    __shared__ uint4 s_x[512];
    int D8 = D >> 3;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int e = blockIdx.x * 4 + wid;
    if (e >= E) return;
    const u32x4_t* w8 = reinterpret_cast<const u32x4_t*>(weight + (int64_t)e * D);
    f32x2_t acc2 = {0.0f, 0.0f};
    for (int i = lane; i < D8; i += 64) {
        uint4 xv = s_x[i];
        u32x4_t wv = __builtin_nontemporal_load(w8 + i);
        acc2 += bf16x2_u32_to_vec2(xv.x) * bf16x2_u32_to_vec2(wv[0]);
        acc2 += bf16x2_u32_to_vec2(xv.y) * bf16x2_u32_to_vec2(wv[1]);
        acc2 += bf16x2_u32_to_vec2(xv.z) * bf16x2_u32_to_vec2(wv[2]);
        acc2 += bf16x2_u32_to_vec2(xv.w) * bf16x2_u32_to_vec2(wv[3]);
    }
    float acc = warp_reduce_sum(acc2[0] + acc2[1]);
    if (lane == 0) logits[e] = acc;
}

__global__ void inkling_router_topk_e128_wave64_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int K, float route_scale)
{
    int sub = threadIdx.x; // 0..15 active in a single wave64
    if (sub >= 16) return;
    float p[8], s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int e = sub + r * 16;
        p[r] = 1.0f / (1.0f + __expf(-logits[e]));
        s[r] = p[r] + bias[e];
    }
    int my_e = -1;
    float my_p = 0.0f;
    float sum_w = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bs = s[0], bp = p[0];
        int be = sub;
        #pragma unroll
        for (int r = 1; r < 8; ++r) {
            if (s[r] > bs) { bs = s[r]; bp = p[r]; be = sub + r * 16; }
        }
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            float os = __shfl_xor(bs, mask);
            float op = __shfl_xor(bp, mask);
            int oe = __shfl_xor(be, mask);
            if (os > bs || (os == bs && oe < be)) { bs = os; bp = op; be = oe; }
        }
        sum_w += bp;
        if (sub == k) { my_e = be; my_p = bp; }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (sub + r * 16 == be) s[r] = -1e30f;
        }
    }
    if (sub < K) {
        topk_ids[sub] = my_e;
        topk_weights[sub] = my_p * (route_scale / fmaxf(sum_w, 1e-20f));
    }
}

__global__ void inkling_router_b1_coop_e128_wave64_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ d_router_done,
    int D, int K, float route_scale)
{
    __shared__ uint4 s_x[512];
    __shared__ int s_last;
    int D8 = D >> 3;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();

    int wid = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int e = blockIdx.x * 4 + wid;
    const u32x4_t* w8 = reinterpret_cast<const u32x4_t*>(weight + (int64_t)e * D);
    f32x2_t acc2 = {0.0f, 0.0f};
    for (int i = lane; i < D8; i += 64) {
        uint4 xv = s_x[i];
        u32x4_t wv = __builtin_nontemporal_load(w8 + i);
        acc2 += bf16x2_u32_to_vec2(xv.x) * bf16x2_u32_to_vec2(wv[0]);
        acc2 += bf16x2_u32_to_vec2(xv.y) * bf16x2_u32_to_vec2(wv[1]);
        acc2 += bf16x2_u32_to_vec2(xv.z) * bf16x2_u32_to_vec2(wv[2]);
        acc2 += bf16x2_u32_to_vec2(xv.w) * bf16x2_u32_to_vec2(wv[3]);
    }
    float acc = warp_reduce_sum(acc2[0] + acc2[1]);
    if (lane == 0) {
        __hip_atomic_store(&logits[e], acc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        int prev = __hip_atomic_fetch_add(d_router_done, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last = (prev == (int)gridDim.x - 1) ? 1 : 0;
        if (s_last) {
            __hip_atomic_store(d_router_done, 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (!s_last) return;

    int sub = threadIdx.x;
    if (sub >= 16) return;
    float p[8], s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int ex = sub + r * 16;
        float lv = __hip_atomic_load(&logits[ex], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        p[r] = 1.0f / (1.0f + __expf(-lv));
        s[r] = p[r] + bias[ex];
    }
    int my_e = -1;
    float my_p = 0.0f;
    float sum_w = 0.0f;
    for (int k = 0; k < K; ++k) {
        float bs = s[0], bp = p[0];
        int be = sub;
        #pragma unroll
        for (int r = 1; r < 8; ++r) {
            if (s[r] > bs) { bs = s[r]; bp = p[r]; be = sub + r * 16; }
        }
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            float os = __shfl_xor(bs, mask);
            float op = __shfl_xor(bp, mask);
            int oe = __shfl_xor(be, mask);
            if (os > bs || (os == bs && oe < be)) { bs = os; bp = op; be = oe; }
        }
        sum_w += bp;
        if (sub == k) { my_e = be; my_p = bp; }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (sub + r * 16 == be) s[r] = -1e30f;
        }
    }
    if (sub < K) {
        topk_ids[sub] = my_e;
        topk_weights[sub] = my_p * (route_scale / fmaxf(sum_w, 1e-20f));
    }
}

void launch_inkling_router_b1(
    const __hip_bfloat16* x, const __hip_bfloat16* gate_weight, const float* gate_bias,
    float* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int D, int E, int K, float route_scale, hipStream_t stream,
    int32_t* d_router_done)
{
    if (has_wave64() && E == 128 && K <= 16 && (D & 7) == 0 && D <= 4096) {
        if (d_router_done) {
            hipLaunchKernelGGL(inkling_router_b1_coop_e128_wave64_kernel, dim3(E / 4), dim3(256), 0, stream,
                               x, gate_weight, gate_bias, logits_scratch, topk_ids, topk_weights,
                               d_router_done, D, K, route_scale);
            return;
        }
        hipLaunchKernelGGL(inkling_router_b1_logits_wave64_kernel, dim3(E / 4), dim3(256), 0, stream,
                           x, gate_weight, logits_scratch, D, E);
        hipLaunchKernelGGL(inkling_router_topk_e128_wave64_kernel, dim3(1), dim3(64), 0, stream,
                           logits_scratch, gate_bias, topk_ids, topk_weights, K, route_scale);
        return;
    }
    launch_moe_router(x, gate_weight, gate_bias, logits_scratch, topk_ids, topk_weights, 1, D, E, K, route_scale, stream);
}

// gfx950 16x16x32 BF16 MFMA Router GEMM (8-wave split-K) + Parallel Sub-Warp-16 TopK & Tile Builder (T=2..128)
__global__ void inkling_router_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x,
    const __hip_bfloat16* __restrict__ gate_swz,
    float* __restrict__ logits,
    int T, int D, int E)
{
#if defined(__gfx950__)
    int nt = blockIdx.x;        // 0..(E/16 - 1) = 0..7
    int mt = blockIdx.y;        // 0..((T+15)/16 - 1)
    int tid = threadIdx.x;      // 0..511 (8 wave64s splitting K=D)
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int m_row = mt * 16 + r;
    const __hip_bfloat16* x_row = (m_row < T) ? (x + (size_t)m_row * D) : nullptr;
    int num_k32 = D >> 5;
    size_t tile_u4 = (size_t)num_k32 * 64;
    const u32x4_t* w_ptr = reinterpret_cast<const u32x4_t*>(gate_swz) + (size_t)nt * tile_u4 + lane;

    int k_per_w = (num_k32 + 7) >> 3;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k32) k_end = num_k32;

    f32x4_t acc = {0.f, 0.f, 0.f, 0.f};
    for (int k32 = k_start; k32 < k_end; ++k32) {
        bf16x8_t x_reg = x_row ? *reinterpret_cast<const bf16x8_t*>(x_row + (k32 << 5) + (kgrp << 3))
                               : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u32x4_t wv = __builtin_nontemporal_load(w_ptr + k32 * 64);
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, *reinterpret_cast<const bf16x8_t*>(&wv), acc, 0, 0, 0);
    }

    __shared__ float s_acc[8][256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_acc[wid][lane * 4 + i] = acc[i];
    __syncthreads();

    if (wid < 4) {
        int t = mt * 16 + kgrp * 4 + wid;
        int e = nt * 16 + r;
        if (t < T && e < E) {
            int idx = lane * 4 + wid;
            logits[(size_t)t * E + e] = s_acc[0][idx] + s_acc[1][idx] + s_acc[2][idx] + s_acc[3][idx]
                                      + s_acc[4][idx] + s_acc[5][idx] + s_acc[6][idx] + s_acc[7][idx];
        }
    }
#endif
}

__global__ void inkling_router_topk_and_tiles_e128_wave64_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    int32_t* __restrict__ tok_idx,
    float* __restrict__ gammas,
    int32_t* __restrict__ tile_expert,
    int32_t* __restrict__ tile_m_off,
    int32_t* __restrict__ tile_m_len,
    int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ inv_idx,
    int T, int K, int m_tile, float route_scale)
{
    constexpr int E = 128;
    __shared__ int32_t s_counts[E];
    __shared__ int32_t s_cursor[E];
    __shared__ int32_t s_w_off[2];
    __shared__ int32_t s_w_nt[2];
    __shared__ int16_t s_ids[2048];
    __shared__ float s_wts[2048];

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int sw = tid >> 4;
    int sub = tid & 15;
    int n_sw = blockDim.x >> 4;

    if (tid < E) s_counts[tid] = 0;
    __syncthreads();

    float4 b0 = reinterpret_cast<const float4*>(bias)[sub * 2 + 0];
    float4 b1 = reinterpret_cast<const float4*>(bias)[sub * 2 + 1];
    float b_reg[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    int e_base = sub * 8;

    for (int t = sw; t < T; t += n_sw) {
        const float4* lp4 = reinterpret_cast<const float4*>(logits + (int64_t)t * E);
        float4 l0 = lp4[sub * 2 + 0];
        float4 l1 = lp4[sub * 2 + 1];
        float lv[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        float p[8], s[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            p[r] = 1.0f / (1.0f + __expf(-lv[r]));
            s[r] = p[r] + b_reg[r];
        }

        int my_e = -1;
        float my_p = 0.0f;
        float sum_w = 0.0f;
        for (int k = 0; k < K; ++k) {
            float bs = s[0], bp = p[0];
            int be = e_base;
            #pragma unroll
            for (int r = 1; r < 8; ++r) {
                if (s[r] > bs) { bs = s[r]; bp = p[r]; be = e_base + r; }
            }
            #pragma unroll
            for (int mask = 8; mask > 0; mask >>= 1) {
                float os = __shfl_xor(bs, mask);
                float op = __shfl_xor(bp, mask);
                int oe = __shfl_xor(be, mask);
                if (os > bs || (os == bs && oe < be)) { bs = os; bp = op; be = oe; }
            }
            sum_w += bp;
            if (sub == k) {
                my_e = be;
                my_p = bp;
            }
            if ((be >> 3) == sub) {
                int br = be & 7;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r == br) s[r] = -1e30f;
                }
            }
        }
        if (sub < K) {
            atomicAdd(&s_counts[my_e], 1);
            float w = my_p * (route_scale / fmaxf(sum_w, 1e-20f));
            int idx = t * K + sub;
            topk_ids[idx] = my_e;
            topk_weights[idx] = w;
            if (idx < 2048) {
                s_ids[idx] = (int16_t)my_e;
                s_wts[idx] = w;
            }
        }
    }
    __syncthreads();

    int c = (tid < E) ? s_counts[tid] : 0;
    int nt_e = (c > 0) ? ((c + m_tile - 1) / m_tile) : 0;
    int inc_c = c, inc_nt = nt_e;
    if (wid < 2) {
        #pragma unroll
        for (int d = 1; d < 64; d <<= 1) {
            int uc = __shfl_up(inc_c, d);
            int unt = __shfl_up(inc_nt, d);
            if (lane >= d) { inc_c += uc; inc_nt += unt; }
        }
        if (lane == 63) {
            s_w_off[wid] = inc_c;
            s_w_nt[wid] = inc_nt;
        }
    }
    __syncthreads();

    if (tid < E) {
        int base_c = (wid == 1) ? s_w_off[0] : 0;
        int base_nt = (wid == 1) ? s_w_nt[0] : 0;
        int off = base_c + inc_c - c;
        int t_off = base_nt + inc_nt - nt_e;
        s_cursor[tid] = off;
        if (tid == E - 1) *d_num_tiles = base_nt + inc_nt;
        for (int k = 0; k < nt_e; ++k) {
            int mo = k * m_tile;
            tile_expert[t_off + k] = tid;
            tile_m_off[t_off + k] = off + mo;
            tile_m_len[t_off + k] = min(m_tile, c - mo);
        }
    }
    __syncthreads();

    int TK = T * K;
    for (int i = tid; i < TK; i += blockDim.x) {
        int e = (i < 2048) ? (int)s_ids[i] : topk_ids[i];
        float w = (i < 2048) ? s_wts[i] : topk_weights[i];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cursor[e], 1);
            tok_idx[pos] = i / K;
            gammas[pos] = w;
            if (inv_idx) inv_idx[i] = pos;
        } else if (inv_idx) {
            inv_idx[i] = -1;
        }
    }
}

void launch_inkling_router_mfma_topk_tiles(
    const __hip_bfloat16* x, const __hip_bfloat16* gate_swz, const float* gate_bias,
    float* logits_scratch, int32_t* topk_ids, float* topk_weights,
    int32_t* tok_idx, float* gammas,
    int32_t* tile_expert, int32_t* tile_m_off, int32_t* tile_m_len,
    int32_t* d_num_tiles, int32_t* inv_idx,
    int T, int D, int E, int K, int m_tile, float route_scale, hipStream_t stream,
    int32_t* /*d_router_done*/)
{
    if (T <= 0) return;
    hipLaunchKernelGGL(inkling_router_mfma_gfx950_kernel,
                       dim3((E + 15) >> 4, (T + 15) >> 4), dim3(512), 0, stream,
                       x, gate_swz, logits_scratch, T, D, E);
    int subwarps = std::min(64, std::max(8, (T + 3) & ~3));
    hipLaunchKernelGGL(inkling_router_topk_and_tiles_e128_wave64_kernel,
                       dim3(1), dim3(subwarps * 16), 0, stream,
                       logits_scratch, gate_bias, topk_ids, topk_weights,
                       tok_idx, gammas, tile_expert, tile_m_off, tile_m_len,
                       d_num_tiles, inv_idx, T, K, m_tile, route_scale);
}

// Zero-Barrier 100%-Coalesced Direct-Register 16x16x32 BF16 MFMA Grouped NVFP4 MoE (T=2..128)
__global__ void inkling_moe_nvfp4_w13_direct_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_swz,
    const uint8_t* __restrict__ w13_sc_swz,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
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

    int tok = (r < m_len) ? tok_idx[m_off + r] : -1;
    const __hip_bfloat16* x_row = (tok >= 0) ? (x + (size_t)tok * D) : nullptr;

    int n_tiles = inter >> 4;
    int nt = blockIdx.x;
    if (nt >= n_tiles) return;

    int num_k32 = D >> 5;
    size_t w_tile_u2 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)(D >> 4) * 16;

    const u32x2_t* wgu = reinterpret_cast<const u32x2_t*>(w13_swz) + ((size_t)e * n_tiles + nt) * w_tile_u2 + lane;
    const uint16_t* sgu = reinterpret_cast<const uint16_t*>(w13_sc_swz) + ((size_t)e * n_tiles + nt) * sc_tile_u16 + ((kgrp >> 1) * 16 + r);

    f32x4_t acc_g = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc_u = {0.f, 0.f, 0.f, 0.f};

    int k_per_w = (num_k32 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k32) k_end = num_k32;
    if (k_start < k_end) {
        int k_elem0 = (k_start << 5) + (kgrp << 3);
        bf16x8_t x_cur = x_row ? *reinterpret_cast<const bf16x8_t*>(x_row + k_elem0)
                               : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u32x2_t w_cur = __builtin_nontemporal_load(wgu + k_start * 64);
        uint16_t spk_cur = __builtin_nontemporal_load(sgu + k_start * 32);

        for (int k32 = k_start; k32 < k_end; ++k32) {
            bf16x8_t x_nxt = {0, 0, 0, 0, 0, 0, 0, 0};
            u32x2_t w_nxt = {0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 1 < k_end) {
                int k_elem_n = ((k32 + 1) << 5) + (kgrp << 3);
                x_nxt = x_row ? *reinterpret_cast<const bf16x8_t*>(x_row + k_elem_n)
                              : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                w_nxt = __builtin_nontemporal_load(wgu + (k32 + 1) * 64);
                spk_nxt = __builtin_nontemporal_load(sgu + (k32 + 1) * 32);
            }
            uint4 bg = nvfp4_8_to_bf16x8_u4(w_cur[0], __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur & 0xFFu), 0));
            uint4 bu = nvfp4_8_to_bf16x8_u4(w_cur[1], __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur >> 8), 0));
            acc_g = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_cur, *reinterpret_cast<const bf16x8_t*>(&bg), acc_g, 0, 0, 0);
            acc_u = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_cur, *reinterpret_cast<const bf16x8_t*>(&bu), acc_u, 0, 0, 0);
            x_cur = x_nxt;
            w_cur = w_nxt;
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
        float gscale = w13_amax[e] / w13_denom[0];
        float gamma = gammas[m_off + m_loc];
        int j = nt * 16 + r;
        int idx = lane * 4 + wid;
        float g = (s_g[0][idx] + s_g[1][idx] + s_g[2][idx] + s_g[3][idx]) * gscale;
        float u = (s_u[0][idx] + s_u[1][idx] + s_u[2][idx] + s_u[3][idx]) * gscale;
        float sig = 1.0f / (1.0f + expf(-g));
        float gc = tanhf(g / gate_cap) * gate_cap;
        float uc = tanhf(u / up_cap) * up_cap;
        act_bf16[(size_t)(m_off + m_loc) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
    }
#endif
}

__global__ void inkling_moe_nvfp4_w2_direct_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_swz,
    const uint8_t* __restrict__ w2_sc_swz,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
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

    const __hip_bfloat16* a_row = (r < m_len) ? (act_bf16 + (size_t)(m_off + r) * inter) : nullptr;
    int num_k32 = inter >> 5;
    size_t w_tile_u2 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)(inter >> 4) * 16;

    const u32x2_t* wd = reinterpret_cast<const u32x2_t*>(w2_swz) + ((size_t)e * n_pairs + np) * w_tile_u2 + lane;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(w2_sc_swz) + ((size_t)e * n_pairs + np) * sc_tile_u16 + ((kgrp >> 1) * 16 + r);

    f32x4_t acc0 = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc1 = {0.f, 0.f, 0.f, 0.f};

    int k_per_w = (num_k32 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k32) k_end = num_k32;
    if (k_start < k_end) {
        int k_elem0 = (k_start << 5) + (kgrp << 3);
        bf16x8_t a_cur = a_row ? *reinterpret_cast<const bf16x8_t*>(a_row + k_elem0)
                               : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u32x2_t w_cur = __builtin_nontemporal_load(wd + k_start * 64);
        uint16_t spk_cur = __builtin_nontemporal_load(sc + k_start * 32);

        for (int k32 = k_start; k32 < k_end; ++k32) {
            bf16x8_t a_nxt = {0, 0, 0, 0, 0, 0, 0, 0};
            u32x2_t w_nxt = {0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 1 < k_end) {
                int k_elem_n = ((k32 + 1) << 5) + (kgrp << 3);
                a_nxt = a_row ? *reinterpret_cast<const bf16x8_t*>(a_row + k_elem_n)
                              : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                w_nxt = __builtin_nontemporal_load(wd + (k32 + 1) * 64);
                spk_nxt = __builtin_nontemporal_load(sc + (k32 + 1) * 32);
            }
            uint4 bd0 = nvfp4_8_to_bf16x8_u4(w_cur[0], __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur & 0xFFu), 0));
            uint4 bd1 = nvfp4_8_to_bf16x8_u4(w_cur[1], __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur >> 8), 0));
            acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_cur, *reinterpret_cast<const bf16x8_t*>(&bd0), acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_cur, *reinterpret_cast<const bf16x8_t*>(&bd1), acc1, 0, 0, 0);
            a_cur = a_nxt;
            w_cur = w_nxt;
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
        float gscale = w2_amax[e] / w2_denom[0];
        int n0 = np * 32 + r;
        int n1 = n0 + 16;
        int idx = lane * 4 + wid;
        y_exp_bf16[(size_t)(m_off + m_loc) * D + n0] =
            __float2bfloat16((s_d0[0][idx] + s_d0[1][idx] + s_d0[2][idx] + s_d0[3][idx]) * gscale);
        y_exp_bf16[(size_t)(m_off + m_loc) * D + n1] =
            __float2bfloat16((s_d1[0][idx] + s_d1[1][idx] + s_d1[2][idx] + s_d1[3][idx]) * gscale);
    }
#endif
}

void launch_inkling_moe_nvfp4_direct_mfma(
    const __hip_bfloat16* x,
    const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_swz, const uint8_t* w13_sc_swz, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_swz, const uint8_t* w2_sc_swz, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, __hip_bfloat16* y_exp_bf16,
    int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    hipLaunchKernelGGL(inkling_moe_nvfp4_w13_direct_mfma_gfx950_kernel,
                       dim3(inter >> 4, max_tiles), dim3(256), 0, stream,
                       x, tok_idx, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_swz, w13_sc_swz, w13_amax, w13_denom, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(inkling_moe_nvfp4_w2_direct_mfma_gfx950_kernel,
                       dim3(D >> 5, max_tiles), dim3(256), 0, stream,
                       act_bf16, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_swz, w2_sc_swz, w2_amax, w2_denom, y_exp_bf16, D, inter);
}

// Zero-Barrier 100%-Coalesced Direct-Register 16x16x32 BF16 MFMA Grouped MXFP8 MoE (L20..L23 Lossless!)
__global__ void inkling_moe_mxfp8_w13_direct_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_swz,
    const uint8_t* __restrict__ w13_sc_swz,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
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

    int tok = (r < m_len) ? tok_idx[m_off + r] : -1;
    const __hip_bfloat16* x_row = (tok >= 0) ? (x + (size_t)tok * D) : nullptr;

    int n_tiles = inter >> 4;
    int nt = blockIdx.x;
    if (nt >= n_tiles) return;

    int num_k32 = D >> 5;
    size_t w_tile_u4 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)num_k32 * 16;

    const u32x4_t* wgu = reinterpret_cast<const u32x4_t*>(w13_swz) + ((size_t)e * n_tiles + nt) * w_tile_u4 + lane;
    const uint16_t* sgu = reinterpret_cast<const uint16_t*>(w13_sc_swz) + ((size_t)e * n_tiles + nt) * sc_tile_u16 + r;

    f32x4_t acc_g = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc_u = {0.f, 0.f, 0.f, 0.f};

    int k_per_w = (num_k32 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k32) k_end = num_k32;
    if (k_start < k_end) {
        int k_elem0 = (k_start << 5) + (kgrp << 3);
        bf16x8_t x_cur = x_row ? *reinterpret_cast<const bf16x8_t*>(x_row + k_elem0)
                               : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u32x4_t w_cur = __builtin_nontemporal_load(wgu + k_start * 64);
        uint16_t spk_cur = __builtin_nontemporal_load(sgu + k_start * 16);

        for (int k32 = k_start; k32 < k_end; ++k32) {
            bf16x8_t x_nxt = {0, 0, 0, 0, 0, 0, 0, 0};
            u32x4_t w_nxt = {0u, 0u, 0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 1 < k_end) {
                int k_elem_n = ((k32 + 1) << 5) + (kgrp << 3);
                x_nxt = x_row ? *reinterpret_cast<const bf16x8_t*>(x_row + k_elem_n)
                              : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                w_nxt = __builtin_nontemporal_load(wgu + (k32 + 1) * 64);
                spk_nxt = __builtin_nontemporal_load(sgu + (k32 + 1) * 16);
            }
            uint4 bg = mxfp8_8_to_bf16x8_u4(u32x2_t{w_cur[0], w_cur[1]}, ue8m0_to_f32((uint8_t)(spk_cur & 0xFFu)));
            uint4 bu = mxfp8_8_to_bf16x8_u4(u32x2_t{w_cur[2], w_cur[3]}, ue8m0_to_f32((uint8_t)(spk_cur >> 8)));
            acc_g = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_cur, *reinterpret_cast<const bf16x8_t*>(&bg), acc_g, 0, 0, 0);
            acc_u = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_cur, *reinterpret_cast<const bf16x8_t*>(&bu), acc_u, 0, 0, 0);
            x_cur = x_nxt;
            w_cur = w_nxt;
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
        float gamma = gammas[m_off + m_loc];
        int j = nt * 16 + r;
        int idx = lane * 4 + wid;
        float g = s_g[0][idx] + s_g[1][idx] + s_g[2][idx] + s_g[3][idx];
        float u = s_u[0][idx] + s_u[1][idx] + s_u[2][idx] + s_u[3][idx];
        float sig = 1.0f / (1.0f + expf(-g));
        float gc = tanhf(g / gate_cap) * gate_cap;
        float uc = tanhf(u / up_cap) * up_cap;
        act_bf16[(size_t)(m_off + m_loc) * inter + j] = __float2bfloat16((gc * sig * uc) * gamma);
    }
#endif
}

__global__ void inkling_moe_mxfp8_w2_direct_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_swz,
    const uint8_t* __restrict__ w2_sc_swz,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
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

    const __hip_bfloat16* a_row = (r < m_len) ? (act_bf16 + (size_t)(m_off + r) * inter) : nullptr;
    int num_k32 = inter >> 5;
    size_t w_tile_u4 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)num_k32 * 16;

    const u32x4_t* wd = reinterpret_cast<const u32x4_t*>(w2_swz) + ((size_t)e * n_pairs + np) * w_tile_u4 + lane;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(w2_sc_swz) + ((size_t)e * n_pairs + np) * sc_tile_u16 + r;

    f32x4_t acc0 = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc1 = {0.f, 0.f, 0.f, 0.f};

    int k_per_w = (num_k32 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k32) k_end = num_k32;
    if (k_start < k_end) {
        int k_elem0 = (k_start << 5) + (kgrp << 3);
        bf16x8_t a_cur = a_row ? *reinterpret_cast<const bf16x8_t*>(a_row + k_elem0)
                               : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u32x4_t w_cur = __builtin_nontemporal_load(wd + k_start * 64);
        uint16_t spk_cur = __builtin_nontemporal_load(sc + k_start * 16);

        for (int k32 = k_start; k32 < k_end; ++k32) {
            bf16x8_t a_nxt = {0, 0, 0, 0, 0, 0, 0, 0};
            u32x4_t w_nxt = {0u, 0u, 0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 1 < k_end) {
                int k_elem_n = ((k32 + 1) << 5) + (kgrp << 3);
                a_nxt = a_row ? *reinterpret_cast<const bf16x8_t*>(a_row + k_elem_n)
                              : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                w_nxt = __builtin_nontemporal_load(wd + (k32 + 1) * 64);
                spk_nxt = __builtin_nontemporal_load(sc + (k32 + 1) * 16);
            }
            uint4 bd0 = mxfp8_8_to_bf16x8_u4(u32x2_t{w_cur[0], w_cur[1]}, ue8m0_to_f32((uint8_t)(spk_cur & 0xFFu)));
            uint4 bd1 = mxfp8_8_to_bf16x8_u4(u32x2_t{w_cur[2], w_cur[3]}, ue8m0_to_f32((uint8_t)(spk_cur >> 8)));
            acc0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_cur, *reinterpret_cast<const bf16x8_t*>(&bd0), acc0, 0, 0, 0);
            acc1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_cur, *reinterpret_cast<const bf16x8_t*>(&bd1), acc1, 0, 0, 0);
            a_cur = a_nxt;
            w_cur = w_nxt;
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
        int n0 = np * 32 + r;
        int n1 = n0 + 16;
        int idx = lane * 4 + wid;
        y_exp_bf16[(size_t)(m_off + m_loc) * D + n0] =
            __float2bfloat16(s_d0[0][idx] + s_d0[1][idx] + s_d0[2][idx] + s_d0[3][idx]);
        y_exp_bf16[(size_t)(m_off + m_loc) * D + n1] =
            __float2bfloat16(s_d1[0][idx] + s_d1[1][idx] + s_d1[2][idx] + s_d1[3][idx]);
    }
#endif
}

void launch_inkling_moe_mxfp8_direct_mfma(
    const __hip_bfloat16* x,
    const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_swz, const uint8_t* w13_sc_swz,
    const uint8_t* w2_swz, const uint8_t* w2_sc_swz,
    __hip_bfloat16* act_bf16, __hip_bfloat16* y_exp_bf16,
    int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    hipLaunchKernelGGL(inkling_moe_mxfp8_w13_direct_mfma_gfx950_kernel,
                       dim3(inter >> 4, max_tiles), dim3(256), 0, stream,
                       x, tok_idx, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_swz, w13_sc_swz, act_bf16, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(inkling_moe_mxfp8_w2_direct_mfma_gfx950_kernel,
                       dim3(D >> 5, max_tiles), dim3(256), 0, stream,
                       act_bf16, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_swz, w2_sc_swz, y_exp_bf16, D, inter);
}

// B=1 (c=1) 100%-Coalesced Non-Temporal Pre-Swizzled MoE (NVFP4 & MXFP8) with Fused Sconv!
__global__ void inkling_moe_nvfp4_w13_b1_swz_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_swz,
    const uint8_t* __restrict__ w13_sc_swz,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    __shared__ uint4 s_x[512];
    int D8 = D >> 3;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();

    int nt = blockIdx.x;
    int k  = blockIdx.y;
    int n_tiles = inter >> 4;
    if (nt >= n_tiles) return;

    int e = topk_ids[k];
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int num_k32 = D >> 5;
    size_t w_tile_u2 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)(D >> 4) * 16;

    const u32x2_t* wgu = reinterpret_cast<const u32x2_t*>(w13_swz) + ((size_t)e * n_tiles + nt) * w_tile_u2 + lane;
    const uint16_t* sgu = reinterpret_cast<const uint16_t*>(w13_sc_swz) + ((size_t)e * n_tiles + nt) * sc_tile_u16 + ((kgrp >> 1) * 16 + r);

    f32x2_t acc_g2 = {0.f, 0.f};
    f32x2_t acc_u2 = {0.f, 0.f};

    if (wid < num_k32) {
        u32x2_t w_cur = __builtin_nontemporal_load(wgu + wid * 64);
        uint16_t spk_cur = __builtin_nontemporal_load(sgu + wid * 32);
        for (int k32 = wid; k32 < num_k32; k32 += 4) {
            u32x2_t w_nxt = {0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 4 < num_k32) {
                w_nxt = __builtin_nontemporal_load(wgu + (k32 + 4) * 64);
                spk_nxt = __builtin_nontemporal_load(sgu + (k32 + 4) * 32);
            }
            uint4 xv = s_x[(k32 << 2) + kgrp];
            float bsg = __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur & 0xFFu), 0);
            float bsu = __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur >> 8), 0);

            f32x2_t x0 = bf16x2_u32_to_vec2(xv.x);
            f32x2_t x1 = bf16x2_u32_to_vec2(xv.y);
            f32x2_t x2 = bf16x2_u32_to_vec2(xv.z);
            f32x2_t x3 = bf16x2_u32_to_vec2(xv.w);

            f32x2_t lg = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 0) * x0
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 1) * x1
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 2) * x2
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 3) * x3;
            f32x2_t lu = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 0) * x0
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 1) * x1
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 2) * x2
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 3) * x3;
            acc_g2 += lg * f32x2_t{bsg, bsg};
            acc_u2 += lu * f32x2_t{bsu, bsu};
            w_cur = w_nxt;
            spk_cur = spk_nxt;
        }
    }

    float g = acc_g2[0] + acc_g2[1];
    float u = acc_u2[0] + acc_u2[1];
    g += __shfl_xor(g, 16);
    g += __shfl_xor(g, 32);
    u += __shfl_xor(u, 16);
    u += __shfl_xor(u, 32);

    __shared__ float s_g[4][16];
    __shared__ float s_u[4][16];
    if (lane < 16) {
        s_g[wid][lane] = g;
        s_u[wid][lane] = u;
    }
    __syncthreads();

    if (tid < 16) {
        float gscale = w13_amax[e] / w13_denom[0];
        float gamma = topk_weights[k];
        float fg = (s_g[0][tid] + s_g[1][tid] + s_g[2][tid] + s_g[3][tid]) * gscale;
        float fu = (s_u[0][tid] + s_u[1][tid] + s_u[2][tid] + s_u[3][tid]) * gscale;
        float sig = 1.0f / (1.0f + expf(-fg));
        float gc = tanhf(fg / gate_cap) * gate_cap;
        float uc = tanhf(fu / up_cap) * up_cap;
        act_bf16[(size_t)k * inter + nt * 16 + tid] = __float2bfloat16((gc * sig * uc) * gamma);
    }
#endif
}

__global__ void inkling_moe_nvfp4_w2_b1_swz_576_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_swz,
    const uint8_t* __restrict__ w2_sc_swz,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    float* __restrict__ y_exp_f32,
    int D, int inter)
{
#if defined(__gfx950__)
    int np = blockIdx.x;
    int k  = blockIdx.y;
    int n_pairs = D >> 5;
    if (np >= n_pairs) return;

    __shared__ uint4 s_act[256];
    int I8 = inter >> 3;
    for (int i = threadIdx.x; i < I8; i += blockDim.x) {
        s_act[i] = reinterpret_cast<const uint4*>(act_bf16 + (size_t)k * inter)[i];
    }
    __syncthreads();

    int e = topk_ids[k];
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int num_k32 = inter >> 5;
    size_t w_tile_u2 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)(inter >> 4) * 16;

    const u32x2_t* wd = reinterpret_cast<const u32x2_t*>(w2_swz) + ((size_t)e * n_pairs + np) * w_tile_u2 + lane;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(w2_sc_swz) + ((size_t)e * n_pairs + np) * sc_tile_u16 + ((kgrp >> 1) * 16 + r);

    f32x2_t acc0 = {0.f, 0.f};
    f32x2_t acc1 = {0.f, 0.f};
    if (wid < num_k32) {
        u32x2_t w_cur = __builtin_nontemporal_load(wd + wid * 64);
        uint16_t spk_cur = __builtin_nontemporal_load(sc + wid * 32);
        for (int k32 = wid; k32 < num_k32; k32 += 4) {
            u32x2_t w_nxt = {0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 4 < num_k32) {
                w_nxt = __builtin_nontemporal_load(wd + (k32 + 4) * 64);
                spk_nxt = __builtin_nontemporal_load(sc + (k32 + 4) * 32);
            }
            uint4 av = s_act[(k32 << 2) + kgrp];
            float bs0 = __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur & 0xFFu), 0);
            float bs1 = __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur >> 8), 0);

            f32x2_t a0 = bf16x2_u32_to_vec2(av.x);
            f32x2_t a1 = bf16x2_u32_to_vec2(av.y);
            f32x2_t a2 = bf16x2_u32_to_vec2(av.z);
            f32x2_t a3 = bf16x2_u32_to_vec2(av.w);

            f32x2_t l0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 0) * a0
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 1) * a1
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 2) * a2
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 3) * a3;
            f32x2_t l1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 0) * a0
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 1) * a1
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 2) * a2
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 3) * a3;
            acc0 += l0 * f32x2_t{bs0, bs0};
            acc1 += l1 * f32x2_t{bs1, bs1};
            w_cur = w_nxt;
            spk_cur = spk_nxt;
        }
    }
    float v0 = acc0[0] + acc0[1];
    float v1 = acc1[0] + acc1[1];
    v0 += __shfl_xor(v0, 16); v0 += __shfl_xor(v0, 32);
    v1 += __shfl_xor(v1, 16); v1 += __shfl_xor(v1, 32);

    __shared__ float s_d[4][32];
    if (lane < 16) {
        s_d[wid][lane] = v0;
        s_d[wid][16 + lane] = v1;
    }
    __syncthreads();

    if (tid < 32) {
        float gscale = w2_amax[e] / w2_denom[0];
        float sum = (s_d[0][tid] + s_d[1][tid] + s_d[2][tid] + s_d[3][tid]) * gscale;
        y_exp_f32[(size_t)k * D + np * 32 + tid] = sum;
    }
#endif
}

__global__ void inkling_moe_b1_reduce_sconv_vec4_kernel(
    const float* __restrict__ y_exp_f32,
    __hip_bfloat16* __restrict__ out,
    int D, int K,
    const __hip_bfloat16* __restrict__ sconv_w,
    __hip_bfloat16* __restrict__ sconv_state,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b)
{
    int d4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (d4 >= (D >> 2)) return;

    float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int k = 0; k < K; ++k) {
        float4 v = reinterpret_cast<const float4*>(y_exp_f32 + (size_t)k * D)[d4];
        tot.x += v.x; tot.y += v.y; tot.z += v.z; tot.w += v.w;
    }
    if (sconv_w && sconv_state) {
        uint2 st0 = reinterpret_cast<const uint2*>(sconv_state + 0 * D)[d4];
        uint2 st1 = reinterpret_cast<const uint2*>(sconv_state + 1 * D)[d4];
        uint2 st2 = reinterpret_cast<const uint2*>(sconv_state + 2 * D)[d4];
        float2 s0_0 = bf16x2_u32_to_f32x2(st0.x), s0_1 = bf16x2_u32_to_f32x2(st0.y);
        float2 s1_0 = bf16x2_u32_to_f32x2(st1.x), s1_1 = bf16x2_u32_to_f32x2(st1.y);
        float2 s2_0 = bf16x2_u32_to_f32x2(st2.x), s2_1 = bf16x2_u32_to_f32x2(st2.y);
        float s0[4] = {s0_0.x, s0_0.y, s0_1.x, s0_1.y};
        float s1[4] = {s1_0.x, s1_0.y, s1_1.x, s1_1.y};
        float s2[4] = {s2_0.x, s2_0.y, s2_1.x, s2_1.y};
        float aa[4], ab[4];
        if (add_a) {
            uint2 av = reinterpret_cast<const uint2*>(add_a)[d4];
            float2 a0 = bf16x2_u32_to_f32x2(av.x), a1 = bf16x2_u32_to_f32x2(av.y);
            aa[0] = a0.x; aa[1] = a0.y; aa[2] = a1.x; aa[3] = a1.y;
            if (add_b) {
                uint2 bv = reinterpret_cast<const uint2*>(add_b)[d4];
                float2 b0 = bf16x2_u32_to_f32x2(bv.x), b1 = bf16x2_u32_to_f32x2(bv.y);
                ab[0] = b0.x; ab[1] = b0.y; ab[2] = b1.x; ab[3] = b1.y;
            }
        }
        float raw[4] = {tot.x, tot.y, tot.z, tot.w};
        float xt[4], ov[4];
        int d_base = d4 * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int d = d_base + i;
            xt[i] = __bfloat162float(__float2bfloat16(raw[i]));
            uint2 wv = *reinterpret_cast<const uint2*>(sconv_w + d * 4);
            float2 w01 = bf16x2_u32_to_f32x2(wv.x);
            float2 w23 = bf16x2_u32_to_f32x2(wv.y);
            float y = (w01.x * s0[i] + w01.y * s1[i] + w23.x * s2[i] + w23.y * xt[i] + xt[i]) * 0.44721359549995793f;
            float o = __bfloat162float(__float2bfloat16(y));
            if (add_a) {
                float a = aa[i];
                if (add_b) a = __bfloat162float(__float2bfloat16(a + ab[i]));
                o = a + o;
            }
            ov[i] = o;
        }
        reinterpret_cast<uint2*>(sconv_state + 0 * D)[d4] = st1;
        reinterpret_cast<uint2*>(sconv_state + 1 * D)[d4] = st2;
        reinterpret_cast<uint2*>(sconv_state + 2 * D)[d4] = make_uint2(
            f32x2_to_bf16x2_u32(xt[0], xt[1]), f32x2_to_bf16x2_u32(xt[2], xt[3]));
        reinterpret_cast<uint2*>(out)[d4] = make_uint2(
            f32x2_to_bf16x2_u32(ov[0], ov[1]), f32x2_to_bf16x2_u32(ov[2], ov[3]));
    } else {
        reinterpret_cast<uint2*>(out)[d4] = make_uint2(
            f32x2_to_bf16x2_u32(tot.x, tot.y), f32x2_to_bf16x2_u32(tot.z, tot.w));
    }
}


__global__ void inkling_moe_nvfp4_w2_b1_swz_fused_sconv_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_swz,
    const uint8_t* __restrict__ w2_sc_swz,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ out,
    int D, int inter, int K,
    const __hip_bfloat16* __restrict__ sconv_w,
    __hip_bfloat16* __restrict__ sconv_state,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b)
{
#if defined(__gfx950__)
    int np = blockIdx.x;
    int n_pairs = D >> 5;
    if (np >= n_pairs) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 6; // 0..K-1 (one wave per active expert!)
    int lane = tid & 63;
    int r    = lane & 15;
    int kgrp = lane >> 4;

    __shared__ float s_d[8][32];
    if (wid < K) {
        int e = topk_ids[wid];
        int num_k32 = inter >> 5;
        size_t w_tile_u2 = (size_t)num_k32 * 64;
        size_t sc_tile_u16 = (size_t)(inter >> 4) * 16;

        const uint4* act_k = reinterpret_cast<const uint4*>(act_bf16 + (size_t)wid * inter);
        const u32x2_t* wd = reinterpret_cast<const u32x2_t*>(w2_swz) + ((size_t)e * n_pairs + np) * w_tile_u2 + lane;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(w2_sc_swz) + ((size_t)e * n_pairs + np) * sc_tile_u16 + ((kgrp >> 1) * 16 + r);

        f32x2_t acc0 = {0.f, 0.f};
        f32x2_t acc1 = {0.f, 0.f};
        u32x2_t w_cur = __builtin_nontemporal_load(wd);
        uint16_t spk_cur = __builtin_nontemporal_load(sc);
        for (int k32 = 0; k32 < num_k32; ++k32) {
            u32x2_t w_nxt = {0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 1 < num_k32) {
                w_nxt = __builtin_nontemporal_load(wd + (k32 + 1) * 64);
                spk_nxt = __builtin_nontemporal_load(sc + (k32 + 1) * 32);
            }
            uint4 av = act_k[(k32 << 2) + kgrp];
            float bs0 = __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur & 0xFFu), 0);
            float bs1 = __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur >> 8), 0);

            f32x2_t a0 = bf16x2_u32_to_vec2(av.x);
            f32x2_t a1 = bf16x2_u32_to_vec2(av.y);
            f32x2_t a2 = bf16x2_u32_to_vec2(av.z);
            f32x2_t a3 = bf16x2_u32_to_vec2(av.w);

            f32x2_t l0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 0) * a0
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 1) * a1
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 2) * a2
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[0], 1.0f, 3) * a3;
            f32x2_t l1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 0) * a0
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 1) * a1
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 2) * a2
                       + __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w_cur[1], 1.0f, 3) * a3;
            acc0 += l0 * f32x2_t{bs0, bs0};
            acc1 += l1 * f32x2_t{bs1, bs1};
            w_cur = w_nxt;
            spk_cur = spk_nxt;
        }
        float v0 = acc0[0] + acc0[1];
        float v1 = acc1[0] + acc1[1];
        v0 += __shfl_xor(v0, 16); v0 += __shfl_xor(v0, 32);
        v1 += __shfl_xor(v1, 16); v1 += __shfl_xor(v1, 32);
        if (lane < 16) {
            float gscale = w2_amax[e] / w2_denom[0];
            s_d[wid][lane] = v0 * gscale;
            s_d[wid][16 + lane] = v1 * gscale;
        }
    }
    __syncthreads();

    if (tid < 32) {
        int d = np * 32 + tid;
        float tot = 0.0f;
        for (int k = 0; k < K; ++k) tot += s_d[k][tid];
        if (sconv_w && sconv_state) {
            float xt = __bfloat162float(__float2bfloat16(tot));
            float s0 = __bfloat162float(sconv_state[0 * D + d]);
            float s1 = __bfloat162float(sconv_state[1 * D + d]);
            float s2 = __bfloat162float(sconv_state[2 * D + d]);
            uint2 wv = *reinterpret_cast<const uint2*>(sconv_w + d * 4);
            float2 w01 = bf16x2_u32_to_f32x2(wv.x);
            float2 w23 = bf16x2_u32_to_f32x2(wv.y);
            float y = (w01.x * s0 + w01.y * s1 + w23.x * s2 + w23.y * xt + xt) * 0.44721359549995793f;
            float o = __bfloat162float(__float2bfloat16(y));
            if (add_a) {
                float a = __bfloat162float(add_a[d]);
                if (add_b) a = __bfloat162float(__float2bfloat16(a + __bfloat162float(add_b[d])));
                o = a + o;
            }
            sconv_state[0 * D + d] = __float2bfloat16(s1);
            sconv_state[1 * D + d] = __float2bfloat16(s2);
            sconv_state[2 * D + d] = __float2bfloat16(xt);
            out[d] = __float2bfloat16(o);
        } else {
            out[d] = __float2bfloat16(tot);
        }
    }
#endif
}

void launch_inkling_moe_nvfp4_b1_swz(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_swz, const uint8_t* w13_sc_swz, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_swz, const uint8_t* w2_sc_swz, const float* w2_amax, const float* w2_denom,
    __hip_bfloat16* act_bf16, __hip_bfloat16* out,
    int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream,
    const __hip_bfloat16* sconv_w, __hip_bfloat16* sconv_state,
    const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    hipLaunchKernelGGL(inkling_moe_nvfp4_w13_b1_swz_gfx950_kernel, dim3(inter >> 4, K), dim3(256), 0, stream,
                       x, topk_ids, topk_weights, w13_swz, w13_sc_swz, w13_amax, w13_denom,
                       act_bf16, D, inter, gate_cap, up_cap);
    size_t y_off = (((size_t)K * inter + 7) & ~(size_t)7);
    float* y_f32 = reinterpret_cast<float*>(act_bf16 + y_off);
    hipLaunchKernelGGL(inkling_moe_nvfp4_w2_b1_swz_576_gfx950_kernel, dim3(D >> 5, K), dim3(256), 0, stream,
                       act_bf16, topk_ids, w2_swz, w2_sc_swz, w2_amax, w2_denom,
                       y_f32, D, inter);
    int D4 = D >> 2;
    hipLaunchKernelGGL(inkling_moe_b1_reduce_sconv_vec4_kernel, dim3((D4 + 63) / 64), dim3(64), 0, stream,
                       y_f32, out, D, K, sconv_w, sconv_state, add_a, add_b);
}

__global__ void inkling_moe_mxfp8_w13_b1_swz_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_swz,
    const uint8_t* __restrict__ w13_sc_swz,
    __hip_bfloat16* __restrict__ act_bf16,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    __shared__ uint4 s_x[512];
    int D8 = D >> 3;
    for (int i = threadIdx.x; i < D8; i += blockDim.x) {
        s_x[i] = reinterpret_cast<const uint4*>(x)[i];
    }
    __syncthreads();

    int nt = blockIdx.x;
    int k  = blockIdx.y;
    int n_tiles = inter >> 4;
    if (nt >= n_tiles) return;

    int e = topk_ids[k];
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int num_k32 = D >> 5;
    size_t w_tile_u4 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)num_k32 * 16;

    const u32x4_t* wgu = reinterpret_cast<const u32x4_t*>(w13_swz) + ((size_t)e * n_tiles + nt) * w_tile_u4 + lane;
    const uint16_t* sgu = reinterpret_cast<const uint16_t*>(w13_sc_swz) + ((size_t)e * n_tiles + nt) * sc_tile_u16 + r;

    f32x2_t acc_g2 = {0.f, 0.f};
    f32x2_t acc_u2 = {0.f, 0.f};

    if (wid < num_k32) {
        u32x4_t w_cur = __builtin_nontemporal_load(wgu + wid * 64);
        uint16_t spk_cur = __builtin_nontemporal_load(sgu + wid * 16);
        for (int k32 = wid; k32 < num_k32; k32 += 4) {
            u32x4_t w_nxt = {0u, 0u, 0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 4 < num_k32) {
                w_nxt = __builtin_nontemporal_load(wgu + (k32 + 4) * 64);
                spk_nxt = __builtin_nontemporal_load(sgu + (k32 + 4) * 16);
            }
            uint4 xv = s_x[(k32 << 2) + kgrp];
            float bsg = ue8m0_to_f32((uint8_t)(spk_cur & 0xFFu));
            float bsu = ue8m0_to_f32((uint8_t)(spk_cur >> 8));

            f32x2_t x0 = bf16x2_u32_to_vec2(xv.x);
            f32x2_t x1 = bf16x2_u32_to_vec2(xv.y);
            f32x2_t x2 = bf16x2_u32_to_vec2(xv.z);
            f32x2_t x3 = bf16x2_u32_to_vec2(xv.w);

            f32x2_t lg = __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[0], false) * x0
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[0], true)  * x1
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[1], false) * x2
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[1], true)  * x3;
            f32x2_t lu = __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[2], false) * x0
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[2], true)  * x1
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[3], false) * x2
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[3], true)  * x3;
            acc_g2 += lg * f32x2_t{bsg, bsg};
            acc_u2 += lu * f32x2_t{bsu, bsu};
            w_cur = w_nxt;
            spk_cur = spk_nxt;
        }
    }

    float g = acc_g2[0] + acc_g2[1];
    float u = acc_u2[0] + acc_u2[1];
    g += __shfl_xor(g, 16); g += __shfl_xor(g, 32);
    u += __shfl_xor(u, 16); u += __shfl_xor(u, 32);

    __shared__ float s_g[4][16];
    __shared__ float s_u[4][16];
    if (lane < 16) {
        s_g[wid][lane] = g;
        s_u[wid][lane] = u;
    }
    __syncthreads();

    if (tid < 16) {
        float gamma = topk_weights[k];
        float fg = s_g[0][tid] + s_g[1][tid] + s_g[2][tid] + s_g[3][tid];
        float fu = s_u[0][tid] + s_u[1][tid] + s_u[2][tid] + s_u[3][tid];
        float sig = 1.0f / (1.0f + expf(-fg));
        float gc = tanhf(fg / gate_cap) * gate_cap;
        float uc = tanhf(fu / up_cap) * up_cap;
        act_bf16[(size_t)k * inter + nt * 16 + tid] = __float2bfloat16((gc * sig * uc) * gamma);
    }
#endif
}

__global__ void inkling_moe_mxfp8_w2_b1_swz_576_gfx950_kernel(
    const __hip_bfloat16* __restrict__ act_bf16,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_swz,
    const uint8_t* __restrict__ w2_sc_swz,
    float* __restrict__ y_exp_f32,
    int D, int inter)
{
#if defined(__gfx950__)
    int np = blockIdx.x;
    int k  = blockIdx.y;
    int n_pairs = D >> 5;
    if (np >= n_pairs) return;

    __shared__ uint4 s_act[256];
    int I8 = inter >> 3;
    for (int i = threadIdx.x; i < I8; i += blockDim.x) {
        s_act[i] = reinterpret_cast<const uint4*>(act_bf16 + (size_t)k * inter)[i];
    }
    __syncthreads();

    int e = topk_ids[k];
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int num_k32 = inter >> 5;
    size_t w_tile_u4 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)num_k32 * 16;

    const u32x4_t* wd = reinterpret_cast<const u32x4_t*>(w2_swz) + ((size_t)e * n_pairs + np) * w_tile_u4 + lane;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(w2_sc_swz) + ((size_t)e * n_pairs + np) * sc_tile_u16 + r;

    f32x2_t acc0 = {0.f, 0.f};
    f32x2_t acc1 = {0.f, 0.f};
    if (wid < num_k32) {
        u32x4_t w_cur = __builtin_nontemporal_load(wd + wid * 64);
        uint16_t spk_cur = __builtin_nontemporal_load(sc + wid * 16);
        for (int k32 = wid; k32 < num_k32; k32 += 4) {
            u32x4_t w_nxt = {0u, 0u, 0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 4 < num_k32) {
                w_nxt = __builtin_nontemporal_load(wd + (k32 + 4) * 64);
                spk_nxt = __builtin_nontemporal_load(sc + (k32 + 4) * 16);
            }
            uint4 av = s_act[(k32 << 2) + kgrp];
            float bs0 = ue8m0_to_f32((uint8_t)(spk_cur & 0xFFu));
            float bs1 = ue8m0_to_f32((uint8_t)(spk_cur >> 8));

            f32x2_t a0 = bf16x2_u32_to_vec2(av.x);
            f32x2_t a1 = bf16x2_u32_to_vec2(av.y);
            f32x2_t a2 = bf16x2_u32_to_vec2(av.z);
            f32x2_t a3 = bf16x2_u32_to_vec2(av.w);

            f32x2_t l0 = __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[0], false) * a0
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[0], true)  * a1
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[1], false) * a2
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[1], true)  * a3;
            f32x2_t l1 = __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[2], false) * a0
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[2], true)  * a1
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[3], false) * a2
                       + __builtin_amdgcn_cvt_pk_f32_fp8(w_cur[3], true)  * a3;
            acc0 += l0 * f32x2_t{bs0, bs0};
            acc1 += l1 * f32x2_t{bs1, bs1};
            w_cur = w_nxt;
            spk_cur = spk_nxt;
        }
    }
    float v0 = acc0[0] + acc0[1];
    float v1 = acc1[0] + acc1[1];
    v0 += __shfl_xor(v0, 16); v0 += __shfl_xor(v0, 32);
    v1 += __shfl_xor(v1, 16); v1 += __shfl_xor(v1, 32);

    __shared__ float s_d[4][32];
    if (lane < 16) {
        s_d[wid][lane] = v0;
        s_d[wid][16 + lane] = v1;
    }
    __syncthreads();

    if (tid < 32) {
        float sum = s_d[0][tid] + s_d[1][tid] + s_d[2][tid] + s_d[3][tid];
        y_exp_f32[(size_t)k * D + np * 32 + tid] = sum;
    }
#endif
}


void launch_inkling_moe_mxfp8_b1_swz(
    const __hip_bfloat16* x, const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_swz, const uint8_t* w13_sc_swz,
    const uint8_t* w2_swz, const uint8_t* w2_sc_swz,
    __hip_bfloat16* act_bf16, __hip_bfloat16* out,
    int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream,
    const __hip_bfloat16* sconv_w, __hip_bfloat16* sconv_state,
    const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    hipLaunchKernelGGL(inkling_moe_mxfp8_w13_b1_swz_gfx950_kernel, dim3(inter >> 4, K), dim3(256), 0, stream,
                       x, topk_ids, topk_weights, w13_swz, w13_sc_swz,
                       act_bf16, D, inter, gate_cap, up_cap);
    size_t y_off = (((size_t)K * inter + 7) & ~(size_t)7);
    float* y_f32 = reinterpret_cast<float*>(act_bf16 + y_off);
    hipLaunchKernelGGL(inkling_moe_mxfp8_w2_b1_swz_576_gfx950_kernel, dim3(D >> 5, K), dim3(256), 0, stream,
                       act_bf16, topk_ids, w2_swz, w2_sc_swz,
                       y_f32, D, inter);
    int D4 = D >> 2;
    hipLaunchKernelGGL(inkling_moe_b1_reduce_sconv_vec4_kernel, dim3((D4 + 63) / 64), dim3(64), 0, stream,
                       y_f32, out, D, K, sconv_w, sconv_state, add_a, add_b);
}

__global__ void inkling_swizzle_nvfp4_dense_w_kernel(
    const uint8_t* __restrict__ w_in,
    uint8_t* __restrict__ w_swz,
    int N, int K)
{
    int np = blockIdx.x;
    int k32 = blockIdx.y;
    int lane = threadIdx.x;
    int r = lane & 15;
    int kgrp = lane >> 4;
    int num_k32 = K >> 5;
    size_t half_K = (size_t)(K >> 1);

    int row0 = np * 32 + r;
    int row1 = row0 + 16;
    size_t k_byte = (size_t)k32 * 16 + (size_t)kgrp * 4;

    uint32_t w0 = (row0 < N) ? *reinterpret_cast<const uint32_t*>(w_in + (size_t)row0 * half_K + k_byte) : 0u;
    uint32_t w1 = (row1 < N) ? *reinterpret_cast<const uint32_t*>(w_in + (size_t)row1 * half_K + k_byte) : 0u;
    reinterpret_cast<u32x2_t*>(w_swz)[((size_t)np * num_k32 + k32) * 64 + lane] = u32x2_t{w0, w1};
}

__global__ void inkling_swizzle_nvfp4_dense_sc_kernel(
    const uint8_t* __restrict__ sc_in,
    uint8_t* __restrict__ sc_swz,
    int N, int K)
{
    int np = blockIdx.x;
    int k16 = blockIdx.y;
    int r = threadIdx.x;
    int scale_K = K >> 4;

    int row0 = np * 32 + r;
    int row1 = row0 + 16;
    uint8_t s0 = (row0 < N) ? sc_in[(size_t)row0 * scale_K + k16] : 0;
    uint8_t s1 = (row1 < N) ? sc_in[(size_t)row1 * scale_K + k16] : 0;
    reinterpret_cast<uint16_t*>(sc_swz)[((size_t)np * scale_K + k16) * 16 + r] =
        (uint16_t)s0 | ((uint16_t)s1 << 8);
}

void launch_inkling_swizzle_nvfp4_dense_mfma(
    const uint8_t* w_in, const uint8_t* sc_in,
    uint8_t* w_swz, uint8_t* sc_swz,
    int N, int K, hipStream_t stream)
{
    int n_pairs = (N + 31) >> 5;
    hipLaunchKernelGGL(inkling_swizzle_nvfp4_dense_w_kernel, dim3(n_pairs, K >> 5), dim3(64), 0, stream,
                       w_in, w_swz, N, K);
    hipLaunchKernelGGL(inkling_swizzle_nvfp4_dense_sc_kernel, dim3(n_pairs, K >> 4), dim3(16), 0, stream,
                       sc_in, sc_swz, N, K);
}

template <int MT>
__global__ void inkling_nvfp4_dense_mfma_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_swz,
    const uint8_t* __restrict__ sc_swz,
    __hip_bfloat16* __restrict__ y,
    int M, int N, int K, int y_stride,
    const __hip_bfloat16* __restrict__ sconv_w,
    __hip_bfloat16* __restrict__ sconv_state_pool,
    const int32_t* __restrict__ d_slot_ids)
{
#if defined(__gfx950__)
    int np = blockIdx.x;
    int n_pairs = (N + 31) >> 5;
    if (np >= n_pairs) return;
    int m_base = blockIdx.y * (MT * 16);

    int tid  = threadIdx.x;
    int wid  = tid >> 6;
    int lane = tid & 63;
    int r    = lane & 15;
    int kgrp = lane >> 4;

    int num_k32 = K >> 5;
    size_t w_tile_u2 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)(K >> 4) * 16;

    const u32x2_t* wd = reinterpret_cast<const u32x2_t*>(w_swz) + (size_t)np * w_tile_u2 + lane;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(sc_swz) + (size_t)np * sc_tile_u16 + ((kgrp >> 1) * 16 + r);

    const __hip_bfloat16* a_row[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int m = m_base + mt * 16 + r;
        a_row[mt] = (m < M) ? (x + (size_t)m * K) : nullptr;
    }

    f32x4_t acc0[MT], acc1[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc0[mt] = {0.f, 0.f, 0.f, 0.f};
        acc1[mt] = {0.f, 0.f, 0.f, 0.f};
    }

    int k_per_w = (num_k32 + 3) >> 2;
    int k_start = wid * k_per_w;
    int k_end = k_start + k_per_w;
    if (k_end > num_k32) k_end = num_k32;
    if (k_start < k_end) {
        u32x2_t w_cur = __builtin_nontemporal_load(wd + k_start * 64);
        uint16_t spk_cur = __builtin_nontemporal_load(sc + k_start * 32);
        for (int k32 = k_start; k32 < k_end; ++k32) {
            u32x2_t w_nxt = {0u, 0u};
            uint16_t spk_nxt = 0;
            if (k32 + 1 < k_end) {
                w_nxt = __builtin_nontemporal_load(wd + (k32 + 1) * 64);
                spk_nxt = __builtin_nontemporal_load(sc + (k32 + 1) * 32);
            }
            uint4 bd0 = nvfp4_8_to_bf16x8_u4(w_cur[0], __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur & 0xFFu), 0));
            uint4 bd1 = nvfp4_8_to_bf16x8_u4(w_cur[1], __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur >> 8), 0));
            bf16x8_t b0 = *reinterpret_cast<const bf16x8_t*>(&bd0);
            bf16x8_t b1 = *reinterpret_cast<const bf16x8_t*>(&bd1);
            int k_elem = (k32 << 5) + (kgrp << 3);
            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                bf16x8_t a_cur = a_row[mt] ? *reinterpret_cast<const bf16x8_t*>(a_row[mt] + k_elem)
                                           : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_cur, b0, acc0[mt], 0, 0, 0);
                acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_cur, b1, acc1[mt], 0, 0, 0);
            }
            w_cur = w_nxt;
            spk_cur = spk_nxt;
        }
    }

    __shared__ float s_d0[4][256];
    __shared__ float s_d1[4][256];
    int stride = (y_stride > 0) ? y_stride : N;
    int n0 = np * 32 + r;
    int n1 = n0 + 16;
    int idx = lane * 4 + wid;
    const float inv_sqrt5 = 0.44721359549995793f;

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_d0[wid][lane * 4 + i] = acc0[mt][i];
            s_d1[wid][lane * 4 + i] = acc1[mt][i];
        }
        __syncthreads();
        int m_idx = m_base + mt * 16 + kgrp * 4 + wid;
        if (m_idx < M) {
            float v0 = s_d0[0][idx] + s_d0[1][idx] + s_d0[2][idx] + s_d0[3][idx];
            float v1 = s_d1[0][idx] + s_d1[1][idx] + s_d1[2][idx] + s_d1[3][idx];
            if (sconv_w && sconv_state_pool && d_slot_ids) {
                int slot_id = d_slot_ids[m_idx];
                __hip_bfloat16* st = sconv_state_pool + (size_t)slot_id * 3 * N;
                if (n0 < N) {
                    float xt = __bfloat162float(__float2bfloat16(v0));
                    float s0 = __bfloat162float(st[0 * N + n0]);
                    float s1 = __bfloat162float(st[1 * N + n0]);
                    float s2 = __bfloat162float(st[2 * N + n0]);
                    float out0 = (fmaf(__bfloat162float(sconv_w[n0 * 4 + 0]), s0,
                                  fmaf(__bfloat162float(sconv_w[n0 * 4 + 1]), s1,
                                  fmaf(__bfloat162float(sconv_w[n0 * 4 + 2]), s2,
                                       __bfloat162float(sconv_w[n0 * 4 + 3]) * xt))) + xt) * inv_sqrt5;
                    st[0 * N + n0] = __float2bfloat16(s1);
                    st[1 * N + n0] = __float2bfloat16(s2);
                    st[2 * N + n0] = __float2bfloat16(xt);
                    y[(size_t)m_idx * stride + n0] = __float2bfloat16(out0);
                }
                if (n1 < N) {
                    float xt = __bfloat162float(__float2bfloat16(v1));
                    float s0 = __bfloat162float(st[0 * N + n1]);
                    float s1 = __bfloat162float(st[1 * N + n1]);
                    float s2 = __bfloat162float(st[2 * N + n1]);
                    float out1 = (fmaf(__bfloat162float(sconv_w[n1 * 4 + 0]), s0,
                                  fmaf(__bfloat162float(sconv_w[n1 * 4 + 1]), s1,
                                  fmaf(__bfloat162float(sconv_w[n1 * 4 + 2]), s2,
                                       __bfloat162float(sconv_w[n1 * 4 + 3]) * xt))) + xt) * inv_sqrt5;
                    st[0 * N + n1] = __float2bfloat16(s1);
                    st[1 * N + n1] = __float2bfloat16(s2);
                    st[2 * N + n1] = __float2bfloat16(xt);
                    y[(size_t)m_idx * stride + n1] = __float2bfloat16(out1);
                }
            } else {
                if (n0 < N) y[(size_t)m_idx * stride + n0] = __float2bfloat16(v0);
                if (n1 < N) y[(size_t)m_idx * stride + n1] = __float2bfloat16(v1);
            }
        }
        if (mt + 1 < MT) __syncthreads();
    }
#endif
}

void launch_inkling_nvfp4_dense_mfma(
    const __hip_bfloat16* x, const uint8_t* w_swz, const uint8_t* sc_swz,
    __hip_bfloat16* y, int M, int N, int K, hipStream_t stream,
    int y_stride,
    const __hip_bfloat16* sconv_w,
    __hip_bfloat16* sconv_state_pool,
    const int32_t* d_slot_ids)
{
    int n_pairs = (N + 31) >> 5;
    if (M <= 16) {
        hipLaunchKernelGGL((inkling_nvfp4_dense_mfma_gfx950_kernel<1>),
                           dim3(n_pairs, 1), dim3(256), 0, stream,
                           x, w_swz, sc_swz, y, M, N, K, y_stride, sconv_w, sconv_state_pool, d_slot_ids);
    } else if (M <= 32) {
        hipLaunchKernelGGL((inkling_nvfp4_dense_mfma_gfx950_kernel<2>),
                           dim3(n_pairs, 1), dim3(256), 0, stream,
                           x, w_swz, sc_swz, y, M, N, K, y_stride, sconv_w, sconv_state_pool, d_slot_ids);
    } else {
        hipLaunchKernelGGL((inkling_nvfp4_dense_mfma_gfx950_kernel<4>),
                           dim3(n_pairs, (M + 63) >> 6), dim3(256), 0, stream,
                           x, w_swz, sc_swz, y, M, N, K, y_stride, sconv_w, sconv_state_pool, d_slot_ids);
    }
}

template <int MT>
__global__ void inkling_nvfp4_head_mfma_fp32_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_swz,
    const uint8_t* __restrict__ sc_swz,
    float* __restrict__ y,
    int M, int N, int K)
{
#if defined(__gfx950__)
    int wid  = threadIdx.x >> 6;
    int lane = threadIdx.x & 63;
    int r    = lane & 15;
    int kgrp = lane >> 4;

    int np = blockIdx.x * 4 + wid;
    int n_pairs = (N + 31) >> 5;
    if (np >= n_pairs) return;
    int m_base = blockIdx.y * (MT * 16);

    int num_k32 = K >> 5;
    size_t w_tile_u2 = (size_t)num_k32 * 64;
    size_t sc_tile_u16 = (size_t)(K >> 4) * 16;

    const u32x2_t* wd = reinterpret_cast<const u32x2_t*>(w_swz) + (size_t)np * w_tile_u2 + lane;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(sc_swz) + (size_t)np * sc_tile_u16 + ((kgrp >> 1) * 16 + r);

    const __hip_bfloat16* a_row[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        int m = m_base + mt * 16 + r;
        a_row[mt] = (m < M) ? (x + (size_t)m * K) : nullptr;
    }

    f32x4_t acc0[MT], acc1[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc0[mt] = {0.f, 0.f, 0.f, 0.f};
        acc1[mt] = {0.f, 0.f, 0.f, 0.f};
    }

    u32x2_t w_cur = __builtin_nontemporal_load(wd);
    uint16_t spk_cur = __builtin_nontemporal_load(sc);
    for (int k32 = 0; k32 < num_k32; ++k32) {
        u32x2_t w_nxt = {0u, 0u};
        uint16_t spk_nxt = 0;
        if (k32 + 1 < num_k32) {
            w_nxt = __builtin_nontemporal_load(wd + (k32 + 1) * 64);
            spk_nxt = __builtin_nontemporal_load(sc + (k32 + 1) * 32);
        }
        uint4 bd0 = nvfp4_8_to_bf16x8_u4(w_cur[0], __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur & 0xFFu), 0));
        uint4 bd1 = nvfp4_8_to_bf16x8_u4(w_cur[1], __builtin_amdgcn_cvt_f32_fp8((uint32_t)(spk_cur >> 8), 0));
        bf16x8_t b0 = *reinterpret_cast<const bf16x8_t*>(&bd0);
        bf16x8_t b1 = *reinterpret_cast<const bf16x8_t*>(&bd1);
        int k_elem = (k32 << 5) + (kgrp << 3);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            bf16x8_t a_cur = a_row[mt] ? *reinterpret_cast<const bf16x8_t*>(a_row[mt] + k_elem)
                                       : bf16x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            acc0[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_cur, b0, acc0[mt], 0, 0, 0);
            acc1[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a_cur, b1, acc1[mt], 0, 0, 0);
        }
        w_cur = w_nxt;
        spk_cur = spk_nxt;
    }

    int n0 = np * 32 + r;
    int n1 = n0 + 16;
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int m_idx = m_base + mt * 16 + kgrp * 4 + i;
            if (m_idx < M) {
                if (n0 < N) y[(size_t)m_idx * N + n0] = acc0[mt][i];
                if (n1 < N) y[(size_t)m_idx * N + n1] = acc1[mt][i];
            }
        }
    }
#endif
}

void launch_inkling_nvfp4_head_mfma_fp32(
    const __hip_bfloat16* x, const uint8_t* w_swz, const uint8_t* sc_swz,
    float* y, int M, int N, int K, hipStream_t stream)
{
    int n_pairs = (N + 31) >> 5;
    int grid_x = (n_pairs + 3) >> 2;
    if (M <= 16) {
        hipLaunchKernelGGL((inkling_nvfp4_head_mfma_fp32_gfx950_kernel<1>),
                           dim3(grid_x, 1), dim3(256), 0, stream, x, w_swz, sc_swz, y, M, N, K);
    } else if (M <= 32) {
        hipLaunchKernelGGL((inkling_nvfp4_head_mfma_fp32_gfx950_kernel<2>),
                           dim3(grid_x, 1), dim3(256), 0, stream, x, w_swz, sc_swz, y, M, N, K);
    } else {
        hipLaunchKernelGGL((inkling_nvfp4_head_mfma_fp32_gfx950_kernel<4>),
                           dim3(grid_x, (M + 63) >> 6), dim3(256), 0, stream, x, w_swz, sc_swz, y, M, N, K);
    }
}

template <int M_TILES>
__global__ void bf16_gemm_triple_mfma_k4_gfx950_kernel(
    const __hip_bfloat16* __restrict__ x0, const __hip_bfloat16* __restrict__ w0, __hip_bfloat16* __restrict__ y0, int N0, int b0,
    const __hip_bfloat16* __restrict__ x1, const __hip_bfloat16* __restrict__ w1, __hip_bfloat16* __restrict__ y1, int N1, int b1,
    const __hip_bfloat16* __restrict__ x2, const __hip_bfloat16* __restrict__ w2, __hip_bfloat16* __restrict__ y2, int N2,
    int M, int K)
{
#if defined(__gfx950__)
    int bx = blockIdx.x;
    const __hip_bfloat16* X;
    const __hip_bfloat16* W;
    __hip_bfloat16* Y;
    int N, n_blk;
    if (bx < b0) {
        X = x0; W = w0; Y = y0; N = N0; n_blk = bx * 16;
    } else if (bx < b0 + b1) {
        X = x1; W = w1; Y = y1; N = N1; n_blk = (bx - b0) * 16;
    } else {
        X = x2; W = w2; Y = y2; N = N2; n_blk = (bx - b0 - b1) * 16;
    }

    int tid = threadIdx.x;
    int wid = tid >> 6;   // 0..3 (4-way split-K!)
    int lane = tid & 63;
    int n_local = lane & 15;
    int k_grp = lane >> 4;
    int n_col = n_blk + n_local;
    bool n_valid = (n_col < N);

    int k_chunk = ((K >> 2) + 31) & ~31;
    int k_start = wid * k_chunk;
    int k_end = min(K, k_start + k_chunk);

    const u32x4_t* w_row = n_valid ? reinterpret_cast<const u32x4_t*>(W + (int64_t)n_col * K) : nullptr;
    f32x4_t acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f};

    for (int k = k_start; k < k_end; k += 32) {
        int k8 = (k >> 3) + k_grp;
        bf16x8_t w_reg = {0, 0, 0, 0, 0, 0, 0, 0};
        if (n_valid) {
            u32x4_t wv = __builtin_nontemporal_load(w_row + k8);
            w_reg = *reinterpret_cast<const bf16x8_t*>(&wv);
        }
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m_row = mt * 16 + n_local;
            bf16x8_t x_reg = {0, 0, 0, 0, 0, 0, 0, 0};
            if (m_row < M) {
                uint4 xv = reinterpret_cast<const uint4*>(X + (int64_t)m_row * K)[k8];
                x_reg = *reinterpret_cast<const bf16x8_t*>(&xv);
            }
            acc[mt] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(x_reg, w_reg, acc[mt], 0, 0, 0);
        }
    }

    __shared__ f32x4_t s_red[4][M_TILES][64];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) s_red[wid][mt][lane] = acc[mt];
    __syncthreads();

    if (wid == 0 && n_valid) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            f32x4_t tot = s_red[0][mt][lane] + s_red[1][mt][lane] + s_red[2][mt][lane] + s_red[3][mt][lane];
            int m_base = mt * 16 + k_grp * 4;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int m = m_base + i;
                if (m < M) Y[(int64_t)m * N + n_col] = __float2bfloat16(tot[i]);
            }
        }
    }
#endif
}

void launch_bf16_gemm_triple_mfma_gfx950(
    const __hip_bfloat16* x0, const __hip_bfloat16* w0, __hip_bfloat16* y0, int N0,
    const __hip_bfloat16* x1, const __hip_bfloat16* w1, __hip_bfloat16* y1, int N1,
    const __hip_bfloat16* x2, const __hip_bfloat16* w2, __hip_bfloat16* y2, int N2,
    int M, int K, hipStream_t stream)
{
    int b0 = (N0 + 15) >> 4;
    int b1 = (N1 + 15) >> 4;
    int b2 = (N2 + 15) >> 4;
    int grid = b0 + b1 + b2;
    if (M <= 16) {
        hipLaunchKernelGGL((bf16_gemm_triple_mfma_k4_gfx950_kernel<1>), dim3(grid), dim3(256), 0, stream,
                           x0, w0, y0, N0, b0, x1, w1, y1, N1, b1, x2, w2, y2, N2, M, K);
    } else if (M <= 32) {
        hipLaunchKernelGGL((bf16_gemm_triple_mfma_k4_gfx950_kernel<2>), dim3(grid), dim3(256), 0, stream,
                           x0, w0, y0, N0, b0, x1, w1, y1, N1, b1, x2, w2, y2, N2, M, K);
    } else {
        hipLaunchKernelGGL((bf16_gemm_triple_mfma_k4_gfx950_kernel<4>), dim3(grid), dim3(256), 0, stream,
                           x0, w0, y0, N0, b0, x1, w1, y1, N1, b1, x2, w2, y2, N2, M, K);
    }
}

// ============================================================================
// Wave-2 --fast-fp8 kernels: OCP FP8 E4M3 quantize/cast + gfx950 K128 FP8xNVFP4 MoE
// ============================================================================

__global__ void inkling_absmax_bf16_kernel(const __hip_bfloat16* __restrict__ src, float* __restrict__ d_amax, size_t n) {
    __shared__ float smem[256];
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float mx = 0.0f;
    size_t n8 = n >> 3;
    const uint4* s8 = reinterpret_cast<const uint4*>(src);
    for (size_t i = idx; i < n8; i += stride) {
        uint4 v = s8[i];
        float2 f0 = bf16x2_u32_to_f32x2(v.x);
        float2 f1 = bf16x2_u32_to_f32x2(v.y);
        float2 f2 = bf16x2_u32_to_f32x2(v.z);
        float2 f3 = bf16x2_u32_to_f32x2(v.w);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (size_t i = n8 << 3; i < n; ++i) mx = fmaxf(mx, fabsf(__bfloat162float(src[i])));
    }
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0 && smem[0] > 0.0f) {
        int* addr = reinterpret_cast<int*>(d_amax);
        int old = *addr, assumed;
        do {
            assumed = old;
            float cur = __int_as_float(assumed);
            if (cur >= smem[0]) break;
            old = atomicCAS(addr, assumed, __float_as_int(smem[0]));
        } while (assumed != old);
    }
}

__global__ void inkling_finalize_fp8_scale_kernel(float* d_scale) {
    float amax = *d_scale;
    *d_scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
}

__global__ void inkling_quantize_bf16_to_fp8_kernel(
    const __hip_bfloat16* __restrict__ src, uint8_t* __restrict__ dst,
    const float* __restrict__ d_scale, size_t n, size_t n_pad)
{
    float inv_sc = 1.0f / (*d_scale);
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t n8 = n >> 3;
    const uint4* s8 = reinterpret_cast<const uint4*>(src);
    uint2* d8 = reinterpret_cast<uint2*>(dst);
    for (size_t i = idx; i < n8; i += stride) {
        uint4 v = s8[i];
        float2 f0 = bf16x2_u32_to_f32x2(v.x);
        float2 f1 = bf16x2_u32_to_f32x2(v.y);
        float2 f2 = bf16x2_u32_to_f32x2(v.z);
        float2 f3 = bf16x2_u32_to_f32x2(v.w);
        uint2 o;
        o.x = ink_f32x4_to_fp8x4_u32(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
        o.y = ink_f32x4_to_fp8x4_u32(f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
        d8[i] = o;
    }
    for (size_t i = (n8 << 3) + idx; i < n; i += stride) {
        dst[i] = ink_f32_to_fp8_e4m3(__bfloat162float(src[i]) * inv_sc);
    }
    for (size_t i = n + idx; i < n_pad; i += stride) {
        dst[i] = 0;
    }
}

void launch_inkling_quantize_bf16_to_fp8_pertensor(
    const __hip_bfloat16* src, uint8_t* dst, float* d_scale,
    int N, int N_pad, int K, hipStream_t stream)
{
    size_t n = (size_t)N * K;
    size_t n_pad = (size_t)N_pad * K;
    if (n == 0) return;
    (void)hipMemsetAsync(d_scale, 0, sizeof(float), stream);
    int blocks = (int)((n + 2047) / 2048);
    if (blocks < 1) blocks = 1;
    if (blocks > 1024) blocks = 1024;
    hipLaunchKernelGGL(inkling_absmax_bf16_kernel, dim3(blocks), dim3(256), 0, stream, src, d_scale, n);
    hipLaunchKernelGGL(inkling_finalize_fp8_scale_kernel, dim3(1), dim3(1), 0, stream, d_scale);
    hipLaunchKernelGGL(inkling_quantize_bf16_to_fp8_kernel, dim3(blocks), dim3(256), 0, stream, src, dst, d_scale, n, n_pad);
}

__global__ void inkling_cast_bf16_to_fp8_unit_kernel(
    const __hip_bfloat16* __restrict__ src, uint8_t* __restrict__ dst, size_t n)
{
    size_t idx = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 8 <= n) {
        uint4 v = *reinterpret_cast<const uint4*>(src + idx);
        float2 f0 = bf16x2_u32_to_f32x2(v.x);
        float2 f1 = bf16x2_u32_to_f32x2(v.y);
        float2 f2 = bf16x2_u32_to_f32x2(v.z);
        float2 f3 = bf16x2_u32_to_f32x2(v.w);
        uint2 o;
        o.x = ink_f32x4_to_fp8x4_u32(f0.x, f0.y, f1.x, f1.y);
        o.y = ink_f32x4_to_fp8x4_u32(f2.x, f2.y, f3.x, f3.y);
        *reinterpret_cast<uint2*>(dst + idx) = o;
    } else {
        for (size_t i = idx; i < n; ++i) {
            dst[i] = ink_f32_to_fp8_e4m3(__bfloat162float(src[i]));
        }
    }
}

void launch_inkling_cast_bf16_to_fp8_unit(
    const __hip_bfloat16* src, uint8_t* dst, size_t n, hipStream_t stream)
{
    if (n == 0) return;
    int blocks = (int)(((n + 7) / 8 + 255) / 256);
    hipLaunchKernelGGL(inkling_cast_bf16_to_fp8_unit_kernel, dim3(blocks), dim3(256), 0, stream, src, dst, n);
}

__device__ __forceinline__ uint8_t ink_f32_to_ue8m0_ceil(float v) {
    if (v <= 0.0f) return 127u;
    uint32_t u = __float_as_uint(v);
    uint32_t exp = (u >> 23) & 0xFFu;
    if (u & 0x7FFFFFu) exp += 1u;
    return (exp > 254u) ? 254u : (uint8_t)exp;
}

__device__ __forceinline__ float ink_ue8m0_inv_f32(uint8_t e) {
    uint32_t inv_e = (e >= 254u) ? 1u : (254u - (uint32_t)e);
    return __uint_as_float(inv_e << 23);
}

__device__ __forceinline__ uint2 ink_nvfp4_8_to_fp8x8_u2(uint32_t w8, float sc) {
#if defined(__gfx950__)
    f32x2_t sc2 = {sc, sc};
    f32x2_t a0 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w8, 1.0f, 0) * sc2;
    f32x2_t a1 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w8, 1.0f, 1) * sc2;
    f32x2_t a2 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w8, 1.0f, 2) * sc2;
    f32x2_t a3 = __builtin_amdgcn_cvt_scalef32_pk_f32_fp4(w8, 1.0f, 3) * sc2;
    uint32_t p0 = __builtin_amdgcn_cvt_pk_fp8_f32(a0[0], a0[1], 0, false);
    p0 = __builtin_amdgcn_cvt_pk_fp8_f32(a1[0], a1[1], p0, true);
    uint32_t p1 = __builtin_amdgcn_cvt_pk_fp8_f32(a2[0], a2[1], 0, false);
    p1 = __builtin_amdgcn_cvt_pk_fp8_f32(a3[0], a3[1], p1, true);
    return make_uint2(p0, p1);
#else
    (void)w8; (void)sc;
    return make_uint2(0, 0);
#endif
}

__device__ __forceinline__ uint32_t ink_f32_to_fp4_nibble(float x) {
    uint32_t sign = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint32_t code = (uint32_t)(a >= 0.25f) + (uint32_t)(a >= 0.75f) + (uint32_t)(a >= 1.25f) +
                    (uint32_t)(a >= 1.75f) + (uint32_t)(a >= 2.5f)  + (uint32_t)(a >= 3.5f)  +
                    (uint32_t)(a >= 5.0f);
    return sign | code;
}

__device__ __forceinline__ uint8_t ink_nvfp4_32_to_mxfp4_32(u32x4_t& w, uint8_t s0_u8, uint8_t s1_u8) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
#if defined(__gfx950__)
    float s0 = __builtin_amdgcn_cvt_f32_fp8((uint32_t)s0_u8, 0);
    float s1 = __builtin_amdgcn_cvt_f32_fp8((uint32_t)s1_u8, 0);
#else
    float s0 = e4m3_to_f32(s0_u8);
    float s1 = e4m3_to_f32(s1_u8);
#endif
    float v[32];
    float amax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t u = w[p];
        float sc = (p < 2) ? s0 : s1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float val = kLut[(u >> (i * 4)) & 0xFu] * sc;
            v[p * 8 + i] = val;
            amax = fmaxf(amax, fabsf(val));
        }
    }
    if (!(amax > 0.0f)) {
        w = u32x4_t{0, 0, 0, 0};
        return 0;
    }
    uint8_t e8m0 = ink_f32_to_ue8m0_ceil(amax * (1.0f / 6.0f));
    float inv_s = ink_ue8m0_inv_f32(e8m0);
    u32x4_t out = {0, 0, 0, 0};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        uint32_t u = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u |= (ink_f32_to_fp4_nibble(v[p * 8 + i] * inv_s) << (i * 4));
        }
        out[p] = u;
    }
    w = out;
    return e8m0;
}

__global__ void inkling_swizzle_nvfp4_w13_fp8_k128_kernel(
    const uint8_t* __restrict__ w13_in, const uint8_t* __restrict__ sc13_in,
    uint8_t* __restrict__ w13_k128, uint8_t* __restrict__ s13_k128,
    int E, int inter, int D)
{
    int n_tiles = inter >> 4;
    int num_k128 = D >> 7;
    int k128 = blockIdx.x;
    int nt = blockIdx.y;
    int e = blockIdx.z;
    int lane = threadIdx.x;
    if (e >= E || nt >= n_tiles || k128 >= num_k128) return;

    int r = lane & 15;
    int bk = lane >> 4;
    // gfx950 mfma_scale_f32_16x16x128_f8f6f4 (cbsz=0 FP8, blgp=4 FP4) maps:
    //   B(bk, h=0) -> k_elem0 = k128*128 + (bk&1)*64 + (bk>>1)*16  (16 elems)
    //   B(bk, h=1) -> k_elem1 = k_elem0 + 32                       (16 elems)
    int k_elem0 = (k128 << 7) + ((bk & 1) << 6) + ((bk >> 1) << 4);
    int k_elem1 = k_elem0 + 32;
    int kb0 = k_elem0 >> 1, kb1 = k_elem1 >> 1;
    int ks0 = k_elem0 >> 4, ks1 = k_elem1 >> 4;

    int j = nt * 16 + r;
    size_t row_g = (size_t)e * (2 * inter) + (size_t)(2 * j);
    size_t row_u = row_g + 1;
    size_t row_bytes = (size_t)(D >> 1);
    size_t row_scs = (size_t)(D >> 4);

    uint2 wg_lo = *reinterpret_cast<const uint2*>(w13_in + row_g * row_bytes + kb0);
    uint2 wg_hi = *reinterpret_cast<const uint2*>(w13_in + row_g * row_bytes + kb1);
    uint2 wu_lo = *reinterpret_cast<const uint2*>(w13_in + row_u * row_bytes + kb0);
    uint2 wu_hi = *reinterpret_cast<const uint2*>(w13_in + row_u * row_bytes + kb1);
    u32x4_t wg = {wg_lo.x, wg_lo.y, wg_hi.x, wg_hi.y};
    u32x4_t wu = {wu_lo.x, wu_lo.y, wu_hi.x, wu_hi.y};
    uint8_t sg0 = sc13_in[row_g * row_scs + ks0];
    uint8_t sg1 = sc13_in[row_g * row_scs + ks1];
    uint8_t su0 = sc13_in[row_u * row_scs + ks0];
    uint8_t su1 = sc13_in[row_u * row_scs + ks1];
    if ((sg0 & 0x7Fu) == 0x7Fu) sg0 = 0;
    if ((sg1 & 0x7Fu) == 0x7Fu) sg1 = 0;
    if ((su0 & 0x7Fu) == 0x7Fu) su0 = 0;
    if ((su1 & 0x7Fu) == 0x7Fu) su1 = 0;

    uint8_t eg = ink_nvfp4_32_to_mxfp4_32(wg, sg0, sg1);
    uint8_t eu = ink_nvfp4_32_to_mxfp4_32(wu, su0, su1);

    size_t base_tile = ((size_t)e * n_tiles + nt) * (size_t)num_k128 + k128;
    u32x4_t* dst_w = reinterpret_cast<u32x4_t*>(w13_k128) + base_tile * 128;
    dst_w[lane] = wg;
    dst_w[64 + lane] = wu;
    reinterpret_cast<uint16_t*>(s13_k128)[base_tile * 64 + lane] =
        (uint16_t)eg | ((uint16_t)eu << 8);
}

__global__ void inkling_swizzle_nvfp4_w2_fp8_k128_kernel(
    const uint8_t* __restrict__ w2_in, const uint8_t* __restrict__ sc2_in,
    uint8_t* __restrict__ w2_k128, uint8_t* __restrict__ s2_k128,
    int E, int D, int inter)
{
    int n_pairs = D >> 5;
    int num_k128 = inter >> 7;
    int k128 = blockIdx.x;
    int np = blockIdx.y;
    int e = blockIdx.z;
    int lane = threadIdx.x;
    if (e >= E || np >= n_pairs || k128 >= num_k128) return;

    int r = lane & 15;
    int bk = lane >> 4;
    int k_elem0 = (k128 << 7) + ((bk & 1) << 6) + ((bk >> 1) << 4);
    int k_elem1 = k_elem0 + 32;
    int kb0 = k_elem0 >> 1, kb1 = k_elem1 >> 1;
    int ks0 = k_elem0 >> 4, ks1 = k_elem1 >> 4;

    size_t row0 = (size_t)e * D + (size_t)(np * 32 + r);
    size_t row1 = row0 + 16;
    size_t row_bytes = (size_t)(inter >> 1);
    size_t row_scs = (size_t)(inter >> 4);

    uint2 w0_lo = *reinterpret_cast<const uint2*>(w2_in + row0 * row_bytes + kb0);
    uint2 w0_hi = *reinterpret_cast<const uint2*>(w2_in + row0 * row_bytes + kb1);
    uint2 w1_lo = *reinterpret_cast<const uint2*>(w2_in + row1 * row_bytes + kb0);
    uint2 w1_hi = *reinterpret_cast<const uint2*>(w2_in + row1 * row_bytes + kb1);
    u32x4_t w0 = {w0_lo.x, w0_lo.y, w0_hi.x, w0_hi.y};
    u32x4_t w1 = {w1_lo.x, w1_lo.y, w1_hi.x, w1_hi.y};
    uint8_t s00 = sc2_in[row0 * row_scs + ks0];
    uint8_t s01 = sc2_in[row0 * row_scs + ks1];
    uint8_t s10 = sc2_in[row1 * row_scs + ks0];
    uint8_t s11 = sc2_in[row1 * row_scs + ks1];
    if ((s00 & 0x7Fu) == 0x7Fu) s00 = 0;
    if ((s01 & 0x7Fu) == 0x7Fu) s01 = 0;
    if ((s10 & 0x7Fu) == 0x7Fu) s10 = 0;
    if ((s11 & 0x7Fu) == 0x7Fu) s11 = 0;

    uint8_t e0 = ink_nvfp4_32_to_mxfp4_32(w0, s00, s01);
    uint8_t e1 = ink_nvfp4_32_to_mxfp4_32(w1, s10, s11);

    size_t base_tile = ((size_t)e * n_pairs + np) * (size_t)num_k128 + k128;
    u32x4_t* dst_w = reinterpret_cast<u32x4_t*>(w2_k128) + base_tile * 128;
    dst_w[lane] = w0;
    dst_w[64 + lane] = w1;
    reinterpret_cast<uint16_t*>(s2_k128)[base_tile * 64 + lane] =
        (uint16_t)e0 | ((uint16_t)e1 << 8);
}

void launch_inkling_swizzle_nvfp4_w13_fp8_k128(
    const uint8_t* w13_in, const uint8_t* sc13_in,
    uint8_t* w13_k128, uint8_t* s13_k128,
    int E, int inter, int D, hipStream_t stream)
{
    hipLaunchKernelGGL(inkling_swizzle_nvfp4_w13_fp8_k128_kernel,
                       dim3(D >> 7, inter >> 4, E), dim3(64), 0, stream,
                       w13_in, sc13_in, w13_k128, s13_k128, E, inter, D);
}

void launch_inkling_swizzle_nvfp4_w2_fp8_k128(
    const uint8_t* w2_in, const uint8_t* sc2_in,
    uint8_t* w2_k128, uint8_t* s2_k128,
    int E, int D, int inter, hipStream_t stream)
{
    hipLaunchKernelGGL(inkling_swizzle_nvfp4_w2_fp8_k128_kernel,
                       dim3(inter >> 7, D >> 5, E), dim3(64), 0, stream,
                       w2_in, sc2_in, w2_k128, s2_k128, E, D, inter);
}

__global__ void inkling_moe_nvfp4_w13_fp8_k128_mfma_gfx950_kernel(
    const uint8_t* __restrict__ x_fp8,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ gammas,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w13_k128,
    const uint8_t* __restrict__ s13_k128,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    uint8_t* __restrict__ act_fp8,
    int D, int inter, float gate_cap, float up_cap)
{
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

    int tok = (r < m_len) ? tok_idx[m_off + r] : -1;
    const uint8_t* x_row = (tok >= 0) ? (x_fp8 + (size_t)tok * D) : nullptr;

    int n_tiles = inter >> 4;
    int nt = blockIdx.x;
    if (nt >= n_tiles) return;

    int num_k128 = D >> 7;
    const u32x4_t* wgu = reinterpret_cast<const u32x4_t*>(w13_k128) + ((size_t)e * n_tiles + nt) * ((size_t)num_k128 * 128) + lane;
    const uint16_t* sgu = reinterpret_cast<const uint16_t*>(s13_k128) + ((size_t)e * n_tiles + nt) * ((size_t)num_k128 * 64) + lane;

    f32x4_t acc_g = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc_u = {0.f, 0.f, 0.f, 0.f};

    for (int k128 = wid; k128 < num_k128; k128 += 4) {
        i32x8_t x_reg = x_row ? *reinterpret_cast<const i32x8_t*>(x_row + (k128 << 7) + (kgrp << 5))
                              : i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u32x4_t wg = __builtin_nontemporal_load(wgu + k128 * 128);
        u32x4_t wu = __builtin_nontemporal_load(wgu + k128 * 128 + 64);
        uint16_t spk = __builtin_nontemporal_load(sgu + k128 * 64);

        i32x8_t g_reg = {(int32_t)wg[0], (int32_t)wg[1], (int32_t)wg[2], (int32_t)wg[3], 0, 0, 0, 0};
        i32x8_t u_reg = {(int32_t)wu[0], (int32_t)wu[1], (int32_t)wu[2], (int32_t)wu[3], 0, 0, 0, 0};
        acc_g = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x_reg, g_reg, acc_g, 0, 4, 0, 127, 0, (uint32_t)(spk & 0xFFu));
        acc_u = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x_reg, u_reg, acc_u, 0, 4, 0, 127, 0, (uint32_t)(spk >> 8));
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
        float gscale = w13_amax[e] / w13_denom[0];
        float gamma = gammas[m_off + m_loc];
        int j = nt * 16 + r;
        int idx = lane * 4 + wid;
        float g = (s_g[0][idx] + s_g[1][idx] + s_g[2][idx] + s_g[3][idx]) * gscale;
        float u = (s_u[0][idx] + s_u[1][idx] + s_u[2][idx] + s_u[3][idx]) * gscale;
        float sig = 1.0f / (1.0f + expf(-g));
        float gc = tanhf(g / gate_cap) * gate_cap;
        float uc = tanhf(u / up_cap) * up_cap;
        act_fp8[(size_t)(m_off + m_loc) * inter + j] = ink_f32_to_fp8_e4m3((gc * sig * uc) * gamma);
    }
#endif
}

__global__ void inkling_moe_nvfp4_w2_fp8_k128_mfma_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_m_off,
    const int32_t* __restrict__ tile_m_len,
    const int32_t* __restrict__ d_num_tiles,
    const uint8_t* __restrict__ w2_k128,
    const uint8_t* __restrict__ s2_k128,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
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
    const u32x4_t* wd = reinterpret_cast<const u32x4_t*>(w2_k128) + ((size_t)e * n_pairs + np) * ((size_t)num_k128 * 128) + lane;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(s2_k128) + ((size_t)e * n_pairs + np) * ((size_t)num_k128 * 64) + lane;

    f32x4_t acc0 = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc1 = {0.f, 0.f, 0.f, 0.f};

    for (int k128 = wid; k128 < num_k128; k128 += 4) {
        i32x8_t a_reg = a_row ? *reinterpret_cast<const i32x8_t*>(a_row + (k128 << 7) + (kgrp << 5))
                              : i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u32x4_t w0 = __builtin_nontemporal_load(wd + k128 * 128);
        u32x4_t w1 = __builtin_nontemporal_load(wd + k128 * 128 + 64);
        uint16_t spk = __builtin_nontemporal_load(sc + k128 * 64);

        i32x8_t r0 = {(int32_t)w0[0], (int32_t)w0[1], (int32_t)w0[2], (int32_t)w0[3], 0, 0, 0, 0};
        i32x8_t r1 = {(int32_t)w1[0], (int32_t)w1[1], (int32_t)w1[2], (int32_t)w1[3], 0, 0, 0, 0};
        acc0 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a_reg, r0, acc0, 0, 4, 0, 127, 0, (uint32_t)(spk & 0xFFu));
        acc1 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a_reg, r1, acc1, 0, 4, 0, 127, 0, (uint32_t)(spk >> 8));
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
        float gscale = w2_amax[e] / w2_denom[0];
        int n0 = np * 32 + r;
        int n1 = n0 + 16;
        int idx = lane * 4 + wid;
        y_exp_bf16[(size_t)(m_off + m_loc) * D + n0] =
            __float2bfloat16((s_d0[0][idx] + s_d0[1][idx] + s_d0[2][idx] + s_d0[3][idx]) * gscale);
        y_exp_bf16[(size_t)(m_off + m_loc) * D + n1] =
            __float2bfloat16((s_d1[0][idx] + s_d1[1][idx] + s_d1[2][idx] + s_d1[3][idx]) * gscale);
    }
#endif
}

void launch_inkling_moe_nvfp4_fp8_k128_mfma(
    const uint8_t* x_fp8,
    const int32_t* tok_idx, const float* gammas,
    const int32_t* tile_expert, const int32_t* tile_m_off, const int32_t* tile_m_len,
    const int32_t* d_num_tiles, int max_tiles,
    const uint8_t* w13_k128, const uint8_t* s13_k128, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_k128, const uint8_t* s2_k128, const float* w2_amax, const float* w2_denom,
    uint8_t* act_fp8, __hip_bfloat16* y_exp_bf16,
    int D, int inter, float gate_cap, float up_cap, hipStream_t stream)
{
    if (max_tiles <= 0) return;
    hipLaunchKernelGGL(inkling_moe_nvfp4_w13_fp8_k128_mfma_gfx950_kernel,
                       dim3(inter >> 4, max_tiles), dim3(256), 0, stream,
                       x_fp8, tok_idx, gammas, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w13_k128, s13_k128, w13_amax, w13_denom, act_fp8, D, inter, gate_cap, up_cap);
    hipLaunchKernelGGL(inkling_moe_nvfp4_w2_fp8_k128_mfma_gfx950_kernel,
                       dim3(D >> 5, max_tiles), dim3(256), 0, stream,
                       act_fp8, tile_expert, tile_m_off, tile_m_len, d_num_tiles,
                       w2_k128, s2_k128, w2_amax, w2_denom, y_exp_bf16, D, inter);
}

__global__ void inkling_moe_mxfp4_b1_w13_k128_gfx950_kernel(
    const uint8_t* __restrict__ x_fp8,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const uint8_t* __restrict__ w13_k128,
    const uint8_t* __restrict__ s13_k128,
    const float* __restrict__ w13_amax,
    const float* __restrict__ w13_denom,
    uint8_t* __restrict__ act_fp8,
    int D, int inter, float gate_cap, float up_cap)
{
#if defined(__gfx950__)
    int k_idx = blockIdx.y;
    int e = topk_ids[k_idx];
    int n_tiles = inter >> 4;
    int nt = blockIdx.x;
    if (nt >= n_tiles) return;

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    int num_k128 = D >> 7;
    const u32x4_t* wgu = reinterpret_cast<const u32x4_t*>(w13_k128) + ((size_t)e * n_tiles + nt) * ((size_t)num_k128 * 128) + lane;
    const uint16_t* sgu = reinterpret_cast<const uint16_t*>(s13_k128) + ((size_t)e * n_tiles + nt) * ((size_t)num_k128 * 64) + lane;

    f32x4_t acc_g = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc_u = {0.f, 0.f, 0.f, 0.f};
    for (int k128 = wid; k128 < num_k128; k128 += 4) {
        i32x8_t x_reg = (r == 0) ? *reinterpret_cast<const i32x8_t*>(x_fp8 + (k128 << 7) + (kgrp << 5))
                                 : i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u32x4_t wg = __builtin_nontemporal_load(wgu + k128 * 128);
        u32x4_t wu = __builtin_nontemporal_load(wgu + k128 * 128 + 64);
        uint16_t spk = __builtin_nontemporal_load(sgu + k128 * 64);
        i32x8_t g_reg = {(int32_t)wg[0], (int32_t)wg[1], (int32_t)wg[2], (int32_t)wg[3], 0, 0, 0, 0};
        i32x8_t u_reg = {(int32_t)wu[0], (int32_t)wu[1], (int32_t)wu[2], (int32_t)wu[3], 0, 0, 0, 0};
        acc_g = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x_reg, g_reg, acc_g, 0, 4, 0, 127, 0, (uint32_t)(spk & 0xFFu));
        acc_u = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(x_reg, u_reg, acc_u, 0, 4, 0, 127, 0, (uint32_t)(spk >> 8));
    }

    __shared__ float s_g[4][16];
    __shared__ float s_u[4][16];
    if (kgrp == 0) {
        s_g[wid][r] = acc_g[0];
        s_u[wid][r] = acc_u[0];
    }
    __syncthreads();

    if (tid < 16) {
        float gscale = w13_amax[e] / w13_denom[0];
        float gamma = topk_weights[k_idx];
        float g = (s_g[0][tid] + s_g[1][tid] + s_g[2][tid] + s_g[3][tid]) * gscale;
        float u = (s_u[0][tid] + s_u[1][tid] + s_u[2][tid] + s_u[3][tid]) * gscale;
        float sig = 1.0f / (1.0f + expf(-g));
        float gc = tanhf(g / gate_cap) * gate_cap;
        float uc = tanhf(u / up_cap) * up_cap;
        act_fp8[(size_t)k_idx * inter + nt * 16 + tid] = ink_f32_to_fp8_e4m3((gc * sig * uc) * gamma);
    }
#endif
}

__global__ void inkling_moe_mxfp4_b1_w2_k128_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_k128,
    const uint8_t* __restrict__ s2_k128,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ y_exp_bf16,
    int D, int inter)
{
#if defined(__gfx950__)
    int k_idx = blockIdx.y;
    int e = topk_ids[k_idx];
    int n_pairs = D >> 5;
    int np = blockIdx.x;
    if (np >= n_pairs) return;

    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    const uint8_t* a_row = act_fp8 + (size_t)k_idx * inter;
    int num_k128 = inter >> 7;
    const u32x4_t* wd = reinterpret_cast<const u32x4_t*>(w2_k128) + ((size_t)e * n_pairs + np) * ((size_t)num_k128 * 128) + lane;
    const uint16_t* sc = reinterpret_cast<const uint16_t*>(s2_k128) + ((size_t)e * n_pairs + np) * ((size_t)num_k128 * 64) + lane;

    f32x4_t acc0 = {0.f, 0.f, 0.f, 0.f};
    f32x4_t acc1 = {0.f, 0.f, 0.f, 0.f};
    for (int k128 = wid; k128 < num_k128; k128 += 4) {
        i32x8_t a_reg = (r == 0) ? *reinterpret_cast<const i32x8_t*>(a_row + (k128 << 7) + (kgrp << 5))
                                 : i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
        u32x4_t w0 = __builtin_nontemporal_load(wd + k128 * 128);
        u32x4_t w1 = __builtin_nontemporal_load(wd + k128 * 128 + 64);
        uint16_t spk = __builtin_nontemporal_load(sc + k128 * 64);
        i32x8_t r0 = {(int32_t)w0[0], (int32_t)w0[1], (int32_t)w0[2], (int32_t)w0[3], 0, 0, 0, 0};
        i32x8_t r1 = {(int32_t)w1[0], (int32_t)w1[1], (int32_t)w1[2], (int32_t)w1[3], 0, 0, 0, 0};
        acc0 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a_reg, r0, acc0, 0, 4, 0, 127, 0, (uint32_t)(spk & 0xFFu));
        acc1 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a_reg, r1, acc1, 0, 4, 0, 127, 0, (uint32_t)(spk >> 8));
    }

    __shared__ float s_d0[4][16];
    __shared__ float s_d1[4][16];
    if (kgrp == 0) {
        s_d0[wid][r] = acc0[0];
        s_d1[wid][r] = acc1[0];
    }
    __syncthreads();

    if (tid < 16) {
        float gscale = w2_amax[e] / w2_denom[0];
        __hip_bfloat16* dst = y_exp_bf16 + (size_t)k_idx * D + np * 32;
        dst[tid]      = __float2bfloat16((s_d0[0][tid] + s_d0[1][tid] + s_d0[2][tid] + s_d0[3][tid]) * gscale);
        dst[tid + 16] = __float2bfloat16((s_d1[0][tid] + s_d1[1][tid] + s_d1[2][tid] + s_d1[3][tid]) * gscale);
    }
#endif
}

__global__ void inkling_moe_b1_reduce_sconv_kernel(
    const __hip_bfloat16* __restrict__ y_exp_bf16,
    __hip_bfloat16* __restrict__ out,
    int D, int K,
    const __hip_bfloat16* __restrict__ sconv_w,
    __hip_bfloat16* __restrict__ sconv_state,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) acc += __bfloat162float(y_exp_bf16[(size_t)k * D + d]);
    float y = acc;
    if (sconv_w && sconv_state) {
        float xt = __bfloat162float(__float2bfloat16(acc));
        float s0 = __bfloat162float(sconv_state[0 * D + d]);
        float s1 = __bfloat162float(sconv_state[1 * D + d]);
        float s2 = __bfloat162float(sconv_state[2 * D + d]);
        y = (__bfloat162float(sconv_w[d * 4 + 0]) * s0 +
             __bfloat162float(sconv_w[d * 4 + 1]) * s1 +
             __bfloat162float(sconv_w[d * 4 + 2]) * s2 +
             __bfloat162float(sconv_w[d * 4 + 3]) * xt + xt) * 0.44721359549995793f;
        sconv_state[0 * D + d] = __float2bfloat16(s1);
        sconv_state[1 * D + d] = __float2bfloat16(s2);
        sconv_state[2 * D + d] = __float2bfloat16(xt);
    }
    if (add_a) y += __bfloat162float(add_a[d]);
    if (add_b) y += __bfloat162float(add_b[d]);
    out[d] = __float2bfloat16(y);
}

__global__ void inkling_moe_mxfp4_b1_w2_fused_k128_gfx950_kernel(
    const uint8_t* __restrict__ act_fp8,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ w2_k128,
    const uint8_t* __restrict__ s2_k128,
    const float* __restrict__ w2_amax,
    const float* __restrict__ w2_denom,
    __hip_bfloat16* __restrict__ out,
    int D, int inter, int K,
    const __hip_bfloat16* __restrict__ sconv_w,
    __hip_bfloat16* __restrict__ sconv_state,
    const __hip_bfloat16* __restrict__ add_a,
    const __hip_bfloat16* __restrict__ add_b)
{
#if defined(__gfx950__)
    int n_pairs = D >> 5;
    int nt = blockIdx.x;
    int np = nt >> 1;
    int half = nt & 1;
    if (np >= n_pairs) return;

    int tid = threadIdx.x;
    int wid = tid >> 6; // 0..7 -> one wave per expert k!
    int lane = tid & 63;
    int r = lane & 15;
    int kgrp = lane >> 4;

    float v0 = 0.0f;
    if (wid < K) {
        int e = topk_ids[wid];
        const uint8_t* a_row = act_fp8 + (size_t)wid * inter;
        int num_k128 = inter >> 7;
        const u32x4_t* wd = reinterpret_cast<const u32x4_t*>(w2_k128) + ((size_t)e * n_pairs + np) * ((size_t)num_k128 * 128) + half * 64 + lane;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(s2_k128) + ((size_t)e * n_pairs + np) * ((size_t)num_k128 * 64) + lane;

        f32x4_t acc0 = {0.f, 0.f, 0.f, 0.f};
        for (int k128 = 0; k128 < num_k128; ++k128) {
            i32x8_t a_reg = (r == 0) ? *reinterpret_cast<const i32x8_t*>(a_row + (k128 << 7) + (kgrp << 5))
                                     : i32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
            u32x4_t w0 = __builtin_nontemporal_load(wd + k128 * 128);
            uint16_t spk = __builtin_nontemporal_load(sc + k128 * 64);
            uint32_t sb = half ? (uint32_t)(spk >> 8) : (uint32_t)(spk & 0xFFu);
            i32x8_t r0 = {(int32_t)w0[0], (int32_t)w0[1], (int32_t)w0[2], (int32_t)w0[3], 0, 0, 0, 0};
            acc0 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a_reg, r0, acc0, 0, 4, 0, 127, 0, sb);
        }
        if (kgrp == 0) {
            v0 = acc0[0] * (w2_amax[e] / w2_denom[0]);
        }
    }

    __shared__ float s_sum[8][16];
    if (kgrp == 0) s_sum[wid][r] = v0;
    __syncthreads();

    if (tid < 16) {
        int d = nt * 16 + tid;
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (k < K) acc += s_sum[k][tid];
        }
        float y = acc;
        if (sconv_w && sconv_state) {
            float xt = __bfloat162float(__float2bfloat16(acc));
            float s0 = __bfloat162float(sconv_state[0 * D + d]);
            float s1 = __bfloat162float(sconv_state[1 * D + d]);
            float s2 = __bfloat162float(sconv_state[2 * D + d]);
            y = (__bfloat162float(sconv_w[d * 4 + 0]) * s0 +
                 __bfloat162float(sconv_w[d * 4 + 1]) * s1 +
                 __bfloat162float(sconv_w[d * 4 + 2]) * s2 +
                 __bfloat162float(sconv_w[d * 4 + 3]) * xt + xt) * 0.44721359549995793f;
            sconv_state[0 * D + d] = __float2bfloat16(s1);
            sconv_state[1 * D + d] = __float2bfloat16(s2);
            sconv_state[2 * D + d] = __float2bfloat16(xt);
        }
        if (add_a) y += __bfloat162float(add_a[d]);
        if (add_b) y += __bfloat162float(add_b[d]);
        out[d] = __float2bfloat16(y);
    }
#endif
}

void launch_inkling_moe_mxfp4_b1_k128(
    const uint8_t* x_fp8,
    const int32_t* topk_ids, const float* topk_weights,
    const uint8_t* w13_k128, const uint8_t* s13_k128, const float* w13_amax, const float* w13_denom,
    const uint8_t* w2_k128, const uint8_t* s2_k128, const float* w2_amax, const float* w2_denom,
    uint8_t* act_fp8, __hip_bfloat16* y_exp_bf16, __hip_bfloat16* out,
    int D, int inter, int K, float gate_cap, float up_cap, hipStream_t stream,
    const __hip_bfloat16* sconv_w, __hip_bfloat16* sconv_state,
    const __hip_bfloat16* add_a, const __hip_bfloat16* add_b)
{
    hipLaunchKernelGGL(inkling_moe_mxfp4_b1_w13_k128_gfx950_kernel,
                       dim3(inter >> 4, K), dim3(256), 0, stream,
                       x_fp8, topk_ids, topk_weights, w13_k128, s13_k128, w13_amax, w13_denom,
                       act_fp8, D, inter, gate_cap, up_cap);
    if (K <= 8) {
        hipLaunchKernelGGL(inkling_moe_mxfp4_b1_w2_fused_k128_gfx950_kernel,
                           dim3(D >> 4), dim3(512), 0, stream,
                           act_fp8, topk_ids, w2_k128, s2_k128, w2_amax, w2_denom,
                           out, D, inter, K, sconv_w, sconv_state, add_a, add_b);
    } else {
        hipLaunchKernelGGL(inkling_moe_mxfp4_b1_w2_k128_gfx950_kernel,
                           dim3(D >> 5, K), dim3(256), 0, stream,
                           act_fp8, topk_ids, w2_k128, s2_k128, w2_amax, w2_denom, y_exp_bf16, D, inter);
        hipLaunchKernelGGL(inkling_moe_b1_reduce_sconv_kernel,
                           dim3((D + 255) >> 8), dim3(256), 0, stream,
                           y_exp_bf16, out, D, K, sconv_w, sconv_state, add_a, add_b);
    }
}

}
